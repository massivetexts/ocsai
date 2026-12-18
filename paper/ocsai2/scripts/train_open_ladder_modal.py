"""Ocsai 2 paper, Appendix B: train an open-weight model on Ocsai 2's lg data on Modal, select
it on val, and score the 14,486-row Study 2 test set, restart-safely.

**Launching costs money and needs Peter's OK on the spend.** Offline-tested only (no Modal
call has been made with this script). Estimates are in Ocsai Prime's plan,
`ocsai-prime/reports/2026-12-15-open-weight-ladder-plan.md`, section 6.

The trainer and the readout are `ocsai.train.open_sft` (ocsai-py, `pip install "ocsai[train]"`).
This script only adds the paper's data, model presets and output format. It replaces, for new
runs, `train_gemma3_270m_modal.py` + `evaluate_gemma3_270m_modal.py` and
`train_open_single_token_modal.py`, which are kept as they are because the paper's existing
open-model rows came from them.

Training data: `cluster_split_train_lg.jsonl` (155,612 rows), checkpoint selection on
`cluster_split_val_lg.jsonl` (4,744 rows; lowest val loss, evaluated every 500 steps), test
`cluster_split_test_lg.jsonl` (14,486 rows). The Ocsai 2 recipe: 2 epochs, batch 8 x 2,
max length 384, seed 42, target-only cross-entropy on the "x.y" target text.

Restart-safe, on the pattern of Prime's `fulldata` run: the entrypoint uploads the data,
SPAWNS one call per job and returns, so no call depends on the local client. A call saves a
resumable checkpoint every `--save-steps` optimizer steps and commits the volume after every
checkpoint and every eval; the test set is scored in chunks, each committed. Relaunching the
same command skips finished jobs (`run_summary.json` on the volume), skips running ones
(heartbeat younger than 15 minutes), and resumes the rest from their newest complete
checkpoint and their unscored test chunks. A job folder keeps the `job.json` that made it; a
relaunch with a different model, method, rows, learning rate and so on is refused, so a smoke
run needs its own `--run`.

Run from the ocsai-py checkout that holds `ocsai/train/open_sft.py`, in its uv env (it has
ocsai and pandas; the `collect` step runs the paper's pandas scripts):

    cd ~/workprojects/ocs/ocsai-py
    S=reviews/ocsai2/scripts/train_open_ladder_modal.py

    # what would run, offline (no Modal needed)
    uv run python $S plan --models gemma4e2b,gemma4_12b_lora64

    # smoke (own --run!), then the real run; detached; relaunch the same command to resume
    uv run --with modal modal run --detach $S::main --run smoke-1 --models gemma4e2b \
        --max-train 400 --max-test 200 --eval-steps 10 --save-steps 10 --max-hours 0.5
    uv run --with modal modal run --detach $S::main --run appb-1 --models gemma4e2b

    # fetch eval CSV + metadata into data/results/, then the dual-target eval and metadata
    # finalisation, exactly as evaluate_gemma3_270m_modal.py did (reads the volume, no GPU)
    uv run --with modal modal run $S::collect --run appb-1 --models gemma4e2b

If the ocsai checkout with `open_sft.py` is not the one this script sits in (for example the
module is still on a branch), point `OCSAI_PY_ROOT` at it.

Outputs, per job, as the paper's existing open-model rows:
`data/results/ocsai2_lg_<tag>_eval_weighted5.csv` (columns `sys_msg, user_prompt, target,
prediction, weighted_prediction, confidence, language, task_type`) and its `.metadata.json`;
`collect` then writes `ocsai2_lg_<tag>_dual_eval_weighted5.csv` with `dual_target_eval.py` and
adds `dual_target` to the metadata with `finalize_ocsai2_metadata.py`. `prediction` is the
top-1 candidate, `weighted_prediction` the weighted@5 mean, `confidence` the absolute
probability of the top five candidates: the definitions `evaluate_gemma3_270m_modal.py` used.
Smoke jobs (`--max-train` / `--max-test`) are collected into `data/results/smoke/`.
Existing files are never overwritten without `--force`.

Volume: `ocsai2-open-ladder` (data under `/data`, jobs under `/<run>/<tag>/`). Weights stay
on it; only the eval CSV, metadata, train_info.json and run_summary.json come back (the last
two into `data/results/open-ladder/<run>/<tag>/`).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve()
VOLUME_NAME = "ocsai2-open-ladder"
DATA_FILES = {"train": "cluster_split_train_lg.jsonl", "val": "cluster_split_val_lg.jsonl",
              "test": "cluster_split_test_lg.jsonl"}
DUAL_TARGETS = "cluster_split_test_dual_targets.csv"
TOP_PROBS = 5

# Ocsai 2's recipe, as train_gemma3_270m_modal.py ran it for the open Gemma 3 270M weights
# (run ocsai2-gemma3-270m-main-xdoty-20260325-174717).
RECIPE = {"epochs": 2.0, "batch": 8, "accum": 2, "max_length": 384, "eval_steps": 500,
          "seed": 42, "loss": "ce"}
# Every model gets the non-thinking prompt, in training and in the readout. Gemma 3 and
# Gemma 4 E2B/E4B ignore the flag; Gemma 4 12B and Qwen 3.5 4B/9B would change their prompt.
CHAT_KWARGS = {"enable_thinking": False}

# Paper presets (`--models`). lr: Prime's ladder rungs (full 1e-5 / 5e-6, LoRA 2e-4 / 1e-4),
# except the 270M reference, which is Ocsai 2's. `freeze` applies to full fine-tunes only.
MODELS: dict[str, dict] = {
    # Ocsai 2's recipe on a T4 with fp16 AMP, but on this script's transformers 5 image. NOT the
    # validated reproduction of the .733 row: that ran on torch 2.6 / transformers 4.57.6
    # (train_gemma3_270m_modal.py, and Ocsai Prime's `fulldata` image).
    "gemma270m": dict(model="google/gemma-3-270m-it", method="full", lr=2e-5, gpu="T4",
                      precision="fp16", freeze=None,
                      variant="gemma-3-270m-it (full cross-lingual training)"),
    # the Apache-licensed successor to the 270M row
    "gemma4e2b": dict(model="google/gemma-4-E2B-it", method="full", lr=1e-5, gpu="A100-80GB",
                      freeze=r"per_layer|vision|audio",
                      variant="gemma-4-E2B-it (full fine-tune, per-layer embeddings frozen)"),
    "gemma4e2b_lora64": dict(model="google/gemma-4-E2B-it", method="lora64", lr=2e-4,
                             gpu="A100-80GB", variant="gemma-4-E2B-it (LoRA r64, alpha 128)"),
    # the attempt at GPT-4.1-mini (.825)
    "gemma4_12b_lora64": dict(model="google/gemma-4-12B-it", method="lora64", lr=1e-4, gpu="H100",
                              variant="gemma-4-12B-it (LoRA r64, alpha 128)"),
}


# ------------------------------------------------------------------ locating things
def ocsai_root() -> Path:
    """The ocsai-py checkout whose `ocsai/train/open_sft.py` runs (locally and in the image):
    `OCSAI_PY_ROOT`, else the installed `ocsai` package, else the nearest parent folder that
    holds it. Fails if none has the module, rather than mounting an older ocsai."""
    cands = []
    if os.environ.get("OCSAI_PY_ROOT"):
        cands.append(Path(os.environ["OCSAI_PY_ROOT"]).expanduser())
    spec = importlib.util.find_spec("ocsai")
    if spec and spec.submodule_search_locations:
        cands.append(Path(list(spec.submodule_search_locations)[0]).parent)
    cands += list(HERE.parents)
    for c in cands:
        if (c / "ocsai" / "train" / "open_sft.py").exists():
            return c.resolve()
    raise FileNotFoundError("No ocsai checkout with ocsai/train/open_sft.py found; set OCSAI_PY_ROOT")


def _open_sft():
    root = ocsai_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from ocsai.train import open_sft
    return open_sft


def paper_root() -> Path:
    """The ocsai-py checkout with the paper's data (`data/training/ocsai2`, git-ignored, so
    in the main checkout, not in worktrees) and `scripts/dual_target_eval.py`."""
    for p in HERE.parents:
        if (p / "data" / "training" / "ocsai2" / DATA_FILES["train"]).exists():
            return p
    raise FileNotFoundError("No parent folder holds data/training/ocsai2; pass --data-dir")


# ------------------------------------------------------------------ jobs (offline)
def parse_method(s: str) -> dict:
    """`full` -> {lora_r: 0}; `lora64` -> r 64, alpha 128; `lora64a64rs` -> alpha 64, rsLoRA."""
    if s == "full":
        return {"method": "full", "lora_r": 0, "lora_alpha": None, "use_rslora": False}
    m = re.fullmatch(r"lora(\d+)(?:a(\d+))?(rs)?", s)
    if not m or int(m.group(1)) <= 0:
        raise ValueError(f"method {s!r}: use 'full' or 'lora<r>[a<alpha>][rs]', e.g. lora64")
    r = int(m.group(1))
    return {"method": s, "lora_r": r, "lora_alpha": int(m.group(2)) if m.group(2) else 2 * r,
            "use_rslora": bool(m.group(3))}


# job.json fields that define a checkpoint: open_sft.IDENTITY_KEYS plus the paper's own.
EXTRA_IDENTITY = ("precision", "max_length", "max_test", "score_chunk")


def make_job(run: str, tag: str, *, max_train: int = 0, max_test: int = 0, epochs: float = 0.0,
             lr: float = 0.0, eval_steps: int = 0, save_steps: int = 0, gpu: str = "",
             dtype: str = "auto", score_chunk: int = 250) -> dict:
    if tag not in MODELS:
        raise ValueError(f"unknown model {tag!r}; choose from {sorted(MODELS)}")
    spec = MODELS[tag]
    m = parse_method(spec["method"])
    return {
        "run": run, "name": tag, "tag": tag, "model": spec["model"], "variant": spec["variant"],
        "gpu": gpu or spec["gpu"], **RECIPE, **m,
        "epochs": epochs or RECIPE["epochs"], "eval_steps": eval_steps or RECIPE["eval_steps"],
        "lr": lr or spec["lr"], "freeze": None if m["lora_r"] else spec.get("freeze"),
        "precision": spec.get("precision", "auto"), "dtype": dtype,
        "max_train": max_train or None, "max_test": max_test or None,
        # a full fine-tune's checkpoint is large (E2B: ~39 GB with Adam state): save less often
        "save_steps": save_steps or (500 if m["lora_r"] else 1000),
        "chat_template_kwargs": CHAT_KWARGS, "score_chunk": score_chunk,
    }


def output_name(job: dict) -> str:
    return f"ocsai2_lg_{job['tag']}_eval_weighted5.csv"


def is_smoke(job: dict) -> bool:
    return bool(job.get("max_train") or job.get("max_test"))


def read_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


# ------------------------------------------------------------------ paper output format
def _metrics(target, pred) -> dict | None:
    import numpy as np
    import pandas as pd
    v = pd.DataFrame({"t": target, "p": pred}).dropna()
    if len(v) < 3:
        return None
    err = v.p - v.t
    r = float(np.corrcoef(v.t, v.p)[0, 1]) if v.t.nunique() > 1 and v.p.nunique() > 1 else math.nan
    return {"n": int(len(v)), "pearson_r": round(r, 4),
            "rmse": round(float(np.sqrt((err ** 2).mean())), 4), "mae": round(float(err.abs().mean()), 4)}


def paper_outputs(test_rows: list[dict], pred, job: dict, info: dict, model_path: str,
                  counts: dict) -> tuple:
    """The eval CSV and metadata, in the format of evaluate_gemma3_270m_modal.py (the paper's
    `ocsai2_lg_gemma270m_xdoty_eval_weighted5.*`). `pred` is `open_sft.score_examples` output
    for `test_rows`, in order."""
    import numpy as np
    import pandas as pd
    if len(pred) != len(test_rows):
        raise ValueError(f"{len(pred)} predictions for {len(test_rows)} test rows")
    recs = []
    for ex in test_rows:
        msgs = ex["messages"]
        recs.append({"sys_msg": next(m["content"] for m in msgs if m["role"] == "system"),
                     "user_prompt": next(m["content"] for m in msgs if m["role"] == "user"),
                     "target": int(next(m["content"] for m in msgs if m["role"] == "assistant")) / 10})
    df = pd.DataFrame(recs)
    df["prediction"] = pred["top"].to_numpy()
    df["weighted_prediction"] = pred["weighted5"].round(4).to_numpy()
    df["confidence"] = pred["top5_mass"].round(4).to_numpy()
    df["language"] = df["user_prompt"].str.extract(r"LANGUAGE:\s*(\w+)", expand=False)
    df["task_type"] = df["user_prompt"].str.extract(r"TASK:\s*(\w+)", expand=False)

    overall = _metrics(df["target"], df["weighted_prediction"])
    by_language = {}
    groups = df.dropna(subset=["weighted_prediction", "language"]).groupby("language")
    for lang, g in sorted(groups, key=lambda x: -len(x[1])):
        if len(g) < 5:
            continue
        r = float(np.corrcoef(g["target"], g["weighted_prediction"])[0, 1]) \
            if g["target"].nunique() > 1 and g["weighted_prediction"].nunique() > 1 else math.nan
        by_language[lang] = {"r": round(r, 4), "n": int(len(g))}
    keep = ("base_model", "transformers", "torch", "precision", "weights_dtype", "lora_r", "lora_alpha",
            "use_rslora", "freeze", "params_trainable", "params_total", "n_train", "n_val",
            "global_steps", "best_eval_loss", "best_step", "best_epoch", "best_is_final", "scored_with",
            "truncation", "chat_template_kwargs", "resumed_from")
    metadata = {
        "model_id": model_path,
        "base_model": job["model"],
        "training_data": f"data/training/ocsai2/{DATA_FILES['train']} ({counts['train']:,} examples)",
        "validation_data": f"data/training/ocsai2/{DATA_FILES['val']} ({counts['val']:,} examples)",
        "test_data": f"data/training/ocsai2/{DATA_FILES['test']} ({counts['test']:,} examples)",
        "model_variant": job["variant"],
        "ocsai_version": "2.0",
        "suffix": f"ocsai2-{job['tag']}",
        "date": datetime.now(timezone.utc).date().isoformat(),
        "evaluation": f"weighted@{TOP_PROBS} (top {TOP_PROBS} log probabilities, probability-weighted mean)",
        "results": {
            "overall": {"r": overall["pearson_r"], "rmse": overall["rmse"], "mae": overall["mae"],
                        "mean_confidence": round(float(df["confidence"].mean()), 3),
                        "n": overall["n"]} if overall else None,
            "by_language": by_language,
        },
        "notes": ("Open-weight model trained and scored on Modal with ocsai.train.open_sft "
                  "(reviews/ocsai2/scripts/train_open_ladder_modal.py). Prediction columns and "
                  "metrics are aligned to the standard OCSAI 2 evaluation outputs: prediction = "
                  "top-1 of the 41 candidates 1.0-5.0, weighted_prediction = weighted@5, "
                  "confidence = absolute probability of the top 5 candidates. Checkpoint chosen "
                  "by lowest val loss. " + ("SMOKE RUN: reduced train or test rows. "
                                            if is_smoke(job) else "")),
        "training": {"job": {k: v for k, v in job.items() if k not in ("run",)},
                     **{k: info.get(k) for k in keep}},
    }
    return df, metadata


# ------------------------------------------------------------------ one job, end to end
def run_job(job: dict, runs_root: Path, data_dir: Path, commit=lambda: None,
            callbacks: list | None = None) -> dict:
    """Train, select on val, score the test set in committed chunks, and write the paper's
    CSV + metadata and (last) run_summary.json under `runs_root/<run>/<tag>/`. Restart-safe:
    call it again with the same job to resume. `commit` persists the volume (Modal's
    `volume.commit`); `callbacks` are extra TrainerCallbacks (tests)."""
    import pandas as pd
    sft = _open_sft()
    root = runs_root / job["run"] / job["name"]
    out, ev = root / "out", root / "eval"
    parts = ev / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    keys = sft.IDENTITY_KEYS + EXTRA_IDENTITY

    def beat():
        sft.write_heartbeat(root / "heartbeat.json")

    saved = root / "job.json"
    if saved.exists():
        diff = sft.job_mismatch(json.loads(saved.read_text()), job, keys)
        if diff:
            raise RuntimeError(f"{job['name']}: {root} belongs to a different job ({diff}); use a new --run")
    saved.write_text(json.dumps(job, indent=1))
    beat()
    commit()

    t0 = time.time()
    res = sft.train(data_dir / DATA_FILES["train"], data_dir / DATA_FILES["val"], out,
                    model_id=job["model"], epochs=job["epochs"], learning_rate=job["lr"],
                    batch_size=job["batch"], grad_accum=job["accum"], max_length=job["max_length"],
                    seed=job["seed"], loss=job["loss"], max_train=job["max_train"],
                    lora_r=job["lora_r"], lora_alpha=job["lora_alpha"], use_rslora=job["use_rslora"],
                    freeze=job["freeze"], dtype=job["dtype"], precision=job["precision"],
                    chat_template_kwargs=job["chat_template_kwargs"], eval_steps=job["eval_steps"],
                    save_steps=job["save_steps"], resume=True, score_best=True,
                    callbacks=[sft.commit_callback(commit, beat), *(callbacks or [])])
    commit()
    train_s = time.time() - t0

    test_rows = read_jsonl(data_dir / DATA_FILES["test"], job["max_test"])
    chunk = job["score_chunk"]
    t1, preds = time.time(), []
    for i, start in enumerate(range(0, len(test_rows), chunk)):
        part = parts / f"part-{i:05d}.csv"
        rows = test_rows[start:start + chunk]
        if part.exists():
            p = pd.read_csv(part)
            if len(p) == len(rows):
                preds.append(p)
                continue
        p = sft.score_examples(res["model"], res["tokenizer"], res["device"], [r["messages"] for r in rows],
                               chat_template_kwargs=job["chat_template_kwargs"])
        p.to_csv(part.with_suffix(".tmp"), index=False)
        part.with_suffix(".tmp").rename(part)  # a part is either whole or absent
        preds.append(p)
        beat()
        commit()
        print(f"scored rows {start}-{start + len(rows) - 1} of {len(test_rows)}", flush=True)
    score_s = time.time() - t1

    counts = {k: sum(1 for line in open(data_dir / f, encoding="utf-8") if line.strip())
              for k, f in DATA_FILES.items()}
    info = {k: v for k, v in res["info"].items() if k != "log_history"}
    df, meta = paper_outputs(test_rows, pd.concat(preds, ignore_index=True), job, info,
                             str(Path(info["best_model_dir"] or out)), counts)
    name = output_name(job)
    df.to_csv(ev / name, index=False)
    (ev / name.replace(".csv", ".metadata.json")).write_text(json.dumps(meta, indent=2))
    info.update(scoring_seconds=round(score_s, 1), wall_seconds_train=round(train_s, 1))
    (out / "run_summary.json").write_text(json.dumps({"job": job, **info}, indent=1, default=str))
    commit()
    return json.loads(json.dumps({"name": job["name"], "overall": meta["results"]["overall"],
                                  "info": info}, default=str))


# ------------------------------------------------------------------ local: after collect
def results_paths(job: dict, results_dir: Path) -> dict[str, Path]:
    d = results_dir / "smoke" if is_smoke(job) else results_dir
    name = output_name(job)
    return {"csv": d / name, "metadata": d / name.replace(".csv", ".metadata.json"),
            "dual": d / name.replace("_eval_", "_dual_eval_", 1)}


def dual_target_steps(paths: dict[str, Path], data_dir: Path, repo_root: Path) -> None:
    """Run the paper's dual-target eval and metadata finalisation, as
    evaluate_gemma3_270m_modal.py did after its download."""
    import subprocess
    subprocess.run([sys.executable, str(repo_root / "scripts" / "dual_target_eval.py"),
                    "--eval", str(paths["csv"]), "--dual-targets", str(data_dir / DUAL_TARGETS),
                    "--output", str(paths["dual"]), "--pred-col", "weighted_prediction"], check=True)
    subprocess.run([sys.executable, str(HERE.with_name("finalize_ocsai2_metadata.py")),
                    "--metadata", str(paths["metadata"]), "--dual-eval", str(paths["dual"]),
                    "--pred-col", "weighted_prediction"], check=True)


def _plan_cli(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="train_open_ladder_modal.py plan")
    ap.add_argument("--run", default="plan")
    ap.add_argument("--models", default="gemma4e2b")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-test", type=int, default=0)
    a = ap.parse_args(argv)
    for tag in a.models.split(","):
        job = make_job(a.run, tag, max_train=a.max_train, max_test=a.max_test)
        print(json.dumps(job, indent=1))
        print(f"-> data/results/{'smoke/' if is_smoke(job) else ''}{output_name(job)}\n")
    return 0


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "plan":
    raise SystemExit(_plan_cli(sys.argv[2:]))


# ---------------------------------------------------------------- Modal (launch only)
import modal  # noqa: E402  (everything above runs without Modal installed)

app = modal.App("ocsai2-open-ladder")
runs = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])
_OCSAI = ocsai_root() / "ocsai"
# transformers 5 (Gemma 4 needs it), pinned to the versions ocsai-py's tests/train passed with
# (2026-12-15). Only the four files of the trainer go in, not the whole ocsai package.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", "transformers==5.27.1", "peft==0.22.0", "accelerate==1.16.0",
                 "sentencepiece>=0.2", "jinja2>=3.1", "pandas>=2.2", "numpy>=1.26")
    .add_local_file(str(_OCSAI / "__init__.py"), "/root/ocsai/__init__.py")
    .add_local_file(str(_OCSAI / "train" / "__init__.py"), "/root/ocsai/train/__init__.py")
    .add_local_file(str(_OCSAI / "train" / "splits.py"), "/root/ocsai/train/splits.py")
    .add_local_file(str(_OCSAI / "train" / "open_sft.py"), "/root/ocsai/train/open_sft.py")
)


@app.function(image=image, gpu="A100-80GB", timeout=8 * 3600, retries=0, volumes={"/runs": runs},
              secrets=[hf_secret])
def train_and_eval(job: dict) -> dict:
    os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", os.environ.get("HF_TOKEN", ""))
    os.environ.setdefault("OCSAI_PY_ROOT", "/root")
    runs.reload()
    return run_job(job, Path("/runs"), Path("/runs/data"), runs.commit)


def _read_json(path: str) -> dict | None:
    try:
        return json.loads(b"".join(runs.read_file(path)))
    except Exception:  # missing (or mid-write)
        return None


def _status(run: str) -> tuple[set[str], dict[str, float], dict[str, dict]]:
    """Per job folder of this run: done (run_summary.json present), last heartbeat, job.json."""
    done, beats, saved = set(), {}, {}
    try:
        entries = runs.listdir(f"/{run}")
    except Exception:  # no such folder yet
        return done, beats, saved
    for e in entries:
        name = Path(e.path).name
        try:
            files = {Path(f.path).name for f in runs.listdir(f"/{run}/{name}/out")}
        except Exception:
            files = set()
        if "run_summary.json" in files:
            done.add(name)
        hb = _read_json(f"/{run}/{name}/heartbeat.json")
        if hb:
            beats[name] = hb["t"]
        jb = _read_json(f"/{run}/{name}/job.json")
        if jb:
            saved[name] = jb
    return done, beats, saved


@app.local_entrypoint()
def main(run: str, models: str = "gemma4e2b", max_train: int = 0, max_test: int = 0,
         epochs: float = 0.0, lr: float = 0.0, eval_steps: int = 0, save_steps: int = 0,
         gpu: str = "", dtype: str = "auto", max_hours: float = 8.0, data_dir: str = "",
         ignore_heartbeat: bool = False):
    """Upload the lg data, spawn every job that is not done or running, and return. Relaunch
    the same command to resume. `max_hours` is each call's hard timeout (the cost cap per
    job). `ignore_heartbeat` respawns jobs whose heartbeat is fresh: only after
    `modal app list` shows their app has stopped."""
    sft = _open_sft()
    data = Path(data_dir).expanduser() if data_dir else paper_root() / "data" / "training" / "ocsai2"
    jobs = [make_job(run, t, max_train=max_train, max_test=max_test, epochs=epochs, lr=lr,
                     eval_steps=eval_steps, save_steps=save_steps, gpu=gpu, dtype=dtype)
            for t in models.split(",")]
    done, beats, saved = _status(run)
    for j in jobs:
        diff = sft.job_mismatch(saved[j["name"]], j, sft.IDENTITY_KEYS + EXTRA_IDENTITY) \
            if j["name"] in saved else []
        if diff:
            raise SystemExit(f"{j['name']}: /{run}/{j['name']} was made by a different job ({diff}); "
                             "use a new --run")
    todo, alive = sft.pending(jobs, done, {} if ignore_heartbeat else beats)
    if todo:  # same files every time; running jobs read them only at start
        with runs.batch_upload(force=True) as up:
            for f in (*DATA_FILES.values(), DUAL_TARGETS):
                up.put_file(str(data / f), f"/data/{f}")
    print(f"run {run}: {len(jobs)} jobs, {len(done & {j['name'] for j in jobs})} done, "
          f"{len(alive)} still running ({', '.join(alive) or '-'}), spawning {len(todo)}", flush=True)
    for j in todo:
        fn = train_and_eval.with_options(gpu=j["gpu"], timeout=int(max_hours * 3600))
        call = fn.spawn(j)
        print(f"  {j['name']}: {j['model']} {j['method']} on {j['gpu']}, hard cap {max_hours} h; "
              f"call {call.object_id}", flush=True)
    print("this client can exit now; relaunch the same command to resume", flush=True)


@app.local_entrypoint()
def collect(run: str, models: str = "gemma4e2b", results_dir: str = "", data_dir: str = "",
            dual: bool = True, force: bool = False):
    """Copy each finished job's eval CSV, metadata, train_info.json and run_summary.json from
    the volume (no GPU), then run the dual-target eval and metadata finalisation."""
    root = paper_root()
    data = Path(data_dir).expanduser() if data_dir else root / "data" / "training" / "ocsai2"
    res_dir = Path(results_dir).expanduser() if results_dir else root / "data" / "results"
    done, _, saved = _status(run)
    for tag in models.split(","):
        if tag not in done:
            print(f"{tag}: not finished in /{run}; skipped")
            continue
        job = saved[tag]
        paths = results_paths(job, res_dir)
        if not force and any(p.exists() for p in paths.values()):
            raise SystemExit(f"{tag}: {paths['csv'].parent} already has its results; --force replaces them")
        paths["csv"].parent.mkdir(parents=True, exist_ok=True)
        name = output_name(job)
        for remote, local in ((f"eval/{name}", paths["csv"]),
                              (f"eval/{name.replace('.csv', '.metadata.json')}", paths["metadata"])):
            with open(local, "wb") as fh:
                for chunk in runs.read_file(f"/{run}/{tag}/{remote}"):
                    fh.write(chunk)
        extra = paths["csv"].parent / "open-ladder" / run / tag
        extra.mkdir(parents=True, exist_ok=True)
        for f in ("train_info.json", "run_summary.json"):
            with open(extra / f, "wb") as fh:
                for chunk in runs.read_file(f"/{run}/{tag}/out/{f}"):
                    fh.write(chunk)
        print(f"{tag} -> {paths['csv']}")
        if dual:
            dual_target_steps(paths, data, root)
