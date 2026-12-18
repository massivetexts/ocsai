"""Offline tests for train_open_ladder_modal.py. No Modal call: the `plan` CLI runs without
Modal installed, and the Modal-decorated module is imported with a stub `modal`, so the job
the container would run (`run_job`) runs here, on CPU, on a tiny random Gemma 3 and the first
rows of the real lg files. Its CSV then goes through the paper's own dual_target_eval.py and
finalize_ocsai2_metadata.py.

Needs ocsai with the `train` extra (ocsai.train.open_sft), the Gemma 3 tokenizer in the HF
cache, and the ocsai-py checkout's data/training/ocsai2; the training tests skip otherwise.

    cd ~/workprojects/ocs/ocsai-py
    uv run --extra train --with pytest pytest reviews/ocsai2/scripts/tests
"""

import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "train_open_ladder_modal.py"


def _stub_modal():
    class Chain:
        def __getattr__(self, name):
            return lambda *a, **k: self

    class App:
        def __init__(self, *a, **k):
            pass

        def function(self, **k):
            return lambda f: f

        def local_entrypoint(self):
            return lambda f: f

    m = types.ModuleType("modal")
    m.App = App
    m.Image = types.SimpleNamespace(debian_slim=lambda **k: Chain())
    m.Volume = types.SimpleNamespace(from_name=lambda *a, **k: types.SimpleNamespace(
        commit=lambda: None, reload=lambda: None))
    m.Secret = types.SimpleNamespace(from_name=lambda *a, **k: None)
    return m


@pytest.fixture()
def L(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", _stub_modal())
    spec = importlib.util.spec_from_file_location("train_open_ladder_modal", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_plan_cli_runs_without_modal():
    out = subprocess.run([sys.executable, str(SCRIPT), "plan", "--models", "gemma4e2b,gemma4_12b_lora64"],
                         capture_output=True, text=True, check=True)
    assert "data/results/ocsai2_lg_gemma4e2b_eval_weighted5.csv" in out.stdout
    assert "ocsai2_lg_gemma4_12b_lora64_eval_weighted5.csv" in out.stdout
    smoke = subprocess.run([sys.executable, str(SCRIPT), "plan", "--max-train", "400"],
                           capture_output=True, text=True, check=True)
    assert "data/results/smoke/" in smoke.stdout


def test_jobs(L):
    e2b = L.make_job("r", "gemma4e2b")
    assert (e2b["epochs"], e2b["batch"], e2b["accum"], e2b["eval_steps"]) == (2.0, 8, 2, 500)
    assert e2b["lora_r"] == 0 and e2b["freeze"] and e2b["save_steps"] == 1000
    assert e2b["chat_template_kwargs"] == {"enable_thinking": False}
    big = L.make_job("r", "gemma4_12b_lora64")
    assert (big["lora_r"], big["lora_alpha"], big["freeze"], big["save_steps"]) == (64, 128, None, 500)
    assert L.make_job("r", "gemma270m")["precision"] == "fp16"
    assert L.parse_method("lora256a256rs") == {"method": "lora256a256rs", "lora_r": 256,
                                               "lora_alpha": 256, "use_rslora": True}
    with pytest.raises(ValueError):
        L.make_job("r", "llama")
    with pytest.raises(ValueError):
        L.parse_method("qlora8")
    smoke = L.make_job("r", "gemma4e2b", max_train=400)
    assert L.is_smoke(smoke) and not L.is_smoke(e2b)
    assert L.results_paths(smoke, Path("res"))["csv"] == Path("res/smoke/ocsai2_lg_gemma4e2b_eval_weighted5.csv")
    assert L.results_paths(e2b, Path("res"))["dual"].name == "ocsai2_lg_gemma4e2b_dual_eval_weighted5.csv"


def test_the_image_mounts_the_ocsai_with_open_sft(L):
    assert (L.ocsai_root() / "ocsai" / "train" / "open_sft.py").exists()


# ------------------------------------------------------------- the container's job, offline
@pytest.fixture()
def tiny_job(L, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer, Gemma3ForCausalLM, Gemma3TextConfig
    monkeypatch.setenv("OCSAI_TRAIN_DEVICE", "cpu")
    tok = None
    for repo in ("google/gemma-3-270m-it", "unsloth/gemma-3-270m-it"):
        try:
            tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
            break
        except Exception:
            continue
    if tok is None:
        pytest.skip("no Gemma 3 tokenizer in the local Hugging Face cache")
    try:
        real = L.paper_root() / "data" / "training" / "ocsai2"
    except FileNotFoundError:
        pytest.skip("no data/training/ocsai2 above this script")
    torch.manual_seed(0)
    cfg = Gemma3TextConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                           num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                           head_dim=8, max_position_embeddings=1024, sliding_window=64)
    base = tmp_path / "base"
    Gemma3ForCausalLM(cfg).save_pretrained(base)
    tok.save_pretrained(base)
    data = tmp_path / "data"
    data.mkdir()
    for key, n in (("train", 16), ("val", 6), ("test", 40)):
        with open(real / L.DATA_FILES[key], encoding="utf-8") as f:
            lines = [next(f) for _ in range(n)]
        (data / L.DATA_FILES[key]).write_text("".join(lines), encoding="utf-8")
    (data / L.DUAL_TARGETS).write_bytes((real / L.DUAL_TARGETS).read_bytes())
    monkeypatch.setitem(L.MODELS, "tiny", dict(model=str(base), method="full", lr=1e-3, gpu="T4",
                                               freeze=None, variant="tiny random Gemma 3 (test)"))
    job = L.make_job("t", "tiny", max_test=30, eval_steps=4, save_steps=4, epochs=1.0, score_chunk=12)
    job.update(batch=2, accum=1)  # 16 rows -> 8 optimizer steps
    return job, data, tmp_path / "runs", real


def test_job_end_to_end_in_the_paper_format(L, tiny_job, tmp_path):
    job, data, runs, real = tiny_job
    commits = []
    out = L.run_job(job, runs, data, lambda: commits.append(1))
    root = runs / "t" / "tiny"
    assert out["overall"]["n"] == 30 and commits
    assert (root / "out" / "run_summary.json").exists()
    assert sorted(p.name for p in (root / "eval" / "parts").iterdir()) == [
        "part-00000.csv", "part-00001.csv", "part-00002.csv"]

    import pandas as pd
    csv = root / "eval" / "ocsai2_lg_tiny_eval_weighted5.csv"
    df = pd.read_csv(csv)
    reference = L.paper_root() / "data" / "results" / "ocsai2_lg_gemma270m_xdoty_eval_weighted5.csv"
    cols = ["sys_msg", "user_prompt", "target", "prediction", "weighted_prediction", "confidence",
            "language", "task_type"]
    assert list(df.columns) == cols
    if reference.exists():
        assert list(pd.read_csv(reference, nrows=1).columns) == cols
    assert len(df) == 30 and df.prediction.between(1, 5).all() and df.confidence.between(0, 1).all()
    meta = json.loads((root / "eval" / "ocsai2_lg_tiny_eval_weighted5.metadata.json").read_text())
    ref_meta = reference.with_name(reference.name.replace(".csv", ".metadata.json"))
    if ref_meta.exists():
        missing = set(json.loads(ref_meta.read_text())) - set(meta) - {"dual_target"}
        assert not missing  # every key the paper's existing row has (dual_target comes later)
    assert meta["results"]["overall"]["n"] == 30
    assert meta["training"]["scored_with"]

    # the paper's own scripts, unchanged, on the output (as collect runs them)
    results = tmp_path / "results"
    paths = L.results_paths(job, results)
    paths["csv"].parent.mkdir(parents=True)
    paths["csv"].write_bytes(csv.read_bytes())
    paths["metadata"].write_bytes((root / "eval" / "ocsai2_lg_tiny_eval_weighted5.metadata.json").read_bytes())
    L.dual_target_steps(paths, data, L.paper_root())
    dual = pd.read_csv(paths["dual"])
    assert len(dual) == 30 and dual.cluster_target.notna().all()  # every row matched by content
    fin = json.loads(paths["metadata"].read_text())
    assert set(fin["dual_target"]) == {"vs_cluster_averaged", "vs_original_per_language"}


def test_job_resumes_after_a_crash_and_reuses_scored_chunks(L, tiny_job):
    from transformers import TrainerCallback
    job, data, runs, _ = tiny_job
    root = runs / "t" / "tiny"

    class Killed(Exception):
        pass

    class DieAt6(TrainerCallback):  # the container stops mid-training
        def on_step_end(self, args, state, control, **kw):
            if state.global_step == 6:
                raise Killed

    with pytest.raises(Killed):
        L.run_job(job, runs, data, callbacks=[DieAt6()])
    assert json.loads((root / "job.json").read_text())["name"] == "tiny"
    assert (root / "heartbeat.json").exists()
    out = L.run_job(job, runs, data)
    assert out["info"]["resumed_from"].endswith("checkpoint-4")
    assert out["info"]["global_steps"] == 8

    # a crash during scoring: chunk 0 is kept, chunk 1 lost; the relaunch rescores only chunk 1
    parts = root / "eval" / "parts"
    kept = (parts / "part-00000.csv").stat().st_mtime_ns
    (parts / "part-00001.csv").unlink()
    (root / "out" / "run_summary.json").unlink()
    L.run_job(job, runs, data)
    assert (parts / "part-00000.csv").stat().st_mtime_ns == kept
    assert (parts / "part-00001.csv").exists()

    with pytest.raises(RuntimeError, match="different job"):
        L.run_job(dict(job, lr=5e-4), runs, data)
