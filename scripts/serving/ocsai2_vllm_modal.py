"""Serve the open Ocsai 2 models (Gemma 4 12B and Qwen 3.5 9B, LoRA r64, run appb-20261217) on
Modal with vLLM, scaled to zero, with the paper eval's weighted@5 readout.

Run end to end on 2026-12-18 (results: reports/2026-12-18-ocsai2-open-serving.md). The steps:

    S=scripts/serving/ocsai2_vllm_modal.py
    # 1. merge each LoRA adapter into its base (CPU container; writes /models/<model>/bf16)
    modal run $S::merge --model gemma4_12b
    modal run $S::merge --model qwen35_9b
    # 2. 8-bit and 4-bit copies (llm-compressor; fp8 is data-free, w4a16 is GPTQ on Ocsai prompts)
    modal run $S::quantize --model gemma4_12b --scheme fp8
    modal run $S::quantize --model gemma4_12b --scheme w4a16
    # 3. a reference score with transformers on the merged bf16 weights (the eval's own code),
    #    then the quantized variant on vLLM against it, on the same rows
    modal run $S::reference --model gemma4_12b --n 500
    modal run $S::parity --model gemma4_12b --scheme fp8 --n 500
    # 4. deploy the server (env vars pick the GPU, variant, snapshot and idle window; see below)
    OCSAI_VARIANT=gemma4_12b/fp8 OCSAI_GPU=L4 modal deploy $S
    # 5. measure (scripts/serving/bench_serving.py), then stop:  modal app stop ocsai2-serve

Serving OCS (recommended on 2026-12-18; see the report, section 7). Two apps, one per model,
each scaling to zero on its own (separate state Dict and reconcile cron, shared volumes):

    # `ocsai2`: the all-data fine-tune, run all-g12b-lr3e5-20261218 (10,674 steps, lr 3e-5, all
    # 174,842 rows), merged and fp8 on 2026-12-18 at /store/gemma4_12b_all/fp8 (parity with its
    # bf16 transformers reference on 500 in-sample rows: r .998, RMSE .043, top-1 93.8%;
    # reports/serving/parity_gemma4_12b_all_fp8_n500_seed0.json)
    OCSAI_APP=ocsai2-serve OCSAI_VARIANT=gemma4_12b_all/fp8 OCSAI_GPU=L4 OCSAI_SNAPSHOT=0 \
      OCSAI_SCALEDOWN_S=300 modal deploy $S
    # `ocsai2-paper` and `ocsai2-paper-xs`: the split-only run appb-20261217 (train split, best
    # step 9500), merged and fp8 on 2026-12-18 at /store/gemma4_12b/fp8 (rarely used: 1 container)
    OCSAI_APP=ocsai2-serve-paper OCSAI_VARIANT=gemma4_12b/fp8 OCSAI_GPU=L4 OCSAI_SNAPSHOT=0 \
      OCSAI_SCALEDOWN_S=300 OCSAI_MAX_CONTAINERS=1 modal deploy $S

Self-hosting a finished model from a path or a Hugging Face id (one command; see
docs/self-hosting-ocsai2.md):

    OCSAI_MODEL=<hf-org>/<model> modal deploy scripts/serving/ocsai2_vllm_modal.py

Deploy-time settings (environment variables read when the app is deployed; parsed by
`ocsai.serving.state.deploy_settings`):

- `OCSAI_VARIANT` (default `gemma4_12b/fp8`): `<model>/<bf16|fp8|w4a16>`, a folder on the volume.
  It is also the label the server reports, which OCS puts in its cache key.
- `OCSAI_MODEL` (default empty): load from a path (`/store/...`) or a Hugging Face id instead of
  the volume folder. Setting it also defaults `OCSAI_SERVE_ONLY=1` and `OCSAI_SNAPSHOT=0`, and the
  variant label to the model's name. `OCSAI_MODEL_REVISION` pins a Hub revision;
  `OCSAI_HF_SECRET` names a Modal secret holding `HF_TOKEN` for a gated or private repo;
  `OCSAI_CHAT_TEMPLATE_KWARGS` (JSON) overrides `serving_info.json`'s chat template arguments.
- `OCSAI_SERVE_ONLY` (default 0, or 1 with `OCSAI_MODEL`): leave out merge / quantize /
  reference / profile_engine, which need Peter's training volume `ocsai2-open-ladder`.
- `OCSAI_GPU` (default `L4`): any Modal GPU name. bf16 Gemma 12B needs 48 GB (L40S, A100).
- `OCSAI_SCALEDOWN_S` (default 300): idle seconds before a container stops (Modal: 2 s to 1 h).
- `OCSAI_SNAPSHOT` (default 1): CPU + GPU memory snapshots (GPU snapshots are alpha on Modal; on
  2026-12-18 they restored in 13-23 s but only on 4 of 34 cold starts, so deploy with 0 for now).
- `OCSAI_MEMORY_MB` (default 0 = 32 GiB with snapshots, 48 GiB for bf16, 16 GiB without).
- `OCSAI_WARM_CRON` (default empty = off): e.g. `0 8 * * 1-5|0 18 * * 1-5` holds one warm
  container from the first cron to the second (timezone `OCSAI_WARM_TZ`, default America/Denver).
  Do not combine it with /wake windows: the reconcile cron would end the pool when a window ends.
- `OCSAI_APP` (default `ocsai2-serve`): the app name, so a no-snapshot copy can sit beside it.
- `OCSAI_MAX_CONTAINERS` (default 2): a ceiling on parallel GPU containers (a spend guard).
- `OCSAI_EXPECTED_COLD_S` (default 120): the cold start /status counts down from.
- `OCSAI_MAX_WAKE_MINUTES` (default and ceiling 180): the longest /wake window.
- `OCSAI_STORE_VOLUME` / `OCSAI_CACHE_VOLUME` (defaults `ocsai2-serving` / `ocsai2-serving-cache`).
- `OCSAI_PROXY_AUTH` (default 1): Modal proxy auth on both web endpoints. `0` is for a
  short-lived test with synthetic rows only; never deploy with it.

HTTPS interface (behind Modal proxy auth: `Modal-Key` / `Modal-Secret` headers):

- `Scorer.web` (URL `https://<workspace>--<app>-scorer-web.modal.run`): `POST /score` with
  `{"rows": [{"system", "user"}, ...]}` (and optionally `"all_candidates": true`) and
  `GET /ping`, as in `ocsai/serving/http_app.py`. Each score has `score_5` / `confidence_5`
  (weighted@5 on the 1.0-5.0 scale and its confidence, defined as in ocsai-py's GPT logprob
  scoring), `top` / `top_confidence`, `top5` (the five candidates weighted@5 averages, with
  log-probabilities) and the paper eval's columns; with `all_candidates`, all 41 `candidates`.
  The first call after an idle window waits for a cold start (1.5-2 min on an L4).
- `control` (URL `https://<workspace>--<app>-control.modal.run`, CPU only): `GET /status`
  (cold / warming / ready with an ETA, read from container heartbeats; never starts a GPU),
  `POST /wake {"minutes": 0-180}`, `POST /sleep`, `POST /reconcile`.
- `reconcile` (cron, every 5 min): ends passed wake windows; with none open, keeps
  `min_containers` at 0, so every path returns to scale-to-zero.

Modal-client interface: `Scorer.score(messages_list)` and `Scorer.ping()`, as before.
"""

import json
import os
import sys
import time
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root")  # in the container: /root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ocsai.serving.state import deploy_settings  # noqa: E402  (pure; no Modal or vLLM import)

S = deploy_settings(os.environ)
APP_NAME = S["app"]
VARIANT = S["variant"]
MODEL_SOURCE = S["model"]
GPU = S["gpu"]
SCALEDOWN_S = S["scaledown_s"]
SNAPSHOT = S["snapshot"]
WARM_CRON = S["warm_cron"]
WARM_TZ = S["warm_tz"]
MAX_CONTAINERS = S["max_containers"]
MEMORY_MB = S["memory_mb"]  # 0: the defaults below
PROXY_AUTH = S["proxy_auth"]  # on unless OCSAI_PROXY_AUTH=0 (test-only)
SERVE_ONLY = S["serve_only"]

MODELS = {
    "gemma4_12b": {"base": "google/gemma-4-12B-it", "adapter": "/appb-20261217/gemma4_12b_lora64/out/model-best",
                   "train_info": "/appb-20261217/gemma4_12b_lora64/out/train_info.json"},
    "qwen35_9b": {"base": "Qwen/Qwen3.5-9B", "adapter": "/appb-20261217/qwen35_9b_lora64/out/model-best",
                  "train_info": "/appb-20261217/qwen35_9b_lora64/out/train_info.json"},
}
# Never quantized: the LM head, the vision / audio towers and projectors (unused for text), and
# Qwen 3.5's tiny linear-attention gate projections (32 outputs; too narrow for the 4-bit kernels).
QUANT_IGNORE = ["lm_head", "re:.*(vision|audio|visual|multi_modal_projector|embed_vision|embed_audio).*",
                "re:.*in_proj_a$", "re:.*in_proj_b$"]

# The container re-imports this file without the deploy shell's environment: pass the settings in.
SETTINGS_ENV = {k: v for k, v in os.environ.items() if k.startswith("OCSAI_")}
SETTINGS_ENV.update({"OCSAI_APP": APP_NAME, "OCSAI_VARIANT": VARIANT, "OCSAI_GPU": GPU,
                     "OCSAI_SCALEDOWN_S": str(SCALEDOWN_S), "OCSAI_SNAPSHOT": "1" if SNAPSHOT else "0",
                     "OCSAI_MAX_CONTAINERS": str(MAX_CONTAINERS), "OCSAI_PROXY_AUTH": "1" if PROXY_AUTH else "0"})

app = modal.App(APP_NAME)
store = modal.Volume.from_name(S["store_volume"], create_if_missing=True)  # merged / quantized
cache = modal.Volume.from_name(S["cache_volume"], create_if_missing=True)  # HF + vLLM caches
# heartbeats of the Scorer containers and the wake window (see ocsai/serving/state.py)
state = modal.Dict.from_name(f"{APP_NAME}-state", create_if_missing=True)
if not SERVE_ONLY:
    ladder = modal.Volume.from_name("ocsai2-open-ladder")                   # adapters + data (read)
    hf_secret = modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])
    _tool = app.function
else:  # a serve-only deploy leaves out the build tools (they need Peter's training volume)
    ladder = hf_secret = None

    def _tool(**_kw):
        return lambda f: f
_serve_secrets = [modal.Secret.from_name(S["hf_secret"])] if S["hf_secret"] else []

_OCSAI_FILES = ["__init__.py", "train/__init__.py", "train/splits.py", "train/open_sft.py",
                "serving/__init__.py", "serving/readout.py", "serving/http_app.py", "serving/state.py"]
_CONTROL_FILES = ["__init__.py", "serving/__init__.py", "serving/state.py"]


def _with_ocsai(image: modal.Image, files=_OCSAI_FILES) -> modal.Image:
    for f in files:
        image = image.add_local_file(str(ROOT / "ocsai" / f), f"/root/ocsai/{f}")
    return image


# The trainer's pins (merge and the transformers reference readout match the eval exactly).
train_image = _with_ocsai(
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", "transformers==5.27.1", "peft==0.22.0", "accelerate==1.16.0",
                 "sentencepiece>=0.2", "jinja2>=3.1", "pandas>=2.2", "numpy>=1.26", "huggingface_hub")
    .env({"HF_HOME": "/cache/hf"}))

quant_image = _with_ocsai(
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("llmcompressor==0.16.0", "pandas>=2.2", "datasets", "sentencepiece>=0.2", "jinja2>=3.1")
    .env({"HF_HOME": "/cache/hf"}))

vllm_image = _with_ocsai(
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.35.0", "pandas>=2.2", "fastapi[standard]")
    .env({"HF_HOME": "/cache/hf", "VLLM_CACHE_ROOT": "/cache/vllm", "TORCHINDUCTOR_COMPILE_THREADS": "1",
          "VLLM_SERVER_DEV_MODE": "1",
          # temperature 0, one token: no need for FlashInfer's sampler, whose JIT build took minutes
          # on every fresh container; any other FlashInfer JIT output is cached on the volume
          "VLLM_USE_FLASHINFER_SAMPLER": "0", "FLASHINFER_WORKSPACE_BASE": "/cache/flashinfer"}))

# the control endpoint and the reconcile cron: CPU only, never a GPU
control_image = _with_ocsai(modal.Image.debian_slim(python_version="3.12").uv_pip_install("fastapi[standard]"),
                            _CONTROL_FILES)


def _read_json(p: str | Path) -> dict:
    return json.loads(Path(p).read_text())


# ------------------------------------------------------------------ 1. merge (CPU)
@_tool(image=train_image, cpu=8, memory=65536, timeout=3600, volumes={"/ladder": ladder, "/store": store,
              "/cache": cache}, secrets=[hf_secret])
def merge(model: str = "gemma4_12b", adapter: str = "", train_info: str = "", base: str = "") -> dict:
    """Merge the LoRA adapter into its base in bf16, exactly as training loaded the base
    (`open_sft.load_model`), and write /store/<model>/bf16 with the adapter's tokenizer and chat
    template, the base's processor files, and serving_info.json.

    A model not in MODELS (e.g. the all-data run) needs no code change: pass its paths on the
    ladder volume, e.g. `--model gemma4_12b_all --adapter /<run>/out/model-best
    --train-info /<run>/out/train_info.json --base google/gemma-4-12B-it`."""
    import shutil

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel

    from ocsai.train.open_sft import load_model

    spec = dict(MODELS.get(model, {}))
    spec.update({k: v for k, v in (("adapter", adapter), ("train_info", train_info), ("base", base)) if v})
    missing = [k for k in ("base", "adapter", "train_info") if not spec.get(k)]
    if missing:
        raise ValueError(f"{model} is not in MODELS: pass --{' --'.join(m.replace('_', '-') for m in missing)}")
    adapter = Path("/ladder" + spec["adapter"])
    info = _read_json("/ladder" + spec["train_info"])
    out = Path(f"/store/{model}/bf16")
    t0 = time.time()
    tok, base, _ = load_model(spec["base"], dtype=torch.bfloat16, attn_implementation="sdpa")
    merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out, max_shard_size="5GB")
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json"):
        if (adapter / f).exists():
            shutil.copy(adapter / f, out / f)
    # processor / generation configs that a multimodal architecture's loader may want
    src = Path(snapshot_download(spec["base"], allow_patterns=["*.json", "*.jinja", "*.model"]))
    for f in src.iterdir():
        if f.suffix in (".json", ".jinja", ".model") and not (out / f.name).exists() and "index" not in f.name:
            shutil.copy(f, out / f.name)
    serving = {"model": model, "base": spec["base"], "adapter": spec["adapter"], "scheme": "bf16",
               "chat_template_kwargs": info.get("chat_template_kwargs") or {}, "prompt_tail": info.get("prompt_tail"),
               "architectures": _read_json(out / "config.json").get("architectures"),
               "best_step": info.get("best_step"), "global_steps": info.get("global_steps"),
               "train_file": info.get("train_file"), "n_train": info.get("n_train"),
               "merge_seconds": round(time.time() - t0, 1)}
    (out / "serving_info.json").write_text(json.dumps(serving, indent=1))
    store.commit()
    return serving


# ------------------------------------------------------------------ 2. quantize (GPU)
@_tool(image=quant_image, gpu="A100-80GB", memory=98304, timeout=3 * 3600,
              volumes={"/ladder": ladder, "/store": store, "/cache": cache})
def quantize(model: str = "gemma4_12b", scheme: str = "fp8", n_calib: int = 512) -> dict:
    """fp8: FP8_DYNAMIC (8-bit weights, per-channel; activations per token at run time), no data;
    runs as W8A8 on Ada/Hopper (L4, L40S, H100) and weight-only W8A16 on Ampere (A10, A100).
    w4a16: GPTQ 4-bit weights (group 128) calibrated on Ocsai 2 train rows, prompt plus target."""
    import random

    from datasets import Dataset
    from llmcompressor import oneshot
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src = Path(f"/store/{model}/bf16")
    out = Path(f"/store/{model}/{scheme}")
    serving = _read_json(src / "serving_info.json")
    tok = AutoTokenizer.from_pretrained(src)
    m = AutoModelForCausalLM.from_pretrained(src, dtype="auto")
    t0 = time.time()
    if scheme == "fp8":
        from llmcompressor.modifiers.quantization import QuantizationModifier
        oneshot(model=m, recipe=QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=QUANT_IGNORE))
    elif scheme == "w4a16":
        from llmcompressor.modifiers.quantization import GPTQModifier
        from ocsai.train.open_sft import target_text
        rows = [json.loads(x) for x in open("/ladder/data/cluster_split_train_lg.jsonl")]
        random.Random(0).shuffle(rows)
        texts = [tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True,
                                         **serving["chat_template_kwargs"]) + target_text(r["messages"][-1]["content"])
                 for r in rows[:n_calib]]
        ds = Dataset.from_dict(tok(texts, add_special_tokens=False))
        recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=QUANT_IGNORE)
        oneshot(model=m, processor=tok, dataset=ds, recipe=recipe, max_seq_length=384,
                num_calibration_samples=len(texts))
    else:
        raise ValueError(scheme)
    out.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(out, save_compressed=True)
    tok.save_pretrained(out)
    for f in src.iterdir():
        if f.suffix in (".json", ".jinja", ".model") and not (out / f.name).exists() and "index" not in f.name:
            (out / f.name).write_bytes(f.read_bytes())
    serving.update(scheme=scheme, quantize_seconds=round(time.time() - t0, 1),
                   quant_ignore=QUANT_IGNORE, n_calib=n_calib if scheme == "w4a16" else 0)
    (out / "serving_info.json").write_text(json.dumps(serving, indent=1))
    store.commit()
    return serving


# ------------------------------------------------------------------ 3. reference readout
@_tool(image=train_image, gpu="A100-80GB", timeout=3600, volumes={"/ladder": ladder, "/store": store,
              "/cache": cache})
def reference(model: str = "gemma4_12b", n: int = 500, seed: int = 0) -> list[dict]:
    """The eval's own readout (`open_sft.score_examples`, factored, sdpa, bf16) on the merged
    weights, for `n` test rows sampled with `seed`: separates merge/runtime drift from
    quantization drift. Returns {row, weighted5, top, ...} per row."""
    import random

    import torch

    from ocsai.train.open_sft import load_model, score_examples

    src = Path(f"/store/{model}/bf16")
    serving = _read_json(src / "serving_info.json")
    rows = [json.loads(x) for x in open("/ladder/data/cluster_split_test_lg.jsonl")]
    idx = sorted(random.Random(seed).sample(range(len(rows)), n))
    tok, m, _ = load_model(str(src), dtype=torch.bfloat16, attn_implementation="sdpa")
    df = score_examples(m, tok, "cuda", [rows[i]["messages"] for i in idx],
                        chat_template_kwargs=serving["chat_template_kwargs"], readout="factored", batch_rows=64)
    df.insert(0, "row", idx)
    recs = df.to_dict(orient="records")
    (src.parent / f"reference_n{n}_seed{seed}.json").write_text(json.dumps(recs))
    store.commit()
    return recs


# ------------------------------------------------------------------ 3b. served-variant parity
@_tool(image=vllm_image, gpu="L4", cpu=4, memory=32768, timeout=1800,
       volumes={"/ladder": ladder, "/store": store, "/cache": cache})
def parity(model: str = "gemma4_12b_all", scheme: str = "fp8", n: int = 500, seed: int = 0) -> dict:
    """weighted@5 of a quantized variant run as the Scorer runs it (vLLM, `Readout`) against the
    bf16 transformers reference (`::reference`, same model, same `n` rows and `seed`). A runtime
    and quantization parity check: for a model trained on all rows, these rows are in-sample,
    so the r against human targets is NOT an accuracy result. Writes
    /store/<model>/parity_<scheme>_n<n>_seed<seed>.json."""
    import random

    import numpy as np
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from ocsai.serving.readout import Readout, render_prompts, vllm_engine

    path = Path(f"/store/{model}/{scheme}")
    serving = _read_json(path / "serving_info.json")
    ref = json.loads(Path(f"/store/{model}/reference_n{n}_seed{seed}.json").read_text())
    rows = [json.loads(x) for x in open("/ladder/data/cluster_split_test_lg.jsonl")]
    idx = sorted(random.Random(seed).sample(range(len(rows)), n))
    if idx != [int(r["row"]) for r in ref]:
        raise ValueError("the reference was made on different rows")
    tok = AutoTokenizer.from_pretrained(path)
    llm = LLM(**_engine_kwargs(path, False))
    prompts = render_prompts(tok, [rows[i]["messages"] for i in idx], serving["chat_template_kwargs"])
    got = Readout(tok).score(vllm_engine(llm, SamplingParams), prompts)

    def target(i):
        v = float(rows[i]["messages"][-1]["content"].strip())
        return v / 10 if v > 5 else v

    a = np.array([g["weighted5"] for g in got])
    b = np.array([float(r["weighted5"]) for r in ref])
    t = np.array([target(i) for i in idx])
    out = {
        "model": model, "scheme": scheme, "n": n, "seed": seed, "variant": f"{model}/{scheme}",
        "vs_bf16_reference": {"r": float(np.corrcoef(a, b)[0, 1]), "rmse": float(np.sqrt(((a - b) ** 2).mean())),
                              "max_abs": float(np.abs(a - b).max()),
                              "top1_agree": float(np.mean([g["top"] == float(r["top"]) for g, r in zip(got, ref)]))},
        "vs_targets_in_sample": {"served_r": float(np.corrcoef(a, t)[0, 1]),
                                 "reference_r": float(np.corrcoef(b, t)[0, 1])},
        "readouts": sorted({g["readout"] for g in got}),
    }
    (path.parent / f"parity_{scheme}_n{n}_seed{seed}.json").write_text(
        json.dumps({**out, "rows": [{"row": i, "served": float(x), "reference": float(y)} for i, x, y in zip(idx, a, b)]}))
    store.commit()
    print("PARITY " + json.dumps(out), flush=True)
    return out


# ------------------------------------------------------------------ 4. the server (vLLM)
def _engine_kwargs(path: Path, snapshot: bool) -> dict:
    cfg = _read_json(path / "config.json")
    kw = dict(model=str(path), tokenizer=str(path), max_model_len=1024, gpu_memory_utilization=0.85,
              enable_prefix_caching=True, max_num_seqs=256, max_logprobs=20, seed=0,
              enable_sleep_mode=snapshot)
    if "vision_config" in cfg or "audio_config" in cfg:  # text only: no image / audio budget
        kw["limit_mm_per_prompt"] = {"image": 0, "audio": 0, "video": 0}
    return kw


_WARM = [[{"role": "system", "content": "You are a creativity judge, scoring tests of originality."},
          {"role": "user", "content": f"TASK: uses\nPROMPT: brick\nRESPONSE: `{r}`"}]
         for r in ("build a wall", "a doorstop", "grind it into pigment for cave paintings", "a pillow")]

_cls_kw = dict(image=vllm_image, gpu=GPU, volumes={"/store": store, "/cache": cache}, timeout=900,
               scaledown_window=SCALEDOWN_S, max_containers=MAX_CONTAINERS, min_containers=0,
               # a snapshot holds the slept weights in host memory: bf16 Gemma 12B is ~24 GB
               memory=MEMORY_MB or ((49152 if VARIANT.endswith("bf16") else 32768) if SNAPSHOT else 16384), cpu=2,
               env=SETTINGS_ENV, secrets=_serve_secrets)
if SNAPSHOT:
    _cls_kw.update(enable_memory_snapshot=True, experimental_options={"enable_gpu_snapshot": True})


def _model_path(variant: str) -> Path:
    """Where the Scorer loads the model from: the volume folder /store/<variant> (the default),
    a path (OCSAI_MODEL=/store/...), or a Hugging Face id (OCSAI_MODEL=org/name, downloaded
    once into the cache volume). The folder needs the merged (or quantized) weights, the
    tokenizer with its chat template, and ideally serving_info.json (written by `merge`)."""
    if not MODEL_SOURCE:
        return Path("/store") / variant
    if MODEL_SOURCE.startswith("/"):
        return Path(MODEL_SOURCE)
    from huggingface_hub import snapshot_download
    path = Path(snapshot_download(MODEL_SOURCE, revision=os.environ.get("OCSAI_MODEL_REVISION") or None))
    cache.commit()
    return path


def _serving_info(path: Path) -> dict:
    p = path / "serving_info.json"
    info = _read_json(p) if p.exists() else {}
    if os.environ.get("OCSAI_CHAT_TEMPLATE_KWARGS"):
        info["chat_template_kwargs"] = json.loads(os.environ["OCSAI_CHAT_TEMPLATE_KWARGS"])
    info.setdefault("chat_template_kwargs", {})
    return info


@app.cls(**_cls_kw)
class Scorer:
    variant: str = modal.parameter(default=VARIANT)

    def _beat(self, phase: str | None = None, **extra):
        """Heartbeat in the state Dict, read by the control endpoint's /status. Never fails a call."""
        try:
            if phase:
                self._hb = {"phase": phase, "variant": self.variant, **extra}
            self._hb["last_active"] = time.time()
            state[f"c:{self.cid}"] = self._hb
        except Exception as e:  # noqa: BLE001
            print(f"heartbeat failed: {e!r}", flush=True)

    def _load(self, snapshot: bool):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        from ocsai.serving.readout import Readout, vllm_engine

        t0 = time.time()
        self.cid = os.environ.get("MODAL_TASK_ID", "local")
        self._beat("loading", since=t0)
        path = _model_path(self.variant)
        self.serving = _serving_info(path)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.readout = Readout(self.tok)
        self.llm = LLM(**_engine_kwargs(path, snapshot))
        self.engines = {True: vllm_engine(self.llm, SamplingParams, warm_prefix=True),
                        False: vllm_engine(self.llm, SamplingParams, warm_prefix=False)}
        self._score(_WARM)  # compile / capture graphs on real shapes before any snapshot
        self.load_seconds = time.time() - t0
        self.loaded_at = time.time()

    def _score(self, messages_list, warm_prefix: bool = False):
        from ocsai.serving.readout import render_prompts
        prompts = render_prompts(self.tok, messages_list, self.serving["chat_template_kwargs"])
        return self.readout.score(self.engines[warm_prefix], prompts)

    def _started(self, t0: float, restored: bool):
        self.restored = restored
        self.started = time.time()
        self.start_seconds = time.time() - t0
        self.calls = 0
        self.cid = os.environ.get("MODAL_TASK_ID", "local")
        self._beat("ready", ready_at=self.started, start_seconds=self.start_seconds)

    if SNAPSHOT:
        @modal.enter(snap=True)
        def load_for_snapshot(self):
            self._load(snapshot=True)
            self.llm.sleep(level=1)  # drop the KV cache, weights to host memory, before the snapshot

        @modal.enter(snap=False)
        def start(self):
            t0 = time.time()
            self.llm.wake_up()
            self._started(t0, restored=True)
    else:
        @modal.enter()
        def start(self):
            t0 = time.time()
            self._load(snapshot=False)
            self._started(t0, restored=False)

    @modal.exit()
    def stop(self):
        try:
            state.pop(f"c:{self.cid}", None)
        except Exception as e:  # noqa: BLE001
            print(f"heartbeat cleanup failed: {e!r}", flush=True)

    def _score_call(self, messages_list, warm_prefix: bool = False) -> dict:
        t0 = time.time()
        self.calls += 1
        self._beat()
        rows = self._score(messages_list, warm_prefix)
        self._beat()
        return {"scores": rows, "variant": self.variant, "seconds": time.time() - t0,
                "container_calls": self.calls, "start_seconds": self.start_seconds}

    def _ping_call(self) -> dict:
        self._beat()
        return {"ok": True, "variant": self.variant, "warm_for_s": time.time() - self.started,
                # seconds since the engine was loaded: much more than warm_for_s means this
                # container was restored from an older snapshot rather than loaded fresh
                "engine_age_s": time.time() - self.loaded_at, "load_seconds": self.load_seconds,
                "container_calls": self.calls, "start_seconds": self.start_seconds,
                "from_snapshot": self.restored}

    @modal.method()
    def score(self, messages_list: list[list[dict]], warm_prefix: bool = False) -> dict:
        return self._score_call(messages_list, warm_prefix)

    @modal.method()
    def ping(self) -> dict:
        return self._ping_call()

    @modal.asgi_app(requires_proxy_auth=PROXY_AUTH)
    def web(self):
        """HTTPS: POST /score and GET /ping (ocsai/serving/http_app.py), behind Modal proxy
        auth (`Modal-Key` / `Modal-Secret` headers). One URL for both routes."""
        from ocsai.serving.http_app import build_app
        return build_app(self._score_call, self._ping_call, title=f"Ocsai 2 open scorer ({self.variant})")


# ------------------------------------------------------------------ 4b. control (CPU only)
def _state_items() -> dict:
    try:
        return dict(state.items())
    except Exception as e:  # noqa: BLE001
        print(f"state read failed: {e!r}", flush=True)
        return {}


def _status(items: dict | None = None) -> dict:
    from ocsai.serving.state import server_status
    items = _state_items() if items is None else items
    now = time.time()
    containers = [v for k, v in items.items() if str(k).startswith("c:") and isinstance(v, dict)]
    warm_until = items.get("warm_until")
    st = server_status(now, containers, warm_until, items.get("requested_at"), SCALEDOWN_S,
                       S["expected_cold_s"])
    st.update(variant=VARIANT, warm_until=warm_until if warm_until and warm_until > now else None,
              scaledown_s=SCALEDOWN_S, expected_cold_start_s=S["expected_cold_s"],
              max_wake_minutes=S["max_wake_minutes"], now=now)
    return st


def _autoscale_min(cls, n: int, **params) -> int:
    """Set min_containers on a Scorer instance and return the value Modal reports back.

    Modal deprecated `Function.update_autoscaler()` for `Function.autoscaler.update()`, but a Cls
    instance has no `.autoscaler` yet, and its own `update_autoscaler()` still calls the deprecated
    method (modal 1.7.0 to 1.7.2.dev3). So this goes through the instance's service function, the
    same function the old call changed. Only min_containers is passed: in the new API an explicit
    None for another field clears it rather than leaving it alone."""
    cls.hydrate()
    obj = cls(**params)
    try:
        fn = obj._cached_service_function()
    except AttributeError:  # a later client without the private accessor: the public call still works
        return obj.update_autoscaler(min_containers=n).min_containers
    return fn.autoscaler.update(min_containers=n).min_containers


def _set_min_containers(n: int) -> int:
    return _autoscale_min(Scorer, n)


def _reconcile() -> str:
    """Return to scale-to-zero once a wake window has passed (and as a failsafe when none is open)."""
    from ocsai.serving.state import reconcile_action
    items = _state_items()
    action = reconcile_action(time.time(), items.get("warm_until"), WARM_CRON)
    if action == "reset":
        print(f"reconcile: min_containers={_set_min_containers(0)}", flush=True)
        state.pop("warm_until", None)
    # drop heartbeats of containers that died without their exit hook (older than a day)
    for k, v in items.items():
        if str(k).startswith("c:") and isinstance(v, dict) and time.time() - float(v.get("last_active", 0)) > 86400:
            state.pop(k, None)
    return action


@app.function(image=control_image, cpu=0.25, memory=512, timeout=60, scaledown_window=120, max_containers=1,
              env=SETTINGS_ENV)
@modal.concurrent(max_inputs=32)
@modal.asgi_app(requires_proxy_auth=PROXY_AUTH)
def control():
    """HTTPS, CPU only (never starts or bills a GPU by itself):

    - `GET /status`: {"state": "cold" | "warming" | "ready", "eta_seconds", "warm_until", ...}
    - `POST /wake` with {"minutes": 0-180}: 0 starts the model with the normal idle window; more
      keeps one container up until then (min_containers=1, reset by `reconcile`).
    - `POST /sleep`: close any wake window now (min_containers back to 0).
    - `POST /reconcile`: what the cron does, on demand."""
    from fastapi import Body, FastAPI

    from ocsai.serving.state import plan_wake

    api = FastAPI(title="Ocsai 2 open scorer control", docs_url=None, redoc_url=None, openapi_url=None)

    @api.get("/status")
    def status_route():
        return _status()

    @api.post("/wake")
    def wake_route(body: dict = Body(default={})):
        now = time.time()
        items = _state_items()
        plan = plan_wake(now, (body or {}).get("minutes", 0), items.get("warm_until"), S["max_wake_minutes"])
        if plan["set_min_containers"]:
            state["warm_until"] = plan["warm_until"]  # stored first, so the cron always sees the window
            _set_min_containers(1)  # Modal starts the container itself
            items["warm_until"] = plan["warm_until"]
        st = _status(items)
        if st["state"] == "cold":
            state["requested_at"] = now
            items["requested_at"] = now
            if not plan["set_min_containers"]:
                Scorer().ping.spawn()  # starts a container; the normal idle window applies
            st = _status(items)
        return {**st, "minutes": plan["minutes"], "added_seconds": plan["added_s"]}

    @api.post("/sleep")
    def sleep_route():
        state.pop("warm_until", None)
        _set_min_containers(0)
        return _status()

    @api.post("/reconcile")
    def reconcile_route():
        return {"action": _reconcile(), **_status()}

    return api


@app.function(image=control_image, schedule=modal.Period(minutes=5), timeout=60, cpu=0.25, memory=512,
              scaledown_window=2, env=SETTINGS_ENV)
def reconcile():
    """Every 5 minutes: end a passed wake window; with no window open, make sure min_containers is 0."""
    print(f"reconcile: {_reconcile()}", flush=True)


# ------------------------------------------------------------------ diagnostics
@_tool(image=vllm_image, gpu="L4", cpu=8, memory=32768, timeout=1800, volumes={"/store": store, "/cache": cache})
def profile_engine(variant: str = "gemma4_12b/fp8", n: int = 1000) -> dict:
    """Where the scoring time goes: the full readout, the same requests without prompt
    log-probabilities, and plain one-token prompts (n test rows each), on 8 CPU cores."""
    import random

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    from ocsai.serving.readout import Readout, render_prompts, vllm_engine

    path = Path("/store") / variant
    serving = _read_json(path / "serving_info.json")
    tok = AutoTokenizer.from_pretrained(path)
    llm = LLM(**_engine_kwargs(path, False))
    rows = [json.loads(x) for x in open("/store/test_rows.jsonl")]
    msgs = [rows[i]["messages"][:-1] for i in random.Random(1).sample(range(len(rows)), n)]
    prompts = render_prompts(tok, msgs, serving["chat_template_kwargs"])
    ro = Readout(tok)
    ro.score(vllm_engine(llm, SamplingParams), prompts[:8])  # warm up
    out, ref = {}, None
    for name, warm, chunk in (("full_readout", False, 0), ("warm_prefix_chunk64", True, 64),
                              ("warm_prefix_chunk128", True, 128), ("chunk128_no_warm", False, 128)):
        t0 = time.time()
        got = ro.score(vllm_engine(llm, SamplingParams, warm_prefix=warm), prompts, chunk_rows=chunk)
        out[name + "_s"] = time.time() - t0
        w5 = [g["weighted5"] for g in got]
        ref = ref or w5
        out[name + "_max_abs_vs_full"] = max(abs(x - y) for x, y in zip(w5, ref))
    reqs = [r for p in ro.plan(prompts) for r in p["requests"]]
    t0 = time.time()
    llm.generate([TokensPrompt(prompt_token_ids=r.token_ids) for r in reqs],
                 SamplingParams(max_tokens=1, temperature=0.0, detokenize=False, logprob_token_ids=ro.digits),
                 use_tqdm=False)
    out["5x_requests_no_prompt_logprobs_s"] = time.time() - t0
    t0 = time.time()
    llm.generate([TokensPrompt(prompt_token_ids=tok(p, add_special_tokens=False)["input_ids"]) for p in prompts],
                 SamplingParams(max_tokens=1, temperature=0.0, detokenize=False), use_tqdm=False)
    out["1x_plain_prompts_s"] = time.time() - t0
    out["n"] = n
    print("PROFILE " + json.dumps(out), flush=True)
    return out


# ------------------------------------------------------------------ 5. working-hours warm pool
if WARM_CRON:
    _on, _off = WARM_CRON.split("|")

    @app.function(schedule=modal.Cron(_on, timezone=WARM_TZ), timeout=60, env=SETTINGS_ENV)
    def warm_on():
        _autoscale_min(modal.Cls.from_name(APP_NAME, "Scorer"), 1, variant=VARIANT)

    @app.function(schedule=modal.Cron(_off, timezone=WARM_TZ), timeout=60, env=SETTINGS_ENV)
    def warm_off():
        _autoscale_min(modal.Cls.from_name(APP_NAME, "Scorer"), 0, variant=VARIANT)


@app.local_entrypoint()
def main():
    print(f"app={APP_NAME} variant={VARIANT} gpu={GPU} scaledown={SCALEDOWN_S}s snapshot={SNAPSHOT} "
          f"warm_cron={WARM_CRON or 'off'} max_containers={MAX_CONTAINERS}")
