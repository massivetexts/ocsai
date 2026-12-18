"""Serve the open Ocsai 2 models (Gemma 4 12B and Qwen 3.5 9B, LoRA r64, run appb-20261217) on
Modal with vLLM, scaled to zero, with the paper eval's weighted@5 readout.

Nothing here has been run yet (written 2026-12-18; Modal spend needs Peter's cap). The steps:

    S=scripts/serving/ocsai2_vllm_modal.py
    # 1. merge each LoRA adapter into its base (CPU container; writes /models/<model>/bf16)
    modal run $S::merge --model gemma4_12b
    modal run $S::merge --model qwen35_9b
    # 2. 8-bit and 4-bit copies (llm-compressor; fp8 is data-free, w4a16 is GPTQ on Ocsai prompts)
    modal run $S::quantize --model gemma4_12b --scheme fp8
    modal run $S::quantize --model gemma4_12b --scheme w4a16
    # 3. a reference score with transformers on the merged bf16 weights (the eval's own code)
    modal run $S::reference --model gemma4_12b --n 500
    # 4. deploy the server (env vars pick the GPU, variant, snapshot and idle window; see below)
    OCSAI_VARIANT=gemma4_12b/fp8 OCSAI_GPU=L4 modal deploy $S
    # 5. measure (scripts/serving/bench_serving.py), then stop:  modal app stop ocsai2-serve

Deploy-time settings (environment variables read when the app is deployed):

- `OCSAI_VARIANT` (default `gemma4_12b/fp8`): `<model>/<bf16|fp8|w4a16>`, a folder on the volume.
- `OCSAI_GPU` (default `L4`): any Modal GPU name. bf16 Gemma 12B needs 48 GB (L40S, A100).
- `OCSAI_SCALEDOWN_S` (default 300): idle seconds before a container stops (Modal: 2 s to 1 h).
- `OCSAI_SNAPSHOT` (default 1): CPU + GPU memory snapshots (GPU snapshots are alpha on Modal).
- `OCSAI_WARM_CRON` (default empty = off): e.g. `0 8 * * 1-5|0 18 * * 1-5` holds one warm
  container from the first cron to the second (timezone `OCSAI_WARM_TZ`, default America/Denver).
- `OCSAI_APP` (default `ocsai2-serve`): the app name, so a no-snapshot copy can sit beside it.
- `OCSAI_MAX_CONTAINERS` (default 2): a ceiling on parallel GPU containers (a spend guard).

Interface (all behind Modal proxy auth: `Modal-Key` / `Modal-Secret` headers):

- `Scorer.score(messages_list)`: a list of chat rows (system + user, as in the test JSONL; an
  assistant turn at the end is ignored) -> a list of dicts with `weighted5` (weighted@5 on the
  1.0-5.0 scale, x10 for Ocsai 2's 10-50), `top`, `confidence`, `top5_mass`, `weighted`.
- `Scorer.ping()`: a cheap call that starts a container (OCS can send it when a user opens the
  scoring page, to hide the cold start) and reports whether this container was already warm.
- `Scorer.web_score` / `Scorer.web_ping`: the same over HTTPS (POST JSON / GET).
"""

import json
import os
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
APP_NAME = os.environ.get("OCSAI_APP", "ocsai2-serve")
VARIANT = os.environ.get("OCSAI_VARIANT", "gemma4_12b/fp8")
GPU = os.environ.get("OCSAI_GPU", "L4")
SCALEDOWN_S = int(os.environ.get("OCSAI_SCALEDOWN_S", "300"))
SNAPSHOT = os.environ.get("OCSAI_SNAPSHOT", "1") == "1"
WARM_CRON = os.environ.get("OCSAI_WARM_CRON", "")
WARM_TZ = os.environ.get("OCSAI_WARM_TZ", "America/Denver")
MAX_CONTAINERS = int(os.environ.get("OCSAI_MAX_CONTAINERS", "2"))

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

app = modal.App(APP_NAME)
ladder = modal.Volume.from_name("ocsai2-open-ladder")                       # adapters + data (read)
store = modal.Volume.from_name("ocsai2-serving", create_if_missing=True)  # merged / quantized
cache = modal.Volume.from_name("ocsai2-serving-cache", create_if_missing=True)  # HF + vLLM caches
hf_secret = modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])

_OCSAI_FILES = ["__init__.py", "train/__init__.py", "train/splits.py", "train/open_sft.py",
                "serving/__init__.py", "serving/readout.py"]


def _with_ocsai(image: modal.Image) -> modal.Image:
    for f in _OCSAI_FILES:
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
          "VLLM_SERVER_DEV_MODE": "1"}))


def _read_json(p: str | Path) -> dict:
    return json.loads(Path(p).read_text())


# ------------------------------------------------------------------ 1. merge (CPU)
@app.function(image=train_image, cpu=8, memory=65536, timeout=3600, volumes={"/ladder": ladder, "/store": store,
              "/cache": cache}, secrets=[hf_secret])
def merge(model: str = "gemma4_12b") -> dict:
    """Merge the LoRA adapter into its base in bf16, exactly as training loaded the base
    (`open_sft.load_model`), and write /store/<model>/bf16 with the adapter's tokenizer and chat
    template, the base's processor files, and serving_info.json."""
    import shutil

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel

    from ocsai.train.open_sft import load_model

    spec = MODELS[model]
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
               "best_step": info.get("best_step"), "merge_seconds": round(time.time() - t0, 1)}
    (out / "serving_info.json").write_text(json.dumps(serving, indent=1))
    store.commit()
    return serving


# ------------------------------------------------------------------ 2. quantize (GPU)
@app.function(image=quant_image, gpu="A100-80GB", memory=98304, timeout=3 * 3600,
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
        oneshot(model=m, dataset=ds, recipe=GPTQModifier(targets="Linear", scheme="W4A16", ignore=QUANT_IGNORE),
                max_seq_length=384, num_calibration_samples=len(texts))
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
@app.function(image=train_image, gpu="A100-80GB", timeout=3600, volumes={"/ladder": ladder, "/store": store,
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
    return df.to_dict(orient="records")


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
               memory=32768 if SNAPSHOT else 16384, cpu=2)
if SNAPSHOT:
    _cls_kw.update(enable_memory_snapshot=True, experimental_options={"enable_gpu_snapshot": True})


@app.cls(**_cls_kw)
class Scorer:
    variant: str = modal.parameter(default=VARIANT)

    def _load(self, snapshot: bool):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        from ocsai.serving.readout import Readout, vllm_engine

        t0 = time.time()
        path = Path("/store") / self.variant
        self.serving = _read_json(path / "serving_info.json")
        self.tok = AutoTokenizer.from_pretrained(path)
        self.readout = Readout(self.tok)
        self.llm = LLM(**_engine_kwargs(path, snapshot))
        self.engine = vllm_engine(self.llm, SamplingParams)
        self._score(_WARM)  # compile / capture graphs on real shapes before any snapshot
        self.load_seconds = time.time() - t0

    def _score(self, messages_list):
        from ocsai.serving.readout import render_prompts
        prompts = render_prompts(self.tok, messages_list, self.serving["chat_template_kwargs"])
        return self.readout.score(self.engine, prompts)

    def _started(self, t0: float, restored: bool):
        self.restored = restored
        self.started = time.time()
        self.start_seconds = time.time() - t0
        self.calls = 0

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

    @modal.method()
    def score(self, messages_list: list[list[dict]]) -> dict:
        t0 = time.time()
        self.calls += 1
        rows = self._score(messages_list)
        return {"scores": rows, "variant": self.variant, "seconds": time.time() - t0,
                "container_calls": self.calls, "start_seconds": self.start_seconds}

    @modal.method()
    def ping(self) -> dict:
        return {"ok": True, "variant": self.variant, "warm_for_s": time.time() - self.started,
                "container_calls": self.calls, "start_seconds": self.start_seconds,
                "from_snapshot": self.restored}

    @modal.fastapi_endpoint(method="POST", requires_proxy_auth=True)
    def web_score(self, body: dict) -> dict:
        """POST {"messages": [[{role, content}, ...], ...]} or {"rows": [{"system", "user"}]}."""
        msgs = body.get("messages") or [[{"role": "system", "content": r["system"]},
                                         {"role": "user", "content": r["user"]}] for r in body["rows"]]
        return self.score.local(msgs)

    @modal.fastapi_endpoint(method="GET", requires_proxy_auth=True)
    def web_ping(self) -> dict:
        return self.ping.local()


# ------------------------------------------------------------------ 5. working-hours warm pool
if WARM_CRON:
    _on, _off = WARM_CRON.split("|")

    @app.function(schedule=modal.Cron(_on, timezone=WARM_TZ), timeout=60)
    def warm_on():
        modal.Cls.from_name(APP_NAME, "Scorer")(variant=VARIANT).update_autoscaler(min_containers=1)

    @app.function(schedule=modal.Cron(_off, timezone=WARM_TZ), timeout=60)
    def warm_off():
        modal.Cls.from_name(APP_NAME, "Scorer")(variant=VARIANT).update_autoscaler(min_containers=0)


@app.local_entrypoint()
def main():
    print(f"app={APP_NAME} variant={VARIANT} gpu={GPU} scaledown={SCALEDOWN_S}s snapshot={SNAPSHOT} "
          f"warm_cron={WARM_CRON or 'off'} max_containers={MAX_CONTAINERS}")
