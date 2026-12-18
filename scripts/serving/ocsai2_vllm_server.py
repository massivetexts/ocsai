"""Serve an open Ocsai 2 model on your own GPU with vLLM: the same HTTP interface as the Modal
app (`POST /score`, `GET /ping`; see `ocsai/serving/http_app.py`), so the ocsai-py client
(`ocsai.llm_interface.open_ocsai2`) works against either.

    pip install "vllm>=0.35" "fastapi[standard]" pandas   # plus this repo: pip install -e .
    export OCSAI2_SERVER_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
    python scripts/serving/ocsai2_vllm_server.py --model <path or Hugging Face id> --port 8000

`--model` is a folder (or Hub id) with the merged or quantized weights, the tokenizer with its
chat template, and ideally `serving_info.json` (its `chat_template_kwargs`; `merge` writes it).
Without that file, pass `--chat-template-kwargs '{...}'` as the model card says.

Needs an NVIDIA GPU that vLLM supports with enough memory: Gemma 4 12B fp8 uses about 15 GB of
weights and fits a 24 GB card (L4, A10, RTX 4090/3090); bf16 needs about 48 GB. The token in
`OCSAI2_SERVER_TOKEN` (if set) is required as `Authorization: Bearer <token>`; without it the
server is open to anyone who can reach the port, so bind to 127.0.0.1 or set a token.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_WARM = [[{"role": "system", "content": "You are a creativity judge, scoring tests of originality."},
          {"role": "user", "content": f"TASK: uses\nPROMPT: brick\nRESPONSE: `{r}`"}]
         for r in ("build a wall", "a doorstop")]


def load(model: str, revision: str | None, chat_template_kwargs: str | None, max_model_len: int,
         gpu_memory_utilization: float):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from ocsai.serving.readout import Readout, render_prompts, vllm_engine

    path = Path(model)
    if not path.exists():
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(model, revision=revision))
    info_p = path / "serving_info.json"
    info = json.loads(info_p.read_text()) if info_p.exists() else {}
    if chat_template_kwargs:
        info["chat_template_kwargs"] = json.loads(chat_template_kwargs)
    kwargs = info.get("chat_template_kwargs") or {}
    tok = AutoTokenizer.from_pretrained(path)
    cfg = json.loads((path / "config.json").read_text())
    ekw = dict(model=str(path), tokenizer=str(path), max_model_len=max_model_len,
               gpu_memory_utilization=gpu_memory_utilization, enable_prefix_caching=True,
               max_num_seqs=256, max_logprobs=20, seed=0)
    if "vision_config" in cfg or "audio_config" in cfg:
        ekw["limit_mm_per_prompt"] = {"image": 0, "audio": 0, "video": 0}
    llm = LLM(**ekw)
    readout, engine = Readout(tok), vllm_engine(llm, SamplingParams)

    def score_messages(msgs):
        return readout.score(engine, render_prompts(tok, msgs, kwargs))

    score_messages(_WARM)
    return score_messages


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a model folder or a Hugging Face id")
    ap.add_argument("--revision", default=None, help="a Hub revision (commit) to pin")
    ap.add_argument("--variant", default=None, help="the label the server reports (default: the model's name)")
    ap.add_argument("--chat-template-kwargs", default=None, help="JSON; overrides serving_info.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-model-len", type=int, default=1024)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args = ap.parse_args(argv)

    import uvicorn

    from ocsai.serving.http_app import build_app

    variant = args.variant or args.model.rstrip("/").rsplit("/", 1)[-1]
    t0 = time.time()
    score_messages = load(args.model, args.revision, args.chat_template_kwargs, args.max_model_len,
                          args.gpu_memory_utilization)
    started, load_s, calls = time.time(), time.time() - t0, [0]

    def score(msgs):
        t = time.time()
        calls[0] += 1
        return {"scores": score_messages(msgs), "variant": variant, "seconds": time.time() - t}

    def ping():
        return {"ok": True, "variant": variant, "warm_for_s": time.time() - started,
                "load_seconds": load_s, "container_calls": calls[0]}

    token = os.environ.get("OCSAI2_SERVER_TOKEN") or None
    if not token and args.host not in ("127.0.0.1", "localhost"):
        print("warning: no OCSAI2_SERVER_TOKEN set and not bound to localhost; anyone who can reach "
              f"{args.host}:{args.port} can use this GPU", file=sys.stderr)
    print(f"ready in {load_s:.0f} s: {variant} on http://{args.host}:{args.port}", flush=True)
    uvicorn.run(build_app(score, ping, token=token, title=f"Ocsai 2 open scorer ({variant})"),
                host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
