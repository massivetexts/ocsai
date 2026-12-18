"""Score a saved Ocsai 2 regressor checkpoint on the test split (for runs that were interrupted).

Writes result.json in the same shape as ocsai2_regression.py, with the validation history parsed from the log.
"""
import argparse, json, math, re, resource, sys, time
from pathlib import Path
import torch
from transformers import AutoModel, AutoTokenizer, T5EncoderModel
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocsai2_regression import MODELS, ROOT, Regressor, load, report, test_frame

p = argparse.ArgumentParser()
p.add_argument("model", choices=sorted(MODELS)); p.add_argument("--dir", type=Path, required=True)
p.add_argument("--log", type=Path, required=True); p.add_argument("--note", required=True)
a = p.parse_args()
torch.set_num_threads(4)
local, lr, micro = MODELS[a.model]
path = ROOT / ".venv/regression-models" / local
is_t5 = "t5" in local
tok = AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=True)
enc = (T5EncoderModel if is_t5 else AutoModel).from_pretrained(path, local_files_only=True, use_safetensors=not is_t5)
rows = load("test"); frame = test_frame(rows)
model = Regressor(enc, 0.0); model.load_state_dict(torch.load(a.dir / "best.pt", weights_only=True, map_location="cpu")); model.eval()
ids = tok([x for x, _ in rows], truncation=True, max_length=256, return_attention_mask=False)["input_ids"]
order = sorted(range(len(ids)), key=lambda i: len(ids[i])); pred = [0.0] * len(ids); s = time.monotonic()
with torch.inference_mode():
    for st in range(0, len(order), 64):
        ch = order[st:st + 64]
        b = tok.pad({"input_ids": [ids[i] for i in ch]}, padding=True, pad_to_multiple_of=64, return_tensors="pt")
        for i, v in zip(ch, model(b.input_ids, b.attention_mask).tolist()):
            pred[i] = v
assert all(map(math.isfinite, pred))
frame["predicted"] = pred; frame.to_csv(a.dir / "test.csv", index=False)
log = a.log.read_text()
history = [json.loads(l) for l in log.splitlines() if l.startswith('{"updates"')]
steps = max(int(m) for m in re.findall(r"update (\d+) loss", log))
best = min(history, key=lambda h: h["val_mse"])
result = dict(model=a.model, backbone=str(path), lr=lr, microbatch=micro, effective_batch=64, seed=987, max_length=256,
              pad_multiple=64, warmup=100, max_updates=7296, updates_run=steps, best_updates=best["updates"],
              best_val_mse=best["val_mse"], stopped_by=a.note, train_minutes=history[-1]["minutes"],
              test_seconds=time.monotonic() - s, params=sum(p.numel() for p in model.parameters()),
              trainable_params=sum(p.numel() for p in model.parameters()), frozen_input_embeddings=False, threads=4,
              peak_gpu_driver_mb=None, peak_rss_mb=None, history=history, test=report(frame))
(a.dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result["test"]["overall"]))
