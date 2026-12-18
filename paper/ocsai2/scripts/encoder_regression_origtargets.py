"""Fine-tune one multilingual encoder as an Ocsai 2 score regressor, locally and offline.

COPY of ocsai-local/experiments/ocsai2_regression.py (2026-12-17) for the mock-review comparison
model. Only two changes: --train-splits points train/val at another directory (the
original-per-language-target JSONL built by scripts/encoder_original_targets.py; test still comes
from the pooled-target JSONL, used only for alignment and reporting), and --stop-after stops at a
fixed update count, to match the saved pooled-target me5-small run, which stopped by its 240-minute
limit after 6,012 updates (schedule length is unchanged at 3 epochs = 7,296 updates).

Data are the Ocsai 2 v1 cluster splits used for the GPT-4.1 and Gemma results
(155,612 train / 4,744 validation / 14,486 test). The input is the exact user message
the GPT models saw; the target is the assistant's 10-50 score divided by 10.
Selection uses validation MSE only. Test labels are read once, after selection.
"""
import argparse
import json
import math
import os
import random
import resource
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, T5EncoderModel, get_linear_schedule_with_warmup

ROOT = Path.home() / "workprojects/ocs/ocsai-local"
DATA = Path.home() / "workprojects/ocs/ocsai-py/data"
SPLITS = DATA / "training/ocsai2"
# Row-aligned with the test JSONL (verified below): language and original per-language targets.
DUAL = DATA / "results/ocsai2_lg_41mini_dual_eval_weighted5.csv"

MODELS = {
    # local dir, learning rate, microbatch
    "me5-small": ("me5-small", 3e-5, 32),
    "pmminilm-l12": ("pmminilm-l12", 3e-5, 32),
    "mt5-small": ("mt5-small", 3e-4, 32),
    "xlmr-base": ("xlmr-base", 2e-5, 16),
}


TRAIN_SPLITS = SPLITS


def load(split):
    rows = []
    base = SPLITS if split == "test" else TRAIN_SPLITS
    with open(base / f"cluster_split_{split}_lg.jsonl") as f:
        for line in f:
            m = json.loads(line)["messages"]
            rows.append((m[1]["content"], int(m[2]["content"]) / 10))
    return rows


def test_frame(rows):
    dual = pd.read_csv(DUAL)
    if len(dual) != len(rows) or not (dual.user_prompt.values == [r[0] for r in rows]).all():
        raise ValueError("Dual-target file is not row-aligned with the test JSONL")
    if not ((dual.cluster_target - [r[1] for r in rows]).abs() < 1e-9).all():
        raise ValueError("Cluster targets disagree with the JSONL targets")
    return dual[["user_prompt", "language", "task_type", "cluster_target", "original_target"]].rename(
        columns={"cluster_target": "target"})


def metrics(target, pred):
    err = pred - target
    return dict(n=int(len(target)), r=float(target.corr(pred)), rmse=float(math.sqrt((err ** 2).mean())),
                mae=float(err.abs().mean()), bias=float(err.mean()))


def report(frame):
    out = dict(overall=metrics(frame.target, frame.predicted),
               original_targets=metrics(frame.original_target, frame.predicted))
    out["by_language"] = {lang: dict(n=len(g), r=float(g.target.corr(g.predicted)),
                                     r_original=float(g.original_target.corr(g.predicted)))
                          for lang, g in frame.groupby("language")}
    out["by_task"] = {t: dict(n=len(g), r=float(g.target.corr(g.predicted))) for t, g in frame.groupby("task_type")}
    return out


class Regressor(nn.Module):
    def __init__(self, encoder, center):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.config.hidden_size, 1)
        self.register_buffer("center", torch.tensor(center))

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.head(pooled).squeeze(-1) + self.center


def main(args):
    local, lr, micro = MODELS[args.model]
    if args.lr:
        lr = args.lr
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(987)
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    rng = random.Random(987)
    rows = {s: load(s) for s in ("train", "val", "test")}
    frame = test_frame(rows["test"])  # alignment check before any training
    if args.smoke:
        rows = {k: v[:256] for k, v in rows.items()}
        frame = frame.iloc[:256]
    path = ROOT / ".venv/regression-models" / local
    is_t5 = "t5" in local
    tok = AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=True)
    cls = T5EncoderModel if is_t5 else AutoModel
    encoder = cls.from_pretrained(path, local_files_only=True, use_safetensors=not is_t5)
    labels = {k: torch.tensor([y for _, y in v]) for k, v in rows.items()}
    if not args.train_embeddings:
        # The 250k-token multilingual vocabulary table is most of each model's parameters. Training it
        # (dense gradient + AdamW state + temporaries) fragmented the MPS allocator past 9 GB on the
        # 16 GB Mini; frozen, memory holds at ~4.5 GB. Ocsai 1's English encoders trained everything.
        encoder.get_input_embeddings().weight.requires_grad_(False)
    model = Regressor(encoder, labels["train"].mean().item()).to(args.device)
    ids = {k: tok([x for x, _ in v], truncation=True, max_length=256, return_attention_mask=False)["input_ids"]
           for k, v in rows.items()}

    def batch(split, idx):
        b = tok.pad({"input_ids": [ids[split][i] for i in idx]}, padding=True, pad_to_multiple_of=64,
                    return_tensors="pt")
        return model(b.input_ids.to(args.device), b.attention_mask.to(args.device))

    @torch.inference_mode()
    def predict(split):
        model.eval()
        order = sorted(range(len(ids[split])), key=lambda i: len(ids[split][i]))
        pred = [0.0] * len(order)
        for s in range(0, len(order), 64):
            chunk = order[s:s + 64]
            for i, p in zip(chunk, batch(split, chunk).float().cpu().tolist()):
                pred[i] = p
        model.train()
        if args.device == "mps":
            torch.mps.empty_cache()
        if not all(map(math.isfinite, pred)):
            raise ValueError("Nonfinite prediction")
        return torch.tensor(pred)

    per_epoch = math.ceil(len(rows["train"]) / 64)
    max_updates = per_epoch * args.epochs
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, foreach=False)
    sched = get_linear_schedule_with_warmup(opt, 100, max_updates)
    order = list(range(len(rows["train"])))
    best = (math.inf, 0)
    history, steps, stale = [], 0, 0
    peak_gpu = 0.0
    t0 = time.monotonic()
    deadline = t0 + args.minutes * 60
    print(f"{args.model} lr {lr} on {args.device}: {len(order)} train rows, up to {max_updates} updates", flush=True)
    model.train()
    done = False
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(order)
        for s in range(0, len(order), 64):
            chunk = order[s:s + 64]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(chunk), micro):
                mini = chunk[j:j + micro]
                loss = nn.functional.mse_loss(batch("train", mini), labels["train"][mini].to(args.device),
                                              reduction="sum")
                (loss / len(chunk)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            steps += 1
            if args.device == "mps" and steps % 50 == 0:
                peak_gpu = max(peak_gpu, torch.mps.driver_allocated_memory() / 1e6)
            if steps % 100 == 0:
                gpu = ""
                if args.device == "mps":
                    gpu = f" mps {torch.mps.current_allocated_memory() / 1e9:.2f}/{torch.mps.driver_allocated_memory() / 1e9:.2f} GB"
                    torch.mps.empty_cache()
                print(f"epoch {epoch} update {steps} loss {loss.item() / len(mini):.4f} "
                      f"{(time.monotonic() - t0) / 60:.1f} min{gpu}", flush=True)
            if steps % args.eval_every == 0 or steps == max_updates:
                mse = float(((predict("val") - labels["val"]) ** 2).mean())
                history.append(dict(updates=steps, epoch=epoch, val_mse=mse, minutes=(time.monotonic() - t0) / 60))
                print(json.dumps(history[-1]), flush=True)
                if mse < best[0]:
                    best, stale = (mse, steps), 0
                    torch.save(model.state_dict(), out / "best.tmp")
                    os.replace(out / "best.tmp", out / "best.pt")
                else:
                    stale += 1
                if stale >= args.patience:
                    done = True
            if args.stop_after and steps >= args.stop_after:
                done = True
            if done or time.monotonic() >= deadline:
                done = True
                break
        if done:
            break
    train_minutes = (time.monotonic() - t0) / 60
    model.load_state_dict(torch.load(out / "best.pt", weights_only=True, map_location=args.device))
    s = time.monotonic()
    frame = frame.copy()
    frame["predicted"] = predict("test").numpy()
    test_seconds = time.monotonic() - s
    frame.to_csv(out / "test.csv", index=False)
    result = dict(train_splits=str(TRAIN_SPLITS), stop_after=args.stop_after, model=args.model, backbone=str(path), lr=lr, microbatch=micro, effective_batch=64, seed=987,
                  max_length=256, pad_multiple=64, warmup=100,
                  mps_high_watermark=os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO"), max_updates=max_updates, updates_run=steps, best_updates=best[1],
                  best_val_mse=best[0], stopped_by="patience" if stale >= args.patience else (
                      "time" if time.monotonic() >= deadline else "epochs"),
                  train_minutes=train_minutes, test_seconds=test_seconds,
                  params=sum(p.numel() for p in model.parameters()), trainable_params=sum(p.numel() for p in trainable),
                  frozen_input_embeddings=not args.train_embeddings, threads=torch.get_num_threads(),
                  peak_gpu_driver_mb=peak_gpu or None,
                  peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                  history=history, test=report(frame))
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["test"]["overall"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=sorted(MODELS))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["mps", "cpu"], default="mps")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--minutes", type=float, default=180)
    p.add_argument("--lr", type=float)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--train-embeddings", action="store_true", help="Also train the input token embeddings")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--train-splits", type=Path, help="Directory with train/val JSONL (default: pooled targets)")
    p.add_argument("--stop-after", type=int, help="Stop after this many updates")
    a = p.parse_args()
    if a.smoke:
        a.eval_every = 2
    if a.train_splits:
        TRAIN_SPLITS = a.train_splits
    main(a)
