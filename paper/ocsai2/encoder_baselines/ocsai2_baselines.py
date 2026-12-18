"""Ocsai 2 baselines: TF-IDF word+character n-grams + ridge, and frozen multilingual-e5-small + ridge.

Same v1 cluster splits and inputs as ocsai2_regression.py. Penalties are selected on validation MSE.
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import FeatureUnion
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocsai2_regression import ROOT, load, report, test_frame


def fit_select(x, y, alphas, solver="auto"):
    scores = {}
    for a in alphas:
        m = Ridge(alpha=a, solver=solver).fit(x["train"], y["train"])
        scores[a] = float(np.mean((m.predict(x["val"]) - y["val"]) ** 2))
    alpha = min(scores, key=scores.get)
    return Ridge(alpha=alpha, solver=solver).fit(x["train"], y["train"]), alpha, scores


@torch.inference_mode()
def embed(texts, tok, enc, device):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.zeros((len(texts), enc.config.hidden_size), dtype=np.float32)
    for s in range(0, len(order), 256):
        idx = order[s:s + 256]
        b = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        h = enc(**b).last_hidden_state
        m = b.attention_mask.unsqueeze(-1).to(h.dtype)
        out[idx] = ((h * m).sum(1) / m.sum(1)).float().cpu().numpy()
    return out


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    rows = {s: load(s) for s in ("train", "val", "test")}
    frame = test_frame(rows["test"])
    texts = {k: [x for x, _ in v] for k, v in rows.items()}
    y = {k: np.array([t for _, t in v]) for k, v in rows.items()}
    for name in args.which:
        t0 = time.monotonic()
        if name == "tfidf":
            feats = FeatureUnion([("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
                                  ("character", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2))])
            x = {"train": feats.fit_transform(texts["train"])}
            x.update({k: feats.transform(texts[k]) for k in ("val", "test")})
            model, alpha, val = fit_select(x, y, (0.3, 1, 3, 10), solver="lsqr")
            extra = dict(features=int(x["train"].shape[1]))
        else:
            path = ROOT / ".venv/regression-models/me5-small"
            tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
            enc = AutoModel.from_pretrained(path, local_files_only=True, use_safetensors=True).eval().to(args.device)
            x = {k: embed(texts[k], tok, enc, args.device) for k in ("train", "val", "test")}
            model, alpha, val = fit_select(x, y, (0.1, 1, 10, 100))
            extra = dict(backbone=str(path), embed_device=args.device)
        f = frame.copy()
        f["predicted"] = model.predict(x["test"])
        f.to_csv(args.out / f"{name}-test.csv", index=False)
        result = dict(model=name, alpha=alpha, val_mse=val, minutes=(time.monotonic() - t0) / 60,
                      peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, **extra, test=report(f))
        (args.out / f"{name}-result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(name, json.dumps(result["test"]["overall"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--which", nargs="+", default=["frozen-me5", "tfidf"])
    main(p.parse_args())
