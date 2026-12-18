"""Score the unseen-task sets with the recovered Ocsai 1 T5-base checkpoint (Organisciak et al., 2023).

The OpenAI davinci-002/babbage-002 Ocsai 1 fine-tunes return 404 "deprecated" (checked
2026-12-17), so Ocsai 1 here is the August 2022 T5-base `gt_main2` checkpoint archived in
~/workprojects/ocs/ocsai-local (loaded read-only, weights_only=True). Input formatting follows
ocsai-local/replay.py, which reproduces the archived scores exactly: fast tokenizer,
"autscore question: <q> response: <r>" with punctuation stripped and " </s>" appended.

Rows whose encoded input exceeds 512 tokens would lose the response to truncation, so they are
marked `truncated` and get no prediction.

Run with ocsai-local's interpreter (it has torch + transformers), from this directory:
  HF_HUB_OFFLINE=1 ~/workprojects/ocs/ocsai-local/.venv/bin/python score_t5.py [--device mps]
"""
import argparse
import pathlib
import sys

import pandas as pd
import torch
from transformers import AutoConfig, AutoTokenizer, T5ForConditionalGeneration

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import PREP, RESULTS  # noqa: E402

CKPT_DIR = pathlib.Path.home() / "workprojects/ocs/ocsai-local/archive/models"
OUT = RESULTS / "ocsai1_t5_predictions.csv"


def clean(s):
    return str(s).strip().translate(str.maketrans("", "", """.;:!'?,"()[]""")) + " </s>"


def encode(q, r):
    return "autscore question: " + clean(q) + " response: " + clean(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    d = pd.read_csv(PREP / "unseen_items.csv")
    d = d[d.include].reset_index(drop=True)
    done = set(pd.read_csv(OUT).row_id) if OUT.exists() else set()
    d = d[~d.row_id.isin(done)]
    print("rows to score:", len(d), flush=True)
    if d.empty:
        return

    name = "google-t5/t5-base"
    tok = AutoTokenizer.from_pretrained(name, use_fast=True)
    ckpt = next(CKPT_DIR.glob("*gt_main2*.ckpt"))
    with torch.serialization.safe_globals([pathlib.PosixPath]):
        c = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
    model = T5ForConditionalGeneration(AutoConfig.from_pretrained(name))
    model.load_state_dict({k.removeprefix("model."): v for k, v in c["state_dict"].items()})
    model.to(args.device).eval()

    d = d.assign(text=[encode(q, r) for q, r in zip(d.question, d.response)])
    d["n_tok"] = [len(tok(t).input_ids) for t in d.text]
    d = d.sort_values("n_tok")
    RESULTS.mkdir(parents=True, exist_ok=True)
    header = not OUT.exists()
    with torch.no_grad():
        for i in range(0, len(d), args.batch):
            b = d.iloc[i:i + args.batch]
            ok = b[b.n_tok <= 512]
            preds = {}
            if len(ok):
                x = tok(ok.text.tolist(), padding=True, pad_to_multiple_of=16, truncation=True,
                        max_length=512, return_tensors="pt").to(args.device)
                outs = tok.batch_decode(model.generate(**x, max_new_tokens=12), skip_special_tokens=True)
                preds = dict(zip(ok.row_id, outs))
            rows = pd.DataFrame({"row_id": b.row_id, "model": "ocsai1_t5",
                                 "raw": b.row_id.map(preds), "n_tok": b.n_tok,
                                 "truncated": b.n_tok > 512})
            rows["top1"] = pd.to_numeric(rows.raw, errors="coerce")
            rows.to_csv(OUT, mode="a", header=header, index=False)
            header = False
            if (i // args.batch) % 50 == 0:
                print(i, len(d), flush=True)


if __name__ == "__main__":
    main()
