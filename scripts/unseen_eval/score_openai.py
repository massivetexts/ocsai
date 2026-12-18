"""Score the unseen-task sets with the still-callable OpenAI fine-tunes (Ocsai 1.6, Ocsai 2).

Resumable: every request has custom_id = row_id; finished rows are read from
RESULTS/<model>_raw.jsonl and pending batches from RESULTS/manifest.json, so re-running
`submit` only sends rows that are neither scored nor in flight.

Prompt formats (fixed before scoring):
  ocsai2   Ocsai2_Prompter.craft_prompt with every field included and no details block; request
           as in data/results/ocsai2_lg_41mini_logprobs20_manifest.json (max_tokens=1,
           temperature=0, top_logprobs=20). Prediction: weighted@5 over the first 5 top logprobs.
  ocsai1.6 Ocsai1p5_Prompter.craft_prompt with every field and the details block, no FLAGS line
           (the paper's "w-detail" runs). Output is "SCORE:xx\\n..."; top-1 parse is the primary
           prediction, weighted@5 over the score token's logprobs is secondary (gpt-4o-mini
           tokenizes "SCORE:xx" as S|CORE|:|xx, so the score is the first numeric token).

Usage:
  python score_openai.py estimate
  python score_openai.py pilot --per-dataset 20
  python score_openai.py submit --model ocsai2
  python score_openai.py collect
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ocsai.prompter import Ocsai1p5_Prompter, Ocsai2_Prompter  # noqa: E402

from common import DATA_ROOT, MODELS, PREP, RESULTS, SYS_MSG  # noqa: E402

MANIFEST = RESULTS / "manifest.json"
# USD per 1M tokens, Batch API (50% of standard fine-tuned inference prices). Used only for the
# pre-submission estimate; the real spend is computed from returned usage.
PRICE = {"ocsai2": {"in": 0.40, "out": 1.60}, "ocsai1.6": {"in": 0.15, "out": 0.60}}
MAX_TOKENS = {"ocsai2": 1, "ocsai1.6": 4}
BATCH_CHUNK = 20000


def client():
    from openai import OpenAI
    if not os.environ.get("OPENAI_API_KEY"):
        for line in open(DATA_ROOT.parent / ".env"):
            if line.startswith("OPENAI_API_KEY="):
                os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip('"')
    return OpenAI()


def load_items():
    d = pd.read_csv(PREP / "unseen_items.csv")
    audit = pd.read_csv(PREP / "overlap_audit.csv")
    # exclude datasets whose responses are in Ocsai 1.5/2 training (long-response overlap > 5%)
    seen = set(audit[(audit.model != "ocsai1_t5") & (audit.resp_long > 0.05)].dataset)
    return d[d.include & ~d.dataset.isin(seen)].reset_index(drop=True), seen


def user_prompt(row, model):
    kw = dict(item=row["item"], response=row["response"], task_type=row["task"],
              question=row["question"], language=row["language"])
    if model == "ocsai2":
        return Ocsai2_Prompter().craft_prompt(**kw)
    return Ocsai1p5_Prompter().craft_prompt(**kw, detail_exclude_prob=0, no_flags=True)


def request_body(row, model):
    return {"model": MODELS[model], "temperature": 0, "max_tokens": MAX_TOKENS[model],
            "logprobs": True, "top_logprobs": 20,
            "messages": [{"role": "system", "content": SYS_MSG},
                         {"role": "user", "content": user_prompt(row, model)}]}


def raw_path(model):
    return RESULTS / f"{model}_raw.jsonl"


def done_ids(model):
    p = raw_path(model)
    if not p.exists():
        return set()
    return {json.loads(line)["custom_id"] for line in open(p)}


def read_manifest():
    if MANIFEST.exists():
        return json.load(open(MANIFEST))
    return {"created": datetime.now(timezone.utc).isoformat(), "models": MODELS, "batches": [],
            "sync_calls": []}


def write_manifest(m):
    RESULTS.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_suffix(".tmp")
    json.dump(m, open(tmp, "w"), indent=2)
    tmp.replace(MANIFEST)


def pending_ids(m, model):
    ids = set()
    for b in m["batches"]:
        if b["model"] == model and not b.get("collected"):
            ids.update(json.load(open(b["ids_file"])))
    return ids


def estimate(args):
    import tiktoken
    enc = tiktoken.get_encoding("o200k_base")
    d, seen = load_items()
    print("excluded as seen:", sorted(seen))
    total = 0
    for model in MODELS:
        ntok = sum(len(enc.encode(SYS_MSG + user_prompt(r, model))) + 12 for _, r in d.iterrows())
        cost = ntok / 1e6 * PRICE[model]["in"] + len(d) * MAX_TOKENS[model] / 1e6 * PRICE[model]["out"]
        total += cost
        print(f"{model}: {len(d)} rows, {ntok:,} input tokens, est. batch cost ${cost:.2f}")
    print(f"total est. ${total:.2f}")


def append_raw(model, records):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(raw_path(model), "a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def pilot(args):
    c = client()
    d, _ = load_items()
    sample = d.groupby("dataset", group_keys=False).apply(
        lambda g: g.sample(min(len(g), args.per_dataset), random_state=52))
    m = read_manifest()
    for model in args.models:
        have = done_ids(model)
        todo = sample[~sample.row_id.isin(have)]
        recs = []
        for _, row in todo.iterrows():
            body = request_body(row, model)
            for attempt in range(4):
                try:
                    resp = c.chat.completions.create(**body)
                    break
                except Exception as e:  # noqa: BLE001
                    print("retry", row.row_id, e)
                    time.sleep(2 ** attempt)
            else:
                continue
            recs.append({"custom_id": row.row_id, "mode": "sync",
                         "response": {"status_code": 200, "body": resp.model_dump()}})
        append_raw(model, recs)
        m["sync_calls"].append({"model": model, "n": len(recs),
                                "at": datetime.now(timezone.utc).isoformat()})
        write_manifest(m)
        print(model, "pilot rows scored:", len(recs))


def submit(args):
    c = client()
    d, _ = load_items()
    m = read_manifest()
    for model in args.models:
        skip = done_ids(model) | pending_ids(m, model)
        todo = d[~d.row_id.isin(skip)]
        if args.limit:
            todo = todo.head(args.limit)
        print(model, "to submit:", len(todo))
        for start in range(0, len(todo), BATCH_CHUNK):
            chunk = todo.iloc[start:start + BATCH_CHUNK]
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            req_file = RESULTS / "batches" / f"{model}_{stamp}_{start}.jsonl"
            req_file.parent.mkdir(parents=True, exist_ok=True)
            with open(req_file, "w") as f:
                for _, row in chunk.iterrows():
                    f.write(json.dumps({"custom_id": row.row_id, "method": "POST",
                                        "url": "/v1/chat/completions",
                                        "body": request_body(row, model)}) + "\n")
            ids_file = req_file.with_suffix(".ids.json")
            json.dump(chunk.row_id.tolist(), open(ids_file, "w"))
            up = c.files.create(file=open(req_file, "rb"), purpose="batch")
            b = c.batches.create(input_file_id=up.id, endpoint="/v1/chat/completions",
                                 completion_window="24h",
                                 metadata={"project": "ocsai unseen-task eval", "model": model})
            m["batches"].append({"batch_id": b.id, "model": model, "input_file_id": up.id,
                                 "requests_file": str(req_file), "ids_file": str(ids_file),
                                 "n": len(chunk), "created": datetime.now(timezone.utc).isoformat(),
                                 "status": b.status})
            write_manifest(m)
            print("submitted", b.id, model, len(chunk))


def collect(args):
    c = client()
    m = read_manifest()
    for b in m["batches"]:
        if b.get("collected"):
            continue
        info = c.batches.retrieve(b["batch_id"])
        b["status"] = info.status
        b["request_counts"] = info.request_counts.model_dump() if info.request_counts else None
        print(b["batch_id"], b["model"], info.status, b["request_counts"])
        if info.status == "completed":
            have = done_ids(b["model"])
            recs = []
            for fid in [info.output_file_id, info.error_file_id]:
                if not fid:
                    continue
                for line in c.files.content(fid).text.splitlines():
                    r = json.loads(line)
                    ok = r.get("response") and r["response"].get("status_code") == 200
                    if ok and r["custom_id"] not in have:
                        r["mode"] = "batch"
                        r["batch_id"] = b["batch_id"]
                        recs.append(r)
            append_raw(b["model"], recs)
            b["collected"] = datetime.now(timezone.utc).isoformat()
            b["n_ok"] = len(recs)
        elif info.status in ("failed", "expired", "cancelled"):
            b["collected"] = "abandoned:" + info.status  # rows get resubmitted by `submit`
    write_manifest(m)


def score_from_logprobs(top, top_n=5):
    """weighted@5 as in scripts/evaluate_ocsai2.py (copied, not imported)."""
    tp = []
    for t in top:
        try:
            s = int(t["token"].strip())
        except (ValueError, TypeError):
            continue
        if 10 <= s <= 50:
            tp.append((s / 10, np.exp(t["logprob"])))
    if not tp:
        return None, None
    tp = tp[:top_n]
    s, w = zip(*tp)
    return round(float(np.average(s, weights=w)), 4), round(float(sum(w)), 4)


def parse(args):
    rows, usage = [], {}
    for model in MODELS:
        p = raw_path(model)
        if not p.exists():
            continue
        u = {"prompt_tokens": 0, "completion_tokens": 0, "batch_rows": 0, "sync_rows": 0}
        for line in open(p):
            r = json.loads(line)
            body = r["response"]["body"]
            ch = body["choices"][0]
            content = ch["message"]["content"] or ""
            lp = (ch.get("logprobs") or {}).get("content") or []
            u["prompt_tokens"] += body["usage"]["prompt_tokens"]
            u["completion_tokens"] += body["usage"]["completion_tokens"]
            u[f"{r.get('mode', 'batch')}_rows"] += 1
            if model == "ocsai2":
                top1 = pd.to_numeric(content.strip(), errors="coerce") / 10
                w, conf = score_from_logprobs(lp[0]["top_logprobs"][:5]) if lp else (None, None)
            else:
                try:
                    top1 = float(content.split("SCORE:")[1].split("\n")[0]) / 10
                except (IndexError, ValueError):
                    top1 = np.nan
                # gpt-4o-mini splits "SCORE:" into 'S','CORE',':', so find the first numeric token
                k = next((i for i, t in enumerate(lp) if t["token"].strip().isdigit()), None)
                w, conf = (score_from_logprobs(lp[k]["top_logprobs"][:5]) if k is not None
                           else (None, None))
            rows.append({"row_id": r["custom_id"], "model": model, "top1": top1,
                         "weighted5": w, "conf5": conf, "raw": content})
        usage[model] = u
    out = pd.DataFrame(rows).drop_duplicates(["row_id", "model"], keep="last")
    out.to_csv(RESULTS / "openai_predictions.csv", index=False)
    spend = 0.0
    for model, u in usage.items():
        # sync rows cost 2x the batch price
        frac_sync = u["sync_rows"] / max(1, u["sync_rows"] + u["batch_rows"])
        mult = 1 + frac_sync
        c = (u["prompt_tokens"] * PRICE[model]["in"] + u["completion_tokens"] * PRICE[model]["out"]) / 1e6 * mult
        u["est_cost_usd"] = round(c, 3)
        spend += c
    json.dump({"usage": usage, "est_total_usd": round(spend, 3),
               "note": "batch prices assumed in PRICE; sync share charged at 2x"},
              open(RESULTS / "openai_usage.json", "w"), indent=2)
    print(out.groupby("model").agg(n=("row_id", "size"), na_top1=("top1", lambda s: s.isna().sum()),
                                   na_w=("weighted5", lambda s: s.isna().sum())))
    print(json.dumps(usage, indent=1), "est total $%.2f" % spend)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["estimate", "pilot", "submit", "collect", "parse"])
    ap.add_argument("--model", dest="models", action="append", choices=list(MODELS))
    ap.add_argument("--per-dataset", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    args.models = args.models or list(MODELS)
    {"estimate": estimate, "pilot": pilot, "submit": submit, "collect": collect, "parse": parse}[args.cmd](args)


if __name__ == "__main__":
    main()
