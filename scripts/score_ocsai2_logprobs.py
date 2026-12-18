#!/usr/bin/env python3
"""Score the Ocsai 2 cluster_split *_lg splits with a fine-tuned model and keep the raw top logprobs.

Written to preserve the GPT-4.1-mini Ocsai 2 scores before OpenAI shuts down GPT-4.1-family
fine-tunes (2027-01-14), and to keep distillation targets for small open models.

The request is the one `scripts/evaluate_ocsai2.py` sent for the paper's weighted@5 results:
system + user message from the split JSONL, temperature=0, max_tokens=1, logprobs=True. We ask
for top_logprobs=20 (same price as 5) and compute weighted@5 from the first five entries only,
with the same `weighted_score_from_logprobs` function, so it matches the paper's method.

Every scored row is appended to a per-split store (one JSON line per row, keyed by its line index
in the split file) as soon as it arrives, so any restart resumes without rescoring saved rows.

Subcommands:
    status                          rows done per split, live batches, spend so far
    sync --split S [--limit N]      score missing rows with concurrent calls (rate-limited)
    batch-submit --split S          submit missing rows to the Batch API in chunks
    batch-poll [--wait]             poll live batches, save finished output into the store
    assemble --split S              write the final, ordered file (never overwrites)
    compare-test                    agreement of the test split with the saved weighted@5 CSV

Stops cleanly (exit code 3) on a quota or billing-limit error, or if the model is gone.
"""

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_ocsai2 import weighted_score_from_logprobs  # noqa: E402

load_dotenv(ROOT / ".env")
import openai  # noqa: E402

MODEL = "ft:gpt-4.1-mini-2025-04-14:peter-organisciak:ocsai2-41m:DEmiasF0"
TAG = "ocsai2_lg_41mini_logprobs20"
SPLITS = {s: ROOT / "data" / "training" / "ocsai2" / f"cluster_split_{s}_lg.jsonl" for s in ("train", "val", "test")}
RESULTS = ROOT / "data" / "results"
WORK = RESULTS / f"{TAG}_work"
STATE = WORK / "batches.json"
TOP_LOGPROBS = 20
WEIGHTED_N = 5

# USD per 1M tokens, fine-tuned gpt-4.1-mini inference (Batch API is half).
PRICE_IN, PRICE_OUT = 0.80, 3.20


class StopRun(Exception):
    """Quota, billing or model-gone error: stop and report, don't retry."""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_split(split):
    rows = []
    with open(SPLITS[split], encoding="utf-8") as f:
        for i, line in enumerate(f):
            msgs = json.loads(line)["messages"]
            rows.append({
                "idx": i,
                "sys_msg": next(m["content"] for m in msgs if m["role"] == "system"),
                "user_prompt": next(m["content"] for m in msgs if m["role"] == "user"),
                "target": int(next(m["content"] for m in msgs if m["role"] == "assistant")) / 10,
            })
    return rows


def store_path(split):
    return WORK / f"{split}.rows.jsonl"


def load_store(split):
    done = {}
    p = store_path(split)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a partial last line from a killed run
                done.setdefault(r["idx"], r)
    return done


def append_rows(split, records):
    WORK.mkdir(parents=True, exist_ok=True)
    with open(store_path(split), "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()


def load_state():
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"batches": []}


def save_state(state):
    WORK.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(STATE)


def request_body(row):
    return {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": row["sys_msg"]},
            {"role": "user", "content": row["user_prompt"]},
        ],
        "temperature": 0,
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": TOP_LOGPROBS,
    }


def make_record(split, idx, content, top, fingerprint, usage, source):
    """top: list of (token, logprob) in the order the API returned them."""
    try:
        prediction = int(content.strip()) / 10
    except (ValueError, TypeError, AttributeError):
        prediction = None
    w5 = c5 = w20 = c20 = None
    if top:
        objs = [SimpleNamespace(token=t, logprob=lp) for t, lp in top]
        w5, c5 = weighted_score_from_logprobs(objs[:WEIGHTED_N], top_n=WEIGHTED_N)
        w20, c20 = weighted_score_from_logprobs(objs, top_n=len(objs))
    return {
        "split": split,
        "idx": idx,
        "content": content,
        "prediction": prediction,
        "weighted_prediction": w5,
        "confidence": c5,
        "weighted_prediction_20": w20,
        "confidence_20": c20,
        "top_logprobs": [[t, lp] for t, lp in top],
        "system_fingerprint": fingerprint,
        "prompt_tokens": usage.get("prompt_tokens") if usage else None,
        "completion_tokens": usage.get("completion_tokens") if usage else None,
        "source": source,
        "scored_at": now(),
    }


def is_stop_error(e):
    code = getattr(e, "code", None) or ""
    msg = str(e).lower()
    if isinstance(e, openai.NotFoundError):
        return True
    if isinstance(e, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return True
    return code in ("insufficient_quota", "billing_hard_limit_reached", "billing_not_active") or \
        "insufficient_quota" in msg or "billing" in msg or "exceeded your current quota" in msg


# ---------------------------------------------------------------- sync

async def _sync(split, limit, concurrency):
    rows = load_split(split)
    done = load_store(split)
    live = live_batch_indices(split)
    todo = [r for r in rows if r["idx"] not in done and r["idx"] not in live]
    if limit:
        todo = todo[:limit]
    print(f"{split}: {len(done)} done, {len(live)} in live batches, scoring {len(todo)} now (concurrency {concurrency})")
    if not todo:
        return
    client = openai.AsyncOpenAI(max_retries=0)
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    stop = asyncio.Event()
    counter = {"n": 0, "fail": 0}
    t0 = time.time()

    async def one(row):
        if stop.is_set():
            return
        async with sem:
            for attempt in range(8):
                if stop.is_set():
                    return
                try:
                    resp = await client.chat.completions.create(**request_body(row))
                    break
                except Exception as e:  # noqa: BLE001
                    if is_stop_error(e):
                        if not stop.is_set():
                            print(f"\nSTOP: {type(e).__name__}: {str(e)[:300]}")
                        stop.set()
                        return
                    if isinstance(e, (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
                                      openai.InternalServerError)):
                        await asyncio.sleep(min(60, 2 ** attempt))
                        continue
                    print(f"\nrow {row['idx']}: {type(e).__name__}: {str(e)[:200]}")
                    counter["fail"] += 1
                    return
            else:
                counter["fail"] += 1
                return
            ch = resp.choices[0]
            top = []
            if ch.logprobs and ch.logprobs.content:
                top = [(t.token, t.logprob) for t in ch.logprobs.content[0].top_logprobs]
            usage = resp.usage.model_dump() if resp.usage else None
            rec = make_record(split, row["idx"], ch.message.content, top, resp.system_fingerprint, usage, "sync")
            async with lock:
                append_rows(split, [rec])
                counter["n"] += 1
                if counter["n"] % 200 == 0:
                    rate = counter["n"] / (time.time() - t0)
                    print(f"  {counter['n']}/{len(todo)} ({rate:.1f}/s)", flush=True)

    await asyncio.gather(*(one(r) for r in todo))
    print(f"{split}: saved {counter['n']} rows this run, {counter['fail']} failed")
    if stop.is_set():
        raise StopRun("quota/billing/model error during sync")


# ---------------------------------------------------------------- batch

def live_batch_indices(split):
    """Row indices in batches that have not been ingested yet (so sync and resubmits skip them)."""
    idx = set()
    for b in load_state()["batches"]:
        if b["split"] == split and not b.get("ingested") and b.get("status") not in ("failed", "cancelled", "expired"):
            idx.update(b["indices"])
    return idx


def batch_submit(split, chunk_size, max_chunks):
    client = openai.OpenAI()
    rows = load_split(split)
    done = load_store(split)
    live = live_batch_indices(split)
    todo = [r for r in rows if r["idx"] not in done and r["idx"] not in live]
    print(f"{split}: {len(done)} done, {len(live)} in live batches, {len(todo)} to submit")
    chunks = [todo[i:i + chunk_size] for i in range(0, len(todo), chunk_size)][:max_chunks]
    state = load_state()
    for chunk in chunks:
        n = len(state["batches"])
        path = WORK / "batch_inputs" / f"{split}_{n:03d}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for r in chunk:
                f.write(json.dumps({"custom_id": f"{split}-{r['idx']}", "method": "POST",
                                    "url": "/v1/chat/completions", "body": request_body(r)},
                                   ensure_ascii=False) + "\n")
        try:
            up = client.files.create(file=open(path, "rb"), purpose="batch")
            entry = {"split": split, "input_path": str(path.relative_to(ROOT)), "input_file_id": up.id,
                     "indices": [r["idx"] for r in chunk], "created_at": now(), "status": "uploaded"}
            state["batches"].append(entry)
            save_state(state)
            b = client.batches.create(input_file_id=up.id, endpoint="/v1/chat/completions",
                                      completion_window="24h",
                                      metadata={"purpose": f"{TAG} {split}"})
            entry["batch_id"] = b.id
            entry["status"] = b.status
            save_state(state)
            print(f"  submitted {b.id}: {len(chunk)} rows ({path.name})")
        except Exception as e:  # noqa: BLE001
            print(f"  submit failed: {type(e).__name__}: {str(e)[:300]}")
            if state["batches"] and state["batches"][-1].get("status") == "uploaded":
                state["batches"][-1]["status"] = "failed"
                state["batches"][-1]["error"] = str(e)[:500]
                save_state(state)
            if is_stop_error(e):
                raise StopRun(str(e))
            break


def ingest_output(client, entry, file_id, kind):
    raw = WORK / "raw" / f"{entry['batch_id']}_{kind}.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        content = client.files.content(file_id).read()
        tmp = raw.with_suffix(".tmp")
        tmp.write_bytes(content)
        tmp.replace(raw)
    return raw


def batch_poll(wait, interval):
    client = openai.OpenAI()
    while True:
        state = load_state()
        pending = 0
        for entry in state["batches"]:
            if entry.get("ingested") or "batch_id" not in entry:
                continue
            b = client.batches.retrieve(entry["batch_id"])
            entry["status"] = b.status
            entry["request_counts"] = b.request_counts.model_dump() if b.request_counts else None
            if b.errors and b.errors.data:
                entry["errors"] = [e.model_dump() for e in b.errors.data]
            rc = entry["request_counts"] or {}
            print(f"  {entry['batch_id']} [{entry['split']}] {b.status} {rc}")
            if b.status in ("completed", "expired", "cancelled", "failed"):
                saved = 0
                if b.output_file_id:
                    raw = ingest_output(client, entry, b.output_file_id, "output")
                    done = load_store(entry["split"])
                    recs = []
                    with open(raw, encoding="utf-8") as f:
                        for line in f:
                            o = json.loads(line)
                            idx = int(o["custom_id"].rsplit("-", 1)[1])
                            resp = o.get("response") or {}
                            if idx in done or resp.get("status_code") != 200:
                                continue
                            body = resp["body"]
                            ch = body["choices"][0]
                            top = []
                            lp = ch.get("logprobs") or {}
                            if lp.get("content"):
                                top = [(t["token"], t["logprob"]) for t in lp["content"][0]["top_logprobs"]]
                            recs.append(make_record(entry["split"], idx, ch["message"]["content"], top,
                                                    body.get("system_fingerprint"), body.get("usage"),
                                                    f"batch:{entry['batch_id']}"))
                            done[idx] = True
                    append_rows(entry["split"], recs)
                    saved = len(recs)
                if b.error_file_id:
                    ingest_output(client, entry, b.error_file_id, "errors")
                entry["ingested"] = True
                entry["rows_saved"] = saved
                entry["finished_at"] = now()
                print(f"    ingested {saved} rows")
                if entry.get("errors"):
                    print(f"    batch errors: {json.dumps(entry['errors'])[:400]}")
            else:
                pending += 1
            save_state(state)
        if not wait or pending == 0:
            return pending
        time.sleep(interval)


# ---------------------------------------------------------------- status, assemble, compare

def spend():
    total = {"sync": [0, 0], "batch": [0, 0]}
    for split in SPLITS:
        for r in load_store(split).values():
            k = "batch" if r["source"].startswith("batch") else "sync"
            total[k][0] += r["prompt_tokens"] or 0
            total[k][1] += r["completion_tokens"] or 0
    usd = sum((t[0] * PRICE_IN + t[1] * PRICE_OUT) / 1e6 * (0.5 if k == "batch" else 1) for k, t in total.items())
    return total, round(usd, 4)


def status():
    for split in SPLITS:
        n = sum(1 for _ in open(SPLITS[split], encoding="utf-8"))
        done = load_store(split)
        bad = sum(1 for r in done.values() if r["prediction"] is None)
        print(f"{split}: {len(done)}/{n} rows saved ({bad} with non-numeric top-1), "
              f"{len(live_batch_indices(split))} in live batches")
    for b in load_state()["batches"]:
        if not b.get("ingested"):
            print(f"  live: {b.get('batch_id')} [{b['split']}] {b.get('status')} {len(b['indices'])} rows")
    tokens, usd = spend()
    print(f"tokens {tokens}  spend ${usd}")


def assemble(split):
    rows = load_split(split)
    done = load_store(split)
    missing = [r["idx"] for r in rows if r["idx"] not in done]
    if missing:
        sys.exit(f"{split}: {len(missing)} rows still missing (first: {missing[:5]}); not assembling")
    out = RESULTS / f"{TAG}_{split}.jsonl"
    with open(out, "x", encoding="utf-8") as f:  # 'x': never overwrite
        for r in rows:
            rec = done[r["idx"]]
            f.write(json.dumps({"split": split, "idx": r["idx"], "sys_msg": r["sys_msg"],
                                "user_prompt": r["user_prompt"], "target": r["target"],
                                **{k: v for k, v in rec.items() if k not in ("split", "idx")}},
                               ensure_ascii=False) + "\n")
    print(f"wrote {out} ({len(rows)} rows)")


def compare_test():
    import numpy as np
    import pandas as pd
    from scipy.stats import pearsonr
    saved = pd.read_csv(RESULTS / "ocsai2_lg_41mini_eval_weighted5.csv")
    rows = load_split("test")
    assert len(saved) == len(rows) and (saved["user_prompt"] == [r["user_prompt"] for r in rows]).all()
    done = load_store("test")
    new = pd.DataFrame([done[i] for i in sorted(done)]).set_index("idx")
    s = saved.loc[new.index]
    out = {"n_compared": int(len(new))}
    out["top1_exact"] = round(float((new["prediction"] == s["prediction"]).mean()), 4)
    out["top1_within_0.2"] = round(float(((new["prediction"] - s["prediction"]).abs() <= 0.2001).mean()), 4)
    v = new["weighted_prediction"].notna() & s["weighted_prediction"].notna()
    out["weighted5_r_new_vs_saved"] = round(float(pearsonr(new.loc[v, "weighted_prediction"],
                                                           s.loc[v, "weighted_prediction"])[0]), 4)
    d = (new.loc[v, "weighted_prediction"] - s.loc[v, "weighted_prediction"]).abs()
    out["weighted5_mean_abs_diff"] = round(float(d.mean()), 4)
    out["weighted5_max_abs_diff"] = round(float(d.max()), 4)
    out["weighted5_exact_4dp"] = round(float((d < 1e-9).mean()), 4)
    out["confidence_mean_new"] = round(float(new["confidence"].mean()), 4)
    out["confidence_mean_saved"] = round(float(s["confidence"].mean()), 4)
    t = np.array([r["target"] for r in rows])[new.index]
    out["r_target_new_weighted5"] = round(float(pearsonr(t[v.values], new.loc[v, "weighted_prediction"])[0]), 4)
    out["r_target_saved_weighted5_same_rows"] = round(float(pearsonr(t[v.values], s.loc[v, "weighted_prediction"])[0]), 4)
    out["r_target_new_top1"] = round(float(pearsonr(t[new["prediction"].notna().values],
                                                    new["prediction"].dropna())[0]), 4)
    # are logprobs coarsely quantized? share of top-1 logprobs that are multiples of 0.125
    lp1 = np.array([r["top_logprobs"][0][1] for r in new.to_dict("records") if r["top_logprobs"]])
    out["share_top1_logprob_multiple_of_0.125"] = round(float((np.abs(lp1 * 8 - np.round(lp1 * 8)) < 1e-6).mean()), 4)
    out["n_distinct_top1_logprobs"] = int(len(np.unique(np.round(lp1, 6))))
    print(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    p = sub.add_parser("sync")
    p.add_argument("--split", required=True, choices=SPLITS)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--concurrency", type=int, default=16)
    p = sub.add_parser("batch-submit")
    p.add_argument("--split", required=True, choices=SPLITS)
    p.add_argument("--chunk-size", type=int, default=20000)
    p.add_argument("--max-chunks", type=int, default=100)
    p = sub.add_parser("batch-poll")
    p.add_argument("--wait", action="store_true")
    p.add_argument("--interval", type=int, default=120)
    p = sub.add_parser("assemble")
    p.add_argument("--split", required=True, choices=SPLITS)
    sub.add_parser("compare-test")
    a = ap.parse_args()
    try:
        if a.cmd == "status":
            status()
        elif a.cmd == "sync":
            asyncio.run(_sync(a.split, a.limit, a.concurrency))
        elif a.cmd == "batch-submit":
            batch_submit(a.split, a.chunk_size, a.max_chunks)
        elif a.cmd == "batch-poll":
            batch_poll(a.wait, a.interval)
        elif a.cmd == "assemble":
            assemble(a.split)
        elif a.cmd == "compare-test":
            compare_test()
    except StopRun as e:
        print(f"STOPPED: {e}")
        status()
        sys.exit(3)


if __name__ == "__main__":
    main()
