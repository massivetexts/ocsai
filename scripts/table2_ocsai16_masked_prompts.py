"""Ocsai 1.6 (GPT-4o-mini) scoring with withheld prompt fields, for the paper's Table 2.

The paper's Table 2 "Minimal prompt" column came from an Ocsai 1.5 (GPT-3.5) run; no Ocsai 1.6
minimal-prompt run was saved. This re-runs notebook cell 18 of
notebooks/evaluation/Ocsai1_5_evaluation.ipynb on the same test rows as the saved full-prompt run
(data/results/ocsai-1.5/ocsai-1.5.1-default_split-async-all-scored-w-detail.csv):

  minimal     prompt_exclude_prob=1, detail_exclude_prob=1, everything else included (cell 18)
  no_detail   detail_exclude_prob=1 only (item prompt kept), matching the saved Ocsai 1.5
              no-detail run, so the two withheld fields can be told apart

Requests go through the Batch API with temperature 0, max_tokens 4 and top-20 logprobs. Raw outputs,
parsed scores, metadata and a batch manifest are written next to the saved full-prompt run.

Usage: python table2_ocsai16_masked_prompts.py {estimate,submit,collect,parse}
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ocsai.prompter import Ocsai1p5_Prompter  # noqa: E402

DATA = Path(os.environ.get("OCSAI_DATA_ROOT", Path.home() / "workprojects/ocs/ocsai-py/data"))
OUT = DATA / "results" / "ocsai-1.5"
FULL = OUT / "ocsai-1.5.1-default_split-async-all-scored-w-detail.csv"
MODEL = "ft:gpt-4o-mini-2024-07-18:peter-organisciak:ocsai15-lg-7-31:9rEaD9CY"
SYS_MSG = "You are a creativity judge, scoring tests of originality."
BASE = dict(action_exclude_prob=0, task_type_exclude_prob=0, prompt_exclude_prob=0,
            language_exclude_prob=0, question_exclude_prob=0, detail_exclude_prob=0, no_flags=True)
CONDITIONS = {
    "minimal": {**BASE, "prompt_exclude_prob": 1, "detail_exclude_prob": 1},
    "no_detail": {**BASE, "detail_exclude_prob": 1},
}
PRICE_IN, PRICE_OUT = 0.15, 0.60  # USD per 1M tokens, fine-tuned gpt-4o-mini via Batch API (assumed)
BUDGET = 10.0
MANIFEST = OUT / "ocsai-1.5.1-default_split-batch-masked-prompts.manifest.json"


def stem(cond):
    return OUT / f"ocsai-1.5.1-default_split-batch-{cond.replace('_', '-')}"


def client():
    from openai import OpenAI
    if not os.environ.get("OPENAI_API_KEY"):
        for line in open(DATA.parent / ".env"):
            if line.startswith("OPENAI_API_KEY="):
                os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip('"')
    return OpenAI()


def rows():
    d = pd.read_csv(FULL)
    p = Ocsai1p5_Prompter()
    # the saved full-prompt run must be reproducible from the row fields
    rebuilt = [p.craft_prompt(item=r.prompt, response=r.response, task_type=r.type, question=r.question,
                              language=r.language, **BASE) for r in d.itertuples()]
    mism = sum(a != b for a, b in zip(rebuilt, d.llmprompt))
    assert mism == 0, f"{mism} full prompts differ from the saved run"
    return d


def prompts(d, cond):
    p = Ocsai1p5_Prompter()
    return [p.craft_prompt(item=r.prompt, response=r.response, task_type=r.type, question=r.question,
                           language=r.language, **CONDITIONS[cond]) for r in d.itertuples()]


def body(text):
    return {"model": MODEL, "temperature": 0, "max_tokens": 4, "logprobs": True, "top_logprobs": 20,
            "messages": [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": text}]}


def manifest():
    if MANIFEST.exists():
        return json.load(open(MANIFEST))
    return {"description": __doc__.strip().split("\n")[0], "model_id": MODEL, "source_rows": str(FULL),
            "conditions": CONDITIONS, "batches": []}


def save(m):
    tmp = MANIFEST.with_suffix(".tmp")
    json.dump(m, open(tmp, "w"), indent=2)
    tmp.replace(MANIFEST)


def estimate(_):
    import tiktoken
    enc = tiktoken.get_encoding("o200k_base")
    d = rows()
    total = 0
    for cond in CONDITIONS:
        ntok = sum(len(enc.encode(SYS_MSG + t)) + 12 for t in prompts(d, cond))
        cost = ntok / 1e6 * PRICE_IN + len(d) * 4 / 1e6 * PRICE_OUT
        total += cost
        print(f"{cond}: {len(d)} rows, {ntok:,} input tokens, est. ${cost:.2f}")
    print(f"total est. ${total:.2f} (budget ${BUDGET})")
    return total


def submit(args):
    if estimate(args) * 2 > BUDGET:  # 2x margin for price uncertainty
        sys.exit("estimate too close to budget; not submitting")
    c = client()
    d = rows()
    m = manifest()
    for cond in CONDITIONS:
        if any(b["condition"] == cond and not str(b.get("collected", "")).startswith("abandoned")
               for b in m["batches"]):
            print(cond, "already submitted")
            continue
        req = Path(str(stem(cond)) + ".requests.jsonl")
        with open(req, "w") as f:
            for r, text in zip(d.itertuples(), prompts(d, cond)):
                f.write(json.dumps({"custom_id": r.id, "method": "POST", "url": "/v1/chat/completions",
                                    "body": body(text)}) + "\n")
        up = c.files.create(file=open(req, "rb"), purpose="batch")
        b = c.batches.create(input_file_id=up.id, endpoint="/v1/chat/completions", completion_window="24h",
                             metadata={"project": "ocsai2 paper table 2", "condition": cond})
        m["batches"].append({"condition": cond, "batch_id": b.id, "input_file_id": up.id,
                             "requests_file": str(req), "n": len(d),
                             "created": datetime.now(timezone.utc).isoformat()})
        save(m)
        print("submitted", cond, b.id)


def collect(_):
    c = client()
    m = manifest()
    for b in m["batches"]:
        if b.get("collected"):
            continue
        info = c.batches.retrieve(b["batch_id"])
        b["status"] = info.status
        b["request_counts"] = info.request_counts.model_dump() if info.request_counts else None
        print(b["condition"], b["batch_id"], info.status, b["request_counts"])
        if info.status == "completed":
            raw = Path(str(stem(b["condition"])) + "_raw.jsonl")
            n = 0
            with open(raw, "w") as f:
                for fid in [info.output_file_id, info.error_file_id]:
                    if fid:
                        for line in c.files.content(fid).text.splitlines():
                            f.write(line + "\n")
                            n += 1
            b["collected"] = datetime.now(timezone.utc).isoformat()
            b["raw_file"] = str(raw)
            b["n_lines"] = n
            b["finished_at"] = datetime.fromtimestamp(info.completed_at, timezone.utc).isoformat()
        elif info.status in ("failed", "expired", "cancelled"):
            b["collected"] = "abandoned:" + info.status
    save(m)


def weighted5(top):
    tp = []
    for t in top:
        try:
            s = int(t["token"].strip())
        except (ValueError, TypeError):
            continue
        if 10 <= s <= 50:
            tp.append((s / 10, np.exp(t["logprob"])))
    tp = tp[:5]
    if not tp:
        return None
    s, w = zip(*tp)
    return float(np.average(s, weights=w))


def parse(_):
    d = pd.read_csv(FULL)
    m = manifest()
    summary = {}
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0}
    for cond in CONDITIONS:
        raw = Path(str(stem(cond)) + "_raw.jsonl")
        if not raw.exists():
            continue
        recs = {}
        u = {"prompt_tokens": 0, "completion_tokens": 0}
        for line in open(raw):
            r = json.loads(line)
            if not r.get("response") or r["response"].get("status_code") != 200:
                continue
            bd = r["response"]["body"]
            ch = bd["choices"][0]
            content = ch["message"]["content"] or ""
            lp = (ch.get("logprobs") or {}).get("content") or []
            try:
                score = float(content.split("SCORE:")[1].split("\n")[0]) / 10
            except (IndexError, ValueError):
                score = np.nan
            k = next((i for i, t in enumerate(lp) if t["token"].strip().isdigit()), None)
            w = weighted5(lp[k]["top_logprobs"][:5]) if k is not None else None
            recs[r["custom_id"]] = (score, w, content)
            for key in u:
                u[key] += bd["usage"][key]
        out = d.drop(columns=["llmprompt", "score", "confidence", "flags", "n", "score_type", "token_count"])
        out["llmprompt"] = prompts(d, cond)
        out["score"] = out.id.map(lambda i: recs.get(i, (np.nan,))[0])
        out["weighted5"] = out.id.map(lambda i: recs.get(i, (None, None))[1])
        out["raw"] = out.id.map(lambda i: recs.get(i, (None, None, None))[2])
        out.to_csv(str(stem(cond)) + ".csv", index=False)
        json.dump({"client": "batch", "testdata": "default_split=test", "date": datetime.now().date().isoformat(),
                   "model_id": MODEL, "prompt_kwargs": CONDITIONS[cond], "usage": u,
                   "notes": f"Ocsai 1.6 {cond} prompt for paper Table 2; same rows as {FULL.name}."},
                  open(str(stem(cond)) + ".metadata.json", "w"), indent=2)
        uses = out[out.type == "uses"]
        full = d[d.type == "uses"]
        per = pd.DataFrame({
            "full": full.groupby("language").apply(lambda g: g.target.corr(g.score), include_groups=False),
            cond: uses.groupby("language").apply(lambda g: g.target.corr(g.score), include_groups=False),
            cond + "_w5": uses.groupby("language").apply(lambda g: g.target.corr(g.weighted5), include_groups=False),
            "n": uses.groupby("language").size(),
            "missing": uses.groupby("language").score.apply(lambda s: int(s.isna().sum())),
        })
        summary[cond] = per
        for key in usage_total:
            usage_total[key] += u[key]
        print(cond)
        print(per.round(3).to_string())
    cost = usage_total["prompt_tokens"] / 1e6 * PRICE_IN + usage_total["completion_tokens"] / 1e6 * PRICE_OUT
    m["usage"] = usage_total
    m["est_cost_usd"] = round(cost, 3)
    save(m)
    print("usage", usage_total, f"est. ${cost:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["estimate", "submit", "collect", "parse"])
    a = ap.parse_args()
    {"estimate": estimate, "submit": submit, "collect": collect, "parse": parse}[a.cmd](a)
