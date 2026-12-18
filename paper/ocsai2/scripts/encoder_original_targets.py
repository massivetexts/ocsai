"""Write copies of the Ocsai 2 train/val JSONL with ORIGINAL per-language targets.

For the comparison model in the mock-review note (section D): the Appendix B open encoder
(multilingual-e5-small regressor) retrained on the same rows, same inputs, same order, with each
row's label replaced by its source response's original per-language rating (`old_target` in
cluster_grouped_scores.csv) instead of the pooled cluster mean.

  * Original-language rows: the response's own (within-language, judgment-weighted) rating.
  * Synthetic translation rows: the rating of the response they were translated from, found by
    matching the translation text in that cluster's `response_<lang>` column. If several source
    responses in the cluster share that translation, their ratings are averaged (judgment-weighted).

The JSONL files are shuffled relative to ocsai2_final_sample.csv, so rows are matched on
(prompt, response, pooled target). Rows with identical keys are interchangeable inputs, so their
original targets are assigned in arbitrary order within the key (the multiset is preserved).
Labels are rounded to 0.1 and written as 10-50 integers, like the pooled JSONL.

Run: uv run --project ~/workprojects/ocs/ocsai-py python scripts/encoder_original_targets.py OUTDIR
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.home() / "workprojects/ocs/ocsai-py"
SPLITS = REPO / "data/training/ocsai2"
LANGS = ["ara", "chi", "dut", "eng", "fre", "ger", "heb", "ita", "pol", "rus", "spa"]


def parse(content):
    resp = re.search(r"RESPONSE: `(.*?)`(?:\n\n## Details|\s*$)", content, flags=re.S).group(1)
    prm = re.search(r"PROMPT: (.*?)\n", content).group(1)
    return prm, resp


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    fs = pd.read_csv(SPLITS / "ocsai2_final_sample.csv")
    cols = ["final_cluster", "prompt", "response", "language", "old_target", "old_rater_count"]
    cg = pd.read_csv(SPLITS / "cluster_grouped_scores.csv", usecols=cols + [f"response_{lang}" for lang in LANGS])
    cg = cg.dropna(subset=["final_cluster"])
    # original-language lookup
    orig = cg.assign(wx=cg.old_target * cg.old_rater_count).groupby(
        ["final_cluster", "prompt", "response", "language"]).agg(wx=("wx", "sum"), w=("old_rater_count", "sum"))
    orig = (orig.wx / orig.w).to_dict()
    # translation lookup: (cluster, target language, translated text) -> weighted mean of source ratings
    tr = defaultdict(lambda: [0.0, 0.0])
    for lang in LANGS:
        c = f"response_{lang}"
        sub = cg[cg[c].notna()]
        for k, x, w in zip(zip(sub.final_cluster, sub[c].astype(str).str.strip()), sub.old_target, sub.old_rater_count):
            v = tr[(k[0], lang, k[1])]
            v[0] += x * w
            v[1] += w
    report = {}
    for split in ["train", "val"]:
        sub = fs[fs.cluster_split == split].copy()
        ot, how = [], []
        for r in sub.itertuples():
            if not r.translated:
                v = orig.get((r.final_cluster, r.prompt, r.response, r.language))
                ot.append(v)
                how.append("original" if v is not None else "missing")
            else:
                v = tr.get((r.final_cluster, r.language, str(r.response).strip()))
                ot.append(v[0] / v[1] if v else None)
                how.append("translation" if v else "missing")
        sub["original_target"] = ot
        sub["how"] = how
        miss = sub.original_target.isna()
        # fallback for unmatched rows: keep the pooled target (counted and reported)
        sub.loc[miss, "original_target"] = sub.loc[miss, "target"]
        groups = defaultdict(list)
        for r in sub.itertuples():
            groups[(r.prompt, r.response, round(r.target, 1))].append(r.original_target)
        rows = [json.loads(line) for line in open(SPLITS / f"cluster_split_{split}_lg.jsonl")]
        n_changed = 0
        unmatched = 0
        with open(out / f"cluster_split_{split}_lg.jsonl", "w") as f:
            for m in rows:
                prm, resp = parse(m["messages"][1]["content"])
                y = int(m["messages"][2]["content"]) / 10
                g = groups.get((prm, resp, round(y, 1)))
                if not g:
                    unmatched += 1
                    new = y
                else:
                    new = g.pop()
                lab = int(round(new * 10))
                n_changed += lab != int(m["messages"][2]["content"])
                m = {"messages": m["messages"][:2] + [{"role": "assistant", "content": str(lab)}]}
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        report[split] = dict(rows=len(rows), jsonl_unmatched=unmatched, label_changed=n_changed,
                             how=sub.how.value_counts().to_dict(),
                             r_pooled_original=float(np.corrcoef(sub.target, sub.original_target)[0, 1]))
        print(split, report[split], flush=True)
    (out / "build_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
