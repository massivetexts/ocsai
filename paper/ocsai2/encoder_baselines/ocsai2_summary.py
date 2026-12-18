"""Summarize Ocsai 2 local results next to the saved GPT-4.1 and Gemma 3 270M predictions.

All rows use the same 14,486 v1 test responses, with language and original targets from the
row-aligned GPT-4.1-mini dual-target file. Writes JSON and Markdown tables.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocsai2_regression import DATA, load, report, test_frame

RES = DATA / "results"
LANGS = ["eng", "chi", "ger", "ita", "dut", "pol", "fre", "rus", "heb", "ara", "spa"]


def saved(name, column):
    f = pd.read_csv(RES / name)
    base = test_frame(load("test"))
    if not (f.user_prompt.values == base.user_prompt.values).all():
        raise ValueError(f"{name} is not row-aligned with the test JSONL")
    base["predicted"] = f[column].values
    return base


def main(run):
    run = Path(run)
    rows = {
        "GPT-4.1-mini, weighted@5": saved("ocsai2_lg_41mini_eval_weighted5.csv", "weighted_prediction"),
        "GPT-4.1-nano, weighted@5": saved("ocsai2_lg_41nano_eval_weighted5.csv", "weighted_prediction"),
        "Gemma 3 270M, weighted@5": saved("ocsai2_lg_gemma270m_xdoty_eval_weighted5.csv", "weighted_prediction"),
    }
    extra = {}
    for name, label in [("me5-small", "multilingual-e5-small"), ("pmminilm-l12", "multilingual MiniLM-L12"),
                        ("mt5-small", "mT5-small encoder"), ("xlmr-base", "XLM-R base")]:
        f = run / name / "test.csv"
        if f.exists():
            rows[label] = pd.read_csv(f)
            extra[label] = json.loads((run / name / "result.json").read_text())
    for name, label in [("frozen-me5", "Frozen multilingual-e5-small + ridge"), ("tfidf", "TF–IDF n-grams + ridge")]:
        f = (run if (run / "baselines").exists() else run.parent / "20261213-1743-oom") / "baselines" / f"{name}-test.csv"
        if f.exists():
            rows[label] = pd.read_csv(f)
            extra[label] = json.loads(f.with_name(f"{name}-result.json").read_text())
    out = {k: report(v) for k, v in rows.items()}
    for k, v in out.items():
        if rows[k].predicted.isna().any():
            raise ValueError(f"missing predictions in {k}")
    lines = ["| Model | r | RMSE | MAE | Bias | r (original targets) |", "|---|---:|---:|---:|---:|---:|"]
    for k, v in out.items():
        o, g = v["overall"], v["original_targets"]
        lines.append(f"| {k} | {o['r']:.3f} | {o['rmse']:.3f} | {o['mae']:.3f} | {o['bias']:+.3f} | {g['r']:.3f} |")
    n = out[next(iter(out))]["by_language"]
    lines += ["", "| Model | " + " | ".join(f"{l} ({n[l]['n']:,})" for l in LANGS) + " |",
              "|---|" + "---:|" * len(LANGS)]
    for k, v in out.items():
        lines.append(f"| {k} | " + " | ".join(f"{v['by_language'][l]['r']:.3f}" for l in LANGS) + " |")
    md = "\n".join(lines)
    (run / "summary.md").write_text(md + "\n")
    (run / "summary.json").write_text(json.dumps(dict(metrics=out, runs={k: {x: y for x, y in v.items() if x != "test"}
                                                                          for k, v in extra.items()}), indent=2))
    print(md)


if __name__ == "__main__":
    main(sys.argv[1])
