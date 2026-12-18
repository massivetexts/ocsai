"""Pearson r with human ratings per dataset and model, with percentile bootstrap 95% CIs.

The bootstrap resamples participants where the release has participant ids (several responses
per person are not independent), otherwise responses. 2,000 draws, seed 52. Rows a model could
not score (unparseable output, T5 inputs over 512 tokens) are dropped for that model only; the
`n` column is per model. Datasets with fewer than MIN_N scored rows are not reported.

Outputs: RESULTS/unseen_r_by_dataset.csv and a printed table.
"""
import json

import numpy as np
import pandas as pd

from common import PREP, RESULTS

MIN_N = 100
DRAWS = 2000
PRIMARY = {"ocsai2": "weighted5", "ocsai1.6": "top1", "ocsai1_t5": "top1"}


def boot_r(df, x, y, groups, rng):
    if groups is None:
        idx = np.arange(len(df))
        draws = [rng.choice(idx, len(idx)) for _ in range(DRAWS)]
    else:
        by = df.groupby(groups).indices
        keys = list(by)
        draws = [np.concatenate([by[keys[j]] for j in rng.choice(len(keys), len(keys))]) for _ in range(DRAWS)]
    xv, yv = df[x].to_numpy(float), df[y].to_numpy(float)
    rs = [np.corrcoef(xv[i], yv[i])[0, 1] for i in draws]
    return np.nanpercentile(rs, [2.5, 97.5])


def load_preds():
    parts = []
    p = RESULTS / "openai_predictions.csv"
    if p.exists():
        o = pd.read_csv(p)
        parts.append(o)
    p = RESULTS / "ocsai1_t5_predictions.csv"
    if p.exists():
        t = pd.read_csv(p).drop_duplicates("row_id", keep="last")
        parts.append(t[["row_id", "model", "top1", "raw"]])
    return pd.concat(parts, ignore_index=True)


def main():
    items = pd.read_csv(PREP / "unseen_items.csv")
    audit = pd.read_csv(PREP / "overlap_audit.csv")
    preds = load_preds()
    d = preds.merge(items, on="row_id", how="inner")
    rng = np.random.default_rng(52)
    out = []
    for (ds, model), g in d.groupby(["dataset", "model"]):
        for col in ["top1", "weighted5"]:
            if col not in g or g[col].isna().all():
                continue
            h = g.dropna(subset=[col, "target"]).reset_index(drop=True)
            if len(h) < MIN_N or h[col].std() == 0:
                continue
            groups = "participant" if h.participant.notna().all() and h.participant.nunique() < len(h) else None
            r = h[col].corr(h.target)
            lo, hi = boot_r(h, col, "target", groups, rng)
            a = audit[(audit.dataset == ds) & (audit.model == model)]
            out.append(dict(dataset=ds, model=model, score=col, primary=PRIMARY[model] == col,
                            n=len(h), n_items=len(items[items.dataset == ds]), r=r, lo=lo, hi=hi,
                            boot_unit="participant" if groups else "response",
                            task=g.task.iloc[0], language=g.language.iloc[0],
                            construct=g.construct.iloc[0], target_kind=g.target_kind.iloc[0],
                            task_seen=bool(a.task_seen.iloc[0]) if len(a) else None,
                            lang_seen=bool(a.lang_seen.iloc[0]) if len(a) else None,
                            resp_long_overlap=float(a.resp_long.iloc[0]) if len(a) else None))
    res = pd.DataFrame(out)
    res.to_csv(RESULTS / "unseen_r_by_dataset.csv", index=False)
    pr = res[res.primary].copy()
    pr["cell"] = pr.apply(lambda x: f"{x.r:.2f} [{x.lo:.2f}, {x.hi:.2f}]", axis=1)
    wide = pr.pivot_table(index=["dataset", "task", "language"], columns="model", values="cell", aggfunc="first")
    nn = pr.pivot_table(index=["dataset", "task", "language"], columns="model", values="n", aggfunc="first")
    pd.set_option("display.width", 250, "display.max_rows", 200)
    print(wide.join(nn, rsuffix="_n").to_string())
    # coverage for T5: how many rows were too long
    t5 = RESULTS / "ocsai1_t5_predictions.csv"
    if t5.exists():
        t = pd.read_csv(t5).merge(items[["row_id", "dataset"]], on="row_id")
        print(t.groupby("dataset").truncated.mean().loc[lambda s: s > 0].round(3).to_string())
    u = RESULTS / "openai_usage.json"
    if u.exists():
        print(json.load(open(u))["est_total_usd"], "USD estimated OpenAI spend")


if __name__ == "__main__":
    main()


def paired_differences(a_col="ocsai2_weighted5", b_col="ocsai1.6_top1", tag="ocsai2_vs_16"):
    """Ocsai 2 minus Ocsai 1.6 in r on the same rows, participant bootstrap.

    Default compares each model's paper scoring (Ocsai 2 W@5, Ocsai 1.6 top-1); the matched
    comparisons (W@5 vs W@5, top-1 vs top-1) separate model from scoring method."""
    items = pd.read_csv(PREP / "unseen_items.csv")
    o = pd.read_csv(RESULTS / "openai_predictions.csv")
    w = o.pivot_table(index="row_id", columns="model", values=["top1", "weighted5"])
    w.columns = [f"{m}_{c}" for c, m in w.columns]
    d = w.reset_index().merge(items, on="row_id").dropna(subset=[a_col, b_col])
    rng = np.random.default_rng(52)
    rows = []
    for ds, g in d.groupby("dataset"):
        g = g.reset_index(drop=True)
        if len(g) < MIN_N:
            continue
        a, b, y = (g[c].to_numpy(float) for c in [a_col, b_col, "target"])
        use_p = g.participant.notna().all() and g.participant.nunique() < len(g)
        by = list(g.groupby("participant").indices.values()) if use_p else None
        diffs = []
        for _ in range(DRAWS):
            i = (np.concatenate([by[j] for j in rng.choice(len(by), len(by))]) if use_p
                 else rng.choice(len(g), len(g)))
            diffs.append(np.corrcoef(a[i], y[i])[0, 1] - np.corrcoef(b[i], y[i])[0, 1])
        diff = np.corrcoef(a, y)[0, 1] - np.corrcoef(b, y)[0, 1]
        lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
        p = 2 * min(np.mean(np.array(diffs) <= 0), np.mean(np.array(diffs) >= 0))
        rows.append(dict(dataset=ds, n=len(g), diff=diff, lo=lo, hi=hi, p_boot=max(p, 1 / DRAWS)))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / f"unseen_paired_{tag}.csv", index=False)
    print(tag, "median diff", round(out["diff"].median(), 3), "| 2 ahead:", int((out["diff"] > 0).sum()), "of", len(out),
          "| CI excludes 0 in favour of 2:", int((out.lo > 0).sum()), "| of 1.6:", int((out.hi < 0).sum()))
    return out


if __name__ == "__main__" and "--paired" in __import__("sys").argv:
    paired_differences()
    paired_differences("ocsai2_weighted5", "ocsai1.6_weighted5", "ocsai2_vs_16_w5")
    paired_differences("ocsai2_top1", "ocsai1.6_top1", "ocsai2_vs_16_top1")
