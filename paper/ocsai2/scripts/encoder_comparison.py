"""Section D of the mock-review numbers: pooled-target vs. per-language-target open encoder.

Runs analysis A (cross-language spread within held-out multi-language clusters; mean signed error
by language; within-idea language offsets) and B (r against both targets, all rows and rows whose
targets differ) for each model given, side by side, with Ocsai 2 GPT-4.1-mini w@5 for reference.

Models are test.csv files written by ocsai-local's ocsai2_regression.py (or the copy
scripts/encoder_regression_origtargets.py); they are row-aligned with the dual-target eval file.

Run: uv run --project ~/workprojects/ocs/ocsai-py python scripts/encoder_comparison.py \
       pooled=PATH/test.csv [original=PATH/test.csv]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mock_review_numbers as mrn  # noqa: E402

OUT = mrn.OUT


def main(specs):
    e, _ = mrn.load()
    dual = pd.read_csv(mrn.REPO / "data/results/ocsai2_lg_41mini_dual_eval_weighted5.csv", usecols=["user_prompt"])
    assert (dual.user_prompt.values == e.user_prompt.values).all()
    models = {"GPT-4.1-mini w@5": "weighted_prediction"}
    for spec in specs:
        name, path = spec.split("=", 1)
        t = pd.read_csv(path)
        assert len(t) == len(e) and (t.user_prompt.values == e.user_prompt.values).all(), name
        e[f"enc_{name}"] = t.predicted.values
        models[f"encoder, {name} targets"] = f"enc_{name}"
    nl = e.groupby("final_cluster").language.nunique()
    m = e[e.final_cluster.isin(nl[nl >= 2].index)].copy()
    e["changed"] = (e.cluster_target - e.original_target).abs() > 0.001
    cid, inv = np.unique(e.final_cluster.values, return_inverse=True)
    M = mrn.boot_matrix(len(cid))
    rows, langrows, fe = [], [], []
    spreads, pairdiffs = {}, {}
    for lab, col in list(models.items()) + [("human original targets", "original_target")]:
        L = m.groupby(["final_cluster", "language"]).apply(lambda g: mrn.wmean(g, col), include_groups=False)
        sp = L.groupby(level=0).agg(lambda x: x.max() - x.min())
        spreads[lab] = sp
        lo, hi = mrn.boot_mean_by_cluster(sp.values)
        row = dict(model=lab, spread_mean=sp.mean(), spread_lo=lo, spread_hi=hi, spread_median=sp.median(),
                   spread_gt_0_5=(sp.round(6) > 0.5).mean(), n_clusters=len(sp))
        # pairwise cross vs same language
        P = []
        for c, g in m.groupby("final_cluster"):
            v, lg = g[col].values, g.language.values
            i, j = np.triu_indices(len(g), 1)
            P.append(pd.DataFrame(dict(final_cluster=c, same=lg[i] == lg[j], d=np.abs(v[i] - v[j]))))
        P = pd.concat(P)
        per = P.groupby(["final_cluster", "same"]).d.mean().unstack().dropna()
        diff = per[False] - per[True]
        pairdiffs[lab] = diff
        lo, hi = mrn.boot_mean_by_cluster(diff.values)
        row.update(pair_cross=per[False].mean(), pair_same=per[True].mean(), pair_diff=diff.mean(),
                   pair_diff_lo=lo, pair_diff_hi=hi, pair_clusters=len(per))
        if col != "original_target":
            for subset, d in [("all", e), ("changed", e[e.changed])]:
                ra, rb, dd, lo, hi = mrn.boot_rdiff(d, col, "cluster_target", "original_target",
                                                    M if subset == "all" else None)
                row.update({f"{subset}_r_pooled": ra, f"{subset}_r_original": rb, f"{subset}_diff": dd,
                            f"{subset}_lo": lo, f"{subset}_hi": hi})
            for tcol, tlab in [("cluster_target", "pooled"), ("original_target", "original")]:
                err = (e[col] - e[tcol]).values
                sd = []
                for lang in sorted(e.language.unique()):
                    sel = (e.language == lang).values
                    s = np.bincount(inv[sel], weights=err[sel], minlength=len(cid))
                    n = np.bincount(inv[sel], minlength=len(cid)).astype(float)
                    blo, bhi = mrn.ci((s @ M) / (n @ M))
                    langrows.append(dict(model=lab, target=tlab, language=lang, n=int(sel.sum()),
                                         mse=err[sel].mean(), lo=blo, hi=bhi))
                    sd.append(err[sel].mean())
                row[f"sd_of_language_mse_{tlab}"] = np.std(sd)
        fit = smf.ols(f"{col} ~ C(final_cluster) + C(language, Treatment('eng'))", data=m).fit(
            cov_type="cluster", cov_kwds={"groups": m.final_cluster.astype(int)})
        cis = fit.conf_int()
        for name, b in fit.params.items():
            if "language" in name:
                fe.append(dict(model=lab, language=name.split("T.")[1].rstrip("]"), coef=b, lo=cis.loc[name, 0],
                               hi=cis.loc[name, 1]))
        rows.append(row)
    a, b = "encoder, original targets", "encoder, pooled targets"
    if a in spreads:
        for nm, dct in [("cross-language spread", spreads), ("cross minus same pair gap", pairdiffs)]:
            d = (dct[a] - dct[b]).dropna()
            lo, hi = mrn.boot_mean_by_cluster(d.values)
            print(f"Paired, per-language minus pooled encoder, {nm}: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], "
                  f"n clusters {len(d)}, pooled smaller in {(d > 0).mean():.0%} (ties {(d == 0).mean():.0%})")
            rows.append(dict(model=f"paired diff ({nm}): original minus pooled encoder", spread_mean=d.mean(),
                             spread_lo=lo, spread_hi=hi, n_clusters=len(d)))
    R, Lg, F = pd.DataFrame(rows), pd.DataFrame(langrows), pd.DataFrame(fe)
    R.round(4).to_csv(OUT / "D_encoder_summary.csv", index=False)
    Lg.round(4).to_csv(OUT / "D_encoder_signed_error.csv", index=False)
    F.round(4).to_csv(OUT / "D_encoder_within_idea_offsets.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(R.round(3).T.to_string())
        print(Lg.pivot_table(index="language", columns=["model", "target"], values="mse").round(3).to_string())
        print(F.pivot_table(index="language", columns="model", values="coef").round(3).to_string())
        print("mean |within-idea offset| by model:", F.assign(a=F.coef.abs()).groupby("model").a.mean().round(3).to_dict())


if __name__ == "__main__":
    main(sys.argv[1:])
