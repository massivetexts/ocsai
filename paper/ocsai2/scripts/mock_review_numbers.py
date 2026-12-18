"""Numbers for the 2026-12-17 mock BRM review of the Ocsai 2 paper (saved predictions only).

A. Same idea, same score, on predictions: within-cluster spread of predictions across
   languages vs. the human spread and the model's within-language (phrasing) spread;
   mean signed error by language; regression of prediction on pooled target + language.
B. Dual-target test restricted to rows whose pooled and original targets differ.
C. What "rater count" is: rating columns per source, judgments = participants x raters,
   copied ratings for duplicate responses, Arabic1, the toothpick/stool/"130" examples.
D. Test r when cluster targets are re-weighted (per response, per distinct rater, per study).

Model: Ocsai 2 GPT-4.1-mini, weighted@5 (top-1 where cheap). Test set: 14,486 rows.
No API calls; reads saved files only. Cluster bootstrap resamples Ocsai 2 clusters.

Inputs (parent repo, read only):
  data/results/ocsai2_lg_41mini_dual_eval_weighted5.csv   predictions (w@5 and top-1), both targets
  data/results/ocsai2_lg_41mini_dual_eval.csv             earlier top-1 run (row-aligned)
  data/training/ocsai2/cluster_split_test_dual_targets.csv  cluster id, judgment counts
  data/training/ocsai2/cluster_grouped_scores.csv         all clustered responses, src, participants
  data/datasets/*.csv, data/raw/multiaut_0/*.csv          per-participant rows, raw rating columns

Run: uv run --project ~/workprojects/ocs/ocsai-py python scripts/mock_review_numbers.py
Writes scripts/mock_review_numbers_out/*.csv and prints everything.
"""

import ast
import itertools
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# numpy matmul on macOS Accelerate emits spurious divide/overflow warnings; the bootstrap sums are
# checked with np.isfinite instead.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
REPO = Path.home() / "workprojects/ocs/ocsai-py"
OUT = Path(__file__).resolve().parent / "mock_review_numbers_out"
OUT.mkdir(exist_ok=True)
B = 2000
rng = np.random.default_rng(20261217)
LANG = {"eng": "English", "ger": "German", "dut": "Dutch", "fre": "French", "pol": "Polish",
        "chi": "Chinese", "rus": "Russian", "ita": "Italian", "heb": "Hebrew", "spa": "Spanish",
        "ara": "Arabic"}
TOOTHPICK = 56794


# ---------------------------------------------------------------- loading
def load():
    e = pd.read_csv(REPO / "data/results/ocsai2_lg_41mini_dual_eval_weighted5.csv")
    t1 = pd.read_csv(REPO / "data/results/ocsai2_lg_41mini_dual_eval.csv")
    assert (e.user_prompt == t1.user_prompt).all()
    e["top1_run1"] = t1.prediction.values
    e["resp"] = e.user_prompt.str.extract(r"RESPONSE: `(.*?)`(?:\n\n## Details|\s*$)", flags=re.S)[0]
    e["prm"] = e.user_prompt.str.extract(r"PROMPT: (.*?)\n")[0]
    dt = pd.read_csv(REPO / "data/training/ocsai2/cluster_split_test_dual_targets.csv")
    key = ["response", "prompt", "language"]
    dt = dt.drop_duplicates(key)
    e = e.merge(dt[key + ["type", "final_cluster", "original_rater_count", "cluster_rater_count",
                          "cluster_target", "original_target"]].rename(
        columns={"response": "resp", "prompt": "prm", "cluster_target": "ct2", "original_target": "ot2"}),
        on=["resp", "prm", "language"], how="left", validate="m:1")
    assert e.final_cluster.notna().all() and len(e) == 14_486
    assert np.allclose(e.ct2, e.cluster_target) and np.allclose(e.ot2, e.original_target)
    cg = pd.read_csv(REPO / "data/training/ocsai2/cluster_grouped_scores.csv",
                     usecols=["id", "type", "src", "prompt", "response", "language", "old_target",
                              "old_rater_count", "final_cluster", "participant_list", "prompt_eng",
                              "rater_count", "target", "cluster_split", "response_eng"])
    ck = cg[cg.cluster_split == "test"].drop_duplicates(["final_cluster", "prompt", "response", "language"])
    e = e.merge(ck[["final_cluster", "prompt", "response", "language", "src", "prompt_eng"]].rename(
        columns={"prompt": "prm", "response": "resp"}), on=["final_cluster", "prm", "resp", "language"],
        how="left", validate="m:1")
    assert e.src.notna().all()
    e["w"] = e.original_rater_count.astype(float)
    e["task"] = e["type"]  # the eval file's task is blank for 4,291 rows
    return e, cg


# ---------------------------------------------------------------- bootstrap helpers
def boot_matrix(k):
    """k x B matrix of cluster multiplicities."""
    return np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(B)], axis=1).astype(float)


def ci(v):
    return np.nanpercentile(v, [2.5, 97.5])


def boot_mean_by_cluster(vals):
    """vals: one value per cluster. Bootstrap CI of the mean (clusters are the units)."""
    v = np.asarray(vals, float)
    M = boot_matrix(len(v))
    return ci((v @ M) / M.sum(0))


def r_from_sums(n, sx, sy, sxx, syy, sxy):
    return (n * sxy - sx * sy) / np.sqrt((n * sxx - sx ** 2) * (n * syy - sy ** 2))


def boot_rdiff(g, pcol, acol, bcol, M=None):
    """Paired cluster bootstrap of r(p, a) - r(p, b). Returns (r_a, r_b, diff, lo, hi)."""
    cid, inv = np.unique(g.final_cluster.values, return_inverse=True)
    x, a, b = g[pcol].values, g[acol].values, g[bcol].values
    S = np.vstack([np.bincount(inv, weights=v, minlength=len(cid))
                   for v in [np.ones_like(x), x, a, b, x * x, a * a, b * b, x * a, x * b]])
    if M is None:
        M = boot_matrix(len(cid))
    SM = S @ M
    assert np.isfinite(SM).all()
    n, sx, sa, sb, sxx, saa, sbb, sxa, sxb = SM
    d = r_from_sums(n, sx, sa, sxx, saa, sxa) - r_from_sums(n, sx, sb, sxx, sbb, sxb)
    ra, rb = np.corrcoef(x, a)[0, 1], np.corrcoef(x, b)[0, 1]
    lo, hi = ci(d)
    return ra, rb, ra - rb, lo, hi


# ---------------------------------------------------------------- A
def wmean(g, col):
    return np.average(g[col], weights=g.w)


def section_a(e):
    print("\n=== A. Same idea, same score, on predictions ===")
    nl = e.groupby("final_cluster").language.nunique()
    m = e[e.final_cluster.isin(nl[nl >= 2].index)].copy()
    print(f"Test clusters spanning 2+ languages: {m.final_cluster.nunique()} clusters, {len(m)} rows; "
          f"languages per cluster {nl[nl >= 2].value_counts().sort_index().to_dict()}")
    print(f"  all one task: {(m.groupby('final_cluster').task.nunique() == 1).all()}, "
          f"all one item (prompt_eng): {(m.groupby('final_cluster').prompt_eng.nunique() == 1).mean():.1%}; "
          f"tasks {m.task.value_counts().to_dict()}")
    print(f"  languages in these clusters (rows): {m.language.value_counts().to_dict()}")
    rows = []
    cols = {"model w@5": "weighted_prediction", "model top-1": "prediction", "human original": "original_target"}
    # A1/A2a: max-min across language means, judgment-weighted (as Figure 2) and unweighted
    spreads = {}
    for wlab in ["judgment-weighted", "unweighted"]:
        mm = m.assign(w=m.w if wlab == "judgment-weighted" else 1.0)
        for lab, col in cols.items():
            L = mm.groupby(["final_cluster", "language"]).apply(lambda g: wmean(g, col), include_groups=False)
            sp = L.groupby(level=0).agg(lambda x: x.max() - x.min())
            spreads[(wlab, lab)] = sp
            lo, hi = boot_mean_by_cluster(sp.values)
            rows.append(dict(analysis="A1 cross-language spread of language means", weighting=wlab, series=lab,
                             n_clusters=len(sp), mean=sp.mean(), median=sp.median(), lo=lo, hi=hi,
                             share_gt_0_5=(sp.round(6) > 0.5).mean()))
        d = (spreads[(wlab, "human original")] - spreads[(wlab, "model w@5")]).values
        lo, hi = boot_mean_by_cluster(d)
        rows.append(dict(analysis="A1 human minus model w@5 spread", weighting=wlab, series="difference",
                         n_clusters=len(d), mean=d.mean(), median=np.median(d), lo=lo, hi=hi))
        ratio = spreads[(wlab, "model w@5")].mean() / spreads[(wlab, "human original")].mean()
        rows.append(dict(analysis="A1 model/human mean spread ratio", weighting=wlab, series="ratio",
                         n_clusters=len(d), mean=ratio))

    # A2b: within-language phrasing spread (cluster-language groups with 2+ responses)
    for lab, col in cols.items():
        grp = m.groupby(["final_cluster", "language"])
        sp = grp[col].agg(lambda x: x.max() - x.min())[grp.size() >= 2]
        cl = sp.groupby(level=0).mean()
        lo, hi = boot_mean_by_cluster(cl.values)
        rows.append(dict(analysis="A2b within-language max-min among phrasings (groups with 2+ responses)",
                         weighting="per response", series=lab, n_clusters=len(cl), n_groups=len(sp),
                         mean=sp.mean(), median=sp.median(), lo=lo, hi=hi))

    # Pairwise version (like Figure 2B): |difference| between two single responses of one idea,
    # cross-language pairs vs. same-language pairs, within clusters that have both kinds of pair.
    recs = []
    for c, g in m.groupby("final_cluster"):
        r = g[["language"] + list(cols.values())].to_dict("records")
        for a, b in itertools.combinations(r, 2):
            recs.append(dict(final_cluster=c, same=a["language"] == b["language"],
                             **{lab: abs(a[col] - b[col]) for lab, col in cols.items()}))
    P = pd.DataFrame(recs)
    per = P.groupby(["final_cluster", "same"])[list(cols)].mean().unstack("same").dropna()
    nboth = len(per)
    print(f"  pairs: {len(P)} ({P.same.sum()} same-language) in {P.final_cluster.nunique()} clusters; "
          f"clusters with both kinds: {nboth}")
    for lab in cols:
        cross, same = per[(lab, False)].values, per[(lab, True)].values
        for kind, v in [("cross-language pairs", cross), ("same-language pairs", same),
                        ("cross minus same", cross - same)]:
            lo, hi = boot_mean_by_cluster(v)
            rows.append(dict(analysis=f"A2 pairwise |diff|, {kind} (clusters with both)", weighting="per pair",
                             series=lab, n_clusters=nboth, mean=v.mean(), median=np.median(v), lo=lo, hi=hi))
    # all clusters, all cross-language pairs (per-cluster mean)
    for lab in cols:
        v = P[~P.same].groupby("final_cluster")[lab].mean().values
        lo, hi = boot_mean_by_cluster(v)
        rows.append(dict(analysis="A2 pairwise |diff|, cross-language pairs (all multi-language clusters)",
                         weighting="per pair", series=lab, n_clusters=len(v), mean=v.mean(),
                         median=np.median(v), lo=lo, hi=hi))
    # Shrinkage check
    for lab, col in cols.items():
        rows.append(dict(analysis="A SD across rows in multi-language clusters", series=lab, mean=m[col].std(),
                         n_clusters=m.final_cluster.nunique()))
        rows.append(dict(analysis="A SD across all test rows", series=lab, mean=e[col].std()))
    rows.append(dict(analysis="A SD across all test rows", series="pooled target", mean=e.cluster_target.std()))
    A = pd.DataFrame(rows)
    A.round(4).to_csv(OUT / "A_spread.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 80):
        print(A.round(3).to_string(index=False))
    return m


def section_a3(e, m):
    print("\n=== A3. Mean signed error by language ===")
    langs = sorted(e.language.unique(), key=lambda x: -(e.language == x).sum())
    cid, inv = np.unique(e.final_cluster.values, return_inverse=True)
    M = boot_matrix(len(cid))
    li = e.language.map({l: i for i, l in enumerate(langs)}).values
    rows = []
    for pcol, plab in [("weighted_prediction", "w@5"), ("prediction", "top-1")]:
        for tcol, tlab in [("cluster_target", "pooled"), ("original_target", "original")]:
            err = (e[pcol] - e[tcol]).values
            for i, l in enumerate(langs):
                sel = li == i
                s = np.bincount(inv[sel], weights=err[sel], minlength=len(cid))
                n = np.bincount(inv[sel], minlength=len(cid)).astype(float)
                bm = (s @ M) / (n @ M)
                lo, hi = ci(bm)
                rows.append(dict(pred=plab, target=tlab, language=l, n=int(sel.sum()),
                                 n_clusters=int((n > 0).sum()), mse=err[sel].mean(), lo=lo, hi=hi,
                                 excludes_0=(lo > 0) or (hi < 0)))
            bm = ((np.bincount(inv, weights=err, minlength=len(cid))) @ M) / (np.bincount(inv, minlength=len(cid)) @ M)
            lo, hi = ci(bm)
            rows.append(dict(pred=plab, target=tlab, language="ALL", n=len(e), n_clusters=len(cid),
                             mse=err.mean(), lo=lo, hi=hi, excludes_0=(lo > 0) or (hi < 0)))
    S = pd.DataFrame(rows)
    S.round(4).to_csv(OUT / "A3_signed_error.csv", index=False)
    print(S[S.pred == "w@5"].round(3).to_string(index=False))

    print("\n--- Regression: prediction ~ pooled target + language (ref English), cluster-robust SE ---")
    reg = []
    specs = [("all tasks, + task dummies", e, "weighted_prediction ~ cluster_target + C(language, Treatment('eng'))"
              " + C(task, Treatment('uses'))"),
             ("Uses only", e[e.task == "uses"],
              "weighted_prediction ~ cluster_target + C(language, Treatment('eng'))"),
             ("Uses only, top-1", e[e.task == "uses"],
              "prediction ~ cluster_target + C(language, Treatment('eng'))"),
             ("Uses only, vs original target", e[e.task == "uses"],
              "weighted_prediction ~ original_target + C(language, Treatment('eng'))"),
             # Within-idea language offsets: same cluster, so no regression-on-noisy-target bias.
             ("within-cluster FE, model w@5", m,
              "weighted_prediction ~ C(final_cluster) + C(language, Treatment('eng'))"),
             ("within-cluster FE, model top-1", m, "prediction ~ C(final_cluster) + C(language, Treatment('eng'))"),
             ("within-cluster FE, human original", m,
              "original_target ~ C(final_cluster) + C(language, Treatment('eng'))")]
    for lab, d, f in specs:
        fit = smf.ols(f, data=d).fit(cov_type="cluster", cov_kwds={"groups": d.final_cluster.astype(int)})
        cis = fit.conf_int()
        for name, b in fit.params.items():
            if "language" in name or name in ("cluster_target", "original_target", "Intercept"):
                lang = re.search(r"\[T\.(\w+)\]", name)
                reg.append(dict(spec=lab, term=lang.group(1) if lang else name, coef=b, lo=cis.loc[name, 0],
                                hi=cis.loc[name, 1], excludes_0=(cis.loc[name, 0] > 0) or (cis.loc[name, 1] < 0),
                                n=int(fit.nobs)))
    R = pd.DataFrame(reg)
    R.round(4).to_csv(OUT / "A3_regression.csv", index=False)
    # With dummies only, each language coefficient is exactly
    #   (signed error_L - signed error_eng) + (1 - slope) * (mean target_L - mean target_eng),
    # so a slope below 1 turns differences in mean target into "language effects".
    u = e[e.task == "uses"]
    b = R[(R.spec == "Uses only") & (R.term == "cluster_target")].coef.iloc[0]
    se = (u.weighted_prediction - u.cluster_target).groupby(u.language).mean()
    mt = u.groupby("language").cluster_target.mean()
    dec = pd.DataFrame({"mean_target": mt, "signed_error": se,
                        "err_part": se - se["eng"], "attenuation_part": (1 - b) * (mt - mt["eng"])})
    dec["implied_coef"] = dec.err_part + dec.attenuation_part
    dec = dec.join(R[R.spec == "Uses only"].set_index("term").coef)
    dec.round(4).to_csv(OUT / "A3_regression_decomposition.csv")
    print(f"Uses-only slope {b:.3f}; decomposition of language coefficients:")
    print(dec.round(3).to_string())
    print(R.round(3).to_string(index=False))
    return S, R


# ---------------------------------------------------------------- B
def section_b(e):
    print("\n=== B. Dual-target test ===")
    e = e.copy()
    e["changed"] = (e.cluster_target - e.original_target).abs() > 0.001
    print(f"Rows whose pooled target differs from original (>0.001): {e.changed.sum()} of {len(e)} "
          f"({e.changed.mean():.1%}), in {e[e.changed].final_cluster.nunique()} clusters; "
          f"r(pooled, original) all rows {e.cluster_target.corr(e.original_target):.3f}, changed rows "
          f"{e[e.changed].cluster_target.corr(e[e.changed].original_target):.3f}; "
          f"mean |change| on changed rows {(e.cluster_target - e.original_target)[e.changed].abs().mean():.2f}")
    rows = []
    for subset, d0 in [("all rows", e), ("changed rows", e[e.changed])]:
        for lang in ["ALL"] + sorted(e.language.unique(), key=lambda x: -(e.language == x).sum()):
            d = d0 if lang == "ALL" else d0[d0.language == lang]
            n_all = len(e) if lang == "ALL" else (e.language == lang).sum()
            row = dict(subset=subset, language=lang, n=len(d), n_clusters=d.final_cluster.nunique(),
                       share_of_language=len(d) / n_all)
            for pcol, plab in [("weighted_prediction", "w@5"), ("prediction", "top1")]:
                if len(d) >= 10 and d.final_cluster.nunique() >= 10:
                    ra, rb, df_, lo, hi = boot_rdiff(d, pcol, "cluster_target", "original_target")
                    row.update({f"{plab}_r_pooled": ra, f"{plab}_r_original": rb, f"{plab}_diff": df_,
                                f"{plab}_lo": lo, f"{plab}_hi": hi})
            rows.append(row)
    Bt = pd.DataFrame(rows)
    Bt.round(4).to_csv(OUT / "B_dual_target.csv", index=False)
    with pd.option_context("display.width", 250):
        print(Bt.round(3).to_string(index=False))
    # top-1 provenance check
    for col in ["prediction", "top1_run1"]:
        print(f"  top-1 source {col}: r pooled {e[col].corr(e.cluster_target):.3f}, "
              f"r original {e[col].corr(e.original_target):.3f}")
    return Bt


# ---------------------------------------------------------------- C
def src_names():
    return sorted([p.stem for p in (REPO / "data/datasets").glob("*.csv")], key=len, reverse=True)


def section_c(cg):
    print("\n=== C. What the rater count is ===")
    rows = []
    raw_dir = REPO / "data/raw/multiaut_0"
    for p in sorted((REPO / "data/datasets").glob("*.csv")):
        d = pd.read_csv(p, low_memory=False)
        rc = d.rater_count
        key = d.prompt.astype(str) + "\x00" + d.response.astype(str).str.strip().str.lower()
        dup = d.assign(key=key).groupby("key")
        sizes = dup.size()
        multi = sizes[sizes >= 2].index
        dd = d.assign(key=key)[key.isin(multi)]
        same_target = dd.groupby("key").target.agg(lambda x: x.max() - x.min() < 1e-9)
        tvals = d.target.dropna()
        row = dict(src=p.stem, language=d.language.iloc[0], rows=len(d), participants=d.participant.nunique(),
                   rater_count_values="/".join(str(int(v)) for v in sorted(rc.unique())),
                   rater_count_mode=int(rc.mode()[0]), share_one_rater=(rc == 1).mean(),
                   rating_std_missing=d.rating_std.isna().mean() if "rating_std" in d else np.nan,
                   distinct_targets=tvals.nunique(),
                   dup_groups=len(multi), dup_rows=len(dd),
                   dup_groups_identical_target=same_target.mean() if len(multi) else np.nan)
        # where the raw file has rater columns, test duplicates per rater column
        if p.stem.startswith("multiaut_") and p.stem != "multiaut_polish2":
            raw = pd.read_csv(raw_dir / f"{p.stem.replace('multiaut_', '')}.csv", encoding="utf-8-sig")
            rcols = [c for c in raw.columns if "rater" in c.lower()]
            row["raw_rater_cols"] = len(rcols)
            r = raw.dropna(subset=["response"]).copy()
            r["key"] = r.prompt.astype(str) + "\x00" + r.response.astype(str).str.strip().str.lower()
            r = r[r.groupby("key").key.transform("size") >= 2]
            r[rcols] = r[rcols].apply(pd.to_numeric, errors="coerce")
            if len(r):
                ident = r.groupby("key")[rcols].agg(lambda x: x.dropna().nunique() <= 1).all(axis=1)
                row["raw_dup_groups_identical_all_raters"] = ident.mean()
            vals = pd.to_numeric(raw[rcols].stack(), errors="coerce").dropna()
            row["raw_values"] = "/".join(f"{v:g}" for v in sorted(vals.unique())[:12])
            row["raw_non_integer_share"] = (vals % 1 != 0).mean()
        rows.append(row)
    C = pd.DataFrame(rows)
    C.round(3).to_csv(OUT / "C_sources.csv", index=False)
    with pd.option_context("display.width", 300, "display.max_columns", 30):
        print(C.round(3).to_string(index=False))

    # judgments = sum over participants of raters: check on cluster file
    names = src_names()

    def study_of(pid):
        for s in names:
            if pid.startswith(s):
                return s
        return None
    cg = cg.dropna(subset=["final_cluster"]).copy()
    cg["plist"] = cg.participant_list.apply(ast.literal_eval)
    cg["n_part"] = cg.plist.str.len()
    print(f"\nCluster-file rows: {len(cg):,}; rows given by >1 participant: {(cg.n_part > 1).mean():.1%}; "
          f"rows merging >1 study: {cg.src.str.contains('/').mean():.1%}")
    eng6 = cg.src.str.contains("multiaut_english6")
    print(f"Rows whose src includes multiaut_english6 (excluded in Appendix A as = setal08): {eng6.sum():,}; "
          f"of those also setal08: {(eng6 & cg.src.str.contains('setal08')).sum():,}, also h18: "
          f"{(eng6 & cg.src.str.contains('h18')).sum():,}")

    # Are h18 / multiaut_english6 copies of setal08?
    dsets = {n: pd.read_csv(REPO / f"data/datasets/{n}.csv") for n in ["setal08", "h18", "multiaut_english6"]}
    k = ["prompt", "response"]

    def per_resp(d):
        return d.assign(response=d.response.str.strip().str.lower()).groupby(k).target.mean().reset_index()
    for n in ["h18", "multiaut_english6"]:
        mm = per_resp(dsets[n]).merge(per_resp(dsets["setal08"]), on=k, suffixes=("", "_s8"))
        print(f"{n} vs setal08: {len(mm)} matched responses, identical target share "
              f"{(abs(mm.target - mm.target_s8) < 1e-6).mean():.3f}")

    # Arabic1 raw: one integer column; do repeated responses get the same score?
    ar = pd.read_csv(raw_dir / "arabic1.csv", encoding="utf-8-sig")
    ar["key"] = ar.response.astype(str).str.strip()
    gg = ar[ar.groupby("key").key.transform("size") >= 2].groupby("key").rater1.agg(["size", "nunique", "min", "max"])
    print(f"Arabic1 raw: {len(ar)} rows, {ar.ID.nunique()} participants, item(s) {ar.prompt.unique().tolist()}, "
          f"rating columns {[c for c in ar.columns if 'rater' in c]}, values {ar.rater1.value_counts().sort_index().to_dict()}; "
          f"repeated responses: {len(gg)} groups, identical score in {(gg['nunique'] == 1).mean():.1%}, "
          f"mean range {(gg['max'] - gg['min']).mean():.2f}; most common: "
          f"{gg.sort_values('size', ascending=False).head(3).reset_index().to_dict('records')}")

    # Examples
    tp = cg[cg.final_cluster == TOOTHPICK][["language", "response", "src", "n_part", "old_rater_count",
                                            "old_target"]]
    tp["raters_per_instance"] = tp.old_rater_count / tp.n_part
    print("\nToothpick cluster 56794:")
    print(tp.to_string(index=False))
    tot = cg[cg.final_cluster == TOOTHPICK]
    print(f"  target {np.average(tot.old_target, weights=tot.old_rater_count):.3f}, judgments "
          f"{tot.old_rater_count.sum()}, participants {tot.n_part.sum()}")

    st = cg[cg.response.str.strip().str.lower().isin(["stool", "a stool", "凳子", "taburete", "un taburete"])
            | cg.response_eng.astype(str).str.strip().str.lower().isin(["stool", "a stool"])]
    print("\nStool candidates (response or English translation = stool / a stool / 凳子):")
    show = ["final_cluster", "prompt_eng", "language", "response", "src", "n_part", "old_rater_count",
            "old_target", "rater_count", "target", "cluster_split"]
    with pd.option_context("display.width", 250):
        print(st[show].sort_values(["final_cluster", "old_rater_count"], ascending=[True, False]).to_string(index=False))
    for c in st.final_cluster.unique():
        g = cg[cg.final_cluster == c]
        bylang = g.groupby("language").agg(resp=("response", "size"), judg=("old_rater_count", "sum"),
                                           part=("n_part", "sum"))
        print(f"  cluster {int(c)} ({g.prompt_eng.iloc[0]}): {len(g)} responses, {g.old_rater_count.sum()} judgments, "
              f"{g.n_part.sum()} participants, target {g.target.iloc[0]:.3f}, split {g.cluster_split.iloc[0]}; "
              f"by language {bylang.to_dict('index')}")

    stool = cg[cg.final_cluster == 27783].copy()
    stool["studies"] = stool.plist.apply(lambda L: pd.Series([study_of(p) for p in L]).value_counts().to_dict())
    print("\nStool cluster 27783 (brick), the Step 5 example:")
    with pd.option_context("display.width", 250, "display.max_colwidth", 120):
        print(stool[["language", "response", "n_part", "old_rater_count", "old_target", "studies"]].to_string(index=False))
    print(f"  total judgments {stool.old_rater_count.sum()}, participants {stool.n_part.sum()}, languages "
          f"{stool.language.nunique()}, target {np.average(stool.old_target, weights=stool.old_rater_count):.3f}")

    # "130 raters across 7 languages" with a Spanish response of 4 judgments
    cs = cg.groupby("final_cluster").agg(judg=("old_rater_count", "sum"), nl=("language", "nunique"),
                                         has_spa=("language", lambda x: (x == "spa").any()))
    hits = cs[(cs.judg == 130) | ((cs.nl == 7) & cs.has_spa & cs.judg.between(120, 140))]
    print(f"\nClusters with 130 judgments, or 7 languages incl. Spanish and 120-140 judgments: {len(hits)}")
    for c, h in hits.iterrows():
        g = cg[cg.final_cluster == c]
        print(f"  cluster {int(c)} ({g.prompt_eng.iloc[0]}): judgments {h.judg}, languages {h.nl}, "
              f"participants {g.n_part.sum()}, Spanish judgments {g[g.language == 'spa'].old_rater_count.tolist()}, "
              f"e.g. {g.sort_values('old_rater_count').response_eng.astype(str).tail(3).tolist()}")
    spa_lang7 = cs[(cs.nl >= 7) & cs.has_spa]
    print(f"  clusters with 7+ languages incl. Spanish: {len(spa_lang7)}; judgments median "
          f"{spa_lang7.judg.median() if len(spa_lang7) else 'NA'}")
    return C, cg, study_of


# ---------------------------------------------------------------- D
def section_d(e, cg, study_of):
    print("\n=== D. Re-weighted cluster targets ===")
    raters = {}
    for p in (REPO / "data/datasets").glob("*.csv"):
        d = pd.read_csv(p, usecols=["rater_count"])
        raters[p.stem] = float(d.rater_count.median())
    tc = cg[cg.final_cluster.isin(e.final_cluster.unique())].copy()
    # explode each response into its studies using participant prefixes
    ex = []
    for r in tc.itertuples():
        studies = pd.Series([study_of(pid) for pid in r.plist]).value_counts()
        j = {s: n * raters[s] for s, n in studies.items()}
        tot = sum(j.values())
        for s, n in studies.items():
            ex.append((r.final_cluster, r.Index, s, n, r.old_target, r.old_rater_count * j[s] / tot, raters[s]))
    X = pd.DataFrame(ex, columns=["final_cluster", "row", "study", "n_part", "x", "judg", "R"])
    print(f"  test-cluster responses {len(tc):,}; response x study pieces {len(X):,}; "
          f"multi-study responses {tc.src.str.contains('/').sum():,} (their per-study means are not stored; "
          f"each piece takes the pooled response mean)")

    def agg(df, w):
        return (df.x * df[w]).groupby(df.final_cluster).sum() / df[w].groupby(df.final_cluster).sum()
    T = pd.DataFrame({"judgments": agg(X, "judg")})
    X["one"] = 1.0
    # per unique response: weight 1 per response (split equally across its studies)
    X["resp_w"] = X.groupby("row").row.transform(lambda s: 1.0 / len(s))
    T["per_response"] = agg(X, "resp_w")
    # distinct raters: each response counts the raters of each study that rated it (not x participants)
    T["distinct_raters"] = agg(X, "R")
    # equal weight per study: judgment-weighted mean within study, then plain mean across studies
    S = X.assign(wx=X.x * X.judg).groupby(["final_cluster", "study"]).agg(wx=("wx", "sum"), w=("judg", "sum"))
    T["per_study"] = (S.wx / S.w).groupby(level=0).mean()
    # h18 and multiaut_english6 carry the same ratings as setal08 (checked in section C): drop those copies
    dup = X.study.isin(["h18", "multiaut_english6"]) & (X.groupby("row").study.transform("size") > 1)
    T["judgments_dedup"] = agg(X[~dup], "judg")
    chk = e.groupby("final_cluster").cluster_target.first()
    print(f"  vs eval-file pooled targets (rounded to 0.1): max |diff| "
          f"{(T.judgments - chk.reindex(T.index)).abs().max():.3f}")
    ee = e.merge(T, left_on="final_cluster", right_index=True, how="left")
    rows = []
    cid, inv = np.unique(ee.final_cluster.values, return_inverse=True)
    M = boot_matrix(len(cid))
    # the eval file's targets are rounded to 0.1 (the training token grid); compare unrounded with unrounded
    print(f"  r w@5 vs unrounded judgment target {ee.weighted_prediction.corr(ee.judgments):.4f} "
          f"(rounded {ee.weighted_prediction.corr(ee.cluster_target):.4f})")
    for alt in ["per_response", "distinct_raters", "per_study", "judgments_dedup"]:
        moved = (ee[alt] - ee.judgments).abs() > 0.001
        for pcol, plab in [("weighted_prediction", "w@5"), ("prediction", "top-1")]:
            ra, rb, d, lo, hi = boot_rdiff(ee, pcol, alt, "judgments", M)
            rows.append(dict(weighting=alt, pred=plab, r_alt=ra, r_judgment=rb, diff=d, lo=lo, hi=hi,
                             r_alt_vs_judgment_target=ee[alt].corr(ee.judgments),
                             r_alt_vs_original=ee[alt].corr(ee.original_target),
                             rows_target_moved=int(moved.sum()),
                             mean_abs_move=(ee[alt] - ee.judgments).abs()[moved].mean()))
        # changed rows only
        sub = ee[moved]
        if len(sub) > 20:
            ra, rb, d, lo, hi = boot_rdiff(sub, "weighted_prediction", alt, "judgments")
            rows.append(dict(weighting=alt + " (moved rows only)", pred="w@5", r_alt=ra, r_judgment=rb, diff=d,
                             lo=lo, hi=hi, rows_target_moved=len(sub)))
    D = pd.DataFrame(rows)
    D.round(4).to_csv(OUT / "D_reweighting.csv", index=False)
    with pd.option_context("display.width", 250):
        print(D.round(3).to_string(index=False))
    return D


def main():
    e, cg = load()
    print(f"Loaded {len(e):,} test rows; r w@5 pooled {e.weighted_prediction.corr(e.cluster_target):.3f}, "
          f"original {e.weighted_prediction.corr(e.original_target):.3f}; top-1 pooled "
          f"{e.prediction.corr(e.cluster_target):.3f}")
    section_b(e)
    m = section_a(e)
    section_a3(e, m)
    C, cgx, study_of = section_c(cg)
    section_d(e, cgx, study_of)


if __name__ == "__main__":
    main()
