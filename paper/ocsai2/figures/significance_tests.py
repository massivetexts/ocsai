"""Significance values for the leakage (Figure 3) and cross-language gap (Figure 2) analyses.

Reuses the data loading and statistics of make_leakage_seen_unseen.py and
make_language_gap.py, so the point estimates are the ones already in the paper.

Tests (all two-sided):
  * Leakage comparisons: cluster bootstrap, B = 10,000 draws resampling Ocsai 2
    clusters (rows of one idea are not independent). p = twice the share of draws
    on the far side of zero, floored at 1/B. This is the test that matches the
    reported percentile intervals.
  * Seen vs. unseen r also gets a cluster-level permutation test: shuffle the
    seen/unseen label across clusters (seen status is a property of the cluster),
    10,000 permutations. For reference only, a Fisher z test that treats rows as
    independent is printed too; it overstates significance.
  * Cross-language gap: same-language-study vs. cross-language pair gap within the
    same ideas, cluster bootstrap as above. Language's share of within-idea variance
    against shuffled language labels (within idea), permutation p with 1,000
    shuffles: p = (1 + #null >= observed) / (1 + 1,000).

Output: figures/significance_results.csv

Run: uv run --project ~/workprojects/ocs/ocsai-py python figures/significance_tests.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import make_language_gap as lg
import make_leakage_seen_unseen as lk

B = 10_000
NPERM_CLUSTER = 10_000
NPERM_VAR = 1_000
OUT_CSV = Path(__file__).resolve().parent / "significance_results.csv"

lk.B = B
lk.rng = np.random.default_rng(20261214)
lg.rng = np.random.default_rng(20261214)
rng = np.random.default_rng(20261215)

rows = []


def boot_p(draws):
    draws = np.asarray(draws)
    draws = draws[~np.isnan(draws)]
    p = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
    return max(p, 1 / len(draws))


def add(analysis, stat, value, lo, hi, p, test, n=None):
    rows.append(dict(analysis=analysis, stat=stat, value=value, lo=lo, hi=hi, p=p, test=test, n=n))
    print(f"  {stat:60s} {value:+.4f} [{lo:+.4f}, {hi:+.4f}]  p = {p:.4g}  ({test})")


def leakage():
    t, e, _ = lk.load()
    uses = lambda d: d.type == "uses"                                    # noqa: E731
    alltasks = lambda d: d.type.notna()                                  # noqa: E731
    noneng = lambda d: (d.type == "uses") & (d.language != "eng")        # noqa: E731
    eng = lambda d: (d.type == "uses") & (d.language == "eng")           # noqa: E731

    print("Seen vs. unseen r (cluster bootstrap):")
    for lab, sel in [("AUT", uses), ("AUT non-English", noneng), ("all tasks", alltasks)]:
        g = t[sel(t)]
        for model in ["s15", "s16"]:
            ps, ds = lk.group_boot(g[g.seen], model)
            pu, du = lk.group_boot(g[~g.seen], model)
            d = ds[:, 0] - du[:, 0]
            add("leakage", f"seen minus unseen r, {lab}, {model}", ps[0] - pu[0], *lk.ci(d), boot_p(d),
                "cluster bootstrap", f"{int(g.seen.sum())}/{int((~g.seen).sum())}")
            dr = ds[:, 1] - du[:, 1]
            add("leakage", f"seen minus unseen RMSE, {lab}, {model}", ps[1] - pu[1], *lk.ci(dr), boot_p(dr),
                "cluster bootstrap")

    print("Seen vs. unseen r (cluster permutation; Fisher z for reference):")
    g = t[uses(t)]
    for model in ["s15", "s16"]:
        S = lk.suff(g, model)
        seen_c = g.groupby("final_cluster").seen.first().sort_index().values
        obs = lk.metrics(S * seen_c)[0] - lk.metrics(S * ~seen_c)[0]
        k = S.shape[1]
        perm = np.empty(NPERM_CLUSTER)
        for i in range(NPERM_CLUSTER):
            lab = rng.permutation(seen_c)
            perm[i] = lk.metrics(S * lab)[0] - lk.metrics(S * ~lab)[0]
        p = (1 + (np.abs(perm) >= abs(obs)).sum()) / (1 + NPERM_CLUSTER)
        add("leakage", f"seen minus unseen r, AUT, {model}", obs, np.nan, np.nan, p,
            f"cluster permutation ({NPERM_CLUSTER:,}, {k:,} clusters)")
        rs, ru = lk.metrics(S * seen_c)[0], lk.metrics(S * ~seen_c)[0]
        ns, nu = int(g.seen.sum()), int((~g.seen).sum())
        z = (np.arctanh(rs) - np.arctanh(ru)) / np.sqrt(1 / (ns - 3) + 1 / (nu - 3))
        add("leakage", f"seen minus unseen r, AUT, {model}", obs, np.nan, np.nan, 2 * stats.norm.sf(abs(z)),
            "Fisher z, rows independent (overstates)")

    print("Headline inflation, full r minus unseen-only r (cluster bootstrap):")
    for lab, sel in [("AUT", uses), ("all tasks", alltasks), ("AUT non-English", noneng)]:
        g = t[sel(t)]
        for model in ["s15", "s16"]:
            S = lk.suff(g, model)
            unseen_c = (~g.groupby("final_cluster").seen.first().sort_index()).values
            Su = S * unseen_c
            M = lk.boot_mult(S.shape[1])
            d = lk.metrics(S, M)[0] - lk.metrics(Su, M)[0]
            add("leakage", f"headline inflation r, {lab}, {model}", lk.metrics(S)[0] - lk.metrics(Su)[0],
                *lk.ci(d), boot_p(d), "cluster bootstrap")

    print("Popularity-controlled leakage (difference in differences vs. Ocsai 2):")
    for lab, sel in [("AUT", uses), ("AUT non-English", noneng), ("AUT English", eng), ("all tasks", alltasks)]:
        for model in ["s15", "s16"]:
            a, b = t[sel(t)].copy(), e[sel(e)].copy()
            mix_a = a[a.csize >= 2].sbin.value_counts(normalize=True)
            mix_b = b[b.csize >= 2].sbin.value_counts(normalize=True)
            b["w"] = 1.0
            common = b.csize >= 2
            b.loc[common, "w"] = (mix_a / mix_b).reindex(b.loc[common, "sbin"]).values
            gaps = []
            for df, col in [(a, model), (b, "s2")]:
                p1, d1 = lk.group_boot(df[df.csize == 1], col)
                p2, d2 = lk.group_boot(df[df.csize >= 2], col)
                gaps.append(((p2 - p1)[0], (d2 - d1)[:, 0]))
            d = gaps[0][1] - gaps[1][1]
            add("leakage", f"popularity-controlled leakage r, {lab}, {model}", gaps[0][0] - gaps[1][0],
                *lk.ci(d), boot_p(d), "cluster bootstrap")


def language_gap():
    m = lg.load()
    print("Same-language studies vs. different languages (cluster bootstrap):")
    single = m[~m.src.str.contains("/")]
    S = single.groupby(["final_cluster", "language", "src"]).agg(w=("w", "sum"), wx=("wx", "sum")).reset_index()
    S["mean"] = S.wx / S.w
    P = lg.pairs(S, "src")
    both = P.groupby(["final_cluster", "same_lang"]).d.mean().unstack().dropna()
    diff = (both[False] - both[True]).values
    k = len(diff)
    draws = np.array([diff[rng.integers(0, k, k)].mean() for _ in range(B)])
    add("language gap", "cross-language minus same-language pair gap (same ideas)", diff.mean(),
        *np.percentile(draws, [2.5, 97.5]), boot_p(draws), "cluster bootstrap", k)
    # Same comparison as a sign-flip permutation test on per-idea differences
    flips = np.array([(diff * rng.choice([-1, 1], k)).mean() for _ in range(B)])
    p = (1 + (np.abs(flips) >= abs(diff.mean())).sum()) / (1 + B)
    add("language gap", "cross-language minus same-language pair gap (same ideas)", diff.mean(), np.nan, np.nan,
        p, "sign-flip permutation over ideas", k)

    print("Language share of within-idea variance vs. shuffled labels (permutation):")
    obs = lg.variance_shares(m, ["final_cluster", "language"], "w")["language"]
    null = np.empty(NPERM_VAR)
    for i in range(NPERM_VAR):
        sh = m.copy()
        sh["language"] = sh.groupby("final_cluster").language.transform(lambda x: rng.permutation(x.values))
        null[i] = lg.variance_shares(sh, ["final_cluster", "language"], "w")["language"]
    p = (1 + (null >= obs).sum()) / (1 + NPERM_VAR)
    add("language gap", "language share of within-idea variance (null mean in lo/hi = 2.5/97.5%)", obs,
        *np.percentile(null, [2.5, 97.5]), p, f"permutation, language shuffled within idea ({NPERM_VAR:,})",
        len(m))
    rows.append(dict(analysis="language gap", stat="shuffled-label null mean", value=null.mean(), lo=np.nan,
                     hi=np.nan, p=np.nan, test="", n=NPERM_VAR))


if __name__ == "__main__":
    language_gap()
    leakage()
    pd.DataFrame(rows).round(5).to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV}")
