"""How much does an idea's originality rating depend on the language it was rated in?

Among Ocsai 2 semantic clusters whose original-language members (no synthetic
translations) span two or more languages, compute each language's mean rating for
the idea (weighted by the number of judgments behind each response) and the gap
between the highest- and lowest-rated language.

Benchmark for the rater-pool argument: language in these data is aliased with the
source study, and each study has its own 2-5 raters. So we also compare two
studies *in the same language* rating the same idea. If those disagree about as
much as two languages do, the language gap is mostly a rater-pool gap.

Notes on the data:
  * The cluster file's rater count is a count of judgments (participants who gave
    the response x raters per study), not of distinct raters. Duplicates within a
    study were rated by that study's same 2-5 raters, so judgments are not
    independent and are not a measure of rater-pool size.
  * Dutch brick responses (misspelled item "backstreen" in v1) never clustered with
    other languages, so that item's roughly one-point Dutch offset is absent here.

Inputs (parent repo, read only):
  data/training/ocsai2/cluster_grouped_scores.csv

Run: uv run --project ~/workprojects/ocs/ocsai-py python figures/make_language_gap.py
"""

import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path.home() / "workprojects/ocs/ocsai-py"
OUT_PNG = Path.home() / "workspace/Obsidian Vault/Projects/ocs/ocsai2-figures/language_gap.png"
OUT_CSV = Path(__file__).resolve().parent / "language_gap_results.csv"
TOOTHPICK = 56794

B = 2000
rng = np.random.default_rng(20261213)

BLUE = "#2370cd"
ORANGE = "#f47230"
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"

LANG = {"eng": "English", "ger": "German", "dut": "Dutch", "fre": "French", "pol": "Polish",
        "chi": "Chinese", "rus": "Russian", "ita": "Italian", "heb": "Hebrew", "spa": "Spanish",
        "ara": "Arabic"}


def load():
    cg = pd.read_csv(REPO / "data/training/ocsai2/cluster_grouped_scores.csv",
                     usecols=["id", "type", "src", "response", "language", "old_target", "old_rater_count",
                              "final_cluster"])
    cg = cg.dropna(subset=["final_cluster"])
    nl = cg.groupby("final_cluster").language.nunique()
    m = cg[cg.final_cluster.isin(nl[nl >= 2].index)].copy()
    m["w"] = m.old_rater_count
    m["wx"] = m.w * m.old_target
    return m


def language_means(m):
    L = m.groupby(["final_cluster", "language"]).agg(w=("w", "sum"), wx=("wx", "sum"),
                                                     nresp=("id", "size")).reset_index()
    L["mean"] = L.wx / L.w
    return L


def pairs(groups, key):
    """All within-cluster pairs of rating groups, with |difference| and min judgments."""
    out = []
    for c, g in groups.groupby("final_cluster"):
        rows = g.to_dict("records")
        for a, b in itertools.combinations(rows, 2):
            out.append(dict(final_cluster=c, d=abs(a["mean"] - b["mean"]), minw=min(a["w"], b["w"]),
                            same_lang=a["language"] == b["language"],
                            lang_pair="/".join(sorted([a["language"], b["language"]]))))
    return pd.DataFrame(out)


def cluster_boot(df, stat):
    """Percentile CI for stat(df) resampling clusters."""
    cids = df.final_cluster.unique()
    idx = {c: i for i, c in enumerate(cids)}
    grp = df.final_cluster.map(idx).values
    order = np.argsort(grp)
    starts = np.searchsorted(grp[order], np.arange(len(cids)))
    ends = np.append(starts[1:], len(grp))
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(cids), len(cids))
        rows = np.concatenate([order[starts[i]:ends[i]] for i in pick])
        vals.append(stat(df.iloc[rows]))
    return np.nanpercentile(vals, [2.5, 97.5])


def variance_shares(df, levels, wcol):
    x = df.old_target.values
    w = df[wcol].values
    gm = np.average(x, weights=w)
    tot = (w * (x - gm) ** 2).sum()
    out, prev = {}, np.full(len(df), gm)
    for i, lv in enumerate(levels):
        s = df.assign(_wx=w * x, _w=w).groupby(levels[:i + 1])[["_wx", "_w"]].transform("sum")
        mu = (s._wx / s._w).values
        out[lv] = (w * (mu - prev) ** 2).sum() / tot
        prev = mu
    out["residual"] = (w * (x - prev) ** 2).sum() / tot
    return out


def main():
    m = load()
    L = language_means(m)
    C = L.groupby("final_cluster").agg(nlang=("language", "size"),
                                       gap=("mean", lambda x: x.max() - x.min()),
                                       minw=("w", "min"))
    # Ratings sit on a 0.1 grid; round so that a gap of exactly 0.5 is not "more than 0.5"
    # because of floating-point error.
    C["gap"] = C.gap.round(6)
    print(f"  gaps exactly 0.5: {(C.gap == 0.5).sum()}, exactly 1.0: {(C.gap == 1.0).sum()}")
    n = len(C)
    tp = C.loc[TOOTHPICK]
    print(f"Multilingual clusters: {n:,} ({len(m):,} original-language responses, all AUT: "
          f"{(m.type == 'uses').all()}); languages per cluster: {C.nlang.value_counts().sort_index().to_dict()}")
    print("Toothpick cluster language means:")
    print(L[L.final_cluster == TOOTHPICK][["language", "mean", "w", "nresp"]].to_string(index=False))
    rows = []
    for th in [1, 5, 20]:
        s = C[C.minw >= th].reset_index()
        p5, p10 = (s.gap > 0.5).mean(), (s.gap > 1.0).mean()
        ci5 = cluster_boot(s, lambda d: (d.gap > 0.5).mean())
        ci10 = cluster_boot(s, lambda d: (d.gap > 1.0).mean())
        rows.append(dict(stat=f"gap>0.5, min judgments>={th}", n=len(s), value=p5, lo=ci5[0], hi=ci5[1]))
        rows.append(dict(stat=f"gap>1.0, min judgments>={th}", n=len(s), value=p10, lo=ci10[0], hi=ci10[1]))
        print(f"  min judgments per language >= {th:2d}: n={len(s):5d}  gap>.5 {p5:.1%} [{ci5[0]:.1%}, {ci5[1]:.1%}]"
              f"  gap>1.0 {p10:.1%} [{ci10[0]:.1%}, {ci10[1]:.1%}]  median gap {s.gap.median():.2f}")
    two = C[C.nlang == 2]
    print(f"  two-language clusters only: n={len(two)}, gap>.5 {(two.gap > .5).mean():.1%}, "
          f"gap>1.0 {(two.gap > 1).mean():.1%}")
    print(f"  toothpick gap {tp.gap:.2f}: larger than {(C.gap < tp.gap).mean():.0%} of multilingual ideas")

    # Variance decomposition (rater-judgment weighted; response-weighted as a check)
    m["one"] = 1.0
    for wcol in ["w", "one"]:
        vs = variance_shares(m, ["final_cluster", "language"], wcol)
        print(f"Variance shares ({'judgment' if wcol == 'w' else 'response'}-weighted): "
              + ", ".join(f"{k}: {v:.1%}" for k, v in vs.items()))
        rows.append(dict(stat=f"variance share idea ({wcol})", n=len(m), value=vs["final_cluster"]))
        rows.append(dict(stat=f"variance share language within idea ({wcol})", n=len(m), value=vs["language"]))
        rows.append(dict(stat=f"variance share residual ({wcol})", n=len(m), value=vs["residual"]))
    # Null: shuffle language labels among a cluster's responses (keeps each cluster's language mix),
    # so the language share that noise alone would produce.
    null = []
    for _ in range(200):
        sh = m.copy()
        sh["language"] = sh.groupby("final_cluster").language.transform(lambda x: rng.permutation(x.values))
        null.append(variance_shares(sh, ["final_cluster", "language"], "w")["language"])
    obs = variance_shares(m, ["final_cluster", "language"], "w")["language"]
    print(f"Language-within-idea share {obs:.1%} vs. shuffled-label null mean {np.mean(null):.1%} "
          f"(95% {np.percentile(null, 2.5):.1%}-{np.percentile(null, 97.5):.1%}); excess {obs - np.mean(null):.1%}")
    rows.append(dict(stat="language-within-idea share, shuffled-label null (judgment-weighted)", n=200,
                     value=np.mean(null), lo=np.percentile(null, 2.5), hi=np.percentile(null, 97.5)))
    single = m[~m.src.str.contains("/")]
    vs = variance_shares(single, ["final_cluster", "language", "src"], "w")
    print("Single-study rows, idea > language > study: " + ", ".join(f"{k}: {v:.1%}" for k, v in vs.items()))

    # Constant per-language offsets: how much of language-within-idea variation they explain
    cm = L.groupby("final_cluster").apply(lambda g: np.average(g["mean"], weights=g.w), include_groups=False)
    L["dev"] = L["mean"] - L.final_cluster.map(cm)
    off = L.groupby("language").apply(lambda g: np.average(g.dev, weights=g.w), include_groups=False)
    ss = (L.w * L.dev ** 2).sum()
    ss_res = (L.w * (L.dev - L.language.map(off)) ** 2).sum()
    print("Per-language offsets: " + ", ".join(f"{LANG[k]} {v:+.2f}" for k, v in off.sort_values().items()))
    print(f"  constant offsets explain {1 - ss_res / ss:.1%} of language-within-idea variation")
    rows.append(dict(stat="share of language-within-idea SS from constant language offsets", n=len(L),
                     value=1 - ss_res / ss))

    # Same-language different-study vs. different-language pairs (single-study rating groups)
    S = single.groupby(["final_cluster", "language", "src"]).agg(w=("w", "sum"), wx=("wx", "sum")).reset_index()
    S["mean"] = S.wx / S.w
    P = pairs(S, "src")
    for same in [True, False]:
        q = P[P.same_lang == same]
        c = cluster_boot(q, lambda d: d.d.mean())
        print(f"  {'same language, different study' if same else 'different languages':32s} pairs={len(q):5d} "
              f"clusters={q.final_cluster.nunique():4d} mean |gap|={q.d.mean():.3f} [{c[0]:.3f}, {c[1]:.3f}] "
              f">0.5: {(q.d > .5).mean():.1%}")
        rows.append(dict(stat=f"mean pair gap, {'same-language studies' if same else 'cross-language'}",
                         n=len(q), value=q.d.mean(), lo=c[0], hi=c[1]))
    print("  same-language pairs by language:", P[P.same_lang].lang_pair.value_counts().to_dict())
    both = P.groupby(["final_cluster", "same_lang"]).d.mean().unstack().dropna().reset_index()
    diff = (both[False] - both[True])
    c = cluster_boot(both.assign(diff=diff), lambda d: d["diff"].mean())
    print(f"  within the {len(both)} clusters with both kinds of pair: cross-language {both[False].mean():.3f}, "
          f"same-language {both[True].mean():.3f}, difference {diff.mean():+.3f} [{c[0]:+.3f}, {c[1]:+.3f}]")
    rows.append(dict(stat="within-cluster cross minus same-language pair gap", n=len(both),
                     value=diff.mean(), lo=c[0], hi=c[1]))

    bins = [0, 2, 4, 8, 100_000]
    blabs = ["1–2", "3–4", "5–8", "9+"]
    P["wb"] = pd.cut(P.minw, bins, labels=blabs)
    curve = {}
    for same in [False, True]:
        pts = []
        for b in blabs:
            q = P[(P.same_lang == same) & (P.wb == b)]
            c = cluster_boot(q, lambda d: d.d.mean())
            pts.append((q.d.mean(), c[0], c[1], len(q)))
            rows.append(dict(stat=f"mean pair gap by min judgments {b}, {'same' if same else 'cross'}",
                             n=len(q), value=q.d.mean(), lo=c[0], hi=c[1]))
        curve[same] = pts
        print(f"  {'same' if same else 'cross'} by min judgments: "
              + ", ".join(f"{b}: {p[0]:.2f} (n={p[3]})" for b, p in zip(blabs, pts)))
    pd.DataFrame(rows).round(4).to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV}")
    make_figure(C, tp, curve, blabs)


def make_figure(C, tp, curve, blabs):
    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 9.5})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.5), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.32))

    # Panel A: distribution of max-min language gap per idea
    edges = np.arange(-0.05, 3.06, 0.1)   # bins centred on the 0.1 rating grid
    counts, _ = np.histogram(C.gap.clip(upper=3.0), bins=edges)
    tp_bin = np.searchsorted(edges, tp.gap, side="right") - 1
    colors = BLUE
    ax.bar(edges[:-1] + 0.05, counts, width=0.1, align="center", color=colors, edgecolor="white", linewidth=1)
    top = counts.max()
    ax.scatter([tp.gap], [counts[tp_bin] + top * 0.05], s=34, color=ORANGE, edgecolor="white", linewidth=1.2,
               zorder=4)
    for x0 in [0.55, 1.05]:
        ax.axvline(x0, color=INK2, lw=0.8, ls=(0, (2, 2)), zorder=0)
    ax.text(1.6, top * 0.98, f"Gap above 0.5: {(C.gap > 0.5).mean():.0%} of ideas\n"
            f"Gap above 1.0: {(C.gap > 1.0).mean():.0%}", fontsize=8, color=INK, va="top", ha="left",
            linespacing=1.5)
    ax.annotate("toothpick (paperclip)\nDutch 3.4, English 2.1",
                xy=(tp.gap + 0.04, counts[tp_bin] + top * 0.06), xytext=(1.75, top * 0.55),
                fontsize=8, color=INK, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8, connectionstyle="arc3,rad=-0.2"))
    ax.set_xlim(-0.08, 3.08)
    ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3])
    ax.set_xticklabels(["0", "0.5", "1.0", "1.5", "2.0", "2.5", "3.0+"])
    ax.set_xlabel("Highest minus lowest language mean, same idea (1–5 scale)", color=INK2, fontsize=9)
    ax.set_ylabel("Ideas", color=INK2, fontsize=9)
    ax.set_title(f"A. Cross-language gap, {len(C):,} ideas", loc="left", fontsize=10, color=INK, pad=8)

    # Panel B: mean gap between two rating groups vs. judgments behind the smaller one
    x = np.arange(len(blabs))
    for same, c, dx, lab in [(False, BLUE, -0.07, "different\nlanguages"),
                             (True, ORANGE, 0.07, "same language,\ndifferent study")]:
        pts = np.array([p[:3] for p in curve[same]])
        bx.plot(x + dx, pts[:, 0], color=c, lw=2, solid_joinstyle="round", solid_capstyle="round", zorder=2)
        for xi, (v, lo, hi) in zip(x + dx, pts):
            bx.plot([xi, xi], [lo, hi], color=c, lw=1, alpha=0.55, zorder=1)
        bx.scatter(x + dx, pts[:, 0], s=30, color=c, edgecolor="white", linewidth=1.2, zorder=3)
        bx.text(x[-1] + 0.22, pts[-1, 0], lab, fontsize=8, color=INK, va="center", ha="left")
        if same:
            for xi, p in zip(x + dx, curve[same]):
                bx.text(xi, p[1] - 0.04, f"n={p[3]}", fontsize=7, color=INK2, ha="center", va="top")
    bx.set_xticks(x)
    bx.set_xticklabels(blabs)
    bx.set_xlim(-0.3, len(blabs) - 1 + 0.2)
    bx.set_ylim(0, 1.0)
    bx.set_xlabel("Judgments behind the smaller group", color=INK2, fontsize=9)
    bx.set_ylabel("Mean gap between two groups", color=INK2, fontsize=9)
    bx.set_title("B. Same idea, two rater pools", loc="left", fontsize=10, color=INK, pad=8)

    for a in (ax, bx):
        for s in ["top", "right"]:
            a.spines[s].set_visible(False)
        a.spines["left"].set_color("#bbbbbb")
        a.spines["bottom"].set_color("#bbbbbb")
        a.tick_params(colors=INK2, labelsize=9, length=0)
        a.grid(axis="y", color=GRID, linewidth=0.8)
        a.set_axisbelow(True)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
