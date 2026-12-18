"""Paraphrase leakage in Ocsai 1.5's row-level split: seen vs. unseen ideas.

For each response in Ocsai 1.5's test set (the row-level "default split"), find its
Ocsai 2 semantic cluster. The row is *seen* if any other member of that cluster
(any wording, any language) was in Ocsai 1.5's training split, else *unseen*.
Compare agreement with human ratings (r, RMSE) on seen and unseen rows, overall
and by language, for Ocsai 1.5 (GPT-3.5-turbo) and Ocsai 1.6 (GPT-4o-mini).

Popularity confound: seen ideas are, almost by construction, common ideas (every
singleton cluster is unseen). Two checks:
  * Ocsai 2 never saw any test idea in any wording (idea-level split). How its
    accuracy changes from rare to common ideas is the popularity effect alone.
    The leakage estimate is the difference in differences:
      [r(common) - r(singleton)] for Ocsai 1.5  minus  the same for Ocsai 2,
    with Ocsai 2's common rows reweighted to Ocsai 1.5's cluster-size mix.
  * Ocsai 1 (English-only training) on non-English rows, a weaker placebo.

Intervals: 95% percentile bootstrap, resampling clusters (not rows), 2,000 draws.

Main analysis is the Alternate Uses Task (type == "uses"), matching Table 2; the
all-task numbers are printed too.

Inputs (parent repo, read only):
  data/training/ocsai2/cluster_grouped_scores.csv       clusters + Ocsai 1.5 split
  data/training/ocsai2/ocsai2_final_sample.csv          Ocsai 2 test rows
  data/results/ocsai-1.5/ocsai-1.5-default_split-async-all-scored-w-detail.csv    Ocsai 1.5
  data/results/ocsai-1.5/ocsai-1.5.1-default_split-async-all-scored-w-detail.csv  Ocsai 1.6
  data/results/ocsai-1.5/ocsai-1-default_split-async-davinci.csv                  Ocsai 1
  data/results/ocsai2_lg_41mini_dual_eval_weighted5.csv                           Ocsai 2

The w-detail files are the ones that reproduce Table 2 (the unicode-fix 1.5 file
does not, e.g. Arabic .185 vs .273).

Run: uv run --project ~/workprojects/ocs/ocsai-py python figures/make_leakage_seen_unseen.py
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path.home() / "workprojects/ocs/ocsai-py"
RES = REPO / "data/results"
OUT_PNG = Path.home() / "workspace/Obsidian Vault/Projects/ocs/ocsai2-figures/leakage_seen_unseen.png"
OUT_CSV = Path(__file__).resolve().parent / "leakage_seen_unseen_results.csv"

B = 2000
rng = np.random.default_rng(20261213)

LANG = {"eng": "English", "ger": "German", "dut": "Dutch", "fre": "French", "pol": "Polish",
        "chi": "Chinese", "rus": "Russian", "ita": "Italian", "heb": "Hebrew", "spa": "Spanish",
        "ara": "Arabic"}

BLUE = "#2370cd"     # unseen / never trained on the idea (Ocsai 2)
ORANGE = "#f47230"   # seen / a paraphrase was in training (Ocsai 1.5)
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"

SIZE_BINS = [0, 1, 2, 4, 9, 10_000]
SIZE_LABS = ["1", "2", "3–4", "5–9", "10+"]


# ----------------------------------------------------------------------------- data
def load():
    cg = pd.read_csv(REPO / "data/training/ocsai2/cluster_grouped_scores.csv",
                     usecols=["id", "language", "default_split", "final_cluster"])
    cl = cg.dropna(subset=["final_cluster"])
    size = cl.groupby("final_cluster").size().rename("csize")
    ntrain = cl[cl.default_split == "train"].groupby("final_cluster").size().rename("ntrain")
    trl = cl[cl.default_split == "train"].groupby("final_cluster").language.agg(set).rename("trl")
    ids = cg.drop_duplicates("id")[["id", "final_cluster"]]   # 35 rows share an id; same cluster

    d = RES / "ocsai-1.5"
    t = pd.read_csv(d / "ocsai-1.5-default_split-async-all-scored-w-detail.csv",
                    usecols=["id", "type", "language", "target", "score", "rater_count"])
    t = t.rename(columns={"score": "s15"})
    n0 = len(t)
    s16 = pd.read_csv(d / "ocsai-1.5.1-default_split-async-all-scored-w-detail.csv",
                      usecols=["id", "score"]).set_index("id").score
    s1 = pd.read_csv(d / "ocsai-1-default_split-async-davinci.csv",
                     usecols=["id", "score"]).drop_duplicates("id").set_index("id").score
    t["s16"] = s16.reindex(t.id).values
    t["s1"] = s1.reindex(t.id).values
    t = t.merge(ids, on="id", how="left", validate="1:1")
    assert len(t) == n0
    n_unclustered = int(t.final_cluster.isna().sum())
    t = t.dropna(subset=["final_cluster"])
    t = t.join(size, on="final_cluster").join(ntrain, on="final_cluster").join(trl, on="final_cluster")
    t["ntrain"] = t.ntrain.fillna(0)
    t["seen"] = t.ntrain > 0
    t["seen_same_lang"] = [isinstance(s, set) and lang in s for s, lang in zip(t.trl, t.language)]

    # Ocsai 2 test predictions, joined to clusters by (response, item, language)
    e = pd.read_csv(RES / "ocsai2_lg_41mini_dual_eval_weighted5.csv")
    e["resp"] = e.user_prompt.str.extract(r"RESPONSE: `(.*?)`(?:\n\n## Details|\s*$)", flags=re.S)[0]
    e["prm"] = e.user_prompt.str.extract(r"PROMPT: (.*?)\n")[0]
    fs = pd.read_csv(REPO / "data/training/ocsai2/ocsai2_final_sample.csv")
    te = fs[fs.cluster_split == "test"].rename(columns={"response": "resp", "prompt": "prm"})
    key = ["resp", "prm", "language"]
    e = e.merge(te[key + ["final_cluster"]].drop_duplicates(key), on=key, how="left", validate="m:1")
    assert e.final_cluster.notna().all() and len(e) == 14_486
    e = e.join(size, on="final_cluster")
    e = e.drop(columns=["target"]).rename(columns={"original_target": "target", "weighted_prediction": "s2",
                                                   "task_type": "type", "prediction": "s2top"})

    for df in (t, e):
        df["sbin"] = pd.cut(df.csize, SIZE_BINS, labels=SIZE_LABS)
    return t, e, n_unclustered


# ------------------------------------------------------------------------ metrics
def suff(df, col):
    """Per-cluster sufficient statistics for r and MSE."""
    df = df.dropna(subset=[col])
    cid, inv = np.unique(df.final_cluster.values, return_inverse=True)
    t, s = df.target.values, df[col].values
    w = df["w"].values if "w" in df else np.ones(len(df))
    rows = [w, w * t, w * s, w * t * t, w * s * s, w * t * s, w * (t - s) ** 2]
    return np.vstack([np.bincount(inv, weights=x, minlength=len(cid)) for x in rows])


def metrics(S, mult=None):
    tot = S.sum(1) if mult is None else np.einsum("jk,kb->jb", S, mult.astype(float))
    n, st, ss, stt, sss, sts, se = tot
    r = (n * sts - st * ss) / np.sqrt((n * stt - st ** 2) * (n * sss - ss ** 2))
    return r, np.sqrt(se / n)


def boot_mult(k):
    return np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(B)], axis=1)


def group_boot(df, col):
    """Point estimate and bootstrap draws (B x 2: r, rmse) for one group of rows."""
    S = suff(df, col)
    point = metrics(S)
    M = boot_mult(S.shape[1])
    draws = np.column_stack(metrics(S, M))
    return np.array(point), draws


def ci(x):
    return np.nanpercentile(x, [2.5, 97.5])


# ----------------------------------------------------------------------- analysis
def seen_unseen_table(t, task_filter):
    rows = []
    sub = t[task_filter(t)]
    langs = ["all"] + list(LANG)
    for lang in langs:
        g = sub if lang == "all" else sub[sub.language == lang]
        for model in ["s15", "s16"]:
            ps, ds = group_boot(g[g.seen], model)
            pu, du = group_boot(g[~g.seen], model)
            diff = ds - du
            rows.append(dict(
                language=lang, model=model,
                n_seen=int(g.seen.sum()), n_unseen=int((~g.seen).sum()),
                clusters_seen=g[g.seen].final_cluster.nunique(),
                clusters_unseen=g[~g.seen].final_cluster.nunique(),
                r_seen=ps[0], r_seen_lo=ci(ds[:, 0])[0], r_seen_hi=ci(ds[:, 0])[1],
                r_unseen=pu[0], r_unseen_lo=ci(du[:, 0])[0], r_unseen_hi=ci(du[:, 0])[1],
                r_diff=ps[0] - pu[0], r_diff_lo=ci(diff[:, 0])[0], r_diff_hi=ci(diff[:, 0])[1],
                rmse_seen=ps[1], rmse_unseen=pu[1],
                rmse_diff=ps[1] - pu[1], rmse_diff_lo=ci(diff[:, 1])[0], rmse_diff_hi=ci(diff[:, 1])[1],
                target_sd_seen=g[g.seen].target.std(), target_sd_unseen=g[~g.seen].target.std(),
                target_mean_seen=g[g.seen].target.mean(), target_mean_unseen=g[~g.seen].target.mean(),
                raters_median_seen=g[g.seen].rater_count.median(),
                raters_median_unseen=g[~g.seen].rater_count.median(),
            ))
    return pd.DataFrame(rows)


def popularity_curves(t, e, sel):
    """r by cluster size bin, indexed to singletons, for Ocsai 1.5 and Ocsai 2."""
    out = {}
    for name, df, col in [("Ocsai 1.5", t[sel(t)], "s15"), ("Ocsai 1.6", t[sel(t)], "s16"),
                          ("Ocsai 2", e[sel(e)], "s2")]:
        Ss = [suff(df[df.sbin == b], col) for b in SIZE_LABS]
        pts = np.array([metrics(S) for S in Ss])           # bins x (r, rmse)
        draws = np.stack([np.column_stack(metrics(S, boot_mult(S.shape[1]))) for S in Ss])  # bins x B x 2
        ns = [int((df.sbin == b).sum()) for b in SIZE_LABS]
        out[name] = dict(point=pts, draws=draws, n=ns)
    return out


def did(t, e, sel, model="s15", ocsai2_col="s2"):
    """[common - singleton] for the leaked model minus the same for Ocsai 2.

    Common = clusters of 2+ original responses. Ocsai 2's common rows are reweighted
    so its cluster-size-bin mix matches the leaked model's test set.
    """
    a, b = t[sel(t)].copy(), e[sel(e)].copy()
    mix_a = a[a.csize >= 2].sbin.value_counts(normalize=True)
    mix_b = b[b.csize >= 2].sbin.value_counts(normalize=True)
    b["w"] = 1.0
    common = b.csize >= 2
    b.loc[common, "w"] = (mix_a / mix_b).reindex(b.loc[common, "sbin"]).values
    res = {}
    for name, df, col in [("leaked", a, model), ("ocsai2", b, ocsai2_col)]:
        p1, d1 = group_boot(df[df.csize == 1], col)
        p2, d2 = group_boot(df[df.csize >= 2], col)
        res[name] = (p2 - p1, d2 - d1, p1, p2)
    point = res["leaked"][0] - res["ocsai2"][0]
    draws = res["leaked"][1] - res["ocsai2"][1]
    return dict(point=point, lo=ci(draws[:, 0])[0], hi=ci(draws[:, 0])[1],
                rmse_lo=ci(draws[:, 1])[0], rmse_hi=ci(draws[:, 1])[1],
                leaked_gap=res["leaked"][0], ocsai2_gap=res["ocsai2"][0],
                leaked_ci=ci(res["leaked"][1][:, 0]), ocsai2_ci=ci(res["ocsai2"][1][:, 0]),
                n_leaked=(int((a.csize == 1).sum()), int((a.csize >= 2).sum())),
                n_ocsai2=(int((b.csize == 1).sum()), int((b.csize >= 2).sum())),
                leaked_levels=(res["leaked"][2], res["leaked"][3]),
                ocsai2_levels=(res["ocsai2"][2], res["ocsai2"][3]))


# --------------------------------------------------------------------------- figure
def fmt(v):
    return f"{v:+.2f}".replace("0.", ".").replace("-", "\u2212")


def style(ax):
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def make_figure(tab, dids):
    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 9.5})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 4.4), gridspec_kw=dict(width_ratios=[1.2, 1], wspace=0.9))

    # Panel A: dumbbell per language, Ocsai 1.5, AUT
    d = tab[tab.model == "s15"].copy()
    order = ["all"] + list(d[d.language != "all"].sort_values("n_seen", ascending=False).language)
    d = d.set_index("language").loc[order].reset_index()
    y = np.arange(len(d))[::-1].astype(float)
    y[0] += 0.6   # gap below the overall row
    for yi, row in zip(y, d.itertuples()):
        ax.plot([row.r_unseen, row.r_seen], [yi, yi], color="#c8c8c8", lw=2, solid_capstyle="round", zorder=1)
        for val, lo, hi, c, off in [(row.r_unseen, row.r_unseen_lo, row.r_unseen_hi, BLUE, -0.14),
                                    (row.r_seen, row.r_seen_lo, row.r_seen_hi, ORANGE, 0.14)]:
            ax.plot([lo, hi], [yi + off] * 2, color=c, lw=1, alpha=0.55, zorder=2)
            ax.scatter([val], [yi + off], s=34, color=c, edgecolor="white", linewidth=1.2, zorder=3)
        ax.text(1.02, yi, f"{row.n_seen:,} / {row.n_unseen:,}", va="center", ha="left",
                fontsize=8, color=INK2, transform=ax.get_yaxis_transform())
    labels = ["All languages" if lg == "all" else LANG[lg] for lg in d.language]
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.set_xticklabels(["0", ".25", ".50", ".75", "1"])
    ax.set_xlabel("Ocsai 1.5 correlation with human ratings (r)", color=INK2, fontsize=9)
    ax.text(1.02, y[0] + 0.95, "n seen /\nunseen", ha="left", va="bottom", fontsize=8, color=INK2,
            transform=ax.get_yaxis_transform())
    top = d.iloc[0]
    ax.annotate("unseen", xy=(top.r_unseen, y[0] - 0.14), xytext=(top.r_unseen - 0.2, y[0] + 0.75),
                fontsize=8.5, color=INK, ha="center", arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8))
    ax.annotate("seen", xy=(top.r_seen, y[0] + 0.14), xytext=(top.r_seen + 0.12, y[0] + 0.75),
                fontsize=8.5, color=INK, ha="center", arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8))
    ax.set_ylim(-0.7, y[0] + 1.4)
    style(ax)
    ax.set_title("A. Seen vs. unseen ideas, by language", loc="left", fontsize=10, color=INK, pad=10)

    # Panel B: accuracy gain on common vs. one-off ideas, leaked model vs. Ocsai 2
    groups = [("All languages", dids["AUT all languages"]), ("Non-English", dids["AUT non-English"]),
              ("English", dids["AUT English"])]
    yb = np.array([2.0, 1.0, 0.0])
    for yi, (lab, r) in zip(yb, groups):
        pts = [(r["ocsai2_gap"][0], r["ocsai2_ci"], BLUE, -0.14), (r["leaked_gap"][0], r["leaked_ci"], ORANGE, 0.14)]
        bx.plot([pts[0][0], pts[1][0]], [yi, yi], color="#c8c8c8", lw=2, solid_capstyle="round", zorder=1)
        for val, (lo, hi), c, off in pts:
            bx.plot([lo, hi], [yi + off] * 2, color=c, lw=1, alpha=0.55, zorder=2)
            bx.scatter([val], [yi + off], s=34, color=c, edgecolor="white", linewidth=1.2, zorder=3)
        bx.text(1.03, yi + 0.06, fmt(r["point"][0]), va="center", ha="left", fontsize=9,
                color=INK, transform=bx.get_yaxis_transform())
        lab_txt = f"{fmt(r['lo'])} to {fmt(r['hi'])}"
        bx.text(1.03, yi - 0.17, lab_txt, va="center", ha="left", fontsize=7.5,
                color=INK, transform=bx.get_yaxis_transform())
    bx.text(1.03, yb[0] + 0.3, "Leakage\nestimate", ha="left", va="bottom", fontsize=8, color=INK2,
            transform=bx.get_yaxis_transform())
    bx.axvline(0, color="#bbbbbb", lw=0.8, zorder=0)
    bx.set_yticks(yb)
    bx.set_yticklabels([g[0] for g in groups])
    bx.get_yticklabels()[0].set_fontweight("bold")
    bx.set_xlim(-0.15, 0.25)
    bx.set_xticks([-0.1, 0, 0.1, 0.2])
    bx.set_xticklabels(["\u2212.10", "0", "+.10", "+.20"])
    bx.set_xlabel("Gain in r, common ideas over one-off ideas", color=INK2, fontsize=9)
    r0 = groups[0][1]
    bx.annotate("Ocsai 2:\nnever seen", xy=(r0["ocsai2_gap"][0], yb[0] - 0.14),
                xytext=(-0.07, yb[0] + 0.55), fontsize=8, color=INK, ha="center", va="bottom",
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8))
    bx.annotate("Ocsai 1.5:\nseen if common", xy=(r0["leaked_gap"][0], yb[0] + 0.14),
                xytext=(0.14, yb[0] + 0.55), fontsize=8, color=INK, ha="center", va="bottom",
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8))
    bx.set_ylim(-0.6, yb[0] + 1.35)
    style(bx)
    bx.set_title("B. Popularity vs. leakage", loc="left", fontsize=10, color=INK, pad=10)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT_PNG}")


def main():
    t, e, n_unc = load()
    print(f"Ocsai 1.5 test rows: {len(t) + n_unc:,}; unclustered (excluded): {n_unc}; analysed: {len(t):,}")
    print(f"  seen: {t.seen.sum():,} ({t.seen.mean():.1%}); seen via same-language paraphrase: "
          f"{t.seen_same_lang.sum():,}; via other languages only: {(t.seen & ~t.seen_same_lang).sum():,}")
    # random-split check: P(seen | cluster size) vs. 1 - 0.2^(size-1)
    ptrain = 80_784 / 101_082
    for s in [2, 3]:
        print(f"  size {s}: P(seen) = {t[t.csize == s].seen.mean():.3f}, "
              f"expected if random {1 - (1 - ptrain) ** (s - 1):.3f}")

    uses = lambda d: d.type == "uses"            # noqa: E731
    alltasks = lambda d: d.type.notna()         # noqa: E731
    nonEng_uses = lambda d: (d.type == "uses") & (d.language != "eng")  # noqa: E731
    eng_uses = lambda d: (d.type == "uses") & (d.language == "eng")     # noqa: E731

    tab = seen_unseen_table(t, uses)
    tab_all = seen_unseen_table(t, alltasks).query("language == 'all'").assign(language="all tasks")
    out = pd.concat([tab.assign(tasks="uses"), tab_all.assign(tasks="all")])
    out.round(4).to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV}")
    cols = ["language", "model", "n_seen", "n_unseen", "r_seen", "r_unseen", "r_diff", "r_diff_lo", "r_diff_hi",
            "rmse_seen", "rmse_unseen", "rmse_diff", "rmse_diff_lo", "rmse_diff_hi"]
    print(out[cols + ["tasks"]].round(3).to_string(index=False))

    print("\nSeen through same-language vs. other-language paraphrases only (AUT, Ocsai 1.5 / 1.6):")
    u = t[uses(t)]
    for lab, m in [("same-language", u.seen_same_lang), ("other-language only", u.seen & ~u.seen_same_lang),
                   ("unseen", ~u.seen)]:
        g = u[m]
        r15, e15 = metrics(suff(g, "s15"))
        r16, e16 = metrics(suff(g, "s16"))
        print(f"  {lab:20s} n={len(g):5d}  1.5 r={r15:.3f} rmse={e15:.3f}  1.6 r={r16:.3f} rmse={e16:.3f}")
    for model in ["s15", "s16"]:
        po, do = group_boot(u[u.seen & ~u.seen_same_lang], model)
        pu, du = group_boot(u[~u.seen], model)
        print(f"  {model} other-language-only minus unseen: dr={po[0]-pu[0]:+.3f} {ci((do - du)[:, 0]).round(3)}, "
              f"drmse={po[1]-pu[1]:+.3f} {ci((do - du)[:, 1]).round(3)}")

    print("\nSize-2 clusters only (one other response; seen if it is in training):")
    for model in ["s15", "s16"]:
        g = t[uses(t) & (t.csize == 2)]
        ps, ds = group_boot(g[g.seen], model)
        pu, du = group_boot(g[~g.seen], model)
        dd = ds - du
        print(f"  {model}: seen n={g.seen.sum()} r={ps[0]:.3f} rmse={ps[1]:.3f}; unseen n={(~g.seen).sum()} "
              f"r={pu[0]:.3f} rmse={pu[1]:.3f}; dr={ps[0]-pu[0]:+.3f} {ci(dd[:, 0]).round(3)}, "
              f"drmse={ps[1]-pu[1]:+.3f} {ci(dd[:, 1]).round(3)}")

    print("\nPlacebo, Ocsai 1 (never trained on non-English), non-English AUT:")
    g = t[nonEng_uses(t)]
    ps, ds = group_boot(g[g.seen], "s1")
    pu, du = group_boot(g[~g.seen], "s1")
    print(f"  seen r={ps[0]:.3f}, unseen r={pu[0]:.3f}, dr={ps[0]-pu[0]:+.3f} {ci((ds - du)[:, 0]).round(3)}; "
          f"drmse={ps[1]-pu[1]:+.3f}")

    print("\nDifference in differences vs. Ocsai 2 ([common - one-off] for leaked model minus Ocsai 2):")
    dids, did_rows = {}, []
    for lab, sel in [("AUT all languages", uses), ("AUT non-English", nonEng_uses), ("AUT English", eng_uses),
                     ("all tasks", alltasks)]:
        for model in ["s15", "s16"]:
            r = did(t, e, sel, model)
            if model == "s15":
                dids[lab] = r
            did_rows.append(dict(subset=lab, model=model, n_oneoff=r["n_leaked"][0], n_common=r["n_leaked"][1],
                                 ocsai2_n_oneoff=r["n_ocsai2"][0], ocsai2_n_common=r["n_ocsai2"][1],
                                 gap_r=r["leaked_gap"][0], gap_r_lo=r["leaked_ci"][0], gap_r_hi=r["leaked_ci"][1],
                                 ocsai2_gap_r=r["ocsai2_gap"][0], ocsai2_gap_r_lo=r["ocsai2_ci"][0],
                                 ocsai2_gap_r_hi=r["ocsai2_ci"][1], did_r=r["point"][0], did_r_lo=r["lo"],
                                 did_r_hi=r["hi"], gap_rmse=r["leaked_gap"][1], ocsai2_gap_rmse=r["ocsai2_gap"][1],
                                 did_rmse=r["point"][1], did_rmse_lo=r["rmse_lo"], did_rmse_hi=r["rmse_hi"]))
            print(f"  {lab:18s} {model}: leaked gap r={r['leaked_gap'][0]:+.3f} rmse={r['leaked_gap'][1]:+.3f}; "
                  f"Ocsai 2 gap r={r['ocsai2_gap'][0]:+.3f} rmse={r['ocsai2_gap'][1]:+.3f}; "
                  f"DiD r={r['point'][0]:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}], "
                  f"rmse={r['point'][1]:+.3f} [{r['rmse_lo']:+.3f}, {r['rmse_hi']:+.3f}]")

    pd.DataFrame(did_rows).round(4).to_csv(OUT_CSV.with_name("leakage_did_results.csv"), index=False)

    # What leakage did to the headline: full AUT test-set RMSE, actual vs. with the seen rows'
    # leakage-attributable RMSE advantage (DiD, all languages) removed.
    g = t[uses(t)]
    for model in ["s15", "s16"]:
        _, e_seen = metrics(suff(g[g.seen], model))
        _, e_uns = metrics(suff(g[~g.seen], model))
        r_full, e_full = metrics(suff(g, model))
        adj = [x for x in did_rows if x["subset"] == "AUT all languages" and x["model"] == model][0]["did_rmse"]
        f = g.seen.mean()
        e_cf = np.sqrt(f * (e_seen - adj) ** 2 + (1 - f) * e_uns ** 2)
        print(f"  {model}: full AUT test r={r_full:.3f}, RMSE={e_full:.3f}; RMSE without leakage advantage ~{e_cf:.3f}")

    # Headline inflation: r on the whole row-level test set minus r on its unseen rows only.
    # Seen status is a cluster property, so one cluster bootstrap covers both.
    print("\nHeadline inflation (full test set r minus unseen-only r):")
    for lab, sel in [("AUT", uses), ("all tasks", alltasks), ("AUT non-English", nonEng_uses)]:
        for model in ["s15", "s16"]:
            g = t[sel(t)]
            S = suff(g, model)
            unseen_c = (g.groupby("final_cluster").seen.first().sort_index() == False).values  # noqa: E712
            Su = S * unseen_c
            M = boot_mult(S.shape[1])
            rf, ef = metrics(S)
            ru, eu = metrics(Su)
            rfb, efb = metrics(S, M)
            rub, eub = metrics(Su, M)
            print(f"  {lab:16s} {model}: full r={rf:.3f} RMSE={ef:.3f}; unseen r={ru:.3f} RMSE={eu:.3f}; "
                  f"inflation r={rf-ru:+.3f} {ci(rfb - rub).round(3)}, RMSE={ef-eu:+.3f} {ci(efb - eub).round(3)}")

    print("\nDiD with Ocsai 2 top-1 instead of weighted@5 (Ocsai 1.5 is top-1):")
    for lab, sel in [("AUT all languages", uses), ("AUT non-English", nonEng_uses)]:
        r = did(t, e, sel, "s15", ocsai2_col="s2top")
        print(f"  {lab}: Ocsai 2 gap r={r['ocsai2_gap'][0]:+.3f}; DiD r={r['point'][0]:+.3f} "
              f"[{r['lo']:+.3f}, {r['hi']:+.3f}]")

    curves = popularity_curves(t, e, nonEng_uses)
    print("\nPopularity curves, non-English AUT (r by cluster-size bin):")
    for name, cv in curves.items():
        print(f"  {name}: " + ", ".join(f"{b}: {p[0]:.3f} (n={n})" for b, p, n in zip(SIZE_LABS, cv['point'], cv['n'])))
    make_figure(tab, dids)


if __name__ == "__main__":
    main()
