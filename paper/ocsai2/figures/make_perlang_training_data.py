"""Ocsai 2 per-language accuracy against the amount of original-language training data.

Replaces Tables 9 and 11. For each language: test r of Ocsai 2 (GPT-4.1-mini, weighted@5)
against pooled cluster targets (filled) and original per-language targets (hollow), plotted
against the number of original-language (untranslated) responses that language had in the
training set (log scale). Whiskers: 95% cluster-bootstrap interval for the pooled-target r
(2,000 draws, resampling Ocsai 2 clusters within the language). The CSV also has the
dual-target difference with its cluster-bootstrap interval, and how many test rows per language
have a pooled target that differs from their original rating.

Inputs (parent repo, read only):
  data/results/ocsai2_lg_41mini_dual_eval_weighted5.csv    predictions, both targets, language
  data/training/ocsai2/ocsai2_final_sample.csv             train counts; cluster ids of test rows

The r values reproduce Tables 9 and 11 exactly (checked in main()).

Run: uv run --project ~/workprojects/ocs/ocsai-py python figures/make_perlang_training_data.py
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REPO = Path.home() / "workprojects/ocs/ocsai-py"
OUT_PNG = Path.home() / "workspace/Obsidian Vault/Projects/ocs/ocsai2-figures/perlang_vs_training_data.png"
OUT_CSV = Path(__file__).resolve().parent / "perlang_vs_training_data.csv"

B = 2000
rng = np.random.default_rng(20261214)
BLUE = "#2370cd"
ORANGE = "#f47230"
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
LANG = {"eng": "English", "ger": "German", "dut": "Dutch", "fre": "French", "pol": "Polish",
        "chi": "Chinese", "rus": "Russian", "ita": "Italian", "heb": "Hebrew", "spa": "Spanish",
        "ara": "Arabic"}
# Tables 9 and 11 as printed in the manuscript: n, r (cluster), r (original)
# Corrected (Silvia et al., 2008, duplicates removed) targets, 2026-12-18. Before the fix: eng .852,
# ita .710, pol .750, heb .701, spa .640 against pooled targets; original-target values unchanged.
TABLES = {"eng": (5701, .851, .842), "chi": (2433, .747, .728), "ger": (1885, .850, .846),
          "ita": (1229, .709, .706), "dut": (1089, .825, .825), "pol": (1081, .749, .738),
          "fre": (496, .806, .796), "rus": (245, .744, .756), "heb": (123, .698, .659),
          "ara": (113, .359, .347), "spa": (91, .636, .591)}


def load():
    e = pd.read_csv(REPO / "data/results/ocsai2_lg_41mini_dual_eval_weighted5.csv")
    fs = pd.read_csv(REPO / "data/training/ocsai2/ocsai2_final_sample.csv")
    ntrain = fs[(fs.cluster_split == "train") & ~fs.translated].language.value_counts()
    e["resp"] = e.user_prompt.str.extract(r"RESPONSE: `(.*?)`(?:\n\n## Details|\s*$)", flags=re.S)[0]
    e["prm"] = e.user_prompt.str.extract(r"PROMPT: (.*?)\n")[0]
    te = fs[fs.cluster_split == "test"].rename(columns={"response": "resp", "prompt": "prm"})
    key = ["resp", "prm", "language"]
    e = e.merge(te[key + ["final_cluster"]].drop_duplicates(key), on=key, how="left", validate="m:1")
    assert e.final_cluster.notna().all() and len(e) == 14_486
    return e, ntrain


def boot_r(g, tcol):
    cid, inv = np.unique(g.final_cluster.values, return_inverse=True)
    x, y = g.weighted_prediction.values, g[tcol].values
    S = np.vstack([np.bincount(inv, weights=v, minlength=len(cid))
                   for v in [np.ones_like(x), x, y, x * x, y * y, x * y]])
    k = len(cid)
    M = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(B)], axis=1)
    n, sx, sy, sxx, syy, sxy = S @ M
    r = (n * sxy - sx * sy) / np.sqrt((n * sxx - sx ** 2) * (n * syy - sy ** 2))
    return np.nanpercentile(r, [2.5, 97.5])


def boot_diff(g):
    """95% cluster-bootstrap interval for r(cluster target) - r(original target)."""
    cid, inv = np.unique(g.final_cluster.values, return_inverse=True)
    x, a, b = g.weighted_prediction.values, g.cluster_target.values, g.original_target.values
    S = np.vstack([np.bincount(inv, weights=v, minlength=len(cid))
                   for v in [np.ones_like(x), x, a, b, x * x, a * a, b * b, x * a, x * b]])
    k = len(cid)
    M = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(B)], axis=1)
    n, sx, sa, sb, sxx, saa, sbb, sxa, sxb = S @ M

    def r(sy, syy, sxy):
        return (n * sxy - sx * sy) / np.sqrt((n * sxx - sx ** 2) * (n * syy - sy ** 2))
    return np.nanpercentile(r(sa, saa, sxa) - r(sb, sbb, sxb), [2.5, 97.5])


def main():
    e, ntrain = load()
    rows = []
    for lang, g in e.groupby("language"):
        rc = g.weighted_prediction.corr(g.cluster_target)
        ro = g.weighted_prediction.corr(g.original_target)
        n, tc, to = TABLES[lang]
        assert len(g) == n and round(rc, 3) == tc and round(ro, 3) == to, lang
        lo, hi = boot_r(g, "cluster_target")
        dlo, dhi = boot_diff(g)
        chg = (g.cluster_target - g.original_target).abs() > 1e-9
        rows.append(dict(language=lang, n_test=len(g), n_train_original=int(ntrain[lang]),
                         r_cluster=rc, r_cluster_lo=lo, r_cluster_hi=hi, r_original=ro,
                         r_diff=rc - ro, r_diff_lo=dlo, r_diff_hi=dhi,
                         n_target_changed=int(chg.sum()), clusters_target_changed=g[chg].final_cluster.nunique()))
    R = pd.DataFrame(rows).sort_values("n_train_original")
    R.round(4).to_csv(OUT_CSV, index=False)
    print(R.round(3).to_string(index=False))
    for lab, sub in [("all 11", R), ("without Arabic", R[R.language != "ara"])]:
        rho, p = stats.spearmanr(sub.n_train_original, sub.r_cluster)
        print(f"Spearman rho (training n vs. r, pooled targets), {lab}: {rho:.2f}, p = {p:.3f}")
    make_figure(R)


def make_figure(R):
    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 9.5})
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    # label offsets (points) to keep names clear of neighbours
    off = {"spa": (-7, 0, "right"), "heb": (7, 0, "left"), "ara": (7, 0, "left"), "rus": (-7, 0, "right"),
           "fre": (-7, 0, "right"), "dut": (-7, 3, "right"), "pol": (-7, 0, "right"), "ita": (0, -14, "center"),
           "ger": (0, 10, "center"), "chi": (7, -3, "left"), "eng": (7, 0, "left")}
    for _, r in R.iterrows():
        c = ORANGE if r.language == "ara" else BLUE
        x = r.n_train_original
        ax.plot([x, x], [r.r_cluster_lo, r.r_cluster_hi], color=c, lw=1, alpha=0.45, zorder=1)
        ax.plot([x, x], [r.r_original, r.r_cluster], color=c, lw=1.6, zorder=2)
        ax.scatter([x], [r.r_original], s=30, facecolor="white", edgecolor=c, linewidth=1.3, zorder=3)
        ax.scatter([x], [r.r_cluster], s=30, color=c, edgecolor="white", linewidth=1.1, zorder=4)
        dx, dy, ha = off[r.language]
        ax.annotate(f"{LANG[r.language]} {r.r_cluster:.2f}".replace("0.", "."), (x, r.r_cluster),
                    xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=8.5, color=INK)
    # marker key in the empty lower right
    kx, ky = 5200, 0.34
    ax.scatter([kx], [ky + 0.05], s=30, color=BLUE, edgecolor="white", linewidth=1.1, zorder=4)
    ax.scatter([kx], [ky], s=30, facecolor="white", edgecolor=BLUE, linewidth=1.3, zorder=3)
    ax.text(kx * 1.12, ky + 0.05, "against pooled cluster targets (trained on)", va="center",
            fontsize=8, color=INK2)
    ax.text(kx * 1.12, ky, "against original per-language targets", va="center", fontsize=8, color=INK2)
    ax.plot([kx, kx], [ky - 0.07, ky - 0.03], color=BLUE, lw=1, alpha=0.45)
    ax.text(kx * 1.12, ky - 0.05, "95% interval, pooled targets", va="center", fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(250, 60_000)
    ax.set_xticks([300, 1000, 3000, 10_000, 30_000])
    ax.set_xticklabels(["300", "1,000", "3,000", "10,000", "30,000"])
    ax.minorticks_off()
    ax.set_ylim(0.15, 0.95)
    ax.set_yticks([.2, .3, .4, .5, .6, .7, .8, .9])
    ax.set_yticklabels(["0.2", ".3", ".4", ".5", ".6", ".7", ".8", ".9"])
    ax.set_xlabel("Original-language responses in training (log scale)", color=INK2, fontsize=9)
    ax.set_ylabel("Test correlation with human ratings (r)", color=INK2, fontsize=9)
    for sname in ["top", "right"]:
        ax.spines[sname].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb")
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
