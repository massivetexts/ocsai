"""Schematic of the Ocsai 2 pipeline, drawn on one real idea: "toothpick" as a use for a paperclip.

Not a data chart. Every label comes from cluster 56794 in cluster_grouped_scores.csv (checked in
main()): six original-language responses in four languages, their human ratings and judgment
counts (participants x raters, not distinct raters), their English translations, the pooled
target (2.67 from 142 judgments), and their splits (Ocsai 2: all train; Ocsai 1.5's row-level
split: stecchino in test, the other five in train).

Run: uv run --project ~/workprojects/ocs/ocsai-py python figures/make_hook_schematic.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO = Path.home() / "workprojects/ocs/ocsai-py"
OUT_PNG = Path.home() / "workspace/Obsidian Vault/Projects/ocs/ocsai2-figures/hook_toothpick_schematic.png"
CLUSTER = 56794

BLUE = "#2370cd"
ORANGE = "#f47230"
INK = "#191919"
INK2 = "#666666"
CARD = "#f3f5f8"
LINE = "#b8c4d4"

LANGS = [("dut", "Dutch"), ("eng", "English"), ("ger", "German"), ("ita", "Italian")]


def check():
    cg = pd.read_csv(REPO / "data/training/ocsai2/cluster_grouped_scores.csv", low_memory=False,
                     usecols=["response", "language", "old_target", "old_rater_count", "response_eng",
                              "default_split", "final_cluster", "target", "rater_count", "cluster_split"])
    m = cg[cg.final_cluster == CLUSTER]
    assert len(m) == 6 and round(m.target.iloc[0], 2) == 2.67 and m.rater_count.iloc[0] == 142
    assert (m.cluster_split == "train").all()
    assert set(m[m.default_split == "test"].response) == {"stecchino"}
    g = m.groupby("language").apply(lambda d: pd.Series(dict(
        mean=np.average(d.old_target, weights=d.old_rater_count), n=d.old_rater_count.sum(),
        resp=list(d.sort_values("old_rater_count", ascending=False).response),
        eng=list(d.sort_values("old_rater_count", ascending=False).response_eng))), include_groups=False)
    print(g)
    return g


def card(ax, x, y, w, h, fc=CARD, ec="none", lw=0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=lw))


def arrow(ax, p, q, color=LINE, lw=1.3, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def brace(ax, x, y0, y1, w, color, lw=1.6, r=1.6):
    """Right-facing curly brace from y0 to y1 at x, tip at x + w (smooth tanh profile)."""
    yy = np.linspace(y0, y1, 400)
    s = np.minimum(yy - y0, y1 - yy)
    m = np.abs(yy - (y0 + y1) / 2)
    f = 0.5 * np.tanh(s / r) + 0.5 * (1 - np.tanh(m / r))
    ax.plot(x + w * f, yy, color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round")


def main():
    g = check()
    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 8.5})
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    ax.set_xlim(0, 160)
    ax.set_ylim(6, 70)
    ax.axis("off")

    heads = [(1, "Rated responses"), (52, "1  Translate"), (76, "2  Cluster"), (99, "3  Pool ratings"),
             (133, "4  Split by idea")]
    for x, t in heads:
        ax.text(x, 67, t, fontsize=9.5, color=INK, ha="left", va="center")
    ax.plot([1, 160], [63.5, 63.5], color="#dddddd", lw=0.8)

    # Column 1: one card per language; column 2: English translation
    ys = [49, 36, 23, 10]
    ch = 11
    for (code, name), y in zip(LANGS, ys):
        r = g.loc[code]
        card(ax, 1, y, 47, ch)
        ax.text(3, y + ch - 2.5, name, fontsize=7.5, color=INK2, va="center")
        ax.text(3, y + 5.3, ", ".join(r.resp), fontsize=9, color=INK, va="center", style="italic")
        ax.text(3, y + 2.0, f"rated {r['mean']:.1f}  \u00b7  {int(r.n)} judgments", fontsize=7.5, color=INK2,
                va="center")
        tr = "toothpick(s)" if code == "ita" else "toothpick"
        ax.text(53, y + ch / 2, tr, fontsize=8.5, color=INK, va="center")
        arrow(ax, (48.8, y + ch / 2), (52, y + ch / 2))

    # Column 3: the translations converge, through a curly brace, into one idea
    y_top, y_bot = ys[0] + ch / 2, ys[-1] + ch / 2
    brace(ax, 75.5, y_bot, y_top, 4.0, color=BLUE)
    tip = (79.5, (y_top + y_bot) / 2)
    ax.add_patch(FancyBboxPatch((82.0, tip[1] - 2.8), 14.0, 5.6, boxstyle="round,pad=0,rounding_size=2.8",
                                fc=BLUE, ec="none"))
    ax.text(89.0, tip[1], "one idea", fontsize=8, color="white", ha="center", va="center")
    arrow(ax, (tip[0] + 0.4, tip[1]), (81.8, tip[1]), color=BLUE, lw=1.3)
    arrow(ax, (96.2, tip[1]), (98.6, tip[1]))

    # Column 4: number line 1-5 with language means and pooled target
    x0, x1, yl = 99, 127, 35.5

    def X(v):
        return x0 + (v - 1) / 4 * (x1 - x0)
    ax.plot([X(1), X(5)], [yl, yl], color="#bbbbbb", lw=1)
    for v in [1, 2, 3, 4, 5]:
        ax.plot([X(v)] * 2, [yl - 0.8, yl + 0.8], color="#bbbbbb", lw=1)
        ax.text(X(v), yl - 3.2, str(v), fontsize=7.5, color=INK2, ha="center", va="center")
    place = {"eng": (45, "right", -0.4), "dut": (45, "left", 0.4), "ger": (50.5, "center", 0),
             "ita": (56, "center", 0)}
    for code, name in LANGS:
        r = g.loc[code]
        ax.scatter([X(r["mean"])], [yl], s=6 + r.n * 1.4, color=BLUE, alpha=0.35, edgecolor=BLUE, lw=0.8,
                   zorder=3)
        ly, ha, dx = place[code]
        ax.plot([X(r["mean"])] * 2, [yl + 2.4, ly - 1.6], color="#d0d0d0", lw=0.7, zorder=1)
        ax.text(X(r["mean"]) + dx, ly, f"{name} {r['mean']:.1f}", fontsize=7.5, color=INK, ha=ha, va="center")
    ax.plot([X(2.67)] * 2, [yl - 5.5, yl + 1.6], color=ORANGE, lw=2.2, zorder=4, solid_capstyle="round")
    ax.text(X(2.67), yl - 7.3, "one target: 2.67\n(all 142 judgments)", fontsize=8, color=INK, ha="center",
            va="top", linespacing=1.15)
    arrow(ax, (128.3, yl), (132.3, yl))

    # Column 5: split by idea
    card(ax, 133, 37.5, 27, 21, fc="#e8f0fb")
    ax.text(135, 55, "Training", fontsize=8.5, color=INK, va="center")
    ax.text(135, 46.5, "all 6 phrasings,\nall 4 languages,\ntarget 2.67", fontsize=7.5, color=INK,
            va="center", linespacing=1.2)
    card(ax, 133, 13, 27, 21, fc="white", ec="#cccccc", lw=0.8)
    ax.text(135, 30.5, "Test", fontsize=8.5, color=INK, va="center")
    ax.text(135, 23, "no phrasing of\nthis idea, in any\nlanguage", fontsize=7.5, color=INK, va="center",
            linespacing=1.2)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
