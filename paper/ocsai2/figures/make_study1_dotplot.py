"""Study 1 results as one dot chart: Ocsai 1 -> 1.5 -> 1.6 by language, and 1.5 -> 1.6 by task.

Proposed replacement for Figure 1 (which mixed in Ocsai 2 on a different test set) and for
Tables 2 and 3. Every value is copied from the manuscript's Tables 2 and 3:

  Panel A (Table 2): Alternate Uses, Ocsai 1.5 held-out test set minus any response in Ocsai 1's
    training data. All three models scored on the same responses (English n = 1,405).
  Panel B (Table 3): English-only task types, full Ocsai 1.5 test set. Uses (English) here is
    all 3,692 English Uses test responses, so it differs from panel A's English row.

Run: uv run --project ~/workprojects/ocs/ocsai-py python figures/make_study1_dotplot.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT_PNG = Path.home() / "workspace/Obsidian Vault/Projects/ocs/ocsai2-figures/study1_generations_dotplot.png"

# Blue ordinal ramp (validated: monotone, single hue, light end 2.06:1 on white)
C1, C15, C16 = "#84b9f3", "#257de0", "#0e3d7e"
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"

# Table 2: language, n, Ocsai 1, Ocsai 1.5, Ocsai 1.6
TABLE2 = [
    ("English", 1405, .601, .699, .731),
    ("German", 2094, .573, .754, .814),
    ("French", 525, .561, .722, .779),
    ("Dutch", 1069, .538, .726, .797),
    ("Spanish", 110, .631, .603, .771),
    ("Polish", 1162, .487, .672, .735),
    ("Russian", 286, .443, .614, .723),
    ("Italian", 1333, .495, .602, .683),
    ("Chinese", 2518, .387, .543, .654),
    ("Hebrew", 113, .308, .463, .764),
    ("Arabic", 148, .226, .273, .450),
]
# Table 3: task, Ocsai 1.5, Ocsai 1.6
TABLE3 = [
    ("Instances", .917, .939),
    ("Completion", .860, .889),
    ("Metaphors", .704, .750),
    ("Uses (n = 3,692)", .736, .764),
    ("Consequences", .560, .691),
]


def style(ax):
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def dots(ax, y, vals, cols, size=34):
    ax.plot([min(vals), max(vals)], [y, y], color="#cfcfcf", lw=1.6, zorder=1, solid_capstyle="round")
    for v, c in zip(vals, cols):
        ax.scatter([v], [y], s=size, color=c, edgecolor="white", linewidth=1.1, zorder=3)


def main():
    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 9.5})
    a_rows = sorted(TABLE2, key=lambda r: r[4], reverse=True)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.4, 6.0), sharex=True,
                                 gridspec_kw=dict(height_ratios=[len(a_rows) + 1.6, len(TABLE3) + 1.6],
                                                  hspace=0.28))

    # Panel A: by language
    y = np.arange(len(a_rows))[::-1]
    for yi, (lang, n, v1, v15, v16) in zip(y, a_rows):
        dots(ax, yi, [v1, v15, v16], [C1, C15, C16])
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in a_rows])
    for yi, r in zip(y, a_rows):
        ax.text(1.005, yi, f"{r[1]:,}", va="center", ha="left", fontsize=8, color=INK2,
                transform=ax.get_yaxis_transform())
    ax.text(1.005, y[0] + 0.9, "n", va="bottom", ha="left", fontsize=8, color=INK2,
            transform=ax.get_yaxis_transform())
    top = a_rows[0]
    for v, lab in [(top[2], "Ocsai 1\nEnglish only"), (top[3], "Ocsai 1.5\nmultilingual")]:
        ax.text(v, y[0] + 0.45, lab, ha="center", va="bottom", fontsize=8, color=INK, linespacing=1.1)
    ax.text(top[4] + 0.015, y[0], "Ocsai 1.6\nsame data,\nnew base model", ha="left", va="center", fontsize=8,
            color=INK, linespacing=1.1)
    ax.set_ylim(-0.7, len(a_rows) + 0.6)
    ax.set_title("A. Alternate Uses, by language (same test responses for all three models)", loc="left",
                 fontsize=10, color=INK, pad=6)
    style(ax)

    # Panel B: by task (English)
    yb = np.arange(len(TABLE3))[::-1]
    for yi, (task, v15, v16) in zip(yb, TABLE3):
        dots(bx, yi, [v15, v16], [C15, C16])
    bx.set_yticks(yb)
    bx.set_yticklabels([r[0] for r in TABLE3])
    t0 = TABLE3[0]
    for v, lab, ha in [(t0[1], "1.5", "right"), (t0[2], "1.6", "left")]:
        bx.text(v + (-0.008 if ha == "right" else 0.008), yb[0] + 0.32, lab, ha=ha, va="bottom", fontsize=8,
                color=INK)
    bx.set_ylim(-0.7, len(TABLE3) - 0.2)
    bx.set_title("B. English, by task type (Ocsai 1.5 and 1.6)", loc="left", fontsize=10, color=INK, pad=6)
    style(bx)
    bx.set_xlim(0.2, 1.0)
    bx.set_xticks([.2, .3, .4, .5, .6, .7, .8, .9, 1.0])
    bx.set_xticklabels(["0.2", ".3", ".4", ".5", ".6", ".7", ".8", ".9", "1.0"])
    bx.set_xlabel("Correlation with human ratings (Pearson r)", color=INK2, fontsize=9)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
