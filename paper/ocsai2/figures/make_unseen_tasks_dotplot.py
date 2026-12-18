"""Unseen-task evaluation as one dot chart: Ocsai 1 (T5), Ocsai 1.6 and Ocsai 2 on three open datasets.

Rows: German scientific creativity (Goecke et al., 2024), English five-sentence stories (Johnson et al.,
2023), and the ten-language story set of Luchini et al. (2025), one row per language. Values are Pearson r
with the human mean and 95% percentile bootstrap intervals (2,000 draws, participants resampled), read from
the item-52 results file written by ocsai-py `scripts/unseen_eval/analyze.py`. Primary scoring as in the
paper: Ocsai 1.6 top-1, Ocsai 2 weighted@5. Ocsai 1 is the 2022 T5-base model (the GPT-3 version is no
longer served); it has no score for Arabic, Hebrew, Russian or Chinese, whose scripts T5 cannot represent.

Run: uv run --project ~/workprojects/ocs/ocsai-py python figures/make_unseen_tasks_dotplot.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path.home() / "workprojects/ocs/ocsai-py/data/results/unseen_eval/unseen_r_by_dataset.csv"
OUT_PNG = Path.home() / "workspace/Obsidian Vault/Projects/ocs/ocsai2-figures/unseen_tasks_dotplot.png"

C1, C16, C2 = "#84b9f3", "#257de0", "#0e3d7e"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

ROWS = [
    ("sctt_german", "Scientific creativity, German"),
    ("stories_eng1", "Stories, English (Johnson et al.)"),
]
LANGS = {"ara": "Arabic", "chi": "Chinese", "dut": "Dutch", "eng": "English", "fre": "French",
         "ger": "German", "heb": "Hebrew", "pol": "Polish", "rus": "Russian", "spa": "Spanish"}
MODELS = [("ocsai1_t5", "top1", C1, "Ocsai 1"), ("ocsai1.6", "top1", C16, "Ocsai 1.6"),
          ("ocsai2", "weighted5", C2, "Ocsai 2")]


def style(ax):
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    df = pd.read_csv(RESULTS)
    get = {(r.dataset, r.model, r.score): r for r in df.itertuples()}
    multi = sorted((f"stories_multi_{k}" for k in LANGS),
                   key=lambda d: get[(d, "ocsai2", "weighted5")].r, reverse=True)
    rows = ROWS + [(d, LANGS[d[-3:]]) for d in multi]

    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 9.5})
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    # one blank slot between the two single-language sets and the multilingual block
    ys = [len(rows), len(rows) - 1] + list(range(len(rows) - 3, -1, -1))[: len(multi)]
    offs = {"ocsai1_t5": 0.22, "ocsai1.6": 0.0, "ocsai2": -0.22}
    for y, (d, _) in zip(ys, rows):
        n = get[(d, "ocsai2", "weighted5")].n
        ax.text(1.005, y, f"{n:,}", va="center", ha="left", fontsize=8, color=INK2,
                transform=ax.get_yaxis_transform())
        for m, sc, col, _lab in MODELS:
            r = get.get((d, m, sc))
            if r is None or pd.isna(r.r):
                continue
            yy = y + offs[m]
            ax.plot([r.lo, r.hi], [yy, yy], color=col, lw=1.3, alpha=0.8, zorder=2)
            ax.scatter([r.r], [yy], s=26, color=col, edgecolor="white", linewidth=0.9, zorder=3)
    ax.text(1.005, ys[0] + 0.7, "n", va="bottom", ha="left", fontsize=8, color=INK2,
            transform=ax.get_yaxis_transform())
    ax.text(-0.012, ys[2] + 0.85, "Stories in ten languages (Luchini et al.)", fontsize=9,
            color=INK, ha="right", va="center", transform=ax.get_yaxis_transform())
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in rows])
    handles = [plt.Line2D([], [], marker="o", ls="-", color=c, markeredgecolor="white", label=l)
               for _, _, c, l in MODELS]
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=8.5, ncol=3,
              bbox_to_anchor=(0.0, 1.0), handletextpad=0.4, columnspacing=1.2)
    ax.set_xlim(-0.2, 1.0)
    ax.set_xticks(np.arange(-0.2, 1.01, 0.2))
    ax.set_xticklabels(["\u22120.2", "0", ".2", ".4", ".6", ".8", "1.0"])
    ax.axvline(0, color="#bbbbbb", lw=0.8, zorder=1)
    ax.set_ylim(-0.6, ys[0] + 0.6)
    ax.set_xlabel("Correlation with human ratings (Pearson r), 95% CI", color=INK2, fontsize=9)
    style(ax)
    OUT_PNG.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
