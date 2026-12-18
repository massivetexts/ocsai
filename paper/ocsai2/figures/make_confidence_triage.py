"""Confidence triage: if you hand-check the least confident Ocsai 2 scores first, how many
large errors do you catch?

Same predictions and target as the calibration figure (Figure 4): Ocsai 2 GPT-4.1-mini,
weighted@5 prediction, against the pooled cluster target; confidence = top-token probability.
Large error = |prediction - human rating| >= 1.0 on the 1-5 scale. Responses are checked in
order of rising confidence (ties broken at random). Intervals: 95% cluster bootstrap,
2,000 draws.

Inputs (parent repo, read only): as make_perlang_training_data.py.

Run: uv run --project ~/workprojects/ocs/ocsai-py python figures/make_confidence_triage.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from make_perlang_training_data import load

OUT_PNG = Path.home() / "workspace/Obsidian Vault/Projects/ocs/ocsai2-figures/confidence_triage.png"
OUT_CSV = Path(__file__).resolve().parent / "confidence_triage_results.csv"
BIG = 1.0
B = 2000
rng = np.random.default_rng(20261214)
BLUE = "#2370cd"
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
MARKS = [0.05, 0.10, 0.20, 0.30, 0.50]


def caught(conf, big, fracs, tiebreak):
    order = np.lexsort((tiebreak, conf))
    cum = np.cumsum(big[order]) / big.sum()
    k = np.maximum(np.round(np.asarray(fracs) * len(conf)).astype(int), 1)
    return cum[k - 1]


def main():
    e, _ = load()
    e["err"] = (e.weighted_prediction - e.cluster_target).abs()
    e["err_orig"] = (e.weighted_prediction - e.original_target).abs()
    conf = e.confidence.values
    tb = rng.random(len(e))
    big = (e.err >= BIG).values
    print(f"large errors (>= {BIG}): {big.sum()} of {len(e)} ({big.mean():.1%})")
    grid = np.linspace(0, 1, 201)[1:]
    curve = caught(conf, big, grid, tb)

    # cluster bootstrap for the marked points
    cid, inv = np.unique(e.final_cluster.values, return_inverse=True)
    members = pd.Series(np.arange(len(e))).groupby(inv).apply(np.array).values
    draws = []
    for _ in range(B):
        idx = np.concatenate(members[rng.integers(0, len(cid), len(cid))])
        draws.append(caught(conf[idx], big[idx], MARKS, tb[idx]))
    draws = np.array(draws)
    rows = []
    for j, f in enumerate(MARKS):
        v = caught(conf, big, [f], tb)[0]
        v_o = caught(conf, (e.err_orig >= BIG).values, [f], tb)[0]
        lo, hi = np.percentile(draws[:, j], [2.5, 97.5])
        rows.append(dict(checked=f, caught=v, lo=lo, hi=hi, ratio_to_random=v / f, caught_original_targets=v_o))
        print(f"check {f:.0%}: catch {v:.1%} [{lo:.1%}, {hi:.1%}] ({v / f:.1f}x random); "
              f"original targets {v_o:.1%}")
    # also: share of large errors among the checked responses at 10%
    k = int(0.1 * len(e))
    order = np.lexsort((tb, conf))
    print(f"error rate in least confident 10%: {big[order[:k]].mean():.1%} vs {big.mean():.1%} overall")
    for t in [0.5, 0.75, 1.5]:
        print(f"  threshold {t}: 10% checked catches {caught(conf, (e.err >= t).values, [0.1], tb)[0]:.1%}")
    pd.DataFrame(rows).round(4).to_csv(OUT_CSV, index=False)
    make_figure(grid, curve, rows, big)


def make_figure(grid, curve, rows, big):
    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 9.5})
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=(0, (3, 2)), zorder=1)
    ax.text(0.62, 0.55, "random order", rotation=0, fontsize=8, color=INK2, ha="left", va="center")
    ax.plot(np.r_[0, grid], np.r_[0, curve], color=BLUE, lw=2, zorder=2, solid_capstyle="round")
    ax.text(0.36, 0.60, "least confident\nfirst", fontsize=8, color=INK, ha="right", va="center")
    r10 = [r for r in rows if r["checked"] == 0.10][0]
    ax.plot([r10["checked"]] * 2, [r10["lo"], r10["hi"]], color=BLUE, lw=1, alpha=0.6, zorder=3)
    ax.scatter([r10["checked"]], [r10["caught"]], s=34, color=BLUE, edgecolor="white", linewidth=1.2, zorder=4)
    ax.annotate(f"check 10%, catch {r10['caught']:.0%}\nof large errors", (r10["checked"], r10["caught"]),
                xytext=(0.16, 0.10), textcoords="data", fontsize=8, color=INK, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
    r50 = [r for r in rows if r["checked"] == 0.50][0]
    ax.scatter([0.5], [r50["caught"]], s=26, color=BLUE, edgecolor="white", linewidth=1.1, zorder=4)
    ax.text(0.53, r50["caught"] - 0.035, f"50% catches {r50['caught']:.0%}", fontsize=8, color=INK, ha="left",
            va="top")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ticks = [0, .2, .4, .6, .8, 1]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([f"{t:.0%}" for t in ticks])
    ax.set_yticklabels([f"{t:.0%}" for t in ticks])
    ax.set_xlabel("Responses hand-checked, least confident first", color=INK2, fontsize=9)
    ax.set_ylabel(f"Large errors caught (|error| ≥ {BIG:.0f} point;\n{big.sum()} of {len(big):,} responses)",
                  color=INK2, fontsize=9)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb")
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
