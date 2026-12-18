"""Bar chart: per-language correlation with human raters across Ocsai model generations.

Pulls numbers verbatim from the paper's Tables in Study 1 (Ocsai 1 / 1.5 / 1.6) and
Study 2 (Ocsai 2 mini, weighted@5). Comparison is approximate because Ocsai 1/1.5/1.6
were evaluated on a row-level test split (intersection of 1 and 1.5 splits) while
Ocsai 2 was evaluated on the cluster-level test split — see paper for the caveat.
"""

import matplotlib.pyplot as plt
import numpy as np

LANG_ORDER = ["English", "German", "French", "Dutch", "Polish", "Russian",
              "Italian", "Chinese", "Hebrew", "Spanish", "Arabic"]

# From Study 1 Table 2 (Ocsai 1.5 test set minus Ocsai 1 training responses; English n = 1,405)
ocsai_1   = [.601, .573, .561, .538, .487, .443, .495, .387, .308, .631, .226]
ocsai_15  = [.699, .754, .722, .726, .672, .614, .602, .543, .463, .603, .273]
ocsai_16  = [.731, .814, .779, .797, .735, .723, .683, .654, .764, .771, .450]

# From Study 2 Cross-Lingual Performance table (cluster test set, GPT-4.1-mini W@5)
ocsai_2   = [.852, .850, .806, .825, .750, .744, .710, .747, .701, .640, .359]

# Reorder Spanish (was 5th in Table 1, 10th in Cross-Lingual table); use canonical order above.
# Already aligned above.

x = np.arange(len(LANG_ORDER))
width = 0.20

fig, ax = plt.subplots(figsize=(11, 5.2))
b1 = ax.bar(x - 1.5*width, ocsai_1,  width, label="Ocsai 1 (davinci-002)",        color="#cccccc")
b2 = ax.bar(x - 0.5*width, ocsai_15, width, label="Ocsai 1.5 (GPT-3.5-turbo)",    color="#9ec5e8")
b3 = ax.bar(x + 0.5*width, ocsai_16, width, label="Ocsai 1.6 (GPT-4o-mini)",      color="#4a90c2")
b4 = ax.bar(x + 1.5*width, ocsai_2,  width, label="Ocsai 2 (GPT-4.1-mini, W@5)",  color="#1f4e79")

ax.set_ylabel("Pearson r with human raters")
ax.set_xlabel("Language (Alternate Uses Task)")
ax.set_title("Per-language scoring accuracy across Ocsai model generations")
ax.set_xticks(x)
ax.set_xticklabels(LANG_ORDER, rotation=30, ha="right")
ax.set_ylim(0, 1.0)
ax.axhline(0.7, color="black", linewidth=0.5, linestyle=":", alpha=0.5)
ax.legend(loc="lower left", framealpha=0.95)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
from pathlib import Path
out = Path(__file__).resolve().parent / "perlang_progression.png"
plt.savefig(out, dpi=180, bbox_inches="tight")
print(f"wrote {out}")
