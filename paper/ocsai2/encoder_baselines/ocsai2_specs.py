"""Benchmark specs for Ocsai 2 local models (used by benchmark.py)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / ".venv/regression-models"
RUN = ROOT / ".venv/ocsai2-runs/20261213-2227"

SPECS = {
    "o2-me5-small": (M / "me5-small", RUN / "me5-small/best.pt", "enc", "ocsai2"),
    "o2-pmminilm-l12": (M / "pmminilm-l12", RUN / "pmminilm-l12/best.pt", "enc", "ocsai2"),
    "o2-mt5-small": (M / "mt5-small", RUN / "mt5-small/best.pt", "t5enc", "ocsai2"),
    "o2-xlmr-base": (M / "xlmr-base", RUN / "xlmr-base/best.pt", "enc", "ocsai2"),
    "o2-frozen-me5": (M / "me5-small", None, "frozen", "ocsai2"),
    # Public base weights: same architecture and size as the Modal fine-tune, whose weights are not local.
    "o2-gemma3-270m": ("google/gemma-3-270m-it", None, "causal", "ocsai2"),
    "o2-gemma3-270m-last": ("google/gemma-3-270m-it", None, "causal1", "ocsai2"),
}
