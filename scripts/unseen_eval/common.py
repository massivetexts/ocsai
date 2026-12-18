"""Shared paths and helpers for the unseen-task evaluation (item 52).

Downloads are untrusted data. They live under DATA_ROOT/external/unseen_eval/<source>/ and
are only ever parsed (CSV/XLSX/parquet), never executed.
"""
import os
import re
import unicodedata
from pathlib import Path

DATA_ROOT = Path(os.environ.get("OCSAI_DATA_ROOT", Path.home() / "workprojects/ocs/ocsai-py/data"))
EXT = DATA_ROOT / "external" / "unseen_eval"
PREP = EXT / "_prepared"
RESULTS = DATA_ROOT / "results" / "unseen_eval"

SYS_MSG = "You are a creativity judge, scoring tests of originality."

MODELS = {
    # paper name -> OpenAI id. Ocsai 1.5 (gpt-3.5) and Ocsai 1 (davinci-002) return 404 "deprecated"
    # as of 2026-12-17; Ocsai 1 is scored with the 2022 T5-base checkpoint instead (score_t5.py).
    "ocsai1.6": "ft:gpt-4o-mini-2024-07-18:peter-organisciak:ocsai15-lg-7-31:9rEaD9CY",
    "ocsai2": "ft:gpt-4.1-mini-2025-04-14:peter-organisciak:ocsai2-41m:DEmiasF0",
}


def fix_mojibake(s):
    if not isinstance(s, str):
        return s
    if "â€" in s or "Ã" in s:
        try:
            return s.encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return s.replace("â€™", "'").replace("â€œ", '"').replace("â€\x9d", '"')
    return s


def norm_text(s):
    """Normalisation for overlap checks: NFKC, lowercase, drop punctuation, collapse spaces."""
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()
