"""Rescore the dual-target, cross-language spread and Appendix B numbers against corrected targets (2026-12-18).

Companion to silvia_fix_impact.py, which must run first (it builds /tmp/ocsai_silvia_mirror, a copy of the
data tree whose saved Ocsai 2 test files carry the corrected targets). Part 1 reruns mock_review_numbers
section B and encoder_comparison on the mirror; part 2 rescores Tables B1 and B2 (overall and per-language)
for every model whose test predictions are saved, old targets vs corrected targets.

Run: uv run --project ~/workprojects/ocs/ocsai-py python scripts/silvia_fix_impact_tables.py
Outputs: scripts/silvia_fix_impact_out/tables/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mock_review_numbers as mrn  # noqa: E402

mrn.REPO = Path("/tmp/ocsai_silvia_mirror")
mrn.OUT = HERE / "silvia_fix_impact_out" / "tables"
mrn.OUT.mkdir(exist_ok=True)
import encoder_comparison as ec  # noqa: E402

ec.OUT = mrn.OUT
RES_OLD = Path.home() / "workprojects/ocs/ocsai-py/data/results/backup-2026-12-18-pre-silvia-dedup"
RUNS = Path.home() / "workprojects/ocs/ocsai-local/.venv/ocsai2-runs"


def part1():
    e, _ = mrn.load()
    mrn.section_b(e)
    ec.main([f"pooled={RUNS}/20261213-2227/me5-small/test.csv",
             f"original={RUNS}/20261217-origtargets/me5-small/test.csv"])


def part2():
    # "old" = the eval files before the corrected targets were written in (backup made by
    # fix_silvia_results_targets.py); predictions are identical in both
    R = str(RES_OLD) + "/"
    M = "/tmp/ocsai_silvia_mirror/data/results/"
    f = "ocsai2_lg_41mini_dual_eval_weighted5.csv"
    o = pd.read_csv(R + f)
    n = pd.read_csv(M + f)
    assert (o.user_prompt == n.user_prompt).all()
    K = pd.DataFrame(
        dict(
            user_prompt=o.user_prompt,
            language=o.language,
            ct0=o.cluster_target,
            ct1=n.cluster_target,
            ot0=o.original_target,
            ot1=n.original_target))
    assert not K.user_prompt.duplicated().any()
    E = str(RUNS) + "/"
    models = {"GPT-4.1-mini": (R + "ocsai2_lg_41mini_dual_eval_weighted5.csv", "weighted_prediction"),
              "GPT-4.1-nano": (R + "ocsai2_lg_41nano_dual_eval_weighted5.csv", "weighted_prediction"),
              "Gemma 3 270M": (R + "ocsai2_lg_gemma270m_xdoty_dual_eval_weighted5.csv", "weighted_prediction"),
              "e5-small": (E + "20261213-2227/me5-small/test.csv", "predicted"),
              "MiniLM": (E + "20261213-2227/pmminilm-l12/test.csv", "predicted"),
              "mT5": (E + "20261213-2227/mt5-small/test.csv", "predicted"),
              "e5-small orig-trained": (E + "20261217-origtargets/me5-small/test.csv", "predicted")}
    order = ["eng", "chi", "ger", "ita", "dut", "pol", "fre", "rus", "heb", "ara", "spa"]
    for name, (p, c) in models.items():
        d = pd.read_csv(p)
        if len(d) == len(K) and (d.user_prompt.values == K.user_prompt.values).all():
            x = K.assign(pred=d[c].values)
        else:
            x = K.merge(d[["user_prompt", c]].drop_duplicates("user_prompt").rename(
                columns={c: "pred"}), on="user_prompt", how="left", validate="1:1")
        assert x.pred.notna().all(), name

        def stats(t):
            e = x.pred - x[t]
            return x.pred.corr(x[t]), np.sqrt((e**2).mean()), e.abs().mean()
        r0, rm0, ma0 = stats("ct0")
        r1, rm1, ma1 = stats("ct1")
        ro0 = x.pred.corr(x.ot0)
        ro1 = x.pred.corr(x.ot1)
        print(f"{name:22s} r {r0:.4f}->{r1:.4f}  rmse {rm0:.4f}->{rm1:.4f}  mae {ma0:.4f}->{ma1:.4f}  "
              f"r_orig {ro0:.4f}->{ro1:.4f}")
        ch = []
        for l in order:
            g = x[x.language == l]
            a, b = g.pred.corr(g.ct0), g.pred.corr(g.ct1)
            if round(a, 3) != round(b, 3):
                ch.append(f"{l} {a:.3f}->{b:.3f}")
        print("    per-language changes:", "; ".join(ch) or "none")


if __name__ == "__main__":
    part1()
    part2()
