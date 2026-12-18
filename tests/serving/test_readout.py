"""The engine readout (`ocsai.serving.readout`) gives the same 41-candidate scores as the eval's
`open_sft.score_examples`, given an engine that returns vLLM-shaped log-probabilities. The fake
engine here computes them with the tiny Gemma 3 from conftest, so this checks the request
building, the position bookkeeping and the assembly, not vLLM itself."""

from types import SimpleNamespace

import pytest


def _messages(n):
    return [[{"role": "system", "content": "You are a creativity judge."},
             {"role": "user", "content": f"TASK: uses\nPROMPT: brick\nRESPONSE: `idea {'very ' * i}{i}`"}]
            for i in range(n)]


def fake_engine(model):
    import torch

    def run(reqs):
        outs = []
        for r in reqs:
            ids = torch.tensor([r.token_ids])
            with torch.no_grad():
                lp = torch.log_softmax(model(input_ids=ids).logits.float()[0], -1)
            pl = [None] + [{r.token_ids[t]: SimpleNamespace(logprob=float(lp[t - 1, r.token_ids[t]]))}
                           for t in range(1, len(r.token_ids))]
            nxt = {t: float(lp[-1, t]) for t in r.next_token_ids}
            outs.append(SimpleNamespace(prompt_logprobs=pl, outputs=[SimpleNamespace(logprobs=[nxt])]))
        return outs
    return run


def test_engine_readout_matches_score_examples(tok, tiny):
    from ocsai.serving.readout import Readout, render_prompts
    from ocsai.train.open_sft import score_examples
    msgs = _messages(3)
    ref = score_examples(tiny, tok, "cpu", msgs, readout="per_candidate")
    got = Readout(tok).score(fake_engine(tiny), render_prompts(tok, msgs))
    assert [g["readout"] for g in got] == ["factored"] * 3
    for col in ("weighted5", "weighted", "confidence", "top5_mass", "candidate_mass"):
        assert [g[col] for g in got] == pytest.approx(ref[col].tolist(), abs=1e-4)
    assert [g["top"] for g in got] == ref["top"].tolist()
    for g in got:  # the five that weighted@5 averages, most likely first
        cands = [float(c) for c, _ in g["top5"]]
        lps = [lp for _, lp in g["top5"]]
        assert lps == sorted(lps, reverse=True) and cands[0] == g["top"]
        import math
        p = [math.exp(x) for x in lps]
        assert sum(pi * c for pi, c in zip(p, cands)) / sum(p) == pytest.approx(g["weighted5"], abs=1e-9)
        assert sum(p) == pytest.approx(g["top5_mass"], rel=1e-9)


def test_engine_readout_per_candidate_fallback(tok, tiny):
    from ocsai.serving.readout import Readout, render_prompts
    from ocsai.train.open_sft import score_examples
    msgs = _messages(2)
    ref = score_examples(tiny, tok, "cpu", msgs, readout="per_candidate")
    ro = Readout(tok)
    ro.dot = None  # force the per-candidate path
    got = ro.score(fake_engine(tiny), render_prompts(tok, msgs))
    assert [g["readout"] for g in got] == ["per_candidate"] * 2
    assert [g["weighted5"] for g in got] == pytest.approx(ref["weighted5"].tolist(), abs=1e-4)


def test_factored_requests_are_prompt_plus_digit_dot(tok):
    from ocsai.serving.readout import Readout, render_prompts
    ro = Readout(tok)
    prompts = render_prompts(tok, _messages(1))
    plan = ro.plan(prompts)[0]
    p_ids = tok(prompts[0], add_special_tokens=False)["input_ids"]
    assert plan["factored"] and len(plan["requests"]) == 5
    for d, r in enumerate(plan["requests"], start=1):
        assert r.token_ids == p_ids + [ro.digits[d], ro.dot]
        assert r.score_from == len(p_ids) and r.next_token_ids == ro.digits
