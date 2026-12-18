"""Weighted scoring and confidence on the open Ocsai 2 server are the GPT models' logprob scoring:
`score_5` / `confidence_5` (the confidence papers' weighted top-5 score and its confidence) and
top-1 with its probability come out the same whether read from the server's fields or through
ocsai-py's GPT path (`Base_Prompter.probability_scores`, `progressive_weighted`). Also the
41-candidate option. No network, no OpenAI key, no GPU."""

import json
import math

import httpx
import numpy as np
import pandas as pd
import pytest

from ocsai.inference import Open_Ocsai2_Scorer
from ocsai.llm_interface.open_ocsai2 import OpenOcsai2Client, OpenServerError, to_standard_response
from ocsai.prompter import Ocsai2_Prompter
from ocsai.serving.readout import CAND_TEXT, score_row

# An uneven distribution over the 41 candidates "1.0" ... "5.0" with some mass outside them
# (the absolute candidate mass is below 1, as on the real model).
RNG = np.random.default_rng(7)
_P = RNG.dirichlet(np.full(41, 0.3)) * 0.93
LPS = [float(x) for x in np.log(_P)]
ROW = score_row(LPS)


def test_score_row_fields_follow_the_gpt_definitions():
    p = np.exp(LPS)
    top5 = np.argsort(-p)[:5]
    cand = np.array([float(c) for c in CAND_TEXT])
    assert ROW["score_5"] == ROW["weighted5"]
    assert ROW["score_5"] == pytest.approx((p[top5] * cand[top5]).sum() / p[top5].sum(), abs=1e-12)
    # confidence_5: the summed *absolute* probability of the five (GPT's weighted_confidence)
    assert ROW["confidence_5"] == pytest.approx(p[top5].sum(), abs=1e-12)
    assert ROW["confidence_5"] == ROW["top5_mass"]
    assert ROW["top_confidence"] == pytest.approx(p.max(), abs=1e-12)
    # the paper eval's `confidence` is normalised over the 41: a different, larger number
    assert ROW["confidence"] == pytest.approx(p.max() / p.sum(), abs=1e-12)
    assert ROW["confidence"] > ROW["top_confidence"]
    # all 41 candidates, in order, with their log-probabilities
    assert [c for c, _ in ROW["candidates"]] == CAND_TEXT and len(CAND_TEXT) == 41
    assert [lp for _, lp in ROW["candidates"]] == pytest.approx(LPS)


def test_gpt_logprob_path_reproduces_score_5_and_confidence_5():
    """What ocsai-py does with a GPT-4.1 Ocsai 2 response's top-5 logprobs, applied to the open
    server's top5, gives the server's score_5 / confidence_5 and top-1 / top_confidence."""
    probs = Ocsai2_Prompter().probability_scores(to_standard_response(ROW, True)["logprobs"])
    assert probs["n"] == 5
    assert probs["weighted"] == pytest.approx(ROW["score_5"], abs=1e-12)
    assert probs["weighted_confidence"] == pytest.approx(ROW["confidence_5"], abs=1e-12)
    assert probs["top"] == ROW["top"]
    assert probs["top_confidence"] == pytest.approx(ROW["top_confidence"], abs=1e-12)


class Server:
    """A fake server that answers every row with ROW, as the real one builds it."""

    def __init__(self, with_candidates=True):
        self.with_candidates, self.bodies = with_candidates, []

    def __call__(self, request: httpx.Request):
        if request.url.path == "/ping":
            return httpx.Response(200, json={"ok": True, "variant": "gemma4_12b/fp8"})
        body = json.loads(request.content)
        self.bodies.append(body)
        keep = self.with_candidates and body.get("all_candidates")
        sc = {k: v for k, v in ROW.items() if keep or k != "candidates"}
        return httpx.Response(200, json={"scores": [sc] * len(body["rows"]), "variant": "gemma4_12b/fp8"})


def _scorer(srv):
    client = OpenOcsai2Client(url="https://example.invalid", sleep=lambda s: None,
                              http=httpx.Client(transport=httpx.MockTransport(srv)))
    return Open_Ocsai2_Scorer(client=client, model_dict={"ocsai2-paper": "open:gemma4_12b/fp8"})


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    for k in ("OCSAI2_OPEN_URL", "OCSAI2_OPEN_VARIANT", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)


def test_progressive_weighted_gives_score_n_and_confidence_n_as_for_gpt():
    """The confidence papers' columns: score(..., top_probs=5, progressive_weighted=True)."""
    sc = _scorer(Server())
    out = sc.score("brick", "a doorstop", model="ocsai2-paper", top_probs=5, progressive_weighted=True)
    weighted = {s["n"]: s for s in out if s["type"] == "weighted"}
    top = [s for s in out if s["type"] == "top"][0]
    assert sorted(weighted) == [2, 3, 4, 5]
    assert weighted[5]["score"] == pytest.approx(ROW["score_5"], abs=1e-12)
    assert weighted[5]["confidence"] == pytest.approx(ROW["confidence_5"], abs=1e-12)
    p = sorted(np.exp(LPS), reverse=True)
    assert weighted[3]["confidence"] == pytest.approx(sum(p[:3]), abs=1e-12)
    assert top["score"] == ROW["top"]
    assert top["confidence"] == pytest.approx(ROW["top_confidence"], abs=1e-12)


def test_originality_df_reports_confidence_5():
    df = pd.DataFrame({"prompt": ["brick"] * 3, "response": ["a", "b", "c"], "type": ["uses"] * 3})
    out = _scorer(Server()).originality_df(df, model="ocsai2-paper", top_probs=5, score_name="originality",
                                           use_async=False, sleep_between_batches=0)
    assert out["originality"].tolist() == [round(ROW["score_5"], 2)] * 3
    assert out["confidence"].tolist() == [round(ROW["confidence_5"], 2)] * 3


def test_candidate_distribution_df_returns_all_41():
    srv = Server()
    df = pd.DataFrame({"prompt": ["brick", "brick"], "response": ["a doorstop", "ant opera"]}, index=[10, 11])
    out = _scorer(srv).candidate_distribution_df(df, model="ocsai2-paper")
    assert srv.bodies[-1]["all_candidates"] is True
    assert list(out.index) == [10, 11]
    lp_cols = [c for c in out.columns if c.startswith("lp_")]
    assert lp_cols == [f"lp_{c}" for c in CAND_TEXT]
    assert out.loc[10, lp_cols].tolist() == pytest.approx(LPS)
    assert out.loc[11, "score_5"] == pytest.approx(ROW["score_5"])
    assert out.loc[11, "confidence_5"] == pytest.approx(ROW["confidence_5"])


def test_client_asks_for_candidates_only_when_wanted_and_checks_them():
    srv = Server()
    client = _scorer(srv).open_client
    plain = client.score_rows([{"system": "S", "user": "u"}])
    assert "all_candidates" not in srv.bodies[-1] and "candidates" not in plain[0]
    full = client.score_rows([{"system": "S", "user": "u"}], all_candidates=True)
    assert len(full[0]["candidates"]) == 41
    old = _scorer(Server(with_candidates=False)).open_client
    with pytest.raises(OpenServerError, match="candidates"):
        old.score_rows([{"system": "S", "user": "u"}], all_candidates=True)


def test_http_app_sends_candidates_only_on_request():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from ocsai.serving.http_app import build_app

    app = build_app(lambda msgs: {"scores": [dict(ROW) for _ in msgs], "variant": "v"}, lambda: {"ok": True})
    c = TestClient(app)
    plain = c.post("/score", json={"rows": [{"user": "u"}]}).json()["scores"][0]
    assert "candidates" not in plain
    assert plain["score_5"] == pytest.approx(ROW["score_5"]) and plain["confidence_5"] == pytest.approx(ROW["confidence_5"])
    full = c.post("/score", json={"rows": [{"user": "u"}], "all_candidates": True}).json()["scores"][0]
    assert len(full["candidates"]) == 41 and math.isclose(full["candidates"][0][1], LPS[0])
