"""The open Ocsai 2 client (`ocsai.llm_interface.open_ocsai2`) and scorer
(`ocsai.inference.Open_Ocsai2_Scorer`) against a fake server (httpx.MockTransport): batching,
cold starts, retries, auth headers, env configuration, variant checks, and that OCS gets the
same columns as from the GPT models. No network, no OpenAI key."""

import math

import httpx
import pandas as pd
import pytest

from ocsai.inference import Open_Ocsai2_Scorer
from ocsai.llm_interface.open_ocsai2 import (ModelStarting, OpenOcsai2Client, OpenServerError,
                                             candidate_token, to_standard_response)
from ocsai.prompter import Ocsai2_Prompter

# A server score: top-5 candidates with log-probabilities (most likely first)
TOP5 = [["3.4", math.log(0.40)], ["3.5", math.log(0.20)], ["3.3", math.log(0.15)],
        ["3.6", math.log(0.10)], ["3.0", math.log(0.05)]]
W5 = sum(math.exp(lp) * float(c) for c, lp in TOP5) / sum(math.exp(lp) for _, lp in TOP5)


def server_score(user=""):
    return {"weighted5": W5, "top": 3.4, "confidence": 0.41, "top5_mass": 0.90, "weighted": 3.41,
            "top5": TOP5, "readout": "factored", "user": user}


class FakeServer:
    """Scores every row; can be cold (first `cold_pings` pings time out) or fail some posts."""

    def __init__(self, variant="gemma4_12b/fp8", cold_pings=0, fail_posts=(), retry_after=None):
        self.variant, self.cold_pings = variant, cold_pings
        self.fail_posts, self.retry_after = list(fail_posts), retry_after
        self.posts, self.pings, self.headers = [], 0, []

    def __call__(self, request: httpx.Request):
        self.headers.append(dict(request.headers))
        if request.url.path == "/ping":
            self.pings += 1
            if self.pings <= self.cold_pings:
                raise httpx.ReadTimeout("cold", request=request)
            return httpx.Response(200, json={"ok": True, "variant": self.variant})
        if request.url.path == "/score":
            import json
            rows = json.loads(request.content)["rows"]
            self.posts.append(len(rows))
            if self.fail_posts:
                code = self.fail_posts.pop(0)
                if code == "timeout":
                    raise httpx.ReadTimeout("slow", request=request)
                h = {"Retry-After": str(self.retry_after)} if self.retry_after else {}
                return httpx.Response(code, json={"detail": "nope"}, headers=h)
            return httpx.Response(200, json={"scores": [server_score(r["user"]) for r in rows],
                                             "variant": self.variant})
        if request.url.path == "/wake":
            return httpx.Response(200, json={"state": "warming", "eta_seconds": 95})
        if request.url.path == "/status":
            return httpx.Response(200, json={"state": "cold", "eta_seconds": None})
        return httpx.Response(404)


def make_client(server, **kw):
    sleeps = []
    kw.setdefault("url", "https://example.invalid")
    c = OpenOcsai2Client(http=httpx.Client(transport=httpx.MockTransport(server)),
                         sleep=sleeps.append, **kw)
    c.sleeps = sleeps
    return c


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    for k in ("OCSAI2_OPEN_URL", "OCSAI2_OPEN_CONTROL_URL", "OCSAI2_OPEN_KEY", "OCSAI2_OPEN_SECRET",
              "OCSAI2_OPEN_TOKEN", "OCSAI2_OPEN_VARIANT", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)


ROWS = [{"system": "S", "user": f"r{i}"} for i in range(10)]


# ------------------------------------------------------------------ client
def test_batches_are_sequential_and_ordered():
    srv = FakeServer()
    c = make_client(srv, batch_size=4)
    out = c.score_rows(ROWS)
    assert srv.posts == [4, 4, 2]
    assert [o["user"] for o in out] == [r["user"] for r in ROWS]
    assert c.state == "ready"


def test_waits_through_a_cold_start_and_reports_starting():
    srv = FakeServer(cold_pings=3)
    states = []
    c = make_client(srv, on_state=lambda s, m: states.append(s))
    out = c.score_rows(ROWS[:2])
    assert len(out) == 2 and srv.pings == 4
    assert states == ["starting", "ready"]


def test_gives_up_after_the_cold_start_timeout():
    srv = FakeServer(cold_pings=10**6)
    t = [0.0]

    def clock():
        t[0] += 50
        return t[0]
    c = make_client(srv, clock=clock, cold_start_timeout=210)
    with pytest.raises(OpenServerError, match="did not become ready"):
        c.score_rows(ROWS[:1])


def test_fail_fast_raises_model_starting_with_eta():
    srv = FakeServer(cold_pings=1)
    c = make_client(srv, control_url="https://control.invalid")
    with pytest.raises(ModelStarting) as e:
        c.score_rows(ROWS[:1], fail_fast=True)
    assert e.value.eta_seconds == 95 and c.state == "starting"
    assert srv.posts == []


def test_retries_on_503_honouring_retry_after():
    srv = FakeServer(fail_posts=[503, "timeout"], retry_after=7)
    c = make_client(srv)
    out = c.score_rows(ROWS[:3])
    assert len(out) == 3 and srv.posts == [3, 3, 3]
    assert c.sleeps == [7.0, 4.0]  # Retry-After, then exponential backoff (2 * 2)


def test_gives_up_after_retries():
    srv = FakeServer(fail_posts=[500] * 10)
    c = make_client(srv, retries=2)
    with pytest.raises(OpenServerError, match="after 3 attempts"):
        c.score_rows(ROWS[:1])


def test_client_errors_are_not_retried():
    srv = FakeServer(fail_posts=[400])
    with pytest.raises(OpenServerError, match="rejected"):
        make_client(srv).score_rows(ROWS[:1])
    assert srv.posts == [1]


def test_env_configuration_and_auth_headers(monkeypatch):
    monkeypatch.setenv("OCSAI2_OPEN_URL", "https://from-env.invalid/")
    monkeypatch.setenv("OCSAI2_OPEN_KEY", "wk-test")
    monkeypatch.setenv("OCSAI2_OPEN_SECRET", "ws-test")
    srv = FakeServer()
    c = OpenOcsai2Client(http=httpx.Client(transport=httpx.MockTransport(srv)))
    assert c.url == "https://from-env.invalid"
    c.score_rows(ROWS[:1])
    assert srv.headers[-1]["modal-key"] == "wk-test" and srv.headers[-1]["modal-secret"] == "ws-test"
    assert "wk-test" not in repr(c) and "ws-test" not in repr(c)


def test_bearer_token(monkeypatch):
    monkeypatch.setenv("OCSAI2_OPEN_TOKEN", "tok")
    srv = FakeServer()
    make_client(srv).score_rows(ROWS[:1])
    assert srv.headers[-1]["authorization"] == "Bearer tok"


def test_no_url_is_an_error():
    with pytest.raises(OpenServerError, match="OCSAI2_OPEN_URL"):
        OpenOcsai2Client()


def test_variant_mismatch_is_refused():
    srv = FakeServer(variant="gemma4_12b_all/fp8")
    with pytest.raises(OpenServerError, match="refusing to mix"):
        make_client(srv, expected_variant="gemma4_12b/fp8").score_rows(ROWS[:1])


def test_wake_and_status_use_the_control_url():
    srv = FakeServer()
    c = make_client(srv, control_url="https://control.invalid")
    assert c.wake(15)["state"] == "warming"
    assert c.status()["state"] == "cold"
    assert make_client(srv).status()["state"] == "unknown"


# ------------------------------------------------------------------ mapping onto Ocsai 2's scale
def test_candidate_tokens():
    assert [candidate_token(x) for x in ("1.0", "3.4", 4.3, "5.0")] == ["10", "34", "43", "50"]


def test_standard_response_reproduces_weighted5_through_the_prompter():
    std = to_standard_response(server_score(), logprobs=True)
    assert std["content"] == "34" and std["logprobs"][0] == ("34", TOP5[0][1])
    probs = Ocsai2_Prompter().probability_scores(std["logprobs"])
    assert probs["weighted"] == pytest.approx(W5, abs=1e-12)
    assert probs["weighted_confidence"] == pytest.approx(0.90, abs=1e-12)
    assert probs["top"] == 3.4 and probs["top_confidence"] == pytest.approx(0.40)
    assert to_standard_response(server_score(), logprobs=False)["logprobs"] is None


def test_weighted_needs_top5():
    s = server_score()
    del s["top5"]
    with pytest.raises(OpenServerError, match="top5"):
        to_standard_response(s, logprobs=True)


# ------------------------------------------------------------------ scorer (the OCS path)
def _df(n=5):
    return pd.DataFrame({"prompt": ["brick"] * n, "response": [f"idea {i}" for i in range(n)],
                         "type": ["uses"] * n, "language": ["eng"] * n})


def make_scorer(srv, **kw):
    client = make_client(srv)
    return Open_Ocsai2_Scorer(client=client, model_dict={"ocsai2": "open:gemma4_12b/fp8"}, **kw)


@pytest.mark.parametrize("use_async", [False, True])
def test_scorer_weighted_matches_gpt_semantics(use_async):
    srv = FakeServer()
    sc = make_scorer(srv)  # constructs without an OpenAI key
    out = sc.originality_df(_df(), model="ocsai2", score_name="originality", top_probs=5, batch_size=10, use_async=use_async,
                            sleep_between_batches=0)
    assert out["originality"].tolist() == [round(W5, 2)] * 5
    assert out["confidence"].tolist() == [0.9] * 5
    assert set(out["method"]) == {"weighted"}
    assert srv.posts == [5]  # one batched request, not one per row


def test_scorer_top1_has_no_confidence():
    out = make_scorer(FakeServer()).originality_df(_df(2), model="ocsai2", score_name="originality", top_probs=0, use_async=False,
                                                   sleep_between_batches=0)
    assert out["originality"].tolist() == [3.4, 3.4]
    assert out["confidence"].isna().all() and set(out["method"]) == {"top"}


def test_scorer_sends_the_ocsai2_prompts():
    srv = FakeServer()
    seen = []
    orig = srv.__call__

    def spy(request):
        if request.url.path == "/score":
            import json
            seen.extend(json.loads(request.content)["rows"])
        return orig(request)
    sc = Open_Ocsai2_Scorer(client=make_client(spy), model_dict={"ocsai2": "open:gemma4_12b/fp8"})
    sc.originality_df(_df(1), model="ocsai2", top_probs=5, use_async=False, sleep_between_batches=0)
    p = Ocsai2_Prompter()
    assert seen == [{"system": p.sys_msg_text,
                     "user": p.craft_prompt("brick", "idea 0", task_type="uses", language="eng")}]


def test_scorer_refuses_a_server_with_another_variant():
    sc = make_scorer(FakeServer(variant="something-else"))
    with pytest.raises(OpenServerError, match="refusing to mix"):
        sc.originality_df(_df(1), model="ocsai2", top_probs=5, use_async=False, sleep_between_batches=0)


def test_model_ids_must_be_open_ids():
    with pytest.raises(ValueError, match="open:"):
        Open_Ocsai2_Scorer(client=make_client(FakeServer()), model_dict={"ocsai2": "ft:gpt-4.1"})


def test_default_model_dict_from_env(monkeypatch):
    monkeypatch.setenv("OCSAI2_OPEN_VARIANT", "gemma4_12b_all/fp8")
    sc = Open_Ocsai2_Scorer(client=make_client(FakeServer()))
    assert sc._models == {"ocsai2-open": "open:gemma4_12b_all/fp8"}
