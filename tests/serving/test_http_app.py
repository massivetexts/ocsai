"""The shared HTTP app of the open Ocsai 2 servers (`ocsai.serving.http_app`)."""

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from ocsai.serving.http_app import MAX_ROWS_PER_REQUEST, build_app, rows_to_messages  # noqa: E402


def _fake_score(msgs):
    return {"scores": [{"weighted5": 3.0, "top": 3.0, "n_msgs": len(m),
                        "user": m[-1]["content"]} for m in msgs], "variant": "v1"}


def _client(token=None):
    return TestClient(build_app(_fake_score, lambda: {"ok": True, "variant": "v1"}, token=token))


def test_rows_become_system_and_user_messages():
    msgs = rows_to_messages({"rows": [{"system": "S", "user": "U"}, {"user": "only"}]})
    assert msgs == [[{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
                    [{"role": "user", "content": "only"}]]


@pytest.mark.parametrize("body", [{}, {"rows": "x"}, {"rows": [{"system": "S"}]}, {"messages": [[]]}, []])
def test_bad_bodies_are_rejected(body):
    with pytest.raises(ValueError):
        rows_to_messages(body)


def test_score_and_ping_routes():
    c = _client()
    r = c.post("/score", json={"rows": [{"system": "S", "user": "a"}, {"system": "S", "user": "b"}]})
    assert r.status_code == 200
    body = r.json()
    assert [s["user"] for s in body["scores"]] == ["a", "b"] and body["api_version"] == 1
    assert c.get("/ping").json()["ok"] is True
    assert c.post("/score", json={"rows": []}).json()["scores"] == []
    assert c.post("/score", json={"nope": 1}).status_code == 400
    assert c.post("/score", content=b"not json", headers={"content-type": "application/json"}).status_code == 400


def test_too_many_rows():
    rows = [{"user": "x"}] * (MAX_ROWS_PER_REQUEST + 1)
    assert _client().post("/score", json={"rows": rows}).status_code == 400


def test_bearer_token_required_when_set():
    c = _client(token="s3cret")
    assert c.get("/ping").status_code == 401
    assert c.get("/ping", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert c.get("/ping", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert c.post("/score", json={"rows": [{"user": "x"}]}).status_code == 401
