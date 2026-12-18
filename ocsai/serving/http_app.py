"""The HTTP interface of an open Ocsai 2 scoring server, shared by the Modal app
(`scripts/serving/ocsai2_vllm_modal.py`) and the plain vLLM server for your own GPU
(`scripts/serving/ocsai2_vllm_server.py`). The client is `ocsai.llm_interface.open_ocsai2`.

Routes (version 1 of the contract):

- `POST /score` with `{"rows": [{"system": ..., "user": ...}, ...]}` (what `Ocsai2_Prompter`
  builds) or `{"messages": [[{"role", "content"}, ...], ...]}`, and optionally
  `"all_candidates": true`. Returns `{"scores": [...], "variant": ..., "seconds": ...}`, one
  score per row in order. Each score has (see `ocsai.serving.readout.score_row`):
  - `score_5` / `confidence_5`: weighted@5 and the summed absolute probability of the five
    candidates it averages, defined as in ocsai-py's GPT logprob scoring (also `weighted5`,
    `top5_mass`);
  - `top` / `top_confidence`: top-1 and its absolute probability;
  - `top5`: the five most likely candidates as `["4.3", log-probability]`, most likely first;
  - `weighted`, `confidence` (top-1 probability normalised over the 41), `candidate_mass`,
    `readout`;
  - with `all_candidates`: `candidates`, all 41 as `["1.0", log-probability]` ... `["5.0", ...]`.
- `GET /ping`: cheap; `{"ok": true, "variant": ...}` once the model is loaded.

Authentication is the host's job (Modal proxy auth), or a bearer token here (`token`). This
module imports FastAPI but not vLLM.
"""

# No `from __future__ import annotations` here: FastAPI reads the route functions' annotations
# (`Request`) at run time, and they are imported inside build_app.
import hmac
import threading
from typing import Callable, Optional

API_VERSION = 1
MAX_ROWS_PER_REQUEST = 2000


def rows_to_messages(body: dict) -> "list[list[dict]]":
    """The chat rows of a /score body; raises ValueError on a malformed one."""
    if not isinstance(body, dict):
        raise ValueError("The body must be a JSON object.")
    if body.get("messages") is not None:
        msgs = body["messages"]
        if not isinstance(msgs, list) or not all(isinstance(m, list) and m for m in msgs):
            raise ValueError("`messages` must be a list of non-empty chat message lists.")
    elif body.get("rows") is not None:
        rows = body["rows"]
        if not isinstance(rows, list):
            raise ValueError("`rows` must be a list.")
        msgs = []
        for i, r in enumerate(rows):
            if not isinstance(r, dict) or not isinstance(r.get("user"), str):
                raise ValueError(f"Row {i} needs a string `user` (and optionally `system`).")
            m = [{"role": "user", "content": r["user"]}]
            if r.get("system"):
                m.insert(0, {"role": "system", "content": r["system"]})
            msgs.append(m)
    else:
        raise ValueError("Send `rows` or `messages`.")
    if len(msgs) > MAX_ROWS_PER_REQUEST:
        raise ValueError(f"At most {MAX_ROWS_PER_REQUEST} rows per request; send smaller batches.")
    return msgs


def build_app(score: Callable, ping: Callable,
              token: Optional[str] = None, title: str = "Ocsai 2 open scorer"):
    """A FastAPI app over `score(messages_list) -> {"scores": [...], ...}` and `ping() -> dict`.
    With `token`, every route needs `Authorization: Bearer <token>`."""
    from fastapi import Depends, FastAPI, HTTPException, Request
    from starlette.concurrency import run_in_threadpool

    lock = threading.Lock()  # one batch at a time: vLLM's offline engine is not thread-safe

    def locked_score(msgs):
        with lock:
            return score(msgs)

    def check_auth(request: Request):
        if not token:
            return
        got = request.headers.get("authorization", "")
        if not hmac.compare_digest(got.encode(), f"Bearer {token}".encode()):
            raise HTTPException(status_code=401, detail="Missing or wrong bearer token.")

    app = FastAPI(title=title, docs_url=None, redoc_url=None, openapi_url=None)

    @app.post("/score", dependencies=[Depends(check_auth)])
    async def score_route(request: Request):
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="The body must be JSON.")
        try:
            msgs = rows_to_messages(body)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        if not msgs:
            return {"scores": [], "api_version": API_VERSION}
        out = await run_in_threadpool(locked_score, msgs)
        if not body.get("all_candidates"):  # 41 pairs per row: only when asked for
            out = {**out, "scores": [{k: v for k, v in sc.items() if k != "candidates"}
                                     for sc in out.get("scores", [])]}
        return {**out, "api_version": API_VERSION}

    @app.get("/ping", dependencies=[Depends(check_auth)])
    def ping_route():
        return {**ping(), "api_version": API_VERSION}

    return app
