"""Client for an open Ocsai 2 scoring server: the Modal app (`scripts/serving/ocsai2_vllm_modal.py`)
or the plain vLLM server (`scripts/serving/ocsai2_vllm_server.py`). Both speak the interface in
`ocsai/serving/http_app.py`.

Configuration, from arguments or environment variables:

- `OCSAI2_OPEN_URL`: the scorer's base URL (the routes `/score` and `/ping` hang off it). On
  Modal: `https://<workspace>--<app>-scorer-web.modal.run`.
- `OCSAI2_OPEN_CONTROL_URL` (Modal only, optional): the control endpoint, for `status()` and
  `wake()`: `https://<workspace>--<app>-control.modal.run`.
- `OCSAI2_OPEN_KEY` and `OCSAI2_OPEN_SECRET`: a Modal proxy-auth token (sent as the
  `Modal-Key` / `Modal-Secret` headers).
- `OCSAI2_OPEN_TOKEN`: a bearer token instead, for the plain vLLM server (`OCSAI2_SERVER_TOKEN`
  there).
- `OCSAI2_OPEN_VARIANT` (optional): the model label the server must report. A mismatch is an
  error, so scores from different models are never mixed (OCS caches by this label).

A server scaled to zero takes 1.5-2 minutes to start. By default the client waits through that
(up to `cold_start_timeout`, 210 s), reports the state "starting" (`on_state` callback and a
log line) and then scores. With `fail_fast=True` it raises `ModelStarting` (with an ETA)
instead, for a caller that would rather answer "try again in N seconds".

Rows go out in batches (`batch_size`, default 64) one request at a time: a server container
handles one request at a time, so parallel requests would start a second GPU.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Callable, Iterable

import httpx

ENV_URL = "OCSAI2_OPEN_URL"
ENV_CONTROL_URL = "OCSAI2_OPEN_CONTROL_URL"
ENV_KEY = "OCSAI2_OPEN_KEY"
ENV_SECRET = "OCSAI2_OPEN_SECRET"
ENV_TOKEN = "OCSAI2_OPEN_TOKEN"
ENV_VARIANT = "OCSAI2_OPEN_VARIANT"

STARTING_MESSAGE = ("The Ocsai 2 model is powering up (a cold start usually takes 1.5-2 minutes). "
                    "Scoring will start as soon as it is ready.")


class OpenServerError(RuntimeError):
    """The server answered with an error that a retry will not fix, or never answered."""


class ModelStarting(OpenServerError):
    """The model is not loaded yet. `eta_seconds` is the expected wait (None if unknown)."""

    def __init__(self, message: str = STARTING_MESSAGE, eta_seconds: int | None = None,
                 state: str = "warming"):
        super().__init__(message)
        self.eta_seconds = eta_seconds
        self.state = state


def candidate_token(c: float | str) -> str:
    """A candidate score ("4.3" or 4.3) as the GPT-4.1 Ocsai 2 models' token ("43")."""
    return str(int(round(float(c) * 10)))


def to_standard_response(score: dict, logprobs: bool) -> dict:
    """One server score as the `StandardAIResponse` an OpenAI Ocsai 2 call gives, so OCS and
    `Ocsai2_Prompter` read it the same way: the content is the top candidate's token ("43");
    with `logprobs`, the top-5 candidates as (token, log-probability) pairs, most likely first.
    `Ocsai2_Prompter.probability_scores` then gives weighted@5 (= the server's `weighted5`), the
    top-5 mass as its confidence, top-1 and its probability, as for the GPT models' top-5 tokens."""
    out = {"content": candidate_token(score["top"]), "logprobs": None, "usage": None}
    if logprobs:
        if not score.get("top5"):
            raise OpenServerError("The server did not return `top5`; update it (ocsai-py >= the "
                                  "open-serving release) to use weighted scoring.")
        out["logprobs"] = [(candidate_token(c), float(lp)) for c, lp in score["top5"]]
    return out


class OpenOcsai2Client:
    def __init__(self, url: str | None = None, control_url: str | None = None,
                 modal_key: str | None = None, modal_secret: str | None = None,
                 token: str | None = None, expected_variant: str | None = None,
                 batch_size: int = 64, cold_start_timeout: float = 210.0,
                 request_timeout: float = 180.0, starting_notice_after: float = 8.0,
                 retries: int = 3, backoff: float = 2.0,
                 on_state: Callable[[str, str], None] | None = None,
                 http: httpx.Client | None = None, logger: logging.Logger | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        env = os.environ
        self.url = (url or env.get(ENV_URL) or "").rstrip("/")
        if not self.url:
            raise OpenServerError(f"No server URL: pass `url` or set {ENV_URL}.")
        self.control_url = (control_url or env.get(ENV_CONTROL_URL) or "").rstrip("/") or None
        self._key = modal_key or env.get(ENV_KEY)
        self._secret = modal_secret or env.get(ENV_SECRET)
        self._token = token or env.get(ENV_TOKEN)
        self.expected_variant = expected_variant or env.get(ENV_VARIANT) or None
        self.batch_size = max(1, int(batch_size))
        self.cold_start_timeout = cold_start_timeout
        self.request_timeout = request_timeout
        self.starting_notice_after = starting_notice_after
        self.retries = retries
        self.backoff = backoff
        self.on_state = on_state
        self.http = http or httpx.Client(follow_redirects=True)
        self.logger = logger or logging.getLogger(__name__)
        self.sleep, self.clock = sleep, clock
        self.state = "unknown"  # unknown | starting | ready
        self.variant: str | None = None

    # ------------------------------------------------------------------ plumbing
    def __repr__(self):  # never show credentials
        return f"OpenOcsai2Client(url={self.url!r}, state={self.state!r}, variant={self.variant!r})"

    def headers(self) -> dict:
        h = {"Accept": "application/json"}
        if self._key and self._secret:
            h["Modal-Key"], h["Modal-Secret"] = self._key, self._secret
        if self._token:
            h["Authorization"] = f"Bearer {self._token}"
        return h

    def _set_state(self, state: str, message: str = ""):
        if state != self.state:
            self.state = state
            if state == "starting":
                self.logger.warning(message or STARTING_MESSAGE)
            if self.on_state:
                self.on_state(state, message)

    def _check_variant(self, body: dict):
        got = body.get("variant")
        if got:
            self.variant = got
        if self.expected_variant and got and got != self.expected_variant:
            raise OpenServerError(f"The server serves {got!r}, not the expected {self.expected_variant!r}; "
                                  "refusing to mix scores from different models.")

    @staticmethod
    def _retry_after(resp: httpx.Response) -> float | None:
        try:
            return float(resp.headers.get("retry-after", ""))
        except ValueError:
            return None

    # ------------------------------------------------------------------ calls
    def ping(self, timeout: float = 10.0) -> dict:
        r = self.http.get(f"{self.url}/ping", headers=self.headers(), timeout=timeout)
        if r.status_code in (401, 403):
            raise OpenServerError(f"Not authorized by the server ({r.status_code}); check {ENV_KEY} / "
                                  f"{ENV_SECRET} or {ENV_TOKEN}.")
        r.raise_for_status()
        body = r.json()
        self._check_variant(body)
        self._set_state("ready")
        return body

    def wait_until_ready(self, timeout: float | None = None) -> dict:
        """Block through a cold start. The first ping is short; if it does not come back, the
        state becomes "starting" and the client keeps pinging until `timeout` (default
        `cold_start_timeout`) has passed."""
        timeout = self.cold_start_timeout if timeout is None else timeout
        deadline = self.clock() + timeout
        first, last_err = True, None
        while True:
            remaining = deadline - self.clock()
            if remaining <= 0:
                raise OpenServerError(f"The Ocsai 2 server did not become ready within {timeout:.0f} s"
                                      + (f" ({last_err})" if last_err else "") + ".")
            try:
                return self.ping(timeout=min(self.starting_notice_after, remaining) if first
                                 else max(1.0, remaining))
            except OpenServerError:
                raise
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as e:
                last_err = type(e).__name__
                self._set_state("starting")
                first = False
                if not isinstance(e, httpx.TimeoutException):
                    self.sleep(min(5.0, max(0.0, deadline - self.clock())))

    def status(self) -> dict:
        """cold / warming / ready from the control endpoint (Modal; never starts a GPU). Without
        a control URL: what this client last saw."""
        if not self.control_url:
            return {"state": {"ready": "ready", "starting": "warming"}.get(self.state, "unknown"),
                    "eta_seconds": None}
        r = self.http.get(f"{self.control_url}/status", headers=self.headers(), timeout=15)
        r.raise_for_status()
        return r.json()

    def wake(self, minutes: float = 0) -> dict:
        """Start the model (minutes=0: normal idle window) or keep it warm for `minutes` (Modal)."""
        if not self.control_url:
            raise OpenServerError(f"wake() needs the control URL ({ENV_CONTROL_URL}).")
        r = self.http.post(f"{self.control_url}/wake", json={"minutes": minutes}, headers=self.headers(),
                           timeout=30)
        r.raise_for_status()
        return r.json()

    def _post_batch(self, rows: list[dict], all_candidates: bool = False) -> list[dict]:
        attempt = 0
        payload = {"rows": rows, **({"all_candidates": True} if all_candidates else {})}
        while True:
            attempt += 1
            wait = self.backoff * 2 ** (attempt - 1)
            try:
                r = self.http.post(f"{self.url}/score", json=payload, headers=self.headers(),
                                   timeout=httpx.Timeout(self.request_timeout, connect=15.0))
            except (httpx.TimeoutException, httpx.TransportError) as e:
                err = f"{type(e).__name__}"
            else:
                if r.status_code == 200:
                    body = r.json()
                    self._check_variant(body)
                    scores = body.get("scores")
                    if not isinstance(scores, list) or len(scores) != len(rows):
                        raise OpenServerError("The server returned the wrong number of scores.")
                    if all_candidates and any(not sc.get("candidates") for sc in scores):
                        raise OpenServerError("The server did not return `candidates`; update it to "
                                              "get all 41 candidate log-probabilities.")
                    self._set_state("ready")
                    return scores
                if r.status_code in (401, 403):
                    raise OpenServerError(f"Not authorized by the server ({r.status_code}).")
                if r.status_code not in (429, 500, 502, 503, 504):
                    try:
                        detail = r.json().get("detail")
                    except Exception:  # noqa: BLE001
                        detail = r.text[:200]
                    raise OpenServerError(f"The server rejected the request ({r.status_code}): {detail}")
                err = f"HTTP {r.status_code}"
                wait = self._retry_after(r) or wait
            if attempt > self.retries:
                raise OpenServerError(f"Scoring failed after {attempt} attempts ({err}).")
            self.logger.warning(f"Ocsai 2 server: {err}; retrying in {wait:.0f} s "
                                f"({attempt}/{self.retries})")
            self.sleep(wait)

    def score_rows(self, rows: Iterable[dict], fail_fast: bool = False,
                   all_candidates: bool = False) -> list[dict]:
        """Score `{"system", "user"}` rows (what `Ocsai2_Prompter` builds), in order. Each score
        has `score_5` / `confidence_5` (weighted@5 and its confidence, defined as for the GPT
        models' logprob scoring), `top` / `top_confidence`, `top5` and the paper eval's columns
        (`ocsai.serving.readout.score_row`). With `all_candidates`, also `candidates`: all 41
        `["1.0", log-probability]` ... `["5.0", ...]`."""
        rows = list(rows)
        if not rows:
            return []
        if self.state != "ready":
            if fail_fast:
                self.ensure_ready_or_raise()
            else:
                self.wait_until_ready()
        out: list[dict] = []
        for b in range(0, len(rows), self.batch_size):
            out.extend(self._post_batch(rows[b:b + self.batch_size], all_candidates))
        return out

    def ensure_ready_or_raise(self):
        """A quick check; if the model is not up, start it (wake) and raise `ModelStarting`."""
        try:
            self.ping(timeout=self.starting_notice_after)
            return
        except OpenServerError:
            raise
        except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError):
            pass
        eta = None
        if self.control_url:
            try:
                eta = self.wake(0).get("eta_seconds")
            except httpx.HTTPError:
                pass
        self._set_state("starting")
        raise ModelStarting(eta_seconds=eta)
