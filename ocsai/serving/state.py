"""Deploy settings, warm/cold status and the wake window of the open Ocsai 2 server on Modal
(`scripts/serving/ocsai2_vllm_modal.py`). Pure functions, no Modal import, so they are tested
locally (`tests/serving/test_state.py`).

How the state is kept: each Scorer container writes a heartbeat to a `modal.Dict` (key
`c:<container id>`: phase "loading" or "ready", and the time of its last call), and deletes it
when it stops. The control endpoint reads the Dict to answer /status without touching a GPU.

How a wake window ends: /wake stores `warm_until` in the Dict, then sets the Scorer's
`min_containers` to 1. A cron (`reconcile`, every few minutes) sets it back to 0 once
`warm_until` has passed, and also when no window is open at all, so every path returns to
scale-to-zero even if a call failed half way. A redeploy also resets it to 0.
"""

from __future__ import annotations

from typing import Mapping

STATES = ("cold", "warming", "ready")
MAX_WAKE_MINUTES = 180
LOADING_STALE_S = 900   # a "loading" heartbeat older than this is a container that died loading
REQUEST_STALE_S = 300   # a start requested this long ago with no container seen: assume it failed


def _int(env: Mapping[str, str], key: str, default: int) -> int:
    v = env.get(key, "")
    return int(v) if str(v).strip() else default


def deploy_settings(env: Mapping[str, str]) -> dict:
    """The deploy-time settings from environment variables (see the Modal script's docstring).
    Proxy auth is on unless `OCSAI_PROXY_AUTH` is exactly "0" (a test-only switch)."""
    model = env.get("OCSAI_MODEL", "").strip()
    variant = env.get("OCSAI_VARIANT", "").strip() or ("gemma4_12b/fp8" if not model else _label(model))
    snapshot_default = "0" if model else "1"
    return {
        "app": env.get("OCSAI_APP", "ocsai2-serve"),
        "variant": variant,
        "model": model,  # "" = the volume folder /store/<variant>; "/..." = a path; else a Hugging Face id
        "gpu": env.get("OCSAI_GPU", "L4"),
        "scaledown_s": _int(env, "OCSAI_SCALEDOWN_S", 300),
        "snapshot": env.get("OCSAI_SNAPSHOT", snapshot_default) == "1",
        "warm_cron": env.get("OCSAI_WARM_CRON", ""),
        "warm_tz": env.get("OCSAI_WARM_TZ", "America/Denver"),
        "max_containers": _int(env, "OCSAI_MAX_CONTAINERS", 2),
        "memory_mb": _int(env, "OCSAI_MEMORY_MB", 0),
        "proxy_auth": env.get("OCSAI_PROXY_AUTH", "1") != "0",
        "expected_cold_s": _int(env, "OCSAI_EXPECTED_COLD_S", 120),
        "max_wake_minutes": min(_int(env, "OCSAI_MAX_WAKE_MINUTES", MAX_WAKE_MINUTES), MAX_WAKE_MINUTES),
        "hf_secret": env.get("OCSAI_HF_SECRET", ""),
        "store_volume": env.get("OCSAI_STORE_VOLUME", "ocsai2-serving"),
        "cache_volume": env.get("OCSAI_CACHE_VOLUME", "ocsai2-serving-cache"),
        # the merge / quantize / reference tools need Peter's training volume; a self-hosted
        # deploy of a finished model (OCSAI_MODEL set) leaves them out
        "serve_only": env.get("OCSAI_SERVE_ONLY", "1" if model else "0") == "1",
    }


def _label(model: str) -> str:
    """A variant label for a model given by path or Hugging Face id."""
    return model.rstrip("/").split("/", 1)[-1] if not model.startswith("/") else model.rstrip("/").rsplit("/", 1)[-1]


def server_status(now: float, containers: list[dict], warm_until: float | None = None,
                  requested_at: float | None = None, scaledown_s: int = 300,
                  expected_cold_s: int = 120) -> dict:
    """cold / warming / ready, with an ETA in seconds (0 when ready, None when cold).

    - ready: a container has loaded the model and will still be up for a while: its last
      call is within the idle window (less a 15 s margin), or a wake window is open.
    - warming: a container is loading, or a start was requested in the last few minutes.
    - cold: neither. The next scoring call starts a container (about `expected_cold_s`)."""
    window_open = warm_until is not None and now < warm_until
    ready = [c for c in containers if c.get("phase") == "ready"
             and (window_open or now - float(c.get("last_active", 0)) < scaledown_s - 15)]
    if ready:
        return {"state": "ready", "eta_seconds": 0, "containers": len(ready)}
    loading = [float(c.get("since", now)) for c in containers
               if c.get("phase") == "loading" and now - float(c.get("since", now)) < LOADING_STALE_S]
    starts = loading + ([requested_at] if requested_at and now - requested_at < REQUEST_STALE_S else [])
    if starts:
        elapsed = now - min(starts)
        return {"state": "warming", "eta_seconds": int(max(10, expected_cold_s - elapsed)),
                "containers": len(loading)}
    return {"state": "cold", "eta_seconds": None, "containers": 0}


def plan_wake(now: float, minutes: float, warm_until: float | None,
              max_minutes: int = MAX_WAKE_MINUTES) -> dict:
    """The window a /wake call opens. `minutes` is clamped to [0, max_minutes]; 0 only starts
    the model (normal idle window). Overlapping windows never shorten each other: the new end is
    the later of the open window's end and now + minutes. `added_s` is how much the call
    extends warm time beyond what was already open (what a daily cap should count)."""
    minutes = max(0.0, min(float(minutes or 0), float(max_minutes)))
    current = warm_until if warm_until is not None and warm_until > now else None
    if minutes <= 0:
        return {"minutes": 0, "warm_until": current, "added_s": 0, "set_min_containers": False}
    end = now + minutes * 60
    new_until = max(end, current or 0)
    added = new_until - (current if current is not None else now)
    return {"minutes": minutes, "warm_until": new_until, "added_s": max(0.0, added),
            "set_min_containers": True}


def reconcile_action(now: float, warm_until: float | None, warm_cron: str = "") -> str:
    """What the reconcile cron does: "reset" (min_containers back to 0 and clear the window),
    "keep" (a window is still open) or "noop" (a working-hours warm pool owns min_containers)."""
    if warm_until is not None and now < warm_until:
        return "keep"
    if warm_until is None and warm_cron:
        return "noop"
    return "reset"
