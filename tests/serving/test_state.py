"""Deploy settings, cold/warming/ready status and wake windows of the open Ocsai 2 server
(`ocsai.serving.state`), and a static check that the Modal app keeps proxy auth on."""

import ast
from pathlib import Path

import pytest

from ocsai.serving.state import deploy_settings, plan_wake, reconcile_action, server_status

MODAL_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "serving" / "ocsai2_vllm_modal.py"


# ------------------------------------------------------------------ proxy auth stays on
@pytest.mark.parametrize("value", [None, "", "1", "true", "yes", "off", "false", "no"])
def test_proxy_auth_is_on_unless_exactly_zero(value):
    env = {} if value is None else {"OCSAI_PROXY_AUTH": value}
    assert deploy_settings(env)["proxy_auth"] is True


def test_proxy_auth_off_only_with_zero():
    assert deploy_settings({"OCSAI_PROXY_AUTH": "0"})["proxy_auth"] is False


def test_every_web_endpoint_in_the_modal_app_uses_the_proxy_auth_setting():
    tree = ast.parse(MODAL_SCRIPT.read_text())
    web = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in (
                "asgi_app", "fastapi_endpoint", "web_endpoint", "wsgi_app", "web_server"):
            kw = {k.arg: k.value for k in node.keywords}
            web.append(node.func.attr)
            assert "requires_proxy_auth" in kw, f"{node.func.attr} without requires_proxy_auth"
            v = kw["requires_proxy_auth"]
            assert isinstance(v, ast.Name) and v.id == "PROXY_AUTH", "proxy auth must come from PROXY_AUTH"
    assert web.count("asgi_app") == 2  # Scorer.web and control
    src = MODAL_SCRIPT.read_text()
    assert 'PROXY_AUTH = S["proxy_auth"]' in src


def test_deploy_defaults_match_the_report():
    s = deploy_settings({})
    assert (s["variant"], s["gpu"], s["scaledown_s"], s["max_containers"]) == ("gemma4_12b/fp8", "L4", 300, 2)
    assert s["serve_only"] is False and s["model"] == ""


def test_self_host_model_defaults():
    s = deploy_settings({"OCSAI_MODEL": "someorg/ocsai2-gemma4-12b-fp8"})
    assert s["serve_only"] is True and s["snapshot"] is False
    assert s["variant"] == "ocsai2-gemma4-12b-fp8"
    assert deploy_settings({"OCSAI_MODEL": "/store/mine/fp8/"})["variant"] == "fp8"
    assert deploy_settings({"OCSAI_MODEL": "a/b", "OCSAI_VARIANT": "mine"})["variant"] == "mine"


def test_max_wake_minutes_is_capped():
    assert deploy_settings({"OCSAI_MAX_WAKE_MINUTES": "999"})["max_wake_minutes"] == 180
    assert deploy_settings({"OCSAI_MAX_WAKE_MINUTES": "30"})["max_wake_minutes"] == 30


# ------------------------------------------------------------------ status
NOW = 1_000_000.0


def test_cold_when_nothing_is_running():
    assert server_status(NOW, []) == {"state": "cold", "eta_seconds": None, "containers": 0}


def test_ready_within_idle_window():
    c = [{"phase": "ready", "last_active": NOW - 100}]
    assert server_status(NOW, c, scaledown_s=300)["state"] == "ready"


def test_ready_container_about_to_scale_down_counts_as_cold():
    c = [{"phase": "ready", "last_active": NOW - 290}]
    assert server_status(NOW, c, scaledown_s=300)["state"] == "cold"


def test_open_wake_window_keeps_it_ready():
    c = [{"phase": "ready", "last_active": NOW - 3000}]
    assert server_status(NOW, c, warm_until=NOW + 60, scaledown_s=300)["state"] == "ready"


def test_warming_eta_counts_down():
    c = [{"phase": "loading", "since": NOW - 30}]
    st = server_status(NOW, c, expected_cold_s=120)
    assert st["state"] == "warming" and st["eta_seconds"] == 90


def test_warming_from_a_request_before_any_container_shows():
    st = server_status(NOW, [], requested_at=NOW - 5, expected_cold_s=120)
    assert st["state"] == "warming" and st["eta_seconds"] == 115


def test_eta_never_below_ten_and_stale_entries_ignored():
    assert server_status(NOW, [{"phase": "loading", "since": NOW - 200}])["eta_seconds"] == 10
    assert server_status(NOW, [{"phase": "loading", "since": NOW - 5000}])["state"] == "cold"
    assert server_status(NOW, [], requested_at=NOW - 1000)["state"] == "cold"


# ------------------------------------------------------------------ wake windows
def test_wake_zero_only_starts():
    p = plan_wake(NOW, 0, None)
    assert p == {"minutes": 0, "warm_until": None, "added_s": 0, "set_min_containers": False}


def test_wake_window_and_cap():
    p = plan_wake(NOW, 15, None)
    assert p["warm_until"] == NOW + 900 and p["added_s"] == 900 and p["set_min_containers"]
    assert plan_wake(NOW, 10_000, None)["minutes"] == 180
    assert plan_wake(NOW, 60, None, max_minutes=30)["warm_until"] == NOW + 1800
    assert plan_wake(NOW, -5, None)["set_min_containers"] is False


def test_overlapping_wakes_never_shorten_a_window():
    later = plan_wake(NOW, 10, NOW + 3600)       # a 60-min window is open; ask for 10
    assert later["warm_until"] == NOW + 3600 and later["added_s"] == 0
    longer = plan_wake(NOW, 90, NOW + 3600)      # extends it by 30 minutes
    assert longer["warm_until"] == NOW + 5400 and longer["added_s"] == 1800
    expired = plan_wake(NOW, 10, NOW - 1)        # a passed window does not count
    assert expired["warm_until"] == NOW + 600 and expired["added_s"] == 600


def test_reconcile_returns_to_zero():
    assert reconcile_action(NOW, NOW + 10) == "keep"
    assert reconcile_action(NOW, NOW - 10) == "reset"
    assert reconcile_action(NOW, None) == "reset"            # failsafe with no window open
    assert reconcile_action(NOW, None, warm_cron="0 8 * * 1-5|0 18 * * 1-5") == "noop"
