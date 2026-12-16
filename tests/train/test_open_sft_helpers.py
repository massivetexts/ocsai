"""The parts of ocsai.train.open_sft that need no torch: the import itself, the resumable-
checkpoint rule, and the relaunch rule for remote runs. Ported in part from Ocsai Prime's
tests/test_train_resume.py and tests/test_ladder_plan.py."""

import json
import subprocess
import sys

from ocsai.train.open_sft import (
    CHECKPOINT_FILES, HEARTBEAT_STALE_S, job_mismatch, last_complete_checkpoint, pending,
)


def test_import_pulls_in_no_torch_or_transformers():
    code = ("import sys, ocsai.train.open_sft; "
            "print(sorted(m for m in ('torch', 'transformers', 'peft', 'modal') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_partial_checkpoint_is_skipped(tmp_path):
    assert last_complete_checkpoint(tmp_path / "none") is None
    for step, files in ((4, CHECKPOINT_FILES), (8, CHECKPOINT_FILES[1:])):  # 8 lacks trainer_state
        d = tmp_path / f"checkpoint-{step}"
        d.mkdir()
        for f in files:
            (d / f).write_text("x")
    assert last_complete_checkpoint(tmp_path).endswith("checkpoint-4")


def test_weights_in_any_complete_form(tmp_path):
    """LoRA checkpoints hold adapter_model.safetensors; a full fine-tune above ~5 GB holds an
    index and shards. Both count as complete; an index with a missing shard does not."""
    rest = CHECKPOINT_FILES[:-1]

    def ck(step, weights):
        d = tmp_path / f"checkpoint-{step}"
        d.mkdir()
        for f in (*rest, *weights):
            (d / f).write_text("x")
        return d

    ck(2, ["adapter_model.safetensors"])
    assert last_complete_checkpoint(tmp_path).endswith("checkpoint-2")
    d = ck(4, ["model-00001-of-00002.safetensors"])  # second shard missing
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}))
    assert last_complete_checkpoint(tmp_path).endswith("checkpoint-2")
    (d / "model-00002-of-00002.safetensors").write_text("x")
    assert last_complete_checkpoint(tmp_path).endswith("checkpoint-4")
    (tmp_path / "checkpoint-9").mkdir()  # an empty, newer folder: a save cut off at the start
    (tmp_path / "checkpoint-notanumber").mkdir()
    assert last_complete_checkpoint(tmp_path).endswith("checkpoint-4")


def _jobs(*names):
    return [{"name": n, "model": "m", "lr": 1e-5} for n in names]


def test_restart_rule_skips_finished_and_running_jobs():
    jobs = _jobs("full", "lora64", "lora256")
    todo, alive = pending(jobs, {"lora64", "some-other-run-job"})
    assert [j["name"] for j in todo] == ["full", "lora256"] and alive == []
    assert pending(jobs, set())[0] == jobs
    # full died (stale heartbeat), lora256 still beating: only full is respawned
    now = 1_000_000.0
    beats = {"full": now - HEARTBEAT_STALE_S - 1, "lora256": now - 60}
    todo, alive = pending(jobs, {"lora64"}, beats, now=now)
    assert [j["name"] for j in todo] == ["full"] and alive == ["lora256"]


def test_job_identity():
    real = {"name": "e2b", "model": "m", "max_train": None, "lr": 1e-5, "save_steps": 1000}
    smoke = dict(real, max_train=400, save_steps=15)
    assert job_mismatch(smoke, real) == ["max_train"]       # a smoke checkpoint is not resumed
    assert job_mismatch(real, dict(real, save_steps=7, eval_steps=3, gpu="H100")) == []
    assert job_mismatch(real, dict(real, lr=2e-5), keys=("model",)) == []
