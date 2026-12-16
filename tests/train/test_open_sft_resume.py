"""train() end to end on a tiny random Gemma 3 (seconds, CPU): an interrupted run resumed from
its last checkpoint ends where an uninterrupted one does, the volume-commit callback fires,
and the 41-candidate readout runs on the result. Needs the `train` extra and the Gemma 3
tokenizer in the HF cache; skipped otherwise. Ported from Ocsai Prime's
tests/test_train_resume.py."""

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from ocsai.train.open_sft import (  # noqa: E402
    CANDIDATES, commit_callback, score_examples, train, write_heartbeat,
)

from conftest import write_data  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setenv("OCSAI_TRAIN_DEVICE", "cpu")  # leave the Mac's GPU alone


@pytest.fixture()
def setup(tmp_path, tok, tiny):
    model_dir = tmp_path / "base"
    tiny.save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    write_data(tmp_path)
    return tmp_path, str(model_dir)


def _run(tmp, model, out, **kw):
    return train(tmp / "train.jsonl", tmp / "val.jsonl", tmp / out, model_id=model, epochs=1.0,
                 batch_size=2, grad_accum=1, learning_rate=1e-3, eval_steps=4, save_steps=4,
                 **kw)


def test_resume_matches_uninterrupted(setup):
    from transformers import TrainerCallback

    tmp, model = setup
    full = _run(tmp, model, "full")["info"]
    assert full["global_steps"] == 12 and full["resumed_from"] is None
    assert full["device"] == "cpu"

    class StopAt6(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if state.global_step == 6:
                control.should_training_stop = True

    cut = _run(tmp, model, "cut", callbacks=[StopAt6()])["info"]
    assert cut["global_steps"] == 6
    ckpts = sorted(p.name for p in (tmp / "cut" / "checkpoints").iterdir())
    assert ckpts == ["checkpoint-4"]  # save_total_limit=1 keeps the latest only
    assert (tmp / "cut" / "model-best" / "best.json").exists() or cut["best_is_final"]

    res = _run(tmp, model, "cut", resume=True)["info"]
    assert res["resumed_from"].endswith("checkpoint-4")
    assert res["global_steps"] == 12
    assert res["train_loss"] is not None
    a = [h["eval_loss"] for h in full["log_history"] if "eval_loss" in h]
    b = [h["eval_loss"] for h in res["log_history"] if "eval_loss" in h]
    # same eval at step 12 (last), up to device nondeterminism
    assert abs(a[-1] - b[-1]) < 1e-3


def test_commit_callback_commits_after_checkpoints_and_evals(setup):
    tmp, model = setup
    commits, beats = [], []
    hb = tmp / "heartbeat.json"

    def beat():
        beats.append(1)
        write_heartbeat(hb)

    cb = commit_callback(lambda: commits.append(1), heartbeat=beat, every_s=0.0)
    info = _run(tmp, model, "cb", callbacks=[cb], score_best=True)["info"]
    # 12 steps: 3 checkpoints + 3 evals + the final evaluate(), and a heartbeat every step
    assert info["global_steps"] == 12
    assert len(commits) >= 3 + 3 + 12 and len(beats) == len(commits)
    assert json.loads(hb.read_text())["t"] > 0
    no_beat = []
    cb2 = commit_callback(lambda: no_beat.append(1))  # no heartbeat: commits on save/eval only
    _run(tmp, model, "cb2", callbacks=[cb2])
    assert len(no_beat) == 3 + 3 + 1


def test_readout_columns(setup):
    tmp, model = setup
    out = _run(tmp, model, "ro", score_best=True)
    msgs = [[{"role": "user", "content": f"RESPONSE: `x{i}`"}] for i in range(3)]
    pred = score_examples(out["model"], out["tokenizer"], out["device"], msgs)
    assert list(pred.columns) == ["weighted", "weighted5", "top", "confidence", "top5_mass",
                                  "candidate_mass"]
    assert len(pred) == 3
    assert pred.weighted.between(CANDIDATES[0], CANDIDATES[-1]).all()
    assert pred.top.isin(CANDIDATES).all()
    # top-5 mass is absolute: at most the 41-candidate mass, at least the top one's share of it
    assert (pred.top5_mass <= pred.candidate_mass + 1e-9).all()
    assert (pred.top5_mass >= pred.confidence * pred.candidate_mass - 1e-9).all()
