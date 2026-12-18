"""The speed options (2026-12-17) give the same numbers as the paths they replace, offline, on
tiny random models (CPU, fp32, seconds):

- the factored readout (five sequences per prompt, batched, right-padded) equals the
  per-candidate readout (41 forward passes per prompt) on Gemma 3, Gemma 4 (soft-cap,
  multimodal class) and Qwen 3.5 (hybrid linear attention, where right padding must not leak
  into earlier positions);
- training without gradient checkpointing, with sdpa attention and a large sorted eval batch,
  logs the same losses as the old settings; batch 16 x 1 equals 8 x 2;
- `group_by_length` runs and is recorded.

The Gemma 4 / Qwen 3.5 cases need transformers >= 5 and their configs and tokenizers in the
Hugging Face cache, and skip otherwise.
"""

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from ocsai.train import open_sft  # noqa: E402
from ocsai.train.open_sft import job_mismatch, score_examples, train  # noqa: E402

from conftest import write_data  # noqa: E402

V5 = int(transformers.__version__.split(".")[0]) >= 5


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setenv("OCSAI_TRAIN_DEVICE", "cpu")  # leave the Mac's GPU alone


def _messages(n=7):
    """Prompts of different lengths, so a batch needs padding."""
    return [[{"role": "system", "content": "You are a creativity judge."},
             {"role": "user", "content": f"TASK: uses\nPROMPT: brick\nRESPONSE: `{'very ' * (3 * i)}odd idea {i}`"},
             {"role": "assistant", "content": "30"}] for i in range(n)]


def _compare(model, tok, kw=None):
    msgs = _messages()
    slow = score_examples(model, tok, "cpu", msgs, chat_template_kwargs=kw)
    # batch_rows=2 spreads the 7 prompts over 4 batches of mixed lengths
    fast = score_examples(model, tok, "cpu", msgs, chat_template_kwargs=kw, readout="factored", batch_rows=2)
    assert list(fast.columns) == list(slow.columns)
    for c in ("weighted", "weighted5", "confidence", "top5_mass", "candidate_mass"):
        assert (fast[c] - slow[c]).abs().max() < 1e-4, c
    assert (fast["top"] == slow["top"]).all()
    return slow, fast


def test_factored_readout_matches_gemma3(tok, tiny):
    slow, _ = _compare(tiny, tok)
    assert slow["candidate_mass"].between(0, 1).all()


def test_factored_readout_falls_back_per_prompt(tok, tiny, monkeypatch):
    calls = []
    real = open_sft._per_candidate_logps

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(open_sft, "_per_candidate_logps", spy)
    monkeypatch.setattr(open_sft, "_factored_logps", lambda m, t, d, prompts, b: [None] * len(prompts))
    out = score_examples(tiny, tok, "cpu", _messages(3), readout="factored")
    assert len(out) == 3 and len(calls) == 3


def _cached(repo):
    from transformers import AutoConfig, AutoTokenizer
    try:
        return AutoConfig.from_pretrained(repo, local_files_only=True), \
            AutoTokenizer.from_pretrained(repo, local_files_only=True)
    except Exception:
        pytest.skip(f"{repo} not in the local cache")


@pytest.mark.skipif(not V5, reason="needs transformers >= 5")
def test_factored_readout_matches_gemma4():
    from transformers import AutoModelForCausalLM
    cfg, tok = _cached("google/gemma-4-E2B-it")
    cfg.text_config.update(dict(
        hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, global_head_dim=8, hidden_size_per_layer_input=4,
        num_kv_shared_layers=0, layer_types=["sliding_attention", "full_attention"],
        per_layer_config={"01": {"head_dim": 8}}))
    cfg.vision_config.update(dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                  num_attention_heads=2, num_key_value_heads=2, head_dim=8,
                                  global_head_dim=8))
    cfg.audio_config.update(dict(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                 output_proj_dims=16))
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg).float().eval()
    # large logits, so the soft-cap (30.0) is active and must be applied on the fast path too
    with torch.no_grad():
        model.get_output_embeddings().weight.mul_(400.0)
    assert open_sft._softcap(model) == 30.0
    _compare(model, tok)


@pytest.mark.skipif(not V5, reason="needs transformers >= 5")
def test_factored_readout_matches_qwen35_linear_attention():
    from transformers import AutoModelForCausalLM
    cfg, tok = _cached("Qwen/Qwen3.5-0.8B")
    tc = cfg.get_text_config()
    tc.update(dict(hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                   layer_types=["linear_attention"] * 3 + ["full_attention"],
                   linear_num_value_heads=2, linear_num_key_heads=2, linear_key_head_dim=8,
                   linear_value_head_dim=8, num_attention_heads=2, num_key_value_heads=1,
                   head_dim=16))
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg).float().eval()
    _compare(model, tok, {"enable_thinking": False})


@pytest.fixture()
def base(tmp_path, tok, tiny):
    d = tmp_path / "base"
    tiny.save_pretrained(d)
    tok.save_pretrained(d)
    write_data(tmp_path, n_train=32, n_val=10)
    return tmp_path, str(d)


def _losses(info):
    return [h["loss"] for h in info["log_history"] if "loss" in h and "eval_loss" not in h]


def _run(tmp, model, out, **kw):
    args = dict(model_id=model, epochs=1.0, batch_size=4, grad_accum=1, learning_rate=1e-3,
                eval_steps=4, save_model=False)
    args.update(kw)
    return train(tmp / "train.jsonl", tmp / "val.jsonl", tmp / out, **args)["info"]


def test_speed_options_keep_the_losses(base):
    tmp, model = base
    old = _run(tmp, model, "old")
    new = _run(tmp, model, "new", gradient_checkpointing=False, attn_implementation="sdpa",
               eval_batch_size=32)
    assert new["gradient_checkpointing"] is False and new["attn_implementation"] == "sdpa"
    assert new["eval_batch_size"] == 32 and old["eval_batch_size"] == 4
    assert old["global_steps"] == new["global_steps"] == 8
    assert _losses(old) == pytest.approx(_losses(new), rel=1e-4, abs=1e-5)
    assert old["best_eval_loss"] == pytest.approx(new["best_eval_loss"], rel=1e-4)
    assert old["eval"]["eval_loss"] == pytest.approx(new["eval"]["eval_loss"], rel=1e-4)


def test_one_microbatch_equals_accumulation(base):
    tmp, model = base
    a = _run(tmp, model, "a", batch_size=4, grad_accum=2)
    b = _run(tmp, model, "b", batch_size=8, grad_accum=1, gradient_checkpointing=False)
    assert a["global_steps"] == b["global_steps"] == 4
    assert a["eval"]["eval_loss"] == pytest.approx(b["eval"]["eval_loss"], rel=1e-4)


def test_group_by_length_runs_and_is_recorded(base):
    tmp, model = base
    info = _run(tmp, model, "g", group_by_length=True)
    assert info["group_by_length"] is True and info["global_steps"] == 8
    saved = json.loads((tmp / "g" / "train_info.json").read_text())
    assert saved["group_by_length"] is True


def test_job_identity_treats_a_missing_speed_key_as_its_default():
    old_job = {"model": "m", "lr": 1e-4}  # job.json written before the key existed
    assert job_mismatch(old_job, {"model": "m", "lr": 1e-4, "group_by_length": False}) == []
    assert job_mismatch(old_job, {"model": "m", "lr": 1e-4, "group_by_length": True}) == ["group_by_length"]


def test_factored_readout_halves_its_batch_when_out_of_memory(tok, tiny, monkeypatch):
    real, sizes = open_sft._factored_batch, []

    def tight(decoder, head, cap, chunk, *a, **k):
        sizes.append(len(chunk))
        if len(chunk) > 10:  # "memory" for two prompts (10 sequences) at a time
            raise torch.OutOfMemoryError("test")
        return real(decoder, head, cap, chunk, *a, **k)

    monkeypatch.setattr(open_sft, "_factored_batch", tight)
    msgs = _messages()
    fast = score_examples(tiny, tok, "cpu", msgs, readout="factored", batch_rows=8)
    slow = score_examples(tiny, tok, "cpu", msgs)
    assert sizes[:2] == [35, 20] and max(sizes[2:]) <= 10  # 40 -> 20 -> 10 sequences per batch
    assert (fast["weighted"] - slow["weighted"]).abs().max() < 1e-4
