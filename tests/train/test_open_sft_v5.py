"""The ladder's code paths on the architectures it proposes, offline, on tiny random models.

Runs only under transformers >= 5 with peft, and needs the Gemma 4 / Qwen 3.5 configs and
tokenizers in the Hugging Face cache; skipped otherwise. Tested with transformers 5.27.1 and
peft 0.22.0 (see docs/open-weight-training.md). Ported from Ocsai Prime's
tests/test_train_v5.py.

What they check, none of which the 270M run exercised:

- Gemma 4 loads as a multimodal class (`Gemma4ForConditionalGeneration`) whose soft-cap
  (30.0) sits under `text_config`: `target_loss` must equal the stock loss, cap included.
- LoRA: a checkpoint holds only `adapter_model.safetensors` and must still count as
  complete, a resumed run must end where an uninterrupted one does, `score_best` must load
  the best adapter, and the vision / audio towers must get no adapter.
- A full fine-tune with `freeze` leaves the frozen tables untouched.
- `chat_template_kwargs` reach the prompt and are recorded.
"""

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
if int(transformers.__version__.split(".")[0]) < 5:
    pytest.skip("needs transformers >= 5 (Gemma 4, Qwen 3.5)", allow_module_level=True)

from ocsai.train.open_sft import (  # noqa: E402
    encode, last_complete_checkpoint, target_loss, train,
)

GEMMA4 = "google/gemma-4-E2B-it"
QWEN35 = "Qwen/Qwen3.5-0.8B"


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setenv("OCSAI_TRAIN_DEVICE", "cpu")  # leave the Mac's GPU alone


def _tok(repo):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(repo, local_files_only=True)
    except Exception:
        pytest.skip(f"{repo} tokenizer not in the local cache")


def _tiny_gemma4():
    from transformers import AutoConfig, AutoModelForCausalLM
    try:
        cfg = AutoConfig.from_pretrained(GEMMA4, local_files_only=True)
    except Exception:
        pytest.skip("Gemma 4 config not in the local cache")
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
    return AutoModelForCausalLM.from_config(cfg).float().eval()  # config says bf16


@pytest.fixture(scope="module")
def g4(tmp_path_factory):
    tok = _tok(GEMMA4)
    model = _tiny_gemma4()
    d = tmp_path_factory.mktemp("g4base")
    model.save_pretrained(d)
    tok.save_pretrained(d)
    return tok, model, str(d)


def _batch(tok, targets=("43", "18"), kw=None):
    rows = []
    for i, t in enumerate(targets):
        msgs = [{"role": "system", "content": "judge"},
                {"role": "user", "content": f"RESPONSE: `a thing {'long ' * i}`"},
                {"role": "assistant", "content": t}]
        rows.append(encode(tok, msgs, 384, kw))
    L = max(len(r["input_ids"]) for r in rows)
    pad = lambda x, v: x + [v] * (L - len(x))  # noqa: E731
    return {"input_ids": torch.tensor([pad(r["input_ids"], 0) for r in rows]),
            "attention_mask": torch.tensor([pad(r["attention_mask"], 0) for r in rows]),
            "labels": torch.tensor([pad(r["labels"], -100) for r in rows])}


def test_gemma4_softcap_is_found_and_loss_matches_stock(g4):
    tok, model, _ = g4
    assert type(model).__name__ == "Gemma4ForConditionalGeneration"
    assert getattr(model.config, "final_logit_softcapping", None) is None  # the trap
    assert model.config.get_text_config().final_logit_softcapping == 30.0
    import copy
    model = copy.deepcopy(model)
    with torch.no_grad():  # large logits, so the cap at 30 matters
        model.get_output_embeddings().weight.mul_(300)
    b = _batch(tok)
    with torch.no_grad():
        ours, _ = target_loss(model, b)
        cfg = model.config.get_text_config()
        cfg.final_logit_softcapping, cap = None, cfg.final_logit_softcapping
        uncapped, _ = target_loss(model, b)
        cfg.final_logit_softcapping = cap
        logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits.float()
        stock = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]), b["labels"][:, 1:].reshape(-1),
            ignore_index=-100)
    assert abs(float(ours) - float(stock)) < 1e-4
    assert abs(float(uncapped) - float(stock)) > 1e-2  # the test would catch a missed cap


def _data(tmp, n_train=24, n_val=6):
    def rows(n, off):
        return [{"messages": [{"role": "system", "content": "judge"},
                              {"role": "user", "content": f"RESPONSE: `thing {i + off}`"},
                              {"role": "assistant", "content": str(10 + (i * 7) % 41)}]}
                for i in range(n)]
    for name, n, off in (("train.jsonl", n_train, 0), ("val.jsonl", n_val, 100)):
        (tmp / name).write_text("".join(json.dumps(r) + "\n" for r in rows(n, off)))


def _run(tmp, model, out, **kw):
    return train(tmp / "train.jsonl", tmp / "val.jsonl", tmp / out, model_id=model, epochs=1.0,
                 batch_size=2, grad_accum=1, learning_rate=1e-3, eval_steps=4, save_steps=4,
                 **kw)


def test_lora_checkpoint_resume_and_best_adapter(g4, tmp_path):
    from transformers import TrainerCallback
    _, _, base = g4
    _data(tmp_path)
    kw = dict(lora_r=4, lora_alpha=8, use_rslora=True, score_best=True,
              chat_template_kwargs={"enable_thinking": False})
    full = _run(tmp_path, base, "full", **kw)
    info = full["info"]
    assert info["global_steps"] == 12 and info["lora_alpha"] == 8 and info["use_rslora"]
    assert info["chat_template_kwargs"] == {"enable_thinking": False}
    # no adapter on the vision / audio towers
    names = [n for n, p in full["model"].named_parameters() if p.requires_grad]
    assert names and not any(("vision" in n or "audio" in n) for n in names)

    class StopAt6(TrainerCallback):
        def on_step_end(self, args, state, control, **k):
            if state.global_step == 6:
                control.should_training_stop = True

    _run(tmp_path, base, "cut", callbacks=[StopAt6()], **kw)
    ck = tmp_path / "cut" / "checkpoints" / "checkpoint-4"
    assert (ck / "adapter_model.safetensors").exists() and not (ck / "model.safetensors").exists()
    assert last_complete_checkpoint(tmp_path / "cut" / "checkpoints").endswith("checkpoint-4")
    res = _run(tmp_path, base, "cut", resume=True, **kw)["info"]
    assert res["resumed_from"].endswith("checkpoint-4") and res["global_steps"] == 12
    a = [h["eval_loss"] for h in info["log_history"] if "eval_loss" in h]
    b = [h["eval_loss"] for h in res["log_history"] if "eval_loss" in h]
    assert abs(a[-1] - b[-1]) / a[-1] < 5e-4  # relative: losses are ~12 on a 262k vocab


def test_full_finetune_freeze(g4, tmp_path):
    _, _, base = g4
    _data(tmp_path, n_train=8, n_val=2)
    before = _tiny_gemma4().state_dict()
    out = train(tmp_path / "train.jsonl", tmp_path / "val.jsonl", tmp_path / "ff", model_id=base,
                epochs=1.0, batch_size=2, grad_accum=1, learning_rate=1e-2,
                freeze=r"per_layer|vision|audio")
    info, model = out["info"], out["model"]
    assert info["params_trainable"] < info["params_total"]
    after = model.state_dict()
    ple = [k for k in after if "per_layer" in k and k in before]
    moved = [k for k in after if "layers.0.mlp" in k and k in before]
    assert ple and all(torch.equal(before[k], after[k].cpu()) for k in ple)
    assert moved and any(not torch.equal(before[k], after[k].cpu()) for k in moved)


@pytest.mark.parametrize("repo", [QWEN35, GEMMA4])
def test_template_kwargs_reach_the_prompt(repo):
    tok = _tok(repo)
    msgs = [{"role": "user", "content": "RESPONSE: `x`"}, {"role": "assistant", "content": "43"}]
    off = tok.decode(encode(tok, msgs, 384, {"enable_thinking": False})["input_ids"])
    if repo == QWEN35:
        assert "<think>\n\n</think>\n\n4.3" in off
        on = tok.decode(encode(tok, msgs, 384, {"enable_thinking": True})["input_ids"])
        assert on.endswith("<think>\n4.3")
    else:
        assert off.endswith("model\n4.3")


def test_lora_score_best_loads_the_best_adapter(g4, tmp_path):
    """With a learning rate high enough that val loss gets worse, the best step is not the
    last, and score_best must hand back the adapter saved in model-best/."""
    from peft import get_peft_model_state_dict, load_peft_weights
    _, _, base = g4
    _data(tmp_path)
    out = train(tmp_path / "train.jsonl", tmp_path / "val.jsonl", tmp_path / "hb", model_id=base,
                epochs=1.0, batch_size=2, grad_accum=1, learning_rate=30.0, eval_steps=2,
                lora_r=4, score_best=True)
    info = out["info"]
    if info["best_is_final"]:
        pytest.skip("val loss happened to be lowest at the last step")
    assert info["scored_with"].startswith("best val loss")
    saved = load_peft_weights(str(tmp_path / "hb" / "model-best"), device="cpu")
    live = get_peft_model_state_dict(out["model"])
    assert saved.keys() == live.keys()
    assert all(torch.equal(saved[k], live[k].cpu()) for k in saved)


@pytest.mark.parametrize("lora_r", [0, 4])
def test_readout_after_training(g4, tmp_path, lora_r):
    """The last step of a paid run: the 41-candidate readout on the trained model (full or
    LoRA, `logits_to_keep` through a PeftModel), with the template kwargs used in training."""
    from ocsai.train.open_sft import CANDIDATES, score_examples
    _, _, base = g4
    _data(tmp_path, n_train=8, n_val=2)
    kw = {"enable_thinking": False}
    out = train(tmp_path / "train.jsonl", tmp_path / "val.jsonl", tmp_path / f"ro{lora_r}",
                model_id=base, epochs=1.0, batch_size=2, grad_accum=1, learning_rate=1e-3,
                lora_r=lora_r, score_best=True, chat_template_kwargs=kw,
                freeze=None if lora_r else r"per_layer|vision|audio")
    msgs = [[{"role": "user", "content": f"RESPONSE: `x{i}`"}] for i in range(3)]
    pred = score_examples(out["model"], out["tokenizer"], out["device"], msgs, chat_template_kwargs=kw)
    assert len(pred) == 3
    assert pred.weighted.between(CANDIDATES[0], CANDIDATES[-1]).all()
    assert pred.weighted5.notna().all() and (pred.candidate_mass > 0).all()
