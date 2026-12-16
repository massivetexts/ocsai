"""Fixtures for the open-weight trainer tests (`ocsai.train.open_sft`): a Gemma 3 tokenizer
from the local Hugging Face cache and a tiny random Gemma 3 built on it. Offline only: tests
that need them skip when torch / transformers or the cached tokenizer are missing."""

import pytest

GEMMA3_TOKENIZERS = ("google/gemma-3-270m-it", "unsloth/gemma-3-270m-it")


@pytest.fixture(scope="session")
def tok():
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer
    for repo in GEMMA3_TOKENIZERS:
        try:
            return AutoTokenizer.from_pretrained(repo, local_files_only=True)
        except Exception:
            continue
    pytest.skip("no Gemma 3 tokenizer in the local Hugging Face cache")


@pytest.fixture(scope="session")
def tiny(tok):
    torch = pytest.importorskip("torch")
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig
    torch.manual_seed(0)
    cfg = Gemma3TextConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                           num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                           head_dim=8, max_position_embeddings=512, sliding_window=64)
    return Gemma3ForCausalLM(cfg).eval()


def make_batch(tok, targets=("43", "18"), chat_template_kwargs=None):
    """Encoded, right-padded rows with the given score targets (needs torch)."""
    import torch

    from ocsai.train.open_sft import encode
    rows = []
    for i, t in enumerate(targets):
        msgs = [{"role": "system", "content": "judge"},
                {"role": "user", "content": f"RESPONSE: `a thing {'long ' * i}`"},
                {"role": "assistant", "content": t}]
        rows.append(encode(tok, msgs, 384, chat_template_kwargs))
    L = max(len(r["input_ids"]) for r in rows)
    pad = lambda x, v: x + [v] * (L - len(x))  # noqa: E731
    return {"input_ids": torch.tensor([pad(r["input_ids"], 0) for r in rows]),
            "attention_mask": torch.tensor([pad(r["attention_mask"], 0) for r in rows]),
            "labels": torch.tensor([pad(r["labels"], -100) for r in rows])}


def write_data(tmp, n_train=24, n_val=6):
    """train.jsonl / val.jsonl in Ocsai 2's chat format, with varied score targets."""
    import json

    def rows(n, off):
        return [{"messages": [{"role": "system", "content": "judge"},
                              {"role": "user", "content": f"RESPONSE: `thing {i + off}`"},
                              {"role": "assistant", "content": str(10 + (i * 7) % 41)}]}
                for i in range(n)]
    for name, n, off in (("train.jsonl", n_train, 0), ("val.jsonl", n_val, 100)):
        (tmp / name).write_text("".join(json.dumps(r) + "\n" for r in rows(n, off)))
