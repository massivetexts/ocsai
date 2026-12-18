"""Fixtures for the serving readout tests (copied from tests/train/conftest.py): a Gemma 3 tokenizer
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
