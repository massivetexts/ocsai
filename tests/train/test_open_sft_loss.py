"""The target-only loss in ocsai.train.open_sft against the stock forward, on a tiny random
Gemma 3. Needs the `train` extra and the Gemma 3 tokenizer in the HF cache; skipped otherwise.
Ported from Ocsai Prime's tests/test_train_loss.py."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from ocsai.train.open_sft import TARGET_TOKENS, _digit_ids, target_loss  # noqa: E402

from conftest import make_batch  # noqa: E402


def test_each_target_is_three_tokens(tok):
    b = make_batch(tok)
    assert ((b["labels"] != -100).sum(1) == TARGET_TOKENS).all()


def test_ce_matches_stock_forward(tok, tiny):
    b = make_batch(tok)
    with torch.no_grad():
        stock = tiny(**b).loss
        ours, parts = target_loss(tiny, b, "ce")
    assert torch.allclose(stock, ours, atol=1e-5)
    assert abs(parts["ce"] - float(stock)) < 1e-5


def test_se_term_is_expected_score_error(tok, tiny):
    b = make_batch(tok, ("43", "18"))
    with torch.no_grad():
        ce, _ = target_loss(tiny, b, "ce")
        both, parts = target_loss(tiny, b, "ce+se", se_weight=2.0, digit_ids=_digit_ids(tok))
        # the expectation by hand, from the stock logits
        logits = tiny(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
        d = _digit_ids(tok)
        se = []
        for row, gold in zip(range(2), (4.3, 1.8)):
            pos = (b["labels"][row] != -100).nonzero().flatten() - 1  # positions predicting targets
            p_int = torch.softmax(logits[row, pos[0], d[1:6]], -1)
            p_dec = torch.softmax(logits[row, pos[2], d], -1)
            e = (p_int * torch.arange(1, 6)).sum() + (p_dec * torch.arange(10)).sum() / 10
            se.append(float((e - gold) ** 2))
    assert abs(parts["se"] - sum(se) / 2) < 1e-4
    assert abs(float(both) - (float(ce) + 2.0 * sum(se) / 2)) < 1e-4


def test_se_normalised_across_accumulated_batch(tok, tiny):
    # Two micro-batches of 2 rows each (num_items = 12 target tokens = 4 rows): summed,
    # their losses must equal the loss of the 4 rows as one batch.
    d = _digit_ids(tok)
    b1, b2 = make_batch(tok, ("43", "18")), make_batch(tok, ("25", "31"))
    with torch.no_grad():
        l1, _ = target_loss(tiny, b1, "ce+se", 1.0, d, num_items=12)
        l2, _ = target_loss(tiny, b2, "ce+se", 1.0, d, num_items=12)
        a, pa = target_loss(tiny, b1, "ce+se", 1.0, d)
        b, pb = target_loss(tiny, b2, "ce+se", 1.0, d)
    assert abs(float(l1 + l2) - float(a + b) / 2) < 1e-4
