import torch

from pyaromatics.hf_tools import trainers as T
from trl.trainer.utils import entropy_from_logits as trl_entropy


def _trl_logged(logits, labels, fn):
    shift_logits = logits[..., :-1, :]
    shift_labels = labels[..., 1:]
    mask = shift_labels != -100
    return (fn(shift_logits) * mask).sum() / mask.sum()


def test_patch_installed():
    import trl.trainer.sft_trainer as sft
    assert sft.entropy_from_logits is T._masked_entropy_from_logits


def test_masked_entropy_matches_trl_metric():
    torch.manual_seed(0)
    B, L, V = 3, 50, 37
    logits = torch.randn(B, L, V)
    labels = torch.full((B, L), -100)
    labels[:, [5, 17, 30, 49]] = torch.randint(0, V, (B, 4))
    inputs = {"input_ids": torch.zeros(B, L, dtype=torch.long), "labels": labels}
    tok = T._ENTROPY_MASK.set(T._shifted_label_mask(inputs))
    try:
        got = _trl_logged(logits, labels, T._masked_entropy_from_logits)
    finally:
        T._ENTROPY_MASK.reset(tok)
    want = _trl_logged(logits, labels, trl_entropy)
    torch.testing.assert_close(got, want)


def test_falls_back_without_mask_or_on_shape_mismatch():
    logits = torch.randn(2, 9, 11)
    torch.testing.assert_close(T._masked_entropy_from_logits(logits), trl_entropy(logits))
    tok = T._ENTROPY_MASK.set(torch.ones(2, 4, dtype=torch.bool))
    try:
        torch.testing.assert_close(T._masked_entropy_from_logits(logits), trl_entropy(logits))
    finally:
        T._ENTROPY_MASK.reset(tok)


def test_all_masked_gives_zeros():
    logits = torch.randn(2, 9, 11)
    tok = T._ENTROPY_MASK.set(torch.zeros(2, 9, dtype=torch.bool))
    try:
        out = T._masked_entropy_from_logits(logits)
    finally:
        T._ENTROPY_MASK.reset(tok)
    assert out.shape == (2, 9) and not out.any()


def test_shifted_label_mask():
    labels = torch.tensor([[-100, 3, -100, 4]])
    m = T._shifted_label_mask({"labels": labels})
    assert m.tolist() == [[True, False, True]]
    assert T._shifted_label_mask({"labels": labels, "shift_labels": labels}) is None
    assert T._shifted_label_mask({"input_ids": labels}) is None
