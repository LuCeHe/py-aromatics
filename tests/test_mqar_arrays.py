import numpy as np
import torch

from pyaromatics.hf_tools.collators import SimplestLMCollator
from pyaromatics.hf_tools.helpers_datasets import get_mqar_dataset

NOTES = "trainsamples:64_evalsamples:16_testsamples:16_numkvpairs:4"


class _Tok:
    model_max_length = 10 ** 9
    pad_token_id = 0
    padding_side = "right"


def test_numpy_rows_collate_like_lists(tmp_path):
    arr = get_mqar_dataset("mqar64", notes=NOTES, cachedir=str(tmp_path))
    lst = get_mqar_dataset("mqar64", notes=NOTES + "_mqarlists", cachedir=str(tmp_path))
    assert isinstance(arr["train"][0]["input_ids"], np.ndarray)
    assert isinstance(lst["train"][0]["input_ids"], list)
    for safe in (False, True):
        c = SimplestLMCollator(_Tok(), apply_safe_max_len=safe)
        for split in arr:
            a = c([arr[split][i] for i in range(8)])
            b = c([lst[split][i] for i in range(8)])
            assert a.keys() == b.keys()
            for k in a:
                assert a[k].dtype == b[k].dtype == torch.long, k
                assert torch.equal(a[k], b[k]), (split, k)


def test_ragged_arrays_still_padded():
    c = SimplestLMCollator(_Tok())
    out = c([{"input_ids": np.array([5, 6, 7]), "labels": np.array([5, 6, 7])},
             {"input_ids": np.array([8]), "labels": np.array([8])}])
    assert out["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0]]
    assert out["labels"].tolist() == [[5, 6, 7], [8, -100, -100]]
