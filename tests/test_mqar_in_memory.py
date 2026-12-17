import numpy as np

from pyaromatics.hf_tools.helpers_datasets import get_mqar_dataset

NOTES = "trainsamples:64_evalsamples:16_testsamples:16_numkvpairs:4"


def test_in_memory_matches_mmap(tmp_path):
    mem = get_mqar_dataset("mqar64", notes=NOTES, cachedir=str(tmp_path))
    mm = get_mqar_dataset("mqar64", notes=NOTES + "_mqarmmap", cachedir=str(tmp_path))
    for split in mem:
        assert mem[split].column_names == mm[split].column_names
        for col in mem[split].column_names:
            assert np.array_equal(np.asarray(mem[split][col]), np.asarray(mm[split][col])), (split, col)
    assert all(len(d.cache_files) == 0 for d in mem.values())
    assert all(len(d.cache_files) > 0 for d in mm.values())
