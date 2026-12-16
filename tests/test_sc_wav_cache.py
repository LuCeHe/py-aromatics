import os, wave
import numpy as np
import pytest
from datasets import Dataset, DatasetDict

from pyaromatics.hf_tools.dataset_tools.timeseries import timeseries as ts


def _write(path, x, rate=16000, ch=1):
    with wave.open(path, "wb") as w:
        w.setnchannels(ch); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(np.asarray(x, dtype=np.int16).tobytes())


@pytest.fixture
def sc(tmp_path):
    rng = np.random.default_rng(0)
    paths = []
    specs = [(16000, 1, 16000), (16000, 1, 9000), (16000, 1, 17000), (8000, 1, 8000), (16000, 2, 16000)]
    for i, (rate, ch, n) in enumerate(specs):
        p = str(tmp_path / f"c{i}.wav")
        _write(p, rng.integers(-32768, 32767, size=n * ch), rate=rate, ch=ch)
        paths.append(p)
    dsd = DatasetDict({"train": Dataset.from_dict({"audio_path": paths[:3], "labels": [0, 1, 2]}),
                       "test": Dataset.from_dict({"audio_path": paths[3:], "labels": [3, 4]})})
    ts._WAV_CACHE.clear()
    yield tmp_path, dsd, paths
    ts._WAV_CACHE.clear()


def _collate(dsd):
    c = ts.TimeSeriesCollator()
    return [c([ex for ex in dsd[s]]) for s in ("train", "test")]


def test_cache_matches_wav_reads(sc):
    d, dsd, paths = sc
    ref = _collate(dsd)
    assert ts.load_wav_cache(str(d), dsd) == 3  # 8 kHz and stereo clips are skipped
    assert set(ts._WAV_CACHE) == set(paths[:3])
    got = _collate(dsd)
    for a, b in zip(ref, got):
        for k in a:
            assert np.array_equal(a[k].numpy(), b[k].numpy()), k


def test_cache_reused_from_disk(sc, monkeypatch):
    d, dsd, paths = sc
    ts.load_wav_cache(str(d), dsd)
    assert os.path.isfile(d / "wav_int16_v1.npy")
    ts._WAV_CACHE.clear()
    monkeypatch.setattr(ts, "_build_wav_cache", lambda *a, **k: pytest.fail("rebuilt"))
    assert ts.load_wav_cache(str(d), dsd) == 3
    ref = ts._read_wav_mono(paths[1])
    assert np.array_equal(ts._cached_wav(paths[1]), ref)


def test_cache_rebuilt_when_new_paths(sc):
    d, dsd, paths = sc
    small = DatasetDict({"train": dsd["train"].select([0])})
    assert ts.load_wav_cache(str(d), small) == 1
    ts._WAV_CACHE.clear()
    assert ts.load_wav_cache(str(d), dsd) == 3


def test_cache_disabled(sc, monkeypatch):
    d, dsd, _ = sc
    monkeypatch.setenv("PYAROMATICS_NO_WAV_CACHE", "1")
    assert ts.load_wav_cache(str(d), dsd) == 0
    assert not ts._WAV_CACHE
