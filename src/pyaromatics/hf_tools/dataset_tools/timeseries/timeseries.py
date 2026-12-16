"""UEA classification, Informer-style forecasting, and Speech Commands loaders.

Table A (multivariate classification): FaceDetection, Heartbeat, PEMS-SF.
Table B (multivariate forecasting): electricity, traffic, weather.
Long natural audio: Google Speech Commands v0.02 (35-class or SC10).

Raw files live under ``$DATADIR/timeseries/``. ``train.py`` names are the aliases
in ``DATASET_ALIASES``. Run ``prepare_timeseries.py`` once to download.
"""
from __future__ import annotations

import gzip
import io
import json
import os
import shutil
import tarfile
import wave
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.request import Request, urlopen

import numpy as np
from datasets import Dataset, DatasetDict, load_from_disk
from pyaromatics.stay_organized.utils import str2val

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

UEA_TABLE_A = ("FaceDetection", "Heartbeat", "PEMS-SF")
FORECAST_TABLE_B = ("electricity", "traffic", "weather")
SC10_LABELS = (
    "yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go",
)

DATASET_ALIASES = {
    "facedetection": ("uea", "FaceDetection"),
    "uea_facedetection": ("uea", "FaceDetection"),
    "heartbeat": ("uea", "Heartbeat"),
    "uea_heartbeat": ("uea", "Heartbeat"),
    "pemssf": ("uea", "PEMS-SF"),
    "pems-sf": ("uea", "PEMS-SF"),
    "uea_pemssf": ("uea", "PEMS-SF"),
    "electricity": ("forecast", "electricity"),
    "ts_electricity": ("forecast", "electricity"),
    "traffic": ("forecast", "traffic"),
    "ts_traffic": ("forecast", "traffic"),
    "weather": ("forecast", "weather"),
    "ts_weather": ("forecast", "weather"),
    "speechcommands": ("speech", "speech_commands"),
    "speechcommands35": ("speech", "speech_commands"),
    "speechcommands10": ("speech", "speech_commands10"),
    "sc10": ("speech", "speech_commands10"),
}

_UEA_ZIP_URLS = {
    "FaceDetection": (
        "https://timeseriesclassification.com/aeon-toolkit/FaceDetection.zip",
        "http://www.timeseriesclassification.com/Downloads/FaceDetection.zip",
    ),
    "Heartbeat": (
        "https://timeseriesclassification.com/aeon-toolkit/Heartbeat.zip",
        "http://www.timeseriesclassification.com/Downloads/Heartbeat.zip",
    ),
    "PEMS-SF": (
        "https://timeseriesclassification.com/aeon-toolkit/PEMS-SF.zip",
        "http://www.timeseriesclassification.com/Downloads/PEMS-SF.zip",
    ),
}

# LSTNet / Informer files live in ``multivariate-time-series-data`` (not ``-datasets``).
_LAIGUOKUN = (
    "https://raw.githubusercontent.com/laiguokun/"
    "multivariate-time-series-data/master"
)
_LAIGUOKUN_MIRROR = (
    "https://raw.githubusercontent.com/TorchSpatiotemporal/"
    "multivariate-time-series-data/master"
)
_TSLIB_HF = "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main"
_FORECAST_URLS = {
    "electricity": (
        f"{_LAIGUOKUN}/electricity/electricity.txt.gz",
        f"{_LAIGUOKUN_MIRROR}/electricity/electricity.txt.gz",
        f"{_TSLIB_HF}/electricity/electricity.csv",
    ),
    "traffic": (
        f"{_LAIGUOKUN}/traffic/traffic.txt.gz",
        f"{_LAIGUOKUN_MIRROR}/traffic/traffic.txt.gz",
        f"{_TSLIB_HF}/traffic/traffic.csv",
    ),
    "weather": (
        # Autoformer / Time-Series-Library 21-var weather, then Jena climate.
        f"{_TSLIB_HF}/weather/weather.csv",
        "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip",
    ),
}

_SPEECH_COMMANDS_URLS = (
    "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
    "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
)

_UA = "Mozilla/5.0 (compatible; prepare_timeseries/1.0)"
_SC_RATE = 16_000


def is_timeseries_dataset_name(dataset_name: str) -> bool:
    return str(dataset_name).strip().lower() in DATASET_ALIASES


def list_timeseries_datasets() -> Dict[str, Tuple[str, str]]:
    return dict(DATASET_ALIASES)


def timeseries_root(datadir: Optional[str] = None, cachedir: Optional[str] = None) -> str:
    if datadir:
        return os.path.join(datadir, "timeseries")
    env = os.environ.get("PEBBLETRAIL_DATADIR")
    if env:
        return os.path.join(env, "timeseries")
    try:
        from thepebbletrail_official.paths import DATADIR
        return os.path.join(DATADIR, "timeseries")
    except Exception:
        pass
    if cachedir:
        parent = os.path.dirname(os.path.abspath(cachedir))
        return os.path.join(parent, "timeseries")
    return os.path.abspath(os.path.join(os.getcwd(), "data", "timeseries"))


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _download(url: str, dest: str, timeout: float = 300.0) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    req = Request(url, headers={"User-Agent": _UA})
    with urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
        shutil.copyfileobj(resp, f)
    os.replace(tmp, dest)


def _download_first(urls: Sequence[str], dest: str) -> str:
    errors: List[str] = []
    for url in urls:
        try:
            print(f"  downloading {url}")
            _download(url, dest)
            return url
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            print(f"  failed: {exc}")
    raise RuntimeError("all download URLs failed:\n  " + "\n  ".join(errors))


def _looks_complete(path: str) -> bool:
    return os.path.isfile(path) and os.path.getsize(path) > 0


# ---------------------------------------------------------------------------
# UEA .ts parser + download
# ---------------------------------------------------------------------------

def _parse_uea_ts(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Parse a UEA/UCR multivariate ``.ts`` file into ``(N, T, C)`` and labels."""
    data_started = False
    rows: List[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.lower().startswith("@data"):
                data_started = True
                continue
            if data_started:
                rows.append(s)
    if not rows:
        raise ValueError(f"no @data rows in {path}")

    series: List[np.ndarray] = []
    labels: List[str] = []
    for row in rows:
        parts = row.split(":")
        if len(parts) < 2:
            raise ValueError(f"expected dim:dim:...:label in {path}, got {row[:80]!r}")
        label = parts[-1]
        dim_strs = parts[:-1]
        dims = []
        for d in dim_strs:
            vals = [float("nan") if t in ("?", "") else float(t) for t in d.split(",")]
            dims.append(np.asarray(vals, dtype=np.float32))
        t_len = max(x.shape[0] for x in dims)
        arr = np.full((t_len, len(dims)), np.nan, dtype=np.float32)
        for c, x in enumerate(dims):
            arr[: x.shape[0], c] = x
        series.append(arr)
        labels.append(label)

    t_max = max(s.shape[0] for s in series)
    c_dim = series[0].shape[1]
    out = np.zeros((len(series), t_max, c_dim), dtype=np.float32)
    for i, s in enumerate(series):
        out[i, : s.shape[0]] = np.nan_to_num(s, nan=0.0)
    return out, np.asarray(labels)


def _encode_labels(train_y: np.ndarray, test_y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    classes = sorted(set(train_y.tolist()) | set(test_y.tolist()), key=str)
    mapping = {c: i for i, c in enumerate(classes)}
    tr = np.asarray([mapping[x] for x in train_y], dtype=np.int64)
    te = np.asarray([mapping[x] for x in test_y], dtype=np.int64)
    return tr, te, [str(c) for c in classes]


def _uea_dir(root: str, name: str) -> str:
    return os.path.join(root, "uea", name)


def _uea_ready(root: str, name: str) -> bool:
    d = _uea_dir(root, name)
    return _looks_complete(os.path.join(d, "train.npz")) and _looks_complete(os.path.join(d, "test.npz"))


def _find_ts(extract_dir: str, split: str) -> str:
    split_u = split.upper()
    matches: List[str] = []
    for dirpath, _, files in os.walk(extract_dir):
        for fn in files:
            if fn.endswith(".ts") and split_u in fn.upper():
                matches.append(os.path.join(dirpath, fn))
    if not matches:
        raise FileNotFoundError(f"no *{split}*.ts under {extract_dir}")
    matches.sort(key=len)
    return matches[0]


def download_uea(root: str, name: str, force: bool = False) -> str:
    dest_dir = _uea_dir(root, name)
    if _uea_ready(root, name) and not force:
        print(f"[skip] UEA {name} already at {dest_dir}")
        return dest_dir
    os.makedirs(dest_dir, exist_ok=True)
    zip_path = os.path.join(dest_dir, f"{name}.zip")
    _download_first(_UEA_ZIP_URLS[name], zip_path)
    extract_dir = os.path.join(dest_dir, "_extract")
    if os.path.isdir(extract_dir):
        shutil.rmtree(extract_dir)
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    x_tr, y_tr_raw = _parse_uea_ts(_find_ts(extract_dir, "TRAIN"))
    x_te, y_te_raw = _parse_uea_ts(_find_ts(extract_dir, "TEST"))
    y_tr, y_te, classes = _encode_labels(y_tr_raw, y_te_raw)
    np.savez_compressed(os.path.join(dest_dir, "train.npz"), inputs=x_tr, labels=y_tr)
    np.savez_compressed(os.path.join(dest_dir, "test.npz"), inputs=x_te, labels=y_te)
    meta = {
        "name": name,
        "n_train": int(x_tr.shape[0]),
        "n_test": int(x_te.shape[0]),
        "seq_len": int(x_tr.shape[1]),
        "n_channels": int(x_tr.shape[2]),
        "n_classes": int(len(classes)),
        "classes": classes,
        "task": "classification",
    }
    with open(os.path.join(dest_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    shutil.rmtree(extract_dir, ignore_errors=True)
    print(f"[ok] UEA {name}: train {x_tr.shape} test {x_te.shape} classes {len(classes)}")
    return dest_dir


# ---------------------------------------------------------------------------
# Forecasting CSVs
# ---------------------------------------------------------------------------

def _forecast_csv_path(root: str, name: str) -> str:
    return os.path.join(root, "forecasting", f"{name}.csv")


def _save_numeric_csv(path: str, array: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header = ",".join(f"dim_{i}" for i in range(array.shape[1]))
    np.savetxt(path, array, delimiter=",", header=header, comments="")


def _load_numeric_table(path: str, gzipped: Optional[bool] = None) -> np.ndarray:
    use_gz = path.endswith(".gz") if gzipped is None else gzipped
    if use_gz:
        with gzip.open(path, "rt") as f:
            arr = np.loadtxt(f, delimiter=",", ndmin=2)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        return arr
    import csv
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        raise ValueError(f"empty table {path}")
    start = 0
    try:
        [float(x) for x in rows[0] if str(x).strip() != ""]
    except ValueError:
        start = 1
    data: List[List[float]] = []
    for row in rows[start:]:
        vals: List[float] = []
        for x in row:
            try:
                vals.append(float(x))
            except ValueError:
                continue
        if vals:
            data.append(vals)
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    return arr


def _jena_to_numeric(zip_path: str) -> np.ndarray:
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise RuntimeError(f"no csv in {zip_path}")
        with zf.open(names[0]) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8")
            header = text.readline()
            cols = [c.strip().strip('"') for c in header.split(",")]
            keep = [i for i, c in enumerate(cols) if c.lower() not in ("date time", "date", "time")]
            rows = []
            for line in text:
                parts = line.strip().split(",")
                if len(parts) < len(cols):
                    continue
                try:
                    rows.append([float(parts[i]) for i in keep])
                except ValueError:
                    continue
    return np.asarray(rows, dtype=np.float32)


def download_forecast(root: str, name: str, force: bool = False) -> str:
    dest = _forecast_csv_path(root, name)
    if _looks_complete(dest) and not force:
        print(f"[skip] forecast {name} already at {dest}")
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".download"
    url_used = _download_first(_FORECAST_URLS[name], tmp)
    if url_used.endswith(".zip") or "jena" in url_used.lower():
        arr = _jena_to_numeric(tmp)
        _save_numeric_csv(dest, arr)
        os.remove(tmp)
        print(f"[ok] weather from Jena climate fallback: {arr.shape} (not Autoformer 21-var)")
        return dest
    with open(tmp, "rb") as _fh:
        gzipped = _fh.read(2) == b"\x1f\x8b"
    arr = _load_numeric_table(tmp, gzipped=gzipped)
    _save_numeric_csv(dest, arr)
    if os.path.isfile(tmp):
        os.remove(tmp)
    print(f"[ok] forecast {name}: {arr.shape} -> {dest}")
    return dest


def _forecast_window_starts(lo: int, hi: int, lookback: int, horizon: int) -> np.ndarray:
    """Target times ``t`` for Informer windows in ``[lo, hi)`` (context may start before ``lo``)."""
    start = max(0, lo - lookback)
    last = hi - horizon
    t = start + lookback
    starts: List[int] = []
    while t <= last:
        if t >= lo:
            starts.append(int(t))
        t += 1
    if not starts:
        raise ValueError(
            f"no forecasting windows in [{lo}, {hi}) with lookback={lookback} horizon={horizon}"
        )
    return np.asarray(starts, dtype=np.int32)


class _ForecastWindowTransform:
    """Slice ``(lookback, C)`` / ``(horizon, C)`` windows on access; do not materialize them."""

    def __init__(self, series: np.ndarray, lookback: int, horizon: int):
        self.series = np.ascontiguousarray(series, dtype=np.float32)
        self.lookback = int(lookback)
        self.horizon = int(horizon)

    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        ts = batch["t"]
        if not isinstance(ts, (list, tuple, np.ndarray)):
            ts = [ts]
        lb, hz, series = self.lookback, self.horizon, self.series
        inputs = []
        labels = []
        for t in ts:
            t_i = int(t)
            inputs.append(series[t_i - lb: t_i])
            labels.append(series[t_i: t_i + hz])
        return {"inputs": inputs, "labels": labels}


def _window_forecast(
    series: np.ndarray,
    lookback: int,
    horizon: int,
    seed: int,
    val_frac_of_holdout: float = 0.5,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, Any]]:
    """Informer 70/10/20 split. Returns normalized series + per-split start indices.

    Callers must not stack every window: electricity × horizon 720 is tens of GB if
    materialized, and ``.tolist()`` then OOMs the Slurm CPU cgroup.
    """
    n = int(series.shape[0])
    n_train = int(n * 0.7)
    n_test = int(n * 0.2)
    n_val = n - n_train - n_test
    borders = {
        "train": (0, n_train),
        "validation": (n_train, n_train + n_val),
        "test": (n_train + n_val, n),
    }
    mean = series[:n_train].mean(axis=0, keepdims=True)
    std = series[:n_train].std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    series_n = ((series - mean) / std).astype(np.float32, copy=False)

    starts = {
        split: _forecast_window_starts(lo, hi, lookback, horizon)
        for split, (lo, hi) in borders.items()
    }
    _ = seed
    _ = val_frac_of_holdout
    meta = {
        "n_channels": int(series.shape[1]),
        "lookback": int(lookback),
        "horizon": int(horizon),
        "seq_len": int(lookback),
        "n_train": int(starts["train"].shape[0]),
        "n_validation": int(starts["validation"].shape[0]),
        "n_test": int(starts["test"].shape[0]),
        "task": "forecasting",
    }
    return series_n, starts, meta


def _lazy_forecast_dataset(
    series_n: np.ndarray,
    starts: Dict[str, np.ndarray],
    lookback: int,
    horizon: int,
) -> DatasetDict:
    xform = _ForecastWindowTransform(series_n, lookback, horizon)
    out = DatasetDict()
    for split, ts in starts.items():
        ds = Dataset.from_dict({"t": np.asarray(ts, dtype=np.int32)})
        ds.set_transform(xform)
        out[split] = ds
    out._timeseries_lazy_transform = xform
    return out


def reapply_timeseries_lazy_transform(dataset: DatasetDict) -> DatasetDict:
    """``Dataset.shuffle`` / ``select`` drop ``set_transform``; put the slicer back."""
    xform = getattr(dataset, "_timeseries_lazy_transform", None)
    if xform is None:
        return dataset
    for split in dataset.keys():
        dataset[split].set_transform(xform)
    dataset._timeseries_lazy_transform = xform
    return dataset


# ---------------------------------------------------------------------------
# Speech Commands
# ---------------------------------------------------------------------------

def _sc_raw_dir(root: str) -> str:
    return os.path.join(root, "speech_commands", "v0.02")


def _sc_hf_dir(root: str, subset: str) -> str:
    return os.path.join(root, "speech_commands", f"hf_{subset}")


def _read_wav_mono(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        n_ch = w.getnchannels()
        sw = w.getsampwidth()
        rate = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    if sw != 2:
        raise ValueError(f"expected 16-bit pcm, got sampwidth={sw} in {path}")
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_ch > 1:
        x = x.reshape(-1, n_ch).mean(axis=1)
    if rate != _SC_RATE:
        # linear resample to 16 kHz (clips are 1 s; keeps us dependency-free)
        t_old = np.linspace(0.0, 1.0, num=x.shape[0], endpoint=False)
        t_new = np.linspace(0.0, 1.0, num=int(round(x.shape[0] * _SC_RATE / max(rate, 1))), endpoint=False)
        x = np.interp(t_new, t_old, x).astype(np.float32)
    if x.shape[0] < _SC_RATE:
        x = np.pad(x, (0, _SC_RATE - x.shape[0]))
    elif x.shape[0] > _SC_RATE:
        x = x[:_SC_RATE]
    return x


# ---------------------------------------------------------------------------
# Speech Commands: one int16 array instead of one WAV open per example
# ---------------------------------------------------------------------------
# Reading 4 small WAVs per step from a network file system dominated SC10
# training time (~75% of wall time, GPU ~10% busy). The cache stores every
# 16 kHz mono 16-bit clip, padded/truncated to 1 s, as int16 rows; values are
# identical to ``_read_wav_mono`` (int16 / 32768, zero padding). Clips with any
# other format are not cached and keep the WAV path. Set
# ``PYAROMATICS_NO_WAV_CACHE=1`` to disable.

_WAV_CACHE_NAME = "wav_int16_v1"
_WAV_CACHE: Dict[str, Tuple[np.ndarray, int]] = {}
_WAV_CACHE_LOCK = threading.Lock()


def _read_wav_int16_1s(path: str) -> Optional[np.ndarray]:
    """1 s int16 clip if the WAV is 16 kHz mono 16-bit, else None."""
    with wave.open(path, "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != _SC_RATE:
            return None
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype=np.int16)
    out = np.zeros(_SC_RATE, dtype=np.int16)
    n = min(_SC_RATE, x.shape[0])
    out[:n] = x[:n]
    return out


def _build_wav_cache(hf_dir: str, paths: Sequence[str], n_threads: int = 32) -> Tuple[np.ndarray, List[str]]:
    paths = sorted(set(paths))
    arr = np.zeros((len(paths), _SC_RATE), dtype=np.int16)
    ok = np.zeros(len(paths), dtype=bool)

    def _one(i: int) -> None:
        x = _read_wav_int16_1s(paths[i])
        if x is not None:
            arr[i] = x
            ok[i] = True

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        list(ex.map(_one, range(len(paths))))
    kept = [p for p, k in zip(paths, ok) if k]
    skipped = [p for p, k in zip(paths, ok) if not k]
    arr = arr[ok]
    base = os.path.join(hf_dir, _WAV_CACHE_NAME)
    tmp = f"{base}.tmp{os.getpid()}"
    try:
        with open(tmp + ".npy", "wb") as f:
            np.save(f, arr)
        with open(tmp + ".txt", "w", encoding="utf-8") as f:
            f.write("".join(f"+{p}\n" for p in kept) + "".join(f"-{p}\n" for p in skipped))
        # paths first, then array: a reader that sees the .npy also sees the matching .txt
        os.replace(tmp + ".txt", base + ".txt")
        os.replace(tmp + ".npy", base + ".npy")
    except OSError as e:  # read-only data dir: keep the in-memory cache only
        print(f"[warn] could not write WAV cache in {hf_dir}: {e}")
        for ext in (".npy", ".txt"):
            if os.path.exists(tmp + ext):
                os.remove(tmp + ext)
    return arr, kept


def load_wav_cache(hf_dir: str, dataset: DatasetDict) -> int:
    """Load (or build once) the int16 cache for ``dataset`` and register it for the collator.

    Returns the number of cached clips (0 when disabled)."""
    if os.environ.get("PYAROMATICS_NO_WAV_CACHE", "0") not in ("", "0"):
        return 0
    want = set()
    for split in dataset.values():
        if "audio_path" in split.column_names:
            want.update(split["audio_path"])
    if not want:
        return 0
    base = os.path.join(hf_dir, _WAV_CACHE_NAME)
    arr = kept = None
    if os.path.isfile(base + ".npy") and os.path.isfile(base + ".txt"):
        with open(base + ".txt", "r", encoding="utf-8") as f:
            lines = [ln for ln in f.read().split("\n") if ln]
        kept = [ln[1:] for ln in lines if ln[0] == "+"]
        known = {ln[1:] for ln in lines}
        arr = np.load(base + ".npy")
        if arr.shape != (len(kept), _SC_RATE) or not want.issubset(known):
            arr = kept = None  # stale or partial: rebuild
    if arr is None:
        import time
        t0 = time.time()
        arr, kept = _build_wav_cache(hf_dir, want)
        print(f"[ok] built WAV cache {base}.npy: {len(kept)} clips in {time.time() - t0:.0f} s")
    with _WAV_CACHE_LOCK:
        for i, p in enumerate(kept):
            _WAV_CACHE[p] = (arr, i)
    return len(kept)


def _cached_wav(path: str) -> Optional[np.ndarray]:
    hit = _WAV_CACHE.get(path)
    if hit is None:
        return None
    arr, i = hit
    return arr[i].astype(np.float32) / 32768.0


def _sc_label_folders(raw_dir: str) -> List[str]:
    skip = {"_background_noise_"}
    names = []
    for fn in sorted(os.listdir(raw_dir)):
        p = os.path.join(raw_dir, fn)
        if os.path.isdir(p) and fn not in skip and not fn.startswith("."):
            names.append(fn)
    return names


def _load_list(path: str) -> set:
    if not os.path.isfile(path):
        return set()
    with open(path, "r", encoding="utf-8") as f:
        return {ln.strip().replace("\\", "/") for ln in f if ln.strip()}


def _sc_tar_members(tar: tarfile.TarFile, labels: Sequence[str]):
    keep_top = set(labels) | {"validation_list.txt", "testing_list.txt", "LICENSE"}
    for member in tar.getmembers():
        name = member.name.replace("\\", "/").lstrip("./")
        if not name:
            continue
        if name.split("/")[0] in keep_top:
            yield member


def download_speech_commands(
    root: str,
    force: bool = False,
    labels: Optional[Sequence[str]] = None,
) -> str:
    """Extract Speech Commands under ``DATADIR/timeseries``. Default: SC10 keywords only."""
    labels = list(labels) if labels is not None else list(SC10_LABELS)
    raw_dir = _sc_raw_dir(root)
    home = os.path.join(root, "speech_commands")
    marker = os.path.join(raw_dir, ".extracted")
    if os.path.isfile(marker) and not force:
        print(f"[skip] Speech Commands already extracted at {raw_dir}")
        return raw_dir
    os.makedirs(home, exist_ok=True)
    tar_path = os.path.join(home, "speech_commands_v0.02.tar.gz")
    _download_first(_SPEECH_COMMANDS_URLS, tar_path)
    if os.path.isdir(raw_dir) and force:
        shutil.rmtree(raw_dir)
    os.makedirs(raw_dir, exist_ok=True)
    print(
        f"  extracting Speech Commands SC10 only ({len(labels)} keywords, not 35-class) "
        f"into {raw_dir}"
    )
    try:
        with tarfile.open(tar_path, "r:gz") as tar:
            members = list(_sc_tar_members(tar, labels))
            tar.extractall(raw_dir, members=members)
    except OSError as exc:
        if getattr(exc, "errno", None) == 122:
            raise RuntimeError(
                "Disk quota exceeded extracting Speech Commands. "
                "Delete the 2.3 GB tar and the partial v0.02 tree, then re-run "
                "(SC10-only extract, tar is removed afterwards):\n"
                f"  rm -rf {home}\n"
                "  python prepare_timeseries.py --only sc10"
            ) from exc
        raise
    try:
        os.remove(tar_path)
        print(f"  removed {tar_path} after extract")
    except OSError as exc:
        print(f"  warning: could not remove tar ({exc})")
    with open(marker, "w", encoding="utf-8") as f:
        f.write("sc10\n")
    print(f"[ok] Speech Commands extracted to {raw_dir}")
    return raw_dir


def _build_speech_index(root: str, subset: str, force: bool = False) -> str:
    """Write a path+label DatasetDict (wavs stay on disk)."""
    out_dir = _sc_hf_dir(root, subset)
    if os.path.isfile(os.path.join(out_dir, "dataset_dict.json")) and not force:
        print(f"[skip] Speech Commands index {out_dir}")
        return out_dir
    raw_dir = download_speech_commands(root, force=False)
    labels = list(SC10_LABELS) if subset == "speech_commands10" else _sc_label_folders(raw_dir)
    label_to_id = {n: i for i, n in enumerate(labels)}
    val_set = _load_list(os.path.join(raw_dir, "validation_list.txt"))
    test_set = _load_list(os.path.join(raw_dir, "testing_list.txt"))

    splits: Dict[str, Dict[str, List]] = {
        k: {"audio_path": [], "labels": []} for k in ("train", "validation", "test")
    }
    for lab in labels:
        folder = os.path.join(raw_dir, lab)
        if not os.path.isdir(folder):
            continue
        for fn in os.listdir(folder):
            if not fn.lower().endswith(".wav"):
                continue
            rel = f"{lab}/{fn}".replace("\\", "/")
            wav_path = os.path.join(folder, fn)
            if rel in test_set:
                dest = "test"
            elif rel in val_set:
                dest = "validation"
            else:
                dest = "train"
            splits[dest]["audio_path"].append(wav_path)
            splits[dest]["labels"].append(int(label_to_id[lab]))

    dsd = DatasetDict({k: Dataset.from_dict(v) for k, v in splits.items() if v["labels"]})
    os.makedirs(out_dir, exist_ok=True)
    dsd.save_to_disk(out_dir)
    meta = {
        "name": subset,
        "n_channels": 1,
        "seq_len": _SC_RATE,
        "n_classes": len(labels),
        "classes": labels,
        "task": "classification",
        "n_train": len(splits["train"]["labels"]),
        "n_validation": len(splits["validation"]["labels"]),
        "n_test": len(splits["test"]["labels"]),
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(
        f"[ok] Speech Commands {subset}: "
        f"train={meta['n_train']} val={meta['n_validation']} test={meta['n_test']}"
    )
    return out_dir


# ---------------------------------------------------------------------------
# Download orchestrator
# ---------------------------------------------------------------------------

def download_timeseries_datasets(
    datadir: str,
    names: Optional[Sequence[str]] = None,
    force: bool = False,
    skip_speech: bool = False,
) -> Dict[str, str]:
    """Download Table A + Table B + Speech Commands into ``$DATADIR/timeseries``."""
    root = timeseries_root(datadir=datadir)
    os.makedirs(root, exist_ok=True)
    wanted = set(names) if names else None
    done: Dict[str, str] = {}
    errors: List[str] = []

    def want(kind: str, name: str) -> bool:
        if wanted is None:
            return True
        aliases = [k for k, (g, n) in DATASET_ALIASES.items() if g == kind and n == name]
        return name in wanted or any(a in wanted for a in aliases)

    def _try(label: str, fn) -> None:
        try:
            done[label] = fn()
        except Exception as exc:
            errors.append(f"{label}: {exc}")
            print(f"[error] {label}: {exc}")

    for uea in UEA_TABLE_A:
        if want("uea", uea):
            _try(uea, lambda n=uea: download_uea(root, n, force=force))
    for fc in FORECAST_TABLE_B:
        if want("forecast", fc):
            _try(fc, lambda n=fc: download_forecast(root, n, force=force))
    want_sc10 = (not skip_speech) and (
        wanted is None
        or want("speech", "speech_commands10")
        or want("speech", "speech_commands")
    )
    want_sc35 = (
        not skip_speech
        and wanted is not None
        and (
            "speechcommands" in {n.lower() for n in wanted}
            or "speechcommands35" in {n.lower() for n in wanted}
        )
    )
    if want_sc10:
        def _speech() -> str:
            labs = None if want_sc35 else list(SC10_LABELS)
            download_speech_commands(root, force=force, labels=labs)
            if want_sc35:
                done["speech_commands"] = _build_speech_index(
                    root, "speech_commands", force=force,
                )
            return _build_speech_index(root, "speech_commands10", force=force)

        _try("speech_commands10", _speech)

    ready_path = os.path.join(root, ".ready.json")
    try:
        with open(ready_path, "w", encoding="utf-8") as f:
            json.dump({"root": root, "datasets": sorted(done), "errors": errors}, f, indent=2)
    except OSError as exc:
        print(f"[warn] could not write {ready_path}: {exc}")
    print(f"timeseries root: {root}")
    if errors:
        raise RuntimeError(
            "some timeseries downloads failed:\n  " + "\n  ".join(errors)
        )
    return done


# ---------------------------------------------------------------------------
# Loaders for get_dataset
# ---------------------------------------------------------------------------

def _npz_split_to_dataset(npz_path: str) -> Dataset:
    blob = np.load(npz_path)
    inputs = blob["inputs"].astype(np.float32)
    labels = blob["labels"].astype(np.int64)
    return Dataset.from_dict({
        "inputs": inputs.tolist(),
        "labels": labels.tolist(),
    })


def _classification_with_val(train: Dataset, test: Dataset, seed: int, val_frac: float = 0.1) -> DatasetDict:
    n = len(train)
    n_val = max(1, int(round(n * val_frac)))
    split = train.train_test_split(test_size=n_val, seed=seed, shuffle=True)
    return DatasetDict({
        "train": split["train"],
        "validation": split["test"],
        "test": test,
    })


def _missing_msg(kind: str, name: str, root: str) -> str:
    return (
        f"Timeseries dataset {name!r} is not on disk at {root}. "
        f"Run: python prepare_timeseries.py"
    )


def get_timeseries_dataset(
    dataset_name: str,
    seed: int = 42,
    notes: str = "",
    cachedir: Optional[str] = None,
    datadir: Optional[str] = None,
) -> Tuple[DatasetDict, Dict[str, Any]]:
    key = str(dataset_name).strip().lower()
    if key not in DATASET_ALIASES:
        raise ValueError(f"Unknown timeseries dataset {dataset_name!r}")
    kind, name = DATASET_ALIASES[key]
    root = timeseries_root(datadir=datadir, cachedir=cachedir)
    lookback = str2val(notes, "lookback", default=96, output_type=int)
    horizon = str2val(notes, "horizon", default=96, output_type=int)

    if kind == "uea":
        if not _uea_ready(root, name):
            raise FileNotFoundError(_missing_msg(kind, name, _uea_dir(root, name)))
        meta_path = os.path.join(_uea_dir(root, name), "meta.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        train = _npz_split_to_dataset(os.path.join(_uea_dir(root, name), "train.npz"))
        test = _npz_split_to_dataset(os.path.join(_uea_dir(root, name), "test.npz"))
        dataset = _classification_with_val(train, test, seed=seed)
        n_channels = int(meta["n_channels"])
        seq_len = int(meta["seq_len"])
        n_outputs = int(meta["n_classes"])
        task = "classification"

    elif kind == "forecast":
        csv_path = _forecast_csv_path(root, name)
        if not _looks_complete(csv_path):
            raise FileNotFoundError(_missing_msg(kind, name, csv_path))
        series = _load_numeric_table(csv_path)
        series_n, starts, meta = _window_forecast(
            series, lookback=lookback, horizon=horizon, seed=seed,
        )
        dataset = _lazy_forecast_dataset(series_n, starts, lookback, horizon)
        n_channels = int(meta["n_channels"])
        seq_len = int(lookback)
        n_outputs = int(horizon * n_channels)
        task = "forecasting"

    else:
        subset = name
        hf_dir = _sc_hf_dir(root, subset)
        if not os.path.isfile(os.path.join(hf_dir, "dataset_dict.json")):
            if os.path.isfile(os.path.join(_sc_raw_dir(root), ".extracted")):
                _build_speech_index(root, subset, force=False)
            else:
                raise FileNotFoundError(_missing_msg(kind, name, hf_dir))
        dataset = load_from_disk(hf_dir)
        load_wav_cache(hf_dir, dataset)
        meta_path = os.path.join(hf_dir, "meta.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        n_channels = 1
        seq_len = int(meta.get("seq_len", _SC_RATE))
        n_outputs = int(meta["n_classes"])
        task = "classification"

    data_config = {
        "eval_strategy": "epoch",
        "eval_steps": 1,
        "neftune": None,
        "label_smoothing_factor": 0.0,
        "early_stopping_patience": 10 if task == "classification" else 5,
        "lr_scheduler_type": "constant",
        "max_seq_length": seq_len,
        "synthvocab": None,
        "modality": "timeseries",
        "task": task,
        "n_channels": n_channels,
        "n_outputs": n_outputs,
        "num_labels": n_outputs if task == "classification" else n_channels,
        "lookback": lookback,
        "horizon": horizon if task == "forecasting" else 0,
        "dataset_kind": kind,
        "dataset_canonical": name,
    }
    return dataset, data_config


# ---------------------------------------------------------------------------
# Collator, metrics, model wrapper (so train.py can stay a causal-LM trainer)
# ---------------------------------------------------------------------------

class TimeSeriesCollator:
    """Pad ``inputs`` to ``(B, T, C)`` and stack labels."""

    def __init__(self, pad_value: float = 0.0):
        self.pad_value = float(pad_value)

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        import torch
        xs = []
        for ex in batch:
            if "audio_path" in ex and ex["audio_path"]:
                wav = _cached_wav(ex["audio_path"])
                if wav is None:
                    wav = _read_wav_mono(ex["audio_path"])
                xs.append(torch.as_tensor(wav, dtype=torch.float32).unsqueeze(-1))
            else:
                xs.append(torch.as_tensor(ex["inputs"], dtype=torch.float32))
        if xs[0].ndim == 1:
            xs = [x.unsqueeze(-1) for x in xs]
        max_t = max(x.shape[0] for x in xs)
        c = xs[0].shape[-1]
        inputs = xs[0].new_full((len(xs), max_t, c), self.pad_value)
        attention_mask = torch.zeros(len(xs), max_t, dtype=torch.long)
        for i, x in enumerate(xs):
            t = x.shape[0]
            inputs[i, :t] = x
            attention_mask[i, :t] = 1
        labels = [ex["labels"] for ex in batch]
        lab0 = torch.as_tensor(labels[0])
        if lab0.ndim == 0:
            labels_t = torch.as_tensor(labels, dtype=torch.long)
        else:
            labels_t = torch.stack([torch.as_tensor(y, dtype=torch.float32) for y in labels])
        return {
            "inputs": inputs,
            "attention_mask": attention_mask,
            "labels": labels_t,
        }


def _eval_pred_to_numpy_pair(eval_pred):
    """Unpack ``EvalPrediction`` or ``(preds, labels)`` to CPU NumPy (or ``None``)."""
    if eval_pred is None:
        preds = labels = None
    elif hasattr(eval_pred, "predictions"):
        preds, labels = eval_pred.predictions, eval_pred.label_ids
    else:
        preds, labels = eval_pred

    def _to_numpy(x):
        if x is None:
            return None
        if hasattr(x, "detach"):
            x = x.detach().cpu().numpy()
        return np.asarray(x)

    return _to_numpy(preds), _to_numpy(labels)


def timeseries_compute_metrics(data_config: Dict[str, Any]):
    """HF ``compute_metrics`` for timeseries.

    Signature is ``(eval_pred, compute_result=True)`` so it works with
    ``batch_eval_metrics`` / ``TimeseriesEvalTrainer`` (per-batch, then
    finalize) and without it (a single full-eval call). Default ``True``
    keeps the full-eval path returning metrics in one call. Finalize may
    pass empty preds after the last batch was not marked ``end_of_dataloader``.
    """
    task = data_config.get("task")
    state = {"n": 0, "correct": 0, "sse": 0.0, "sae": 0.0}

    def _reset():
        state["n"] = 0
        state["correct"] = 0
        state["sse"] = 0.0
        state["sae"] = 0.0

    def _cls(eval_pred, compute_result=True):
        logits, labels = _eval_pred_to_numpy_pair(eval_pred)
        if logits is not None and labels is not None:
            match = np.argmax(logits, axis=-1) == labels
            state["correct"] += int(np.sum(match))
            state["n"] += int(match.size)
        if not compute_result:
            return {}
        n = state["n"]
        acc = float(state["correct"] / n) if n else 0.0
        _reset()
        return {"accuracy": acc}

    def _fc(eval_pred, compute_result=True):
        preds, labels = _eval_pred_to_numpy_pair(eval_pred)
        if preds is not None and labels is not None:
            err = np.asarray(preds, dtype=np.float64) - np.asarray(labels, dtype=np.float64)
            state["sse"] += float(np.sum(err ** 2))
            state["sae"] += float(np.sum(np.abs(err)))
            state["n"] += int(err.size)
        if not compute_result:
            return {}
        n = state["n"]
        out = (
            {"mse": float(state["sse"] / n), "mae": float(state["sae"] / n)}
            if n else {"mse": 0.0, "mae": 0.0}
        )
        _reset()
        return out

    return _cls if task == "classification" else _fc


def _tensor_storage_id(tensor):
    """Identity of a tensor's storage so tied / aliased weights can be de-duplicated."""
    try:
        storage = tensor.untyped_storage()
        return (
            storage.data_ptr(),
            tensor.storage_offset(),
            tensor.numel(),
            tuple(tensor.shape),
            str(tensor.dtype),
        )
    except Exception:
        return id(tensor)


def _unique_storage_state_dict(state_dict):
    """Drop later keys that share storage with an earlier one (safetensors-safe)."""
    if not state_dict:
        return state_dict
    seen = set()
    unique = state_dict.__class__()
    for key, tensor in state_dict.items():
        ident = _tensor_storage_id(tensor)
        if ident in seen:
            continue
        seen.add(ident)
        unique[key] = tensor
    return unique if len(unique) != len(state_dict) else state_dict


def wrap_causal_lm_for_timeseries(model, data_config: Dict[str, Any]):
    """Linear ``C -> d`` then the causal-LM backbone via ``inputs_embeds``."""
    import torch.nn as nn

    def inner_seq_model(backbone):
        inner = getattr(backbone, "model", None)
        if inner is not None and hasattr(inner, "forward") and not isinstance(inner, nn.Embedding):
            return inner
        if hasattr(backbone, "transformer"):
            return backbone.transformer
        return backbone

    class TimeSeriesWrapper(nn.Module):
        # HF Trainer ``_load_best_model`` / ``_issue_warnings_after_load`` assume PreTrainedModel.
        _keys_to_ignore_on_save = None
        _keys_to_ignore_on_load_missing = None
        _keys_to_ignore_on_load_unexpected = None

        def __init__(
            self,
            backbone,
            n_channels: int,
            n_outputs: int,
            task: str,
            hidden_size: int,
            horizon: int = 0,
            n_target_channels: int = 0,
        ):
            super().__init__()
            self.backbone = backbone
            self.config = getattr(backbone, "config", None)
            self.task = task
            self.horizon = int(horizon)
            self.n_target_channels = int(n_target_channels) or n_outputs
            try:
                bb_dtype = next(backbone.parameters()).dtype
            except StopIteration:
                bb_dtype = None
            linear_kw = {"dtype": bb_dtype} if bb_dtype is not None else {}
            self.in_proj = nn.Linear(n_channels, hidden_size, **linear_kw)
            if task == "classification":
                self.head = nn.Linear(hidden_size, n_outputs, **linear_kw)
            else:
                self.head = nn.Linear(hidden_size, self.horizon * self.n_target_channels, **linear_kw)

        @property
        def _inner(self):
            # Alias of ``backbone.model`` / ``transformer``. A registered child
            # would duplicate every weight in ``state_dict`` and crash safetensors.
            return inner_seq_model(self.backbone)

        def state_dict(self, *args, **kwargs):
            sd = super().state_dict(*args, **kwargs)
            unique = _unique_storage_state_dict(sd)
            if unique is sd:
                return sd
            dest = kwargs.get("destination")
            if dest is None and args and isinstance(args[0], dict):
                dest = args[0]
            if dest is sd:
                sd.clear()
                sd.update(unique)
                return sd
            return unique

        def save_pretrained(self, save_directory, state_dict=None, safe_serialization=True, **kwargs):
            os.makedirs(save_directory, exist_ok=True)
            if state_dict is None:
                state_dict = self.state_dict()
            else:
                state_dict = _unique_storage_state_dict(state_dict)
            if safe_serialization:
                from safetensors.torch import save_file
                save_file(
                    state_dict,
                    os.path.join(save_directory, "model.safetensors"),
                    metadata={"format": "pt"},
                )
            else:
                import torch
                torch.save(state_dict, os.path.join(save_directory, "pytorch_model.bin"))
            cfg = getattr(self, "config", None)
            if cfg is not None and hasattr(cfg, "save_pretrained"):
                cfg.save_pretrained(save_directory)

        def gradient_checkpointing_enable(self, **kwargs):
            fn = getattr(self.backbone, "gradient_checkpointing_enable", None)
            if callable(fn):
                fn(**kwargs)

        def gradient_checkpointing_disable(self):
            fn = getattr(self.backbone, "gradient_checkpointing_disable", None)
            if callable(fn):
                fn()

        def num_parameters(self, only_trainable: bool = False, **kwargs) -> int:
            return sum(p.numel() for p in self.parameters() if (p.requires_grad or not only_trainable))

        def tie_weights(self):
            fn = getattr(self.backbone, "tie_weights", None)
            if callable(fn):
                fn()

        def forward(self, inputs=None, labels=None, attention_mask=None, input_ids=None, **kwargs):
            if inputs is None:
                raise ValueError("TimeSeriesWrapper expects float ``inputs`` of shape (B, T, C)")
            if inputs.ndim == 2:
                inputs = inputs.unsqueeze(-1)
            if inputs.dtype != self.in_proj.weight.dtype:
                inputs = inputs.to(dtype=self.in_proj.weight.dtype)
            hidden = self.in_proj(inputs)
            try:
                inner_dtype = next(self._inner.parameters()).dtype
            except StopIteration:
                inner_dtype = hidden.dtype
            if hidden.dtype != inner_dtype:
                hidden = hidden.to(dtype=inner_dtype)
            inner_kwargs = {"inputs_embeds": hidden, "use_cache": False}
            if attention_mask is not None:
                inner_kwargs["attention_mask"] = attention_mask
            try:
                out = self._inner(**inner_kwargs)
            except TypeError:
                inner_kwargs.pop("use_cache", None)
                out = self._inner(**inner_kwargs)
            h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            if h.dtype != self.head.weight.dtype:
                h = h.to(dtype=self.head.weight.dtype)
            if attention_mask is None:
                pooled = h.mean(dim=1)
            else:
                mask = attention_mask.unsqueeze(-1).to(h.dtype)
                pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            loss = None
            if self.task == "classification":
                logits = self.head(pooled)
                if labels is not None:
                    loss = nn.functional.cross_entropy(logits, labels.long())
            else:
                pred = self.head(pooled)
                b = pred.shape[0]
                logits = pred.view(b, self.horizon, self.n_target_channels)
                if labels is not None:
                    loss = nn.functional.mse_loss(logits, labels.float())
            return {"loss": loss, "logits": logits}

    hidden = int(
        getattr(model.config, "hidden_size", None)
        or getattr(model.config, "n_embd", None)
        or getattr(model.config, "d_model", 128)
    )
    task = data_config["task"]
    return TimeSeriesWrapper(
        backbone=model,
        n_channels=int(data_config["n_channels"]),
        n_outputs=int(data_config["n_outputs"]),
        task=task,
        hidden_size=hidden,
        horizon=int(data_config.get("horizon") or 0),
        n_target_channels=int(data_config.get("num_labels") or data_config.get("n_channels") or 1),
    )
