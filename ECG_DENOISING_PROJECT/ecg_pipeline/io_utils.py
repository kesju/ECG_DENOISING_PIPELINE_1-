from __future__ import annotations
from typing import Union, Optional, Dict, List
import json
from pathlib import Path
import numpy as np
import os

try:
    import h5py
except Exception:  # pragma: no cover - optional dependency
    h5py = None  # type: ignore

from .index_map import Interval, normalize_intervals

def zive_read_file_1ch(path: Union[str, Path]) -> np.ndarray:
    """Load a single-channel ECG file stored as big-endian 32-bit integers."""
    with open(os.fspath(path), "rb") as f:
        raw = np.fromfile(f, dtype=">i4")
    if raw.size == 0:
        raise ValueError(f"File '{path}' is empty or not a valid ZIVE binary.")

    # Do scaling in float to avoid int32 overflow in intermediate ops
    rawf = raw.astype(np.float64, copy=False)

    adc_max = 0x800000  # 2^23
    vref = 2.5
    scaled = (rawf - adc_max / 2) * 2 * vref / adc_max / 3.5 * 1000.0
    return scaled - float(scaled.mean())


def _top_level_kinds(f: h5py.File) -> Dict[str, str]:
    """Map each top-level name to its HDF5 kind: 'dataset', 'group', or 'datatype'."""
    kinds: Dict[str, str] = {}
    for name in f.keys():
        cls = f.get(name, getclass=True)  # returns class without opening the object
        if cls is h5py.Dataset:
            kinds[name] = "dataset"
        elif cls is h5py.Group:
            kinds[name] = "group"
        else:
            kinds[name] = "datatype"
    return kinds


def _load_hdf5_dataset(path: Union[str, Path], key: Optional[str] = "dataset") -> np.ndarray:
    """
    Strict TOP-LEVEL rule:
      1) If `key` exists at top level and is a dataset -> load it.
         If `key` exists but is a group/datatype -> TypeError.
      2) Else require EXACTLY ONE top-level dataset (groups ignored) -> load it.
      3) Otherwise -> ValueError.
    """
    if h5py is None:
        raise ImportError("h5py is required to read HDF5 ECG files. Install h5py to use this feature.")

    with h5py.File(os.fspath(path), "r") as f:
        kinds = _top_level_kinds(f)

        if key is not None and key in kinds:
            kind = kinds[key]
            if kind != "dataset":
                raise TypeError(f"Top-level '{key}' in '{path}' is {kind!r}, not a dataset.")
            arr = f[key][()]  # read entire dataset
        else:
            top_ds_names = [n for n, k in kinds.items() if k == "dataset"]
            if len(top_ds_names) != 1:
                entries = ", ".join(f"{n}({k})" for n, k in kinds.items())
                raise ValueError(
                    "HDF5 must contain exactly one top-level dataset when no valid key is provided. "
                    f"Top-level entries: {entries or '<none>'}"
                )
            arr = f[top_ds_names[0]][()]

    return np.asarray(arr)


def load_ecg_npy(path: Union[str, Path]) -> np.ndarray:
    """Load ECG data from .npy, .h5/.hdf5, or custom ZIVE binary and return a 1-D float64 array."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"ECG file not found: {p}")

    ext = p.suffix.lower()
    if ext == ".npy":
        data = np.load(os.fspath(p))
    elif ext in (".h5", ".hdf5"):
        data = _load_hdf5_dataset(p)
    elif len(ext) == 4 and ext[1:].isdigit():  # your custom numeric extension rule
        data = zive_read_file_1ch(p)
    else:
        raise ValueError(f"Unsupported ECG file extension '{ext or '<none>'}'.")

    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D ECG signal in '{p}', got shape {arr.shape}.")
    return arr

def parse_intervals_from_lines(lines: List[str]) -> List[Interval]:
    out = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if ln.startswith("#"):
            continue
        parts = ln.replace(",", " ").split()
        if len(parts) >= 2:
            try:
                a = int(float(parts[0]))
                b = int(float(parts[1]))
                if a > b:
                    a, b = b, a
                out.append((a, b))
            except Exception:
                pass
    return out

def load_intervals(path: Union[str, Path], length: int | None = None) -> List[Interval]:
    p = Path(path)
    if p.suffix.lower() in {".json", ".js"}:
        data = json.loads(p.read_text(encoding="utf-8"))
        spans = [(int(a), int(b)) for (a, b) in data]
    else:
        # try plaintext
        spans = parse_intervals_from_lines(p.read_text(encoding="utf-8").splitlines())
    if length is not None:
        spans = normalize_intervals(spans, length)
    return spans

def save_intervals_json(spans: List[Interval], path: Union[str, Path]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([[int(a), int(b)] for (a, b) in spans], f, ensure_ascii=False, indent=2)

def save_numpy_array(x: np.ndarray, path: Union[str, Path]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.save(str(path), x)
