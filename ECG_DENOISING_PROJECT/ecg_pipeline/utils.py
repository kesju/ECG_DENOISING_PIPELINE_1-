# util functions not using index_map

import neurokit2 as nk
import numpy as np
from typing import Tuple, Dict, Any, cast


#  -----------------------------
# Step 2: Filter
# -----------------------------
def filter_ecg(x: np.ndarray, fs: int, method: str, ftype: str, lowcut: float | None, highcut: float | None, order: int) -> np.ndarray:
    """Filter with NeuroKit2 if requested/available, SciPy Butterworth is not implemented. Length preserved."""
    x = np.asarray(x, dtype=float)
    if not len(x):
        return x.copy()

    try:
        import neurokit2 as nk  # type: ignore
        
        if ftype == "highpass":
            y = nk.signal_filter(x, sampling_rate=fs, highcut=None, lowcut=lowcut, method="butterworth", order=order)
        else:
            y = nk.signal_filter(x, sampling_rate=fs, highcut=highcut, lowcut=lowcut, method="butterworth", order=order)
        return np.asarray(y, dtype=float)
    except Exception:
        print("Error in filtering, returning original signal.")
        y = x.copy()
        return np.asarray(y, dtype=float)


def get_rpeaks(ecg_signal: np.ndarray, fs: int = 200, correct_artifacts: bool = False
               ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect R-peaks with NeuroKit2 and return:
      - rpeaks_samples: np.ndarray[int] of sample indices
      - rpeaks_seconds: np.ndarray[float] of times in seconds

    Raises:
        ValueError: if 'ECG_R_Peaks' is missing or empty.
    """
    _, rpeaks_info = nk.ecg_peaks(ecg_signal, sampling_rate=fs, correct_artifacts=correct_artifacts)

    # teach Pylance the right types
    rpeaks_info = cast(Dict[str, Any], rpeaks_info)
    rpeaks_samples = np.asarray(
        cast(list[int] | np.ndarray, rpeaks_info.get("ECG_R_Peaks", [])),
        dtype=int
    )

    if rpeaks_samples.size == 0:
        raise ValueError("No R-peaks found (ECG_R_Peaks is missing or empty).")

    rpeaks_seconds = rpeaks_samples / float(fs)
    return rpeaks_samples, rpeaks_seconds


from pathlib import Path
from dataclasses import is_dataclass, asdict
import json, pprint
from typing import Dict, List, Tuple
Interval = Tuple[int, int]

def _human_size(n: int) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.2f} {unit}"
        n /= 1024

def convert_seconds_to_hms(total_seconds):
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    return hours, minutes, seconds


def friendly_print_paths(ecg_path: Path, gaps_path: Path, cfg_path: Path) -> None:
    def info(p: Path) -> str:
        p = Path(p)
        exists = p.exists()
        size = _human_size(p.stat().st_size) if exists else "—"
        status = "OK" if exists else "MISSING"
        return f"{p.as_posix()}  [{status}]  {size}"
    print("📄 ECG file:   ", info(ecg_path))
    print("🧩 Gaps file:  ", info(gaps_path))
    print("⚙️  Config file:", info(cfg_path))

def friendly_print_cfg(cfg_obj) -> None:
    data = asdict(cfg_obj) if is_dataclass(cfg_obj) else (
        vars(cfg_obj) if hasattr(cfg_obj, "__dict__") and not isinstance(cfg_obj, dict) else cfg_obj
    )
    print("🔧 Config:")
    try:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    except TypeError:
        pprint.pprint(data, width=100, sort_dicts=False)

def print_intervals_dict(name: str, d: Dict[str, List[Interval]]) -> None:
    print(f"{name}:")
    for k, intervals in d.items():
        print(f"  {k}:")
        for (s, e) in intervals:
            print(f"    ({s}, {e})")
    print()
    