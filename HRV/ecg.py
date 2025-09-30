"""ECG preprocessing utilities for deriving RR intervals."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np


def rr_from_ecg_signal(
    ecg_signal: Iterable[float],
    *,
    sampling_rate: float = 200.0,
    minimum_rr_ms: float | None = None,
    maximum_rr_ms: float | None = None,
) -> np.ndarray:
    """Convert an ECG signal into RR intervals using NeuroKit2 peak detection.

    Parameters
    ----------
    ecg_signal:
        Iterable of ECG samples (raw or prefiltered). The data should already be
        cleaned to remove gross artefacts.
    sampling_rate:
        Sampling frequency of the ECG signal in Hertz. Defaults to 200 Hz based on
        the project brief.
    minimum_rr_ms, maximum_rr_ms:
        Optional guards for pruning physiologically implausible RR intervals in
        milliseconds. Intervals outside the open interval are discarded. If both
        bounds are ``None`` (default) no pruning is performed.

    Returns
    -------
    numpy.ndarray
        RR intervals in milliseconds derived from successive R peaks.
    """

    try:
        import neurokit2 as nk
    except ImportError as exc:  # pragma: no cover - defensive for optional dependency
        raise ImportError(
            "neurokit2 is required for RR extraction from ECG. Install with 'pip install neurokit2'."
        ) from exc

    signal = np.asarray(ecg_signal, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError("ECG signal must be one-dimensional")
    if signal.size < 2:
        raise ValueError("ECG signal must contain at least two samples")
    if sampling_rate <= 0:
        raise ValueError("sampling_rate must be positive")

    _, info = nk.ecg_peaks(signal, sampling_rate=sampling_rate)
    r_peaks: np.ndarray | None = info.get("ECG_R_Peaks")
    if r_peaks is None or r_peaks.size < 2:
        raise ValueError("Unable to detect at least two R peaks in ECG signal")

    rr_ms = np.diff(r_peaks.astype(np.float64)) / sampling_rate * 1000.0

    if minimum_rr_ms is not None or maximum_rr_ms is not None:
        mask = np.ones(rr_ms.shape, dtype=bool)
        if minimum_rr_ms is not None:
            mask &= rr_ms > minimum_rr_ms
        if maximum_rr_ms is not None:
            mask &= rr_ms < maximum_rr_ms
        rr_ms = rr_ms[mask]
        if rr_ms.size == 0:
            raise ValueError("All RR intervals were filtered out by the provided bounds")

    return rr_ms


def rr_from_ecg_file(path: Path, *, sampling_rate: float = 200.0, **kwargs) -> np.ndarray:
    """Load an ECG signal from ``.npy`` and derive RR intervals."""

    if path.suffix.lower() != ".npy":
        raise ValueError("Expected an ECG signal stored as .npy (NumPy binary) file")

    signal = np.load(path)
    return rr_from_ecg_signal(signal, sampling_rate=sampling_rate, **kwargs)


# __all__ = ["rr_from_ecg_signal", "rr_from_ecg_file"]
