"""Core HRV metric calculations for clean RR interval sequences."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class HRVMetrics:
    """Container for the most common time-domain HRV metrics."""

    sdnn: float
    rmssd: float
    pnn50: float
    stress_index: float


def _to_numpy(rr_intervals: Iterable[int]) -> np.ndarray:
    rr_array = np.asarray(list(rr_intervals), dtype=np.float64)
    if rr_array.ndim != 1:
        raise ValueError("RR intervals must be a one-dimensional sequence")
    if rr_array.size < 2:
        raise ValueError("At least two RR intervals are required")
    return rr_array


def compute_hrv_metrics(rr_intervals: Iterable[int], *, bin_width: float = 50.0) -> HRVMetrics:
    """Compute standard HRV metrics for a sequence of clean RR intervals."""

    rr = _to_numpy(rr_intervals)

    mean_rr = np.mean(rr)
    sdnn = float(np.sqrt(np.sum((rr - mean_rr) ** 2) / (rr.size - 1)))

    diff_rr = np.diff(rr)
    rmssd = float(np.sqrt(np.sum(diff_rr**2) / (rr.size - 1)))

    pnn50 = float(np.count_nonzero(np.abs(diff_rr) > 50.0) / (rr.size - 1) * 100.0)

    stress_index = float(_stress_index(rr, bin_width=bin_width))

    return HRVMetrics(sdnn=sdnn, rmssd=rmssd, pnn50=pnn50, stress_index=stress_index)


def calculate_stress_index(rr_intervals: Iterable[int], *, bin_width: float = 50.0) -> float:
    """Compute Baevsky's Stress Index for RR intervals."""

    rr = _to_numpy(rr_intervals)
    return float(_stress_index(rr, bin_width=bin_width))


def _stress_index(rr: np.ndarray, *, bin_width: float = 50.0) -> float:
    if bin_width <= 0:
        raise ValueError("bin_width must be positive")

    rr_min = float(np.min(rr))
    rr_max = float(np.max(rr))
    if rr_max == rr_min:
        raise ValueError("RR intervals must not be constant for stress index computation")

    bins = np.arange(rr_min, rr_max + bin_width, bin_width)
    if bins.size < 2:
        bins = np.array([rr_min, rr_max + bin_width])

    counts, edges = np.histogram(rr, bins=bins)
    max_index = int(np.argmax(counts))
    mo_count = counts[max_index]
    if mo_count == 0:
        raise ValueError("Unable to determine mode bin for stress index")

    mo = float((edges[max_index] + edges[max_index + 1]) / 2.0)
    amo = float(mo_count / rr.size * 100.0)
    mxdmn = rr_max - rr_min
    if mxdmn == 0:
        raise ValueError("RR interval range is zero; stress index undefined")

    return (amo * 100.0) / (2.0 * mo * mxdmn)


__all__ = ["HRVMetrics", "calculate_stress_index", "compute_hrv_metrics"]
