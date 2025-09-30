"""Plotting helpers for HRV analysis."""
from __future__ import annotations

from typing import Iterable

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np

from metrics import calculate_stress_index


def _to_numpy(rr_intervals: Iterable[int]) -> np.ndarray:
    rr_array = np.asarray(list(rr_intervals), dtype=np.float64)
    if rr_array.ndim != 1:
        raise ValueError("RR intervals must be one-dimensional")
    if rr_array.size < 2:
        raise ValueError("At least two RR intervals are required")
    return rr_array

def plot_rr_histogram(
    rr_intervals: Iterable[int],
    *,
    bin_width: float = 50.0,
    ax: Axes | None = None,
) -> Axes:
    """Plot the RR interval histogram highlighting the modal bin."""
    """Plot the RR interval histogram highlighting the modal bin."""

    rr = _to_numpy(rr_intervals)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    rr_min = np.min(rr)
    rr_max = np.max(rr)
    bins = np.arange(rr_min, rr_max + bin_width, bin_width)
    if bins.size < 2:
        bins = np.array([rr_min, rr_max + bin_width])

    counts, edges, patches = ax.hist(rr, bins=bins, edgecolor="black", alpha=0.7)

    max_index = int(np.argmax(counts))
    for patch_index, patch in enumerate(patches):
        if patch_index == max_index:
            patch.set_facecolor("tab:red")
            patch.set_alpha(0.9)

    modal_midpoint = (edges[max_index] + edges[max_index + 1]) / 2.0
    ax.axvline(modal_midpoint, color="tab:red", linestyle="--", label=f"Mode ≈ {modal_midpoint:.0f} ms")

    rr_range = rr_max - rr_min
    try:
        stress_index = calculate_stress_index(rr, bin_width=bin_width)
    except ValueError:
        stress_index = float("nan")

    ax.set_title("RR Interval Histogram")
    ax.set_xlabel("RR interval (ms)")
    ax.set_ylabel("Count")
    ax.legend(loc="best")
    ax.text(
        0.98,
        0.9,
        f"Stress Index ≈ {stress_index:.2f}\nRange = {rr_range:.0f} ms",
        transform=ax.transAxes,
        ha="right",
        va="top",
        bbox={"boxstyle": "round", "fc": "white", "ec": "gray", "alpha": 0.8},
    )

    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    return ax

def plot_rr_time_series(
    rr_intervals: Iterable[int],
    *,
    ax: Axes | None = None,
    time_axis: str = "beats",
) -> Axes:
    """Plot RR intervals as a time-series using beat index or elapsed time."""
    """Plot RR intervals as a time-series using beat index or elapsed time."""

    rr = _to_numpy(rr_intervals)
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))

    axis_key = time_axis.lower()
    if axis_key == "beats":
        x = np.arange(rr.size)
        x_label = "Beat index"
    elif axis_key == "seconds":
        x = np.cumsum(rr) / 1000.0
        x_label = "Elapsed time (s)"
    else:
        raise ValueError("time_axis must be 'beats' or 'seconds'")

    ax.plot(x, rr, color="tab:blue", linewidth=1.2)
    ax.set_title("RR Interval Time Series")
    ax.set_xlabel(x_label)
    ax.set_ylabel("RR interval (ms)")
    ax.grid(True, linestyle="--", alpha=0.4)

    return ax


# __all__ = ["plot_rr_histogram", "plot_rr_time_series"]
