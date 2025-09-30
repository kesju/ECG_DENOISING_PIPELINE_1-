"""Command-line interface helpers for the HRV metrics toolkit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")  # Ensure headless operation by default
import matplotlib.pyplot as plt
import numpy as np

from .ecg import rr_from_ecg_file
from .metrics import HRVMetrics, compute_hrv_metrics
from .plotting import plot_rr_histogram, plot_rr_time_series
from .sample import generate_synthetic_rr


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute HRV metrics from RR intervals.")
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument("--ecg-input", type=Path, help="Path to an ECG signal stored as .npy")
    group.add_argument("--input", type=Path, help="Path to RR intervals (csv, txt, json, or npy)")
    group.add_argument(
        "--generate",
        action="store_true",
        help="Generate a synthetic RR sequence (default if no input provided).",
    )
    parser.add_argument(
        "--length",
        type=int,
        default=4096,
        help="Length of the synthetic sequence for --generate (default: 4096)",
    )
    parser.add_argument(
        "--bin-width",
        type=float,
        default=50.0,
        help="Histogram bin width in milliseconds (default: 50).",
    )
    parser.add_argument(
        "--sampling-rate",
        type=float,
        default=200.0,
        help="Sampling rate (Hz) of ECG signal when using --ecg-input (default: 200).",
    )
    parser.add_argument(
        "--ecg-min-rr-ms",
        type=float,
        help="Lower bound in ms used to drop implausible RR intervals from ECG-derived series.",
    )
    parser.add_argument(
        "--ecg-max-rr-ms",
        type=float,
        help="Upper bound in ms used to drop implausible RR intervals from ECG-derived series.",
    )
    parser.add_argument(
        "--plot-file",
        type=Path,
        help="Optional path for saving the RR histogram plot (PNG).",
    )
    parser.add_argument(
        "--rr-plot-file",
        type=Path,
        help="Optional path for saving the RR interval time-series plot (PNG).",
    )
    parser.add_argument(
        "--rr-plot-time-axis",
        choices=("beats", "seconds"),
        default="beats",
        help="X-axis for RR time-series plot when saving (default: beats).",
    )
    parser.add_argument(
        "--metrics-json",
        type=Path,
        help="Optional path to save the computed metrics as JSON.",
    )
    parser.add_argument(
        "--save-rr",
        type=Path,
        help="Optional path to save the RR intervals that were analysed (csv or npy).",
    )
    return parser.parse_args(argv)


def load_rr_intervals(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"RR interval file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".npy":
        data = np.load(path)
    elif suffix in {".csv", ".txt"}:
        data = np.loadtxt(path, delimiter=",")
    elif suffix == ".json":
        with path.open("r", encoding="utf-8") as fp:
            data = np.array(json.load(fp))
    else:
        raise ValueError(f"Unsupported file extension: {suffix}")

    if data.ndim != 1:
        raise ValueError("RR interval file must contain a 1D array")

    return data.astype(np.int32)


def save_rr_intervals(rr: Iterable[float], path: Path) -> None:
    suffix = path.suffix.lower()
    arr = np.asarray(list(rr), dtype=np.float64)

    if arr.ndim != 1:
        raise ValueError("RR intervals must be one-dimensional")

    if suffix == ".npy":
        np.save(path, arr)
    elif suffix in {".csv", ".txt"}:
        np.savetxt(path, arr, fmt="%.6f", delimiter=",")
    elif suffix == ".json":
        path.write_text(json.dumps(arr.tolist(), indent=2), encoding="utf-8")
    else:
        raise ValueError("Unsupported output format for RR intervals")


def print_metrics(metrics: HRVMetrics) -> None:
    print("HRV Metrics")
    print("-----------")
    print(f"SDNN          : {metrics.sdnn:8.2f} ms")
    print(f"RMSSD         : {metrics.rmssd:8.2f} ms")
    print(f"pNN50         : {metrics.pnn50:8.2f} %")
    print(f"Stress Index  : {metrics.stress_index:8.2f}")


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)

    if args.ecg_input is None and args.input is None and not args.generate:
        args.generate = True

    if args.ecg_input:
        rr = rr_from_ecg_file(
            args.ecg_input,
            sampling_rate=args.sampling_rate,
            minimum_rr_ms=args.ecg_min_rr_ms,
            maximum_rr_ms=args.ecg_max_rr_ms,
        )
    elif args.generate:
        rr = generate_synthetic_rr(length=args.length)
    else:
        rr = load_rr_intervals(args.input)

    metrics = compute_hrv_metrics(rr, bin_width=args.bin_width)

    print_metrics(metrics)

    if args.save_rr:
        save_rr_intervals(rr, args.save_rr)

    if args.metrics_json:
        args.metrics_json.write_text(
            json.dumps(metrics.__dict__, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    if args.plot_file:
        ax = plot_rr_histogram(rr, bin_width=args.bin_width)
        plt.tight_layout()
        plt.savefig(args.plot_file, dpi=150)
        plt.close()

    if args.rr_plot_file:
        ax = plot_rr_time_series(rr, time_axis=args.rr_plot_time_axis)
        plt.tight_layout()
        plt.savefig(args.rr_plot_file, dpi=150)
        plt.close()


if __name__ == "__main__":  # pragma: no cover
    main()
