"""Utilities for generating sample RR interval sequences."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class SyntheticRRConfig:
    """Parameters controlling the synthetic RR sequence generation."""

    base_rr: float = 850.0  # milliseconds (~70 bpm)
    respiratory_rate_hz: float = 0.25
    respiratory_amplitude_ms: float = 40.0
    random_seed: Optional[int] = 42
    gaussian_noise_ms: float = 10.0


def generate_synthetic_rr(
    *,
    length: int = 4096,
    config: SyntheticRRConfig | None = None,
) -> np.ndarray:
    """Generate a clean synthetic RR interval sequence resembling healthy sinus rhythm.

    The signal combines a slowly varying respiratory sinus arrhythmia component
    with light Gaussian noise to mimic physiological variability.
    """

    if length < 2:
        raise ValueError("length must be at least 2")

    cfg = config or SyntheticRRConfig()

    rng = np.random.default_rng(cfg.random_seed)

    t = np.arange(length) / 200.0  # 200 Hz sampling reference per prompt context
    respiratory_component = cfg.respiratory_amplitude_ms * np.sin(2 * np.pi * cfg.respiratory_rate_hz * t)
    noise = rng.normal(0.0, cfg.gaussian_noise_ms, size=length)

    rr = cfg.base_rr + respiratory_component + noise

    return rr.astype(np.int32)


__all__ = ["SyntheticRRConfig", "generate_synthetic_rr"]
