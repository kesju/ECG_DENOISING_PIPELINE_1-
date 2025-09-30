# util functions for pipeline steps

from __future__ import annotations
from typing import List, Tuple
import numpy as np

from .index_map import Interval, normalize_intervals, invert_to_kept, IndexMap, clamp_intervals, merge_intervals
from .config import PipelineConfig


def check_config(cfg: PipelineConfig):
    
    # Checking filter parameters
    fcfg = cfg.filter
    if fcfg.enabled:
        if fcfg.method not in ("butterworth", "savgol"):
            raise ValueError(f"Unsupported filter method: {fcfg.method}")
        if fcfg.type not in ("highpass", "bandpass"):
            raise ValueError(f"Unsupported filter type: {fcfg.type}")
        if fcfg.type == "highpass":
            if fcfg.lowcut is None or  fcfg.lowcut <= 0:
                raise ValueError("For highpass filter, lowcut must be a positive number.")
        if fcfg.type == "bandpass":
            low = fcfg.lowcut
            high = fcfg.highcut
            if low is None or high is None:
                raise ValueError("For bandpass filter, lowcut and highcut must be positive numbers.")
            else:
                if low <= 0 or high <= 0:
                    raise ValueError("For bandpass filter, lowcut and highcut must be positive numbers.")
                if low >= high:
                    raise ValueError("For bandpass filter, lowcut must be less than highcut.")  
        
        if fcfg.method == "savgol":
            if fcfg.order % 2 == 0:
                raise ValueError("For savgol filter, order must be an odd integer.")
            if fcfg.order < 1:
                raise ValueError("For savgol filter, order must be a positive integer.")
        if fcfg.method == "butterworth" and fcfg.order < 1:
            raise ValueError("For butterworth filter, order must be a positive integer.")


    # Check stitching and merging parameters
    # sliding_window_size_secs must be less (at least 2 times) than main_window_size
    # main_window_size must be less than  t_gap_max_secs, extra_interval_secs, t_start_gap_max_secs, t_end_gap_max_secs

    print("\nCheck if the conditions are met:")
    if 2*cfg.stitching.sliding_window_size_secs < cfg.stitching.main_window_size_secs:
        print("OK. 2*sliding_window_size is less than main_window_size")
    else:
        print("Not OK. 2*sliding_window_size is not less than main_window_size")

    if all(cfg.stitching.main_window_size_secs < value for value in [cfg.merging.t_gap_max_secs, cfg.merging.extra_interval_secs, cfg.merging.t_start_gap_max_secs, cfg.merging.t_end_gap_max_secs]):
        print("OK. main_window_size is less than all specified values: t_gap_max, extra_interval, t_start_gap_max, t_end_gap_max")
    else:
        print("Not OK. main_window_size is not less than all specified values: t_gap_max, extra_interval, t_start_gap_max, t_end_gap_max")
          

# -----------------------------
# Core removal + map builder
# -----------------------------
def remove_intervals_and_build_map(x: np.ndarray, removed: List[Interval]) -> Tuple[np.ndarray, IndexMap]:
    """
    Remove samples within specified index intervals and build an index map for the kept data.

    Given a 1D sequence x and a list of intervals to remove (inclusive, in sample
    indices), this function returns a compacted array consisting of the samples
    outside those intervals and an IndexMap that translates indices between the
    original and compacted arrays.

    Parameters
    ----------
    x : numpy.ndarray
        Input array. The operation is applied along the first dimension; typically a
        1D signal. The dtype of the output is preserved.
    removed : list of Interval
        Intervals to remove, as inclusive [start, end] index pairs in the range
        [0, len(x) - 1]. Intervals are normalized (clamped to bounds, ordered, and
        merged if overlapping or adjacent) before processing.

    Returns
    -------
    y : numpy.ndarray
        The concatenation of all kept segments of x (i.e., the complement of the
        removed intervals). If no samples are kept, this is an empty array with
        the same dtype as x.
    idx_map : IndexMap
        An index mapping constructed from the kept ranges. It can be used to
        translate indices between the compacted array y and the original array x.

    Notes
    -----
    - Intervals are treated as inclusive: an interval (s, e) removes samples
      x[s:e+1].
    - The kept segments preserve their original order in x.
    - If all samples are removed, an empty IndexMap is returned.
    """
    n = len(x)
    removed = normalize_intervals(removed, n)
    kept = invert_to_kept(removed, n)
    if not kept:
        return np.array([], dtype=x.dtype), IndexMap.from_kept_ranges([])
    parts = [x[s:e+1] for (s, e) in kept]
    y = np.concatenate(parts) if len(parts) > 1 else parts[0].copy()
    idx_map = IndexMap.from_kept_ranges(kept)
    return y, idx_map

# -----------------------------
# Step 1: Remove gaps
# -----------------------------
def remove_gaps(x: np.ndarray, gaps: List[Interval]) -> Tuple[np.ndarray, IndexMap]:
    """Remove gaps from x and return (signal_without_gaps, IndexMap)."""
    if not gaps:
        # Identity map
        kept = [(0, len(x)-1)] if len(x) > 0 else []
        return x.copy(), IndexMap.from_kept_ranges(kept)
    return remove_intervals_and_build_map(x, gaps)

#

