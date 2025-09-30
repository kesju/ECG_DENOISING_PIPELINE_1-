from __future__ import annotations
from typing import List
import numpy as np

from .index_map import Interval
from .config import PipelineConfig
from .post_processing import ajust_and_merge, adjust_noisy_intervals


# ----------------------------- Iš Ziveo -----------------------------``

"""
  if flag_outliers_detect:
            if flag_test:
                # Testavimui
                outliers_indices = out_test_indices
                print(f"Testinis išskirčių epizodas: {out_test_indices}  secs: {out_test_indices_secs}")
            else:    
                outliers_indices = find_ecg_outliers(ecg_signal_start, ekg_min, ekg_max, length_fragment)
        else:
            outliers_indices = []

        if len(outliers_indices) > 0:
            outliers_indices_secs = [(round(x / fs, 1), round(y / fs, 1)) for x, y in outliers_indices]
            debug_print(f"\noutliers indices secs: {outliers_indices_secs}")

            # Koreguojame outliers_indices priderindami prie signalo ecg_signal_start ilgio
            outliers_indices = filter_indices_by_signal_length(len(ecg_signal_start), outliers_indices)
            # print("outliers indices koreguotas", outliers_indices)
            # outliers_indices_secs = [(round(x / fs, 1), round(y / fs, 1)) for x, y in outliers_indices]
            # print(f"outliers indices koreguotas secs: {outliers_indices_secs}")

            # Post processing of outliers indices
            # print("\nPost processing of outliers indices")
            
            print("\nPost processing parameters:")
            print(f"t_gap_max_secs: {t_gap_max_secs}, extra_interval_secs: {extra_interval_secs}, "
                  f"t_start_gap_max_secs: {t_start_gap_max_secs},  t_end_gap_max_secs: {t_end_gap_max_secs}")
            
            outliers_indices_post_processed = post_processing(len(ecg_signal_start), fs, outliers_indices,
                                                               t_gap_max_secs, extra_interval_secs,
                                                               t_start_gap_max_secs, t_end_gap_max_secs)
            # print("outliers indices after post processing:", outliers_indices_post_processed)
            outliers_indices_secs = [(round(x / fs, 1), round(y / fs, 1)) for x, y in outliers_indices_post_processed]
            debug_print(f"outliers indices secs after post processing: {outliers_indices_secs}")
        
            # Adjusting of outliers indices to soft stitching
            # print("\nAdjusting of outliers indices to soft stitching")
            outliers_indices_adjusted = adjust_noisy_intervals(ecg_signal_start, outliers_indices_post_processed, main_window_size, sliding_window_size)
            # outliers_indices_adjusted = outliers_indices_post_processed
            
            # +++++++++++++++++++++++++++++  Testavimui ++++++++++++++++++++++++++++++++++++++++++++++
            # Testavimui apeiname post_processing ir adjusting +++++++++++++++++++++++++++++++++++++++
            # print("\nTestavimo režimas: outliers_indices_adjusted = outliers_indices")
            # outliers_indices_adjusted = outliers_indices
            # +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
            
            # print("\noutliers indices after adjusting to soft stitching", outliers_indices_adjusted)
            outliers_indices_adjusted_secs = [(round(x / fs, 1), round(y / fs, 1)) for x, y in outliers_indices_adjusted]
            debug_print("outliers indices adjusted to soft stitching secs:", outliers_indices_adjusted_secs)
            
            # print("\nRemove epizodes with outliers")
            ecg_signal, no_outliers_indices_prev, no_outliers_indices = remove_episodes(ecg_signal_start, outliers_indices_adjusted)
            # print(f"no outliers indices prev: {no_outliers_indices_prev}")
            # print(f"no outliers indices: {no_outliers_indices}")
            no_outliers_indices_secs = [(round(x / fs, 1), round(y / fs, 1)) for x, y in no_outliers_indices]
            # print(f"no outliers indices secs: {no_outliers_indices_secs}")
                
            len_ecg_signal_secs = math.ceil(len(ecg_signal)/fs)
            debug_print(f"len(ecg_signal_no_outliers): {len(ecg_signal)} ({len_ecg_signal_secs:.1f} secs)")

            # Rpikų indeksų paieška iš sekos be išskirčių (ecg_signal_no_outliers)
            debug_print(f"\nRpikų indeksų paieška iš sekos be išskirčių (ecg_signal_no_outliers)")
            _, rpeaks = nk.ecg_peaks(ecg_signal, sampling_rate=200, correct_artifacts=False)
            rpeaks_no_outliers = rpeaks['ECG_R_Peaks']
            debug_print(f"Rpeaks indeksai iš sekos be išskirčių, len(rpeaks_no_outliers): {len(rpeaks_no_outliers)}")
            
                # Išvedame rezultatus   
        
            debug_print(f"\nIšskirčių epizodai:")
            debug_print("Number of adjusted outliers episodes", len(outliers_indices_adjusted))
            outliers_indices_adjusted_secs = [(round(x / fs, 1), round(y / fs, 1)) for x, y in outliers_indices_adjusted]
            debug_print("outliers indices adjusted secs:", outliers_indices_adjusted_secs)
            
            outliers_ratio = (len(ecg_signal_start) - len(ecg_signal))/ len(ecg_signal_start)*100
            debug_print(f"Išskirčių epizodai sudaro: {outliers_ratio:.2f} %")    
            
            # print(f"\nSignalas eliminavus išskirčių epizodus:")
            len_ecg_signal_no_outliers_secs = math.ceil(len(ecg_signal)/fs)
            debug_print(f"len(ecg_signal): {len(ecg_signal)} ({len_ecg_signal_no_outliers_secs:.1f} secs)")
            hours, minutes, seconds = convert_seconds_to_hms(len_ecg_signal_no_outliers_secs)
            # print(f"Hours: {hours}, Minutes: {minutes}, Seconds: {seconds}")
            
        else:
            # Išskirčių nerasta
            debug_print(f"\nIšskirčių nerasta")
            rpeaks_no_outliers = rpeaks_start
            ecg_signal = ecg_signal_start
            len_ecg_signal_no_outliers_secs = len_ecg_signal_start_secs
            no_outliers_indices = []
            no_outliers_indices_prev = []
            outliers_indices_adjusted = []
            outliers_indices_adjusted_secs = []
            outliers_ratio = 0
        
"""

def detect_outliers(signal: np.ndarray, ekg_min: float, ekg_max: float, length_fragment: int) -> List[Interval]:

# Fragment Creation:

# The function identifies the outlier values in the signal that are either above ekg_max or below ekg_min.
# For each outlier, it calculates the start and end indices of a fragment of length length_fragment centered
# around the outlier, unless the index is already part of an existing fragment.

# Efficiency Considerations:
# The function avoids searching for outliers in the indices that are already part of previously found fragments.
# This ensures that no outliers are counted twice, and no redundant fragments are created.

# Merging Fragments:
# After all fragments are found, the function checks for neighboring or overlapping fragments and merges
# them into single fragments.    
 
    fragments = []
    length_half = length_fragment // 2
    excluded_indices = set()

    def add_fragment(center_index):
        start = max(0, center_index - length_half)
        end = min(len(signal), center_index + length_half)
        fragments.append((start, end))
        excluded_indices.update(range(start, end))

    # Find outliers and construct fragments
    for i, value in enumerate(signal):
        if i in excluded_indices:
            continue

        if value > ekg_max or value < ekg_min:
            add_fragment(i)

    # Merge neighboring fragments
    merged_fragments = []
    for fragment in fragments:
        if not merged_fragments:
            merged_fragments.append(fragment)
        else:
            last_start, last_end = merged_fragments[-1]
            current_start, current_end = fragment
            if current_start <= last_end:  # Fragments overlap or are neighbors
                merged_fragments[-1] = (last_start, max(last_end, current_end))
            else:
                merged_fragments.append(fragment)

    return merged_fragments


def get_outliers_indices(signal: np.ndarray, cfg: PipelineConfig) -> List[Interval]:
    
    # detect outliers indices and first merging
    oparams = cfg.outliers
    outliers_indices = detect_outliers(signal, oparams.ekg_min, oparams.ekg_max, oparams.length_fragment)

    # ajust and merge again outliers fragments if needed
    
    fs = cfg.fs
    mparams = cfg.merging
    # Convert times in seconds to samples
    t_gap_max_samples = int(mparams.t_gap_max_secs * fs)
    extra_interval_samples = int(mparams.extra_interval_secs * fs)
    t_start_gap_max_samples = int(mparams.t_start_gap_max_secs * fs)
    t_end_gap_max_samples = int(mparams.t_end_gap_max_secs * fs)
    outliers_indices_merged = ajust_and_merge(len(signal), fs, outliers_indices, t_gap_max_samples, extra_interval_samples, t_start_gap_max_samples, t_end_gap_max_samples)

    aparams = cfg.stitching
    # Convert times in seconds to samples
    sliding_window_size = int(aparams.sliding_window_size_secs * fs)
    main_window_size = int(aparams.main_window_size_secs * fs)
    # Adjusting of outliers indices to soft stitching
    outliers_indices_adjusted = adjust_noisy_intervals(signal, outliers_indices_merged, main_window_size, sliding_window_size)

    return outliers_indices_adjusted