import math
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict, Any


def divide_signal_into_fragments(signal, portion_length):
    indices = []
    signal_len = len(signal)
    
    for start in range(0, signal_len, portion_length):
        end = min(start + portion_length, signal_len)  # Ensure the last portion does not exceed the signal length
        indices.append((start, end))
    
    return indices


def plot_signal_write_plot_R_P_2(fileName, ecg_signal, fs, num_fragment, plot_signal_from_in_secs, plot_signal_to_in_secs, portion_length_in_secs,
                                            plot_save_dir, save_mark,
                                            gap1_indices_secs=[], gap2_indices_secs=[],
                                            gap3_indices_secs=[], mark_indices_secs=[],
                                            rpeak_indices_secs= [], ppeak_indices_secs= []):

    plot_signal_from = int(plot_signal_from_in_secs*fs)
    # print(f"\nplot_signal_from: {plot_signal_from_in_secs} sec. ({plot_signal_from})")

    plot_signal_to = int(plot_signal_to_in_secs*fs)
    if (plot_signal_to >= len(ecg_signal)): 
        plot_signal_to = len(ecg_signal) - 1
        # plot_signal_to_in_secs = plot_signal_to/fs
        plot_signal_to_in_secs = math.ceil(plot_signal_to/fs)

    # print(f"plot_signal_to {plot_signal_to_in_secs} sec. ({plot_signal_to})")
    # print(f"The length of all plot: {plot_signal_to_in_secs - plot_signal_from_in_secs} sec.")

    portion_length = math.ceil(portion_length_in_secs*fs)
    # portion_length_in_secs = math.ceil(portion_length/fs)
    # print(f"portion_length: {portion_length_in_secs} secs. ({portion_length})")


    # if gap_indices_secs:
    #     gap_indices = [(x * fs, y * fs) for x, y in gap_indices_secs] # indexes
    #     print(f"pause indices: {gap_indices}")
        
    # Assuming ecg_signal, ecg_length, fs, portion_length, plot_signal_from, and plot_signal_to are defined
    # t = np.arange(ecg_length)  # Time vector in seconds
    
    ecg_length = len(ecg_signal)
    t = np.arange(ecg_length) / fs  # Time vector in seconds

    # # Create a directory to save the plots
    # os.makedirs(plot_dir, exist_ok=True)

    # Calculate the total number of full portions
    num_portions = int((plot_signal_to - plot_signal_from) // portion_length)

    # # Plot the ECG signal in portions and save each plot

   

    # print("\nnum_portions:", num_portions)
    for i in range(num_portions + 1):  # Include the last portion
        start_idx = int(plot_signal_from + i * portion_length)
        end_idx = int(start_idx + portion_length)
        
        # Adjust the end index for the last portion
        if end_idx > plot_signal_to:
            end_idx = int(plot_signal_to)
        # print(f"i: {i}  start_idx: {start_idx} end_idx: {end_idx} ")
        
        plt.figure(figsize=(15, 5))
        plt.plot(t[start_idx:end_idx], ecg_signal[start_idx:end_idx], label=f"Portion {i+1}")
        plt.title(f"ECG Signal Fragment {num_fragment}")
        plt.xlabel("Time (seconds)")
        plt.ylabel("Amplitude")
        plt.grid(True)
        plt.legend()
        
        
        # Highlight gap1 intervals on the plot
        for (pause_start_secs, pause_end_secs) in gap1_indices_secs:
            if pause_start_secs < t[end_idx] and pause_end_secs > t[start_idx]:
                # Clip the outliers interval to the current plot limits
                clip_start = max(pause_start_secs, t[start_idx])
                clip_end = min(pause_end_secs, t[end_idx])
                # print(clip_start, clip_end)
                plt.axvspan(clip_start, clip_end, color='red', alpha=0.3)
        
        # Highlight gap2 intervals on the plot
        for (pause_start_secs, pause_end_secs) in gap2_indices_secs:
            if pause_start_secs < t[end_idx] and pause_end_secs > t[start_idx]:
                # Clip the outliers interval to the current plot limits
                clip_start = max(pause_start_secs, t[start_idx])
                clip_end = min(pause_end_secs, t[end_idx])
                # print(clip_start, clip_end)
                plt.axvspan(clip_start, clip_end, color='blue', alpha=0.3)

        # Highlight gap3 intervals on the plot
        for (pause_start_secs, pause_end_secs) in gap3_indices_secs:
            if pause_start_secs < t[end_idx] and pause_end_secs > t[start_idx]:
                # Clip the outliers interval to the current plot limits
                clip_start = max(pause_start_secs, t[start_idx])
                clip_end = min(pause_end_secs, t[end_idx])
                # print(clip_start, clip_end)
                plt.axvspan(clip_start, clip_end, color='yellow', alpha=0.3)
  
        # Highlight mark intervals on the plot
        for (pause_start_secs, pause_end_secs) in mark_indices_secs:
            if pause_start_secs < t[end_idx] and pause_end_secs > t[start_idx]:
                # Clip the outliers interval to the current plot limits
                clip_start = max(pause_start_secs, t[start_idx])
                clip_end = min(pause_end_secs, t[end_idx])
                # print(clip_start, clip_end)
                plt.axvspan(clip_start, clip_end, color='grey', alpha=0.3)
        
        # Highlight rpeaks on the plot
        for rpeak_indice_secs in rpeak_indices_secs:
            if (rpeak_indice_secs > t[start_idx] and rpeak_indice_secs < t[end_idx]):
                # plt.axvline(x=rpeak_indice_secs, color='red', linestyle='--', label='R Peaks')
                rpeak_indice = int(rpeak_indice_secs*fs)
                rpeak_value = ecg_signal[rpeak_indice]
                plt.scatter(rpeak_indice_secs, rpeak_value, color='red')

        # Highlight ppeaks on the plot
        for ppeak_indice_secs in ppeak_indices_secs:
            if (ppeak_indice_secs > t[start_idx] and ppeak_indice_secs < t[end_idx]):
                # plt.axvline(x=rpeak_indice_secs, color='red', linestyle='--', label='R Peaks')
                ppeak_indice = int(ppeak_indice_secs*fs)
                rpeak_value = ecg_signal[ppeak_indice]
                plt.scatter(ppeak_indice_secs, rpeak_value, color='blue')
         
         # Extract the numerical part from the fileName
        base_name = os.path.basename(fileName)
        number_part = os.path.splitext(base_name)
        formatted_number_part = number_part[0] +  number_part[1].replace('.', '_') + '_' + save_mark 
                
        # Check if the directory is writable
        if plot_save_dir is not None:
            # Ensure the directory exists
            os.makedirs(plot_save_dir, exist_ok=True)
            
            # Check if the directory is writable
            if not os.access(plot_save_dir, os.W_OK):
                print(f"Error: The directory '{plot_save_dir}' is not writable.", file=sys.stderr)
            else:
                plot_filename = os.path.join(plot_save_dir, f"{num_fragment}_frag_{formatted_number_part}.png")
                plt.savefig(plot_filename)
        else:
            plt.show()

        plt.close()

        # Break the loop if end index reaches plot_signal_to
        if end_idx == plot_signal_to:
            break



def plot_ecg_fragments_with_annotations(signal: np.ndarray,
    res: Any,
    fs: float,
    portion_length_in_secs: float = 5.0,
    file_name: str = "ecg_orig with noisy segments",
    plot_dir: Optional[str] = None,
    save_mark: str = "",
    rpeaks_seconds: Optional[List[float]] = None,
    extra_spans_secs: Optional[List[Tuple[float, float]]] = None,
    verbose: bool = True,
) -> List[Tuple[float, float]]:
    """
    Split original ECG into fixed-length fragments and plot each fragment
    with annotated noisy intervals (gaps, outliers, rdropouts, motions) and R-peaks.

    Parameters
    ----------
    res : object
        Result container with:
          - signal : 1D array of ECG signal
          - res.projected_to_orig : dict with keys 'gaps', 'outliers', 'rdropouts', 'motions'
            where each value is a list[tuple[int,int]] sample indices in ORIGINAL signal space.
    fs : float
        Sampling frequency (Hz).
    portion_length_in_secs : float, default 5.0
        Width of each visualization fragment in seconds.
    file_name : str
        Base title/label for plots.
    plot_dir : str | None
        Directory to write plots to (if your plotting function saves files).
    save_mark : str
        Extra tag appended in saved filenames (if used by your plotting function).
    rpeaks_seconds : list[float] | None
        R-peaks given in seconds aligned to signal.
    extra_spans_secs : list[(float,float)] | None
        Optional additional spans in seconds to overlay.
    verbose : bool
        If True, prints fragment info.

    Returns
    -------
    list[(float, float)]
        List of (start_sec, end_sec) for all plotted fragments.
    """
    if rpeaks_seconds is None:
        rpeaks_seconds = []
    if extra_spans_secs is None:
        extra_spans_secs = []

    # --- Convert annotated spans from samples -> seconds ---
    def _to_secs(pairs: List[Tuple[int, int]]) -> List[Tuple[float, float]]:
        return [(s / fs, e / fs) for s, e in pairs]

    p2o: Dict[str, List[Tuple[int, int]]] = getattr(res, "projected_to_orig", {})
    gaps_secs      = _to_secs(p2o.get("gaps", []))
    outliers_secs  = _to_secs(p2o.get("outliers", []))
    rdropouts_secs = _to_secs(p2o.get("rdropouts", []))
    motions_secs   = _to_secs(p2o.get("motions", []))

    # --- Determine fragment indices (samples) then convert to seconds ---
    portion_len_samples = int(math.ceil(portion_length_in_secs * fs))
    if verbose:
        print(f"\nVaizdavimo fragmentų plotis: {portion_length_in_secs} secs")

    # Expects your existing helper:
    # show_frag_indices: list[(start_idx, end_idx)] in samples
    show_frag_indices = divide_signal_into_fragments(signal, portion_len_samples)

    show_frag_indices_secs: List[Tuple[float, float]] = [
        (start / fs, end / fs) for start, end in show_frag_indices
    ]

    if verbose:
        print(f"show_frag_indices_secs: {show_frag_indices_secs}")

    # --- Plot each fragment with annotations ---
    for i, (frag_start_s, frag_end_s) in enumerate(show_frag_indices_secs, start=1):
        if verbose:
            print(f"\nFRAGMENT NR. {i}")
            print(f"plot_signal_from_in_secs: {frag_start_s}")
            print(f"plot_signal_to_in_secs:   {frag_end_s}")

        # Uses your existing plotting routine. Signature kept as in your snippet.
        plot_signal_write_plot_R_P_2(
            file_name,
            signal,
            fs,
            i,
            frag_start_s,
            frag_end_s,
            portion_length_in_secs,
            plot_dir,
            save_mark,
            gaps_secs,
            outliers_secs,
            rdropouts_secs,
            motions_secs,
            rpeaks_seconds,
            extra_spans_secs,
        )

    return show_frag_indices_secs
