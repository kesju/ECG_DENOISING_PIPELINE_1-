from __future__ import annotations
from typing import List
import numpy as np

from ecg_pipeline.utils import get_rpeaks

from .index_map import Interval
from .config import PipelineConfig
from .post_processing import ajust_and_merge, adjust_noisy_intervals
import neurokit2 as nk

# -----------------------------
# Step 4: R-dropouts (mock detection)
# -----------------------------

"""
# +++++++++++++++++++++++++++++++++++++++ RSPRAGŲ (rdropouts) PAIEŠKA IR ŠALINIMAS  iš zive

        HR_MIN = 20  # HR
        HR_MAX = 220 # HR
        len_frag = 2000  # Length of each fragment, 10 secs
        step_size = 100 

        debug_print("\nRSPRAGŲ (rdropouts) PAIEŠKA IR ŠALINIMAS")
        debug_print(f"len_frag = {len_frag} step_size = {step_size} HR_MIN = {HR_MIN} HR_MAX = {HR_MAX}")
        
        if flag_rdropouts_detect:
            if flag_test:
                # Testavimui
                rdropouts_indices = rdr_test_indices
                print(f"Testinis rspragų epizodas: {rdr_test_indices}  secs: {rdr_test_indices_secs}")
            else:    
                rdropouts_indices = find_ecg_rdropouts(ecg_signal, rpeaks_no_outliers, len_frag, fs, HR_MIN, HR_MAX, step_size)
        else:
            rdropouts_indices = []
        
        if (len(rdropouts_indices) > 0):
            rdropouts_indices_secs = [(round(x / fs, 1), round(y / fs, 1)) for x, y in rdropouts_indices]
            debug_print(f"\nrdropouts indices secs: {rdropouts_indices_secs}")

            # Koreguojame rdropouts_indices priderindami prie signalo ecg_signal no outliers ilgio
            rdropouts_indices = filter_indices_by_signal_length(len(ecg_signal), rdropouts_indices)
            # print("rdropouts indices koreguotas", rdropouts_indices)
            # rdropouts_indices_secs = [(round(x / fs, 1), round(y / fs, 1)) for x, y in rdropouts_indices]
            # print(f"rdropouts indices secs: {rdropouts_indices_secs}")

            # Post processing of rdropouts indices
            # print("\nPost processing of rdropouts indices")
            rdropouts_indices_post_processed = post_processing(len(ecg_signal), fs, rdropouts_indices, 
                            t_gap_max_secs, extra_interval_secs, t_start_gap_max_secs, t_end_gap_max_secs)
            # print("rdropouts_indices after post processing:", rdropouts_indices_post_processed)
            rdropouts_indices_secs = [(round(x / fs, 1), round(y / fs, 1)) for x, y in rdropouts_indices_post_processed]
            debug_print(f"rdropouts indices secs after post processing: {rdropouts_indices_secs}")
            
            # Adjusting of rdropouts_indices to soft stitching
            # print("\nAdjusting of rdropouts indices to soft stitching")
            rdropouts_indices_adjusted = adjust_noisy_intervals(ecg_signal, rdropouts_indices_post_processed, main_window_size, sliding_window_size)
            
            # +++++++++++++++++++++++++++++  Testavimui ++++++++++++++++++++++++++++++++++++++++++++++
            # Testavimui apeiname post_processing ir adjusting +++++++++++++++++++++++++++++++++++++++
            # print("\nTestavimo režimas: rdropouts_indices_adjusted = rdropouts_indices")
            # rdropouts_indices_adjusted = rdropouts_indices
            # +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
            
            # print("\nrdropouts indices after adjusting to soft stitching", rdropouts_indices_adjusted)
            rdropouts_indices_adjusted_secs = [(round(x / fs, 1), round(y / fs, 1)) for x, y in rdropouts_indices_adjusted]
            debug_print(f"rdropouts indices adjusted to soft stitching secs: {rdropouts_indices_adjusted_secs}")

            # print("\nRemove epizodes with rdropouts")
            ecg_signal, no_rdropouts_indices_prev, no_rdropouts_indices = remove_episodes(ecg_signal, rdropouts_indices_adjusted)
            # print(f"no rdropouts indices prev: {no_rdropouts_indices_prev}")
            # print(f"no rdropouts indices: {no_rdropouts_indices}")
            no_rdropouts_indices_secs = [(round(x / fs, 1), round(y / fs, 1)) for x, y in no_rdropouts_indices]
            # print(f"no rdropouts indices secs: {no_rdropouts_indices_secs}")

            len_ecg_signal_secs = math.ceil(len(ecg_signal)/fs)
            debug_print(f"len(ecg_signal_no_rdropout): {len(ecg_signal)} ({len_ecg_signal_secs:.1f} secs)")
            
            # Rpikų indeksų paieška iš sekos be rspragų arba/ir be išskirčių (ecg_signal_no_rdropouts)
            debug_print(f"\nRpikų indeksų paieška iš sekos be rspragų (gal taip pat be išskirčių) ecg_signal_no_rdropouts")
            _, rpeaks = nk.ecg_peaks(ecg_signal, sampling_rate=200, correct_artifacts=False)
            rpeaks_no_rdropouts = rpeaks['ECG_R_Peaks']  # <class 'numpy.ndarray'>  array dtype: int64
            debug_print(f"Rpeaks indeksai iš sekos be rspragų (gal taip pat be išskirčių), len(rpeaks_no_rdropouts): {len(rpeaks_no_rdropouts)}")
        
                # Išvedame rezultatus   
        
            debug_print(f"\nrspragų epizodai:")
            debug_print("Number of adjusted rdropouts episodes", len(rdropouts_indices_adjusted))
            rdropouts_indices_adjusted_secs = [(round(x / fs, 1), round(y / fs, 1)) for x, y in rdropouts_indices_adjusted]
            debug_print("rdropouts indices adjusted secs:", rdropouts_indices_adjusted_secs)
            
            rdropouts_ratio = (len(ecg_signal_start) - len(ecg_signal))/ len(ecg_signal_start)*100
            debug_print(f"Rspragos (gal taip pat išskirtys) sekoje sudaro: {rdropouts_ratio:.2f} %")
            
            # print(f"\nSignalas eliminavus rspragas (gal taip pat išskirtis):")
            len_ecg_signal_no_rdropouts_secs = math.ceil(len(ecg_signal)/fs)
            debug_print(f"len(ecg_signal_no_rdropouts): {len(ecg_signal)} ({len_ecg_signal_no_rdropouts_secs:.1f} secs)")
            hours, minutes, seconds = convert_seconds_to_hms(len_ecg_signal_no_rdropouts_secs)
            # print(f"Hours: {hours}, Minutes: {minutes}, Seconds: {seconds}")
        else:
            # Intervalų su pertrūkiais nerasta
            debug_print(f"\nIntervalų su rspragomis nerasta")
            rpeaks_no_rdropouts = rpeaks_no_outliers
            len_ecg_signal_no_rdropouts_secs = len_ecg_signal_no_outliers_secs
            no_rdropouts_indices = []
            no_rdropouts_indices_prev = []
            rdropouts_indices_adjusted = []
            rdropouts_indices_adjusted_secs = []
            rdropouts_ratio = 0
        
"""        
        
def combine_overlapping_fragments(abnormal_fragments):
    """
    Combine neighboring and overlapping abnormal fragments into one.
    """
    if not abnormal_fragments:
        return []
    
    combined_fragments = [abnormal_fragments[0]]

    for i in range(1, len(abnormal_fragments)):
        previous_fragment = combined_fragments[-1]
        current_fragment = abnormal_fragments[i]
        
        # Check if fragments are overlapping or neighboring
        if current_fragment[0] <= previous_fragment[1]:
            # Extend the previous fragment to include the current one
            combined_fragments[-1] = (previous_fragment[0], max(previous_fragment[1], current_fragment[1]))
        else:
            # Add the current fragment as a new one
            combined_fragments.append(current_fragment)
    
    return combined_fragments

def update_r_peaks_in_window(r_peaks_in_window, r_peaks, start_idx, end_idx, enter_idx, leave_idx):
    """
    Update the count of R peaks in the window by removing peaks that left and adding new peaks that entered.
    """
    # Remove peaks that have exited the window (to the left)
    while leave_idx < len(r_peaks) and r_peaks[leave_idx] < start_idx:
        r_peaks_in_window -= 1
        leave_idx += 1

    # Add peaks that have entered the window (from the right)
    while enter_idx < len(r_peaks) and r_peaks[enter_idx] < end_idx:
        r_peaks_in_window += 1
        enter_idx += 1
    
    return r_peaks_in_window, enter_idx, leave_idx

def detect_rdropouts(ecg_signal, r_peaks, len_frag, fs, HR_MIN, HR_MAX, step_size):
    """
    Analyze ECG signal using a sliding window approach, checking the number of R peaks in each window and
    returning fragments with abnormal peak counts.
    """
    # Ieškant intervalų su rspragomis, seka po intervalų su triukšminiais šuoliais ir didelėmis
    # osciliacijomis eliminavimo ir su surastais R pikų indeksais apdorojama slenkančiu langu.
    # Lango plotis nustatomas eksperimentiškai, jis turi nepersikloti su galimomis širdies tvinksnių pauzėmis,
    # pvz. 10 sek. (2000 EKG signalo reikšmių).
    # Langas slenkamas užduotu žingsniu (pvz. paslenkant kas 100 reikšmių), jame skaičiuojant R pikų skaičių ir lyginant
    # su ribiniais skaičiais, atitinkančiais širdies tvinksnių dažnumą HR max = 220 ir min = 20. Daroma prielaida,
    # kad jei surastų R pikų skaičius yra už ribų, jis yra iškreiptas dėl triukšmų signale arba nutrūkusio EKG signalo.
    # Fragmentai, kuriuose R pikų skaičius netelpa į tą diapazoną, yra pažymimi
    # kaip netinkami analizei. Pažymėti fragmentai, einantys vienas po kito, apjungiami į intervalus, kurie po to eliminuojami
    # iš sekos. 
    
    len_frag_sec = len_frag / fs
    min_r_peaks = HR_MIN * len_frag_sec / 60
    max_r_peaks = HR_MAX * len_frag_sec / 60

    # Initialize an empty list to store abnormal fragments
    abnormal_fragments = []
    
    # Initialize window and peak tracking variables
    start_idx = 0
    enter_idx = 0
    leave_idx = 0
    r_peaks_in_window = 0

    # Sliding window loop through the entire signal
    while start_idx + len_frag <= len(ecg_signal):
        end_idx = start_idx + len_frag

        # Update R peaks count in the window
        r_peaks_in_window, enter_idx, leave_idx = update_r_peaks_in_window(r_peaks_in_window, r_peaks, start_idx, end_idx, enter_idx, leave_idx)

        # Check if the number of R peaks is outside the normal range
        if r_peaks_in_window < min_r_peaks or r_peaks_in_window > max_r_peaks:
            abnormal_fragments.append((start_idx, end_idx))

        # Move the window forward by step_size
        start_idx += step_size

    # Handle the tail if the last fragment is smaller than the fragment length
    if start_idx < len(ecg_signal):
        end_idx = len(ecg_signal)
        len_tail_sec = (end_idx - start_idx) / fs
        min_r_peaks_tail = HR_MIN * len_tail_sec / 60
        max_r_peaks_tail = HR_MAX * len_tail_sec / 60

        # Update R peaks count in the tail window
        r_peaks_in_window, enter_idx, leave_idx = update_r_peaks_in_window(r_peaks_in_window, r_peaks, start_idx, end_idx, enter_idx, leave_idx)

        if r_peaks_in_window < min_r_peaks_tail or r_peaks_in_window > max_r_peaks_tail:
            abnormal_fragments.append((start_idx, end_idx))

    return combine_overlapping_fragments(abnormal_fragments)


    
def get_rdropouts_indices(signal: np.ndarray, cfg: PipelineConfig) -> List[Interval]:

# Pateikiamas signalas jau be išskirčių (ecg_signal_no_outliers) 
    
    fs = cfg.fs
    
    # Rpikų indeksų paieška iš sekos be išskirčių (ecg_signal_no_outliers)
    rpeaks_no_outliers, _ = get_rpeaks(signal, fs=fs)
    # debug_print(f"Rpeaks indeksai iš sekos be išskirčių, len(rpeaks_no_outliers): {len(rpeaks_no_outliers)}")

    # detect outliers indices and first merging
    rparams = cfg.rdropouts
    rdropouts_indices = detect_rdropouts(signal, rpeaks_no_outliers, rparams.len_frag, fs, rparams.HR_MIN, rparams.HR_MAX, rparams.step_size)


    # ajust and merge again outliers fragments if needed
    mparams = cfg.merging
    t_gap_max_samples = int(mparams.t_gap_max_secs * fs)
    extra_interval_samples = int(mparams.extra_interval_secs * fs)
    t_start_gap_max_samples = int(mparams.t_start_gap_max_secs * fs)
    t_end_gap_max_samples = int(mparams.t_end_gap_max_secs * fs)
    rdropouts_indices_merged = ajust_and_merge(len(signal), fs, rdropouts_indices, t_gap_max_samples, extra_interval_samples, t_start_gap_max_samples, t_end_gap_max_samples)


    # Adjusting of outliers indices to soft stitching
    aparams = cfg.stitching
    sliding_window_size = int(aparams.sliding_window_size_secs * fs)
    main_window_size = int(aparams.main_window_size_secs * fs)
    rdropouts_indices_adjusted = adjust_noisy_intervals(signal, rdropouts_indices_merged, main_window_size, sliding_window_size)

    return rdropouts_indices_adjusted