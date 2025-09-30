# util functions not using index_map

import neurokit2 as nk
import numpy as np
from typing import Tuple, Dict, Any, cast, List


def ajust_and_merge(signal_length, fs, distortion_indices, t_gap_max_secs=30, extra_interval_secs=30, t_start_gap_max_secs=10, t_end_gap_max_secs=10):

        if (len(distortion_indices) == 0):
            return []

        # Convert times in seconds to samples
        t_gap_max_samples = int(t_gap_max_secs * fs)
        extra_interval_samples = int(extra_interval_secs * fs)
        t_start_gap_max_samples = int(t_start_gap_max_secs * fs)
        t_end_gap_max_samples = int(t_end_gap_max_secs * fs)
        
        # Step 1: Merge intervals if the gap between them is less than t_gap_max_secs
        def merge_intervals(intervals, gap_max_samples):
            merged_intervals = []
            current_start, current_end = intervals[0]

            for next_start, next_end in intervals[1:]:
                if next_start - current_end <= gap_max_samples:
                    current_end = next_end  # Merge the intervals
                else:
                    merged_intervals.append((current_start, current_end))
                    current_start, current_end = next_start, next_end

            merged_intervals.append((current_start, current_end))
            return merged_intervals
        
        # Initial merge of intervals based on t_gap_max_secs
        distortion_indices.sort()  # Ensure intervals are sorted
        distortion_indices = merge_intervals(distortion_indices, t_gap_max_samples)

        # Step 2: Add extra ECG segments to start and end of each interval
        adjusted_intervals = []

        for start, end in distortion_indices:
            new_start = max(0, start - extra_interval_samples)  # Adjust start
            new_end = min(signal_length - 1, end + extra_interval_samples)  # Adjust end
            adjusted_intervals.append((new_start, new_end))
        
        # Step 3: Extend first interval to the start if it's closer than t_start_gap_max_secs
        if adjusted_intervals[0][0] <= t_start_gap_max_samples:
            adjusted_intervals[0] = (0, adjusted_intervals[0][1])

        # Step 4: Extend last interval to the end if it's closer than t_end_gap_max_secs
        if adjusted_intervals[-1][1] >= signal_length - t_end_gap_max_samples:
            adjusted_intervals[-1] = (adjusted_intervals[-1][0], signal_length - 1)

        # Step 5: Merge intervals again if needed
        final_intervals = merge_intervals(adjusted_intervals, t_gap_max_samples)

        return final_intervals


def adjust_noisy_intervals(signal: np.ndarray, intervals: List[Tuple[int, int]],
    main_window_size: int,  sliding_window_size: int, ) -> List[Tuple[int, int]]:
    """
    Adjust noisy intervals in a signal to soft stitching of 'clean' fragments using cross-correlation.
    Raises errors if index adjustments go beyond limits.

    Args:
        signal (np.ndarray): The signal array to process.
        intervals (List[Tuple[int, int]]): A list of tuples where each tuple contains the start and end indices of noisy intervals.
        main_window_size (int): The default window size for adjusting indices.
        sliding_window_size (int): A secondary window size used by the special noise adjustment function.
        minimum_main_window_size (int): The minimum allowable main_window_size to avoid boundary issues.
        adjust_function (Callable[[np.ndarray, int, int, int, str], int]): 
            A function that takes the signal, an index, main window size, sliding window size, 
            and an adjustment type ("start" or "end"), and returns the adjusted index.

    Returns:
        List[Tuple[int, int]]: The adjusted list of intervals with refined start and end indices.
    
    Raises:
        StartIndexOutOfBoundsError: If the adjusted start index goes below zero or overlaps with a previous interval.
        EndIndexOutOfBoundsError: If the adjusted end index exceeds the signal length or overlaps with the next interval.
    """
        
    signal_length = len(signal)
    
    for i, (start_idx, end_idx) in enumerate(intervals):
        # Try adjusting the start index (move to left)
        
        if is_valid_interval_for_left(start_idx, end_idx, sliding_window_size, main_window_size, signal_length):
            (new_start_idx_left, new_end_idx_left), max_correlation_value_left = adjust_noisy_interval_left(signal, (start_idx,end_idx), main_window_size, sliding_window_size)
            # print(f"new_start_idx_left, new_end_idx_left: ({new_start_idx_left/fs:.1f}, {new_end_idx_left/fs:.1f})")
            
            # Ensure the new start index does not go below zero or overlap with the previous interval
            if new_start_idx_left < 0:
                raise StartIndexOutOfBoundsError(new_start_idx_left, 0)
            if i > 0 and new_start_idx_left < intervals[i - 1][1]:
                raise OverlappingIntervalError(new_start_idx_left, intervals[i - 1][1])
        else:
            intervals[i] = (start_idx, end_idx)
            # print(f"no shift - new_start_idx, new_end_idx: ({start_idx/fs:.1f}, {end_idx/fs:.1f})")
            continue
        
        if is_valid_interval_for_right(start_idx, end_idx, sliding_window_size, main_window_size, signal_length):
        
            # Try adjusting the end index (move to right)
            (new_start_idx_right, new_end_idx_right), max_correlation_value_right = adjust_noisy_interval_right(signal, (start_idx, end_idx), main_window_size, sliding_window_size)
            # print(f"new_start_idx_right, new_end_idx_right: ({new_start_idx_right/fs:.1f}, {new_end_idx_right/fs:.1f})")
            
            # Ensure the new end index does not exceed signal length or overlap with the next interval
            if new_end_idx_right >= signal_length:
                raise EndIndexOutOfBoundsError(new_end_idx_right, signal_length - 1)
            if i < len(intervals) - 1 and new_end_idx_right > intervals[i + 1][0]:
                raise OverlappingIntervalError(new_end_idx_right, intervals[i + 1][0])
        else:
            intervals[i] = (start_idx, end_idx)
            # print(f"no shift - new_start_idx, new_end_idx: ({start_idx/fs:.1f}, {end_idx/fs:.1f})")
            continue            
        
        if max_correlation_value_right > max_correlation_value_left:
            intervals[i] = (int(new_start_idx_right), int(new_end_idx_right))
            # print(f"\nshifted to right - new_start_idx, new_end_idx: ({new_start_idx_right/fs:.1f}, {new_end_idx_right/fs:.1f})")
        else:
            intervals[i] = (int(new_start_idx_left), int(new_end_idx_left))
            # print(f"\nshifted to left - new_start_idx, new_end_idx: ({new_start_idx_left/fs:.1f}, {new_end_idx_left/fs:.1f})")
        
    return intervals


def adjust_noisy_interval_left(signal: np.ndarray, interval: Tuple[int, int], main_window_size: int,
    sliding_window_size: int)-> Tuple[Tuple[int, int], float]:
 
    gab_start, gab_end = interval # Triukšmo intervalas
 
# Išskiriame signalo fragmentus pries triukšmo intervalą ir po triuksmo intervalo   

    # Raise an error if main_window_size is too big
    if gab_start - main_window_size <= 0:
        raise MainWindowSizeError(main_window_size)

    # Raise an error if sliding_window_size is too big
    if gab_end + sliding_window_size >= len(signal):
        raise SlidingWindowSizeError(sliding_window_size)

    # Form the main window before gab_start
    main_window = signal[gab_start - main_window_size:gab_start]

    # Form the sliding window after gab_end
    sliding_window = signal[gab_end:gab_end + sliding_window_size]

    #  Calculate cross-correlation using 'valid' mode
    cross_corr_valid = np.correlate(main_window, sliding_window, mode='valid')

    # Find the index of the maximum correlation value
    best_match_index_left = np.argmax(cross_corr_valid)
    max_correlation_value_left = cross_corr_valid[best_match_index_left]
    
    best_match_index_right = main_window_size - best_match_index_left
    
    a1_idx1 = -best_match_index_right
    a1_idx2 = -best_match_index_right + len(sliding_window)
    if a1_idx2 == 0:
        a1_idx2 = -1
    a1_match = main_window[a1_idx1:a1_idx2]
    max_amplitude_index = np.argmax(a1_match)
    
    # print(f"best_match_index_right, max_amplitude_index: {(best_match_index_right, max_amplitude_index)}")
    
    gab_start = int(gab_start - best_match_index_right + max_amplitude_index)
    gab_end = int(gab_end + max_amplitude_index)

    return (gab_start, gab_end), float(max_correlation_value_left)    


def adjust_noisy_interval_right(signal: np.ndarray, interval: Tuple[int, int], main_window_size: int,
    sliding_window_size: int)-> Tuple[Tuple[int, int], float]:
 
    gab_start, gab_end = interval # Triukšmo intervalas
    
# Išskiriame signalo fragmentus pries triukšmo intervalą ir po triuksmo intervalo   

    # Raise an error if main_window_size is too big
    if gab_end + main_window_size > len(signal):
        raise MainWindowSizeError(main_window_size)

      # Raise an error if sliding_window_size is too big
    if gab_start - sliding_window_size <= 0:
        raise SlidingWindowSizeError(sliding_window_size)
    
    # Form the main window after gab_end
    main_window = signal[gab_end:gab_end + main_window_size]

    # Form the sliding window before gab_start 
    sliding_window = signal[gab_start - sliding_window_size:gab_start]

        #  Calculate cross-correlation using 'valid' mode
    cross_corr_valid = np.correlate(main_window, sliding_window, mode='valid')

    # Find the index of the maximum correlation value
    best_match_index_left = np.argmax(cross_corr_valid)
    max_correlation_value_right = cross_corr_valid[best_match_index_left]
    
    # best_match_index_right = main_window_size - best_match_index_left
    
    a2_match = main_window[best_match_index_left:best_match_index_left + len(sliding_window)]
    max_amplitude_index = np.argmax(a2_match)

    # print(f"best_match_index_left, max_amplitude_index: {(best_match_index_left, max_amplitude_index)}")

    gab_start = int(gab_start - sliding_window_size + max_amplitude_index)
    gab_end = int(gab_end + best_match_index_left + max_amplitude_index)
   
    return (gab_start, gab_end), float(max_correlation_value_right)    

def is_valid_interval_for_right(start_idx: int, end_idx: int, sliding_window_size: int, main_window_size: int, signal_length: int) -> bool:
    """
    Checks if the given start and end indices satisfy the conditions:
    - start_idx - sliding_window_size > 0
    - end_idx + main_window_size < signal_length
    
    Parameters:
    start_idx (int): Start index of the segment.
    end_idx (int): End index of the segment.
    sliding_window_size (int): Size of the sliding window.
    main_window_size (int): Size of the main window.
    signal_length (int): Total length of the signal.
    
    Returns:
    bool: True if the conditions are satisfied, otherwise False.
    """
    return (start_idx - sliding_window_size > 0) and (end_idx + main_window_size < signal_length)


def is_valid_interval_for_left(start_idx, end_idx, main_window_size, sliding_window_size, signal_length):
    """
    Checks if the interval (start_idx, end_idx) satisfies the given conditions:
    1. start_idx - main_window_size > 0
    2. end_idx + sliding_window_size < signal_length
    
    Parameters:
        start_idx (int): Start index of the interval
        end_idx (int): End index of the interval
        main_window_size (int): Size of the main window
        sliding_window_size (int): Size of the sliding window
        signal_length (int): Total length of the signal
    
    Returns:
        bool: True if the conditions are met, False otherwise
    """
    return (start_idx - main_window_size > 0) and (end_idx + sliding_window_size < signal_length)



# Define custom exceptions for index errors
class IndexAdjustmentError(Exception):
    pass

class StartIndexOutOfBoundsError(IndexAdjustmentError):
    def __init__(self, index: int, limit: int):
        super().__init__(f"Start index {index} is out of bounds (limit: {limit}).")

class EndIndexOutOfBoundsError(IndexAdjustmentError):
    def __init__(self, index: int, limit: int):
        super().__init__(f"End index {index} exceeds the signal length (limit: {limit}).")
        
class OverlappingIntervalError(IndexAdjustmentError):
    def __init__(self, index: int, neighbor_index: int):
        super().__init__(f"Adjusted index {index} overlaps with neighbor index {neighbor_index}.")

# Custom exception (optional, or you can use a built-in exception)
class MainWindowSizeError(ValueError):
    def __init__(self, main_window_size: int):
        super().__init__(f"Start index {main_window_size} is too big).")

# Custom exception (optional, or you can use a built-in exception)
class SlidingWindowSizeError(ValueError):
    def __init__(self, sliding_window_size: int):
        super().__init__(f"sliding_window_size {sliding_window_size} is too big).")




    

