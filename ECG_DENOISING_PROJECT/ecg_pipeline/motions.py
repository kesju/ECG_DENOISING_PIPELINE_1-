from __future__ import annotations
from typing import List, Tuple, cast
import numpy as np
from pathlib import Path

from .index_map import Interval
from .config import PipelineConfig
from .post_processing import ajust_and_merge, adjust_noisy_intervals

import os
os.environ["KERAS_BACKEND"] = "tensorflow"  # set before importing keras
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"    # force CPU, skip CUDA init
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "1"  # reduce TF logs (0=all, 3=errors only)

import keras
from keras import Model

# -----------------------------
# Step 5: Motions (mock detection)
# -----------------------------


# Normalization function (matched to training script)
def normalize(signal):
    mean = np.mean(signal)
    std = np.std(signal)
    if std < 1e-8:
        raise ValueError("Signal has near-zero variance; returning zeros")
        return np.zeros_like(signal)
    return (signal - mean) / std

# Preprocessing function
def preprocess_ecg(ecg, segment_length, overlap, fs):
    
    # Apply bandpass filter - užkomentuota, nes filtras jau buvo pritaikytas visam signalui jį nuskaičius
    # ecg_filtered = bandpass_filter(ecg, low=0.5, high=40, fs=fs, order=2)
    
    # Normalize the signal
    ecg_normalized = normalize(ecg)
    # ecg_normalized = normalize(ecg_filtered)
    
    # Segment the ECG into overlapping windows
    step = int(segment_length * (1 - overlap))
    segments = []
    indices = []
    for start in range(0, len(ecg_normalized) - segment_length + 1, step):
        segment = ecg_normalized[start:start + segment_length]
        if len(segment) == segment_length:
            segments.append(segment)
            indices.append(start)
    segments = np.array(segments)
    
    # Reshape for U-Net input (shape: [batch, segment_length, 1])
    segments = segments[:, :, np.newaxis]
    return segments, indices, ecg_normalized

# Function to merge sticking or overlapping intervals
def merge_intervals(indices, segment_length):
    if not indices:
        return []
    # Convert segment start indices to intervals
    intervals = []
    for idx in sorted(indices):
        intervals.append([idx, idx + segment_length - 1])
    
    # Merge overlapping or adjacent intervals
    merged = []
    current = intervals[0]
    for next_interval in intervals[1:]:
        if next_interval[0] <= current[1] + 1:  # Overlapping or adjacent
            current[1] = max(current[1], next_interval[1])
        else:
            merged.append(current)
            current = next_interval
    merged.append(current)
    return merged

# Postprocessing function to detect and merge noisy fragments
def detect_noisy_fragments(original, denoised, indices, segment_length, overlap, threshold=0.1):
    noisy_indices = []
    residual = np.abs(original - denoised)
    
    # Identify noisy segments
    for i, start_idx in enumerate(indices):
        segment_residual = residual[start_idx:start_idx + segment_length]
        mean_residual = np.mean(segment_residual)
        if mean_residual > threshold:
            noisy_indices.append(start_idx)
       
    # Merge noisy intervals
    noisy_intervals = merge_intervals(noisy_indices, segment_length)
    return noisy_intervals

def merge_lists_of_tuples(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not intervals:
        return []

    # Sort intervals by start index
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]

    for current in intervals[1:]:
        prev_start, prev_end = merged[-1]
        curr_start, curr_end = current

        if curr_start <= prev_end + 1:  # Overlapping or adjacent
            merged[-1] = (prev_start, max(prev_end, curr_end))  # Merge
        else:
            merged.append(current)

    return merged



def detect_motions(ecg_data, model, fs, segment_length, overlap, threshold):
    """
    Full ECG denoising pipeline using a trained model.

    Parameters:
    - ecg_data: np.ndarray, raw ECG signal
    - model: trained Keras model (e.g., U-Net)
    - fs: int, sampling frequency
    - segment_length: int, length of each segment for processing
    - overlap: float, fraction of overlap between segments
    - threshold: float, noise detection threshold

    Returns:
    - denoised_signal: np.ndarray
    - noisy_intervals: list of (start, end) indices
    """
    
    # Step 1: Preprocess
    segments, segment_indices, ecg_normalized = preprocess_ecg(ecg_data, segment_length,  overlap, fs)

    # Step 2: Predict
    denoised_segments = model.predict(segments, verbose=0)

    # Step 3: Reconstruct full signal
    denoised_signal = np.zeros_like(ecg_normalized)
    count = np.zeros_like(ecg_normalized)
    for i, start_idx in enumerate(segment_indices):
        end_idx = start_idx + segment_length
        denoised_signal[start_idx:end_idx] += denoised_segments[i, :, 0]
        count[start_idx:end_idx] += 1
    count[count == 0] = 1
    denoised_signal /= count

    # Step 4: Detect noisy intervals
    noisy_intervals = detect_noisy_fragments(ecg_normalized, denoised_signal, segment_indices, segment_length, overlap, threshold)
    noisy_indices = [tuple(interval) for interval in noisy_intervals]
    
    return denoised_signal, noisy_indices


def load_model_u_net(model_path, segment_length):
    
    # Load the trained U-Net model in Keras format
    try:
        model: Model = cast(Model, keras.saving.load_model(str(model_path)))  # Keras v3 loader
    except Exception as e:
        raise ValueError(f"Failed to load model from {model_path}: {e}")

    if model is None:
        raise ValueError(f"Model loading returned None. Check if the file exists and is a valid Keras model: {model_path}")

    # Verify model input shape
    if not hasattr(model, "input_shape") or model.input_shape is None:
        raise ValueError(f"Loaded model does not have a valid input_shape attribute. Model: {model}")

    expected_input_shape = model.input_shape[1:]  # e.g., (1024, 1)
    if expected_input_shape != (segment_length, 1):
        raise ValueError(f"Model expects input shape {expected_input_shape}, but script uses ({segment_length}, 1)")

    return model



def get_motions_indices(signal: np.ndarray, cfg: PipelineConfig) -> List[Interval]:
    
    # detect motions indices and first merging
    
    # MotionsParams: cfg.motions
    fs = cfg.fs
    segment_length = cfg.motions.segment_length
    overlap = cfg.motions.overlap
    threshold = cfg.motions.threshold
    model_file_name = cfg.motions.model_file_name
    
    # Determine base dir: file's folder in .py, or CWD in notebook
    try:
        HERE = Path(__file__).resolve().parent  # works in .py
    except NameError:
        HERE = Path.cwd()                        # works in notebooks

    # Name of folder with unet model file: "model_u_net" (fixed)
    # Name of model unet file: model_file_name (from cfg)
    MODEL_DIR = (HERE / ".." / "model_u_net").resolve()
    model_path = MODEL_DIR / model_file_name
    print(f"Loading U-Net model from: {model_path}")
    
    model = load_model_u_net(model_path, segment_length)
    _, motions_indices = detect_motions(signal, model, fs, segment_length, overlap, threshold)

    # ajust and merge again motions fragments if needed
    mparams = cfg.merging
    # Convert times in seconds to samples
    t_gap_max_samples = int(mparams.t_gap_max_secs * fs)
    extra_interval_samples = int(mparams.extra_interval_secs * fs)
    t_start_gap_max_samples = int(mparams.t_start_gap_max_secs * fs)
    t_end_gap_max_samples = int(mparams.t_end_gap_max_secs * fs)
    motions_indices_merged = ajust_and_merge(len(signal), fs, motions_indices, t_gap_max_samples, extra_interval_samples, t_start_gap_max_samples, t_end_gap_max_samples)

    aparams = cfg.stitching
    # Convert times in seconds to samples
    sliding_window_size = int(aparams.sliding_window_size_secs * fs)
    main_window_size = int(aparams.main_window_size_secs * fs)
    # Adjusting of motions indices to soft stitching
    motions_indices_adjusted = adjust_noisy_intervals(signal, motions_indices_merged, main_window_size, sliding_window_size)

    return motions_indices_adjusted