# ecg_pipeline/__init__.py
"""
Public API for ecg_pipeline.
Keep imports light; avoid circular imports.
"""

from .config import (
    FilterParams, OutliersParams, RDropoutsParams, MotionsParams,
    PipelineConfig, load_config_yaml,
)
from .index_map import (
    Interval, IndexMap, normalize_intervals, merge_intervals, clamp_intervals,
    project_samples,
)
from .steps import (
    remove_gaps, remove_intervals_and_build_map, check_config,
)
try:
    from .io_utils import (
        load_ecg_npy, load_intervals, save_intervals_json, save_numpy_array,
    )
except Exception as exc:
    # Optional deps like h5py may be missing; delay failure until the call site.
    def _missing_io_utils(*_: object, **__: object):  # pragma: no cover - helper for stubs
        raise ImportError("Failed to import io_utils; install optional dependencies like h5py") from exc

    load_ecg_npy = load_intervals = save_intervals_json = save_numpy_array = _missing_io_utils  # type: ignore

from .outliers import get_outliers_indices
from .rdropouts import detect_rdropouts
from .motions import detect_motions


from .pipeline import ECGDenoisingPipeline, PipelineResult
from .plotting import plot_signal_with_spans

# Optional niceties — only if this DOES NOT import from ecg_pipeline (root)
try:
    from .utils import (
        filter_ecg,
        friendly_print_paths,
        friendly_print_cfg,
        print_intervals_dict,
        convert_seconds_to_hms,
        get_rpeaks,
    )  # noqa: F401
except Exception:
    # If pretty has heavy deps or causes cycles, don't block the package import
    pass

__all__ = [
    "FilterParams", "OutliersParams", "RDropoutsParams", "MotionsParams",
    "PipelineConfig", "load_config_yaml",
    "Interval", "IndexMap", "normalize_intervals", "merge_intervals", "clamp_intervals",
    "project_samples",
    "remove_gaps", "filter_ecg", "get_outliers_indices", "detect_rdropouts", "detect_motions",
    "remove_intervals_and_build_map", "check_config",
    "ECGDenoisingPipeline", "PipelineResult",
    "plot_signal_with_spans",
    "friendly_print_paths", "friendly_print_cfg", "print_intervals_dict",
    "convert_seconds_to_hms", "get_rpeaks",
    "load_ecg_npy", "load_intervals", "save_intervals_json", "save_numpy_array",
]
