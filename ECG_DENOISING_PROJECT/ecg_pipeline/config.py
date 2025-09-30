from dataclasses import dataclass, field
from typing import Optional, Literal
import yaml

@dataclass
class FilterParams:
    enabled: bool = True
    method: Literal["butterworth", "fir", "bessel", "savgol"] = "butterworth" 
    # Can be one of "butterworth", "fir", "bessel" or "savgol"
    # order (int) – Only used if method is "butterworth" or "savgol". Order of the filter (default is 2).
    type: Literal["highpass", "bandpass"] = "bandpass"
    lowcut: Optional[float] = 0.5     # Hz (used in highpass or bandpass)
    highcut: Optional[float] = 90.0   # Hz (used only in bandpass)
    order: int = 5

@dataclass
class OutliersParams:
    enabled: bool = True
    ekg_min: float = -3.0
    ekg_max: float = 4.0
    length_fragment: int = 200

@dataclass
class RDropoutsParams:
    enabled: bool = True
    HR_MIN: int = 20  # HR
    HR_MAX: int = 220 # HR
    len_frag: int = 2000  # Length of each fragment, 10 secs
    step_size: int = 100 

@dataclass
class MotionsParams:
    enabled: bool = True
    model_file_name: str = "resunet_ecg_1024_0_5_0_6.keras"  # unet model file name
    segment_length: int = 1024 # Segment length
    overlap: float = 0.5          # Overlap fraction
    threshold = 0.08  # Residual threshold for noise detection (tune as needed)
    

@dataclass
class MergingParams:
    enabled: bool = True
    t_gap_max_secs: float = 10.0 # t_gap_max_secs: maximum allowed gap (in seconds) between two intervals before they are merged (default 30 s).
    extra_interval_secs: float = 10.0   # extra_interval_secs: additional time (in seconds) to consider for merging intervals (default 5 s).
    t_start_gap_max_secs: float = 10.0 # t_start_gap_max_secs: maximum allowed gap (in seconds) at the start of the signal (default 10 s).
    t_end_gap_max_secs:  float = 10.0   # t_end_gap_max_secs: maximum allowed gap (in seconds) at the end of the signal (default 10 s).

@dataclass
class StitchingParams:
    enabled: bool = True
    # Nustatome pagrindinio lango main_window plotį, kuriame ieškosime apsijungimo vietos
    # ir šliaužiančio lango slicing_window plotį, kuriuo žingsniuosime per signalą
    sliding_window_size_secs: float = 1.0 # slicing window
    main_window_size_secs: float = 5.0  # main window_size = slicing_window_size * 5
    
@dataclass
class PipelineConfig:
    DEBUG: bool = False
    fs: int = 200
    memory_lean: bool = True
    filter: FilterParams = field(default_factory=FilterParams)
    outliers: OutliersParams = field(default_factory=OutliersParams)
    rdropouts: RDropoutsParams = field(default_factory=RDropoutsParams)
    motions: MotionsParams = field(default_factory=MotionsParams)
    merging: MergingParams = field(default_factory=MergingParams)
    stitching: StitchingParams = field(default_factory=StitchingParams)

def load_config_yaml(path: str) -> PipelineConfig:
    """Load config from a YAML file into PipelineConfig dataclasses."""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    def merge_dataclass(dc_cls, values):
        obj = dc_cls()
        for k, v in (values or {}).items():
            if hasattr(obj, k):
                setattr(obj, k, v)
        return obj

    filter_cfg = merge_dataclass(FilterParams, data.get("filter"))
    outliers_cfg = merge_dataclass(OutliersParams, data.get("outliers"))
    rdrop_cfg = merge_dataclass(RDropoutsParams, data.get("rdropouts"))
    motions_cfg = merge_dataclass(MotionsParams, data.get("motions"))

    cfg = PipelineConfig(
        fs=data.get("fs", 200),
        memory_lean=data.get("memory_lean", True),
        filter=filter_cfg,
        outliers=outliers_cfg,
        rdropouts=rdrop_cfg,
        motions=motions_cfg,
    )
    return cfg