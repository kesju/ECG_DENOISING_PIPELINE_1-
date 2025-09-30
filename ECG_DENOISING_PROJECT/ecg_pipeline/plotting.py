from __future__ import annotations
from typing import Dict, List, Tuple, Optional, cast
import numpy as np
import matplotlib.pyplot as plt
from numpy.typing import NDArray

from .index_map import Interval

def _span(ax, spans: List[Interval], label: str, alpha: float = 0.3):
    if not spans:
        return
    for (s, e) in spans:
        ax.axvspan(s, e, alpha=alpha, label=label)

def plot_signal_with_spans(
    x: np.ndarray,
    spans_dict: Dict[str, List[Interval]],
    fs: int,
    title: str = "",
    show: bool = True,
    save_path: Optional[str] = None,
    rpeaks_samples: Optional[NDArray[np.int_]] = None,
):
    """Plot signal with colored spans for different labels and optional R-peak markers.

    Args:
        x: Signal values, indexed by samples.
        spans_dict: Mapping of label -> list of (start_sample, end_sample) spans.
        fs: Sampling rate (Hz), used for axis labeling only.
        title: Plot title.
        show: Whether to display the plot.
        save_path: If provided, save figure to this path.
        rpeaks_samples: np.ndarray[int] of R-peak sample indices to overlay.

    Note: colors are left to Matplotlib defaults; labels will auto-legend.
    """
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(x, linewidth=1.0)
    for label, spans in spans_dict.items():
        _span(ax, spans, label=label, alpha=0.25)

    # Overlay R-peak markers if provided
    if rpeaks_samples is not None:
        rpeaks = np.asarray(cast(NDArray[np.int_], rpeaks_samples), dtype=int).ravel()
        if rpeaks.size:
            n = x.shape[0]
            # keep only valid indices
            mask = (rpeaks >= 0) & (rpeaks < n)
            rpeaks = rpeaks[mask]
            if rpeaks.size:
                ax.scatter(
                    rpeaks,
                    x[rpeaks],
                    c="red",
                    s=15,
                    marker="o",
                    label="R-peaks",
                    zorder=3,
                )
    ax.set_title(title)
    ax.set_xlabel("Samples (fs=%d Hz)" % fs)
    ax.set_ylabel("Amplitude")
    handles, labels = ax.get_legend_handles_labels()
    # Deduplicate labels
    uniq = dict(zip(labels, handles))
    if uniq:
        ax.legend(uniq.values(), uniq.keys(), loc="upper right", ncol=4, fontsize=8, framealpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)