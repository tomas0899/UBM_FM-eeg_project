"""Recording continuity: gaps, overlaps and a Gantt-style plot of a patient's recordings."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .labels import CLASS_COLORS, CLASSES


def gaps_table(rec: pd.DataFrame) -> pd.DataFrame:
    """One row per consecutive pair of recordings (sorted by t_s): gap_s > 0 is a gap, < 0 an overlap."""
    r = rec.sort_values("t_s").reset_index(drop=True)
    g = pd.DataFrame(
        {
            "file_before": r["file"].iloc[:-1].values,
            "file_after": r["file"].iloc[1:].values,
            "gap_s": (r["t_s"].iloc[1:].values - r["t_end_s"].iloc[:-1].values),
        }
    )
    return g


def continuity_stats(rec: pd.DataFrame, tol_s: float = 1.0) -> dict:
    """Totals in hours. Gaps/overlaps smaller than tol_s (e.g. T0 rounding to 1 s) count as contiguous."""
    g = gaps_table(rec)
    span = rec["t_end_s"].max() - rec["t_s"].min()
    recorded = rec["duration_s"].sum()
    return {
        "n_files": int(len(rec)),
        "recorded_h": recorded / 3600,
        "span_h": span / 3600,
        "gap_h": g.loc[g["gap_s"] > tol_s, "gap_s"].sum() / 3600,
        "n_gaps": int((g["gap_s"] > tol_s).sum()),
        "n_contiguous": int((g["gap_s"].abs() <= tol_s).sum()),
        "n_overlaps": int((g["gap_s"] < -tol_s).sum()),
        "overlap_h": -g.loc[g["gap_s"] < -tol_s, "gap_s"].sum() / 3600,
        "longest_gap_h": max(g["gap_s"].max(), 0) / 3600 if len(g) else 0.0,
        "continuity": recorded / span if span > 0 else np.nan,  # 1.0 = no gaps
    }


def plot_gantt(
    rec: pd.DataFrame,
    sz: pd.DataFrame,
    title: str,
    seizure_color: str,
    unit: str = "h",
    label_segments: pd.DataFrame | None = None,
    ax=None,
):
    """Recordings as bars on the patient timeline, seizures as vertical lines.

    If `label_segments` (from labels.segments) is given, a second row shows the forecasting classes.
    x axis: hours (or days with unit='d') since the first recording.
    """
    k = 3600 if unit == "h" else 86400
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 3.2 if label_segments is None else 4))
    bars = [(a / k, (b - a) / k) for a, b in zip(rec["t_s"], rec["t_end_s"], strict=True)]
    ax.broken_barh(bars, (1.0, 0.8), facecolors="#4c72b0", edgecolor="white", linewidth=0.3)
    for t in sz["t_onset_s"].dropna():
        ax.axvline(t / k, color=seizure_color, lw=1.0, alpha=0.9)
    yt, yl = [1.4], ["recordings"]
    if label_segments is not None:
        for code, grp in label_segments.groupby("code"):
            if code == 0:
                continue
            ax.broken_barh(
                [(a / k, (b - a) / k) for a, b in zip(grp["start_s"], grp["end_s"], strict=True)],
                (0.0, 0.8),
                facecolors=CLASS_COLORS[code],
                label=CLASSES[code],
            )
        yt, yl = [0.4, 1.4], ["forecasting\nclass", "recordings"]
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False)
    ax.set_yticks(yt, yl)
    ax.set_xlabel(f"time since first recording ({unit})")
    ax.set_title(title)
    ax.set_ylim(-0.2, 2.0)
    return ax
