"""Plot helpers: stacked raw traces in µV, consistent seizure shading, saving figures to derivatives/."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def stacked(
    x: np.ndarray,
    fs: float,
    names: list[str],
    t0_s: float = 0.0,
    title: str = "",
    spacing_uv: float | None = None,
    shade: list[tuple[float, float]] | None = None,
    shade_color: str = "#d62728",
    shade_alpha: float = 0.25,
    ax=None,
    marker: bool = False,
):
    """Stacked multichannel plot. x: [n_ch, n] in µV, time axis in seconds from t0_s.

    spacing_uv: vertical distance between channels; default = 2 x the largest per-channel 99th
    percentile of |x - median| (robust to a few spikes). The value is printed in the y-label so
    amplitudes stay readable. shade: list of (start_s, end_s) seizure intervals in the same time axis.
    """
    n_ch, n = x.shape
    t = t0_s + np.arange(n) / fs  # sample index -> seconds
    centred = x - np.nanmedian(x, axis=1, keepdims=True)
    if spacing_uv is None:
        spacing_uv = float(2 * np.nanmax(np.nanpercentile(np.abs(centred), 99, axis=1)))
        spacing_uv = spacing_uv if np.isfinite(spacing_uv) and spacing_uv > 0 else 100.0
    if ax is None:
        _, ax = plt.subplots(figsize=(14, max(2.5, 0.45 * n_ch + 1)))
    for i in range(n_ch):
        y = centred[i] - i * spacing_uv  # channel 0 on top
        ax.plot(t, y, lw=0.6, color="k", marker="." if marker else None, ms=2)
    for a, b in shade or []:
        ax.axvspan(a, b, color=shade_color, alpha=shade_alpha, lw=0)
    ax.set_yticks([-i * spacing_uv for i in range(n_ch)], names, fontsize=8)
    ax.set_ylabel(f"channels (spacing {spacing_uv:.0f} µV)")
    ax.set_xlabel("time (s)")
    ax.set_xlim(t[0], t[-1] if n > 1 else t[0] + 1)
    ax.set_title(title)
    return ax


def savefig(fig_or_ax, path: Path | str, dpi: int = 120) -> Path:
    """Save a figure (or the figure of an axis) as PNG in derivatives/ and return the path."""
    fig = (
        fig_or_ax.figure
        if hasattr(fig_or_ax, "figure") and not hasattr(fig_or_ax, "savefig")
        else fig_or_ax
    )
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    return p
