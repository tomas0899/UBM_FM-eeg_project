"""Signal-quality metrics, computed in one streaming pass so a whole patient never sits in RAM.

Per channel: % flat windows, % clipped samples, % NaN, amplitude histogram (-> robust percentiles),
mean Welch PSD (-> line-noise ratio at 50 and 60 Hz).
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from scipy.signal import welch

HIST_EDGES = np.arange(-2000, 2000 + 5, 5.0)  # µV bins for the amplitude histogram (5 µV wide)


class ChannelQC:
    """Accumulates QC statistics for one channel over many chunks."""

    def __init__(self, fs: float, nperseg: int):
        self.fs, self.nperseg = fs, nperseg
        self.n = self.n_nan = self.n_clip = 0
        self.n_win = self.n_flat = 0
        self.hist = np.zeros(len(HIST_EDGES) - 1)
        self.below = self.above = 0  # samples outside the histogram range
        self.psd_sum: np.ndarray | None = None
        self.freqs: np.ndarray | None = None
        self.n_psd = 0

    def update(
        self,
        x: np.ndarray,
        phys_min: float | None,
        phys_max: float | None,
        flat_win: int,
        flat_std: float,
        clip_tol: float,
    ) -> None:
        """Add one chunk (1-D, µV)."""
        self.n += x.size
        nan = np.isnan(x)
        self.n_nan += int(nan.sum())
        v = x[~nan]
        if v.size == 0:
            return
        # Clipping: samples at (or within clip_tol of) the physical range limits of the file
        if phys_max is not None and phys_min is not None:
            self.n_clip += int(((v >= clip_tol * phys_max) | (v <= clip_tol * phys_min)).sum())
        # Flat: non-overlapping windows whose std is below the threshold
        k = v.size // flat_win
        if k:
            w = v[: k * flat_win].reshape(k, flat_win)
            self.n_win += k
            self.n_flat += int((w.std(axis=1) < flat_std).sum())
        h, _ = np.histogram(v, HIST_EDGES)
        self.hist += h
        self.below += int((v < HIST_EDGES[0]).sum())
        self.above += int((v > HIST_EDGES[-1]).sum())
        if v.size >= self.nperseg:
            f, p = welch(v - v.mean(), fs=self.fs, nperseg=self.nperseg)  # one-sided PSD, µV²/Hz
            self.psd_sum = p if self.psd_sum is None else self.psd_sum + p
            self.freqs = f
            self.n_psd += 1

    def percentile(self, q: float) -> float:
        """Approximate percentile from the histogram (bin centre resolution, 5 µV)."""
        cdf = np.cumsum(self.hist)
        if cdf[-1] == 0:
            return float("nan")
        i = int(np.searchsorted(cdf, q / 100 * cdf[-1]))
        return float((HIST_EDGES[i] + HIST_EDGES[min(i + 1, len(HIST_EDGES) - 1)]) / 2)

    def psd(self) -> tuple[np.ndarray, np.ndarray] | None:
        if self.psd_sum is None:
            return None
        return self.freqs, self.psd_sum / self.n_psd


def line_noise_ratio(
    freqs: np.ndarray, psd: np.ndarray, f0: float, half_band: float = 1.0
) -> float:
    """PSD at f0 ± half_band divided by the median PSD in the flanks (f0 ± 2..5 Hz). >1 means a peak."""
    if freqs is None or f0 + 5 > freqs[-1]:
        return float("nan")
    peak = psd[(freqs >= f0 - half_band) & (freqs <= f0 + half_band)].mean()
    flank = psd[((freqs >= f0 - 5) & (freqs <= f0 - 2)) | ((freqs >= f0 + 2) & (freqs <= f0 + 5))]
    return float(peak / np.median(flank)) if flank.size else float("nan")


def _channel_range(r: pd.Series, ch: str) -> tuple[float | None, float | None]:
    """Physical (min, max) of one channel for this file: EDF per-channel ranges (phys_json) when available,
    else the file-level phys_min/phys_max columns (SUBER), else unknown."""
    if isinstance(r.get("phys_json"), str):
        rng = json.loads(r["phys_json"])
        hit = rng.get(ch) or rng.get(
            re.sub(r"-\d+$", "", ch)
        )  # MNE adds -0/-1 to duplicated labels
        if hit:
            return float(hit[0]), float(hit[1])
    lo, hi = r.get("phys_min"), r.get("phys_max")
    if lo is None or hi is None or pd.isna(lo) or pd.isna(hi):
        return None, None
    return float(lo), float(hi)


def qc_recordings(
    adapter,
    patient: str,
    rec: pd.DataFrame,
    qc_cfg: dict,
    chunk_s: float = 600.0,
    channels: list[str] | None = None,
):
    """Stream through all recordings of a patient (chunk by chunk) and compute per-channel QC.

    Returns (table, (freqs, {channel: mean PSD}), {channel: amplitude histogram counts}).
    """
    acc: dict[str, ChannelQC] = {}
    for _, r in rec.iterrows():
        fs = float(r["fs"])
        flat_win = max(int(round(qc_cfg["flat_window_s"] * fs)), 2)  # seconds -> samples
        t = 0.0
        while t < r["duration_s"]:
            x, fs, names = adapter.read(r, t, min(t + chunk_s, r["duration_s"]), channels=channels)
            for i, ch in enumerate(names):
                if ch not in acc:
                    acc[ch] = ChannelQC(
                        fs, nperseg=int(4 * fs)
                    )  # 4-s Welch segments: 0.25 Hz resolution
                pmin, pmax = _channel_range(r, ch)
                acc[ch].update(
                    x[i], pmin, pmax, flat_win, qc_cfg["flat_std_uv"], qc_cfg["clip_tol"]
                )
            t += chunk_s
    rows, psds, freqs = [], {}, None
    for ch, a in acc.items():
        p = a.psd()
        if p is not None:
            freqs, psds[ch] = p
        rows.append(
            {
                "channel": ch,
                "hours": a.n / a.fs / 3600,
                "pct_nan": 100 * a.n_nan / max(a.n, 1),
                "pct_flat_windows": 100 * a.n_flat / max(a.n_win, 1),
                "pct_clipped": 100 * a.n_clip / max(a.n, 1),
                "p01_uv": a.percentile(1),
                "p25_uv": a.percentile(25),
                "median_uv": a.percentile(50),
                "p75_uv": a.percentile(75),
                "p99_uv": a.percentile(99),
                "pct_outside_hist": 100 * (a.below + a.above) / max(a.n, 1),
                "line_50hz_ratio": line_noise_ratio(*(p if p else (None, None)), 50.0),
                "line_60hz_ratio": line_noise_ratio(*(p if p else (None, None)), 60.0),
            }
        )
    table = pd.DataFrame(rows)
    hist = {ch: a.hist for ch, a in acc.items()}
    return table, (freqs, psds), hist


def patient_qc(adapter, patient: str, rec: pd.DataFrame, qc_cfg: dict, force: bool = False):
    """Cached wrapper around qc_recordings: returns (qc table, PSD table, histogram table).

    PSD table: column `freq_hz` + one column per channel (mean Welch PSD, µV²/Hz).
    Histogram table: column `bin_left_uv` + one column per channel (sample counts per 5-µV bin).
    """
    from .cache import load_table, save_table

    base = adapter.out(patient, "qc")
    names = ("qc_table", "qc_psd", "qc_hist")
    try:
        if force:
            raise FileNotFoundError
        return tuple(load_table(base / n) for n in names)
    except (FileNotFoundError, OSError):
        table, (freqs, psds), hist = qc_recordings(adapter, patient, rec, qc_cfg)
        psd_df = pd.DataFrame({"freq_hz": freqs, **psds})
        hist_df = pd.DataFrame({"bin_left_uv": HIST_EDGES[:-1], **hist})
        for n, df in zip(names, (table, psd_df, hist_df), strict=True):
            save_table(df, base / n)
        return table, psd_df, hist_df
