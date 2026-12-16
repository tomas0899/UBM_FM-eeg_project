"""Spectral helpers: Welch PSD of a segment and a spectrogram of a long window."""

from __future__ import annotations

import numpy as np
from scipy.signal import spectrogram, welch


def psd(x: np.ndarray, fs: float, seg_s: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD per channel. x: [n_ch, n] in µV. Returns (freqs, psd [n_ch, n_freqs] in µV²/Hz).

    NaNs (gaps) are removed per channel before the estimate.
    """
    nper = int(seg_s * fs)
    out, f = [], None
    for ch in x:
        v = ch[~np.isnan(ch)]
        f, p = welch(v - v.mean(), fs=fs, nperseg=min(nper, v.size))
        out.append(p)
    return f, np.array(out)


def long_spectrogram(x: np.ndarray, fs: float, seg_s: float = 4.0, fmax: float = 80.0):
    """Spectrogram of one channel over a long window (e.g. 1 h), 50 % overlap.

    Returns (t in s, f in Hz, power in dB re 1 µV²/Hz), frequencies limited to fmax. NaNs set to 0
    (gaps appear as very low power).
    """
    v = np.nan_to_num(x - np.nanmean(x))
    nper = int(seg_s * fs)
    f, t, s = spectrogram(v, fs=fs, nperseg=nper, noverlap=nper // 2)
    keep = f <= fmax
    return t, f[keep], 10 * np.log10(s[keep] + 1e-12)
