"""Forecasting labels on a 1-second grid of the patient timeline.

Classes (code: name). Later codes overwrite earlier ones, so priority is ictal > postictal > gap > preictal:
    0 not_recorded, 1 interictal, 2 preictal, 3 gap (excluded), 4 ictal, 5 postictal (excluded)

Definitions (all from config `forecasting`):
    lead seizure: preceded by >= lead_min_seizure_free_h without seizures (measured from the previous
                  seizure's offset, or from the start of the timeline for the first seizure)
    preictal:     [onset - gap_s - preictal_min, onset - gap_s) before each LEAD seizure
    gap:          [onset - gap_s, onset) before each lead seizure
    ictal:        [onset, offset); if the offset is unknown (SUBER), the onset second only
    postictal:    [offset, offset + postictal_h) after every seizure
    interictal:   every other recorded second
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CLASSES = {0: "not_recorded", 1: "interictal", 2: "preictal", 3: "gap", 4: "ictal", 5: "postictal"}
CLASS_COLORS = {0: "#ffffff", 1: "#9ecae1", 2: "#fd8d3c", 3: "#bdbdbd", 4: "#d62728", 5: "#bcbddc"}


def lead_seizures(
    onsets_s: np.ndarray, offsets_s: np.ndarray, min_free_h: float, t_start: float = 0.0
) -> np.ndarray:
    """Boolean mask of lead seizures (inputs sorted by onset, timeline seconds)."""
    lead = np.zeros(len(onsets_s), dtype=bool)
    prev_end = t_start
    for i, (on, off) in enumerate(zip(onsets_s, offsets_s, strict=True)):
        lead[i] = (on - prev_end) >= min_free_h * 3600
        prev_end = max(prev_end, off if np.isfinite(off) else on)
    return lead


def label_timeline(
    rec: pd.DataFrame, sz: pd.DataFrame, params: dict
) -> tuple[np.ndarray, pd.DataFrame]:
    """Return (labels on a 1-s grid starting at t=0, seizure table with `is_lead` and `preictal_coverage`).

    rec needs t_s/t_end_s, sz needs t_onset_s/t_offset_s (offset may be NaN).
    """
    total = int(np.ceil(rec["t_end_s"].max()))
    lab = np.zeros(total, dtype=np.int8)
    for a, b in zip(
        rec["t_s"], rec["t_end_s"], strict=True
    ):  # recorded seconds start as interictal
        lab[int(a) : int(np.ceil(b))] = 1
    recorded = lab == 1

    sz = sz.dropna(subset=["t_onset_s"]).sort_values("t_onset_s").reset_index(drop=True)
    on = sz["t_onset_s"].to_numpy(float)
    off = sz["t_offset_s"].to_numpy(float)
    off_eff = np.where(np.isfinite(off), off, on + 1)  # unknown offset -> 1 s ictal mark
    sz["is_lead"] = lead_seizures(on, off, params["lead_min_seizure_free_h"])

    pre = params["preictal_min"] * 60
    gap = params["gap_s"]
    post = params["postictal_h"] * 3600

    def paint(a: float, b: float, code: int) -> None:
        a, b = max(int(a), 0), min(int(np.ceil(b)), total)
        if b > a:
            lab[a:b] = np.where(recorded[a:b], code, 0)

    for o, is_lead in zip(on, sz["is_lead"], strict=True):
        if is_lead:
            paint(o - gap - pre, o - gap, 2)
            paint(o - gap, o, 3)
    for e in off_eff:
        paint(e, e + post, 5)
    for o, e in zip(on, off_eff, strict=True):
        paint(o, e, 4)
    # Coverage = fraction of the nominal pre-ictal window that ends up labelled pre-ictal
    # (lower than 1 when the window falls in a recording gap or before the first recording)
    cover = []
    for o, is_lead in zip(on, sz["is_lead"], strict=True):
        a, b = int(o - gap - pre), int(o - gap)
        if not is_lead:
            cover.append(np.nan)
        else:
            n_pre = int((lab[max(a, 0) : max(b, 0)] == 2).sum())
            cover.append(n_pre / (b - a))
    sz["preictal_coverage"] = cover
    return lab, sz


def class_hours(lab: np.ndarray) -> dict[str, float]:
    """Hours per class (1 grid step = 1 s)."""
    counts = np.bincount(lab, minlength=len(CLASSES))
    return {CLASSES[k]: counts[k] / 3600 for k in CLASSES}


def segments(lab: np.ndarray) -> pd.DataFrame:
    """Run-length encode the label grid into (start_s, end_s, code) for plotting."""
    if lab.size == 0:
        return pd.DataFrame(columns=["start_s", "end_s", "code"])
    change = np.flatnonzero(np.diff(lab)) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, lab.size]
    return pd.DataFrame({"start_s": starts, "end_s": ends, "code": lab[starts]})


def label_timeline_per_file(
    rec: pd.DataFrame, sz: pd.DataFrame, params: dict
) -> tuple[np.ndarray, pd.DataFrame]:
    """Label each recording independently (used when gaps between files are unknown, e.g. SeizeIT2).

    Lead seizures and pre-ictal windows are judged within the file only: a seizure early in a file cannot be
    a lead seizure because the preceding hours were not observed. Returns the same outputs as label_timeline,
    with the per-file grids placed at each file's t_s on the global (back-to-back) timeline.
    """
    total = int(np.ceil(rec["t_end_s"].max()))
    lab = np.zeros(total, dtype=np.int8)
    parts = []
    for _, r in rec.iterrows():
        r0 = pd.DataFrame({"t_s": [0.0], "t_end_s": [r["duration_s"]]})
        s0 = sz[sz["file"] == r["file"]].copy()
        s0["t_onset_s"] -= r["t_s"]  # file-local seconds
        s0["t_offset_s"] -= r["t_s"]
        l0, s0 = label_timeline(r0, s0, params)
        a = int(r["t_s"])
        lab[a : a + len(l0)] = l0[: total - a]
        s0["t_onset_s"] += r["t_s"]
        s0["t_offset_s"] += r["t_s"]
        parts.append(s0)
    return lab, (pd.concat(parts, ignore_index=True) if parts else sz.assign(is_lead=False))
