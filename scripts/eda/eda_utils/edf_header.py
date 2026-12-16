"""Exact EDF / EDF+ header parser (reads only the header bytes, never the signal).

We parse the header ourselves instead of using MNE because MNE renames duplicated channels
(e.g. CHB-MIT `T8-P8` -> `T8-P8-0`, `T8-P8-1`) and hides physical/digital ranges; for EDA we want
exactly what is written in the file.

EDF layout: 256-byte fixed header, then ns * 256 bytes of per-signal fields, then data records.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

# (field name, width in bytes) of each per-signal block, in file order
_SIGNAL_FIELDS = [
    ("label", 16),
    ("transducer", 80),
    ("phys_dim", 8),
    ("phys_min", 8),
    ("phys_max", 8),
    ("dig_min", 8),
    ("dig_max", 8),
    ("prefilter", 80),
    ("n_samples_per_record", 8),
    ("reserved", 32),
]


def _parse_start(date_str: str, time_str: str) -> dt.datetime | None:
    """EDF start date dd.mm.yy and time hh.mm.ss -> datetime (yy 85-99 -> 19yy, else 20yy, per EDF spec)."""
    try:
        d, m, y = (int(x) for x in date_str.split("."))
        hh, mm, ss = (int(x) for x in time_str.split("."))
    except ValueError:
        return None
    year = 1900 + y if y >= 85 else 2000 + y
    try:
        return dt.datetime(year, m, d, hh, mm, ss)
    except ValueError:
        return None


def read_edf_header(path: Path | str) -> dict:
    """Return the file-level header fields and a per-signal DataFrame.

    Keys: path, version, patient_id, recording_id, start_date_raw, start_time_raw, start (datetime or None),
    header_bytes, reserved (EDF+C / EDF+D / ''), n_records, record_duration_s, n_signals, duration_s,
    file_bytes, expected_bytes, signals (DataFrame with one row per signal incl. fs).
    """
    path = Path(path)
    with open(path, "rb") as f:
        fixed = f.read(256).decode("latin-1")
        ns = int(fixed[252:256])
        sig_bytes = f.read(ns * 256).decode("latin-1")

    hdr = {
        "path": str(path),
        "version": fixed[0:8].strip(),
        "patient_id": fixed[8:88].strip(),
        "recording_id": fixed[88:168].strip(),
        "start_date_raw": fixed[168:176].strip(),
        "start_time_raw": fixed[176:184].strip(),
        "header_bytes": int(fixed[184:192]),
        "reserved": fixed[192:236].strip(),
        "n_records": int(fixed[236:244]),
        "record_duration_s": float(fixed[244:252]),
        "n_signals": ns,
    }
    hdr["start"] = _parse_start(hdr["start_date_raw"], hdr["start_time_raw"])

    # Per-signal fields are stored field by field: all labels, then all transducers, ...
    signals: dict[str, list[str]] = {}
    pos = 0
    for name, width in _SIGNAL_FIELDS:
        signals[name] = [
            sig_bytes[pos + i * width : pos + (i + 1) * width].strip() for i in range(ns)
        ]
        pos += ns * width
    sig = pd.DataFrame(signals).drop(columns="reserved")
    for col in ("phys_min", "phys_max"):
        sig[col] = pd.to_numeric(sig[col], errors="coerce")
    for col in ("dig_min", "dig_max", "n_samples_per_record"):
        sig[col] = pd.to_numeric(sig[col], errors="coerce").astype("Int64")
    # Sampling rate per signal = samples per record / record duration (s)
    sig["fs"] = sig["n_samples_per_record"].astype(float) / hdr["record_duration_s"]
    sig["is_annotation"] = sig["label"].str.contains("EDF Annotations", regex=False)
    hdr["signals"] = sig

    hdr["duration_s"] = hdr["n_records"] * hdr["record_duration_s"]
    # Each sample is a 2-byte integer; size check detects truncated files or trailing bytes
    samples_per_record = int(sig["n_samples_per_record"].sum())
    hdr["expected_bytes"] = hdr["header_bytes"] + hdr["n_records"] * samples_per_record * 2
    hdr["file_bytes"] = path.stat().st_size
    return hdr
