"""Seizure annotation parsers. Each returns a table with eda_utils.SEIZURE_COLUMNS (+ dataset extras).

Common table:
    patient, file, onset_abs, offset_abs, onset_s_in_file, duration_s, seizure_type, source, time_ref
`time_ref` says how much the absolute times can be trusted:
    "real"        real calendar date + clock time (SUBER)
    "clock_only"  real clock time on a fake/anonymised date (CHB-MIT, Siena)
    "none"        no usable absolute time (SeizeIT2: every run starts 2000-01-01 00:00)
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import SEIZURE_COLUMNS

# ---------------------------------------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------------------------------------


def clock_to_seconds(text: str) -> float | None:
    """Parse the first clock time `h[h]{.:}mm{.:}ss` in `text` into seconds since 00:00.

    Hours may be >= 24 (CHB-MIT writes 24:10:00, 25:..). Whitespace inside the time is removed first
    (Siena has `1 6.49.25`). Returns None if no time is found.
    """
    compact = re.sub(r"\s+", "", text)
    m = re.search(r"(\d{1,2})[.:](\d{2})[.:](\d{2})", compact)
    if not m:
        return None
    h, mi, s = (int(g) for g in m.groups())
    return h * 3600 + mi * 60 + s


def check_seizures(sz: pd.DataFrame, file_durations: dict[str, float]) -> pd.DataFrame:
    """Add sanity-check columns: in_recording, positive_duration, overlaps_next.

    `file_durations` maps file name -> duration (s). Offsets beyond the end of the file are flagged.
    """
    sz = sz.sort_values(["file", "onset_s_in_file"]).reset_index(drop=True)
    dur_file = sz["file"].map(file_durations)
    end_in_file = sz["onset_s_in_file"] + sz["duration_s"].fillna(
        0
    )  # unknown duration -> onset only
    sz["in_recording"] = (sz["onset_s_in_file"] >= 0) & (end_in_file <= dur_file + 1e-6)
    sz["positive_duration"] = (sz["duration_s"] > 0).astype("boolean")
    sz.loc[sz["duration_s"].isna(), "positive_duration"] = pd.NA  # unknown, not False
    # Overlap: the next seizure in the same file starts before this one ends
    nxt = sz.groupby("file")["onset_s_in_file"].shift(-1)
    sz["overlaps_next"] = (nxt < end_in_file).fillna(False)
    return sz


# ---------------------------------------------------------------------------------------------------------
# CHB-MIT: chbXX-summary.txt
# ---------------------------------------------------------------------------------------------------------

_CHB_FILE = re.compile(r"^File Name:\s*(\S+)")
_CHB_FSTART = re.compile(r"^File Start Time:\s*(.+)")
_CHB_FEND = re.compile(r"^File End Time:\s*(.+)")
_CHB_NSZ = re.compile(r"^Number of Seizures in File:\s*(\d+)")
# Both `Seizure Start Time: 2996 seconds` and `Seizure 1 Start Time:  2996 seconds`
_CHB_SZ = re.compile(r"^Seizure\s*(\d*)\s*(Start|End) Time:\s*(\d+)\s*seconds", re.IGNORECASE)
_CHB_CHAN = re.compile(r"^Channel\s+(\d+):\s*(.*)$")


def parse_chbmit_summary(path: Path | str) -> tuple[pd.DataFrame, pd.DataFrame, list[list[str]]]:
    """Parse a CHB-MIT summary file.

    Returns:
        files: one row per listed file (file, clock_start_s, clock_end_s, n_seizures_listed, channel_block)
        seizures: common seizure table (onset_abs/offset_abs left empty: built later from the timeline)
        channel_blocks: list of channel-name lists (block 0 = initial list, then each "Channels changed:")
    """
    lines = Path(path).read_text(errors="replace").splitlines()
    patient = Path(path).name.split("-")[0]
    files, seizures, blocks = [], [], []
    current_file: dict | None = None
    pending_onset: float | None = None
    reading_channels = False

    for raw in lines:
        line = raw.strip()
        if line.startswith("Channels in EDF Files") or line.startswith("Channels changed"):
            blocks.append([])  # a new channel block starts; following "Channel N:" lines fill it
            reading_channels = True
            continue
        m = _CHB_CHAN.match(line)
        if m and reading_channels:
            blocks[-1].append(m.group(2).strip())
            continue
        if m := _CHB_FILE.match(line):
            reading_channels = False
            current_file = {
                "patient": patient,
                "file": m.group(1),
                "clock_start_s": np.nan,
                "clock_end_s": np.nan,
                "n_seizures_listed": 0,
                "channel_block": max(len(blocks) - 1, 0),
            }
            files.append(current_file)
            continue
        if current_file is None:
            continue
        if m := _CHB_FSTART.match(line):
            current_file["clock_start_s"] = clock_to_seconds(m.group(1))
        elif m := _CHB_FEND.match(line):
            current_file["clock_end_s"] = clock_to_seconds(m.group(1))
        elif m := _CHB_NSZ.match(line):
            current_file["n_seizures_listed"] = int(m.group(1))
        elif m := _CHB_SZ.match(line):
            seconds = float(m.group(3))
            if m.group(2).lower() == "start":
                pending_onset = seconds
            elif pending_onset is not None:
                seizures.append(
                    {
                        "patient": patient,
                        "file": current_file["file"],
                        "onset_abs": pd.NaT,
                        "offset_abs": pd.NaT,
                        "onset_s_in_file": pending_onset,
                        "duration_s": seconds - pending_onset,
                        "seizure_type": None,  # CHB-MIT gives no seizure types
                        "source": "summary.txt",
                        "time_ref": "clock_only",
                    }
                )
                pending_onset = None

    sz = pd.DataFrame(seizures, columns=SEIZURE_COLUMNS)
    return pd.DataFrame(files), sz, blocks


# ---------------------------------------------------------------------------------------------------------
# Siena: Seizures-list-PNxx.txt (clock times, many typos)
# ---------------------------------------------------------------------------------------------------------


def _siena_onset(value: str, preference: str) -> tuple[float | None, str]:
    """Pick the onset from a Siena `start time` value.

    Handles `15.43.53 (CLINICAL ONSET); 15.43.59 (ELECTRIC ONSET)`: returns the preferred kind if present.
    Returns (seconds, kind) with kind in {"electric", "clinical", "unspecified"}.
    """
    parts = re.split(r";", value)
    found = {}
    for part in parts:
        kind = (
            "clinical"
            if "CLINICAL" in part.upper()
            else "electric"
            if "ELECTRIC" in part.upper()
            else None
        )
        t = clock_to_seconds(part)
        if t is not None and kind:
            found[kind] = t
    if found:
        kind = preference if preference in found else next(iter(found))
        return found[kind], kind
    return clock_to_seconds(value), "unspecified"


def normalise_siena_filename(
    name: str, available: list[str], patient: str
) -> tuple[str | None, str]:
    """Map a file name written in the list onto a real EDF name.

    Fixes seen in the data: `PNO6-1.edf` (letter O), `PN01.edf`, `PN11-.edf`, trailing spaces.
    Returns (resolved name or None, how it was resolved).
    """
    n = name.strip()
    if n in available:
        return n, "exact"
    fixed = re.sub(r"^PNO", "PN0", n)  # letter O typed instead of zero
    if fixed in available:
        return fixed, "fixed_letter_O"
    own = [a for a in available if a.startswith(patient)]
    if len(own) == 1:
        return own[0], "only_file_of_patient"
    stem = fixed.replace(".edf", "").rstrip("-")
    if f"{stem}-1.edf" in available:
        return f"{stem}-1.edf", "assumed_run_1"
    return None, "unresolved"


def parse_siena_list(
    path: Path | str, available_files: list[str], onset_preference: str = "electric"
) -> pd.DataFrame:
    """Parse a Siena seizure list into raw clock-time records (no file-offset conversion yet).

    Returns one row per seizure with: patient, seizure_n, file_written, file, file_resolution,
    reg_start_clock_s, reg_end_clock_s, onset_clock_s, offset_clock_s, onset_kind, raw_start, raw_end.
    Convert to in-file offsets with `siena_to_common` once EDF start times are known.
    """
    text = Path(path).read_text(errors="replace")
    patient = Path(path).stem.replace("Seizures-list-", "")
    rows: list[dict] = []
    cur = {"file_written": None, "reg_start": None, "reg_end": None}
    sz_n = 0
    current: dict | None = None

    for raw in text.splitlines():
        line = raw.strip()
        low = line.lower()
        if not line or low.startswith("channel"):
            continue
        if low.startswith("seizure n"):
            m = re.search(r"seizure n\s*(\d+)", low)
            sz_n = int(m.group(1)) if m else sz_n + 1
            continue
        if low.startswith("file name"):
            cur = {
                "file_written": line.split(":", 1)[1].strip(),
                "reg_start": None,
                "reg_end": None,
            }
            continue
        if low.startswith("registration start"):
            cur["reg_start"] = clock_to_seconds(line.split(":", 1)[1])
            continue
        if low.startswith("registration end"):
            cur["reg_end"] = clock_to_seconds(line.split(":", 1)[1])
            continue
        # Seizure onset: "Seizure start time:" or just "Start time:" (PN01)
        if re.match(r"^(seizure\s+)?start\s*time", low):
            value = line.split(":", 1)[1]
            onset, kind = _siena_onset(value, onset_preference)
            resolved, how = normalise_siena_filename(
                cur["file_written"] or "", available_files, patient
            )
            current = {
                "patient": patient,
                "seizure_n": sz_n,
                "file_written": cur["file_written"],
                "file": resolved,
                "file_resolution": how,
                "reg_start_clock_s": cur["reg_start"],
                "reg_end_clock_s": cur["reg_end"],
                "onset_clock_s": onset,
                "offset_clock_s": np.nan,
                "onset_kind": kind,
                "raw_start": value.strip(),
                "raw_end": None,
            }
            rows.append(current)
            continue
        if re.match(r"^(seizure\s+)?end\s*time", low) and current is not None:
            value = line.split(":", 1)[1]
            current["offset_clock_s"] = clock_to_seconds(value)  # first time if "X opure Y"
            current["raw_end"] = value.strip()
            current = None
    return pd.DataFrame(rows)


def siena_to_common(
    raw: pd.DataFrame,
    file_start_clock_s: dict[str, float],
    base_date: pd.Timestamp,
    file_day_offset: dict[str, int],
) -> pd.DataFrame:
    """Convert raw Siena clock times to the common seizure table.

    onset_s_in_file = (onset_clock - EDF start clock) mod 24 h, so midnight crossings are handled.
    Absolute times are placed on a synthetic calendar (`base_date` + day offset of the file), time_ref="clock_only".
    """
    out = []
    for r in raw.itertuples(index=False):
        start = file_start_clock_s.get(r.file)
        if start is None or r.onset_clock_s is None or pd.isna(r.onset_clock_s):
            onset_in_file = np.nan
        else:
            onset_in_file = (r.onset_clock_s - start) % 86400
        dur = (r.offset_clock_s - r.onset_clock_s) % 86400 if pd.notna(r.offset_clock_s) else np.nan
        file_t0 = base_date + pd.Timedelta(days=file_day_offset.get(r.file, 0), seconds=start or 0)
        onset_abs = (
            file_t0 + pd.Timedelta(seconds=onset_in_file) if pd.notna(onset_in_file) else pd.NaT
        )
        out.append(
            {
                "patient": r.patient,
                "file": r.file,
                "onset_abs": onset_abs,
                "offset_abs": onset_abs + pd.Timedelta(seconds=dur) if pd.notna(dur) else pd.NaT,
                "onset_s_in_file": onset_in_file,
                "duration_s": dur,
                "seizure_type": None,  # per-patient type is in subject_info.csv, not per seizure
                "source": "Seizures-list.txt",
                "time_ref": "clock_only",
            }
        )
    return pd.DataFrame(out, columns=SEIZURE_COLUMNS)


# ---------------------------------------------------------------------------------------------------------
# SeizeIT2: BIDS *_events.tsv
# ---------------------------------------------------------------------------------------------------------


def parse_seizeit2_events(
    path: Path | str, patient: str, edf_name: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (all events of the run, seizure rows in the common table).

    Seizures are events whose eventType starts with "sz". The rest (bckg, impd) are kept in `events`.
    """
    ev = pd.read_csv(path, sep="\t")
    ev.insert(0, "file", edf_name)
    ev.insert(0, "patient", patient)
    szr = ev[ev["eventType"].astype(str).str.startswith("sz")]
    sz = pd.DataFrame(
        {
            "patient": patient,
            "file": edf_name,
            "onset_abs": pd.NaT,  # dateTime is always 2000-01-01 00:00:00 (anonymised)
            "offset_abs": pd.NaT,
            "onset_s_in_file": szr["onset"].astype(float).values,
            "duration_s": szr["duration"].astype(float).values,
            "seizure_type": szr["eventType"].values,
            "source": "events.tsv",
            "time_ref": "none",
        },
        columns=SEIZURE_COLUMNS,
    )
    for extra in ("lateralization", "localization", "vigilance"):
        sz[extra] = szr[extra].values
    return ev, sz


# ---------------------------------------------------------------------------------------------------------
# SUBER: Excel (sheet sqEEG = labelled onsets, sheet diary = patient reports)
# ---------------------------------------------------------------------------------------------------------


def read_suber_excel(
    path: Path | str, seizure_sheet: str, diary_sheet: str
) -> tuple[pd.Series, pd.Series, dict]:
    """Return (labelled onsets, diary timestamps, sheet info). Values are naive datetimes, timezone unknown."""
    xls = pd.ExcelFile(path)
    info = {"sheets": xls.sheet_names}
    onsets = (
        pd.to_datetime(xls.parse(seizure_sheet).iloc[:, 0], errors="coerce")
        if seizure_sheet in xls.sheet_names
        else pd.Series(dtype="datetime64[ns]")
    )
    diary = (
        pd.to_datetime(xls.parse(diary_sheet).iloc[:, 0], errors="coerce")
        if diary_sheet in xls.sheet_names
        else pd.Series(dtype="datetime64[ns]")
    )
    info["n_onsets_raw"] = int(len(onsets))
    info["n_onsets_unparseable"] = int(onsets.isna().sum())
    info["n_diary_raw"] = int(len(diary))
    info["n_diary_unparseable"] = int(diary.isna().sum())
    return (
        onsets.dropna().sort_values().reset_index(drop=True),
        diary.dropna().sort_values().reset_index(drop=True),
        info,
    )


def map_onsets_to_files(onsets: pd.Series, rec: pd.DataFrame) -> pd.DataFrame:
    """Map absolute onsets onto recordings (`rec` needs file, start_abs, duration_s, fs).

    Returns one row per onset with file, onset_s_in_file, sample_index (None if the onset is in a gap).
    """
    rec = rec.sort_values("start_abs")
    starts = rec["start_abs"].values
    ends = (rec["start_abs"] + pd.to_timedelta(rec["duration_s"], unit="s")).values
    rows = []
    for t in onsets:
        tt = np.datetime64(t)
        idx = np.where((starts <= tt) & (tt < ends))[0]  # all files covering t (>1 = overlap)
        if len(idx):
            r = rec.iloc[idx[0]]
            off = (t - r["start_abs"]).total_seconds()
            rows.append(
                {
                    "onset_abs": t,
                    "file": r["file"],
                    "onset_s_in_file": off,
                    "sample_index": int(round(off * r["fs"])),
                    "n_covering_files": len(idx),
                }
            )
        else:
            rows.append(
                {
                    "onset_abs": t,
                    "file": None,
                    "onset_s_in_file": np.nan,
                    "sample_index": None,
                    "n_covering_files": 0,
                }
            )
    return pd.DataFrame(rows)


def match_diary(onsets: pd.Series, diary: pd.Series, tolerance_min: float) -> dict:
    """Compare diary reports with labelled seizures: one-to-one nearest matching within a tolerance.

    Returns counts only (no timestamps): matched, diary_unmatched, seizures_unmatched and the median |dt| (min).
    """
    tol = pd.Timedelta(minutes=tolerance_min)
    used: set[int] = set()
    deltas = []
    for d in diary:
        if len(onsets) == 0:
            break
        dts = (onsets - d).abs()
        dts = dts[~dts.index.isin(used)]
        if len(dts) and dts.min() <= tol:
            i = dts.idxmin()
            used.add(i)
            deltas.append(dts.min().total_seconds() / 60)
    return {
        "n_diary": int(len(diary)),
        "n_labelled": int(len(onsets)),
        "matched": len(used),
        "diary_unmatched": int(len(diary) - len(used)),
        "seizures_unmatched": int(len(onsets) - len(used)),
        "median_abs_dt_min": float(np.median(deltas)) if deltas else None,
        "tolerance_min": tolerance_min,
    }
