"""One adapter per dataset, so every notebook uses the same calls.

    ad = get_adapter("chbmit", cfg)
    ad.patient_files(p)   # file-system view
    ad.recordings(p)      # one row per signal file: start, duration, fs, channels, timeline position t_s
    ad.seizures(p)        # common seizure table + timeline columns t_onset_s / t_offset_s
    ad.read(rec_row, start_s, stop_s)   # (data in µV [n_ch, n], fs, channel names), lazy, never the full file
    ad.read_timeline(p, t0_s, t1_s)     # same, but in patient-timeline seconds, stitched across files

Timeline coordinate `t_s` = seconds since the patient's first recording start.
All reads are read-only; nothing is written under raw_root.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import annotations as ann
from .cache import cached_table
from .config import out_dir
from .edf_header import read_edf_header

SYNTHETIC_BASE_DATE = pd.Timestamp("2000-01-01")  # used where only clock times are real


def natural_key(name: str) -> tuple:
    """Sort key that orders `x_2` before `x_10` (numbers compared as numbers)."""
    return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name))


def chain_clock_times(clock_s: list[float], durations: list[float]) -> list[float]:
    """Turn per-file clock-of-day start times (in recording order) into a continuous seconds axis.

    A new day is assumed whenever a file would start before the previous file started (midnight rollover).
    Returns absolute seconds since day 0 00:00. Assumption: files are listed in chronological order and
    no gap is longer than 24 h (not verifiable when dates are fake).
    """
    out, day, prev = [], 0, None
    for c in clock_s:
        t = day * 86400 + c
        while prev is not None and t < prev:
            day += 1
            t = day * 86400 + c
        out.append(t)
        prev = t
    return out


class Adapter:
    """Base class. Subclasses implement patients, patient_files, recordings, seizures, read."""

    name = "base"
    time_ref = "none"
    continuous_timeline = True  # False when gaps between files are unknown (SeizeIT2)

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.root: Path = cfg["paths"][self.name]
        self.params: dict = cfg["datasets"][self.name]

    # -- helpers shared by subclasses -------------------------------------------------------------------
    def out(self, *parts: str) -> Path:
        """Derivatives folder for this dataset."""
        return out_dir(self.cfg, self.name, *parts)

    def resolve_patient(self, patient: str | None) -> str:
        """Return the configured default when patient is None/'default'."""
        if patient in (None, "", "default"):
            patient = self.params["default_patient"]
        return patient

    @staticmethod
    def _file_view(paths: list[Path], root: Path) -> pd.DataFrame:
        rows = [
            {
                "file": p.name,
                "relpath": str(p.relative_to(root)),
                "ext": "".join(p.suffixes) or "(none)",
                "bytes": p.stat().st_size,
            }
            for p in paths
            if p.is_file()
        ]
        df = pd.DataFrame(rows)
        if len(df):
            df["MB"] = df["bytes"] / 1e6
        return df

    def _add_timeline(self, rec: pd.DataFrame) -> pd.DataFrame:
        rec = rec.reset_index(drop=True)
        rec["t_end_s"] = rec["t_s"] + rec["duration_s"]
        return rec

    def seizures(self, patient: str) -> pd.DataFrame:  # pragma: no cover - overridden
        raise NotImplementedError

    def _seizure_timeline(self, sz: pd.DataFrame, rec: pd.DataFrame) -> pd.DataFrame:
        """Add t_onset_s / t_offset_s (patient timeline seconds) from the file position."""
        t0 = rec.set_index("file")["t_s"]
        sz = sz.copy()
        sz["t_onset_s"] = sz["file"].map(t0) + sz["onset_s_in_file"]
        sz["t_offset_s"] = sz["t_onset_s"] + sz["duration_s"]
        return sz.sort_values("t_onset_s").reset_index(drop=True)

    def read_timeline(
        self, patient: str, t0_s: float, t1_s: float, channels: list[str] | None = None
    ):
        """Read [t0_s, t1_s) in timeline seconds, stitching files; samples in gaps are NaN.

        Uses the sampling rate of the first overlapping file (fine for viewing; SUBER fs differs by <0.01 %).
        """
        rec = self.recordings(patient)
        hit = rec[(rec["t_end_s"] > t0_s) & (rec["t_s"] < t1_s)]
        if hit.empty:
            raise ValueError("No recording overlaps the requested window")
        fs = float(hit.iloc[0]["fs"])
        n = int(round((t1_s - t0_s) * fs))
        names = channels
        out = None
        for _, r in hit.iterrows():
            a = max(t0_s, r["t_s"]) - r["t_s"]  # seconds into this file
            b = min(t1_s, r["t_end_s"]) - r["t_s"]
            x, _, ch = self.read(r, a, b, channels=names)
            if out is None:
                names = ch
                out = np.full((len(ch), n), np.nan)
            i0 = int(round((r["t_s"] + a - t0_s) * fs))  # where this piece lands in the output
            k = min(x.shape[1], n - i0)
            out[:, i0 : i0 + k] = x[:, :k]
        return out, fs, names


# ---------------------------------------------------------------------------------------------------------
# EDF-based datasets
# ---------------------------------------------------------------------------------------------------------


class EDFAdapter(Adapter):
    """Shared lazy EDF reading via MNE (preload=False: only the requested samples are read)."""

    def eeg_channels(self, labels: list[str]) -> list[str]:
        """Labels to plot/analyse as EEG. Overridden per dataset."""
        return labels

    def read(self, rec_row, start_s: float, stop_s: float, channels: list[str] | None = None):
        raw = _open_edf(str(rec_row["path"]))
        fs = raw.info["sfreq"]
        names = channels or self.eeg_channels(list(raw.ch_names))
        picks = [raw.ch_names.index(c) for c in names]
        start = int(round(start_s * fs))  # seconds -> sample index
        stop = min(int(round(stop_s * fs)), raw.n_times)
        data = raw.get_data(picks=picks, start=start, stop=stop, units="uV")  # MNE scales to µV
        return data, fs, names

    def edf_recordings(self, patient: str, edfs: list[Path]) -> pd.DataFrame:
        """Header-only scan of a patient's EDFs (cached)."""

        def compute() -> pd.DataFrame:
            rows = []
            for p in edfs:
                h = read_edf_header(p)
                sig = h["signals"]
                eeg = sig[~sig["is_annotation"]]
                rows.append(
                    {
                        "patient": patient,
                        "file": p.name,
                        "path": str(p),
                        "header_start": h["start"],
                        "clock_start_s": (
                            h["start"].hour * 3600 + h["start"].minute * 60 + h["start"].second
                        )
                        if h["start"]
                        else np.nan,
                        "duration_s": h["duration_s"],
                        "fs": float(eeg["fs"].max()),
                        "fs_set": ",".join(sorted({f"{v:g}" for v in eeg["fs"]})),
                        "n_channels": int(len(eeg)),
                        "labels": "|".join(eeg["label"]),
                        # per-channel physical range, used for clipping detection
                        "phys_json": json.dumps(
                            {
                                lb: [lo, hi]
                                for lb, lo, hi in zip(
                                    eeg["label"], eeg["phys_min"], eeg["phys_max"], strict=True
                                )
                            }
                        ),
                        "units": "|".join(sorted(set(eeg["phys_dim"]))),
                        "prefilter": "|".join(sorted(set(eeg["prefilter"]))),
                        "edf_type": h["reserved"] or "EDF",
                        "bytes": h["file_bytes"],
                        "size_matches_header": h["file_bytes"] == h["expected_bytes"],
                    }
                )
            return pd.DataFrame(rows)

        return cached_table(self.out(patient) / "recordings", compute)


@lru_cache(maxsize=4)
def _open_edf(path: str):
    """Open an EDF lazily (header only); cached so repeated reads of one file are cheap."""
    import mne

    return mne.io.read_raw_edf(path, preload=False, verbose="error")


class CHBMIT(EDFAdapter):
    name = "chbmit"
    time_ref = "clock_only"
    DUMMY = {"-", "."}

    def patients(self) -> list[str]:
        return sorted(p.name for p in self.root.glob("chb*") if p.is_dir())

    def patient_files(self, patient: str) -> pd.DataFrame:
        return self._file_view(
            sorted((self.root / patient).iterdir(), key=lambda p: natural_key(p.name)), self.root
        )

    def eeg_channels(self, labels: list[str]) -> list[str]:
        """Drop dummy channels, non-EEG channels and repeated copies of duplicated channels.

        MNE renames repeated labels with a suffix: dummies '-' become '--0', '--1', ...; the duplicated
        'T8-P8' becomes 'T8-P8-0' and 'T8-P8-1'. We keep the first copy (suffix -0) only.
        """
        non_eeg = re.compile(r"^(ECG|EKG|VNS|LOC|ROC|LUE|RAE)", re.IGNORECASE)
        keep = []
        for c in labels:
            if c in self.DUMMY or c.split("-")[0] in ("", "."):  # dummy channel
                continue
            if non_eeg.match(c):
                continue
            m = re.fullmatch(r"(.+)-([1-9]\d*)", c)
            if m and f"{m.group(1)}-0" in labels:  # second, third ... copy of a duplicate
                continue
            keep.append(c)
        return keep

    def summary(self, patient: str):
        return ann.parse_chbmit_summary(self.root / patient / f"{patient}-summary.txt")

    def recordings(self, patient: str) -> pd.DataFrame:
        edfs = sorted((self.root / patient).glob("*.edf"), key=lambda p: natural_key(p.name))
        rec = self.edf_recordings(patient, edfs)
        # Header dates are fake; header clock times are real -> chain them with midnight rollover
        abs_s = chain_clock_times(rec["clock_start_s"].tolist(), rec["duration_s"].tolist())
        rec = rec.assign(start_abs=[SYNTHETIC_BASE_DATE + pd.Timedelta(seconds=s) for s in abs_s])
        rec["t_s"] = np.array(abs_s) - abs_s[0]
        rec["time_ref"] = self.time_ref
        return self._add_timeline(rec)

    def seizures(self, patient: str) -> pd.DataFrame:
        files, sz, _ = self.summary(patient)
        rec = self.recordings(patient)
        sz = ann.check_seizures(sz, rec.set_index("file")["duration_s"].to_dict())
        sz = self._seizure_timeline(sz, rec)
        start = rec.set_index("file")["start_abs"]
        sz["onset_abs"] = sz["file"].map(start) + pd.to_timedelta(sz["onset_s_in_file"], unit="s")
        sz["offset_abs"] = sz["onset_abs"] + pd.to_timedelta(sz["duration_s"], unit="s")
        return sz


class Siena(EDFAdapter):
    name = "siena"
    time_ref = "clock_only"

    def patients(self) -> list[str]:
        return sorted(p.name for p in self.root.glob("PN*") if p.is_dir())

    def patient_files(self, patient: str) -> pd.DataFrame:
        return self._file_view(
            sorted((self.root / patient).iterdir(), key=lambda p: natural_key(p.name)), self.root
        )

    def eeg_channels(self, labels: list[str]) -> list[str]:
        """Siena EEG channels are labelled 'EEG Xx'; everything else (EKG, SPO2, HR, MK, 1, 2...) is not EEG."""
        return [c for c in labels if c.upper().startswith("EEG")]

    def recordings(self, patient: str) -> pd.DataFrame:
        edfs = sorted((self.root / patient).glob("*.edf"), key=lambda p: natural_key(p.name))
        rec = self.edf_recordings(patient, edfs)
        abs_s = chain_clock_times(rec["clock_start_s"].tolist(), rec["duration_s"].tolist())
        rec = rec.assign(start_abs=[SYNTHETIC_BASE_DATE + pd.Timedelta(seconds=s) for s in abs_s])
        rec["day_offset"] = [int(s // 86400) for s in abs_s]
        rec["t_s"] = np.array(abs_s) - abs_s[0]
        rec["time_ref"] = self.time_ref
        return self._add_timeline(rec)

    def seizure_list_raw(self, patient: str) -> pd.DataFrame:
        avail = [p.name for p in (self.root / patient).glob("*.edf")]
        return ann.parse_siena_list(
            self.root / patient / f"Seizures-list-{patient}.txt",
            avail,
            self.params.get("onset_preference", "electric"),
        )

    def seizures(self, patient: str) -> pd.DataFrame:
        raw = self.seizure_list_raw(patient)
        rec = self.recordings(patient)
        sz = ann.siena_to_common(
            raw,
            rec.set_index("file")["clock_start_s"].to_dict(),
            SYNTHETIC_BASE_DATE,
            rec.set_index("file")["day_offset"].to_dict(),
        )
        sz["onset_kind"] = raw["onset_kind"].values
        sz["file_resolution"] = raw["file_resolution"].values
        # Cross-check: registration start written in the list vs EDF header clock time
        hdr_clock = raw["file"].map(rec.set_index("file")["clock_start_s"])
        sz["list_vs_header_start_s"] = (
            raw["reg_start_clock_s"].astype(float).values - hdr_clock.values
        )
        sz = ann.check_seizures(sz, rec.set_index("file")["duration_s"].to_dict())
        return self._seizure_timeline(sz, rec)


class SeizeIT2(EDFAdapter):
    name = "seizeit2"
    time_ref = "none"
    continuous_timeline = False

    def patients(self) -> list[str]:
        return sorted(p.name for p in self.root.glob("sub-*") if p.is_dir())

    def patient_files(self, patient: str) -> pd.DataFrame:
        files = sorted(
            (p for p in (self.root / patient).rglob("*") if p.is_file()),
            key=lambda p: natural_key(str(p)),
        )
        df = self._file_view(files, self.root)
        df["modality"] = df["relpath"].str.split("/").str[2]  # sub-xxx/ses-01/<modality>/file
        return df

    def eeg_files(self, patient: str) -> list[Path]:
        return sorted(
            (self.root / patient).glob("ses-*/eeg/*_eeg.edf"), key=lambda p: natural_key(p.name)
        )

    def recordings(self, patient: str) -> pd.DataFrame:
        rec = self.edf_recordings(patient, self.eeg_files(patient))
        # Real start times are anonymised (2000-01-01 00:00 for every run). Gaps are unknown:
        # runs are laid back to back in run order, purely for display.
        rec["start_abs"] = pd.NaT
        rec["run"] = rec["file"].str.extract(r"run-(\d+)")[0].astype(int)
        rec["t_s"] = rec["duration_s"].cumsum().shift(fill_value=0.0)
        rec["time_ref"] = self.time_ref
        return self._add_timeline(rec)

    def events(self, patient: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        evs, szs = [], []
        for edf in self.eeg_files(patient):
            tsv = edf.with_name(edf.name.replace("_eeg.edf", "_events.tsv"))
            ev, sz = ann.parse_seizeit2_events(tsv, patient, edf.name)
            evs.append(ev)
            szs.append(sz)
        return pd.concat(evs, ignore_index=True), pd.concat(szs, ignore_index=True)

    def seizures(self, patient: str) -> pd.DataFrame:
        _, sz = self.events(patient)
        rec = self.recordings(patient)
        sz = ann.check_seizures(sz, rec.set_index("file")["duration_s"].to_dict())
        return self._seizure_timeline(sz, rec)


# ---------------------------------------------------------------------------------------------------------
# SUBER (.mat v5 + Excel)
# ---------------------------------------------------------------------------------------------------------


class SUBER(Adapter):
    name = "suber"
    time_ref = "real"

    def patients(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if p.is_dir())

    def resolve_patient(self, patient: str | None) -> str:
        """'auto' -> smallest folder (bytes) with >= 2 labelled seizures."""
        patient = super().resolve_patient(patient)
        if patient != "auto":
            return patient
        best = None
        for p in self.patients():
            onsets, _, _ = self.excel(p)
            if len(onsets) >= 2:
                size = sum(f.stat().st_size for f in (self.root / p).glob("*.mat"))
                if best is None or size < best[0]:
                    best = (size, p)
        if best is None:
            raise ValueError("No SUBER patient with >= 2 labelled seizures")
        return best[1]

    def patient_files(self, patient: str) -> pd.DataFrame:
        files = sorted((self.root / patient).iterdir(), key=lambda p: natural_key(p.name))
        return self._file_view(files, self.root)

    def mat_files(self, patient: str) -> list[Path]:
        return sorted((self.root / patient).glob("*.mat"), key=lambda p: natural_key(p.name))

    def excel_path(self, patient: str) -> Path:
        xs = sorted((self.root / patient).glob("*.xlsx"))
        if len(xs) != 1:
            raise ValueError(f"Expected one .xlsx in the patient folder, found {len(xs)}")
        return xs[0]

    def excel(self, patient: str):
        return ann.read_suber_excel(
            self.excel_path(patient),
            self.params["excel_seizure_sheet"],
            self.params["excel_diary_sheet"],
        )

    @staticmethod
    def read_hdr(path: Path | str):
        """Load only the `hdr` struct of one .mat (the signal matrix is not decompressed)."""
        from scipy.io import loadmat

        return loadmat(str(path), variable_names=["hdr"], squeeze_me=True, struct_as_record=False)[
            "hdr"
        ]

    @staticmethod
    def hdr_summary(hdr) -> dict:
        """Flatten the fields we use from a FieldTrip-style hdr."""
        import datetime as dt

        orig = hdr.orig
        t0 = [int(v) for v in np.atleast_1d(orig.T0)]
        sel = np.atleast_1d(orig.chansel).astype(int) - 1  # MATLAB 1-based -> 0-based
        return {
            "fs": float(hdr.Fs),
            "n_samples": int(hdr.nSamples),
            "n_channels": int(hdr.nChans),
            "labels": "|".join(np.atleast_1d(hdr.label).astype(str)),
            "units": "|".join(np.atleast_1d(hdr.chanunit).astype(str)),
            "start_abs": pd.Timestamp(dt.datetime(*t0)),
            "phys_min": float(np.min(np.atleast_1d(orig.PhysMin)[sel])),
            "phys_max": float(np.max(np.atleast_1d(orig.PhysMax)[sel])),
            "orig_n_signals": int(orig.NS),
            "orig_labels": "|".join(np.atleast_1d(orig.Label).astype(str)),
            "orig_samplerate": "|".join(f"{v:g}" for v in np.atleast_1d(orig.SampleRate)),
        }

    def recordings(self, patient: str) -> pd.DataFrame:
        """Header-only scan of every .mat of the patient (cached; first run takes a few minutes)."""
        stub = self.params.get("stub_file_bytes", 100_000)

        def compute() -> pd.DataFrame:
            rows = []
            for p in self.mat_files(patient):
                row = {
                    "patient": patient,
                    "file": p.name,
                    "path": str(p),
                    "bytes": p.stat().st_size,
                    "index": int(re.search(r"_(\d+)\.mat$", p.name).group(1)),
                    "error": None,
                }
                try:
                    row.update(self.hdr_summary(self.read_hdr(p)))
                except (
                    Exception
                ) as e:  # stub or corrupt file: keep the row, record the error type only
                    row["error"] = type(e).__name__
                rows.append(row)
            df = pd.DataFrame(rows)
            df["is_stub"] = df["bytes"] < stub
            return df

        rec = cached_table(self.out(patient) / "recordings", compute)
        rec = rec.copy()
        rec["duration_s"] = rec["n_samples"] / rec["fs"]  # non-integer fs: duration = samples / fs
        ok = rec["start_abs"].notna() & (rec["duration_s"] > 0)
        rec = rec[ok].sort_values(["start_abs", "index"]).reset_index(drop=True)
        rec["t_s"] = (rec["start_abs"] - rec["start_abs"].iloc[0]).dt.total_seconds()
        rec["time_ref"] = self.time_ref
        return self._add_timeline(rec)

    def all_files_table(self, patient: str) -> pd.DataFrame:
        """Every .mat including stubs/unreadable ones (the cached header scan, unfiltered)."""
        self.recordings(patient)
        from .cache import load_table

        return load_table(self.out(patient) / "recordings")

    def seizures(self, patient: str) -> pd.DataFrame:
        onsets, _, _ = self.excel(patient)
        rec = self.recordings(patient)
        m = ann.map_onsets_to_files(onsets, rec)
        sz = pd.DataFrame(
            {
                "patient": patient,
                "file": m["file"],
                "onset_abs": m["onset_abs"],
                "offset_abs": pd.NaT,  # the Excel gives onsets only
                "onset_s_in_file": m["onset_s_in_file"],
                "duration_s": np.nan,
                "seizure_type": None,
                "source": "xlsx:sqEEG",
                "time_ref": self.time_ref,
            }
        )
        sz["sample_index"] = m["sample_index"]
        sz["n_covering_files"] = m["n_covering_files"]
        sz["in_recording"] = m["file"].notna()
        sz["t_onset_s"] = (sz["onset_abs"] - rec["start_abs"].iloc[0]).dt.total_seconds()
        sz["t_offset_s"] = np.nan
        return sz

    @staticmethod
    @lru_cache(maxsize=2)
    def _load_data(path: str) -> np.ndarray:
        """Load the full `data` matrix of ONE file (MAT v5 cannot be read partially). Cached (2 files)."""
        from scipy.io import loadmat

        return loadmat(path, variable_names=["data"])["data"]

    def read(self, rec_row, start_s: float, stop_s: float, channels: list[str] | None = None):
        data = self._load_data(str(rec_row["path"]))
        fs = float(rec_row["fs"])
        names = str(rec_row["labels"]).split("|")
        i0, i1 = (
            int(round(start_s * fs)),
            int(round(stop_s * fs)),
        )  # seconds -> sample index (fs non-integer)
        idx = [names.index(c) for c in channels] if channels else list(range(len(names)))
        return np.asarray(data[idx, i0:i1], dtype=float), fs, [names[i] for i in idx]


ADAPTERS = {"seizeit2": SeizeIT2, "chbmit": CHBMIT, "siena": Siena, "suber": SUBER}


def get_adapter(dataset: str, cfg: dict) -> Adapter:
    """Return the adapter for `dataset` (seizeit2 | chbmit | siena | suber)."""
    return ADAPTERS[dataset](cfg)
