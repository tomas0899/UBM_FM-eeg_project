"""Tests for scripts/eda/eda_utils on synthetic data only (no real recordings)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "eda"))

from eda_utils import annotations as ann  # noqa: E402
from eda_utils.datasets import chain_clock_times, natural_key  # noqa: E402
from eda_utils.edf_header import read_edf_header  # noqa: E402
from eda_utils.labels import class_hours, label_timeline, lead_seizures  # noqa: E402


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("11:42:54", 11 * 3600 + 42 * 60 + 54),
        ("19.58.36", 19 * 3600 + 58 * 60 + 36),
        ("1 6.49.25", 16 * 3600 + 49 * 60 + 25),  # stray space inside the hour
        ("16:13.23", 16 * 3600 + 13 * 60 + 23),  # mixed separators
        ("25:01:02", 25 * 3600 + 62),  # CHB-MIT hours past midnight
        ("11.41.04 opure 11.40.43", 11 * 3600 + 41 * 60 + 4),  # first time wins
        ("no time here", None),
    ],
)
def test_clock_to_seconds(text, expected):
    assert ann.clock_to_seconds(text) == expected


CHB_SUMMARY = """Data Sampling Rate: 256 Hz
*************************

Channels in EDF Files:
**********************
Channel 1: FP1-F7
Channel 2: T8-P8

File Name: chbXX_01.edf
File Start Time: 23:00:00
File End Time: 24:00:00
Number of Seizures in File: 0

File Name: chbXX_02.edf
File Start Time: 24:00:05
File End Time: 25:00:05
Number of Seizures in File: 2
Seizure Start Time: 100 seconds
Seizure End Time: 140 seconds
Seizure 2 Start Time:  300 seconds
Seizure 2 End Time:  333 seconds

Channels changed:
*****************
Channel 1: F7-CS2
Channel 2: -

File Name: chbXX_03.edf
Number of Seizures in File: 1
Seizure 1 Start Time: 5 seconds
Seizure 1 End Time: 9 seconds
"""


def test_parse_chbmit_summary(tmp_path):
    p = tmp_path / "chbXX-summary.txt"
    p.write_text(CHB_SUMMARY)
    files, sz, blocks = ann.parse_chbmit_summary(p)
    assert list(files["file"]) == ["chbXX_01.edf", "chbXX_02.edf", "chbXX_03.edf"]
    assert files["clock_start_s"].iloc[1] == 24 * 3600 + 5
    assert np.isnan(files["clock_start_s"].iloc[2])  # chb24-style entry without times
    assert list(files["channel_block"]) == [0, 0, 1]
    assert blocks == [["FP1-F7", "T8-P8"], ["F7-CS2", "-"]]
    assert list(sz["onset_s_in_file"]) == [100, 300, 5]
    assert list(sz["duration_s"]) == [40, 33, 4]


SIENA_LIST = """PNXX
Seizure n 1(in sleep):
File name: PNOX-1.edf
Registration start time: 21.11.29
Registration end time: 00.41.49
Seizure start time: 23.59.30
Seizure end time: 00.00.40
Seizure n 2:
File name: PNXX-2.edf
Registration start time:1 6.49.25
Seizure start time: 15.43.53 (CLINICAL ONSET); 15.43.59 (ELECTRIC ONSET)
Seizure end time: 17.00.02 opure 17.00.00
"""


def test_parse_siena_list_and_offsets(tmp_path):
    p = tmp_path / "Seizures-list-PNXX.txt"
    p.write_text(SIENA_LIST.replace("PNOX", "PNOX"))
    avail = ["PN0X-1.edf", "PNXX-2.edf"]
    raw = ann.parse_siena_list(p, avail, onset_preference="electric")
    assert len(raw) == 2
    assert raw["file"].tolist() == ["PN0X-1.edf", "PNXX-2.edf"]
    assert raw["file_resolution"].tolist()[0] == "fixed_letter_O"
    assert raw["onset_kind"].tolist() == ["unspecified", "electric"]
    assert raw["reg_start_clock_s"].iloc[1] == 16 * 3600 + 49 * 60 + 25
    # Midnight crossing: onset 23:59:30, end 00:00:40 -> 70 s; file starts 21:11:29
    common = ann.siena_to_common(
        raw,
        {"PN0X-1.edf": 21 * 3600 + 11 * 60 + 29, "PNXX-2.edf": 15 * 3600},
        pd.Timestamp("2000-01-01"),
        {"PN0X-1.edf": 0, "PNXX-2.edf": 1},
    )
    assert common["duration_s"].iloc[0] == 70
    assert common["onset_s_in_file"].iloc[0] == (23 * 3600 + 59 * 60 + 30) - (
        21 * 3600 + 11 * 60 + 29
    )


def test_check_seizures_flags():
    sz = pd.DataFrame(
        {
            "file": ["a", "a", "b"],
            "onset_s_in_file": [10.0, 20.0, 95.0],
            "duration_s": [15.0, 5.0, 10.0],
        }
    )
    out = ann.check_seizures(sz, {"a": 100.0, "b": 100.0})
    assert out["overlaps_next"].tolist() == [True, False, False]
    assert out["in_recording"].tolist() == [True, True, False]  # b ends at 105 s > 100 s


def test_chain_clock_times_rollover():
    # 23:00 -> 01:00 (next day) -> 02:00
    t = chain_clock_times([23 * 3600, 3600, 7200], [3600, 3600, 3600])
    assert t == [23 * 3600, 86400 + 3600, 86400 + 7200]


def test_natural_key():
    names = ["PN10-10.edf", "PN10-1.edf", "PN10-4.5.6.edf", "PN10-2.edf"]
    assert sorted(names, key=natural_key) == [
        "PN10-1.edf",
        "PN10-2.edf",
        "PN10-4.5.6.edf",
        "PN10-10.edf",
    ]


def test_lead_seizures():
    h = 3600.0
    on = np.array([5 * h, 6 * h, 20 * h])
    off = on + 60
    assert lead_seizures(on, off, 4).tolist() == [True, False, True]


def test_label_timeline_hours():
    h = 3600.0
    rec = pd.DataFrame({"t_s": [0.0], "t_end_s": [24 * h]})
    sz = pd.DataFrame({"t_onset_s": [10 * h], "t_offset_s": [10 * h + 60]})
    params = {"preictal_min": 30, "gap_s": 60, "postictal_h": 4, "lead_min_seizure_free_h": 4}
    lab, out = label_timeline(rec, sz, params)
    hours = class_hours(lab)
    assert hours["preictal"] == pytest.approx(0.5)
    assert hours["gap"] == pytest.approx(60 / h)
    assert hours["ictal"] == pytest.approx(60 / h)
    assert hours["postictal"] == pytest.approx(4)
    assert sum(hours.values()) == pytest.approx(24)
    assert out["preictal_coverage"].iloc[0] == pytest.approx(1.0)


def _write_edf(path: Path, labels, fs: int, n_records: int, phys=(-800, 800)) -> None:
    """Minimal EDF writer for header tests (zeros as data)."""
    ns = len(labels)

    def f(v, w):
        return str(v).ljust(w)[:w]

    hdr = f("0", 8) + f("X X X X", 80) + f("Startdate X", 80) + f("06.11.76", 8) + f("11.42.54", 8)
    hdr += f(256 + ns * 256, 8) + f("", 44) + f(n_records, 8) + f(1, 8) + f(ns, 4)
    fields = [
        [f(lb, 16) for lb in labels],
        [f("", 80)] * ns,
        [f("uV", 8)] * ns,
        [f(phys[0], 8)] * ns,
        [f(phys[1], 8)] * ns,
        [f(-2048, 8)] * ns,
        [f(2047, 8)] * ns,
        [f("", 80)] * ns,
        [f(fs, 8)] * ns,
        [f("", 32)] * ns,
    ]
    hdr += "".join("".join(col) for col in fields)
    path.write_bytes(hdr.encode("latin-1") + bytes(2 * fs * ns * n_records))


def test_read_edf_header(tmp_path):
    p = tmp_path / "x.edf"
    _write_edf(p, ["FP1-F7", "T8-P8", "T8-P8", "-"], fs=256, n_records=10)
    h = read_edf_header(p)
    assert h["n_signals"] == 4
    assert h["duration_s"] == 10
    assert h["signals"]["label"].tolist() == [
        "FP1-F7",
        "T8-P8",
        "T8-P8",
        "-",
    ]  # duplicates kept as written
    assert h["signals"]["fs"].tolist() == [256.0] * 4
    assert h["start"].year == 2076  # EDF spec: yy 85-99 -> 19yy, 00-84 -> 20yy
    assert h["file_bytes"] == h["expected_bytes"]
