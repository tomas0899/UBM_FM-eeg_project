# EDA plan: SeizeIT2, CHB-MIT, Siena and SUBER

Status: approved. Part A built and executed (checkpoint); Part B not started. This file contains no
patient-level data.

Execution: notebooks are executed with `jupyter nbconvert --execute --output-dir
derivatives/eda/<dataset>/notebooks/` (working directory `scripts/eda/`), so executed copies with outputs
live only in derivatives/ and the repo copies stay output-free even before nbstripout is installed.

Implementation notes (added during build):
- `eda_utils/datasets.py` adds one adapter class per dataset (`recordings()`, `seizures()`, `read()`), so all
  four notebooks call the same API and share one skeleton.
- Common seizure table has one extra column, `time_ref` (`real` | `clock_only` | `none`), saying whether
  absolute times are real (SUBER), clock-of-day only with fake dates (CHB-MIT, Siena) or absent (SeizeIT2).
- Patient timeline coordinate `t_s` = seconds since the patient's first recording start. SeizeIT2 runs are
  placed back to back (true gaps unknown) and forecasting labels are computed per run.
- Cache: parquet when `pyarrow` is installed, pickle fallback otherwise.

## Context
Before any preprocessing/harmonisation for seizure forecasting, we need to understand each raw source, from
"what is in this file?" to "is this dataset usable for forecasting?". Deliverable: learning-style Jupyter
notebooks in `scripts/eda/`, backed by a cached helper package, with all outputs in
`derivatives/eda/<dataset>/` (inside the repo, gitignored). Part A (single patient) -> checkpoint -> Part B (dataset level).

Decisions confirmed by the user:
- **SUBER privacy**: I execute notebooks 04/08 but read only aggregate outputs (counts, hours, %, fs stats,
  pass/fail of checks), never SUBER figures, raw values, absolute timestamps, diary rows or patient codes.
- **Notebooks committed stripped**: `!scripts/eda/*.ipynb` in .gitignore + nbstripout. One-line exception in CLAUDE.md.
- **SUBER IDs never committed**: `PATIENT_ID: auto` for SUBER, explicit IDs only in gitignored
  `scripts/eda/eda_paths.local.yaml`. Open-dataset IDs (public) may appear in committed files.
- I do not run `git add/commit/push` in this task. (The pending BIDS edit to `configs/paths/glados.yaml` stays
  uncommitted and untouched.)

## Phase 1 findings: where reality differs from the brief
**General**: folders are `raw/chb-mit_EEG_data/chbmit/`, `raw/Seizel2/` (typo, not SeizeIT2),
`raw/siena-scalp-eeg/`, `raw/SUBER_anon/`, plus a `raw/wget-log` (download log). `derivatives/` exists, empty.

**SeizeIT2** (125 subjects, 2,850 EEG runs, 11,626 h, 883 seizures, 118 GB; OpenNeuro ds005873 v1.1.0)
- **No `channels.tsv`/`electrodes.tsv`/`scans.tsv`**: channel info only in EDF + `_eeg.json`. participants.tsv = id + sex only.
- **All start times anonymised to 2000-01-01 00:00** (EDF and events `dateTime`) -> **no gaps/continuity between runs
  can be measured**; only run order. Timeline and forecasting labels are per-run only. Big limitation for forecasting.
- fs 256 Hz (README says 250). 2 EEG channels, 3 montages (left/right/generalized), **montage changes within subject**
  (sub-069, sub-070). Sidecars say "discontinuous" but EDFs are EDF+C.
- events.tsv: `sz_*` eventTypes (ILAE-like vocabulary, lateralization/localization/vigilance), `bckg`, `impd`
  (impedance checks). 4 overlapping seizure pairs; README says 886 seizures, files have 883.
- Other modalities: ECG, EMG (256 Hz), MOV (25 Hz, up to 12 ch). Runs 0.05-24 h; some subjects have 50-120 ~1 h runs.

**CHB-MIT** (24 patients, 686 EDF, 198 seizures, 43 GB)
- 256 Hz everywhere; channel sets change across files and patients (22-38 ch), dummy channels `-` (and `.` in chb18),
  `T8-P8` duplicated, non-EEG (ECG, VNS, LOC-ROC, EKG1-CHIN, LUE-RAE), chb12 has CS2-referenced and unipolar files.
- summary.txt: two field styles (`Seizure Start Time` / `Seizure N Start Time`), clock times >24:00, `Channels changed:`
  blocks; **chb24 summary has no file times and lists only 12/22 files**. Header dates are fake; clock times usable.
- RECORDS-WITH-SEIZURES lists chb07_18 but seizure is in chb07_19. SUBJECT-INFO does not state chb21 = chb01.
- `.edf.seizures` are binary WFDB annotations; we use summary.txt as primary source (cross-check optional).

**Siena** (14 patients, 41 EDF, 47 seizures, 21 GB)
- 512 Hz; 35/37/45/49 channels depending on patient group, order changes (use names). Non-EEG: EKG, SPO2, HR, PLET,
  MK, unnamed channels. Header prefilter HP 1.59 / LP 30 / N 50 (raw is already filtered at acquisition).
- Fake header dates; seizure lists in clock times with many typos (`PNO6`, `PN11-.edf`, `opure`, `1 6.49.25`,
  mixed `:`/`.`), clinical vs electric onset in PN10, impossible PN00-3 end time, header-vs-list start mismatches
  (PN14-3, PN05-3), several recordings cross midnight. Merged files (`PN10-4.5.6.edf`).

**SUBER** (11 patients, 14,805 .mat, 160 GB) - aggregate view only
- `.mat` are **MAT v5 (scipy.io), not v7.3**: no lazy partial reads; read one file at a time
  (`loadmat(variable_names=['hdr'])` for header-only scans). Signal variable is named **`data`** (2 x N float64, µV).
- `hdr` is FieldTrip-style: `Fs` (~207.03, non-integer), `nSamples`, `label` (`EEG SQ_D-SQ_C`, `EEG SQ_P-SQ_C`),
  `chanunit` uV, and `hdr.orig` = original EDF header (3 signals: 2 EEG + 1 dropped, likely annotations), with
  **`orig.T0` = 6 integers [Y M D h m s] (1 s resolution)**.
- Files `<code>_<n>.mat`, numbered without gaps (one patient starts at 2); must sort numerically.
  **197 files < 100 kB** (stubs?). One sampled file ~5.5 h.
- Excel `<code>_<word>.xlsx`: sheet `sqEEG` has **only an `onset` column** (no offset/duration/type) ->
  durations unknown; sheet `diary` has **only `Timestamp`** (no free text). Both naive datetimes (timezone unknown).
  **One patient has 0 labelled seizures** (diary entries only).

## File layout (all new, under `scripts/eda/`)
```
scripts/eda/
  PLAN.md                     # this plan, minus anything patient-level
  eda_paths.yaml              # committed: raw_root, per-dataset subdirs, derivatives_root, default patients, params
  eda_paths.local.yaml        # gitignored (optional): overrides, e.g. raw_root on RDS, SUBER patient code
  eda_utils/
    __init__.py
    config.py        # load yaml (+local override), expanduser, validate paths exist, out_dir(dataset, patient)
    io_edf.py        # header via mne.read_raw_edf(preload=False); segment reads raw.get_data(start, stop, units='uV')
    io_suber.py      # list files (numeric sort), read_hdr (variable_names=['hdr']), read_segment (one file), T0 -> datetime
    annotations.py   # parsers -> common seizure table: chbmit summary, siena lists (clock->offset, midnight), bids events, suber excel
    timeline.py      # recordings table (start, end, gaps/overlaps), continuity stats, gantt plot
    qc.py            # flat %, clipping %, NaN, robust amplitude stats, line noise 50 vs 60 Hz
    spectral.py      # Welch PSD, long-window spectrogram (decimated, chunked)
    labels.py        # forecasting classes from params (preictal, gap, postictal, lead-seizure rule)
    plotting.py      # stacked traces (µV, s), seizure shading (one colour), savefig to derivatives
    cache.py         # @cached_parquet(path): compute once, reuse; JSON summary writer
  01_single_patient_seizeit2.ipynb ... 04_single_patient_suber.ipynb      # Part A
  05_dataset_seizeit2.ipynb ... 08_dataset_suber.ipynb                    # Part B (after checkpoint)
```
Notebooks run with cwd = `scripts/eda/`, so `import eda_utils` works without installing anything.

`eda_paths.yaml` (sketch):
```yaml
raw_root: ~/RA_2026/dom_FM-EEG/raw            # only line to change for RDS (or override in eda_paths.local.yaml)
derivatives_root: derivatives/eda              # relative to the repo root
datasets:
  seizeit2: {dir: Seizel2, default_patient: sub-002}
  chbmit:   {dir: chb-mit_EEG_data/chbmit, default_patient: chb01}
  siena:    {dir: siena-scalp-eeg, default_patient: PN00}
  suber:    {dir: SUBER_anon, default_patient: auto}   # auto = smallest folder with >= 2 labelled seizures
forecasting: {preictal_min: 30, gap_s: 60, postictal_h: 4, lead_min_seizure_free_h: 4, min_lead_seizures: 3}
qc: {flat_window_s: 1, flat_std_uv: 0.5, clip_tol: 0.999, n_windows_per_patient: 200, window_s: 10}
seed: 0
```
Each notebook's first cells: a papermill `parameters` cell (`DATASET`, `PATIENT_ID`), then load and validate the config.

## Default patients (Part A)
- SeizeIT2 **sub-002**: 12 runs, 99 h, 15 seizures, 0.41 GB, single montage.
- CHB-MIT **chb01**: 42 files, 40.6 h, 7 seizures, 1.7 GB, constant 23-ch montage.
- Siena **PN00**: 5 files, 3.2 h, 5 seizures, 0.42 GB, no midnight crossing (the PN00-3 end-time error is a teaching case).
- SUBER **auto**: smallest folder with >= 2 labelled seizures, chosen at runtime; never named in committed files.

## Notebook skeleton (identical sections in 01-04; dataset-specific subsections marked)
Each section = markdown (what + why it matters for preprocessing/harmonisation/forecasting) + short commented code cells.
1. File system view. 2. One file, header only (SUBER: full `hdr` tree; for SUBER, T0 values not printed in cell output
   seen by me, see privacy rule). 3. Annotations -> common table
   `patient, file, onset_abs, offset_abs, onset_s_in_file, duration_s, seizure_type, source` + sanity checks.
4. Raw signal 10 s / 60 s / 2 s zoom (unfiltered; any display filter labelled in title).
5. Patient timeline (Gantt, gaps, overlaps, seizures; total/gap hours, continuity).
6. Signal quality per channel. 7. Welch PSD + 1 h spectrogram. 8. Around a seizure (-5 / +2 min, spectrogram,
   pre-ictal vs distant interictal PSD, descriptive). 9. Forecasting label preview (hours per class, n lead seizures).
10. Summary JSON -> `derivatives/eda/<dataset>/<patient>_summary.json`. Then "What we learned" + open questions.

Dataset-specific subsections:
- SeizeIT2: modality inventory (EEG/ECG/EMG/MOV), events vocabulary, `impd` handling; timeline by run order only
  (absolute times anonymised: stated explicitly), montage per run.
- CHB-MIT: channel-set diff across files, dummy/duplicate channels, timeline built from summary clock times with
  day rollover, chb21-vs-chb01 note, RECORDS-WITH-SEIZURES cross-check.
- Siena: robust seizure-list parser (typos, `:`/`.`, clinical vs electric onset, midnight), header vs list start-time
  check, non-EEG channel inventory, acquisition prefilter.
- SUBER: Fs variation across files, continuity from T0 + nSamples/Fs (gaps/overlaps, 1 s T0 resolution), stub files,
  Excel onset -> (file, sample index), seizures without duration (offset unknown: shading uses a fixed display
  duration, labelled), diary vs sqEEG matching (tolerance in config), timezone/DST check.

Part B (05-08, after checkpoint): inventory; per-patient table (parquet + CSV in derivatives); consistency checks;
seizure metrics (ISI, clustering, rate/day, time-of-day only where clock times are real: CHB-MIT/Siena clock times
yes, SeizeIT2 no, SUBER to verify); QC at scale on seeded random windows (heatmaps); forecasting feasibility
(>= `min_lead_seizures`); `<dataset>_eda_report.md` + `<dataset>_summary.json`. Heavy functions cached to parquet.

## Privacy and git hygiene
- Raw is read-only: only `read_raw_edf(preload=False)`, `loadmat`, `read_excel`, `os.scandir`. No writes under raw_root.
- Outputs only to `derivatives/eda/...` (repo root, gitignored by `derivatives/`).
- `.gitignore` additions: `!scripts/eda/*.ipynb`, `scripts/eda/eda_paths.local.yaml`, and under `scripts/eda/`:
  `*.png *.jpg *.svg *.pdf *.html *.json *.parquet *.csv *.pkl *.npy`; `.ipynb_checkpoints/` (already).
- `nbstripout --install --attributes .gitattributes` (repo-local filter; `.gitattributes` committed by you).
- Notebook markdown stays generic ("see report for per-patient values"). SUBER notebooks: no patient code, dates or
  diary content in markdown.
- How I execute SUBER notebooks: `nbconvert --execute` and check only success/errors (error cells' ename/evalue, with
  tracebacks scrubbed of values) and an aggregate-only `agent_view.json` written by the notebook (counts, hours,
  fractions, fs stats, check pass/fail). I never open SUBER figures or cell outputs.

## Environment
- Environment and kernel: **`ubm`** (Python 3.12, kernel "Python (ubm)"), the project environment, for the
  notebooks, tests and lint. (Part A was first run in `domain_expansion`; switched to `ubm` at the user's request,
  with identical results.) Has mne, numpy, scipy, pandas 3, matplotlib, pyyaml, openpyxl, pyarrow (parquet cache),
  ipykernel, pytest, ruff.
- Installed in `ubm` (dev extras in pyproject.toml): `nbconvert` (headless execution), `papermill`, `nbstripout`;
  nbstripout is active for the repo (`.gitattributes`).
  `pyedflib` not needed (MNE lazy reads suffice).

## Execution order (after approval)
1. Write `scripts/eda/PLAN.md` (this plan without patient-level details).
2. Git hygiene: .gitignore lines, nbstripout, CLAUDE.md one-line exception.
3. `eda_utils/` modules + small synthetic tests in `tests/eda/` (no real data).
4. Notebooks 01 -> 04, each executed end to end via nbconvert/papermill (kernel `ubm`, cwd `scripts/eda`), fix until
   no errors, then write "What we learned" from executed outputs (SUBER: from aggregates only).
5. **Checkpoint**: summary of findings and surprises per dataset; stop.
6. Part B only after your go-ahead.

## Verification
- `papermill` runs of 01-04 exit 0; summary JSONs and figures exist in `derivatives/eda/<dataset>/`.
- `git status --ignored` shows no data/figures/json under `scripts/eda/` as untracked-to-commit; `git diff` of a
  notebook after `git add -n` shows stripped outputs (`nbstripout --is-installed`).
- `find ~/RA_2026/dom_FM-EEG/raw -newer <start marker>` returns nothing (raw untouched).
- `pytest tests/eda -q` passes on synthetic data (parsers: CHB-MIT summary variants, Siena time strings incl.
  midnight and typos, forecasting label logic).

## Questions to resolve during Part A (will ask, not guess)
- SUBER timezone/DST of T0 vs Excel onsets; matching tolerance diary vs sqEEG; what the < 100 kB stub files are.
- Siena: clinical vs electric onset (default electric); PN00-3 end time (assume 18.29.29 and flag).
- SeizeIT2: whether `impd` periods should be excluded from interictal.
