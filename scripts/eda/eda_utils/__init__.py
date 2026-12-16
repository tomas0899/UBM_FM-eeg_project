"""Helpers for the raw-data EDA notebooks in scripts/eda/.

Modules:
    config       load eda_paths.yaml (+ local override), validate paths, output folders
    cache        compute-once tables (parquet, pickle fallback) and JSON summaries
    edf_header   exact EDF/EDF+ header parser (pure Python, no signal read)
    annotations  dataset-specific seizure parsers -> one common seizure table
    datasets     one adapter per dataset: recordings(), seizures(), read()
    timeline     gaps / overlaps / continuity, Gantt plot
    qc           signal-quality metrics
    spectral     Welch PSD and long spectrograms
    labels       forecasting class timeline
    plotting     stacked traces, seizure shading, saving figures

Nothing in this package writes under raw_root.
"""

SEIZURE_COLUMNS = [
    "patient",
    "file",
    "onset_abs",
    "offset_abs",
    "onset_s_in_file",
    "duration_s",
    "seizure_type",
    "source",
    "time_ref",
]
