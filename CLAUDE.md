# eegfm: UBM evaluation for seizure detection and forecasting

Evaluates Meta FAIR's pretrained Universal Brain Model (UBM) on seizure detection and seizure forecasting, with a
frozen encoder + probes first. Datasets: CHB-MIT, SeizeIT2 and a private clinical subcutaneous EEG dataset
(SUBER, 2 channels). Machine-specific context is in `CLAUDE.local.md`.
UBM details the code relies on: @docs/ubm_notes.md

## Hard rules
- **Patient data never leaves KCL infrastructure.** Never open, print, cat, head, plot to the terminal or paste
  the contents of raw data, annotation spreadsheets, embeddings or any file under the data roots. Inspect data only
  through code that prints shapes, dtypes, counts and summary statistics, never sample values or identifiers.
- **Public repo.** Never commit data, embeddings, outputs, `.env`, patient or recording IDs, real file paths of
  the data roots, or names of clinical collaborators. Check `git diff --staged` before every commit.
- **No preprocessing before the UBM `Processor`.** It band-passes, notches, resamples to 200 Hz, robust-scales and
  maps positions to MNI. Our side only reads, selects channels, sets montages, windows and labels.
- **Splits are never by random window.** By patient, by event or by time block, fixed in config before training.
- **Pin the Hugging Face revision** of every model in its encoder config; cache paths include model, size,
  revision and position variant.
- 3 seeds per configuration. Tests use synthetic data only.

## Environment
- `micromamba activate ubm` (Python 3.12). Do not touch other envs. Ask before installing anything.
- Paths come from `.env` (loaded with python-dotenv), exposed to Hydra via `configs/paths/glados.yaml`.

## Layout
- `configs/`: Hydra config groups (dataset, encoder, positions, windowing, task, split, probe, experiment).
- `src/eegfm/`: package. Pipeline: data reader -> montage -> windows -> encoder -> embedding cache -> probe -> eval.
  Each stage is chosen by name from config; UBM size, revision and position variant are set in `configs/encoder/`.
- `scripts/`: Hydra entry points. `notebooks/`: `# %%` cell scripts for VS Code (no .ipynb in git).
  Exception: `scripts/eda/*.ipynb` (raw-data EDA, kernel `ubm`) are committed with outputs stripped
  by nbstripout; their outputs go to `derivatives/eda/`. See `scripts/eda/PLAN.md`.
- `tests/`: pytest, synthetic data only. `outputs/`: Hydra runs, gitignored.

## Commands
- Tests: `pytest -q`  ·  Lint/format: `ruff check . && ruff format .`
- (Run commands are added here as the pipeline grows.)

## Code style
- English everywhere. Type hints, docstrings on public functions, small modules, OOP where state is real.
- Config-driven: no hard-coded paths, sizes or hyperparameters in code.
- Prefer composition and registries over if/else chains on dataset or variant names.

## How to work in this repo
- Start non-trivial tasks in plan mode; show the plan and wait for approval.
- Work step by step: implement only what the current task asks, then stop and list TODOs.
- Small commits with clear messages. Never force-push.

## Open questions (update as resolved)
- Token order of UBM output (channel-major or time-major): to verify in the smoke test.
- SUBER `.mat` format (matrix name, units, v7.3 or not, float32/64): to verify on one file.
- Pinned HF revisions for `tiny` and `base`: to record after first download.
- Fixed processing chunk length across datasets (proposal: 1 h).

@STATUS.md

## Checkpoint protocol
- STATUS.md is the source of truth for where we are. Read it at session start.
- Only edit STATUS.md for progress. Do not edit CLAUDE.md unless I ask.
- Never mark a stage DONE without outputs on disk to back it.
- No emojis in STATUS.md, docs or commit messages.
- At the end of a work block, suggest running /checkpoint.
