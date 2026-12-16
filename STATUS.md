# Pipeline status — UBM_FM_project
_Last checkpoint: 2026-12-16 · commit f2bd6c1_

## Current focus
Raw-data EDA Part A done (one patient per dataset); next is the UBM smoke test and the first `src/eegfm` reader.

## Stage map
| Stage                                | SUBER | SeizeIT2 | CHB-MIT |
|--------------------------------------|-------|----------|---------|
| 0. Env + UBM loads (forward pass)    | WIP   | WIP      | WIP     |
| 1. Data loading (raw/BIDS reader)    | WIP   | WIP      | WIP     |
| 2. Preprocessing (UBM input format)  | TODO  | TODO     | TODO    |
| 3. Windowing + labels                | TODO  | TODO     | TODO    |
| 4. Embeddings (frozen UBM)           | TODO  | TODO     | TODO    |
| 5. Linear probe: detection           | TODO  | TODO     | TODO    |
| 6. Linear probe: preictal/interictal | TODO  | TODO     | TODO    |

Status values: DONE / WIP / TODO

Evidence behind the WIP cells:
- Stage 0: `ubm` env installed (torch, neuralset, hydra, mne); `tiny` and `base` weights in the HF cache.
  No forward-pass script or output yet; revisions not pinned.
- Stage 1: EDA readers and annotation parsers in `scripts/eda/eda_utils/` (synthetic tests in `tests/eda/`);
  notebooks 01-04 executed on one patient per dataset, outputs in `derivatives/eda/<dataset>/`.
  No reader in `src/eegfm/data/` yet and no BIDS tree.

## Decisions (dated)
- Hydra configs, OOP, modular blocks.
- Frozen backbone + linear probe first; detection before forecasting.
- Provisional forecasting def: preictal 30 min, 60 s gap, postictal 4 h.
- 2026-12-16: EDA notebooks run in the `ubm` kernel; committed stripped, outputs only in `derivatives/eda/`.
- 2026-12-16: SUBER `.mat` resolved: MAT v5 (scipy.io), signal variable `data`, 2 x N float64, uV.

## Open questions / blockers
- UBM token order (channel-major or time-major): verify in the smoke test.
- Pinned HF revisions for `tiny` and `base`: record in `configs/encoder/`.
- Fixed processing chunk length across datasets (proposal: 1 h).
- SeizeIT2 start times are anonymised: run gaps unknown, forecasting labels per run only.
- SUBER: seizure onsets only (no durations); timezone of T0 vs Excel onsets; small stub files.
- BIDS conversion: whether the pipeline reads raw directly or a `bids/` tree first (none exists yet).
- Siena: EDA done but not in the stage map (it is in the UBM pretraining corpus); role to decide.

## Next 3 steps
1. UBM smoke test (`tiny`, synthetic input): forward pass, token order, pin revisions in `configs/encoder/`.
2. First dataset reader in `src/eegfm/data/` (registry-based) with synthetic tests.
3. EDA Part B (dataset level, notebooks 05-08).
