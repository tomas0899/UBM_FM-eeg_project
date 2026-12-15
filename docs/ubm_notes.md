# UBM notes

Facts about Meta FAIR's Universal Brain Model (UBM) that the code relies on. No patient information here.

## Architecture and tokens
- Patch = 1 channel × 0.5 s; output = 1 token per channel per 0.5 s; 4 register tokens.
- Pretraining window 8 s, at most 64 channels per window.
- `base`: dim 768, 85M encoder params; 8 s × 2 channels = 32 tokens × 768.

## Channels and positions
- Accepts any number of channels with 3D MNI positions, or an "unknown position" code
  (`unknown_recordings: true`).
- neuralset reads positions from the `mne.io.Raw` montage; bipolar names like `FP1-F7` fall back to the first
  electrode.
- Planned position variants: `midpoint`, `anode`, `unknown`.

## Processor (preset `eeg_200hz`)
- Band-pass 0.1–75 Hz, notch 50/60 Hz, resample to 200 Hz, RobustScaler per channel, clip ±20,
  positions to MNI305 (metres).
- Needs ≥ 33 s of signal per call; scaling depends on chunk length.

## API
- `load_processor(size, device="eeg")`, `load_encoder(size, device="eeg")`, `revision=` to pin.
- Sizes released: `xtiny`, `tiny`, `small`, `base` (`large` not released). Use `tiny` for debugging,
  `base` for results.

## Adaptation (paper)
- Linear probe often < 50 % of full finetuning; attentive probe 70–90 %; LoRA 95–100 %.
- AP-FT recipe: attentive probe 3 epochs, then LoRA (rank 8, α 16, dropout 0.1, lr 5e-4) or full finetuning
  (lr 1e-4, wd 0.05), ≤ 40 epochs, early stopping patience 10.

## Pretraining corpus
- Includes Siena and TUEG (which contains TUSZ). CHB-MIT and SeizeIT2 are not in it.

## Licence
- Code MIT; weights CC BY-NC 4.0 (non-commercial; not for clinical decisions).
