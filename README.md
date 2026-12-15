# eegfm

Evaluation of Meta FAIR's pretrained [Universal Brain Model (UBM)](https://huggingface.co/facebook/universal-brain-base)
for EEG seizure detection and seizure forecasting, starting with a frozen encoder + probes.
Datasets: CHB-MIT, SeizeIT2 and a private clinical dataset (not distributed; never part of this repo).

Status: scaffolding only. The pipeline is being built step by step.

## Setup

```bash
micromamba create -f environment.yml -y   # creates env `ubm` (Python 3.12), installs eegfm in editable mode
micromamba activate ubm
cp .env.example .env                      # fill in data roots and HF_HOME
pytest -q
```

Configuration uses [Hydra](https://hydra.cc/) (`configs/`); machine paths come from `.env`.

## Licence

The licence for this repository is not yet decided.
UBM code is MIT-licensed; **UBM weights are CC BY-NC 4.0** (non-commercial use only). Nothing here is intended
for clinical decision-making.
