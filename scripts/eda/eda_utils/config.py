"""Load and validate the EDA configuration (eda_paths.yaml + optional eda_paths.local.yaml)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

EDA_DIR = Path(__file__).resolve().parent.parent  # scripts/eda/
REPO_ROOT = EDA_DIR.parent.parent  # relative paths in the config are resolved from here
DEFAULT_CONFIG = EDA_DIR / "eda_paths.yaml"
LOCAL_CONFIG = EDA_DIR / "eda_paths.local.yaml"  # gitignored, overrides any key


def _deep_merge(base: dict, override: dict) -> dict:
    """Return a copy of `base` with `override` merged in recursively."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _resolve(path: str) -> Path:
    """Expand `~` and resolve a relative path against the repo root (not the working directory)."""
    p = Path(path).expanduser()
    return (p if p.is_absolute() else REPO_ROOT / p).resolve()


def load_config(path: Path | str | None = None, check_exists: bool = True) -> dict[str, Any]:
    """Load the EDA config, apply the local override and resolve all paths.

    Adds `cfg["paths"]` with absolute `Path`s: `raw_root`, `derivatives_root` and one entry per dataset.
    Raises FileNotFoundError if raw_root or a dataset folder does not exist (when `check_exists`).
    The derivatives root is created if missing (its parent must exist).
    """
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    cfg = yaml.safe_load(cfg_path.read_text())
    if path is None and LOCAL_CONFIG.exists():
        cfg = _deep_merge(cfg, yaml.safe_load(LOCAL_CONFIG.read_text()) or {})

    raw_root = _resolve(cfg["raw_root"])
    deriv_root = _resolve(cfg["derivatives_root"])
    paths: dict[str, Path] = {"raw_root": raw_root, "derivatives_root": deriv_root}
    for name, ds in cfg["datasets"].items():
        paths[name] = raw_root / ds["dir"]

    if check_exists:
        missing = [
            f"{k}: {v}" for k, v in paths.items() if k != "derivatives_root" and not v.exists()
        ]
        if missing:
            raise FileNotFoundError("Configured paths do not exist:\n  " + "\n  ".join(missing))
        if not deriv_root.parent.exists():
            raise FileNotFoundError(
                f"Parent of derivatives_root does not exist: {deriv_root.parent}"
            )
        deriv_root.mkdir(parents=True, exist_ok=True)
        # Safety: outputs must never land inside the raw data tree.
        if raw_root in deriv_root.parents or deriv_root == raw_root:
            raise ValueError("derivatives_root must not be inside raw_root")

    cfg["paths"] = paths
    return cfg


def out_dir(cfg: dict, dataset: str, *parts: str) -> Path:
    """Return (and create) derivatives_root/<dataset>/<parts...>."""
    d = cfg["paths"]["derivatives_root"].joinpath(dataset, *parts)
    d.mkdir(parents=True, exist_ok=True)
    return d
