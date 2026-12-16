"""Compute-once tables and JSON summaries, stored in derivatives/ (never in the repo)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:  # parquet needs pyarrow (or fastparquet); fall back to pickle if unavailable
    import pyarrow  # noqa: F401

    HAVE_PARQUET = True
except ImportError:
    HAVE_PARQUET = False


def _table_path(path: Path) -> Path:
    """Use .parquet when possible, else .pkl (same stem)."""
    path = Path(path)
    return path.with_suffix(".parquet" if HAVE_PARQUET else ".pkl")


def save_table(df: pd.DataFrame, path: Path | str) -> Path:
    """Save a DataFrame as parquet (or pickle fallback) and return the actual path."""
    p = _table_path(Path(path))
    p.parent.mkdir(parents=True, exist_ok=True)
    if HAVE_PARQUET:
        df.to_parquet(p, index=False)
    else:
        df.to_pickle(p)
    return p


def load_table(path: Path | str) -> pd.DataFrame:
    """Load a table saved with `save_table`."""
    p = _table_path(Path(path))
    return pd.read_parquet(p) if HAVE_PARQUET else pd.read_pickle(p)


def cached_table(
    path: Path | str, compute: Callable[[], pd.DataFrame], force: bool = False
) -> pd.DataFrame:
    """Return the cached table at `path` if it exists, else run `compute()`, save it and return it.

    Re-running a notebook is fast; delete the file (or pass force=True) to recompute.
    """
    p = _table_path(Path(path))
    if p.exists() and not force:
        return load_table(p)
    df = compute()
    save_table(df, p)
    return df


def _to_jsonable(obj: Any) -> Any:
    """Convert numpy / pandas scalars and containers into plain JSON types."""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple | set):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating | float):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, pd.Timestamp | pd.Timedelta):
        return None if pd.isna(obj) else str(obj)
    if obj is pd.NaT:
        return None
    return obj


def write_json(data: dict, path: Path | str) -> Path:
    """Write a dict as pretty JSON (numpy/pandas types converted)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_to_jsonable(data), indent=2, ensure_ascii=False))
    return p
