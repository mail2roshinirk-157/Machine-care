"""Load NASA C-MAPSS FD001 (simulated jet engine data) and split safely by engine_id."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.ml.constants import ALL_COLUMNS, FEATURE_CANDIDATE_COLS, RUL_CAP


def _read_cmapss_table(path: Path) -> pd.DataFrame:
    """Read a whitespace-separated C-MAPSS FD001 file."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}. Download NASA C-MAPSS FD001 into data/raw/."
        )
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    if df.shape[1] != len(ALL_COLUMNS):
        raise ValueError(
            f"Expected {len(ALL_COLUMNS)} columns in {path.name}, got {df.shape[1]}."
        )
    df.columns = ALL_COLUMNS
    df["engine_id"] = df["engine_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


def add_capped_rul(df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    """Compute Remaining Useful Life per engine and cap it at `cap` cycles."""
    out = df.copy()
    max_cycle = out.groupby("engine_id")["cycle"].transform("max")
    raw_rul = max_cycle - out["cycle"]
    out["rul_raw"] = raw_rul.astype(float)
    out["rul"] = np.minimum(raw_rul, cap).astype(float)
    return out


def load_train_fd001(raw_dir: Path, cap: int = RUL_CAP) -> pd.DataFrame:
    """Load train_FD001.txt with raw and capped RUL targets."""
    df = _read_cmapss_table(raw_dir / "train_FD001.txt")
    return add_capped_rul(df, cap=cap)


def load_test_fd001(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load test_FD001.txt and RUL_FD001.txt.

    Returns:
        full_test_df: All observed cycles for each test engine (for replay simulator).
        last_cycle_df: Final observed cycle per engine joined with ground-truth `rul_true`
            from RUL_FD001.txt (used for final test evaluation).
    """
    full_test_df = _read_cmapss_table(raw_dir / "test_FD001.txt")
    rul_path = raw_dir / "RUL_FD001.txt"
    if not rul_path.exists():
        raise FileNotFoundError(f"Ground-truth RUL file not found: {rul_path}.")
    rul_values = pd.read_csv(rul_path, sep=r"\s+", header=None, engine="python").iloc[:, 0]

    last_cycle_df = (
        full_test_df.sort_values(["engine_id", "cycle"])
        .groupby("engine_id", as_index=False)
        .tail(1)
        .sort_values("engine_id")
        .reset_index(drop=True)
    )
    if len(last_cycle_df) != len(rul_values):
        raise ValueError(
            f"Mismatch: {len(last_cycle_df)} test engines vs {len(rul_values)} RUL entries."
        )
    last_cycle_df["rul_true"] = rul_values.astype(float).values
    return full_test_df, last_cycle_df


def split_by_engine_id(
    train_df: pd.DataFrame,
    val_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split training data strictly by engine_id so no engine leaks across splits."""
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=val_size, random_state=random_state
    )
    train_idx, val_idx = next(splitter.split(train_df, groups=train_df["engine_id"]))
    train_part = train_df.iloc[train_idx].reset_index(drop=True)
    val_part = train_df.iloc[val_idx].reset_index(drop=True)

    overlap = set(train_part["engine_id"]).intersection(set(val_part["engine_id"]))
    if overlap:
        raise RuntimeError(f"Data leakage detected! Shared engine_ids: {sorted(overlap)}")
    return train_part, val_part


def select_non_constant_features(
    train_df: pd.DataFrame,
    candidates: list[str] | None = None,
    std_threshold: float = 1e-6,
) -> tuple[list[str], list[str]]:
    """Identify usable (non-constant) features using training data ONLY.

    Returns:
        kept_features, dropped_features
    """
    cols = candidates if candidates is not None else FEATURE_CANDIDATE_COLS
    kept: list[str] = []
    dropped: list[str] = []
    for col in cols:
        if float(train_df[col].std(ddof=0)) <= std_threshold:
            dropped.append(col)
        else:
            kept.append(col)
    return kept, dropped
