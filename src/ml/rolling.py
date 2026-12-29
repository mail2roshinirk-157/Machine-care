"""Shared causal rolling-window feature builder for training and API inference.

Keeping this helper in one place prevents training/serving skew.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_feature_names(sensor_cols: list[str], window: int) -> list[str]:
    names: list[str] = []
    for col in sensor_cols:
        names.append(f"{col}_rmean{window}")
        names.append(f"{col}_rstd{window}")
    return names


def build_rolling_description(feature_name: str, base_descriptions: dict[str, str]) -> str:
    """Human-readable label for raw or rolling feature names."""
    for suffix, label in (("_rmean", "rolling mean"), ("_rstd", "rolling std")):
        if suffix in feature_name:
            base, win = feature_name.split(suffix, 1)
            desc = base_descriptions.get(base, base)
            return f"{desc} ({win}-cycle {label})"
    return base_descriptions.get(feature_name, feature_name)


def add_rolling_features_df(
    df: pd.DataFrame,
    sensor_cols: list[str],
    window: int,
) -> tuple[pd.DataFrame, list[str]]:
    """Add causal per-engine rolling mean & std (ddof=0) to a DataFrame."""
    out = df.sort_values(["engine_id", "cycle"]).reset_index(drop=True).copy()
    grp = out.groupby("engine_id", sort=False)
    added: list[str] = []
    for col in sensor_cols:
        m_col = f"{col}_rmean{window}"
        s_col = f"{col}_rstd{window}"
        out[m_col] = grp[col].transform(lambda s: s.rolling(window, min_periods=1).mean())
        out[s_col] = (
            grp[col].transform(lambda s: s.rolling(window, min_periods=1).std(ddof=0)).fillna(0.0)
        )
        added.extend([m_col, s_col])
    return out, added


def build_single_row_with_history(
    current: dict[str, float],
    base_features: list[str],
    sensor_cols: list[str],
    window: int,
    recent_history: list[dict[str, float]] | None = None,
) -> dict[str, float]:
    """Build one inference feature dict using optional recent_history (oldest -> newest)."""
    hist = list(recent_history or [])[-(window - 1) :] if window > 1 else []
    seq = hist + [current]

    row: dict[str, float] = {f: float(current[f]) for f in base_features}
    if window > 1:
        for col in sensor_cols:
            vals = np.array([float(item[col]) for item in seq], dtype=float)
            row[f"{col}_rmean{window}"] = float(vals.mean())
            row[f"{col}_rstd{window}"] = float(vals.std(ddof=0))
    return row
