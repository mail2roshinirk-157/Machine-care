"""Train/validation-only experiments to improve critical-class recall (RUL <= 20).

IMPORTANT: This script NEVER loads test_FD001.txt or RUL_FD001.txt.
All feature engineering, sample weighting, and alert threshold trade-offs are
evaluated strictly on the saved 80/20 engine-wise validation split from v1.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

from src.ml.constants import HEALTH_THRESHOLDS, RUL_CAP
from src.ml.data_loader import load_train_fd001

DATA_DIR = Path("data/raw")
V1_META = Path("models/v1/metadata.json")
TRUE_CRITICAL = float(HEALTH_THRESHOLDS["critical_max_rul"])
ALERT_THRESHOLDS = [20.0, 22.0, 25.0, 28.0, 30.0, 32.0, 35.0]


def add_rolling_features(
    df: pd.DataFrame,
    sensor_cols: list[str],
    window: int,
) -> tuple[pd.DataFrame, list[str]]:
    """Compute causal per-engine rolling mean & std (uses current and past cycles only)."""
    out = df.sort_values(["engine_id", "cycle"]).reset_index(drop=True).copy()
    new_cols: list[str] = []
    grp = out.groupby("engine_id", sort=False)
    for col in sensor_cols:
        mean_col = f"{col}_rmean{window}"
        std_col = f"{col}_rstd{window}"
        out[mean_col] = grp[col].transform(lambda s: s.rolling(window, min_periods=1).mean())
        out[std_col] = (
            grp[col].transform(lambda s: s.rolling(window, min_periods=1).std(ddof=0)).fillna(0.0)
        )
        new_cols.extend([mean_col, std_col])
    return out, new_cols


def make_low_rul_weights(y: np.ndarray, scheme: str) -> np.ndarray:
    """Upweight low-RUL training cycles so XGBoost pays more attention near failure."""
    if scheme == "none":
        return np.ones_like(y, dtype=float)
    if scheme == "step_3x":
        return np.where(y <= 30, 3.0, np.where(y <= 60, 1.5, 1.0))
    if scheme == "exp_smooth":
        return 1.0 + 3.0 * np.exp(-y / 30.0)
    raise ValueError(f"Unknown weight scheme: {scheme}")


def threshold_metrics(y_true: np.ndarray, y_pred: np.ndarray, alert_t: float) -> dict[str, Any]:
    true_crit = y_true <= TRUE_CRITICAL
    pred_crit = y_pred <= alert_t
    tp = int(np.sum(true_crit & pred_crit))
    fn = int(np.sum(true_crit & ~pred_crit))
    fp = int(np.sum(~true_crit & pred_crit))
    tn = int(np.sum(~true_crit & ~pred_crit))
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "alert_threshold": alert_t,
        "recall": round(rec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
    }


def main() -> None:
    meta = json.loads(V1_META.read_text(encoding="utf-8"))
    base_features: list[str] = meta["features"]["used"]
    sensor_features = [f for f in base_features if f.startswith("sensor_")]
    train_ids = set(meta["split"]["train_engine_ids"])
    val_ids = set(meta["split"]["val_engine_ids"])
    params = dict(meta["winner"]["params"])
    seed = int(meta["split"]["random_state"])

    raw_train = load_train_fd001(DATA_DIR, cap=RUL_CAP)

    configs = [
        ("v1_single_unweighted", 0, "none"),
        ("single_step3x", 0, "step_3x"),
        ("single_expsmooth", 0, "exp_smooth"),
        ("roll5_unweighted", 5, "none"),
        ("roll5_step3x", 5, "step_3x"),
        ("roll10_unweighted", 10, "none"),
        ("roll10_step3x", 10, "step_3x"),
        ("roll10_expsmooth", 10, "exp_smooth"),
    ]

    all_results: list[dict[str, Any]] = []
    print("=== Validation-ONLY Experiments (NO test_FD001 used) ===")
    print(f"{'Experiment':<22} | {'RMSE':>7} | {'MAE':>6} | {'R@20':>6} | {'P@20':>6} | {'R@25':>6} | {'P@25':>6} | {'R@28':>6} | {'P@28':>6} | {'R@30':>6} | {'P@30':>6}")
    print("-" * 116)

    for name, window, w_scheme in configs:
        if window > 0:
            df, roll_cols = add_rolling_features(raw_train, sensor_features, window)
            feats = base_features + roll_cols
        else:
            df = raw_train
            feats = base_features

        tr = df[df["engine_id"].isin(train_ids)]
        va = df[df["engine_id"].isin(val_ids)]

        weights = make_low_rul_weights(tr["rul"].values, w_scheme)
        model = XGBRegressor(**params, tree_method="hist", random_state=seed, n_jobs=4)
        model.fit(tr[feats], tr["rul"].values, sample_weight=weights)

        pred = np.clip(model.predict(va[feats]), 0.0, float(RUL_CAP))
        y_val = va["rul"].values

        rmse = float(root_mean_squared_error(y_val, pred))
        mae = float(mean_absolute_error(y_val, pred))

        # Validation snapshot specifically at true_rul <= 25 / all cycles
        t_table = [threshold_metrics(y_val, pred, t) for t in ALERT_THRESHOLDS]
        t_map = {row["alert_threshold"]: row for row in t_table}

        # Also check recall specifically among validation rows right at RUL == 20
        mask_20 = y_val == TRUE_CRITICAL
        snap_20_rec = {
            str(int(t)): round(float(np.mean(pred[mask_20] <= t)), 4) for t in ALERT_THRESHOLDS
        }

        print(
            f"{name:<22} | {rmse:>7.4f} | {mae:>6.4f} | "
            f"{t_map[20.0]['recall']:>6.3f} | {t_map[20.0]['precision']:>6.3f} | "
            f"{t_map[25.0]['recall']:>6.3f} | {t_map[25.0]['precision']:>6.3f} | "
            f"{t_map[28.0]['recall']:>6.3f} | {t_map[28.0]['precision']:>6.3f} | "
            f"{t_map[30.0]['recall']:>6.3f} | {t_map[30.0]['precision']:>6.3f}"
        )

        all_results.append(
            {
                "name": name,
                "window": window,
                "weight_scheme": w_scheme,
                "feature_count": len(feats),
                "val_rmse": round(rmse, 4),
                "val_mae": round(mae, 4),
                "threshold_tradeoff_all_val_cycles": t_table,
                "val_recall_at_exact_rul_20": snap_20_rec,
            }
        )

    out_path = Path("models/val_experiments_v2.json")
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved full validation trade-off table to {out_path}")


if __name__ == "__main__":
    main()
