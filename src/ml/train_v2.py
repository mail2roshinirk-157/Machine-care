"""Train and evaluate MachineCare model v2 (rolling window=5 + low-RUL weighting + separate alert threshold).

Selection was performed strictly on engine-wise validation (see src/ml/experiment_v2.py):
- Config frozen from validation: roll5_step3x (window=5 causal mean/std, sample weights 3.0/1.5/1.0)
- True critical definition: true_rul <= 20 cycles
- Alert threshold chosen on validation: predicted_rul <= 25 cycles (recall=0.955, precision=0.815 on val)

Transparency note:
test_FD001 was already inspected during v1 evaluation, so v2 test metrics are NOT a blind holdout.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

from src.ml.constants import DATASET_LABEL, DATASET_NAME, HEALTH_THRESHOLDS, RUL_CAP
from src.ml.data_loader import load_test_fd001, load_train_fd001
from src.ml.explain import compute_global_importance, compute_xgb_contributions
from src.ml.rolling import add_rolling_features_df, build_rolling_description
from src.ml.constants import FEATURE_DESCRIPTIONS

WINDOW = 5
ALERT_CRITICAL_THRESHOLD = 25.0  # Selected on validation ONLY (true critical remains <= 20)
TRUE_CRITICAL = float(HEALTH_THRESHOLDS["critical_max_rul"])
WARNING_MAX_RUL = float(HEALTH_THRESHOLDS["warning_max_rul"])
ALERT_SWEEP = [20.0, 22.0, 25.0, 28.0, 30.0, 32.0, 35.0]


def make_step_3x_weights(y: np.ndarray) -> np.ndarray:
    return np.where(y <= 30.0, 3.0, np.where(y <= 60.0, 1.5, 1.0))


def critical_metrics_for_threshold(
    engine_ids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    alert_threshold: float,
    true_critical: float = TRUE_CRITICAL,
) -> dict[str, Any]:
    tc = y_true <= true_critical
    pc = y_pred <= alert_threshold
    tp = int(np.sum(tc & pc))
    fn = int(np.sum(tc & ~pc))
    fp = int(np.sum(~tc & pc))
    tn = int(np.sum(~tc & ~pc))
    recall = round(tp / (tp + fn), 4) if (tp + fn) else 0.0
    precision = round(tp / (tp + fp), 4) if (tp + fp) else 0.0
    f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) else 0.0

    missed = [
        {
            "engine_id": int(e),
            "true_rul": round(float(yt), 2),
            "predicted_rul": round(float(yp), 2),
            "error_cycles": round(float(yp - yt), 2),
        }
        for e, yt, yp, t_flag, p_flag in zip(engine_ids, y_true, y_pred, tc, pc)
        if t_flag and not p_flag
    ]
    false_alarms = [
        {
            "engine_id": int(e),
            "true_rul": round(float(yt), 2),
            "predicted_rul": round(float(yp), 2),
        }
        for e, yt, yp, t_flag, p_flag in zip(engine_ids, y_true, y_pred, tc, pc)
        if not t_flag and p_flag
    ]
    return {
        "true_critical_rul_lte": true_critical,
        "alert_threshold_rul_lte": alert_threshold,
        "confusion_matrix": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "missed_count": fn,
        "missed_items": missed,
        "false_alarm_count": fp,
        "false_alarm_items": false_alarms,
    }


def main(
    data_dir: Path = Path("data/raw"),
    v1_dir: Path = Path("models/v1"),
    out_dir: Path = Path("models/v2"),
) -> dict[str, Any]:
    v1_meta = json.loads((v1_dir / "metadata.json").read_text(encoding="utf-8"))
    base_features: list[str] = v1_meta["features"]["used"]
    sensor_cols = [c for c in base_features if c.startswith("sensor_")]
    train_ids = set(v1_meta["split"]["train_engine_ids"])
    val_ids = set(v1_meta["split"]["val_engine_ids"])
    params = dict(v1_meta["winner"]["params"])
    seed = int(v1_meta["split"]["random_state"])

    # 1. Load & engineer causal rolling window features (per engine)
    train_raw = load_train_fd001(data_dir, cap=RUL_CAP)
    train_df, roll_cols = add_rolling_features_df(train_raw, sensor_cols, window=WINDOW)
    all_features = base_features + roll_cols

    test_full_raw, test_last_raw = load_test_fd001(data_dir)
    test_full, _ = add_rolling_features_df(test_full_raw, sensor_cols, window=WINDOW)
    test_last = (
        test_full.sort_values(["engine_id", "cycle"])
        .groupby("engine_id", as_index=False)
        .tail(1)
        .sort_values("engine_id")
        .reset_index(drop=True)
    )
    test_last["rul_true"] = test_last_raw.sort_values("engine_id")["rul_true"].values

    # 2. Validation fit & trade-off table (identical split to v1)
    tr_part = train_df[train_df["engine_id"].isin(train_ids)]
    va_part = train_df[train_df["engine_id"].isin(val_ids)]

    val_model = XGBRegressor(**params, tree_method="hist", random_state=seed, n_jobs=4)
    val_model.fit(
        tr_part[all_features],
        tr_part["rul"].values,
        sample_weight=make_step_3x_weights(tr_part["rul"].values),
    )
    val_pred = np.clip(val_model.predict(va_part[all_features]), 0.0, float(RUL_CAP))
    val_rmse = round(float(root_mean_squared_error(va_part["rul"].values, val_pred)), 4)
    val_mae = round(float(mean_absolute_error(va_part["rul"].values, val_pred)), 4)

    val_tradeoff = []
    for t in ALERT_SWEEP:
        m = critical_metrics_for_threshold(
            va_part["engine_id"].values, va_part["rul"].values, val_pred, alert_threshold=t
        )
        val_tradeoff.append(
            {
                "alert_threshold": t,
                "recall": m["recall"],
                "precision": m["precision"],
                "f1": m["f1"],
                "confusion_matrix": m["confusion_matrix"],
            }
        )

    val_at_20 = critical_metrics_for_threshold(
        va_part["engine_id"].values, va_part["rul"].values, val_pred, alert_threshold=20.0
    )
    val_at_25 = critical_metrics_for_threshold(
        va_part["engine_id"].values,
        va_part["rul"].values,
        val_pred,
        alert_threshold=ALERT_CRITICAL_THRESHOLD,
    )

    # 3. Refit frozen v2 config on full train_FD001
    final_model = XGBRegressor(**params, tree_method="hist", random_state=seed, n_jobs=4)
    final_model.fit(
        train_df[all_features],
        train_df["rul"].values,
        sample_weight=make_step_3x_weights(train_df["rul"].values),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.json"
    final_model.save_model(model_path)
    model_size_kb = round(model_path.stat().st_size / 1024.0, 2)

    # 4. Evaluate ONCE on test_FD001 last cycle (NOT a blind holdout — disclosed!)
    test_pred = np.clip(final_model.predict(test_last[all_features]), 0.0, float(RUL_CAP))
    y_test_raw = test_last["rul_true"].values
    y_test_cap = np.minimum(y_test_raw, float(RUL_CAP))

    test_rmse_raw = round(float(root_mean_squared_error(y_test_raw, test_pred)), 4)
    test_mae_raw = round(float(mean_absolute_error(y_test_raw, test_pred)), 4)
    test_rmse_cap = round(float(root_mean_squared_error(y_test_cap, test_pred)), 4)
    test_mae_cap = round(float(mean_absolute_error(y_test_cap, test_pred)), 4)

    test_at_20 = critical_metrics_for_threshold(
        test_last["engine_id"].values, y_test_raw, test_pred, alert_threshold=20.0
    )
    test_at_25 = critical_metrics_for_threshold(
        test_last["engine_id"].values,
        y_test_raw,
        test_pred,
        alert_threshold=ALERT_CRITICAL_THRESHOLD,
    )

    # 5. Built-in TreeSHAP global feature importance
    contribs, base_vals = compute_xgb_contributions(final_model, test_last[all_features], all_features)
    raw_pred = final_model.predict(test_last[all_features])
    max_add_err = round(float(np.max(np.abs((contribs.sum(axis=1) + base_vals) - raw_pred))), 6)
    global_imp = compute_global_importance(contribs, all_features)
    for item in global_imp:
        item["description"] = build_rolling_description(item["feature"], FEATURE_DESCRIPTIONS)

    # Feature stats for drift checking (base 17 features, matching incoming raw API inputs)
    feature_stats: dict[str, dict[str, float]] = {}
    for col in base_features:
        s = train_df[col]
        feature_stats[col] = {
            "mean": round(float(s.mean()), 6),
            "std": round(float(s.std(ddof=0)), 6),
            "min": round(float(s.min()), 6),
            "max": round(float(s.max()), 6),
            "p05": round(float(s.quantile(0.05)), 6),
            "p95": round(float(s.quantile(0.95)), 6),
        }

    metadata: dict[str, Any] = {
        "model_version": "v2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_already_inspected_in_v1": True,
        "transparency_note": (
            "Model features, sample weights, and alert threshold (25.0) were selected strictly on "
            "engine-wise validation. However, test_FD001 results were already viewed in v1, so "
            "v2 test metrics are NOT a blind holdout."
        ),
        "dataset": {
            "name": DATASET_NAME,
            "label": DATASET_LABEL,
            "train_rows": int(len(train_df)),
            "train_engines": int(train_df["engine_id"].nunique()),
            "test_engines": int(len(test_last)),
            "rul_cap_train": RUL_CAP,
        },
        "split": v1_meta["split"],
        "features": {
            "base": base_features,
            "rolling_sensor_cols": sensor_cols,
            "rolling_window": WINDOW,
            "used": all_features,
            "dropped_constant_on_train_split": v1_meta["features"]["dropped_constant_on_train_split"],
            "count": len(all_features),
        },
        "sample_weighting": {
            "scheme": "step_3x",
            "rule": "3.0 if rul <= 30; 1.5 if 30 < rul <= 60; else 1.0",
        },
        "health_thresholds": {
            "true_critical_rul_lte": TRUE_CRITICAL,
            "alert_critical_max_rul": ALERT_CRITICAL_THRESHOLD,
            "warning_max_rul": WARNING_MAX_RUL,
        },
        "winner": {
            "name": "xgboost_d5_roll5_step3x",
            "family": "xgboost",
            "params": params,
            "artifact_file": "model.json",
            "artifact_format": "xgboost_json",
            "artifact_size_kb": model_size_kb,
            "val_metrics": {"rmse": val_rmse, "mae": val_mae},
            "test_metrics_vs_raw_rul_fd001": {"rmse": test_rmse_raw, "mae": test_mae_raw},
            "test_metrics_vs_capped125_rul_fd001": {"rmse": test_rmse_cap, "mae": test_mae_cap},
        },
        "baseline_comparison": {
            **v1_meta["baseline_comparison"],
            "beats_baseline_on_test_raw_rmse": bool(
                test_rmse_raw < v1_meta["baseline_comparison"]["test_metrics_vs_raw_rul_fd001"]["rmse"]
            ),
            "beats_baseline_on_test_capped_rmse": bool(
                test_rmse_cap < v1_meta["baseline_comparison"]["test_metrics_vs_capped125_rul_fd001"]["rmse"]
            ),
        },
        "validation_threshold_tradeoff": val_tradeoff,
        "critical_metrics": {
            "validation_alert_20": {k: v for k, v in val_at_20.items() if k not in {"missed_items", "false_alarm_items"}},
            "validation_alert_25": {k: v for k, v in val_at_25.items() if k not in {"missed_items", "false_alarm_items"}},
            "test_alert_20": test_at_20,
            "test_alert_25": test_at_25,
        },
        "shap": {
            "method": "xgboost_pred_contribs",
            "max_additivity_error": max_add_err,
            "top_features": global_imp[:10],
        },
        "feature_stats_train_full": feature_stats,
    }

    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Print clear summary
    print("=== MachineCare v2 (roll5_step3x, alert threshold <= 25) ===")
    print(f"Artifact: {model_path} ({model_size_kb} KB, {len(all_features)} features)")
    print(f"Validation RMSE/MAE: {val_rmse} / {val_mae} (v1: 16.7852 / 12.0821)")
    print(f"Validation critical @ alert<=20: R={val_at_20['recall']}, P={val_at_20['precision']}, F1={val_at_20['f1']}")
    print(f"Validation critical @ alert<=25: R={val_at_25['recall']}, P={val_at_25['precision']}, F1={val_at_25['f1']}")
    print(f"Test RMSE/MAE (raw):       {test_rmse_raw} / {test_mae_raw} (v1: 17.8461 / 13.0536)")
    print(f"Test RMSE/MAE (capped125): {test_rmse_cap} / {test_mae_cap} (v1: 16.8520 / 11.9836)")
    print(
        f"Test critical @ alert<=20: R={test_at_20['recall']}, P={test_at_20['precision']}, "
        f"F1={test_at_20['f1']}, missed={test_at_20['missed_count']}, fp={test_at_20['false_alarm_count']}"
    )
    print(
        f"Test critical @ alert<=25: R={test_at_25['recall']}, P={test_at_25['precision']}, "
        f"F1={test_at_25['f1']}, missed={test_at_25['missed_count']}, fp={test_at_25['false_alarm_count']}"
    )
    print(f"Missed test engines @ alert<=25: {test_at_25['missed_items']}")
    print(f"False alarms @ alert<=25: {test_at_25['false_alarm_items']}")
    print(f"Built-in TreeSHAP max_additivity_error: {max_add_err}")
    return metadata


if __name__ == "__main__":
    main()
