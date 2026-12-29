"""Report critical-class recall, precision, F1, and missed engines.

Also exports a small committed sample of test_FD001 cycles for the live dashboard
replay simulator (clearly labeled as simulated data).

Important: This script performs EVALUATION ONLY. It never tunes parameters on test data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.ml.constants import (
    DATASET_LABEL,
    HEALTH_THRESHOLDS,
    RUL_CAP,
    classify_health_status,
)
from src.ml.data_loader import load_test_fd001, load_train_fd001


def binary_critical_metrics(
    engine_ids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = HEALTH_THRESHOLDS["critical_max_rul"],
) -> dict[str, Any]:
    """Compute critical-class (RUL <= threshold) recall, precision, F1, and missed engines."""
    true_crit = y_true <= threshold
    pred_crit = y_pred <= threshold

    tp = int(np.sum(true_crit & pred_crit))
    fn = int(np.sum(true_crit & ~pred_crit))
    fp = int(np.sum(~true_crit & pred_crit))
    tn = int(np.sum(~true_crit & ~pred_crit))

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if (precision + recall) > 0
        else 0.0
    )

    missed_rows = []
    for eid, yt, yp, tc, pc in zip(engine_ids, y_true, y_pred, true_crit, pred_crit):
        if tc and not pc:
            missed_rows.append(
                {
                    "engine_id": int(eid),
                    "true_rul": round(float(yt), 2),
                    "predicted_rul": round(float(yp), 2),
                    "predicted_status": classify_health_status(float(yp)),
                    "error_cycles": round(float(yp - yt), 2),
                }
            )

    false_alarm_rows = []
    for eid, yt, yp, tc, pc in zip(engine_ids, y_true, y_pred, true_crit, pred_crit):
        if not tc and pc:
            false_alarm_rows.append(
                {
                    "engine_id": int(eid),
                    "true_rul": round(float(yt), 2),
                    "predicted_rul": round(float(yp), 2),
                    "true_status": classify_health_status(float(yt)),
                }
            )

    return {
        "threshold_rul_lte": threshold,
        "support_critical": tp + fn,
        "support_non_critical": fp + tn,
        "confusion_matrix": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
        "critical_recall": recall,
        "critical_precision": precision,
        "critical_f1": f1,
        "missed_critical_count": fn,
        "missed_critical_items": missed_rows,
        "false_alarm_count": fp,
        "false_alarm_items": false_alarm_rows,
    }


def export_replay_sample(
    full_test_df: pd.DataFrame,
    test_last: pd.DataFrame,
    y_pred: np.ndarray,
    features: list[str],
    out_path: Path,
) -> list[int]:
    """Select 6 diverse test engines (2 critical, 2 warning, 2 healthy by true RUL) for replay."""
    df = test_last[["engine_id", "rul_true"]].copy()
    df["pred_rul"] = y_pred
    df["true_status"] = df["rul_true"].apply(classify_health_status)

    selected: list[int] = []
    for status in ("critical", "warning", "healthy"):
        subset = df[df["true_status"] == status].sort_values("rul_true")
        selected.extend(subset["engine_id"].head(2).astype(int).tolist())
    selected = sorted(set(selected))

    # Keep only every 2nd cycle plus final cycle so the committed sample stays very small
    parts = []
    cols = ["engine_id", "cycle"] + features
    for eid in selected:
        eng = full_test_df[full_test_df["engine_id"] == eid].sort_values("cycle")
        sampled = eng.iloc[::2]
        if eng.iloc[-1]["cycle"] != sampled.iloc[-1]["cycle"]:
            sampled = pd.concat([sampled, eng.iloc[[-1]]], ignore_index=True)
        parts.append(sampled[cols])

    sample_df = pd.concat(parts, ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(out_path, index=False)
    return selected


def run_evaluation(
    data_dir: Path = Path("data/raw"),
    model_dir: Path = Path("models/v1"),
    sample_out: Path = Path("data/sample/test_fd001_replay_sample.csv"),
) -> dict[str, Any]:
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    features: list[str] = metadata["features"]["used"]
    train_ids = set(metadata["split"]["train_engine_ids"])
    val_ids = set(metadata["split"]["val_engine_ids"])
    params = metadata["winner"]["params"]
    threshold = float(metadata["health_thresholds"]["critical_max_rul"])

    # 1. Validation critical-class metrics (fit strictly on the 80 train engines only)
    train_full = load_train_fd001(data_dir, cap=RUL_CAP)
    train_part = train_full[train_full["engine_id"].isin(train_ids)]
    val_part = train_full[train_full["engine_id"].isin(val_ids)].copy()

    val_model = XGBRegressor(
        **params,
        tree_method="hist",
        random_state=metadata["split"]["random_state"],
        n_jobs=4,
    )
    val_model.fit(train_part[features], train_part["rul"].values)
    val_part["pred_rul"] = np.clip(val_model.predict(val_part[features]), 0.0, float(RUL_CAP))

    # Row-level across all validation cycles
    val_all_cycles = binary_critical_metrics(
        val_part["engine_id"].values,
        val_part["rul"].values,
        val_part["pred_rul"].values,
        threshold=threshold,
    )

    # Engine-level: did the model catch each validation engine BEFORE failure (any cycle <= threshold)?
    val_missed_engines = []
    for eid, grp in val_part.groupby("engine_id"):
        if not bool((grp["pred_rul"] <= threshold).any()):
            last_row = grp.sort_values("cycle").iloc[-1]
            val_missed_engines.append(
                {
                    "engine_id": int(eid),
                    "final_true_rul": round(float(last_row["rul"]), 2),
                    "min_predicted_rul": round(float(grp["pred_rul"].min()), 2),
                }
            )

    # 2. Validation snapshot at the exact critical boundary (cycle where true_rul == 20)
    val_at_20 = val_part[val_part["rul"] == threshold]
    val_at_20_metrics = binary_critical_metrics(
        val_at_20["engine_id"].values,
        val_at_20["rul"].values,
        val_at_20["pred_rul"].values,
        threshold=threshold,
    )

    # 3. Test set critical-class metrics using SAVED production artifact (no tuning!)
    full_test, test_last = load_test_fd001(data_dir)
    prod_model = XGBRegressor()
    prod_model.load_model(model_dir / metadata["winner"]["artifact_file"])
    test_pred = np.clip(prod_model.predict(test_last[features]), 0.0, float(RUL_CAP))

    test_metrics = binary_critical_metrics(
        test_last["engine_id"].values,
        test_last["rul_true"].values,
        test_pred,
        threshold=threshold,
    )

    # 4. Export small committed replay sample
    replay_engines = export_replay_sample(
        full_test, test_last, test_pred, features, sample_out
    )

    report = {
        "dataset_label": DATASET_LABEL,
        "model_version": metadata["model_version"],
        "winner_name": metadata["winner"]["name"],
        "critical_threshold_rul_lte": threshold,
        "note": "Evaluation only — zero hyperparameters were tuned on test_FD001.",
        "validation_all_cycles": {
            k: v
            for k, v in val_all_cycles.items()
            if k not in {"missed_critical_items", "false_alarm_items"}
        },
        "validation_engine_ever_flagged_critical": {
            "total_val_engines": int(val_part["engine_id"].nunique()),
            "engines_flagged_critical_before_failure": int(
                val_part["engine_id"].nunique() - len(val_missed_engines)
            ),
            "missed_val_engines": val_missed_engines,
        },
        "validation_at_rul_20_snapshot": val_at_20_metrics,
        "test_last_cycle_vs_rul_fd001": test_metrics,
        "replay_sample": {
            "path": str(sample_out).replace("\\", "/"),
            "engine_ids": replay_engines,
            "rows": int(len(pd.read_csv(sample_out))),
            "size_bytes": int(sample_out.stat().st_size),
        },
    }

    (model_dir / "critical_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    rep = run_evaluation()
    print("=== Critical-Class Evaluation (RUL <= 20 cycles) ===")
    v = rep["validation_all_cycles"]
    print(
        f"Validation (all cycles, n={v['support_critical']+v['support_non_critical']}): "
        f"Recall={v['critical_recall']:.4f}, Precision={v['critical_precision']:.4f}, "
        f"F1={v['critical_f1']:.4f}, CM={v['confusion_matrix']}"
    )
    ve = rep["validation_engine_ever_flagged_critical"]
    print(
        f"Validation engines flagged critical before failure: "
        f"{ve['engines_flagged_critical_before_failure']}/{ve['total_val_engines']}, "
        f"missed={ve['missed_val_engines']}"
    )
    t = rep["test_last_cycle_vs_rul_fd001"]
    print(
        f"Test last cycle (n={t['support_critical']+t['support_non_critical']}): "
        f"Recall={t['critical_recall']:.4f}, Precision={t['critical_precision']:.4f}, "
        f"F1={t['critical_f1']:.4f}, CM={t['confusion_matrix']}"
    )
    print(f"Missed critical TEST engines ({t['missed_critical_count']}): {t['missed_critical_items']}")
    print(f"False alarm TEST engines ({t['false_alarm_count']}): {t['false_alarm_items']}")
    print(f"Replay sample exported: {rep['replay_sample']}")
