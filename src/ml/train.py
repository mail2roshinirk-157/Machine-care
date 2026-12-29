"""Phase 1 ML training, validation, test evaluation, SHAP analysis, and versioning.

Usage:
    python -m src.ml.train --data-dir data/raw --out-dir models --version v1

Dataset notice:
    NASA C-MAPSS FD001 is SIMULATED jet engine run-to-failure sensor data.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

from src.ml.constants import (
    DATASET_LABEL,
    DATASET_NAME,
    HEALTH_THRESHOLDS,
    RUL_CAP,
)
from src.ml.data_loader import (
    load_test_fd001,
    load_train_fd001,
    select_non_constant_features,
    split_by_engine_id,
)
from src.ml.explain import (
    compute_global_importance,
    compute_shap_values,
    compute_xgb_contributions,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RANDOM_STATE = 42
VAL_SIZE = 0.2


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return RMSE and MAE rounded cleanly for reporting."""
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {"rmse": round(rmse, 4), "mae": round(mae, 4)}


def build_candidates() -> list[tuple[str, str, Any, dict[str, Any]]]:
    """Return (name, family, estimator, params) candidates for engine-wise validation."""
    return [
        (
            "mean_baseline",
            "baseline",
            DummyRegressor(strategy="mean"),
            {"strategy": "mean"},
        ),
        (
            "random_forest_d10",
            "random_forest",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=5,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 5},
        ),
        (
            "random_forest_d15",
            "random_forest",
            RandomForestRegressor(
                n_estimators=300,
                max_depth=15,
                min_samples_leaf=3,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            {"n_estimators": 300, "max_depth": 15, "min_samples_leaf": 3},
        ),
        (
            "xgboost_d4",
            "xgboost",
            XGBRegressor(
                n_estimators=250,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=4,
            ),
            {
                "n_estimators": 250,
                "max_depth": 4,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": 2.0,
            },
        ),
        (
            "xgboost_d5",
            "xgboost",
            XGBRegressor(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.04,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=5.0,
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=4,
            ),
            {
                "n_estimators": 300,
                "max_depth": 5,
                "learning_rate": 0.04,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": 5.0,
            },
        ),
    ]


def save_shap_plot(global_importance: list[dict[str, Any]], out_path: Path, model_name: str) -> None:
    """Save a simple horizontal bar chart of mean |SHAP| feature importance."""
    top = global_importance[:12][::-1]
    labels = [item["feature"] for item in top]
    values = [item["mean_abs_shap"] for item in top]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(labels, values, color="#1f77b4")
    ax.set_xlabel("Mean |SHAP value| (impact on predicted RUL in cycles)")
    ax.set_title(f"Top Feature Importance ({model_name})\n{DATASET_LABEL}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_and_evaluate(data_dir: Path, out_dir: Path, version: str = "v1") -> dict[str, Any]:
    """Run full Phase 1 pipeline and save versioned artifacts."""
    train_full = load_train_fd001(data_dir, cap=RUL_CAP)
    _, test_last = load_test_fd001(data_dir)

    # 1. Engine-wise train/validation split (prevents engine leakage)
    train_part, val_part = split_by_engine_id(
        train_full, val_size=VAL_SIZE, random_state=RANDOM_STATE
    )
    train_engines = sorted(train_part["engine_id"].unique().tolist())
    val_engines = sorted(val_part["engine_id"].unique().tolist())

    # 2. Drop constant features using TRAINING split ONLY
    feature_cols, dropped_cols = select_non_constant_features(train_part)

    X_train = train_part[feature_cols]
    y_train = train_part["rul"].values
    X_val = val_part[feature_cols]
    y_val = val_part["rul"].values

    # 3. Evaluate all candidates on engine-wise validation set
    results: list[dict[str, Any]] = []
    best_entry: tuple[str, str, Any, dict[str, Any]] | None = None
    best_val_rmse = math.inf
    baseline_val_metrics: dict[str, float] = {}
    baseline_estimator = None

    for name, family, model, params in build_candidates():
        model.fit(X_train, y_train)
        val_pred = np.clip(model.predict(X_val), 0.0, float(RUL_CAP))
        val_metrics = regression_metrics(y_val, val_pred)
        train_pred = np.clip(model.predict(X_train), 0.0, float(RUL_CAP))
        train_metrics = regression_metrics(y_train, train_pred)

        results.append(
            {
                "name": name,
                "family": family,
                "params": params,
                "train": train_metrics,
                "val": val_metrics,
            }
        )
        if name == "mean_baseline":
            baseline_val_metrics = val_metrics
            baseline_estimator = model

        if val_metrics["rmse"] < best_val_rmse:
            best_val_rmse = val_metrics["rmse"]
            best_entry = (name, family, model, params)

    assert best_entry is not None
    winner_name, winner_family, winner_model, winner_params = best_entry

    # 4. Also keep best XGBoost and best Random Forest summaries for comparison
    best_by_family: dict[str, dict[str, Any]] = {}
    for row in results:
        fam = row["family"]
        if fam not in best_by_family or row["val"]["rmse"] < best_by_family[fam]["val"]["rmse"]:
            best_by_family[fam] = row

    # 5. Refit winner AND mean baseline on full train_FD001, evaluate ONCE on test_FD001 + RUL_FD001
    X_full = train_full[feature_cols]
    y_full = train_full["rul"].values
    X_test = test_last[feature_cols]
    y_test_raw = test_last["rul_true"].values
    y_test_capped = np.minimum(y_test_raw, float(RUL_CAP))

    baseline_final = DummyRegressor(strategy="mean").fit(X_full, y_full)
    baseline_test_pred = np.clip(baseline_final.predict(X_test), 0.0, float(RUL_CAP))
    baseline_test_raw = regression_metrics(y_test_raw, baseline_test_pred)
    baseline_test_capped = regression_metrics(y_test_capped, baseline_test_pred)

    # Re-instantiate fresh copy of winner params so fit starts clean on all train_FD001
    winner_final = dict((n, m) for n, _, m, _ in build_candidates())[winner_name]
    winner_final.fit(X_full, y_full)
    winner_test_pred = np.clip(winner_final.predict(X_test), 0.0, float(RUL_CAP))
    winner_test_raw = regression_metrics(y_test_raw, winner_test_pred)
    winner_test_capped = regression_metrics(y_test_capped, winner_test_pred)

    # 6. Save versioned artifact
    version_dir = out_dir / version
    version_dir.mkdir(parents=True, exist_ok=True)

    if winner_family == "xgboost":
        model_filename = "model.json"
        winner_final.save_model(version_dir / model_filename)
        artifact_format = "xgboost_json"
    else:
        model_filename = "model.joblib"
        joblib.dump(winner_final, version_dir / model_filename)
        artifact_format = "joblib"

    model_size_kb = round((version_dir / model_filename).stat().st_size / 1024.0, 2)

    # 7. Compute SHAP explanations on validation sample (up to 500 rows) + full test_last
    shap_sample = X_test.copy()
    shap_vals, _ = compute_shap_values(winner_final, shap_sample, feature_cols)
    global_importance = compute_global_importance(shap_vals, feature_cols)
    save_shap_plot(global_importance, version_dir / "shap_summary.png", winner_name)

    contrib_check: dict[str, Any] = {"available": False}
    if winner_family == "xgboost":
        xgb_contribs, xgb_base = compute_xgb_contributions(
            winner_final, shap_sample, feature_cols
        )
        max_abs_diff = float(np.max(np.abs(xgb_contribs - shap_vals)))
        raw_pred = winner_final.predict(shap_sample)
        max_sum_err = float(
            np.max(np.abs((xgb_contribs.sum(axis=1) + xgb_base) - raw_pred))
        )
        contrib_check = {
            "available": True,
            "method": "xgboost_pred_contribs",
            "max_abs_diff_vs_shap": round(max_abs_diff, 6),
            "max_additivity_error": round(max_sum_err, 6),
        }

    # Feature stats (from full train_FD001) — reused later for API validation / drift check (Phase 6)
    feature_stats: dict[str, dict[str, float]] = {}
    for col in feature_cols:
        series = X_full[col]
        feature_stats[col] = {
            "mean": round(float(series.mean()), 6),
            "std": round(float(series.std(ddof=0)), 6),
            "min": round(float(series.min()), 6),
            "max": round(float(series.max()), 6),
            "p05": round(float(series.quantile(0.05)), 6),
            "p95": round(float(series.quantile(0.95)), 6),
        }

    metadata: dict[str, Any] = {
        "model_version": version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": DATASET_NAME,
            "label": DATASET_LABEL,
            "train_rows": int(len(train_full)),
            "train_engines": int(train_full["engine_id"].nunique()),
            "test_engines": int(len(test_last)),
            "rul_cap_train": RUL_CAP,
        },
        "split": {
            "method": "GroupShuffleSplit_by_engine_id",
            "val_size": VAL_SIZE,
            "random_state": RANDOM_STATE,
            "train_engine_count": len(train_engines),
            "val_engine_count": len(val_engines),
            "train_engine_ids": train_engines,
            "val_engine_ids": val_engines,
            "shared_engine_ids": [],
        },
        "features": {
            "used": feature_cols,
            "dropped_constant_on_train_split": dropped_cols,
            "count": len(feature_cols),
        },
        "health_thresholds": HEALTH_THRESHOLDS,
        "winner": {
            "name": winner_name,
            "family": winner_family,
            "params": winner_params,
            "artifact_file": model_filename,
            "artifact_format": artifact_format,
            "artifact_size_kb": model_size_kb,
            "val_metrics": best_by_family[winner_family]["val"],
            "test_metrics_vs_raw_rul_fd001": winner_test_raw,
            "test_metrics_vs_capped125_rul_fd001": winner_test_capped,
        },
        "baseline_comparison": {
            "val_metrics": baseline_val_metrics,
            "test_metrics_vs_raw_rul_fd001": baseline_test_raw,
            "test_metrics_vs_capped125_rul_fd001": baseline_test_capped,
            "beats_baseline_on_test_raw_rmse": bool(
                winner_test_raw["rmse"] < baseline_test_raw["rmse"]
            ),
            "beats_baseline_on_test_capped_rmse": bool(
                winner_test_capped["rmse"] < baseline_test_capped["rmse"]
            ),
        },
        "all_candidates_validation": results,
        "best_by_family": best_by_family,
        "shap": {
            "computed_on": "test_FD001 last cycle per engine (100 rows)",
            "top_features": global_importance,
            "plot_file": "shap_summary.png",
            "api_contrib_verification": contrib_check,
        },
        "feature_stats_train_full": feature_stats,
        "api_packaging_note": (
            "Winner is XGBoost — API can use xgboost-cpu + built-in pred_contribs=True "
            "(no shap package needed in Docker image)."
            if winner_family == "xgboost"
            else "Winner is Random Forest — API packaging must change: either include shap "
            "in requirements-api.txt or consider deploying best XGBoost candidate if RMSE delta is acceptable."
        ),
    }

    with (version_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MachineCare RUL models on C-MAPSS FD001.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("models"))
    parser.add_argument("--version", type=str, default="v1")
    args = parser.parse_args()

    metadata = train_and_evaluate(args.data_dir, args.out_dir, args.version)

    print(f"=== MachineCare Phase 1 Results ({metadata['dataset']['label']}) ===")
    print(
        f"Split: {metadata['split']['train_engine_count']} train engines / "
        f"{metadata['split']['val_engine_count']} val engines (0 overlap)"
    )
    print(
        f"Features kept ({metadata['features']['count']}): "
        f"{metadata['features']['used']}"
    )
    print(
        f"Dropped constant ({len(metadata['features']['dropped_constant_on_train_split'])}): "
        f"{metadata['features']['dropped_constant_on_train_split']}"
    )
    print("\n--- Engine-wise Validation (Model Selection) ---")
    for row in metadata["all_candidates_validation"]:
        print(
            f"  {row['name']:<20} | Val RMSE: {row['val']['rmse']:>7.4f} | "
            f"Val MAE: {row['val']['mae']:>7.4f} | Train RMSE: {row['train']['rmse']:>7.4f}"
        )

    w = metadata["winner"]
    b = metadata["baseline_comparison"]
    print(f"\nWinner (by val RMSE): {w['name']} ({w['artifact_file']}, {w['artifact_size_kb']} KB)")
    print("\n--- Final Evaluation: test_FD001 last cycle vs RUL_FD001 ---")
    print(
        f"  Mean baseline (raw RUL_FD001)     | RMSE: {b['test_metrics_vs_raw_rul_fd001']['rmse']:>7.4f} "
        f"| MAE: {b['test_metrics_vs_raw_rul_fd001']['mae']:>7.4f}"
    )
    print(
        f"  {w['name']:<33} | RMSE: {w['test_metrics_vs_raw_rul_fd001']['rmse']:>7.4f} "
        f"| MAE: {w['test_metrics_vs_raw_rul_fd001']['mae']:>7.4f}"
    )
    print(
        f"  Mean baseline (capped@125 RUL)    | RMSE: {b['test_metrics_vs_capped125_rul_fd001']['rmse']:>7.4f} "
        f"| MAE: {b['test_metrics_vs_capped125_rul_fd001']['mae']:>7.4f}"
    )
    print(
        f"  {w['name']:<33} | RMSE: {w['test_metrics_vs_capped125_rul_fd001']['rmse']:>7.4f} "
        f"| MAE: {w['test_metrics_vs_capped125_rul_fd001']['mae']:>7.4f}"
    )
    print("\n--- Top 5 Global SHAP Features ---")
    for item in metadata["shap"]["top_features"][:5]:
        print(f"  {item['feature']:<12} mean|SHAP|={item['mean_abs_shap']:.4f}  ({item['description']})")
    print(f"\nAPI packaging note: {metadata['api_packaging_note']}")
    if metadata["shap"]["api_contrib_verification"]["available"]:
        c = metadata["shap"]["api_contrib_verification"]
        print(
            f"SHAP vs XGB pred_contribs check: max_abs_diff={c['max_abs_diff_vs_shap']}, "
            f"max_additivity_error={c['max_additivity_error']}"
        )


if __name__ == "__main__":
    main()
