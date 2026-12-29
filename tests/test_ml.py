"""Tests for Phase 1 ML pipeline: data integrity, zero leakage, artifacts, SHAP consistency."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.ml.constants import RUL_CAP, classify_health_status
from src.ml.data_loader import (
    load_test_fd001,
    load_train_fd001,
    select_non_constant_features,
    split_by_engine_id,
)
from src.ml.explain import compute_shap_values, compute_xgb_contributions

DATA_DIR = Path("data/raw")
MODEL_DIR = Path("models/v1")


def test_health_status_thresholds() -> None:
    assert classify_health_status(0) == "critical"
    assert classify_health_status(20) == "critical"
    assert classify_health_status(20.1) == "warning"
    assert classify_health_status(50) == "warning"
    assert classify_health_status(50.1) == "healthy"
    assert classify_health_status(125) == "healthy"


@pytest.mark.skipif(not (DATA_DIR / "train_FD001.txt").exists(), reason="FD001 not downloaded")
def test_train_rul_capped_at_125() -> None:
    df = load_train_fd001(DATA_DIR, cap=RUL_CAP)
    assert df["rul"].max() == RUL_CAP
    assert df["rul"].min() == 0.0
    assert df["rul_raw"].max() > RUL_CAP


@pytest.mark.skipif(not (DATA_DIR / "train_FD001.txt").exists(), reason="FD001 not downloaded")
def test_engine_split_has_no_leakage() -> None:
    df = load_train_fd001(DATA_DIR, cap=RUL_CAP)
    train_part, val_part = split_by_engine_id(df, val_size=0.2, random_state=42)
    train_engines = set(train_part["engine_id"].unique())
    val_engines = set(val_part["engine_id"].unique())
    assert train_engines.isdisjoint(val_engines)
    assert len(train_engines) + len(val_engines) == df["engine_id"].nunique()


@pytest.mark.skipif(not (DATA_DIR / "train_FD001.txt").exists(), reason="FD001 not downloaded")
def test_constant_features_detected_on_train_only() -> None:
    df = load_train_fd001(DATA_DIR, cap=RUL_CAP)
    train_part, _ = split_by_engine_id(df, val_size=0.2, random_state=42)
    kept, dropped = select_non_constant_features(train_part)
    assert len(kept) > 0
    assert len(dropped) > 0
    assert set(kept).isdisjoint(set(dropped))


@pytest.mark.skipif(not (MODEL_DIR / "metadata.json").exists(), reason="Model v1 not trained yet")
def test_model_artifact_and_beats_baseline() -> None:
    metadata = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["split"]["shared_engine_ids"] == []
    assert metadata["dataset"]["rul_cap_train"] == RUL_CAP
    assert metadata["baseline_comparison"]["beats_baseline_on_test_raw_rmse"] is True
    assert metadata["baseline_comparison"]["beats_baseline_on_test_capped_rmse"] is True

    artifact_path = MODEL_DIR / metadata["winner"]["artifact_file"]
    assert artifact_path.exists()
    assert (MODEL_DIR / metadata["shap"]["plot_file"]).exists()


@pytest.mark.skipif(
    not ((MODEL_DIR / "metadata.json").exists() and (DATA_DIR / "test_FD001.txt").exists()),
    reason="Model v1 or FD001 missing",
)
def test_model_loads_and_matches_explanations() -> None:
    metadata = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    features = metadata["features"]["used"]
    _, test_last = load_test_fd001(DATA_DIR)
    sample = test_last[features].head(10)

    artifact_path = MODEL_DIR / metadata["winner"]["artifact_file"]
    if metadata["winner"]["family"] == "xgboost":
        from xgboost import XGBRegressor

        model = XGBRegressor()
        model.load_model(artifact_path)
        preds = np.clip(model.predict(sample), 0.0, float(RUL_CAP))
        assert preds.shape == (10,)
        assert np.all(np.isfinite(preds))

        contribs, base = compute_xgb_contributions(model, sample, features)
        shap_vals, _ = compute_shap_values(model, sample, features)
        assert contribs.shape == (10, len(features))
        assert np.allclose(contribs, shap_vals, atol=1e-3)
        assert np.allclose(contribs.sum(axis=1) + base, model.predict(sample), atol=1e-3)
    else:
        import joblib

        model = joblib.load(artifact_path)
        preds = np.clip(model.predict(sample), 0.0, float(RUL_CAP))
        assert preds.shape == (10,)
        assert np.all(np.isfinite(preds))
