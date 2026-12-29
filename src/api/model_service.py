"""Load versioned XGBoost model and compute RUL + built-in TreeSHAP contributions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.api.exceptions import ModelNotLoadedError
from src.ml.constants import DATASET_LABEL, RUL_CAP, classify_health_status
from src.ml.explain import compute_xgb_contributions, format_top_contributions


class ModelService:
    """In-memory XGBoost inference wrapper using xgboost-cpu built-in pred_contribs."""

    def __init__(self, model_dir: Path, version: str = "v1") -> None:
        self.model_dir = model_dir / version
        self.version = version
        self.model: XGBRegressor | None = None
        self.metadata: dict[str, Any] = {}
        self.feature_names: list[str] = []
        self.rul_cap: float = float(RUL_CAP)
        self.dataset_label: str = DATASET_LABEL

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and bool(self.feature_names)

    def load(self) -> None:
        meta_path = self.model_dir / "metadata.json"
        if not meta_path.exists():
            raise ModelNotLoadedError(f"Model metadata not found at {meta_path}")
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        artifact_file = metadata["winner"]["artifact_file"]
        artifact_path = self.model_dir / artifact_file
        if not artifact_path.exists():
            raise ModelNotLoadedError(f"Model artifact not found at {artifact_path}")
        if metadata["winner"]["family"] != "xgboost":
            raise ModelNotLoadedError(
                f"Expected XGBoost artifact for slim API, found {metadata['winner']['family']}."
            )

        model = XGBRegressor()
        model.load_model(artifact_path)

        self.metadata = metadata
        self.model = model
        self.feature_names = list(metadata["features"]["used"])
        self.rul_cap = float(metadata["dataset"].get("rul_cap_train", RUL_CAP))
        self.dataset_label = str(metadata["dataset"].get("label", DATASET_LABEL))

    def predict_one(self, feature_values: dict[str, float], top_k: int = 5) -> dict[str, Any]:
        if not self.is_loaded or self.model is None:
            raise ModelNotLoadedError("Prediction model is not loaded yet.")

        ordered = {name: float(feature_values[name]) for name in self.feature_names}
        df = pd.DataFrame([ordered], columns=self.feature_names)

        raw_pred = float(self.model.predict(df)[0])
        predicted_rul = round(float(np.clip(raw_pred, 0.0, self.rul_cap)), 2)
        status = classify_health_status(predicted_rul)

        contribs, _ = compute_xgb_contributions(self.model, df, self.feature_names)
        top_contribs = format_top_contributions(
            contribs[0], df.iloc[0], self.feature_names, top_k=top_k
        )

        return {
            "predicted_rul": predicted_rul,
            "health_status": status,
            "model_version": self.version,
            "dataset_label": self.dataset_label,
            "top_contributions": top_contribs,
        }
