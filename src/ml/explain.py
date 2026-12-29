"""Model explainability helpers.

Uses:
- XGBoost's built-in TreeSHAP (`pred_contribs=True`) for lightweight API inference
  without needing the `shap` package inside the production Docker image.
- `shap.TreeExplainer` during offline training/verification to confirm exact match
  and generate global importance summaries/plots.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.ml.constants import FEATURE_DESCRIPTIONS
from src.ml.rolling import build_rolling_description


def compute_xgb_contributions(
    model: Any,
    X: pd.DataFrame,
    feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact TreeSHAP contributions via XGBoost's built-in pred_contribs=True.

    Returns:
        contributions: shape (n_samples, n_features)
        base_values: shape (n_samples,)
    """
    import xgboost as xgb

    dmatrix = xgb.DMatrix(X[feature_names], feature_names=feature_names)
    raw = model.get_booster().predict(dmatrix, pred_contribs=True)
    contributions = raw[:, :-1]
    base_values = raw[:, -1]
    return contributions, base_values


def compute_shap_values(
    model: Any,
    X: pd.DataFrame,
    feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute SHAP values using the `shap` library's TreeExplainer (offline use)."""
    import shap

    explainer = shap.TreeExplainer(model)
    shap_vals = np.asarray(explainer.shap_values(X[feature_names]), dtype=float)
    base = explainer.expected_value
    if np.ndim(base) == 0:
        base_values = np.full(len(X), float(base), dtype=float)
    else:
        base_values = np.full(len(X), float(np.ravel(base)[0]), dtype=float)
    return shap_vals, base_values


def format_top_contributions(
    contribution_row: np.ndarray,
    feature_values_row: pd.Series,
    feature_names: list[str],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Return top_k sensors sorted by absolute impact on predicted RUL."""
    items: list[dict[str, Any]] = []
    for idx, feat in enumerate(feature_names):
        contrib = float(contribution_row[idx])
        items.append(
            {
                "feature": feat,
                "description": build_rolling_description(feat, FEATURE_DESCRIPTIONS),
                "value": round(float(feature_values_row[feat]), 4),
                "contribution": round(contrib, 4),
                "direction": "increases_rul" if contrib >= 0 else "decreases_rul",
            }
        )
    items.sort(key=lambda d: abs(d["contribution"]), reverse=True)
    return items[:top_k]


def compute_global_importance(
    contributions: np.ndarray,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    """Rank features globally by mean absolute SHAP contribution."""
    mean_abs = np.mean(np.abs(contributions), axis=0)
    ranking = [
        {
            "feature": feat,
            "description": FEATURE_DESCRIPTIONS.get(feat, feat),
            "mean_abs_shap": round(float(val), 4),
        }
        for feat, val in zip(feature_names, mean_abs)
    ]
    ranking.sort(key=lambda d: d["mean_abs_shap"], reverse=True)
    return ranking
