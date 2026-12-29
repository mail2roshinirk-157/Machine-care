"""POST /predict — validate sensors, enforce daily quota, predict RUL + contributions, persist."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Request

from src.api.auth import require_api_key
from src.api.schemas import ContributionItem, PredictRequest, PredictResponse

router = APIRouter(tags=["predict"])


@router.post(
    "/predict",
    response_model=PredictResponse,
    dependencies=[Depends(require_api_key)],
)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    start = time.perf_counter()
    settings = request.app.state.settings
    db = request.app.state.db
    model_service = request.app.state.model_service

    # Enforce global daily free-tier quota stored in Postgres BEFORE inference
    db.consume_daily_quota("predict", settings.daily_predict_limit)

    feature_dict = payload.features.model_dump()
    history_dicts = (
        [h.model_dump() for h in payload.recent_history]
        if payload.recent_history
        else None
    )
    result = model_service.predict_one(feature_dict, recent_history=history_dicts, top_k=5)
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    pred_id = db.save_prediction(
        engine_id=payload.engine_id,
        cycle=payload.cycle,
        predicted_rul=result["predicted_rul"],
        health_status=result["health_status"],
        model_version=result["model_version"],
        sensor_readings=feature_dict,
        top_contributions=result["top_contributions"],
        latency_ms=latency_ms,
    )

    return PredictResponse(
        engine_id=payload.engine_id,
        cycle=payload.cycle,
        predicted_rul=result["predicted_rul"],
        health_status=result["health_status"],
        model_version=result["model_version"],
        dataset_label=result["dataset_label"],
        top_contributions=[ContributionItem(**c) for c in result["top_contributions"]],
        prediction_id=pred_id,
        stored_in_db=True,
        warning=result.get("warning"),
    )
