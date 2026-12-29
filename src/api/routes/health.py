"""GET /health — unauthenticated health probe (no Gemini call)."""

from __future__ import annotations

from fastapi import APIRouter, Request

from src.api.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    model_service = request.app.state.model_service
    db = request.app.state.db
    db_status = db.check_health()
    overall = "ok" if (model_service.is_loaded and db_status == "ok") else "degraded"
    return HealthResponse(
        status=overall,
        model_version=model_service.version,
        model_loaded=model_service.is_loaded,
        database_status=db_status,
        dataset_label=model_service.dataset_label,
    )
