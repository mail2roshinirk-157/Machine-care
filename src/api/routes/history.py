"""GET /history — paginated prediction history with optional engine_id filter."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request

from src.api.auth import require_api_key
from src.api.schemas import HistoryItem, HistoryResponse

router = APIRouter(tags=["history"])


@router.get(
    "/history",
    response_model=HistoryResponse,
    dependencies=[Depends(require_api_key)],
)
def history(
    request: Request,
    engine_id: int | None = Query(default=None, ge=1),
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> HistoryResponse:
    db = request.app.state.db
    rows, total = db.get_history(engine_id=engine_id, limit=limit, offset=offset)
    return HistoryResponse(
        items=[HistoryItem(**r) for r in rows],
        total=total,
        limit=limit,
        offset=offset,
        engine_id=engine_id,
    )
