"""POST /ask — grounded RAG Q&A with daily quota protection and source citations."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from src.api.auth import require_api_key
from src.api.schemas import AskRequest, AskResponse, SourceCitation
from src.rag.retriever import answer_question

router = APIRouter(tags=["rag"])


@router.post(
    "/ask",
    response_model=AskResponse,
    dependencies=[Depends(require_api_key)],
)
def ask(payload: AskRequest, request: Request) -> AskResponse:
    settings = request.app.state.settings
    db = request.app.state.db
    gemini = request.app.state.gemini

    # Enforce global daily limit in Postgres BEFORE calling Gemini
    db.consume_daily_quota("ask", settings.daily_ask_limit)

    res = answer_question(
        question=payload.question,
        db=db,
        gemini=gemini,
        settings=settings,
    )
    return AskResponse(
        question=res["question"],
        answer=res["answer"],
        found=res["found"],
        sources=[SourceCitation(**s) for s in res["sources"]],
        model_version=res["model_version"],
        note=res["note"],
    )
