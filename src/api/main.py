"""MachineCare FastAPI application entrypoint."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.auth import require_api_key
from src.api.config import Settings, get_settings
from src.api.db import Database
from src.api.exceptions import (
    DatabaseUnavailableError,
    GeminiRateLimitError,
    GeminiUnavailableError,
    ModelNotLoadedError,
    QuotaExceededError,
)
from src.api.logging_utils import MetricsRegistry, configure_logging, log_event
from src.api.model_service import ModelService
from src.api.routes import ask, health, history, predict
from src.rag.gemini_client import GeminiClient


def create_app(
    settings: Settings | None = None,
    model_service: ModelService | None = None,
    db: Database | None = None,
    gemini: GeminiClient | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    logger = configure_logging(cfg.log_level)
    metrics = MetricsRegistry()

    svc_model = model_service or ModelService(cfg.model_dir, cfg.model_version)
    svc_db = db or Database(cfg)
    svc_gemini = gemini or GeminiClient(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not app.state.model_service.is_loaded:
            try:
                app.state.model_service.load()
                log_event(
                    logger,
                    logging.INFO,
                    "model_loaded",
                    model_version=app.state.model_service.version,
                )
            except Exception as exc:  # noqa: BLE001
                log_event(
                    logger,
                    logging.ERROR,
                    "model_load_failed",
                    error_type=type(exc).__name__,
                )
        yield

    app = FastAPI(
        title="MachineCare API",
        description=(
            "Predictive maintenance API for Remaining Useful Life (RUL) prediction, "
            "TreeSHAP feature contributions, and grounded maintenance document Q&A. "
            "Uses NASA C-MAPSS FD001 (simulated jet engine data)."
        ),
        version=cfg.model_version,
        lifespan=lifespan,
    )

    app.state.settings = cfg
    app.state.logger = logger
    app.state.metrics = metrics
    app.state.model_service = svc_model
    app.state.db = svc_db
    app.state.gemini = svc_gemini

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    @app.middleware("http")
    async def log_and_measure(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())[:8]
        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            route_path = request.url.path
            metrics.record(route_path, status_code, latency_ms)
            log_event(
                logger,
                logging.INFO if status_code < 400 else logging.WARNING,
                "http_request",
                request_id=request_id,
                method=request.method,
                path=route_path,
                status_code=status_code,
                latency_ms=latency_ms,
            )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_: Request, exc: RequestValidationError):
        friendly = [
            {
                "field": ".".join(str(p) for p in err.get("loc", []) if p != "body"),
                "message": err.get("msg", "Invalid input"),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={
                "error": "invalid_input",
                "message": "Request validation failed. Check required numeric fields.",
                "details": friendly,
            },
        )

    @app.exception_handler(DatabaseUnavailableError)
    async def db_error_handler(_: Request, exc: DatabaseUnavailableError):
        return JSONResponse(
            status_code=503,
            content={
                "error": "database_unavailable",
                "message": str(exc) or "Database is temporarily unavailable. Please retry.",
            },
        )

    @app.exception_handler(QuotaExceededError)
    async def quota_error_handler(_: Request, exc: QuotaExceededError):
        return JSONResponse(
            status_code=429,
            content={
                "error": "daily_quota_exceeded",
                "endpoint": exc.endpoint,
                "limit": exc.limit,
                "message": str(exc),
            },
        )

    @app.exception_handler(GeminiRateLimitError)
    async def gemini_rate_handler(_: Request, exc: GeminiRateLimitError):
        return JSONResponse(
            status_code=429,
            content={
                "error": "gemini_rate_limit",
                "message": str(exc),
            },
        )

    @app.exception_handler(GeminiUnavailableError)
    async def gemini_error_handler(_: Request, exc: GeminiUnavailableError):
        return JSONResponse(
            status_code=502,
            content={
                "error": "gemini_unavailable",
                "message": str(exc),
            },
        )

    @app.exception_handler(ModelNotLoadedError)
    async def model_error_handler(_: Request, exc: ModelNotLoadedError):
        return JSONResponse(
            status_code=503,
            content={
                "error": "model_unavailable",
                "message": str(exc),
            },
        )

    @app.exception_handler(Exception)
    async def fallback_error_handler(_: Request, exc: Exception):
        log_event(
            logger,
            logging.ERROR,
            "unhandled_error",
            error_type=type(exc).__name__,
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_server_error",
                "message": "An unexpected server error occurred. Please try again.",
            },
        )

    app.include_router(health.router)
    app.include_router(predict.router)
    app.include_router(history.router)
    app.include_router(ask.router)

    @app.get("/metrics", dependencies=[Depends(require_api_key)], tags=["monitoring"])
    def get_metrics(request: Request) -> dict[str, Any]:
        snapshot = request.app.state.metrics.snapshot()
        usage: dict[str, Any] = {"status": "unavailable"}
        try:
            usage = {
                "status": "ok",
                "today": request.app.state.db.get_today_usage(),
                "limits": {
                    "predict": request.app.state.settings.daily_predict_limit,
                    "ask": request.app.state.settings.daily_ask_limit,
                },
            }
        except DatabaseUnavailableError:
            pass
        return {
            "model_version": request.app.state.model_service.version,
            "in_memory_metrics": snapshot,
            "daily_usage": usage,
        }

    return app


app = create_app()
