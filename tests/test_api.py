"""API tests with Postgres and Gemini mocked — verifies real model inference too."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.config import Settings
from src.api.exceptions import (
    DatabaseUnavailableError,
    GeminiRateLimitError,
    QuotaExceededError,
)
from src.api.logging_utils import redact_dict
from src.api.main import create_app
from src.api.model_service import ModelService
from src.ml.drift import compute_drift_report

TEST_API_KEY = "unit-test-dummy-key-not-a-secret"
SAMPLE_CSV = Path("data/sample/test_fd001_replay_sample.csv")
MODEL_DIR = Path("models")


class FakeDB:
    """In-memory mock of Database for fast, isolated API tests."""

    def __init__(self, healthy: bool = True) -> None:
        self.healthy = healthy
        self.rows: list[dict[str, Any]] = []
        self.counts: dict[str, int] = {}
        self.chunks: list[dict[str, Any]] = []

    def check_health(self) -> str:
        return "ok" if self.healthy else "down"

    def consume_daily_quota(self, endpoint: str, limit: int) -> int:
        if not self.healthy:
            raise DatabaseUnavailableError("Database is temporarily unavailable.")
        current = self.counts.get(endpoint, 0)
        if current >= limit:
            raise QuotaExceededError(endpoint=endpoint, limit=limit)
        self.counts[endpoint] = current + 1
        return current + 1

    def get_today_usage(self) -> dict[str, int]:
        if not self.healthy:
            raise DatabaseUnavailableError("Database is temporarily unavailable.")
        return dict(self.counts)

    def save_prediction(
        self,
        engine_id: int,
        cycle: int | None,
        predicted_rul: float,
        health_status: str,
        model_version: str,
        sensor_readings: dict[str, float],
        top_contributions: list[dict[str, Any]],
        latency_ms: float | None = None,
    ) -> int:
        if not self.healthy:
            raise DatabaseUnavailableError("Database is temporarily unavailable.")
        pred_id = len(self.rows) + 1
        self.rows.append(
            {
                "id": pred_id,
                "engine_id": engine_id,
                "cycle": cycle,
                "predicted_rul": predicted_rul,
                "health_status": health_status,
                "model_version": model_version,
                "top_contributions": top_contributions,
                "created_at": datetime.now(timezone.utc),
            }
        )
        return pred_id

    def get_history(
        self,
        engine_id: int | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        if not self.healthy:
            raise DatabaseUnavailableError("Database is temporarily unavailable.")
        filtered = [
            r for r in reversed(self.rows) if engine_id is None or r["engine_id"] == engine_id
        ]
        return filtered[offset : offset + limit], len(filtered)

    def search_similar_chunks(
        self, query_embedding: list[float], top_k: int = 4
    ) -> list[dict[str, Any]]:
        if not self.healthy:
            raise DatabaseUnavailableError("Database is temporarily unavailable.")
        return self.chunks[:top_k]


class FakeGemini:
    def __init__(self, rate_limited: bool = False, answer: str = "Sensor 11 is top [Source 1]."):
        self.rate_limited = rate_limited
        self.answer = answer

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if self.rate_limited:
            raise GeminiRateLimitError("Gemini free-tier rate limit reached.")
        return [[0.1] * 768 for _ in texts]

    def generate_grounded_answer(self, system_prompt: str, user_prompt: str) -> str:
        if self.rate_limited:
            raise GeminiRateLimitError("Gemini free-tier rate limit reached.")
        return self.answer


def _sample_features() -> dict[str, float]:
    df = pd.read_csv(SAMPLE_CSV)
    row = df.iloc[0].to_dict()
    row.pop("engine_id", None)
    row.pop("cycle", None)
    return {k: float(v) for k, v in row.items()}


def _make_client(
    db: FakeDB | None = None,
    gemini: FakeGemini | None = None,
    daily_predict_limit: int = 300,
    daily_ask_limit: int = 50,
) -> tuple[TestClient, FakeDB]:
    fake_db = db or FakeDB(healthy=True)
    fake_gemini = gemini or FakeGemini()
    settings = Settings(
        api_key=TEST_API_KEY,
        database_url="postgresql://mock/mock",
        gemini_api_key="mock-gemini-not-real",
        model_dir=MODEL_DIR,
        model_version="v1",
        daily_predict_limit=daily_predict_limit,
        daily_ask_limit=daily_ask_limit,
        rag_similarity_threshold=0.45,
    )
    svc = ModelService(MODEL_DIR, "v1")
    svc.load()
    app = create_app(settings=settings, model_service=svc, db=fake_db, gemini=fake_gemini)
    return TestClient(app), fake_db


def test_health_no_auth_required() -> None:
    client, _ = _make_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_version"] == "v1"
    assert body["model_loaded"] is True
    assert body["database_status"] == "ok"


def test_health_reports_degraded_when_db_down() -> None:
    client, _ = _make_client(db=FakeDB(healthy=False))
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "degraded"
    assert resp.json()["database_status"] == "down"


def test_auth_required_on_protected_routes() -> None:
    client, _ = _make_client()
    payload = {"engine_id": 31, "cycle": 1, "features": _sample_features()}
    assert client.post("/predict", json=payload).status_code == 401
    assert client.get("/history").status_code == 401
    assert client.post("/ask", json={"question": "What is sensor 11?"}).status_code == 401
    assert client.get("/metrics").status_code == 401
    assert client.get("/history", headers={"X-API-Key": "wrong"}).status_code == 401


def test_predict_history_and_real_contributions() -> None:
    client, _ = _make_client()
    headers = {"X-API-Key": TEST_API_KEY}
    features = _sample_features()

    resp = client.post(
        "/predict",
        json={"engine_id": 31, "cycle": 1, "features": features},
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["engine_id"] == 31
    assert data["cycle"] == 1
    assert 0.0 <= data["predicted_rul"] <= 125.0
    assert data["health_status"] in {"healthy", "warning", "critical"}
    assert data["model_version"] == "v1"
    assert len(data["top_contributions"]) == 5
    assert data["stored_in_db"] is True
    assert data["prediction_id"] == 1

    # Add a second prediction for another engine
    client.post(
        "/predict",
        json={"engine_id": 49, "cycle": 5, "features": features},
        headers=headers,
    )

    hist_all = client.get("/history?limit=1&offset=0", headers=headers)
    assert hist_all.status_code == 200
    assert hist_all.json()["total"] == 2
    assert len(hist_all.json()["items"]) == 1
    assert hist_all.json()["items"][0]["engine_id"] == 49

    hist_filtered = client.get("/history?engine_id=31", headers=headers)
    assert hist_filtered.status_code == 200
    assert hist_filtered.json()["total"] == 1
    assert hist_filtered.json()["items"][0]["engine_id"] == 31


def test_predict_validation_rejects_bad_input() -> None:
    client, _ = _make_client()
    headers = {"X-API-Key": TEST_API_KEY}
    bad_features = _sample_features()
    bad_features.pop("sensor_11")

    resp = client.post(
        "/predict",
        json={"engine_id": 1, "features": bad_features},
        headers=headers,
    )
    assert resp.status_code == 422
    assert resp.json()["error"] == "invalid_input"

    # Extra unknown field rejected
    extra_features = _sample_features()
    extra_features["sensor_99"] = 1.23
    resp2 = client.post(
        "/predict",
        json={"engine_id": 1, "features": extra_features},
        headers=headers,
    )
    assert resp2.status_code == 422

    # Non-finite string/NaN rejected by JSON or validator
    raw = json.dumps({"engine_id": 1, "features": {**_sample_features(), "sensor_2": "NaN"}})
    resp3 = client.post(
        "/predict",
        content=raw,
        headers={**headers, "Content-Type": "application/json"},
    )
    assert resp3.status_code == 422


def test_daily_quota_limit_enforced() -> None:
    client, _ = _make_client(daily_predict_limit=1, daily_ask_limit=1)
    headers = {"X-API-Key": TEST_API_KEY}
    payload = {"engine_id": 31, "cycle": 1, "features": _sample_features()}

    assert client.post("/predict", json=payload, headers=headers).status_code == 200
    resp2 = client.post("/predict", json=payload, headers=headers)
    assert resp2.status_code == 429
    assert resp2.json()["error"] == "daily_quota_exceeded"


def test_database_down_returns_friendly_503() -> None:
    client, _ = _make_client(db=FakeDB(healthy=False))
    headers = {"X-API-Key": TEST_API_KEY}
    payload = {"engine_id": 31, "cycle": 1, "features": _sample_features()}

    resp = client.post("/predict", json=payload, headers=headers)
    assert resp.status_code == 503
    assert resp.json()["error"] == "database_unavailable"

    resp_hist = client.get("/history", headers=headers)
    assert resp_hist.status_code == 503


def test_gemini_rate_limit_returns_friendly_429() -> None:
    client, _ = _make_client(gemini=FakeGemini(rate_limited=True))
    headers = {"X-API-Key": TEST_API_KEY}
    resp = client.post("/ask", json={"question": "What is sensor 11?"}, headers=headers)
    assert resp.status_code == 429
    assert resp.json()["error"] == "gemini_rate_limit"


def test_metrics_endpoint_and_secret_redaction() -> None:
    client, _ = _make_client()
    headers = {"X-API-Key": TEST_API_KEY}
    client.get("/health")
    resp = client.get("/metrics", headers=headers)
    assert resp.status_code == 200
    assert resp.json()["in_memory_metrics"]["total_requests"] >= 1

    redacted = redact_dict({"api_key": "abc", "database_url": "pg://", "path": "/health"})
    assert redacted["api_key"] == "[REDACTED]"
    assert redacted["database_url"] == "[REDACTED]"
    assert redacted["path"] == "/health"


def test_drift_check_runs_on_replay_sample() -> None:
    df = pd.read_csv(SAMPLE_CSV)
    report = compute_drift_report(df, MODEL_DIR / "v1" / "metadata.json")
    assert report["rows_checked"] == len(df)
    assert report["overall_status"] in {"ok", "drift_warning", "drift_alert"}
    assert len(report["features"]) == 17
