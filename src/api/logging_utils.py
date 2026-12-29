"""Structured JSON logging with secret redaction and lightweight request metrics."""

from __future__ import annotations

import json
import logging
import sys
import threading
from datetime import datetime, timezone
from typing import Any

SENSITIVE_KEY_MARKERS = (
    "api_key",
    "apikey",
    "authorization",
    "secret",
    "password",
    "token",
    "database_url",
    "dsn",
)


def redact_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Recursively mask any field whose key looks sensitive."""
    cleaned: dict[str, Any] = {}
    for k, v in data.items():
        lower_k = k.lower()
        if any(marker in lower_k for marker in SENSITIVE_KEY_MARKERS):
            cleaned[k] = "[REDACTED]"
        elif isinstance(v, dict):
            cleaned[k] = redact_dict(v)
        else:
            cleaned[k] = v
    return cleaned


class JsonFormatter(logging.Formatter):
    """Emit one JSON object per log line for easy Cloud Run log querying."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            payload.update(redact_dict(extra))
        if record.exc_info:
            payload["exception_type"] = record.exc_info[0].__name__ if record.exc_info[0] else "Error"
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("machinecare")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def log_event(logger: logging.Logger, level: int, message: str, **fields: Any) -> None:
    logger.log(level, message, extra={"extra_fields": fields})


class MetricsRegistry:
    """Thread-safe in-memory latency and error counters (per Cloud Run instance)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: dict[str, int] = {}
        self._errors: dict[str, int] = {}
        self._latency_sum_ms: dict[str, float] = {}
        self._latency_max_ms: dict[str, float] = {}

    def record(self, route: str, status_code: int, latency_ms: float) -> None:
        with self._lock:
            self._counts[route] = self._counts.get(route, 0) + 1
            if status_code >= 400:
                self._errors[route] = self._errors.get(route, 0) + 1
            self._latency_sum_ms[route] = self._latency_sum_ms.get(route, 0.0) + latency_ms
            self._latency_max_ms[route] = max(self._latency_max_ms.get(route, 0.0), latency_ms)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            routes: dict[str, Any] = {}
            for route, count in self._counts.items():
                total_ms = self._latency_sum_ms.get(route, 0.0)
                routes[route] = {
                    "requests": count,
                    "errors": self._errors.get(route, 0),
                    "error_rate": round(self._errors.get(route, 0) / count, 4) if count else 0.0,
                    "avg_latency_ms": round(total_ms / count, 2) if count else 0.0,
                    "max_latency_ms": round(self._latency_max_ms.get(route, 0.0), 2),
                }
            return {"routes": routes, "total_requests": sum(self._counts.values())}
