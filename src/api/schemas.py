"""Pydantic v2 request and response schemas with strict validation."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SensorFeatures(BaseModel):
    """Exact 17 non-constant FD001 features required by models/v1."""

    model_config = ConfigDict(extra="forbid")

    op_setting_1: float
    op_setting_2: float
    sensor_2: float
    sensor_3: float
    sensor_4: float
    sensor_6: float
    sensor_7: float
    sensor_8: float
    sensor_9: float
    sensor_11: float
    sensor_12: float
    sensor_13: float
    sensor_14: float
    sensor_15: float
    sensor_17: float
    sensor_20: float
    sensor_21: float

    @field_validator("*", mode="after")
    @classmethod
    def check_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Sensor values must be finite numbers (no NaN or Infinity).")
        return float(value)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    engine_id: int = Field(..., ge=1, le=1_000_000, description="Machine / engine identifier")
    cycle: int | None = Field(
        default=None, ge=1, le=100_000, description="Optional observed operating cycle"
    )
    features: SensorFeatures
    recent_history: list[SensorFeatures] | None = Field(
        default=None,
        max_length=20,
        description=(
            "Optional previous readings for the same engine (oldest to newest, excluding "
            "current `features`). Used to compute causal rolling-window features for model v2."
        ),
    )


class ContributionItem(BaseModel):
    feature: str
    description: str
    value: float
    contribution: float
    direction: Literal["increases_rul", "decreases_rul"]


class PredictResponse(BaseModel):
    engine_id: int
    cycle: int | None
    predicted_rul: float
    health_status: Literal["healthy", "warning", "critical"]
    model_version: str
    dataset_label: str
    top_contributions: list[ContributionItem]
    prediction_id: int | None = None
    stored_in_db: bool = True
    warning: str | None = None


class HistoryItem(BaseModel):
    id: int
    engine_id: int
    cycle: int | None
    predicted_rul: float
    health_status: Literal["healthy", "warning", "critical"]
    model_version: str
    top_contributions: list[dict[str, Any]]
    created_at: datetime


class HistoryResponse(BaseModel):
    items: list[HistoryItem]
    total: int
    limit: int
    offset: int
    engine_id: int | None = None


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=3, max_length=500)

    @field_validator("question", mode="after")
    @classmethod
    def strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("Question must contain at least 3 non-whitespace characters.")
        return cleaned


class SourceCitation(BaseModel):
    doc_id: str
    source_file: str
    section: str | None
    chunk_index: int
    similarity: float
    excerpt: str
    is_sample: bool = True


class AskResponse(BaseModel):
    question: str
    answer: str
    found: bool
    sources: list[SourceCitation]
    model_version: str
    note: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_version: str
    model_loaded: bool
    database_status: Literal["ok", "down", "unconfigured"]
    dataset_label: str
