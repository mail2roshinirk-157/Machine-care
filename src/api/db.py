"""Postgres + pgvector data access layer (Neon compatible) with timeouts and safe errors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.api.config import Settings
from src.api.exceptions import DatabaseUnavailableError, QuotaExceededError

SCHEMA_PATH = Path(__file__).parent / "schema.sql"


class Database:
    """Thin psycopg3 wrapper for predictions, document chunks, and daily usage limits."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def is_configured(self) -> bool:
        return bool(self.settings.database_url.strip())

    def _connect(self):
        if not self.is_configured:
            raise DatabaseUnavailableError("Database is not configured on the server.")
        try:
            import psycopg
            from pgvector.psycopg import register_vector

            conn = psycopg.connect(
                self.settings.database_url,
                connect_timeout=self.settings.db_connect_timeout_sec,
                options=f"-c statement_timeout={self.settings.db_statement_timeout_ms}",
            )
            register_vector(conn)
            return conn
        except Exception as exc:  # noqa: BLE001
            raise DatabaseUnavailableError(
                "Could not connect to the database. Please try again shortly."
            ) from exc

    def init_schema(self) -> None:
        """Apply repeatable schema.sql (safe to run multiple times)."""
        sql = SCHEMA_PATH.read_text(encoding="utf-8")
        if not self.is_configured:
            raise DatabaseUnavailableError("DATABASE_URL is required to initialize schema.")
        try:
            import psycopg

            with psycopg.connect(
                self.settings.database_url,
                connect_timeout=self.settings.db_connect_timeout_sec,
                autocommit=True,
            ) as conn:
                with conn.cursor() as cur:
                    cur.execute(sql)
        except Exception as exc:  # noqa: BLE001
            raise DatabaseUnavailableError(f"Schema initialization failed: {type(exc).__name__}") from exc

    def check_health(self) -> str:
        """Return 'ok', 'down', or 'unconfigured' without leaking connection strings."""
        if not self.is_configured:
            return "unconfigured"
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1;")
                    cur.fetchone()
            return "ok"
        except Exception:  # noqa: BLE001
            return "down"

    def consume_daily_quota(self, endpoint: str, limit: int) -> int:
        """Atomically increment daily usage counter in Postgres; raise QuotaExceededError at cap."""
        sql = """
            INSERT INTO daily_usage (usage_date, endpoint, request_count)
            VALUES (CURRENT_DATE, %s, 1)
            ON CONFLICT (usage_date, endpoint)
            DO UPDATE SET request_count = daily_usage.request_count + 1
            WHERE daily_usage.request_count < %s
            RETURNING request_count;
        """
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, (endpoint, limit))
                    row = cur.fetchone()
                conn.commit()
        except DatabaseUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise DatabaseUnavailableError("Database error while checking daily quota.") from exc

        if row is None:
            raise QuotaExceededError(endpoint=endpoint, limit=limit)
        return int(row[0])

    def get_today_usage(self) -> dict[str, int]:
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT endpoint, request_count FROM daily_usage WHERE usage_date = CURRENT_DATE;"
                    )
                    rows = cur.fetchall()
            return {str(ep): int(cnt) for ep, cnt in rows}
        except DatabaseUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise DatabaseUnavailableError("Database error while reading daily usage.") from exc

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
        sql = """
            INSERT INTO predictions (
                engine_id, cycle, predicted_rul, health_status, model_version,
                sensor_readings, top_contributions, latency_ms
            )
            VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s)
            RETURNING id;
        """
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        sql,
                        (
                            engine_id,
                            cycle,
                            predicted_rul,
                            health_status,
                            model_version,
                            json.dumps(sensor_readings),
                            json.dumps(top_contributions),
                            latency_ms,
                        ),
                    )
                    pred_id = int(cur.fetchone()[0])
                conn.commit()
            return pred_id
        except DatabaseUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise DatabaseUnavailableError("Database error while saving prediction.") from exc

    def get_history(
        self,
        engine_id: int | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        where_clause = "WHERE engine_id = %s" if engine_id is not None else ""
        params_count: tuple[Any, ...] = (engine_id,) if engine_id is not None else ()
        params_rows: tuple[Any, ...] = (
            (engine_id, limit, offset) if engine_id is not None else (limit, offset)
        )
        count_sql = f"SELECT COUNT(*) FROM predictions {where_clause};"
        rows_sql = f"""
            SELECT id, engine_id, cycle, predicted_rul, health_status, model_version,
                   top_contributions, created_at
            FROM predictions
            {where_clause}
            ORDER BY created_at DESC, id DESC
            LIMIT %s OFFSET %s;
        """
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(count_sql, params_count)
                    total = int(cur.fetchone()[0])
                    cur.execute(rows_sql, params_rows)
                    rows = cur.fetchall()
            items = [
                {
                    "id": int(r[0]),
                    "engine_id": int(r[1]),
                    "cycle": int(r[2]) if r[2] is not None else None,
                    "predicted_rul": float(r[3]),
                    "health_status": str(r[4]),
                    "model_version": str(r[5]),
                    "top_contributions": r[6] if isinstance(r[6], list) else [],
                    "created_at": r[7],
                }
                for r in rows
            ]
            return items, total
        except DatabaseUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise DatabaseUnavailableError("Database error while fetching prediction history.") from exc

    def upsert_document_chunks(self, chunks: list[dict[str, Any]]) -> int:
        """Insert or update embedded document chunks idempotently."""
        sql = """
            INSERT INTO document_chunks (
                doc_id, source_file, section, chunk_index, content, is_sample, embedding
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s::vector)
            ON CONFLICT (doc_id, chunk_index) DO UPDATE SET
                source_file = EXCLUDED.source_file,
                section = EXCLUDED.section,
                content = EXCLUDED.content,
                is_sample = EXCLUDED.is_sample,
                embedding = EXCLUDED.embedding;
        """
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    for ch in chunks:
                        cur.execute(
                            sql,
                            (
                                ch["doc_id"],
                                ch["source_file"],
                                ch.get("section"),
                                int(ch["chunk_index"]),
                                ch["content"],
                                bool(ch.get("is_sample", True)),
                                ch["embedding"],
                            ),
                        )
                conn.commit()
            return len(chunks)
        except DatabaseUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise DatabaseUnavailableError("Database error while storing document chunks.") from exc

    def search_similar_chunks(
        self,
        query_embedding: list[float],
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        """Retrieve top_k closest chunks ordered by cosine similarity."""
        sql = """
            SELECT doc_id, source_file, section, chunk_index, content, is_sample,
                   1 - (embedding <=> %s::vector) AS similarity
            FROM document_chunks
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
        """
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, (query_embedding, query_embedding, top_k))
                    rows = cur.fetchall()
            return [
                {
                    "doc_id": str(r[0]),
                    "source_file": str(r[1]),
                    "section": str(r[2]) if r[2] is not None else None,
                    "chunk_index": int(r[3]),
                    "content": str(r[4]),
                    "is_sample": bool(r[5]),
                    "similarity": round(float(r[6]), 4),
                }
                for r in rows
            ]
        except DatabaseUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise DatabaseUnavailableError("Database error while searching maintenance documents.") from exc
