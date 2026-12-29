-- MachineCare repeatable Postgres + pgvector schema (Neon compatible)
-- Safe to run multiple times (idempotent).

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS predictions (
    id                BIGSERIAL PRIMARY KEY,
    engine_id         INTEGER NOT NULL CHECK (engine_id >= 1),
    cycle             INTEGER CHECK (cycle IS NULL OR cycle >= 1),
    predicted_rul     DOUBLE PRECISION NOT NULL,
    health_status     TEXT NOT NULL CHECK (health_status IN ('healthy', 'warning', 'critical')),
    model_version     TEXT NOT NULL,
    sensor_readings   JSONB NOT NULL,
    top_contributions JSONB NOT NULL,
    latency_ms        DOUBLE PRECISION,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_predictions_engine_created
    ON predictions (engine_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_predictions_created
    ON predictions (created_at DESC);

-- Vector dimension 768 matches gemini-embedding-001 with output_dimensionality=768.
CREATE TABLE IF NOT EXISTS document_chunks (
    id           BIGSERIAL PRIMARY KEY,
    doc_id       TEXT NOT NULL,
    source_file  TEXT NOT NULL,
    section      TEXT,
    chunk_index  INTEGER NOT NULL,
    content      TEXT NOT NULL,
    is_sample    BOOLEAN NOT NULL DEFAULT TRUE,
    embedding    vector(768) NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (doc_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
    ON document_chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS daily_usage (
    usage_date     DATE NOT NULL,
    endpoint       TEXT NOT NULL,
    request_count  INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (usage_date, endpoint)
);
