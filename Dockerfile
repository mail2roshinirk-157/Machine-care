# Slim API-only container for Google Cloud Run (no shap, scikit-learn, matplotlib, or streamlit)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Copy only runtime API, RAG, model helper, and versioned model artifact
COPY src/__init__.py ./src/__init__.py
COPY src/api ./src/api
COPY src/rag ./src/rag
COPY src/ml/__init__.py ./src/ml/__init__.py
COPY src/ml/constants.py ./src/ml/constants.py
COPY src/ml/explain.py ./src/ml/explain.py
COPY src/ml/rolling.py ./src/ml/rolling.py
COPY models/v2 ./models/v2

# Run as non-root user
RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8080

CMD ["sh", "-c", "uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT}"]
