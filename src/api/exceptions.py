"""Domain exceptions mapped cleanly to friendly HTTP error responses."""

from __future__ import annotations


class DatabaseUnavailableError(RuntimeError):
    """Raised when Postgres cannot be reached or times out."""


class QuotaExceededError(RuntimeError):
    """Raised when the global daily limit stored in Postgres is reached."""

    def __init__(self, endpoint: str, limit: int) -> None:
        self.endpoint = endpoint
        self.limit = limit
        super().__init__(
            f"Daily free-tier limit reached for {endpoint} ({limit} requests/day). "
            "Please try again tomorrow (UTC)."
        )


class GeminiRateLimitError(RuntimeError):
    """Raised when Gemini API responds with 429 / quota exhausted."""


class GeminiUnavailableError(RuntimeError):
    """Raised when Gemini API key is missing, times out, or fails upstream."""


class ModelNotLoadedError(RuntimeError):
    """Raised when model artifacts fail to load at startup."""
