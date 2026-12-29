"""Thin Google Gemini client using the official `google-genai` SDK.

Models (configurable via environment variables):
- Embedding: gemini-embedding-001 (output_dimensionality=768, free tier)
- Chat/RAG:  gemini-3.5-flash-lite (free tier; no temperature/top_p/top_k/thinking_budget)
"""

from __future__ import annotations

from src.api.config import Settings
from src.api.exceptions import GeminiRateLimitError, GeminiUnavailableError


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "429" in msg
        or "resource_exhausted" in msg
        or "quota" in msg
        or "rate limit" in msg
    )


class GeminiClient:
    """Wrapper around google.genai.Client with strict timeouts and safe errors."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client = None

    def _get_client(self):
        if not self.settings.gemini_api_key.strip():
            raise GeminiUnavailableError(
                "Gemini API key is not configured on the server."
            )
        if self._client is None:
            from google import genai
            from google.genai import types

            timeout_ms = int(self.settings.gemini_timeout_sec * 1000)
            self._client = genai.Client(
                api_key=self.settings.gemini_api_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
        return self._client

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized-length embeddings using gemini-embedding-001."""
        if not texts:
            return []
        try:
            from google.genai import types

            client = self._get_client()
            resp = client.models.embed_content(
                model=self.settings.gemini_embed_model,
                contents=texts,
                config=types.EmbedContentConfig(
                    output_dimensionality=self.settings.embedding_dim
                ),
            )
            return [list(emb.values) for emb in resp.embeddings]
        except GeminiUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001
            if _is_rate_limit_error(exc):
                raise GeminiRateLimitError(
                    "Gemini free-tier rate limit reached. Please wait a minute and retry."
                ) from exc
            raise GeminiUnavailableError(
                "Gemini embedding service is temporarily unavailable."
            ) from exc

    def generate_grounded_answer(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a grounded RAG answer using Gemini (configurable model).

        Note for gemini-3.5-flash-lite:
        - `temperature`, `top_p`, `top_k`, and `thinking_budget` are unsupported/deprecated.
        - Behavior is steered via `system_instruction` and `thinking_level`.
        """
        try:
            from google.genai import types

            client = self._get_client()
            level_name = self.settings.gemini_thinking_level.upper()
            thinking_level = getattr(types.ThinkingLevel, level_name, types.ThinkingLevel.MINIMAL)

            config_kwargs: dict = {
                "system_instruction": system_prompt,
                "max_output_tokens": 350,
            }
            if "3.5" in self.settings.gemini_chat_model or "3." in self.settings.gemini_chat_model:
                config_kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_level=thinking_level
                )

            resp = client.models.generate_content(
                model=self.settings.gemini_chat_model,
                contents=user_prompt,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            text = (resp.text or "").strip()
            return text if text else "not found"
        except GeminiUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001
            if _is_rate_limit_error(exc):
                raise GeminiRateLimitError(
                    "Gemini free-tier rate limit reached. Please wait a minute and retry."
                ) from exc
            raise GeminiUnavailableError(
                "Gemini generation service is temporarily unavailable."
            ) from exc
