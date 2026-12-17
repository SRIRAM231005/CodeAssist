from __future__ import annotations

import json
import re
from typing import Any

from ..analysis.context_models import OUTPUT_TOKEN_RESERVE


class GeminiAuthError(RuntimeError):
    """Raised on 401/403 authentication failures without exposing the API key."""


class GeminiSchemaComplexityError(RuntimeError):
    """The provider rejected a structured-output schema before generation."""

    schema_complexity_rejected = True
    provider_call_count = 1


class GeminiClientAdapter:
    """Dedicated per-analysis Gemini client (BYOK, no global API-key state)."""

    def __init__(self, api_key: str, model: str) -> None:
        if not api_key or not api_key.strip():
            raise GeminiAuthError("Gemini API key is missing or empty.")
        self.model = model
        self._api_key = api_key.strip()
        from google import genai
        # BYOK uses the Gemini Developer API's global generativelanguage endpoint.
        # Region-specific processing requires a separately configured Vertex AI
        # client/project/location; do not imply residency from this API-key path.
        self._client = genai.Client(api_key=self._api_key)

    @staticmethod
    def _is_auth_error(exc: Exception) -> bool:
        status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        if status in {401, 403}:
            return True
        text = str(exc).casefold()
        return any(tok in text for tok in ("401", "403", "api_key_invalid", "permission_denied", "unauthenticated"))

    def _safe_exception_detail(self, exc: Exception) -> str:
        """Return actionable provider diagnostics without logging credentials or headers."""
        # Google APIError exposes a structured message/code/status. Prefer those to
        # str(exc), which can include a serialized response body and request data.
        if type(exc).__module__.startswith("google.genai"):
            pieces = []
            code = getattr(exc, "code", None)
            status = getattr(exc, "status", None)
            message = getattr(exc, "message", None)
            if code is not None:
                pieces.append(f"HTTP {code}")
            if status:
                pieces.append(str(status))
            if message:
                pieces.append(str(message))
            detail = ": ".join(pieces) or type(exc).__name__
        else:
            detail = str(exc) or type(exc).__name__

        if self._api_key:
            detail = detail.replace(self._api_key, "[REDACTED]")
        detail = re.sub(
            r"(?i)(x-goog-api-key|api[_-]?key|authorization|bearer)\s*[:= ]\s*['\"]?[^\s,;'\"]+",
            r"\1=[REDACTED]",
            detail,
        )
        detail = " ".join(detail.split())
        return detail[:600] or "No provider detail was returned."

    @staticmethod
    def _json_object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Gemini JSON response contains duplicate key '{key}'")
            result[key] = value
        return result

    def count_tokens(self, text: str) -> int:
        try:
            res = self._client.models.count_tokens(model=self.model, contents=text)
            total_tokens = getattr(res, "total_tokens", None)
            if total_tokens is None:
                raise ValueError("CountTokensResponse did not contain total_tokens")
            return int(total_tokens)
        except Exception as exc:
            if self._is_auth_error(exc):
                raise GeminiAuthError("Gemini authentication failed (401/403); please check your API key.") from None
            detail = self._safe_exception_detail(exc)
            raise RuntimeError(
                f"Gemini countTokens failed for model '{self.model}' ({type(exc).__name__}): {detail}"
            ) from None

    def get_input_token_limit(self) -> int:
        """Read the selected model's current input limit from Gemini metadata."""
        try:
            model_info = self._client.models.get(model=self.model)
            limit = int(getattr(model_info, "input_token_limit", 0) or 0)
            if limit <= 0:
                raise ValueError("Gemini did not return an input token limit")
            return limit
        except Exception as exc:
            if self._is_auth_error(exc):
                raise GeminiAuthError("Gemini authentication failed (401/403); please check your API key.") from None
            detail = self._safe_exception_detail(exc)
            raise RuntimeError(
                f"Gemini model metadata lookup failed for '{self.model}' ({type(exc).__name__}): {detail}"
            ) from None

    @staticmethod
    def _is_schema_complexity_error(exc: Exception) -> bool:
        status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        status = str(getattr(exc, "status", "")).casefold()
        message = str(getattr(exc, "message", "") or exc).casefold()
        return (
            status_code == 400
            and status == "invalid_argument"
            and "schema" in message
            and "too many states" in message
        )

    def generate_action(self, prompt: str, schema: dict[str, Any] | None) -> dict[str, Any]:
        request_sent = False
        try:
            from google.genai import types
            config_options: dict[str, Any] = {
                "response_mime_type": "application/json",
                "temperature": 0.1,
                "max_output_tokens": OUTPUT_TOKEN_RESERVE,
            }
            if schema is not None:
                config_options["response_json_schema"] = schema
            config = types.GenerateContentConfig(**config_options)
            request_sent = True
            response = self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
            raw_text = (getattr(response, "text", None) or "").strip()
            parsed = json.loads(raw_text, object_pairs_hook=self._json_object_without_duplicate_keys)
            if not isinstance(parsed, dict):
                raise ValueError("Gemini response must be a JSON object")
            return parsed
        except Exception as exc:
            if self._is_auth_error(exc):
                error = GeminiAuthError("Gemini authentication failed (401/403); please check your API key.")
                error.provider_call_count = int(request_sent)
                raise error from None
            if schema is not None and self._is_schema_complexity_error(exc):
                detail = self._safe_exception_detail(exc)
                raise GeminiSchemaComplexityError(
                    f"Gemini rejected the response schema for model '{self.model}': {detail}"
                ) from None
            detail = self._safe_exception_detail(exc)
            error = RuntimeError(
                f"Gemini generation failed for model '{self.model}' ({type(exc).__name__}): {detail}"
            )
            error.provider_call_count = int(request_sent)
            raise error from None

    def close(self) -> None:
        self._api_key = ""
        close_fn = getattr(self._client, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass
        self._client = None
