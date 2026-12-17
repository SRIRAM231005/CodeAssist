from __future__ import annotations

import os
from typing import Sequence

import httpx

from dotenv import load_dotenv

load_dotenv()


class HuggingFaceSpaceEmbedder:
    """Client for the existing single-text Hugging Face embedding Space API."""

    def __init__(self, endpoint: str | None = None, token: str | None = None,
                 timeout: float = 120, single_key: str = "text",
                 token_counter=None, max_tokens: int = 512):
        self.endpoint = (endpoint or os.getenv("HF_EMBEDDING_API") or
                         os.getenv("CODEBERT_EMBEDDING_URL", "")).rstrip("/")
        self.token = token or os.getenv("HF_TOKEN")
        self.timeout = timeout
        self.single_key = single_key
        self.token_counter = token_counter
        self.max_tokens = max_tokens

    def _check_length(self, text: str) -> None:
        if self.token_counter is None:
            raise RuntimeError("Cannot verify CodeBERT input length because its tokenizer is unavailable")
        loader = getattr(self.token_counter, "load", None)
        if callable(loader) and not loader():
            raise RuntimeError("Cannot verify CodeBERT input length because its tokenizer is unavailable")
        if self.token_counter.count(text) > self.max_tokens:
            raise ValueError(f"Embedding text exceeds CodeBERT's {self.max_tokens}-token input limit")

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def _post(self, payload: dict):
        if not self.endpoint:
            raise RuntimeError("HF_EMBEDDING_API is not configured")
        response = httpx.post(self.endpoint, json=payload, headers=self._headers(), timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    @staticmethod
    def _vector(value) -> list[float]:
        if isinstance(value, dict):
            value = value.get("embedding")
        if not isinstance(value, list) or not value or not all(isinstance(x, (int, float)) for x in value):
            raise ValueError("Embedding response must contain a numeric vector")
        return [float(x) for x in value]

    def embed(self, text: str) -> list[float]:
        self._check_length(text)
        return self._vector(self._post({self.single_key: text}))

    def embed_query(self, query: str) -> list[float]:
        return self.embed(query)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        # The deployed Space accepts one {"text": ...} item per call. Do not
        # assume an undocumented server-side batch endpoint.
        return [self.embed(text) for text in texts]
