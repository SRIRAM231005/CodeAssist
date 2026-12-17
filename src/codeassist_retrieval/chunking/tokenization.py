from __future__ import annotations

import re
from typing import Any


class CodeBertTokenCounter:
    """Exact CodeBERT tokenizer counts when model files are available."""

    def __init__(self, tokenizer: Any = None, model_name: str = "microsoft/codebert-base"):
        self.tokenizer = tokenizer
        self.model_name = model_name
        self._load_attempted = tokenizer is not None

    def load(self) -> bool:
        if self.tokenizer is not None:
            return True
        if self._load_attempted:
            return False
        self._load_attempted = True
        try:
            from transformers import AutoTokenizer
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
            except Exception:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            return True
        except Exception:
            return False

    @property
    def available(self) -> bool:
        return self.tokenizer is not None

    def count(self, text: str) -> int:
        if not self.load():
            raise RuntimeError("CodeBERT tokenizer is unavailable")
        return len(self.tokenizer.encode(text, add_special_tokens=True))


def code_tokens(text: str) -> list[str]:
    """Keep whole identifiers and split camelCase/snake_case components."""
    raw = re.findall(r"[A-Za-z_$][\w$]*|\d+(?:\.\d+)?|==|!=|<=|>=|->|::|[#@]", text)
    out: list[str] = []
    for token in raw:
        spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", token)
        spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", spaced)
        parts = [p for p in re.split(r"[^A-Za-z0-9]+", spaced) if p]
        out.append(token)
        out.extend(p for p in parts if p.casefold() != token.casefold())
    return out
