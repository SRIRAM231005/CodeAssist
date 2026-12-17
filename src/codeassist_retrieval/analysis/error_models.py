from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

MAX_ERROR_LOG_TOKENS = 250


class PathStatus(StrEnum):
    TARGET_FILE = "target_file"
    CROSS_FILE_CANDIDATE = "cross_file_candidate"
    EXTERNAL_CANDIDATE = "external_candidate"
    UNRESOLVED = "unresolved"


@dataclass(slots=True)
class ErrorFrame:
    file_path: str
    line: int | None
    symbol: str | None
    path_status: PathStatus

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": self.file_path,
            "line": self.line,
            "symbol": self.symbol,
            "path_status": self.path_status.value,
        }


@dataclass(slots=True)
class ParsedErrorContext:
    error_type: str | None
    error_message: str | None
    bm25_error_terms: list[str]
    frames: list[ErrorFrame]
    cleaned_log_snippet: str
    warnings: list[str] = field(default_factory=list)
    source: str = "manual_paste"

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_type": self.error_type,
            "error_message": self.error_message,
            "bm25_error_terms": list(self.bm25_error_terms),
            "frames": [frame.to_dict() for frame in self.frames],
            "cleaned_log_snippet": self.cleaned_log_snippet,
            "warnings": list(self.warnings),
            "source": self.source,
        }
