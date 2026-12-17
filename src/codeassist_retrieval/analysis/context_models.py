from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from ..chunking.models import Chunk
from .error_models import ParsedErrorContext

MAX_HOPS = 10
MAX_EAGER_DEPENDENCY_CHUNKS = 2
MAX_EAGER_DEPENDENCY_TOKENS = 300
OUTPUT_TOKEN_RESERVE = 2048
PROMPT_INPUT_HEADROOM = 0.10


class DependencyType(StrEnum):
    SAME_FILE = "same_file"
    CROSS_FILE = "cross_file"
    IMPORT_REFERENCE = "import_reference"


@dataclass(slots=True)
class DependencyCandidate:
    symbol: str
    file_path: str | None
    line: int | None
    dependency_type: DependencyType
    reason: str
    fetchable: bool
    ambiguous: bool = False
    source: str = "symbol_reference"


@dataclass(slots=True)
class CodeSegment:
    start_line: int
    end_line: int
    raw_code: str


@dataclass(slots=True)
class StitchedView:
    parent_chunk_id: str
    chunk_ids: list[str]
    signature: str | None
    segments: list[CodeSegment]


@dataclass(slots=True)
class StaticFinding:
    code: str
    message: str
    file_path: str
    line: int
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message,
                "file_path": self.file_path, "line": self.line,
                "evidence": self.evidence}


@dataclass(slots=True)
class Layer0Bundle:
    file_path: str
    user_query: str
    anchors: list[Chunk]
    retrieved_chunks: list[Chunk]
    context_chunks: list[Chunk]
    stitched_views: list[StitchedView]
    eager_dependencies: list[Chunk]
    available_dependencies: list[DependencyCandidate]
    static_findings: list[StaticFinding]
    warnings: list[str]
    error_context: ParsedErrorContext | None = None

    def render_static_notes(self) -> str:
        if not self.static_findings and not self.stitched_views and not self.eager_dependencies and not self.available_dependencies:
            return ""
        lines = ["Static findings and dependency options:"]
        for finding in self.static_findings:
            lines.append(f"- {finding.message} at {finding.file_path}:{finding.line}.")
            if finding.evidence:
                details = "; ".join(f"{key}={value}" for key, value in finding.evidence.items())
                lines.append(f"  Evidence: {details}")
        for view in self.stitched_views:
            lines.append(f"- Stitched siblings {', '.join(view.chunk_ids)} for {view.parent_chunk_id}.")
        for chunk in self.eager_dependencies:
            lines.append(f"- Included same-file dependency {chunk.symbol_name or chunk.chunk_id} "
                         f"at {chunk.file_path}:{chunk.start_line}.")
        if self.available_dependencies:
            lines.append("Available dependencies:")
            for item in self.available_dependencies:
                where = f"{item.file_path}:{item.line}" if item.file_path else "import origin unresolved"
                state = "ambiguous" if item.ambiguous else ("fetchable" if item.fetchable else "reference only")
                lines.append(f"- {item.symbol} ({where}; {item.dependency_type.value}; {state}): {item.reason}")
        return "\n".join(lines)


class ActionValidationError(ValueError):
    pass


@dataclass(slots=True)
class PromptBudgetResult:
    token_count: int | None
    model_input_limit: int
    output_reserve: int
    headroom_tokens: int
    fits: bool
    reason: str | None = None
