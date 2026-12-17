from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ChunkType(StrEnum):
    HEADER = "header"
    IMPORTS = "imports"
    TYPES_CONST = "types_const"
    FUNCTION = "function"
    CLASS = "class"
    EXPORT = "export"
    LINE = "line"


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    parent_chunk_id: str
    part_index: int
    total_parts: int
    chunk_type: ChunkType
    symbol_name: str | None
    enclosing_scope: str | None
    signature: str | None
    file_path: str
    language: str
    start_line: int
    end_line: int
    raw_code: str
    bm25_tokens: list[str]
    ast_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {"chunk_id": self.chunk_id, "parent_chunk_id": self.parent_chunk_id,
                "part_index": self.part_index, "total_parts": self.total_parts,
                "chunk_type": self.chunk_type.value, "symbol_name": self.symbol_name,
                "enclosing_scope": self.enclosing_scope, "signature": self.signature,
                "file_path": self.file_path, "language": self.language,
                "start_line": self.start_line, "end_line": self.end_line,
                "raw_code": self.raw_code, "bm25_tokens": self.bm25_tokens,
                "ast_hash": self.ast_hash}


@dataclass(slots=True)
class SymbolDefinition:
    symbol_name: str
    file_path: str
    line: int
    chunk_id: str
    parent_chunk_id: str
    chunk_type: ChunkType
    enclosing_scope: str | None = None


@dataclass(slots=True)
class ChunkingResult:
    language: str
    chunks: list[Chunk]
    parser_used: bool
    warning: str | None = None
    symbols: list[SymbolDefinition] = field(default_factory=list)


@dataclass(slots=True)
class RetrievalResult:
    chunk: Chunk
    score: float | None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    source: str = "rrf"
