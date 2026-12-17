from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from ..chunking.models import Chunk, ChunkingResult, RetrievalResult
from ..chunking.tokenization import CodeBertTokenCounter
from ..chunking.treesitter_chunker import TreeSitterChunker
from .embedder import HuggingFaceSpaceEmbedder
from .hybrid_retriever import HybridRetriever


@dataclass(slots=True)
class Change1Result:
    """Connected output passed from Change 1 to downstream analysis stages."""

    chunking: ChunkingResult
    anchors: list[Chunk]
    candidates: list[RetrievalResult]
    retrieval_status: dict[str, str]
    warnings: list[str]


class Change1Pipeline:
    """Wires parsing, anchors, CodeBERT, BM25, and RRF into one call."""

    def __init__(self, chunker: TreeSitterChunker | None = None,
                 embedder: HuggingFaceSpaceEmbedder | None = None,
                 retriever: HybridRetriever | None = None):
        self.token_counter = CodeBertTokenCounter()
        self.chunker = chunker or TreeSitterChunker(tokenizer=self.token_counter)
        counter = getattr(self.chunker, "token_counter", None)
        if counter is None and getattr(self.chunker, "tokenizer", None) is not None:
            counter = CodeBertTokenCounter(tokenizer=self.chunker.tokenizer)
        counter = counter or self.token_counter
        self.embedder = embedder or HuggingFaceSpaceEmbedder(token_counter=counter)
        if getattr(self.embedder, "token_counter", None) is None and hasattr(self.embedder, "token_counter"):
            self.embedder.token_counter = counter
        self.retriever = retriever or HybridRetriever(
            embed_query=self.embedder.embed_query,
            embed_documents=self.embedder.embed_batch,
        )
        self.status_callback: Callable[[str, str], None] | None = None

    def run(self, file_path: str, source_text: str, user_query: str,
            language: str | None = None, focus_line: int | None = None,
            error_terms: Sequence[str] = ()) -> Change1Result:
        if self.status_callback:
            self.status_callback("CHANGE_1_PARSING", f"Parsing {file_path} with Tree-sitter.")
        chunking = self.chunker.chunk(file_path, source_text, language)
        if self.status_callback:
            parse_state = "parsed" if chunking.parser_used else "fallback parsing"
            self.status_callback(
                "CHANGE_1_PARSING",
                f"Finished {parse_state}: {len(chunking.chunks)} chunks for {file_path}.",
            )
            self.status_callback("CHANGE_1_RETRIEVAL", "Ranking chunks with semantic and lexical retrieval.")
        ranked = self.retriever.retrieve(
            user_query, chunking.chunks, focus_line=focus_line, error_terms=error_terms
        )
        if self.status_callback:
            self.status_callback(
                "CHANGE_1_RETRIEVAL",
                f"Selected {len(ranked)} candidate chunks; dense={self.retriever.last_status.get('dense', 'unknown')}, "
                f"BM25={self.retriever.last_status.get('sparse', 'unknown')}.",
            )
        warnings: list[str] = []
        if chunking.warning:
            warnings.append(chunking.warning)
        if not chunking.parser_used and chunking.warning:
            warnings.append("Chunking used its source-order fallback; AST structure is not available for this file.")
        if self.retriever.last_status.get("dense") != "available":
            warnings.append("CodeBERT semantic retrieval is unavailable; used lexical or source-order fallback.")
        if not ranked:
            warnings.append("No retrieval candidates were produced; only available header/import anchors can be passed on.")
        elif all(item.source == "source_fallback" for item in ranked):
            warnings.append("No retrieval method produced a qualifying match; candidates are ordered by source/focus fallback.")
        return Change1Result(
            chunking=chunking,
            anchors=list(self.retriever.anchor_chunks),
            candidates=ranked,
            retrieval_status=dict(self.retriever.last_status),
            warnings=warnings,
        )
