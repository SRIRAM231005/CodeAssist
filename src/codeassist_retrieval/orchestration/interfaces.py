from __future__ import annotations

import hashlib
import posixpath
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Protocol, Sequence

from ..chunking.models import Chunk


@dataclass(slots=True)
class ChunkCacheEntry:
    chunk: Chunk
    file_content_hash: str
    embedding: list[float] | None = None
    embedding_model: str = "microsoft/codebert-base"

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk": self.chunk.to_dict(),
            "file_content_hash": self.file_content_hash,
            "embedding": list(self.embedding) if self.embedding is not None else None,
            "embedding_model": self.embedding_model,
        }


def compute_content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()


def normalize_cache_path(file_path: str) -> str:
    cleaned = posixpath.normpath(file_path.replace("\\", "/"))
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


class ChunkStore(Protocol):
    """Interface for session-scoped base chunk storage (in-memory or Redis)."""

    def put_chunks(self, workspace_id: str, session_id: str, file_path: str,
                   file_content_hash: str, entries: Sequence[ChunkCacheEntry]) -> None: ...

    def get_chunks(self, workspace_id: str, session_id: str, chunk_ids: Sequence[str],
                   snapshot_manifest: Mapping[str, str] | None = None) -> dict[str, ChunkCacheEntry]: ...

    def has_chunks(self, workspace_id: str, session_id: str, chunk_ids: Sequence[str],
                   snapshot_manifest: Mapping[str, str] | None = None) -> set[str]: ...

    def get_file_chunks(self, workspace_id: str, session_id: str, file_path: str,
                        file_content_hash: str) -> list[ChunkCacheEntry]: ...

    def evict_file(self, workspace_id: str, session_id: str, file_path: str) -> int: ...


class InMemoryChunkStore:
    """Request/session-local dictionary fallback implementing ChunkStore."""

    def __init__(self) -> None:
        self._buckets: dict[tuple[str, str], dict[str, ChunkCacheEntry]] = {}
        self._file_index: dict[tuple[str, str, str], set[str]] = {}

    def put_chunks(self, workspace_id: str, session_id: str, file_path: str,
                   file_content_hash: str, entries: Sequence[ChunkCacheEntry]) -> None:
        norm_path = normalize_cache_path(file_path)
        bucket = self._buckets.setdefault((workspace_id, session_id), {})
        index_key = (workspace_id, session_id, norm_path)
        old_ids = self._file_index.get(index_key, set())
        new_ids: set[str] = set()
        for entry in entries:
            cid = entry.chunk.chunk_id
            bucket[cid] = entry
            new_ids.add(cid)
        for obsolete_id in old_ids - new_ids:
            existing = bucket.get(obsolete_id)
            if existing is not None and normalize_cache_path(existing.chunk.file_path) == norm_path:
                bucket.pop(obsolete_id, None)
        self._file_index[index_key] = new_ids

    def get_chunks(self, workspace_id: str, session_id: str, chunk_ids: Sequence[str],
                   snapshot_manifest: Mapping[str, str] | None = None) -> dict[str, ChunkCacheEntry]:
        bucket = self._buckets.get((workspace_id, session_id), {})
        out: dict[str, ChunkCacheEntry] = {}
        for cid in chunk_ids:
            entry = bucket.get(cid)
            if entry is None:
                continue
            if snapshot_manifest is not None:
                norm_path = normalize_cache_path(entry.chunk.file_path)
                expected_hash = snapshot_manifest.get(norm_path)
                if expected_hash is not None and entry.file_content_hash != expected_hash:
                    continue
            out[cid] = entry
        return out

    def has_chunks(self, workspace_id: str, session_id: str, chunk_ids: Sequence[str],
                   snapshot_manifest: Mapping[str, str] | None = None) -> set[str]:
        return set(self.get_chunks(workspace_id, session_id, chunk_ids, snapshot_manifest).keys())

    def get_file_chunks(self, workspace_id: str, session_id: str, file_path: str,
                        file_content_hash: str) -> list[ChunkCacheEntry]:
        norm_path = normalize_cache_path(file_path)
        bucket = self._buckets.get((workspace_id, session_id), {})
        cids = self._file_index.get((workspace_id, session_id, norm_path), set())
        result = [
            bucket[cid]
            for cid in cids
            if cid in bucket and bucket[cid].file_content_hash == file_content_hash
        ]
        result.sort(key=lambda e: (e.chunk.start_line, e.chunk.part_index))
        return result

    def evict_file(self, workspace_id: str, session_id: str, file_path: str) -> int:
        norm_path = normalize_cache_path(file_path)
        bucket = self._buckets.get((workspace_id, session_id), {})
        cids = self._file_index.pop((workspace_id, session_id, norm_path), set())
        removed = 0
        for cid in cids:
            if bucket.pop(cid, None) is not None:
                removed += 1
        return removed


@dataclass(slots=True)
class LocalFileResult:
    file_path: str
    status: Literal["ok", "unavailable"]
    content: str | None = None
    content_hash: str | None = None
    reason: str | None = None


class DependencyFileProvider(Protocol):
    """Interface for supplying requested cross-file dependency sources."""

    def get_file(self, analysis_id: str, file_path: str, reason: str) -> LocalFileResult | None: ...


class InMemoryDependencyFileProvider:
    """Test/local provider backed by an in-memory map of normalized paths to source text."""

    def __init__(self, files: Mapping[str, str] | None = None) -> None:
        self._files = {normalize_cache_path(k): v for k, v in (files or {}).items()}

    def get_file(self, analysis_id: str, file_path: str, reason: str) -> LocalFileResult:
        norm = normalize_cache_path(file_path)
        content = self._files.get(norm)
        if content is None:
            return LocalFileResult(norm, "unavailable", reason="File not found in provider.")
        return LocalFileResult(norm, "ok", content=content, content_hash=compute_content_hash(content))


class UnavailableDependencyFileProvider:
    """Default provider when no workspace/WebSocket file provider is attached."""

    def get_file(self, analysis_id: str, file_path: str, reason: str) -> LocalFileResult:
        return LocalFileResult(
            normalize_cache_path(file_path),
            "unavailable",
            reason="No dependency file provider is connected.",
        )


@dataclass(slots=True)
class WorkspaceSearchFile:
    file_path: str
    content: str
    content_hash: str
    snippets: list[dict[str, Any]] | None = None


@dataclass(slots=True)
class WorkspaceSearchCandidate:
    file_path: str
    rank: int
    score: float
    snippets: list[dict[str, Any]]
    full_file_available: bool
    content_hash: str | None = None
    reason: str | None = None


@dataclass(slots=True)
class WorkspaceSearchResult:
    status: Literal["ok", "no_results", "unavailable"]
    files: list[WorkspaceSearchFile]
    reason: str | None = None
    candidate_count: int = 0
    candidates: list[WorkspaceSearchCandidate] | None = None
    workspace_id: str | None = None


class WorkspaceSearchProvider(Protocol):
    """Supplies bounded complete workspace files for a repository search."""

    def search_workspace(
        self,
        analysis_id: str,
        query: str,
        reason: str,
        max_candidate_files: int,
        max_full_files: int,
        max_file_bytes: int,
        max_total_bytes: int,
    ) -> WorkspaceSearchResult | None: ...


class UnavailableWorkspaceSearchProvider:
    def search_workspace(
        self,
        analysis_id: str,
        query: str,
        reason: str,
        max_candidate_files: int,
        max_full_files: int,
        max_file_bytes: int,
        max_total_bytes: int,
    ) -> WorkspaceSearchResult:
        return WorkspaceSearchResult(
            status="unavailable",
            files=[],
            reason="No workspace search provider is connected.",
        )
