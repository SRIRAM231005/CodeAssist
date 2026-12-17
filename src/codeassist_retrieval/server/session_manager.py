from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from ..orchestration.interfaces import LocalFileResult, WorkspaceSearchResult, normalize_cache_path


@dataclass(slots=True)
class PendingFileRequest:
    request_id: str
    analysis_id: str
    file_path: str
    future: asyncio.Future[LocalFileResult]


@dataclass(slots=True)
class PendingWorkspaceSearchRequest:
    request_id: str
    analysis_id: str
    workspace_id: str
    query: str
    future: asyncio.Future[WorkspaceSearchResult]


@dataclass(slots=True)
class ActiveAnalysis:
    analysis_id: str
    session_id: str
    workspace_id: str
    snapshot_manifest: dict[str, str] = field(default_factory=dict)
    task: asyncio.Task[Any] | None = None
    gemini_client: Any = None
    cancelled: bool = False
    stale: bool = False
    pending_file: PendingFileRequest | None = None
    pending_search: PendingWorkspaceSearchRequest | None = None


class SessionRegistry:
    """Tracks the single active analysis and pending file requests per IDE session."""

    def __init__(self) -> None:
        self._active: dict[str, ActiveAnalysis] = {}

    def get(self, session_id: str) -> ActiveAnalysis | None:
        return self._active.get(session_id)

    def register(self, active: ActiveAnalysis) -> bool:
        existing = self._active.get(active.session_id)
        if existing is not None and existing.task is not None and not existing.task.done():
            return False
        self._active[active.session_id] = active
        return True

    def clear(self, session_id: str, analysis_id: str) -> None:
        current = self._active.get(session_id)
        if current is not None and current.analysis_id == analysis_id:
            if current.gemini_client is not None:
                close_fn = getattr(current.gemini_client, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
                current.gemini_client = None
            self._active.pop(session_id, None)

    def resolve_file_request(
        self,
        session_id: str,
        analysis_id: str | None,
        request_id: str,
        file_path: str,
        result: LocalFileResult,
    ) -> bool:
        current = self._active.get(session_id)
        if current is None or current.cancelled or current.stale:
            return False
        if analysis_id != current.analysis_id:
            return False
        pending = current.pending_file
        if pending is None or pending.request_id != request_id:
            return False
        if normalize_cache_path(file_path) != normalize_cache_path(pending.file_path):
            return False
        if not pending.future.done():
            pending.future.set_result(result)
        return True

    def resolve_workspace_search(
        self,
        session_id: str,
        analysis_id: str | None,
        request_id: str,
        workspace_id: str,
        result: WorkspaceSearchResult,
    ) -> bool:
        current = self._active.get(session_id)
        if current is None or current.cancelled or current.stale or analysis_id != current.analysis_id:
            return False
        pending = current.pending_search
        if (
            pending is None or pending.request_id != request_id or pending.analysis_id != current.analysis_id
            or workspace_id != pending.workspace_id or workspace_id != current.workspace_id
        ):
            return False
        if not pending.future.done():
            pending.future.set_result(result)
        return True
