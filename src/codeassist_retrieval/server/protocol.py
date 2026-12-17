from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_WS_MESSAGE_BYTES = 8 * 1024 * 1024  # permits bounded multi-file workspace-search responses
MAX_FILE_CONTENT_BYTES = 1 * 1024 * 1024  # 1 MiB source file limit
MAX_WORKSPACE_SEARCH_FILES = 5
MAX_WORKSPACE_SEARCH_CANDIDATES = 20
MAX_WORKSPACE_SEARCH_BYTES = 5 * 1024 * 1024


class PipelineStage(StrEnum):
    CHANGE_0_INTAKE = "CHANGE_0_INTAKE"
    CHANGE_3_ERROR_LOG = "CHANGE_3_ERROR_LOG"
    CHANGE_1_PARSING = "CHANGE_1_PARSING"
    CHANGE_1_RETRIEVAL = "CHANGE_1_RETRIEVAL"
    CHANGE_2_STATIC_ANALYSIS = "CHANGE_2_STATIC_ANALYSIS"
    CHANGE_4_LLM_LOOP = "CHANGE_4_LLM_LOOP"
    DEPENDENCY = "DEPENDENCY"
    WORKSPACE_SEARCH = "WORKSPACE_SEARCH"
    TARGETED_CANDIDATE_FETCH = "TARGETED_CANDIDATE_FETCH"


class TargetFileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_path: str = Field(min_length=1)
    content: str
    content_hash: str = Field(min_length=1)
    source: Literal["manual_pick", "active_editor"]
    cursor_line: int | None = Field(default=None, ge=1)
    selected_span: tuple[int, int] | None = None

    @model_validator(mode="after")
    def _verify_content_hash(self) -> TargetFileInput:
        actual = hashlib.sha256(self.content.encode("utf-8")).hexdigest()
        if actual.casefold() != self.content_hash.casefold():
            raise ValueError("target_file.content_hash does not match target_file.content")
        return self


class DiagnosticItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_path: str = Field(min_length=1)
    line: int = Field(ge=1)
    severity: str = Field(min_length=1)
    message: str = Field(min_length=1)
    code: str | None = None


class ErrorContextInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["manual_paste", "terminal_auto", "ide_diagnostics"]
    raw_log: str | None = None
    diagnostics: list[DiagnosticItem] | None = None

    @model_validator(mode="after")
    def _validate_by_source(self) -> ErrorContextInput:
        if self.source == "ide_diagnostics":
            if not self.diagnostics:
                raise ValueError("ide_diagnostics requires non-empty diagnostics")
        else:
            if not self.raw_log or not self.raw_log.strip():
                raise ValueError(f"{self.source} requires non-empty raw_log")
        return self


class LlmConfigInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["gemini"] = "gemini"
    model: str = Field(min_length=1)
    api_key: str = Field(min_length=1)


class StartAnalysisPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_query: str = Field(min_length=1)
    max_depth: int = Field(default=3, ge=0, le=10)
    workspace_id: str = Field(default="default_workspace", min_length=1)
    target_file: TargetFileInput
    error_context: ErrorContextInput | None = None
    error_context_status: str | None = Field(default=None, max_length=500)
    llm_config: LlmConfigInput


class LocalFileResponsePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1)
    file_path: str = Field(min_length=1)
    status: Literal["ok", "unavailable"]
    content: str | None = None
    content_hash: str | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def _verify_content_hash(self) -> LocalFileResponsePayload:
        if self.status == "ok":
            if self.content is None or not self.content_hash:
                raise ValueError("A successful local-file response requires content and content_hash")
            actual = hashlib.sha256(self.content.encode("utf-8")).hexdigest()
            if actual.casefold() != self.content_hash.casefold():
                raise ValueError("local-file content_hash does not match content")
        return self


class WorkspaceSearchCandidatePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_path: str = Field(min_length=1, max_length=1024)
    rank: int = Field(ge=1, le=MAX_WORKSPACE_SEARCH_CANDIDATES)
    score: float = Field(ge=0, le=1_000_000)
    snippets: list[dict[str, Any]] = Field(default_factory=list, max_length=20)
    full_file_available: bool
    content_hash: str | None = Field(default=None, min_length=64, max_length=64)
    reason: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def _validate_path(self) -> WorkspaceSearchCandidatePayload:
        normalized = self.file_path.replace("\\", "/")
        if normalized.startswith("/") or ":" in normalized or any(part in {"", ".", ".."} for part in normalized.split("/")):
            raise ValueError("workspace-search candidate path must be workspace-relative")
        if self.content_hash is not None and any(char not in "0123456789abcdefABCDEF" for char in self.content_hash):
            raise ValueError("workspace-search candidate content_hash must be hexadecimal SHA-256")
        return self


class WorkspaceSearchFilePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_path: str = Field(min_length=1, max_length=1024)
    content: str = Field(max_length=MAX_FILE_CONTENT_BYTES)
    content_hash: str = Field(min_length=64, max_length=64)
    snippets: list[dict[str, Any]] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def _verify_content_hash(self) -> WorkspaceSearchFilePayload:
        normalized = self.file_path.replace("\\", "/")
        if normalized.startswith("/") or ":" in normalized or any(part in {"", ".", ".."} for part in normalized.split("/")):
            raise ValueError("workspace-search file_path must be a normalized workspace-relative path")
        if len(self.content.encode("utf-8")) > MAX_FILE_CONTENT_BYTES:
            raise ValueError("workspace-search file exceeds per-file byte limit")
        actual = hashlib.sha256(self.content.encode("utf-8")).hexdigest()
        if actual.casefold() != self.content_hash.casefold():
            raise ValueError("workspace-search content_hash does not match content")
        return self


class WorkspaceSearchResponsePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    status: Literal["ok", "no_results", "unavailable"]
    candidates: list[WorkspaceSearchCandidatePayload] = Field(default_factory=list, max_length=MAX_WORKSPACE_SEARCH_CANDIDATES)
    files: list[WorkspaceSearchFilePayload] = Field(default_factory=list, max_length=MAX_WORKSPACE_SEARCH_FILES)
    candidate_count: int = Field(default=0, ge=0, le=2000)
    reason: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _validate_status(self) -> WorkspaceSearchResponsePayload:
        if self.status == "ok" and not self.candidates:
            raise ValueError("An ok workspace search requires candidate metadata")
        if self.status != "ok" and (self.files or self.candidates):
            raise ValueError("Only an ok workspace search may include candidates or files")
        candidate_paths = {item.file_path for item in self.candidates}
        if len(candidate_paths) != len(self.candidates):
            raise ValueError("Workspace-search candidates must have unique paths")
        if len({item.rank for item in self.candidates}) != len(self.candidates):
            raise ValueError("Workspace-search candidate ranks must be unique")
        if any(item.file_path not in candidate_paths for item in self.files):
            raise ValueError("Every complete file must correspond to a returned candidate")
        candidate_hashes = {item.file_path: item.content_hash for item in self.candidates}
        if any(candidate_hashes[item.file_path] not in {None, item.content_hash} for item in self.files):
            raise ValueError("Candidate and complete-file content hashes do not match")
        full_paths = {item.file_path for item in self.files}
        if any(item.full_file_available != (item.file_path in full_paths) for item in self.candidates):
            raise ValueError("Candidate full_file_available flags must match the complete-file list")
        if self.status == "ok" and self.candidate_count < len(self.candidates):
            raise ValueError("candidate_count cannot be lower than the returned candidate list")
        total_bytes = sum(len(item.content.encode("utf-8")) for item in self.files)
        if total_bytes > MAX_WORKSPACE_SEARCH_BYTES:
            raise ValueError("Workspace-search response exceeds aggregate content limit")
        return self


class FileSavedPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workspace_id: str = Field(min_length=1)
    file_path: str = Field(min_length=1)
    content_hash: str = Field(min_length=1)


class CancelAnalysisPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(default="Cancelled by user")


class InboundEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal[
        "START_ANALYSIS", "LOCAL_FILE_RESPONSE", "WORKSPACE_SEARCH_RESPONSE", "FILE_SAVED", "CANCEL_ANALYSIS"
    ]
    session_id: str = Field(min_length=1)
    analysis_id: str | None = None
    timestamp: str | None = None
    payload: dict[str, Any]


def make_envelope(
    msg_type: str,
    session_id: str,
    analysis_id: str | None,
    payload: dict[str, Any],
) -> dict[str, Any]:
    return {
        "type": msg_type,
        "session_id": session_id,
        "analysis_id": analysis_id,
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "payload": payload,
    }
