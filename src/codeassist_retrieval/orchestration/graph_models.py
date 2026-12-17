from __future__ import annotations

import hashlib
import posixpath
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, TypedDict

from ..analysis.context_models import DependencyCandidate, MAX_HOPS

MAX_CACHE_RECALLS = 2
MAX_REPO_SEARCHES = 2
MAX_ACTIVE_LEADS = 5
MAX_TARGETED_CANDIDATE_FETCHES = 3
MAX_OFFERED_SEARCH_CANDIDATES = 10


def compute_effective_max_depth(user_max_depth: int) -> int:
    return min(max(int(user_max_depth), 0), MAX_HOPS)


def compute_max_total_turns(effective_max_depth: int) -> int:
    if effective_max_depth <= 0:
        return 1
    return min(effective_max_depth + 4, 14)


def canonical_dependency_key(file_path: str, symbol: str, line: int | None) -> tuple[str, str, int | None]:
    return (file_path, symbol, line)


def normalize_candidate_path(file_path: str | None) -> str:
    return posixpath.normpath((file_path or "").replace("\\", "/"))


class NodeDirection(StrEnum):
    INITIAL = "initial"
    CALLEE = "callee"
    CALLER_FRAME = "caller_frame"
    RECALL = "recall"


@dataclass(slots=True)
class GraphNode:
    node_id: str
    parent_node_id: str | None
    requested_from_node_id: str | None
    depth: int
    direction: NodeDirection
    chunk_ids: list[str]
    step_summary: str
    action_taken: dict[str, Any]
    ledger_lead_ids_added: list[str] | None = None
    ledger_lead_ids_updated: list[str] | None = None
    ledger_lead_ids_closed: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "parent_node_id": self.parent_node_id,
            "requested_from_node_id": self.requested_from_node_id,
            "depth": self.depth,
            "direction": self.direction.value,
            "chunk_ids": list(self.chunk_ids),
            "step_summary": self.step_summary,
            "action_taken": dict(self.action_taken),
            "ledger_lead_ids_added": list(self.ledger_lead_ids_added or []),
            "ledger_lead_ids_updated": list(self.ledger_lead_ids_updated or []),
            "ledger_lead_ids_closed": list(self.ledger_lead_ids_closed or []),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GraphNode:
        return cls(
            node_id=str(data["node_id"]),
            parent_node_id=data.get("parent_node_id"),
            requested_from_node_id=data.get("requested_from_node_id"),
            depth=int(data["depth"]),
            direction=NodeDirection(data["direction"]),
            chunk_ids=list(data.get("chunk_ids", [])),
            step_summary=str(data["step_summary"]),
            action_taken=dict(data.get("action_taken", {})),
            ledger_lead_ids_added=list(data.get("ledger_lead_ids_added", [])),
            ledger_lead_ids_updated=list(data.get("ledger_lead_ids_updated", [])),
            ledger_lead_ids_closed=list(data.get("ledger_lead_ids_closed", [])),
        )


@dataclass(slots=True)
class CandidateRecord:
    candidate: DependencyCandidate
    introduced_by_node_id: str
    introduced_depth: int

    @property
    def candidate_id(self) -> str:
        key = canonical_dependency_key(
            normalize_candidate_path(self.candidate.file_path),
            self.candidate.symbol,
            self.candidate.line,
        )
        digest = hashlib.sha256(repr(key).encode("utf-8")).hexdigest()[:12]
        return f"dep_{digest}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "symbol": self.candidate.symbol,
            "file_path": self.candidate.file_path,
            "line": self.candidate.line,
            "dependency_type": self.candidate.dependency_type.value,
            "reason": self.candidate.reason,
            "fetchable": self.candidate.fetchable,
            "ambiguous": self.candidate.ambiguous,
            "source": self.candidate.source,
            "introduced_by_node_id": self.introduced_by_node_id,
            "introduced_depth": self.introduced_depth,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidateRecord:
        from ..analysis.context_models import DependencyType
        candidate = DependencyCandidate(
            symbol=str(data["symbol"]),
            file_path=data.get("file_path"),
            line=data.get("line"),
            dependency_type=DependencyType(data["dependency_type"]),
            reason=str(data["reason"]),
            fetchable=bool(data["fetchable"]),
            ambiguous=bool(data.get("ambiguous", False)),
            source=str(data.get("source", "symbol_reference")),
        )
        return cls(
            candidate=candidate,
            introduced_by_node_id=str(data["introduced_by_node_id"]),
            introduced_depth=int(data["introduced_depth"]),
        )


class InvestigationState(TypedDict):
    """Lightweight LangGraph state: no raw_code, full static logs, or API keys."""

    session_id: str
    analysis_id: str
    workspace_id: str
    user_query: str
    target_file_path: str
    exploration_graph: list[dict[str, Any]]
    overall_summary: str
    active_ledger: list[dict[str, Any]]
    ledger_history: list[dict[str, Any]]
    next_lead_number: int
    active_chunk_ids: list[str]
    anchor_chunk_ids: list[str]
    target_anchor_chunk_ids: list[str]
    chunk_origin_node: dict[str, str]
    chunk_origin_depth: dict[str, int]
    candidate_registry: dict[str, dict[str, Any]]
    visited_dependencies: list[list[Any]]
    recallable_chunk_ids: list[str]
    recalled_chunk_ids: list[str]
    recall_count: int
    search_history: list[dict[str, Any]]
    search_candidate_registry: dict[str, dict[str, Any]]
    offered_search_candidate_ids: list[str]
    targeted_fetch_count: int
    repo_search_count: int
    stopping_guard_retry_used: bool
    turn_count: int
    llm_call_count: int
    hops_used: int
    effective_max_depth: int
    max_total_turns: int
    current_depth: int
    current_parent_node_id: str | None
    current_requested_from_node_id: str | None
    current_direction: str
    active_static_notes: str
    snapshot_manifest: dict[str, str]
    llm_config: dict[str, str]
    error_anchor: dict[str, Any] | None
    pending_action: dict[str, Any] | None
    validation_error: str | None
    rejected_drafts: list[dict[str, Any]]
    retry_used: bool
    terminal_result: dict[str, Any] | None
    warnings: list[str]
