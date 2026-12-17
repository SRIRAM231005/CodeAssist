from __future__ import annotations

import json
import logging
import hashlib
import math
from difflib import SequenceMatcher
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from ..analysis.context_builder import (
    Change2Pipeline,
    _build_stitched_view,
    _format_chunk,
    check_full_prompt_budget,
)
from ..analysis.context_models import DependencyType, MAX_HOPS
from ..analysis.error_log import parse_error_log, render_error_context
from ..analysis.error_models import ParsedErrorContext, PathStatus
from ..chunking.models import Chunk, ChunkType
from ..retrieval.pipeline import Change1Pipeline, Change1Result
from .actions import change4_action_schema, normalize_change7_envelope, validate_change4_action
from .graph_models import (
    CandidateRecord,
    GraphNode,
    InvestigationState,
    MAX_ACTIVE_LEADS,
    MAX_CACHE_RECALLS,
    MAX_REPO_SEARCHES,
    MAX_OFFERED_SEARCH_CANDIDATES,
    MAX_TARGETED_CANDIDATE_FETCHES,
    NodeDirection,
    canonical_dependency_key,
    compute_effective_max_depth,
    compute_max_total_turns,
)
from .interfaces import (
    ChunkCacheEntry,
    ChunkStore,
    DependencyFileProvider,
    InMemoryChunkStore,
    LocalFileResult,
    UnavailableDependencyFileProvider,
    UnavailableWorkspaceSearchProvider,
    WorkspaceSearchCandidate,
    WorkspaceSearchFile,
    WorkspaceSearchProvider,
    WorkspaceSearchResult,
    compute_content_hash,
    normalize_cache_path,
)

LLMCaller = Callable[[str, dict[str, Any] | None], Mapping[str, Any]]
GraphEventCallback = Callable[[GraphNode], None]
StatusEventCallback = Callable[[str, str], None]
logger = logging.getLogger(__name__)


def _offered_search_candidates(state: InvestigationState) -> list[dict[str, Any]]:
    if int(state.get("max_total_turns", 0)) - int(state.get("llm_call_count", 0)) < 3:
        return []
    if int(state.get("targeted_fetch_count", 0)) >= MAX_TARGETED_CANDIDATE_FETCHES:
        return []
    open_leads = {
        str(lead.get("lead_id")) for lead in state.get("active_ledger", [])
        if lead.get("status") == "open"
    }
    offered = []
    for candidate_id, record in state.get("search_candidate_registry", {}).items():
        if record.get("status") != "not_supplied":
            continue
        if not (set(record.get("lead_ids", [])) & open_leads):
            continue
        if int(record.get("introduced_depth", 0)) + 1 > int(state.get("effective_max_depth", 0)):
            continue
        if record.get("workspace_id") != state.get("workspace_id") or record.get("analysis_id") != state.get("analysis_id"):
            continue
        offered.append({"candidate_id": candidate_id, **record})
        if len(offered) >= MAX_OFFERED_SEARCH_CANDIDATES:
            break
    return offered


def _unique_evidence_refs(refs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for ref in refs:
        item = dict(ref)
        unique[json.dumps(item, sort_keys=True, separators=(",", ":"))] = item
    return list(unique.values())


class PromptBudgetExceeded(RuntimeError):
    def __init__(self, message: str, limit_reached: str = "TOKEN_BUDGET") -> None:
        super().__init__(message)
        self.limit_reached = limit_reached


class _ProviderCallFailure(RuntimeError):
    def __init__(self, message: str, provider_calls_made: int, budget_exhausted: bool = False) -> None:
        super().__init__(message)
        self.provider_calls_made = max(0, provider_calls_made)
        self.budget_exhausted = budget_exhausted


class PrematureIncompleteError(ValueError):
    pass


@dataclass(slots=True)
class AnalysisRunResult:
    analysis_id: str
    terminal_action: dict[str, Any]
    exploration_graph: list[GraphNode]
    warnings: list[str]
    interrupted: bool = False
    interrupt_payload: dict[str, Any] | None = None
    overall_summary: str = ""
    active_ledger: list[dict[str, Any]] | None = None
    rejected_drafts: list[dict[str, Any]] | None = None


def _canon_key_str(file_path: str, symbol: str, line: int | None) -> str:
    return f"{file_path}::{symbol}::{line if line is not None else 'null'}"


def _rejected_report_draft(
    response: Mapping[str, Any] | None, validation_error: str, attempt: str,
) -> dict[str, Any] | None:
    """Retain a bounded, unverified record of any Gemini action rejected by validation."""
    if not isinstance(response, Mapping):
        return None

    def bounded(value: Any, budget: list[int], depth: int = 0) -> Any:
        if budget[0] <= 0:
            return "[truncated]"
        if value is None or isinstance(value, bool):
            budget[0] -= 8
            return value
        if isinstance(value, int):
            budget[0] -= 24
            return value if value.bit_length() <= 63 else f"[large integer: {value.bit_length()} bits]"
        if isinstance(value, float):
            budget[0] -= 16
            return value if math.isfinite(value) else str(value)
        if isinstance(value, str):
            limit = max(0, min(600, budget[0] - 16))
            result = value[:limit]
            budget[0] -= len(result)
            return result + ("…[truncated]" if len(result) < len(value) else "")
        if depth >= 4:
            return "[nested value truncated]"
        if isinstance(value, Mapping):
            result: dict[str, Any] = {}
            pairs = []
            if "operation" in value:
                pairs.append(("operation", value["operation"]))
            for key, nested in value.items():
                if key == "operation":
                    continue
                if len(pairs) >= 16:
                    break
                pairs.append((key, nested))
            count = 0
            for key, nested in pairs:
                if budget[0] <= 0:
                    result["_truncated_fields"] = max(1, len(value) - count)
                    break
                safe_key = str(key)[:100]
                budget[0] -= len(safe_key)
                result[safe_key] = bounded(nested, budget, depth + 1)
                count += 1
            if len(value) > count and count >= 16:
                result["_truncated_fields"] = len(value) - count
            return result
        if isinstance(value, (list, tuple)):
            result = []
            for nested in value[:8]:
                if budget[0] <= 0:
                    result.append("[truncated]")
                    break
                result.append(bounded(nested, budget, depth + 1))
            if len(value) > 8:
                result.append(f"[+{len(value) - 8} items truncated]")
            return result
        return bounded(f"[unsupported {type(value).__name__}]", budget, depth + 1)

    raw_action = response.get("action", "[missing action]")
    action = raw_action[:100] if isinstance(raw_action, str) else f"[invalid action: {type(raw_action).__name__}]"
    raw_payload = response.get("payload")
    if not isinstance(raw_payload, Mapping):
        raw_payload = {key: value for key, value in response.items() if key not in {"action", "step_summary", "payload"}}

    budget = [18_000]
    payload_without_ledger: dict[str, Any] = {}
    for index, (key, value) in enumerate(raw_payload.items()):
        if index >= 32 or budget[0] <= 0:
            break
        if key != "ledger_updates":
            payload_without_ledger[str(key)[:100]] = bounded(value, budget)
    draft: dict[str, Any] = {
        "action": action,
        "step_summary": str(response.get("step_summary", ""))[:600],
        "validation_error": " ".join(str(validation_error).split())[:1000],
        "attempt": attempt[:40],
        "attempted_payload": payload_without_ledger,
    }
    if "ledger_updates" in raw_payload:
        raw_updates = raw_payload["ledger_updates"]
        draft["ledger_updates"] = bounded(raw_updates[:8], budget) if isinstance(raw_updates, (list, tuple)) else bounded(raw_updates, budget)
        if isinstance(raw_updates, (list, tuple)) and len(raw_updates) > 8:
            draft["ledger_updates_truncated_count"] = len(raw_updates) - 8
    for field in ("summary", "details", "file_path", "line", "scope_examined", "evidence_refs", "resolved_lead_ids"):
        if field in payload_without_ledger:
            draft[field] = payload_without_ledger[field]
    return draft


def _allowed_flags(state: InvestigationState) -> tuple[bool, bool, bool]:
    effective_max = state["effective_max_depth"]
    turns_used = state.get("llm_call_count", state["turn_count"])
    max_turns = state["max_total_turns"]
    is_final_turn = (turns_used + 1) >= max_turns
    if effective_max <= 0 or is_final_turn:
        return False, False, False
    visited = {tuple(item) for item in state["visited_dependencies"]}
    has_fetchable = False
    if state["hops_used"] < MAX_HOPS:
        for raw_rec in state["candidate_registry"].values():
            rec = CandidateRecord.from_dict(raw_rec)
            cand = rec.candidate
            if not cand.fetchable or cand.ambiguous or not cand.file_path:
                continue
            canon = canonical_dependency_key(normalize_cache_path(cand.file_path), cand.symbol, cand.line)
            if canon in visited:
                continue
            if rec.introduced_depth + 1 <= effective_max:
                has_fetchable = True
                break
    active_set = set(state["active_chunk_ids"])
    recalled_set = set(state["recalled_chunk_ids"])
    has_recallable = (
        state["recall_count"] < MAX_CACHE_RECALLS
        and any(cid not in active_set and cid not in recalled_set for cid in state["recallable_chunk_ids"])
    )
    has_search = state["repo_search_count"] < MAX_REPO_SEARCHES
    return has_fetchable, has_recallable, has_search and effective_max > 0 and state["current_depth"] < effective_max and not is_final_turn


def _render_chunks_from_store(chunk_ids: Sequence[str], store: ChunkStore,
                              workspace_id: str, session_id: str,
                              snapshot_manifest: Mapping[str, str]) -> str:
    entries = store.get_chunks(workspace_id, session_id, chunk_ids, snapshot_manifest)
    ordered_chunks: list[Chunk] = [entries[cid].chunk for cid in chunk_ids if cid in entries]
    if not ordered_chunks:
        return "(no active source chunks resolved in store)"

    by_parent: dict[str, list[Chunk]] = {}
    for chunk in ordered_chunks:
        if chunk.total_parts > 1:
            by_parent.setdefault(chunk.parent_chunk_id, []).append(chunk)

    rendered_parts: list[str] = []
    seen_parents: set[str] = set()
    for chunk in ordered_chunks:
        if chunk.total_parts > 1 and len(by_parent.get(chunk.parent_chunk_id, [])) > 1:
            if chunk.parent_chunk_id in seen_parents:
                continue
            seen_parents.add(chunk.parent_chunk_id)
            group = sorted(by_parent[chunk.parent_chunk_id], key=lambda c: (c.start_line, c.part_index))
            # Reconstruct stitched view from base chunks without duplicating overlap lines.
            lines_by_num: dict[int, str] = {}
            for part in group:
                for offset, line_text in enumerate(part.raw_code.splitlines()):
                    lines_by_num.setdefault(part.start_line + offset, line_text)
            if lines_by_num:
                min_line, max_line = min(lines_by_num), max(lines_by_num)
                full_lines = [lines_by_num.get(ln, "") + "\n" for ln in range(1, max_line + 1)]
                view = _build_stitched_view(chunk.parent_chunk_id, group, full_lines)
                body = []
                if view.signature:
                    body.append("Signature: " + view.signature)
                for seg in view.segments:
                    numbered = "\n".join(
                        f"L{seg.start_line + off}: {ln}"
                        for off, ln in enumerate(seg.raw_code.splitlines())
                    )
                    body.append(f"[{chunk.file_path}:{seg.start_line}-{seg.end_line}]\n{numbered}")
                rendered_parts.append(
                    f"[chunk_ids={','.join(item.chunk_id for item in group)}]\n" + "\n".join(body)
                )
            continue
        rendered_parts.append(f"[chunk_id={chunk.chunk_id}]\n{_format_chunk(chunk)}")
    return "\n\n".join(rendered_parts)


def assemble_turn_prompt(
    state: InvestigationState,
    store: ChunkStore,
    allow_fetch: bool,
    allow_recall: bool,
    count_gemini_tokens: Callable[[str], int] | None = None,
    model_input_limit: int | None = None,
    output_schema: Mapping[str, Any] | None = None,
    allow_search: bool = False,
) -> str:
    """Assemble the bounded investigation instructions, evidence, ledger, and actions."""
    sections: list[str] = [
        "### Investigation Instructions\n"
        "Investigate the reported behavior using only supplied code and evidence. Treat errors, stack frames, tests, "
        "queries, and static findings as leads, not proof of the implementation cause. At each step identify what "
        "is established and what question remains; update important leads when evidence changes. Inspect active code "
        "first. If needed code is recallable, use RECALL_CACHE. If an offered dependency can answer the question, use "
        "FETCH_DEPENDENCY. If a relevant unsupplied workspace-search candidate is listed, use "
        "FETCH_SEARCH_CANDIDATE. If neither is sufficient and workspace search is available, use SEARCH_REPOSITORY with a "
        "focused query and separate reason. Every retrieval must state the question it should answer. Continue while "
        "a useful path remains for an important open lead; do not stop as ANALYSIS_INCOMPLETE just because more "
        "context would help. Do not fetch or search just to add steps. REPORT_BUG requires retrieved code evidence "
        "explaining the symptom. Before REPORT_BUG or REPORT_NO_BUG, account for each active high/medium lead. "
        "Use resolved_lead_ids for leads resolved by the report (REPORT_BUG implies confirmed; REPORT_NO_BUG "
        "implies ruled_out) and do not repeat those closures in ledger_updates. Use explicit CLOSE ledger updates "
        "with unavailable or dismissed and a clear reason for leads the report does not resolve. REPORT_NO_BUG applies only to the examined scope. Low-priority observations stay in graph "
        "history and are not forced into the ledger. ANALYSIS_INCOMPLETE is only for "
        "unavailable/exhausted context or a stated limit. max_depth is a maximum, not a target. Return exactly one "
        "allowed action with a concise step_summary.",
        f"### User Query\n{state['user_query']}",
    ]
    if state.get("overall_summary"):
        sections.append(f"### Overall Investigation Summary\n{state['overall_summary']}")
    sections.append(
        "### Current Budgets\n"
        f"model calls remaining: {max(0, state['max_total_turns'] - state['llm_call_count'])}; "
        f"effective depth: {state['effective_max_depth']} (current {state['current_depth']}); "
        f"dependency hops remaining: {max(0, MAX_HOPS - state['hops_used'])}; "
        f"cache recalls remaining: {max(0, MAX_CACHE_RECALLS - state['recall_count'])}; "
        f"workspace searches remaining: {max(0, MAX_REPO_SEARCHES - state['repo_search_count'])}; "
        f"targeted candidate fetches remaining: {max(0, MAX_TARGETED_CANDIDATE_FETCHES - state.get('targeted_fetch_count', 0))}. "
        "Each model call including corrections consumes one call."
    )

    ledger = list(state.get("active_ledger", []))
    if ledger:
        ledger_lines = ["### Active Investigation Ledger"]
        for lead in ledger:
            evidence = ", ".join(
                f"{ref.get('source_type')}:{ref.get('file_path') or ref.get('chunk_id') or ref.get('graph_node_id') or ref.get('description', '')}"
                if isinstance(ref, Mapping) else str(ref)
                for ref in lead.get("evidence_refs", [])[:4]
            ) or "none recorded"
            next_question = f"; next: {lead['next_question']}" if lead.get("next_question") else ""
            ledger_lines.append(
                f"- {lead['lead_id']} [{lead['importance'].upper()} / {lead['confidence']} / {lead['status']}]: "
                f"{lead['description']} (evidence: {evidence}{next_question})"
            )
        sections.append("\n".join(ledger_lines))

    err = state.get("error_anchor")
    if err:
        if state["turn_count"] == 0 and err.get("rendered_layer0"):
            sections.append(err["rendered_layer0"])
        else:
            err_lines = ["### Error Anchor"]
            if err.get("error_type"):
                err_lines.append(f"- Error type: {err['error_type']}")
            if err.get("error_message"):
                err_lines.append(f"- Message: {err['error_message']}")
            for site in err.get("target_sites", []):
                err_lines.append(f"- Target-file crash site: {site}")
            sections.append("\n".join(err_lines))

    history_nodes = [GraphNode.from_dict(n) for n in state["exploration_graph"]]
    history_section = ""
    if history_nodes:
        hist_lines = ["### Exploration History"]
        for node in history_nodes:
            hist_lines.append(
                f"- {node.node_id} (parent={node.parent_node_id}, from={node.requested_from_node_id}, "
                f"depth={node.depth}, dir={node.direction.value}, chunks={node.chunk_ids}): {node.step_summary}"
            )
            lead_changes = [
                *(f"+{lead_id}" for lead_id in node.ledger_lead_ids_added or []),
                *(f"~{lead_id}" for lead_id in node.ledger_lead_ids_updated or []),
                *(f"-{lead_id}" for lead_id in node.ledger_lead_ids_closed or []),
            ]
            if lead_changes:
                hist_lines.append(f"  ledger changes: {', '.join(lead_changes)}")
            search_result = node.action_taken.get("search_result") if isinstance(node.action_taken, Mapping) else None
            if isinstance(search_result, Mapping):
                hist_lines.append(
                    "  workspace search: " + str(search_result.get("query", ""))[:180]
                    + f"; status={search_result.get('status', 'unknown')}; "
                    + ", ".join(str(p)[:160] for p in search_result.get("candidate_paths", [])[:5])
                )
        history_section = "\n".join(hist_lines)
        sections.append(history_section)

    anchors_to_render = state.get("target_anchor_chunk_ids", state["anchor_chunk_ids"])
    anchors_text = _render_chunks_from_store(
        anchors_to_render, store, state["workspace_id"], state["session_id"], state["snapshot_manifest"]
    )
    if anchors_to_render:
        sections.append(f"### File Anchors\n{anchors_text}")

    active_text = _render_chunks_from_store(
        state["active_chunk_ids"], store, state["workspace_id"], state["session_id"], state["snapshot_manifest"]
    )
    sections.append(f"### Active Code\n{active_text}")

    search_candidates = _offered_search_candidates(state)
    if search_candidates:
        candidate_lines = ["### Unsupplied Workspace Search Candidates"]
        for candidate in search_candidates:
            reason = str(candidate.get("reason") or "workspace search match")[:180]
            snippets = candidate.get("snippets", [])
            snippet = ""
            if isinstance(snippets, list) and snippets:
                snippet = "; snippet: " + " ".join(str(item)[:100] for item in snippets[:2])[:180]
            candidate_lines.append(
                f"- {candidate['candidate_id']}: {candidate['file_path']} (rank {candidate.get('rank', '?')}; "
                f"status=not_supplied; full source not supplied; associated leads={candidate.get('lead_ids', [])}): {reason}{snippet}"
            )
        candidate_lines.append("Candidate paths and snippets are discovery hints, not implementation evidence.")
        candidate_lines.append("Do not repeat an equivalent search when a listed candidate can answer the open lead; use FETCH_SEARCH_CANDIDATE with the specific question.")
        sections.append("\n".join(candidate_lines))

    if state["active_static_notes"]:
        sections.append(f"### Static Findings\n{state['active_static_notes']}")

    visited = {tuple(item) for item in state["visited_dependencies"]}
    cand_lines = ["### Available Dependency Candidates"]
    offered_candidates: list[CandidateRecord] = []
    for raw_rec in state["candidate_registry"].values():
        rec = CandidateRecord.from_dict(raw_rec)
        cand = rec.candidate
        if cand.file_path:
            canon = canonical_dependency_key(normalize_cache_path(cand.file_path), cand.symbol, cand.line)
            if canon in visited:
                continue
        if not allow_fetch or not cand.fetchable or cand.ambiguous or not cand.file_path:
            continue
        if rec.introduced_depth + 1 > state["effective_max_depth"]:
            continue
        offered_candidates.append(rec)
        if len(offered_candidates) > 50:
            offered_candidates.pop()
            continue
        where = f"{cand.file_path}:{cand.line}" if cand.file_path else "unresolved"
        cand_lines.append(
            f"- {rec.candidate_id}: {cand.symbol} ({where}; {cand.dependency_type.value}; source={cand.source}; "
            f"introduced_by={rec.introduced_by_node_id}, depth={rec.introduced_depth}, "
            f"fetchable=true): {cand.reason}"
        )
    if offered_candidates:
        sections.append("\n".join(cand_lines))

    active_set = set(state["active_chunk_ids"])
    recalled_set = set(state["recalled_chunk_ids"])
    recallable = [cid for cid in state["recallable_chunk_ids"] if cid not in active_set and cid not in recalled_set]
    if allow_recall and recallable:
        sections.append("### Recallable Chunk IDs\n" + "\n".join(f"- {cid}" for cid in recallable[:32]))

    actions = [
        "- `REPORT_BUG`: finish only when retrieved evidence supports the defect, location, and causal explanation; cite evidence refs.",
        "- `REPORT_NO_BUG`: finish only for the examined scope, with supporting evidence and important leads addressed.",
        "- `ANALYSIS_INCOMPLETE`: finish only when necessary context is unavailable, useful paths are exhausted, or a stated limit prevents more work; list missing evidence and open lead IDs.",
    ]
    if allow_fetch and offered_candidates:
        actions.insert(0, "- `FETCH_DEPENDENCY`: fetch one offered candidate that can answer an open question.")
    if search_candidates:
        actions.insert(0, "- `FETCH_SEARCH_CANDIDATE`: fetch one listed unsupplied search candidate for an associated open lead.")
    if allow_recall and recallable:
        actions.insert(0, "- `RECALL_CACHE`: restore offered prior chunks needed for an open question; lead_ids may be empty only for a direct query question not represented in the ledger.")
    if allow_search:
        actions.insert(0, "- `SEARCH_REPOSITORY`: search local workspace code missing from active/recallable context and candidates.")
    sections.append("### Allowed Actions\n" + "\n".join(actions))
    field_rules = [
        "Return exactly one JSON object with action, step_summary, and payload at the root. Put only the selected action's fields inside payload; do not put action, step_summary, or payload inside payload.",
    ]
    if allow_fetch and offered_candidates:
        field_rules.append("FETCH_DEPENDENCY requires candidate_id, lead_ids, and reason.")
    if search_candidates:
        field_rules.append("FETCH_SEARCH_CANDIDATE requires candidate_id, lead_ids, and a reason stating the specific question; use only an ID listed above and leads associated with its search.")
    if allow_recall and recallable:
        field_rules.append("RECALL_CACHE requires chunk_ids, lead_ids, and reason.")
    if allow_search:
        field_rules.append("SEARCH_REPOSITORY requires query, lead_ids, and reason.")
    field_rules.extend([
        "REPORT_BUG requires summary, file_path, line, details, evidence_refs, and resolved_lead_ids. resolved_lead_ids resolves leads as confirmed; do not duplicate these with CLOSE operations.",
        "REPORT_NO_BUG requires summary, scope_examined, evidence_refs, and resolved_lead_ids. resolved_lead_ids resolves leads as ruled_out; do not duplicate these with CLOSE operations.",
        "ANALYSIS_INCOMPLETE requires missing_evidence, open_lead_ids, attempted_actions, reason, and limit_reached; use the string `none` when no limit applies. declined_candidates is optional.",
        "ledger_updates is optional. ADD requires new_lead_ref, importance, confidence, description, and evidence_refs. UPDATE requires lead_id and reason plus at least one changed field. CLOSE requires lead_id, status, and reason.",
        "For an UPDATE that clears next_question, use clear_next_question=true and omit next_question. Never combine clear_next_question=true with a non-empty next_question.",
    ])
    sections.append("### Required Fields by Action\n" + "\n".join(f"- {rule}" for rule in field_rules))
    sections.append(
        "### Ledger Update Rules\n"
        "Maintain important high/medium leads. Use optional ledger_updates with ADD, UPDATE, or CLOSE. Use stable "
        "existing lead IDs for updates/closures; new leads require a unique new_lead_ref, importance, confidence, "
        "description, and structured evidence refs. Updates can replace stale evidence refs. Close only with confirmed, "
        "ruled_out, unavailable, or dismissed and give a reason. Do not remove history or silently discard a high lead. "
        "Evidence refs identify a supplied chunk, graph node, target_file, error_context, or user_query; include file_path "
        "and start_line/end_line when citing a specific source range. Use {source_type, chunk_id} for a chunk or "
        "{source_type, graph_node_id} for a graph node; context refs do not need a chunk ID."
    )

    prompt = "\n\n".join(sections)
    if count_gemini_tokens is not None and model_input_limit is not None:
        budget = check_full_prompt_budget(prompt, count_gemini_tokens, model_input_limit)
        if not budget.fits and history_nodes:
            # Keep active code and evidence ahead of older exploration summaries.
            trimmed_lines = ["### Exploration History (older steps trimmed for budget)"]
            for node in history_nodes[-2:]:
                trimmed_lines.append(
                    f"- {node.node_id} (depth={node.depth}, dir={node.direction.value}, chunks={node.chunk_ids}): {node.step_summary}"
                )
            prompt = prompt.replace(history_section, "\n".join(trimmed_lines), 1)
            budget = check_full_prompt_budget(prompt, count_gemini_tokens, model_input_limit)
        if not budget.fits:
            raise PromptBudgetExceeded(
                budget.reason or "Complete request exceeds the Gemini input budget.",
                "TOKEN_COUNT_FAILED" if budget.token_count is None else "TOKEN_BUDGET",
            )
    return prompt


class AnalysisOrchestrator:
    """Change 4 core LangGraph orchestrator with injectable ChunkStore & DependencyFileProvider."""

    def __init__(
        self,
        llm_caller: LLMCaller,
        chunk_store: ChunkStore | None = None,
        file_provider: DependencyFileProvider | None = None,
        change1: Change1Pipeline | None = None,
        change2: Change2Pipeline | None = None,
        count_gemini_tokens: Callable[[str], int] | None = None,
        model_input_limit: int | None = None,
        on_graph_node_added: GraphEventCallback | None = None,
        on_status_event: StatusEventCallback | None = None,
        checkpointer: MemorySaver | None = None,
        workspace_search_provider: WorkspaceSearchProvider | None = None,
    ) -> None:
        self.llm_caller = llm_caller
        self.chunk_store = chunk_store or InMemoryChunkStore()
        self.file_provider = file_provider or UnavailableDependencyFileProvider()
        self.workspace_search_provider = workspace_search_provider or UnavailableWorkspaceSearchProvider()
        self.count_gemini_tokens = count_gemini_tokens
        self.model_input_limit = model_input_limit
        self.on_graph_node_added = on_graph_node_added
        self.on_status_event = on_status_event
        self.checkpointer = checkpointer or MemorySaver()
        self.change1 = change1 or Change1Pipeline()
        if hasattr(self.change1, "status_callback"):
            self.change1.status_callback = self._emit_status
        self.change2 = change2 or Change2Pipeline(count_gemini_tokens=count_gemini_tokens)
        if self.change2.count_gemini_tokens is None and count_gemini_tokens is not None:
            self.change2.count_gemini_tokens = count_gemini_tokens
        self.graph = self._build_graph()

    def _emit_status(self, stage: str, message: str) -> None:
        if self.on_status_event is not None:
            self.on_status_event(stage, message)

    def _process_file_to_store(
        self,
        workspace_id: str,
        session_id: str,
        file_path: str,
        source_text: str,
        user_query: str,
        error_terms: Sequence[str] = (),
        focus_line: int | None = None,
    ) -> tuple[Change1Result, str]:
        norm_path = normalize_cache_path(file_path)
        content_hash = compute_content_hash(source_text)
        cached_entries = self.chunk_store.get_file_chunks(workspace_id, session_id, norm_path, content_hash)
        if cached_entries:
            cached_chunks = [e.chunk for e in cached_entries]
            # Reuse cached base chunks and embeddings when available.
            emb_map = {e.chunk.chunk_id: e.embedding for e in cached_entries if e.embedding is not None}
            if len(emb_map) == len([c for c in cached_chunks if c.chunk_type not in {ChunkType.HEADER, ChunkType.IMPORTS}]):
                self._emit_status("CHANGE_1_PARSING", f"Reused {len(cached_entries)} version-matched cached chunks for {norm_path}.")
                self._emit_status("CHANGE_1_RETRIEVAL", "Reusing cached source embeddings and refreshing query rankings.")
                orig_embed_docs = self.change1.retriever.embed_documents
                try:
                    if orig_embed_docs is not None:
                        self.change1.retriever.embed_documents = lambda docs: [
                            emb_map[c.chunk_id] for c in cached_chunks
                            if c.chunk_type not in {ChunkType.HEADER, ChunkType.IMPORTS}
                        ]
                    ranked = self.change1.retriever.retrieve(
                        user_query, cached_chunks, focus_line=focus_line, error_terms=error_terms,
                        document_embeddings=emb_map,
                    )
                finally:
                    self.change1.retriever.embed_documents = orig_embed_docs
                self._emit_status(
                    "CHANGE_1_RETRIEVAL",
                    f"Selected {len(ranked)} cached-chunk candidates; dense={self.change1.retriever.last_status.get('dense', 'unknown')}, "
                    f"BM25={self.change1.retriever.last_status.get('sparse', 'unknown')}.",
                )
                from ..chunking.models import ChunkingResult
                chunking = ChunkingResult(cached_chunks[0].language, cached_chunks, True)
                stage1 = Change1Result(
                    chunking=chunking,
                    anchors=list(self.change1.retriever.anchor_chunks),
                    candidates=ranked,
                    retrieval_status=dict(self.change1.retriever.last_status),
                    warnings=[],
                )
                return stage1, content_hash

        stage1 = self.change1.run(
            file_path=norm_path,
            source_text=source_text,
            user_query=user_query,
            focus_line=focus_line,
            error_terms=error_terms,
        )
        embeddings = self.change1.retriever.last_document_embeddings
        entries = [
            ChunkCacheEntry(
                chunk=c,
                file_content_hash=content_hash,
                embedding=embeddings.get(c.chunk_id),
            )
            for c in stage1.chunking.chunks
        ]
        self.chunk_store.put_chunks(workspace_id, session_id, norm_path, content_hash, entries)
        return stage1, content_hash

    def _validate_and_record(self, state: InvestigationState, raw_response: Mapping[str, Any],
                             allow_fetch: bool, allow_recall: bool, allow_search: bool) -> dict[str, Any]:
        candidate_records = [CandidateRecord.from_dict(v) for v in state["candidate_registry"].values()]
        visited = {tuple(item) for item in state["visited_dependencies"]}
        graph_node_ids = [n["node_id"] for n in state["exploration_graph"]]
        existing_cached = self.chunk_store.has_chunks(
            state["workspace_id"],
            state["session_id"],
            state["recallable_chunk_ids"],
            state["snapshot_manifest"],
        )
        known_chunks = self.chunk_store.has_chunks(
            state["workspace_id"],
            state["session_id"],
            list(dict.fromkeys([*state["active_chunk_ids"], *state["anchor_chunk_ids"], *state["recallable_chunk_ids"]])),
            state["snapshot_manifest"],
        )
        available_context_refs = {"target_file", "user_query"}
        if state.get("error_anchor"):
            available_context_refs.add("error_context")
        action_payload = normalize_change7_envelope(raw_response)
        validated = validate_change4_action(
            payload=action_payload,
            candidate_records=candidate_records,
            visited_dependencies=visited,
            recallable_chunk_ids=state["recallable_chunk_ids"],
            active_chunk_ids=state["active_chunk_ids"],
            existing_cached_ids=existing_cached,
            graph_node_ids=graph_node_ids,
            recalled_chunk_ids=state["recalled_chunk_ids"],
            hops_used=state["hops_used"],
            recall_count=state["recall_count"],
            effective_max_depth=state["effective_max_depth"],
            allow_fetch=allow_fetch,
            allow_recall=allow_recall,
            allow_search=allow_search,
            repo_search_count=state["repo_search_count"],
            active_ledger=state["active_ledger"],
            known_chunk_ids=known_chunks,
            available_context_refs=available_context_refs,
            search_candidates=state.get("search_candidate_registry", {}),
            offered_search_candidate_ids=state.get("offered_search_candidate_ids", []),
            analysis_id=state["analysis_id"],
            workspace_id=state["workspace_id"],
            targeted_fetch_count=state.get("targeted_fetch_count", 0),
            max_targeted_fetches=MAX_TARGETED_CANDIDATE_FETCHES,
        )
        all_evidence_refs = list(validated.get("evidence_refs", []))
        for update in validated.get("ledger_updates", []):
            all_evidence_refs.extend(update.get("evidence_refs", []))
        referenced_chunk_ids = list(dict.fromkeys(
            ref["chunk_id"] for ref in all_evidence_refs
            if isinstance(ref, Mapping) and ref.get("source_type") == "chunk"
        ))
        referenced_chunks = self.chunk_store.get_chunks(
            state["workspace_id"], state["session_id"], referenced_chunk_ids, state["snapshot_manifest"]
        )
        for ref in all_evidence_refs:
            if not isinstance(ref, Mapping):
                continue
            if ref.get("source_type") == "target_file" and "file_path" in ref:
                if normalize_cache_path(ref["file_path"]) != normalize_cache_path(state["target_file_path"]):
                    raise ValueError("target_file evidence must reference the analyzed target file")
            if ref.get("source_type") == "target_file" and "start_line" in ref:
                line_count = state.get("target_file_line_count")
                if line_count is not None and ref["end_line"] > int(line_count):
                    raise ValueError("target_file evidence range is outside the analyzed target file")
            if ref.get("source_type") != "chunk":
                continue
            chunk_entry = referenced_chunks.get(ref["chunk_id"])
            if chunk_entry is None:
                raise ValueError("Evidence reference points to a retrieved chunk that is no longer available")
            chunk = chunk_entry.chunk
            if "file_path" in ref and normalize_cache_path(ref["file_path"]) != normalize_cache_path(chunk.file_path):
                raise ValueError("Evidence reference file_path does not match its retrieved chunk")
            if "start_line" in ref and (ref["start_line"] < chunk.start_line or ref["end_line"] > chunk.end_line):
                raise ValueError("Evidence reference line range is outside its retrieved chunk")
        if validated["action"] == "REPORT_BUG":
            evidence_chunk_ids = [ref["chunk_id"] for ref in validated["evidence_refs"] if ref.get("source_type") == "chunk"]
            if not evidence_chunk_ids:
                raise ValueError("REPORT_BUG must cite at least one retrieved source chunk")
            evidence_entries = self.chunk_store.get_chunks(
                state["workspace_id"], state["session_id"], evidence_chunk_ids, state["snapshot_manifest"]
            )
            normalized_path = normalize_cache_path(validated["file_path"])
            line = validated["line"]
            if not any(
                normalize_cache_path(evidence_entries[ref["chunk_id"]].chunk.file_path) == normalized_path
                and (normalize_cache_path(ref.get("file_path", evidence_entries[ref["chunk_id"]].chunk.file_path)) == normalized_path)
                and (ref.get("start_line", evidence_entries[ref["chunk_id"]].chunk.start_line) <= line
                     <= ref.get("end_line", evidence_entries[ref["chunk_id"]].chunk.end_line))
                for ref in validated["evidence_refs"]
                if ref.get("source_type") == "chunk" and ref.get("chunk_id") in evidence_entries
            ):
                raise ValueError("REPORT_BUG file and line must be covered by one of its retrieved source evidence chunks")
        if validated["action"] == "ANALYSIS_INCOMPLETE" and not state["stopping_guard_retry_used"]:
            if self._has_relevant_continuation(
                state, validated, allow_fetch, allow_recall, allow_search,
                current_decision_calls=int(state.get("current_decision_calls", 1)),
            ):
                raise PrematureIncompleteError(
                    "STOPPING_GUARD: a high-importance lead is open and a recall, dependency fetch, or "
                    "workspace search is still available. Choose a relevant continuation or identify the offered "
                    "options that cannot answer the lead."
                )

        new_ledger, ledger_history, next_lead_number, ledger_changes = self._apply_ledger_updates(
            validated.get("ledger_updates", []), state["active_ledger"], state["ledger_history"], state["next_lead_number"],
            len(state["exploration_graph"]),
        )
        if validated["action"] in {"REPORT_BUG", "REPORT_NO_BUG"}:
            implied_status = "confirmed" if validated["action"] == "REPORT_BUG" else "ruled_out"
            report_reason = f"Resolved by terminal report: {validated['summary']}"
            evidence_refs = list(validated["evidence_refs"])
            explicit_closures = {
                update["lead_id"] for update in validated.get("ledger_updates", [])
                if update.get("operation") == "CLOSE"
            }
            implicit_closures = []
            for lead_id in validated["resolved_lead_ids"]:
                if lead_id in explicit_closures:
                    continue
                implicit_closures.append({
                    "operation": "CLOSE", "lead_id": lead_id, "status": implied_status,
                    "reason": report_reason, "evidence_refs": evidence_refs,
                })
            if implicit_closures:
                new_ledger, ledger_history, next_lead_number, implied_changes = self._apply_ledger_updates(
                    implicit_closures, new_ledger, ledger_history, next_lead_number,
                    len(state["exploration_graph"]),
                )
                ledger_changes["closed"].extend(implied_changes["closed"])
                validated["applied_terminal_closures"] = implicit_closures
            else:
                validated["applied_terminal_closures"] = [
                    {
                        "operation": "CLOSE", "lead_id": lead_id, "status": implied_status,
                        "reason": report_reason, "evidence_refs": evidence_refs,
                    }
                    for lead_id in validated["resolved_lead_ids"]
                ]
        if validated["action"] == "ANALYSIS_INCOMPLETE":
            # ADD operations receive server IDs during application; preserve
            # those new open leads in the canonical terminal result as well.
            validated["open_lead_ids"] = [lead["lead_id"] for lead in new_ledger]
        if validated["action"] in {"REPORT_BUG", "REPORT_NO_BUG"} and new_ledger:
            raise ValueError("A terminal report cannot leave an active important ledger lead open")
        step_summary = str(validated["step_summary"])
        action_taken = {k: v for k, v in validated.items() if k != "step_summary"}
        node_index = len(state["exploration_graph"])
        if node_index == 0 and state.get("ledger_history") and state["ledger_history"][0].get("operation") == "SEED":
            seeded_id = state["ledger_history"][0].get("lead_id")
            if seeded_id and seeded_id not in ledger_changes["added"]:
                ledger_changes["added"].insert(0, seeded_id)
        node_id = f"step_{node_index}"
        node = GraphNode(
            node_id=node_id,
            parent_node_id=state["current_parent_node_id"],
            requested_from_node_id=state["current_requested_from_node_id"],
            depth=state["current_depth"],
            direction=NodeDirection(state["current_direction"]),
            chunk_ids=list(state["active_chunk_ids"]),
            step_summary=step_summary,
            action_taken=action_taken,
            ledger_lead_ids_added=ledger_changes["added"],
            ledger_lead_ids_updated=ledger_changes["updated"],
            ledger_lead_ids_closed=ledger_changes["closed"],
        )
        if self.on_graph_node_added is not None:
            self.on_graph_node_added(node)

        new_graph = [*state["exploration_graph"], node.to_dict()]
        new_recallable = list(dict.fromkeys([*state["recallable_chunk_ids"], *state["active_chunk_ids"]]))
        origin_node = dict(state["chunk_origin_node"])
        origin_depth = dict(state["chunk_origin_depth"])
        for cid in state["active_chunk_ids"]:
            origin_node.setdefault(cid, node_id)
            origin_depth.setdefault(cid, state["current_depth"])

        action_name = validated["action"]
        is_terminal = action_name in {"REPORT_BUG", "REPORT_NO_BUG", "ANALYSIS_INCOMPLETE"}
        return {
            "exploration_graph": new_graph,
            "active_ledger": new_ledger,
            "ledger_history": ledger_history,
            "next_lead_number": next_lead_number,
            "overall_summary": self._build_overall_summary(step_summary, new_ledger, state["candidate_registry"]),
            "turn_count": state["turn_count"] + 1,
            "recallable_chunk_ids": new_recallable,
            "chunk_origin_node": origin_node,
            "chunk_origin_depth": origin_depth,
            "pending_action": None if is_terminal else validated,
            "validation_error": None,
            "retry_used": False,
            "terminal_result": validated if is_terminal else None,
            "offered_search_candidate_ids": list(state.get("offered_search_candidate_ids", [])),
        }

    @staticmethod
    def _apply_ledger_updates(updates, active_ledger, ledger_history, next_lead_number, graph_index):
        ledger = [dict(item) for item in active_ledger]
        history = list(ledger_history)
        changed = {"added": [], "updated": [], "closed": []}
        for update in updates:
            op = update["operation"]
            if op == "ADD":
                lead_id = f"L{next_lead_number}"
                next_lead_number += 1
                lead = {
                    "lead_id": lead_id,
                    "importance": update["importance"],
                    "confidence": update["confidence"],
                    "status": "open",
                    "description": update["description"],
                    "evidence_refs": list(update.get("evidence_refs", [])),
                    "next_question": update.get("next_question"),
                }
                ledger.append(lead)
                update["lead_id"] = lead_id
                changed["added"].append(lead_id)
            elif op == "UPDATE":
                lead = next(x for x in ledger if x["lead_id"] == update["lead_id"])
                for field in ("importance", "confidence", "description", "next_question"):
                    if field in update:
                        lead[field] = update[field]
                if "evidence_refs" in update:
                    # UPDATE replaces this list so disproved or stale evidence can be removed.
                    lead["evidence_refs"] = _unique_evidence_refs(update["evidence_refs"])
                changed["updated"].append(lead["lead_id"])
            elif op == "CLOSE":
                lead = next(x for x in ledger if x["lead_id"] == update["lead_id"])
                ledger.remove(lead)
                closed = {**lead, "status": update["status"], "close_reason": update["reason"],
                          "evidence_refs": _unique_evidence_refs([*lead.get("evidence_refs", []), *update.get("evidence_refs", [])])}
                history.append({"graph_step": graph_index, **closed})
                changed["closed"].append(lead["lead_id"])
            history.append({"graph_step": graph_index, "operation": op, **dict(update)})
        return ledger, history, next_lead_number, changed

    def _build_overall_summary(
        self,
        step_summary: str,
        active_ledger: Sequence[Mapping[str, Any]],
        candidate_registry: Mapping[str, Mapping[str, Any]],
    ) -> str:
        parts = [f"Latest: {step_summary[:500]}"]
        candidates = [CandidateRecord.from_dict(raw).candidate for raw in candidate_registry.values()]
        for importance in ("high", "medium"):
            relevant_leads = [lead for lead in active_ledger if lead.get("importance") == importance]
            if not relevant_leads:
                continue
            entries = []
            for lead in relevant_leads:
                next_question = lead.get("next_question")
                item = f"{lead['lead_id']}: {str(lead['description'])[:500]}"
                if next_question:
                    item += f"; next question: {str(next_question)[:500]}"
                if importance == "high":
                    concern = f"{lead.get('description', '')} {next_question or ''}"
                    paths = []
                    for candidate in candidates:
                        if not candidate.fetchable or candidate.ambiguous or not candidate.file_path:
                            continue
                        candidate_text = f"{candidate.symbol} {candidate.file_path} {candidate.reason}"
                        if self._textually_relevant(concern, candidate_text):
                            paths.append(f"{candidate.file_path[:250]} ({candidate.symbol[:120]})")
                    if paths:
                        item += "; possible context paths: " + ", ".join(dict.fromkeys(paths[:3]))
                entries.append(item)
            parts.append(f"Open {importance} leads: " + "; ".join(entries))
        return " ".join(parts)

    @staticmethod
    def _record_workspace_search_graph(state: InvestigationState, observation: Mapping[str, Any]) -> list[dict[str, Any]]:
        graph = list(state["exploration_graph"])
        if not graph:
            return graph
        node = GraphNode.from_dict(graph[-1])
        node.action_taken = {**node.action_taken, "search_result": dict(observation)}
        result_chunk_ids = observation.get("chunk_ids", [])
        if isinstance(result_chunk_ids, list):
            node.chunk_ids = list(dict.fromkeys([*node.chunk_ids, *result_chunk_ids]))
        graph[-1] = node.to_dict()
        return graph

    def _invoke_llm_with_schema_fallback(
        self,
        prompt: str,
        schema: dict[str, Any],
        remaining_calls: int,
    ) -> tuple[Mapping[str, Any], int, bool]:
        """Use JSON mode once only when Gemini rejects schema complexity."""
        try:
            return self.llm_caller(prompt, schema), 1, False
        except Exception as exc:
            calls_made = max(0, int(getattr(exc, "provider_call_count", 1)))
            if not getattr(exc, "schema_complexity_rejected", False):
                raise _ProviderCallFailure(str(exc), calls_made) from None
            if remaining_calls <= calls_made:
                raise _ProviderCallFailure(
                    "Gemini rejected the response schema and no model-call budget remains for JSON-mode fallback.",
                    calls_made,
                    budget_exhausted=True,
                ) from None
            self._emit_status(
                "CHANGE_4_LLM_LOOP",
                "Gemini rejected the response schema; retrying this decision in JSON mode.",
            )
            try:
                response = self.llm_caller(prompt, None)
            except Exception as fallback_exc:
                calls_made += max(0, int(getattr(fallback_exc, "provider_call_count", 1)))
                raise _ProviderCallFailure(str(fallback_exc), calls_made) from None
            return response, calls_made + 1, True

    @staticmethod
    def _system_incomplete(state: InvestigationState, reason: str, limit: str | None = None) -> dict[str, Any]:
        open_ids = [str(x.get("lead_id")) for x in state.get("active_ledger", []) if x.get("status") == "open"]
        result = {
            "action": "ANALYSIS_INCOMPLETE", "step_summary": reason[:240],
            "missing_evidence": reason[:800], "open_lead_ids": open_ids,
            "attempted_actions": [str(n.get("step_summary", ""))[:160] for n in state.get("exploration_graph", [])[-8:]],
            "reason": reason[:800], "limit_reached": limit,
            "declined_candidates": [], "model_emitted": False,
        }
        if state.get("rejected_drafts"):
            result["rejected_drafts"] = list(state["rejected_drafts"][-3:])
        return result

    def _has_relevant_continuation(
        self, state: InvestigationState, action: Mapping[str, Any], allow_fetch: bool, allow_recall: bool,
        allow_search: bool, current_decision_calls: int = 1,
    ) -> bool:
        # Budget for the current generation, one guard correction, and a follow-up
        # reasoning call after the selected context action.
        if state["max_total_turns"] - state["llm_call_count"] < current_decision_calls + 2:
            return False
        high_leads = [
            lead for lead in state["active_ledger"]
            if lead.get("importance") == "high" and lead.get("status") == "open"
        ]
        if not high_leads:
            return False
        concern = " ".join(
            [str(action.get("missing_evidence", ""))]
            + [f"{item.get('description', '')} {item.get('next_question', '')}" for item in high_leads]
        ).casefold()
        if allow_fetch:
            visited = {tuple(item) for item in state["visited_dependencies"]}
            for raw_record in state["candidate_registry"].values():
                record = CandidateRecord.from_dict(raw_record)
                candidate = record.candidate
                if not candidate.fetchable or candidate.ambiguous or not candidate.file_path:
                    continue
                key = canonical_dependency_key(normalize_cache_path(candidate.file_path), candidate.symbol, candidate.line)
                if key in visited or record.introduced_depth + 1 > state["effective_max_depth"]:
                    continue
                haystack = f"{candidate.symbol} {candidate.file_path} {candidate.reason}".casefold()
                if self._textually_relevant(concern, haystack):
                    return True
        if allow_recall:
            active = set(state["active_chunk_ids"])
            recalled = set(state["recalled_chunk_ids"])
            ids = [cid for cid in state["recallable_chunk_ids"] if cid not in active and cid not in recalled]
            entries = self.chunk_store.get_chunks(state["workspace_id"], state["session_id"], ids, state["snapshot_manifest"])
            for entry in entries.values():
                haystack = f"{entry.chunk.file_path} {entry.chunk.symbol_name or ''} {entry.chunk.raw_code}".casefold()
                if self._textually_relevant(concern, haystack):
                    return True
        for candidate in _offered_search_candidates(state):
            if set(candidate.get("lead_ids", [])) & {lead["lead_id"] for lead in high_leads}:
                haystack = f"{candidate.get('file_path', '')} {candidate.get('reason', '')}"
                if self._textually_relevant(concern, haystack):
                    return True
        if allow_search and state["repo_search_count"] < MAX_REPO_SEARCHES:
            # Search can discover unknown paths, so require a concrete unresolved
            # implementation question and unused search budget, not a path match.
            return bool(any(lead.get("next_question") for lead in high_leads))
        return False

    @staticmethod
    def _textually_relevant(concern: str, haystack: str) -> bool:
        concern_tokens = {x for x in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", concern.casefold()) if len(x) >= 4}
        if not concern_tokens:
            return False
        haystack_lower = haystack.casefold()
        direct = sum(1 for token in concern_tokens if token in haystack_lower)
        return direct >= min(2, len(concern_tokens))

    def _node_llm_reasoning(self, state: InvestigationState) -> dict[str, Any]:
        # A guard retry is scoped to the incomplete decision that triggered it.
        # Once a retrieval action returns here, this is a new decision.
        state = dict(state)
        state["stopping_guard_retry_used"] = False
        if state["llm_call_count"] >= state["max_total_turns"]:
            reason = (
                f"Reached MAX_TOTAL_TURNS={state['max_total_turns']} "
                f"(effective_max_depth={state['effective_max_depth']}); analysis stopped before a final model call."
            )
            return {
                "pending_action": None,
                "terminal_result": self._system_incomplete(state, reason, "MAX_TOTAL_TURNS"),
                "stopping_guard_retry_used": False,
            }

        allow_fetch, allow_recall, allow_search = _allowed_flags(state)
        allow_search = allow_search and not isinstance(self.workspace_search_provider, UnavailableWorkspaceSearchProvider)
        candidate_records = [CandidateRecord.from_dict(v) for v in state["candidate_registry"].values()]
        visited = {tuple(item) for item in state["visited_dependencies"]}
        candidate_ids = [
            r.candidate_id for r in candidate_records
            if r.candidate.fetchable and not r.candidate.ambiguous and r.candidate.file_path
            and canonical_dependency_key(normalize_cache_path(r.candidate.file_path), r.candidate.symbol, r.candidate.line) not in visited
            and r.introduced_depth + 1 <= state["effective_max_depth"]
        ][:50] if allow_fetch else []
        offered_search = _offered_search_candidates(state)
        prompt_state = dict(state)
        prompt_state["offered_search_candidate_ids"] = [item["candidate_id"] for item in offered_search]
        active_set = set(state["active_chunk_ids"])
        recalled_set = set(state["recalled_chunk_ids"])
        recallable_ids = [
            cid for cid in state["recallable_chunk_ids"]
            if cid not in active_set and cid not in recalled_set
        ][:32]
        lead_ids = [str(item["lead_id"]) for item in state["active_ledger"]]
        schema = change4_action_schema(
            allow_fetch=allow_fetch, allow_recall=allow_recall, allow_search=allow_search,
            candidate_ids=candidate_ids, recallable_ids=recallable_ids, allowed_lead_ids=lead_ids,
            search_candidate_ids=prompt_state["offered_search_candidate_ids"],
        )
        self._emit_status(
            "CHANGE_4_LLM_LOOP",
            f"Sending step_{len(state['exploration_graph'])} to Gemini with {len(state['active_chunk_ids'])} active chunk(s).",
        )
        try:
            prompt = assemble_turn_prompt(
                prompt_state,
                self.chunk_store,
                allow_fetch=allow_fetch,
                allow_recall=allow_recall,
                allow_search=allow_search,
                count_gemini_tokens=self.count_gemini_tokens,
                model_input_limit=self.model_input_limit,
                output_schema=schema,
            )
        except Exception as exc:
            detail = " ".join(str(exc).split())[:600] or type(exc).__name__
            if isinstance(exc, PromptBudgetExceeded):
                logger.error("Gemini prompt budget check failed: %s", detail)
            else:
                logger.error("Prompt preparation failed (%s): %s", type(exc).__name__, detail)
            return {
                "pending_action": None,
                "terminal_result": self._system_incomplete(
                    state,
                    f"Prompt budget check failed: {exc}" if isinstance(exc, PromptBudgetExceeded)
                    else f"Prompt preparation failed ({type(exc).__name__}): {detail}",
                    exc.limit_reached if isinstance(exc, PromptBudgetExceeded) else None,
                ),
                "llm_call_count": state["llm_call_count"],
                "stopping_guard_retry_used": False,
            }

        try:
            raw_response, provider_calls, schema_fallback_used = self._invoke_llm_with_schema_fallback(
                prompt,
                schema,
                state["max_total_turns"] - state["llm_call_count"],
            )
        except _ProviderCallFailure as exc:
            call_count = state["llm_call_count"] + exc.provider_calls_made
            detail = " ".join(str(exc).split())[:600] or type(exc).__name__
            logger.error("Gemini generation failed: %s", detail)
            self._emit_status("CHANGE_4_LLM_LOOP", f"Gemini generation failed: {detail}")
            reason = (
                f"Reached MAX_TOTAL_TURNS={state['max_total_turns']} before the JSON-mode fallback could run. {detail}"
                if exc.budget_exhausted else f"LLM invocation failed: {detail}"
            )
            return {
                "pending_action": None,
                "terminal_result": self._system_incomplete(
                    state, reason, "MAX_TOTAL_TURNS" if exc.budget_exhausted else None
                ),
                "llm_call_count": call_count,
                "stopping_guard_retry_used": False,
                "retry_used": True if exc.budget_exhausted else False,
            }
        except Exception as exc:
            detail = " ".join(str(exc).split())[:600] or type(exc).__name__
            logger.error("Gemini generation setup failed (%s): %s", type(exc).__name__, detail)
            return {
                "pending_action": None,
                "terminal_result": self._system_incomplete(
                    state, f"LLM invocation setup failed ({type(exc).__name__}): {detail}"
                ),
                "llm_call_count": state["llm_call_count"],
                "stopping_guard_retry_used": False,
                "retry_used": True,
            }

        try:
            validation_state = dict(prompt_state)
            validation_state["current_decision_calls"] = provider_calls
            result = self._validate_and_record(validation_state, raw_response, allow_fetch, allow_recall, allow_search)
            result["llm_call_count"] = state["llm_call_count"] + provider_calls
            result["stopping_guard_retry_used"] = False
            return result
        except Exception as exc:
            logger.warning("Gemini action failed server validation: %s", str(exc)[:600])
            rejected_drafts = list(state.get("rejected_drafts", []))
            rejected_draft = _rejected_report_draft(raw_response, str(exc), "initial")
            if rejected_draft is not None:
                rejected_drafts.append(rejected_draft)
            rejected_drafts = rejected_drafts[-3:]
            if schema_fallback_used and not str(exc).startswith("STOPPING_GUARD:"):
                reason = f"JSON-mode fallback response failed validation: {exc}"
                terminal_state = {**state, "rejected_drafts": rejected_drafts}
                return {
                    "validation_error": str(exc),
                    "rejected_drafts": rejected_drafts,
                    "pending_action": None,
                    "retry_used": True,
                    "terminal_result": self._system_incomplete(terminal_state, reason),
                    "llm_call_count": state["llm_call_count"] + provider_calls,
                    "stopping_guard_retry_used": False,
                }
            return {
                "validation_error": str(exc),
                "rejected_drafts": rejected_drafts,
                "pending_action": None,
                "retry_used": False,
                "llm_call_count": state["llm_call_count"] + provider_calls,
                "stopping_guard_retry_used": False,
            }

    def _node_validation_retry(self, state: InvestigationState) -> dict[str, Any]:
        if state["llm_call_count"] >= state["max_total_turns"]:
            reason = (
                f"Reached MAX_TOTAL_TURNS={state['max_total_turns']} before the required structured-output correction; "
                "the rejected response cannot be safely used as a finding."
            )
            return {
                "retry_used": True,
                "pending_action": None,
                "terminal_result": self._system_incomplete(state, reason, "MAX_TOTAL_TURNS"),
            }
        allow_fetch, allow_recall, allow_search = _allowed_flags(state)
        allow_search = allow_search and not isinstance(self.workspace_search_provider, UnavailableWorkspaceSearchProvider)
        candidate_records = [CandidateRecord.from_dict(v) for v in state["candidate_registry"].values()]
        visited = {tuple(item) for item in state["visited_dependencies"]}
        candidate_ids = [
            r.candidate_id for r in candidate_records
            if r.candidate.fetchable and not r.candidate.ambiguous and r.candidate.file_path
            and canonical_dependency_key(normalize_cache_path(r.candidate.file_path), r.candidate.symbol, r.candidate.line) not in visited
            and r.introduced_depth + 1 <= state["effective_max_depth"]
        ][:50] if allow_fetch else []
        offered_search = _offered_search_candidates(state)
        prompt_state = dict(state)
        prompt_state["offered_search_candidate_ids"] = [item["candidate_id"] for item in offered_search]
        active_set = set(state["active_chunk_ids"])
        recalled_set = set(state["recalled_chunk_ids"])
        recallable_ids = [cid for cid in state["recallable_chunk_ids"] if cid not in active_set and cid not in recalled_set][:32]
        lead_ids = [str(item["lead_id"]) for item in state["active_ledger"]]
        schema = change4_action_schema(
            allow_fetch=allow_fetch, allow_recall=allow_recall, allow_search=allow_search,
            candidate_ids=candidate_ids, recallable_ids=recallable_ids, allowed_lead_ids=lead_ids,
            search_candidate_ids=prompt_state["offered_search_candidate_ids"],
        )
        is_guard_retry = str(state.get("validation_error", "")).startswith("STOPPING_GUARD:")
        self._emit_status(
            "CHANGE_4_LLM_LOOP",
            "Checking the available continuation before accepting an incomplete result."
            if is_guard_retry else "Retrying once with the allowed action schema and candidates.",
        )
        provider_calls = 0
        raw_response: Mapping[str, Any] | None = None
        try:
            base_prompt = assemble_turn_prompt(
                prompt_state,
                self.chunk_store,
                allow_fetch=allow_fetch,
                allow_recall=allow_recall,
                allow_search=allow_search,
                count_gemini_tokens=self.count_gemini_tokens,
                model_input_limit=self.model_input_limit,
                output_schema=schema,
            )
            if is_guard_retry:
                retry_prompt = (
                    f"{base_prompt}\n\n### Stopping Guard\n{state['validation_error']}\n"
                    "Do not perform a throwaway action. If an offered recall, dependency, search candidate, or search can answer the "
                    "open high lead, choose it. Otherwise return ANALYSIS_INCOMPLETE and identify the offered options "
                    "you decline and why."
                )
            else:
                retry_prompt = (
                    f"{base_prompt}\n\n### Validation Correction Required\n"
                    f"Your previous response was rejected: {state['validation_error']}\n"
                    "Return exactly one valid response envelope with action, step_summary, and payload at the root. "
                    "Put only the selected action's fields inside payload and use only listed candidates/IDs."
                )
            if self.count_gemini_tokens is not None and self.model_input_limit is not None:
                retry_budget = check_full_prompt_budget(retry_prompt, self.count_gemini_tokens, self.model_input_limit)
                if not retry_budget.fits:
                    raise PromptBudgetExceeded(
                        retry_budget.reason or "Validation retry exceeds the Gemini input budget.",
                        "TOKEN_COUNT_FAILED" if retry_budget.token_count is None else "TOKEN_BUDGET",
                    )
            raw_response, provider_calls, _schema_fallback_used = self._invoke_llm_with_schema_fallback(
                retry_prompt,
                schema,
                state["max_total_turns"] - state["llm_call_count"],
            )
            validation_state = dict(prompt_state)
            validation_state["current_decision_calls"] = provider_calls
            if is_guard_retry:
                validation_state["stopping_guard_retry_used"] = True
            result = self._validate_and_record(validation_state, raw_response, allow_fetch, allow_recall, allow_search)
            result["llm_call_count"] = state["llm_call_count"] + provider_calls
            if is_guard_retry:
                result["stopping_guard_retry_used"] = True
            return result
        except Exception as exc:
            rejected_draft = _rejected_report_draft(raw_response, str(exc), "correction")
            rejected_drafts = list(state.get("rejected_drafts", []))
            if rejected_draft is not None:
                rejected_drafts.append(rejected_draft)
            if isinstance(exc, _ProviderCallFailure):
                provider_calls = exc.provider_calls_made
                reason = (
                    f"Reached MAX_TOTAL_TURNS={state['max_total_turns']} before the JSON-mode fallback could run. {exc}"
                    if exc.budget_exhausted
                    else f"Structured action remained invalid after one retry ({exc})."
                )
                limit = "MAX_TOTAL_TURNS" if exc.budget_exhausted else None
            else:
                reason = (
                    f"Prompt budget check failed during validation retry: {exc}"
                    if isinstance(exc, PromptBudgetExceeded)
                    else f"Structured action remained invalid after one retry ({exc})."
                )
                limit = exc.limit_reached if isinstance(exc, PromptBudgetExceeded) else None
            terminal_state = {**state, "rejected_drafts": rejected_drafts[-3:]}
            return {
                "retry_used": True,
                "rejected_drafts": rejected_drafts[-3:],
                "pending_action": None,
                "validation_error": str(exc),
                "terminal_result": self._system_incomplete(
                    terminal_state, reason, limit,
                ),
                "llm_call_count": state["llm_call_count"] + provider_calls,
                "stopping_guard_retry_used": state["stopping_guard_retry_used"] or is_guard_retry,
            }

    def _node_recall_cache(self, state: InvestigationState) -> dict[str, Any]:
        action = state["pending_action"] or {}
        target_ids = list(action.get("chunk_ids", []))
        self._emit_status("DEPENDENCY", f"Recalling {len(target_ids)} validated cached chunk(s).")
        entries = self.chunk_store.get_chunks(
            state["workspace_id"],
            state["session_id"],
            target_ids,
            state["snapshot_manifest"],
        )
        missing = [cid for cid in target_ids if cid not in entries]
        if missing:
            return {
                "pending_action": None,
                "terminal_result": {
                    "action": "ANALYSIS_INCOMPLETE",
                    "reason": f"Requested cache recall chunks were unavailable or expired: {', '.join(missing)}.",
                    "model_emitted": False,
                },
            }
        first_id = target_ids[0]
        requesting_node = state["exploration_graph"][-1]["node_id"]
        parent_node = state["chunk_origin_node"].get(first_id, requesting_node)
        source_depth = state["chunk_origin_depth"].get(first_id, state["current_depth"])
        new_recalled = list(dict.fromkeys([*state["recalled_chunk_ids"], *target_ids]))
        return {
            "active_chunk_ids": target_ids,
            "recalled_chunk_ids": new_recalled,
            "recall_count": state["recall_count"] + 1,
            "current_depth": source_depth,
            "current_parent_node_id": parent_node,
            "current_requested_from_node_id": requesting_node,
            "current_direction": NodeDirection.RECALL.value,
            "active_static_notes": f"Recalled cached chunk(s): {', '.join(target_ids)}.",
            "pending_action": None,
        }

    @staticmethod
    def _search_tokens(query: str) -> frozenset[str]:
        return frozenset(token.casefold() for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", query))

    @staticmethod
    def _search_intent_similarity(left: str, right: str) -> float:
        """Compare ordered identifier-aware tokens so reordered intent is not lost."""
        left_tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+", left.casefold())
        right_tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+", right.casefold())
        if not left_tokens or not right_tokens:
            return 1.0 if left_tokens == right_tokens else 0.0
        return SequenceMatcher(a=left_tokens, b=right_tokens, autojunk=False).ratio()

    @classmethod
    def _same_search_scope(cls, prior: Mapping[str, Any], query: str, lead_ids: Sequence[str], workspace_id: str) -> bool:
        if set(prior.get("lead_ids", [])) != set(lead_ids):
            return False
        if prior.get("workspace_id", workspace_id) != workspace_id:
            return False
        previous_query = str(prior.get("normalized_query", ""))
        return previous_query == query or cls._search_intent_similarity(query, previous_query) >= 0.88

    def _node_search_workspace(self, state: InvestigationState) -> dict[str, Any]:
        action = state["pending_action"] or {}
        query = str(action.get("query", "")).strip()
        reason = str(action.get("reason", ""))
        lead_ids = list(action.get("lead_ids", []))
        query_tokens = self._search_tokens(query)
        normalized_query = " ".join(query.casefold().split())
        for prior in state["search_history"]:
            if self._same_search_scope(prior, normalized_query, lead_ids, state["workspace_id"]):
                prior_hashes = prior.get("content_hashes", {})
                # A no-results lookup with no candidate hashes has no snapshot
                # evidence; do not reuse it after the workspace may have changed.
                snapshot_matches = bool(prior_hashes) and all(
                    state["snapshot_manifest"].get(path) == content_hash
                    for path, content_hash in prior_hashes.items()
                )
                if not snapshot_matches:
                    continue
                valid_ids = self.chunk_store.has_chunks(
                    state["workspace_id"], state["session_id"], prior.get("chunk_ids", []), state["snapshot_manifest"]
                )
                if valid_ids:
                    self._emit_status("WORKSPACE_SEARCH", "Reusing matching prior workspace-search chunks.")
                    observation = {
                        "status": "ok",
                        "reused": True,
                        "candidate_count": prior.get("candidate_count", len(prior.get("candidates", []))),
                        "candidates": prior.get("candidates", []),
                        "full_files": prior.get("full_files", []),
                        "chunk_ids": list(valid_ids),
                    }
                    return {
                        "active_chunk_ids": list(valid_ids),
                        "active_static_notes": "Reused prior workspace search results for this lead and query.",
                        "current_parent_node_id": prior.get("graph_node_id"),
                        "current_requested_from_node_id": state["exploration_graph"][-1]["node_id"],
                        "current_direction": NodeDirection.RECALL.value,
                        "exploration_graph": self._record_workspace_search_graph(state, observation),
                        "search_reused": True,
                        "pending_action": None,
                    }
                if prior.get("status") == "no_results":
                    self._emit_status("WORKSPACE_SEARCH", "Reusing the prior no-results workspace-search outcome.")
                    observation = {
                        "status": "no_results",
                        "reused": True,
                        "candidate_count": prior.get("candidate_count", 0),
                        "candidates": prior.get("candidates", []),
                        "full_files": prior.get("full_files", []),
                        "chunk_ids": [],
                        "reason": prior.get("reason"),
                    }
                    return {
                        "active_static_notes": "The same lead and equivalent query previously returned no matching files.",
                        "exploration_graph": self._record_workspace_search_graph(state, observation),
                        "search_reused": True,
                        "pending_action": None,
                    }

        if state["repo_search_count"] >= MAX_REPO_SEARCHES:
            return {
                "active_static_notes": f"Workspace search limit ({MAX_REPO_SEARCHES}) reached; no additional search was run.",
                "warnings": [*state["warnings"], "Workspace search limit reached."],
                "pending_action": None,
            }

        self._emit_status("WORKSPACE_SEARCH", f"Searching the active workspace for: {query[:120]}.")
        result = self.workspace_search_provider.search_workspace(
            state["analysis_id"], query, reason, max_candidate_files=20, max_full_files=5,
            max_file_bytes=1024 * 1024, max_total_bytes=5 * 1024 * 1024,
        )
        if result is None:
            resumed = interrupt({
                "type": "SEARCH_WORKSPACE",
                "analysis_id": state["analysis_id"],
                "query": query,
                "lead_ids": lead_ids,
                "reason": reason,
                "limits": {
                    "max_candidate_files": 20,
                    "max_full_files": 5,
                    "max_file_bytes": 1024 * 1024,
                    "max_total_bytes": 5 * 1024 * 1024,
                },
            })
            if isinstance(resumed, WorkspaceSearchResult):
                result = resumed
            elif isinstance(resumed, Mapping):
                files = []
                for raw_file in resumed.get("files", []):
                    if not isinstance(raw_file, Mapping):
                        continue
                    files.append(WorkspaceSearchFile(
                        file_path=str(raw_file.get("file_path", "")),
                        content=str(raw_file.get("content", "")),
                        content_hash=str(raw_file.get("content_hash", "")),
                        snippets=list(raw_file.get("snippets", [])) if isinstance(raw_file.get("snippets"), list) else [],
                    ))
                candidates = []
                for raw_candidate in resumed.get("candidates", []):
                    if not isinstance(raw_candidate, Mapping):
                        continue
                    candidates.append(WorkspaceSearchCandidate(
                        file_path=str(raw_candidate.get("file_path", "")),
                        rank=int(raw_candidate.get("rank", 0) or 0),
                        score=float(raw_candidate.get("score", 0) or 0),
                        snippets=list(raw_candidate.get("snippets", [])) if isinstance(raw_candidate.get("snippets"), list) else [],
                        full_file_available=bool(raw_candidate.get("full_file_available", False)),
                        content_hash=raw_candidate.get("content_hash") if isinstance(raw_candidate.get("content_hash"), str) else None,
                        reason=raw_candidate.get("reason") if isinstance(raw_candidate.get("reason"), str) else None,
                    ))
                result = WorkspaceSearchResult(
                    status=resumed.get("status", "unavailable") if resumed.get("status") in {"ok", "no_results", "unavailable"} else "unavailable",
                    files=files,
                    reason=resumed.get("reason"),
                    candidate_count=int(resumed.get("candidate_count", len(files)) or 0),
                    candidates=candidates,
                    workspace_id=resumed.get("workspace_id") if isinstance(resumed.get("workspace_id"), str) else None,
                )
            else:
                result = WorkspaceSearchResult("unavailable", [], "Invalid workspace-search response.")

        if result.workspace_id is not None and result.workspace_id != state["workspace_id"]:
            result = WorkspaceSearchResult(
                status="unavailable", files=[], reason="Workspace-search response belongs to a different workspace.",
                workspace_id=result.workspace_id,
            )
        status = result.status
        files = result.files[:5]
        search_candidates = list(result.candidates or [])[:20]
        search_node_id = state["exploration_graph"][-1]["node_id"] if state["exploration_graph"] else None
        search_record_id = f"search_{state['repo_search_count'] + 1}"
        total_bytes = 0
        active_ids: list[str] = []
        anchor_ids = list(state["anchor_chunk_ids"])
        registry = dict(state["candidate_registry"])
        manifest = dict(state["snapshot_manifest"])
        processed_file_records: list[dict[str, str]] = []
        processed_chunks_by_path: dict[str, list[str]] = {}
        for candidate in search_candidates:
            candidate_path = normalize_cache_path(candidate.file_path)
            path_parts = candidate_path.split("/")
            candidate_hash = candidate.content_hash
            if (
                candidate_path and not candidate_path.startswith("/") and ":" not in path_parts[0]
                and all(part not in {"", ".", ".."} for part in path_parts)
                and isinstance(candidate_hash, str) and len(candidate_hash) == 64
                and all(char in "0123456789abcdefABCDEF" for char in candidate_hash)
            ):
                manifest[candidate_path] = candidate_hash.casefold()
        notes: list[str] = []
        next_depth = state["current_depth"] + 1
        if next_depth > state["effective_max_depth"]:
            return {
                "active_static_notes": "Workspace-search results were not processed because effective_max_depth was reached.",
                "warnings": [*state["warnings"], "Workspace search results exceeded effective depth."],
                "pending_action": None,
            }

        if status == "ok":
            for file_result in files:
                file_path = normalize_cache_path(file_result.file_path)
                content = file_result.content
                content_bytes = len(content.encode("utf-8", errors="replace"))
                path_parts = file_path.split("/")
                if (
                    not file_path or file_path.startswith("/") or ":" in path_parts[0]
                    or any(part in {"", ".", ".."} for part in path_parts)
                    or content_bytes > 1024 * 1024 or total_bytes + content_bytes > 5 * 1024 * 1024
                ):
                    notes.append(f"Skipped invalid or oversized search result `{file_path}`.")
                    continue
                actual_hash = compute_content_hash(content)
                if file_result.content_hash and file_result.content_hash.casefold() != actual_hash.casefold():
                    notes.append(f"Skipped stale or hash-mismatched search result `{file_path}`.")
                    continue
                total_bytes += content_bytes
                manifest[file_path] = actual_hash
                stage1, _ = self._process_file_to_store(
                    state["workspace_id"], state["session_id"], file_path, content,
                    f"{state['user_query']}\n{query}\n{reason}",
                )
                bundle = self.change2.run(stage1, file_path, content, state["user_query"])
                processed_file_records.append({"file_path": file_path, "content_hash": actual_hash})
                self._emit_status(
                    "CHANGE_2_STATIC_ANALYSIS",
                    f"Checked workspace-search result {file_path}: {len(bundle.static_findings)} finding(s).",
                )
                selected = list(bundle.context_chunks or stage1.candidates[:3])
                for chunk in selected:
                    if chunk.chunk_id not in active_ids:
                        active_ids.append(chunk.chunk_id)
                processed_chunks_by_path[file_path] = [chunk.chunk_id for chunk in selected]
                for anchor in bundle.anchors:
                    if anchor.chunk_id not in anchor_ids:
                        anchor_ids.append(anchor.chunk_id)
                if bundle.static_findings:
                    notes.append(bundle.render_static_notes())
                introduced_node = f"step_{len(state['exploration_graph'])}"
                for cand in bundle.available_dependencies:
                    if not cand.fetchable or cand.ambiguous or not cand.file_path:
                        continue
                    c_path = normalize_cache_path(cand.file_path)
                    key = _canon_key_str(c_path, cand.symbol, cand.line)
                    registry.setdefault(key, CandidateRecord(cand, introduced_node, next_depth).to_dict())

        active_ids = active_ids[:12]
        processed_paths = {item["file_path"] for item in processed_file_records}
        candidate_registry = dict(state.get("search_candidate_registry", {}))
        candidate_records = []
        for c in search_candidates:
            path = normalize_cache_path(c.file_path)
            parts = path.split("/")
            if not path or path.startswith("/") or ":" in parts[0] or any(part in {"", ".", ".."} for part in parts):
                continue
            digest = hashlib.sha256(f"{state['analysis_id']}\0{search_record_id}\0{path}".encode("utf-8")).hexdigest()[:16]
            candidate_id = f"sc_{digest}"
            is_supplied = path in processed_paths and bool(processed_chunks_by_path.get(path))
            has_advertised_source = bool(c.full_file_available)
            candidate_hash = next((item["content_hash"] for item in processed_file_records if item["file_path"] == path), c.content_hash)
            if not isinstance(candidate_hash, str) or len(candidate_hash) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in candidate_hash):
                candidate_hash = None
            status = "supplied" if is_supplied else ("unavailable" if has_advertised_source else "not_supplied")
            status_reason = None if is_supplied or status == "not_supplied" else (c.reason or "Complete search result could not be processed.")
            carried_chunk_ids: list[str] = []
            if status == "not_supplied":
                for prior in candidate_registry.values():
                    if (
                        prior.get("file_path") == path and prior.get("status") == "supplied"
                        and (candidate_hash is None or prior.get("content_hash") == candidate_hash)
                    ):
                        status = "supplied"
                        status_reason = None
                        candidate_hash = prior.get("content_hash") or candidate_hash
                        carried_chunk_ids = list(prior.get("chunk_ids", []))
                        break
                if status == "not_supplied":
                    cached_hash = manifest.get(path)
                    if cached_hash and (candidate_hash is None or cached_hash == candidate_hash):
                        cached_entries = self.chunk_store.get_file_chunks(
                            state["workspace_id"], state["session_id"], path, cached_hash,
                        )
                        cached_ids = [entry.chunk.chunk_id for entry in cached_entries]
                        if cached_ids:
                            status = "supplied"
                            status_reason = None
                            candidate_hash = cached_hash
                            processed_chunks_by_path[path] = cached_ids[:100]
            record = {
                "analysis_id": state["analysis_id"],
                "workspace_id": state["workspace_id"],
                "candidate_id": candidate_id,
                "file_path": path,
                "search_record_id": search_record_id,
                "search_node_id": search_node_id,
                "lead_ids": list(dict.fromkeys(lead_ids)),
                "rank": c.rank,
                "score": c.score,
                "reason": (c.reason or "workspace search match")[:240],
                "snippets": [str(item)[:240] for item in c.snippets[:3]],
                "content_hash": candidate_hash,
                "status": status,
                "status_reason": status_reason,
                "introduced_depth": next_depth,
                "chunk_ids": processed_chunks_by_path.get(path, carried_chunk_ids),
            }
            candidate_registry[candidate_id] = record
            candidate_records.append({
                "candidate_id": candidate_id, "file_path": path, "rank": c.rank, "score": c.score,
                "full_file_available": is_supplied, "content_hash": candidate_hash, "status": status,
                "status_reason": status_reason, "lead_ids": list(dict.fromkeys(lead_ids)),
                "snippets": [str(item)[:240] for item in c.snippets[:3]],
                "reason": status_reason or c.reason,
            })
        if status == "ok" and active_ids:
            self._emit_status("WORKSPACE_SEARCH", f"Processed {len(files)} full-file search result(s); selected {len(active_ids)} code chunk(s).")
            full_file_records = processed_file_records
            observation = {
                "status": "ok",
                "query": query[:300],
                "lead_ids": lead_ids,
                "reused": False,
                "candidate_count": result.candidate_count,
                "search_record_id": search_record_id,
                "candidates": candidate_records,
                "full_files": full_file_records,
                "chunk_ids": active_ids,
            }
            new_record = {
                "normalized_query": normalized_query,
                "tokens": sorted(query_tokens),
                "lead_ids": lead_ids,
                "workspace_id": state["workspace_id"],
                "chunk_ids": active_ids,
                "file_paths": list(dict.fromkeys([c["file_path"] for c in candidate_records] + [item["file_path"] for item in full_file_records])),
                "content_hashes": {
                    **{item["file_path"]: item["content_hash"] for item in full_file_records},
                    **{c["file_path"]: c["content_hash"] for c in candidate_records if c.get("content_hash")},
                },
                "full_files": full_file_records,
                "candidates": candidate_records,
                "candidate_count": result.candidate_count,
                "search_record_id": search_record_id,
                "graph_node_id": search_node_id,
                "status": "ok",
            }
            search_history = [*state["search_history"], new_record]
            static_notes = "\n".join(notes) or f"Workspace search processed {len(files)} matching file(s)."
            return {
                "active_chunk_ids": active_ids,
                "anchor_chunk_ids": anchor_ids,
                "candidate_registry": registry,
                "search_candidate_registry": candidate_registry,
                "snapshot_manifest": manifest,
                "exploration_graph": self._record_workspace_search_graph(state, observation),
                "current_depth": next_depth,
                "current_parent_node_id": search_node_id,
                "current_requested_from_node_id": state["exploration_graph"][-1]["node_id"],
                "current_direction": NodeDirection.CALLEE.value,
                "active_static_notes": static_notes,
                "search_history": search_history,
                "repo_search_count": state["repo_search_count"] + 1,
                "pending_action": None,
            }

        outcome_status = status
        if status == "ok":
            outcome_status = "no_results"
            reason_text = result.reason or "Matching files were returned, but none produced usable parsed source chunks."
        else:
            reason_text = result.reason or (
                "No useful matching source files were found." if status == "no_results"
                else "Workspace search was unavailable."
            )
        self._emit_status("WORKSPACE_SEARCH", reason_text)
        observation = {
            "status": outcome_status,
            "reused": False,
            "candidate_count": result.candidate_count,
            "search_record_id": search_record_id,
            "query": query[:300],
            "lead_ids": lead_ids,
            "candidates": candidate_records,
            "full_files": processed_file_records,
            "chunk_ids": [],
            "reason": reason_text,
        }
        record = {
            "normalized_query": normalized_query, "tokens": sorted(query_tokens), "lead_ids": lead_ids,
            "workspace_id": state["workspace_id"],
            "chunk_ids": [], "file_paths": list(dict.fromkeys([c["file_path"] for c in candidate_records] + [item["file_path"] for item in processed_file_records])),
            "content_hashes": {
                **{c["file_path"]: c["content_hash"] for c in candidate_records if c.get("content_hash")},
                **{item["file_path"]: item["content_hash"] for item in processed_file_records},
            },
            "full_files": processed_file_records, "candidates": candidate_records, "candidate_count": result.candidate_count,
            "graph_node_id": search_node_id, "status": outcome_status, "reason": reason_text,
        }
        return {
            "active_static_notes": f"Workspace search {outcome_status}: {reason_text}",
            "snapshot_manifest": manifest,
            "search_candidate_registry": candidate_registry,
            "exploration_graph": self._record_workspace_search_graph(state, observation),
            "search_history": [*state["search_history"], record],
            "repo_search_count": state["repo_search_count"] + 1,
            "warnings": [*state["warnings"], f"Workspace search {status}: {reason_text}"],
            "pending_action": None,
        }

    @staticmethod
    def _record_candidate_fetch_graph(state: InvestigationState, outcome: Mapping[str, Any]) -> list[dict[str, Any]]:
        graph = list(state["exploration_graph"])
        if not graph:
            return graph
        node = GraphNode.from_dict(graph[-1])
        node.action_taken = {**node.action_taken, "candidate_fetch_result": dict(outcome)}
        chunk_ids = outcome.get("chunk_ids", [])
        if isinstance(chunk_ids, list):
            node.chunk_ids = list(dict.fromkeys([*node.chunk_ids, *chunk_ids]))
        graph[-1] = node.to_dict()
        return graph

    @staticmethod
    def _update_candidate_search_history(
        history: Sequence[Mapping[str, Any]], candidate_id: str, status: str,
        status_reason: str | None, content_hash: str | None, chunk_ids: Sequence[str],
        related_candidate_ids: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        candidate_ids = {candidate_id, *related_candidate_ids}
        updated = []
        for raw in history:
            record = dict(raw)
            candidates = []
            for item in record.get("candidates", []):
                entry = dict(item)
                if entry.get("candidate_id") in candidate_ids:
                    entry.update({
                        "status": status,
                        "status_reason": status_reason,
                        "fetch_content_hash": content_hash,
                        "chunk_ids": list(chunk_ids),
                        "full_file_available": status == "supplied",
                    })
                    if status == "supplied" and content_hash:
                        entry["content_hash"] = content_hash
                        record.setdefault("content_hashes", {})[entry["file_path"]] = content_hash
                        full_files = [
                            dict(full) for full in record.get("full_files", [])
                            if full.get("file_path") != entry["file_path"]
                        ]
                        full_files.append({"file_path": entry["file_path"], "content_hash": content_hash})
                        record["full_files"] = full_files
                candidates.append(entry)
            record["candidates"] = candidates
            updated.append(record)
        return updated

    def _node_fetch_search_candidate(self, state: InvestigationState) -> dict[str, Any]:
        action = state["pending_action"] or {}
        candidate_id = str(action.get("candidate_id", ""))
        registry = dict(state.get("search_candidate_registry", {}))
        candidate = dict(registry[candidate_id])
        file_path = normalize_cache_path(str(candidate["file_path"]))
        related_candidate_ids = [
            other_id for other_id, other in registry.items()
            if other.get("file_path") == file_path
            and other.get("content_hash") == candidate.get("content_hash")
        ]
        reason = str(action.get("reason", ""))
        self._emit_status("TARGETED_CANDIDATE_FETCH", f"Fetching workspace-search candidate {file_path}.")

        try:
            provided = self.file_provider.get_file(state["analysis_id"], file_path, reason)
        except Exception as exc:
            provided = LocalFileResult(file_path, "unavailable", reason=f"Local file provider failed ({type(exc).__name__}).")
        if provided is None:
            resumed = interrupt({
                "type": "REQUEST_LOCAL_FILE",
                "analysis_id": state["analysis_id"],
                "file_path": file_path,
                "reason": reason,
            })
            if isinstance(resumed, LocalFileResult):
                provided = resumed
            elif isinstance(resumed, Mapping):
                provided = LocalFileResult(
                    file_path=normalize_cache_path(str(resumed.get("file_path", file_path))),
                    status="ok" if resumed.get("status") == "ok" else "unavailable",
                    content=resumed.get("content") if isinstance(resumed.get("content"), str) else None,
                    content_hash=resumed.get("content_hash") if isinstance(resumed.get("content_hash"), str) else None,
                    reason=resumed.get("reason") if isinstance(resumed.get("reason"), str) else None,
                )
            else:
                provided = LocalFileResult(file_path, "unavailable", reason="Invalid local-file response.")

        failure = None
        actual_hash = None
        content = provided.content
        if provided.status != "ok" or content is None:
            failure = provided.reason or "The workspace file is unavailable or unreadable."
        elif normalize_cache_path(provided.file_path) != file_path:
            failure = "The extension returned a different file path than the offered candidate."
        elif "\x00" in content:
            failure = "The candidate appears to be binary or malformed text."
        else:
            try:
                content_bytes = content.encode("utf-8", errors="strict")
            except UnicodeEncodeError:
                failure = "The candidate contains malformed text encoding."
                content_bytes = b""
            if failure is None and len(content_bytes) > 1024 * 1024:
                failure = "The candidate exceeds the 1 MiB complete-file limit."
            actual_hash = compute_content_hash(content) if failure is None else None
            if failure is None and provided.content_hash and provided.content_hash.casefold() != actual_hash.casefold():
                failure = "The extension response content hash did not match the returned source."
            elif failure is None and candidate.get("content_hash") and candidate["content_hash"].casefold() != actual_hash.casefold():
                failure = "The file changed after workspace search; candidate marked stale."

        attempts = int(state.get("targeted_fetch_count", 0)) + 1
        requesting_node = state["exploration_graph"][-1]["node_id"] if state["exploration_graph"] else None
        outcome_status = "stale" if failure and "changed after workspace search" in failure else "unavailable"
        if failure:
            for related_id in [candidate_id, *related_candidate_ids]:
                sibling = dict(registry[related_id])
                sibling.update({"status": outcome_status, "status_reason": failure})
                if actual_hash:
                    sibling["fetch_content_hash"] = actual_hash
                registry[related_id] = sibling
            outcome = {
                "candidate_id": candidate_id, "status": outcome_status, "file_path": file_path,
                "content_hash": actual_hash or candidate.get("content_hash"), "lead_ids": action.get("lead_ids", []),
                "reason": failure, "chunk_ids": [],
            }
            self._emit_status("TARGETED_CANDIDATE_FETCH", f"Candidate {file_path} {outcome_status}: {failure}")
            failed_manifest = dict(state["snapshot_manifest"])
            if outcome_status == "stale" and actual_hash:
                failed_manifest[file_path] = actual_hash
            return {
                "search_candidate_registry": registry,
                "targeted_fetch_count": attempts,
                "search_history": self._update_candidate_search_history(
                    state.get("search_history", []), candidate_id, outcome_status, failure,
                    actual_hash, [],
                    related_candidate_ids,
                ),
                "exploration_graph": self._record_candidate_fetch_graph(state, outcome),
                "snapshot_manifest": failed_manifest,
                "active_static_notes": f"Workspace-search candidate `{file_path}` {outcome_status}: {failure}",
                "pending_action": None,
            }

        assert content is not None and actual_hash is not None
        new_depth = int(candidate["introduced_depth"]) + 1
        manifest = dict(state["snapshot_manifest"])
        manifest[file_path] = actual_hash
        requested_leads = set(action.get("lead_ids", []))
        lead_focus = "\n".join(
            f"{lead.get('description', '')} {lead.get('next_question') or ''}"
            for lead in state.get("active_ledger", []) if lead.get("lead_id") in requested_leads
        )
        focused_query = f"{state['user_query']}\n{reason}\n{lead_focus}"[:4000]
        try:
            stage1, _ = self._process_file_to_store(
                state["workspace_id"], state["session_id"], file_path, content,
                focused_query,
            )
            bundle = self.change2.run(stage1, file_path, content, focused_query)
        except Exception as exc:
            failure = f"Complete source could not be processed ({type(exc).__name__})."
            for related_id in [candidate_id, *related_candidate_ids]:
                sibling = dict(registry[related_id])
                sibling.update({"status": "unavailable", "status_reason": failure, "fetch_content_hash": actual_hash})
                registry[related_id] = sibling
            outcome = {
                "candidate_id": candidate_id, "status": "unavailable", "file_path": file_path,
                "content_hash": actual_hash, "lead_ids": action.get("lead_ids", []),
                "reason": failure, "chunk_ids": [],
            }
            self._emit_status("TARGETED_CANDIDATE_FETCH", f"Candidate {file_path} unavailable: {failure}")
            return {
                "search_candidate_registry": registry,
                "targeted_fetch_count": attempts,
                "search_history": self._update_candidate_search_history(
                    state.get("search_history", []), candidate_id, "unavailable", failure, actual_hash, [],
                    related_candidate_ids,
                ),
                "exploration_graph": self._record_candidate_fetch_graph(state, outcome),
                "active_static_notes": f"Workspace-search candidate `{file_path}` unavailable: {failure}",
                "pending_action": None,
            }
        active_chunks = list(bundle.context_chunks or stage1.candidates[:3])
        active_ids = list(dict.fromkeys(chunk.chunk_id for chunk in active_chunks))[:12]
        if not active_ids:
            failure = "The complete file was read but produced no usable source chunks."
            for related_id in [candidate_id, *related_candidate_ids]:
                sibling = dict(registry[related_id])
                sibling.update({"status": "unavailable", "status_reason": failure, "fetch_content_hash": actual_hash})
                registry[related_id] = sibling
            outcome = {
                "candidate_id": candidate_id, "status": "unavailable", "file_path": file_path,
                "content_hash": actual_hash, "lead_ids": action.get("lead_ids", []),
                "reason": failure, "chunk_ids": [],
            }
            return {
                "search_candidate_registry": registry,
                "targeted_fetch_count": attempts,
                "search_history": self._update_candidate_search_history(
                    state.get("search_history", []), candidate_id, "unavailable", failure, actual_hash, [],
                    related_candidate_ids,
                ),
                "exploration_graph": self._record_candidate_fetch_graph(state, outcome),
                "active_static_notes": f"Workspace-search candidate `{file_path}` unavailable: {failure}",
                "pending_action": None,
            }

        candidate.update({
            "status": "supplied", "status_reason": None, "content_hash": actual_hash,
            "chunk_ids": active_ids,
        })
        registry[candidate_id] = candidate
        for other_id, other in list(registry.items()):
            if other_id != candidate_id and other.get("file_path") == file_path and (
                not other.get("content_hash") or other.get("content_hash") == actual_hash
            ):
                registry[other_id] = {
                    **other, "status": "supplied", "status_reason": None,
                    "content_hash": actual_hash, "chunk_ids": active_ids,
                }
        dependency_registry = dict(state["candidate_registry"])
        next_node_id = f"step_{len(state['exploration_graph'])}"
        for dep in bundle.available_dependencies:
            if not dep.fetchable or dep.ambiguous or not dep.file_path:
                continue
            dep_path = normalize_cache_path(dep.file_path)
            key = _canon_key_str(dep_path, dep.symbol, dep.line)
            dependency_registry.setdefault(key, CandidateRecord(dep, next_node_id, new_depth).to_dict())
        outcome = {
            "candidate_id": candidate_id, "status": "supplied", "file_path": file_path,
            "content_hash": actual_hash, "lead_ids": action.get("lead_ids", []),
            "reason": reason[:240], "chunk_ids": active_ids,
        }
        self._emit_status("TARGETED_CANDIDATE_FETCH", f"Processed complete candidate source {file_path} ({len(active_ids)} active chunk(s)).")
        notes = bundle.render_static_notes() or f"Processed complete workspace-search candidate `{file_path}`; hash={actual_hash}."
        return {
            "active_chunk_ids": active_ids,
            "anchor_chunk_ids": list(dict.fromkeys([*state["anchor_chunk_ids"], *(c.chunk_id for c in bundle.anchors)])),
            "candidate_registry": dependency_registry,
            "search_candidate_registry": registry,
            "targeted_fetch_count": attempts,
            "search_history": self._update_candidate_search_history(
                state.get("search_history", []), candidate_id, "supplied", None, actual_hash, active_ids,
                related_candidate_ids,
            ),
            "snapshot_manifest": manifest,
            "current_depth": new_depth,
            "current_parent_node_id": candidate.get("search_node_id"),
            "current_requested_from_node_id": requesting_node,
            "current_direction": NodeDirection.CALLEE.value,
            "active_static_notes": notes,
            "exploration_graph": self._record_candidate_fetch_graph(state, outcome),
            "pending_action": None,
        }

    def _node_fetch_dependency(self, state: InvestigationState) -> dict[str, Any]:
        action = state["pending_action"] or {}
        symbol = str(action["symbol"])
        file_path = normalize_cache_path(str(action["file_path"]))
        line = action.get("line")
        reason = str(action.get("reason", ""))
        canon_key = _canon_key_str(file_path, symbol, line)
        record = CandidateRecord.from_dict(state["candidate_registry"][canon_key])
        requesting_node = state["exploration_graph"][-1]["node_id"]
        new_visited = [*state["visited_dependencies"], [file_path, symbol, line]]
        new_depth = record.introduced_depth + 1
        self._emit_status("DEPENDENCY", f"Fetching requested dependency {symbol} from {file_path}:{line or '?'}.")

        if record.candidate.dependency_type == DependencyType.SAME_FILE:
            # Resolve from target file entries already in ChunkStore.
            target_hash = state["snapshot_manifest"].get(file_path, "")
            file_entries = self.chunk_store.get_file_chunks(
                state["workspace_id"], state["session_id"], file_path, target_hash
            )
            matching = [
                e.chunk for e in file_entries
                if line is not None and e.chunk.start_line <= line <= e.chunk.end_line
            ]
            if not matching:
                self._emit_status("DEPENDENCY", f"Dependency {symbol} was unavailable in the chunk cache.")
                return {
                    "visited_dependencies": new_visited,
                    "hops_used": state["hops_used"] + 1,
                    "active_static_notes": f"Same-file dependency {symbol} at {file_path}:{line} was unavailable in chunk store.",
                    "pending_action": None,
                    "warnings": [*state["warnings"], f"Unavailable same-file dependency {symbol}."],
                }
            parent_id = matching[0].parent_chunk_id
            group_ids = [
                e.chunk.chunk_id for e in file_entries if e.chunk.parent_chunk_id == parent_id
            ]
            self._emit_status("DEPENDENCY", f"Resolved {symbol} from {file_path}:{line} in cached source chunks.")
            return {
                "active_chunk_ids": group_ids,
                "visited_dependencies": new_visited,
                "hops_used": state["hops_used"] + 1,
                "current_depth": new_depth,
                "current_parent_node_id": record.introduced_by_node_id,
                "current_requested_from_node_id": requesting_node,
                "current_direction": NodeDirection.CALLEE.value,
                "active_static_notes": f"Fetched same-file dependency `{symbol}` at {file_path}:{line}.",
                "pending_action": None,
            }

        # Cross-file dependency: call provider or LangGraph interrupt() for async WebSocket resume.
        provided = self.file_provider.get_file(state["analysis_id"], file_path, reason)
        if provided is None:
            resumed = interrupt({
                "type": "REQUEST_LOCAL_FILE",
                "analysis_id": state["analysis_id"],
                "file_path": file_path,
                "reason": reason,
            })
            if isinstance(resumed, LocalFileResult):
                provided = resumed
            elif isinstance(resumed, Mapping):
                provided = LocalFileResult(
                    file_path=normalize_cache_path(str(resumed.get("file_path", file_path))),
                    status="ok" if resumed.get("status") == "ok" else "unavailable",
                    content=resumed.get("content"),
                    content_hash=resumed.get("content_hash"),
                    reason=resumed.get("reason"),
                )
            else:
                provided = LocalFileResult(file_path, "unavailable", reason="Invalid resume payload.")

        if provided.status != "ok" or provided.content is None:
            self._emit_status("DEPENDENCY", f"Dependency {symbol} was unavailable; continuing with remaining context.")
            return {
                "visited_dependencies": new_visited,
                "hops_used": state["hops_used"] + 1,
                "active_static_notes": f"Requested cross-file dependency `{symbol}` ({file_path}) is unavailable: {provided.reason or 'unavailable'}.",
                "pending_action": None,
                "warnings": [*state["warnings"], f"Unavailable cross-file dependency {file_path}."],
            }

        content_hash = provided.content_hash or compute_content_hash(provided.content)
        manifest = dict(state["snapshot_manifest"])
        manifest[file_path] = content_hash

        stage1, _ = self._process_file_to_store(
            state["workspace_id"],
            state["session_id"],
            file_path,
            provided.content,
            state["user_query"],
            focus_line=line,
        )
        self._emit_status("CHANGE_2_STATIC_ANALYSIS", f"Checking retrieved code and required sibling context in {file_path}.")
        bundle = self.change2.run(
            stage1,
            file_path,
            provided.content,
            state["user_query"],
            cursor_line=line,
        )
        self._emit_status(
            "CHANGE_2_STATIC_ANALYSIS",
            f"Dependency checks complete: {len(bundle.static_findings)} finding(s), "
            f"{len(bundle.available_dependencies)} further candidate(s).",
        )
        if line is not None:
            line_matches = [
                c for c in stage1.chunking.chunks if c.start_line <= line <= c.end_line
            ]
            if line_matches:
                active_chunks = list({c.chunk_id: c for c in [*line_matches, *bundle.context_chunks]}.values())
            else:
                active_chunks = bundle.context_chunks
        else:
            active_chunks = bundle.context_chunks
        active_ids = [c.chunk_id for c in active_chunks] or [c.chunk_id for c in stage1.chunking.chunks[:2]]

        next_node_id = f"step_{len(state['exploration_graph'])}"
        registry = dict(state["candidate_registry"])
        for cand in bundle.available_dependencies:
            if not cand.fetchable or cand.ambiguous or not cand.file_path:
                continue
            c_path = normalize_cache_path(cand.file_path)
            ckey = _canon_key_str(c_path, cand.symbol, cand.line)
            if ckey not in registry:
                registry[ckey] = CandidateRecord(cand, next_node_id, new_depth).to_dict()

        direction = (
            NodeDirection.CALLER_FRAME.value
            if record.candidate.source == "error_log_frame"
            else NodeDirection.CALLEE.value
        )
        notes = bundle.render_static_notes() or f"Fetched cross-file dependency `{symbol}` from {file_path}."
        return {
            "active_chunk_ids": active_ids,
            "anchor_chunk_ids": list(dict.fromkeys([*state["anchor_chunk_ids"], *(c.chunk_id for c in bundle.anchors)])),
            "candidate_registry": registry,
            "visited_dependencies": new_visited,
            "hops_used": state["hops_used"] + 1,
            "current_depth": new_depth,
            "current_parent_node_id": record.introduced_by_node_id,
            "current_requested_from_node_id": requesting_node,
            "current_direction": direction,
            "active_static_notes": notes,
            "snapshot_manifest": manifest,
            "pending_action": None,
        }

    @staticmethod
    def _route_after_reasoning(state: InvestigationState) -> str:
        if state.get("validation_error") and not state.get("retry_used"):
            return "validation_retry"
        if state.get("terminal_result") is not None:
            return END
        action = (state.get("pending_action") or {}).get("action")
        if action == "FETCH_SEARCH_CANDIDATE":
            return "fetch_search_candidate_node"
        if action == "FETCH_DEPENDENCY":
            return "fetch_dependency_node"
        if action == "RECALL_CACHE":
            return "recall_cache_node"
        if action == "SEARCH_REPOSITORY":
            return "workspace_search_node"
        return END

    @staticmethod
    def _route_after_retry(state: InvestigationState) -> str:
        if state.get("terminal_result") is not None:
            return END
        action = (state.get("pending_action") or {}).get("action")
        if action == "FETCH_SEARCH_CANDIDATE":
            return "fetch_search_candidate_node"
        if action == "FETCH_DEPENDENCY":
            return "fetch_dependency_node"
        if action == "RECALL_CACHE":
            return "recall_cache_node"
        if action == "SEARCH_REPOSITORY":
            return "workspace_search_node"
        return END

    def _build_graph(self):
        builder = StateGraph(InvestigationState)
        builder.add_node("llm_reasoning", self._node_llm_reasoning)
        builder.add_node("validation_retry", self._node_validation_retry)
        builder.add_node("recall_cache_node", self._node_recall_cache)
        builder.add_node("fetch_dependency_node", self._node_fetch_dependency)
        builder.add_node("fetch_search_candidate_node", self._node_fetch_search_candidate)
        builder.add_node("workspace_search_node", self._node_search_workspace)

        builder.add_edge(START, "llm_reasoning")
        builder.add_conditional_edges(
            "llm_reasoning",
            self._route_after_reasoning,
            {
                "validation_retry": "validation_retry",
                "fetch_dependency_node": "fetch_dependency_node",
                "fetch_search_candidate_node": "fetch_search_candidate_node",
                "recall_cache_node": "recall_cache_node",
                "workspace_search_node": "workspace_search_node",
                END: END,
            },
        )
        builder.add_conditional_edges(
            "validation_retry",
            self._route_after_retry,
            {
                "fetch_dependency_node": "fetch_dependency_node",
                "fetch_search_candidate_node": "fetch_search_candidate_node",
                "recall_cache_node": "recall_cache_node",
                "workspace_search_node": "workspace_search_node",
                END: END,
            },
        )
        builder.add_edge("recall_cache_node", "llm_reasoning")
        builder.add_edge("fetch_dependency_node", "llm_reasoning")
        builder.add_edge("fetch_search_candidate_node", "llm_reasoning")
        builder.add_edge("workspace_search_node", "llm_reasoning")
        return builder.compile(checkpointer=self.checkpointer)

    def build_initial_state(
        self,
        session_id: str,
        analysis_id: str,
        workspace_id: str,
        file_path: str,
        source_text: str,
        user_query: str,
        user_max_depth: int = 3,
        llm_model: str = "gemini-3.8-flash",
        raw_error_log: str | None = None,
        error_source: str = "manual_paste",
        cursor_line: int | None = None,
        selected_span: tuple[int, int] | None = None,
    ) -> InvestigationState:
        norm_path = normalize_cache_path(file_path)
        parsed_err: ParsedErrorContext | None = parse_error_log(
            raw_error_log,
            norm_path,
            count_gemini_tokens=self.count_gemini_tokens,
            source=error_source,
        )
        error_terms = parsed_err.bm25_error_terms if parsed_err is not None else ()
        stage1, content_hash = self._process_file_to_store(
            workspace_id,
            session_id,
            norm_path,
            source_text,
            user_query,
            error_terms=error_terms,
            focus_line=cursor_line,
        )
        self._emit_status(
            "CHANGE_2_STATIC_ANALYSIS",
            f"Checking retrieved code and required sibling context in {norm_path}.",
        )
        bundle = self.change2.run(
            stage1,
            norm_path,
            source_text,
            user_query,
            cursor_line=cursor_line,
            selected_span=selected_span,
            error_context=parsed_err,
            model_input_limit=self.model_input_limit,
        )
        self._emit_status(
            "CHANGE_2_STATIC_ANALYSIS",
            f"Static checks complete: {len(bundle.static_findings)} finding(s), "
            f"{len(bundle.stitched_views)} stitched view(s), {len(bundle.available_dependencies)} dependency candidate(s).",
        )
        effective_depth = compute_effective_max_depth(user_max_depth)
        max_turns = compute_max_total_turns(effective_depth)

        registry: dict[str, dict[str, Any]] = {}
        for cand in bundle.available_dependencies:
            if not cand.fetchable or cand.ambiguous or not cand.file_path:
                continue
            c_path = normalize_cache_path(cand.file_path)
            ckey = _canon_key_str(c_path, cand.symbol, cand.line)
            registry[ckey] = CandidateRecord(cand, "step_0", 0).to_dict()

        error_anchor: dict[str, Any] | None = None
        if parsed_err is not None:
            target_sites = [
                f"{f.file_path}:{f.line}" + (f" in `{f.symbol}`" if f.symbol else "")
                for f in parsed_err.frames
                if f.path_status == PathStatus.TARGET_FILE
            ]
            error_anchor = {
                "error_type": parsed_err.error_type,
                "error_message": parsed_err.error_message,
                "target_sites": target_sites,
                "rendered_layer0": render_error_context(parsed_err),
            }

        # Retrieval actions must be tied to a lead. Seed one grounded, medium-
        # importance lead so a first-turn fetch/search has a valid investigation
        # target even when the user supplied only a natural-language query.
        initial_lead = {
            "lead_id": "L1",
            "importance": "high" if parsed_err is not None else "medium",
            "confidence": "observed",
            "status": "open",
            "description": (
                f"Investigate {parsed_err.error_type or 'the reported error'}: "
                f"{parsed_err.error_message or user_query}"[:500]
                if parsed_err is not None else f"Investigate the requested behavior: {user_query}"[:500]
            ),
            "evidence_refs": [{"source_type": "error_context" if parsed_err is not None else "user_query"}],
            "next_question": "Which supplied implementation path explains the reported behavior?",
        }
        initial_ledger_history = [{
            "graph_step": 0,
            "operation": "SEED",
            **initial_lead,
        }]

        return {
            "session_id": session_id,
            "analysis_id": analysis_id,
            "workspace_id": workspace_id,
            "user_query": user_query,
            "target_file_path": norm_path,
            "target_file_line_count": len(source_text.splitlines()),
            "exploration_graph": [],
            "overall_summary": "Investigation started; evidence and open leads will be summarized as analysis proceeds.",
            "active_ledger": [initial_lead],
            "ledger_history": initial_ledger_history,
            "next_lead_number": 2,
            "active_chunk_ids": [c.chunk_id for c in bundle.context_chunks],
            "anchor_chunk_ids": [c.chunk_id for c in bundle.anchors],
            "target_anchor_chunk_ids": [c.chunk_id for c in bundle.anchors],
            "chunk_origin_node": {},
            "chunk_origin_depth": {},
            "candidate_registry": registry,
            "visited_dependencies": [],
            "recallable_chunk_ids": [],
            "recalled_chunk_ids": [],
            "recall_count": 0,
            "search_history": [],
            "search_candidate_registry": {},
            "offered_search_candidate_ids": [],
            "targeted_fetch_count": 0,
            "repo_search_count": 0,
            "stopping_guard_retry_used": False,
            "turn_count": 0,
            "llm_call_count": 0,
            "hops_used": 0,
            "effective_max_depth": effective_depth,
            "max_total_turns": max_turns,
            "current_depth": 0,
            "current_parent_node_id": None,
            "current_requested_from_node_id": None,
            "current_direction": NodeDirection.INITIAL.value,
            "active_static_notes": bundle.render_static_notes(),
            "snapshot_manifest": {norm_path: content_hash},
            # Never store API keys in LangGraph state or checkpoints.
            "llm_config": {"provider": "gemini", "model": llm_model},
            "error_anchor": error_anchor,
            "pending_action": None,
            "validation_error": None,
            "rejected_drafts": [],
            "retry_used": False,
            "terminal_result": None,
            "warnings": list(bundle.warnings),
        }

    def run(
        self,
        session_id: str,
        analysis_id: str,
        workspace_id: str,
        file_path: str,
        source_text: str,
        user_query: str,
        user_max_depth: int = 3,
        llm_model: str = "gemini-3.8-flash",
        raw_error_log: str | None = None,
        error_source: str = "manual_paste",
        cursor_line: int | None = None,
        selected_span: tuple[int, int] | None = None,
        cleanup_on_finish: bool = True,
    ) -> AnalysisRunResult:
        initial = self.build_initial_state(
            session_id=session_id,
            analysis_id=analysis_id,
            workspace_id=workspace_id,
            file_path=file_path,
            source_text=source_text,
            user_query=user_query,
            user_max_depth=user_max_depth,
            llm_model=llm_model,
            raw_error_log=raw_error_log,
            error_source=error_source,
            cursor_line=cursor_line,
            selected_span=selected_span,
        )
        config = {"configurable": {"thread_id": analysis_id}}
        final_state = self.graph.invoke(initial, config=config)
        return self._to_run_result(analysis_id, final_state, cleanup_on_finish)

    def resume(self, analysis_id: str, file_result: LocalFileResult,
               cleanup_on_finish: bool = True) -> AnalysisRunResult:
        config = {"configurable": {"thread_id": analysis_id}}
        final_state = self.graph.invoke(Command(resume=file_result), config=config)
        return self._to_run_result(analysis_id, final_state, cleanup_on_finish)

    def _to_run_result(self, analysis_id: str, state: Mapping[str, Any],
                       cleanup_on_finish: bool) -> AnalysisRunResult:
        interrupts = state.get("__interrupt__")
        if interrupts:
            first = interrupts[0]
            payload = getattr(first, "value", first)
            return AnalysisRunResult(
                analysis_id=analysis_id,
                terminal_action={},
                exploration_graph=[GraphNode.from_dict(n) for n in state.get("exploration_graph", [])],
                warnings=list(state.get("warnings", [])),
                interrupted=True,
                interrupt_payload=payload if isinstance(payload, dict) else {"value": payload},
                overall_summary=str(state.get("overall_summary", "")),
                active_ledger=list(state.get("active_ledger", [])),
                rejected_drafts=list(state.get("rejected_drafts", [])),
            )
        if cleanup_on_finish:
            self.cleanup_thread(analysis_id)
        return AnalysisRunResult(
            analysis_id=analysis_id,
            terminal_action=dict(state.get("terminal_result") or {}),
            exploration_graph=[GraphNode.from_dict(n) for n in state.get("exploration_graph", [])],
            warnings=list(state.get("warnings", [])),
            interrupted=False,
            overall_summary=str(state.get("overall_summary", "")),
            active_ledger=list(state.get("active_ledger", [])),
            rejected_drafts=list(state.get("rejected_drafts", [])),
        )

    def cleanup_thread(self, analysis_id: str) -> None:
        delete_fn = getattr(self.checkpointer, "delete_thread", None)
        if callable(delete_fn):
            delete_fn(analysis_id)
        elif hasattr(self.checkpointer, "storage") and isinstance(self.checkpointer.storage, dict):
            self.checkpointer.storage.pop(analysis_id, None)
