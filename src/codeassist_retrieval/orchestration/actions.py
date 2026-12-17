from __future__ import annotations

from typing import Any, Collection, Mapping, Sequence

from ..analysis.context_builder import _normalize_path
from ..analysis.context_models import ActionValidationError, MAX_HOPS
from .graph_models import CandidateRecord, MAX_ACTIVE_LEADS, MAX_CACHE_RECALLS, MAX_REPO_SEARCHES, canonical_dependency_key


def change4_action_schema(
    allow_fetch: bool = True,
    allow_recall: bool = True,
    allow_search: bool = False,
    candidate_ids: Sequence[str] = (),
    recallable_ids: Sequence[str] = (),
    allowed_lead_ids: Sequence[str] = (),
    allow_incomplete: bool = True,
    search_candidate_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Build Gemini's compact response envelope; validate payload in Python."""
    allowed_actions: list[str] = []
    if allow_fetch and candidate_ids:
        allowed_actions.append("FETCH_DEPENDENCY")
    if allow_recall and recallable_ids:
        allowed_actions.append("RECALL_CACHE")
    if allow_search:
        allowed_actions.append("SEARCH_REPOSITORY")
    if search_candidate_ids:
        allowed_actions.append("FETCH_SEARCH_CANDIDATE")
    allowed_actions.extend(["REPORT_BUG", "REPORT_NO_BUG"])
    if allow_incomplete:
        allowed_actions.append("ANALYSIS_INCOMPLETE")

    return {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": allowed_actions},
            "step_summary": {"type": "string"},
            "payload": {"type": "object", "additionalProperties": True},
        },
        "required": ["action", "step_summary", "payload"],
        "additionalProperties": False,
    }


def normalize_change7_envelope(response: Mapping[str, Any]) -> dict[str, Any]:
    """Unwrap the fixed provider envelope without discarding payload values."""
    if not isinstance(response, Mapping):
        raise ActionValidationError("Gemini response envelope must be an object")
    required = {"action", "step_summary", "payload"}
    if set(response) != required:
        raise ActionValidationError("Gemini response envelope must contain exactly action, step_summary, and payload")
    if not isinstance(response.get("action"), str):
        raise ActionValidationError("Envelope action must be a string")
    if not isinstance(response.get("step_summary"), str):
        raise ActionValidationError("Envelope step_summary must be a string")
    payload = response.get("payload")
    if not isinstance(payload, Mapping):
        raise ActionValidationError("Envelope payload must be an object")
    reserved = {"action", "step_summary", "payload"}.intersection(payload)
    if reserved:
        raise ActionValidationError(f"Envelope payload contains reserved key(s): {', '.join(sorted(reserved))}")
    return {"action": response["action"], "step_summary": response["step_summary"], **dict(payload)}


def _normalize_provider_sentinels(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Convert provider sentinels into the established strict action shape."""
    normalized = dict(payload)
    if normalized.get("action") == "ANALYSIS_INCOMPLETE" and normalized.get("limit_reached") == "none":
        normalized["limit_reached"] = None

    updates = normalized.get("ledger_updates")
    if not isinstance(updates, list):
        return normalized
    normalized_updates: list[Any] = []
    for raw in updates:
        if not isinstance(raw, Mapping):
            normalized_updates.append(raw)
            continue
        update = dict(raw)
        if "clear_next_question" not in update:
            normalized_updates.append(update)
            continue
        clear = update.pop("clear_next_question")
        if not isinstance(clear, bool):
            raise ActionValidationError("clear_next_question must be a boolean")
        if update.get("operation") != "UPDATE":
            raise ActionValidationError("clear_next_question is valid only for an UPDATE operation")
        if clear:
            next_question = update.get("next_question")
            if "next_question" in update and next_question is not None and not isinstance(next_question, str):
                raise ActionValidationError("next_question must be a string when supplied")
            if isinstance(next_question, str) and next_question.strip():
                raise ActionValidationError("clear_next_question cannot be combined with a non-empty next_question")
            update["next_question"] = None
        normalized_updates.append(update)
    normalized["ledger_updates"] = normalized_updates
    return normalized


def validate_change4_action(
    payload: Mapping[str, Any],
    candidate_records: Sequence[CandidateRecord],
    visited_dependencies: Collection[tuple[str, str, int | None]],
    recallable_chunk_ids: Collection[str],
    active_chunk_ids: Collection[str],
    existing_cached_ids: Collection[str],
    graph_node_ids: Collection[str] = (),
    recalled_chunk_ids: Collection[str] = (),
    hops_used: int = 0,
    recall_count: int = 0,
    effective_max_depth: int = MAX_HOPS,
    allow_fetch: bool = True,
    allow_recall: bool = True,
    allow_search: bool = False,
    repo_search_count: int = 0,
    active_ledger: Sequence[Mapping[str, Any]] = (),
    known_chunk_ids: Collection[str] = (),
    available_context_refs: Collection[str] = ("target_file", "user_query"),
    search_candidates: Mapping[str, Mapping[str, Any]] = {},
    offered_search_candidate_ids: Collection[str] = (),
    analysis_id: str | None = None,
    workspace_id: str | None = None,
    targeted_fetch_count: int = 0,
    max_targeted_fetches: int = 3,
) -> dict[str, Any]:
    """Validate actions against offered candidates, chunks, leads, and budgets."""
    if not isinstance(payload, Mapping):
        raise ActionValidationError("Action must be a JSON object")
    action = payload.get("action")
    fields: dict[str, set[str]] = {
        "FETCH_DEPENDENCY": {"candidate_id", "lead_ids", "reason"},
        "RECALL_CACHE": {"chunk_ids", "lead_ids", "reason"},
        "SEARCH_REPOSITORY": {"query", "lead_ids", "reason"},
        "FETCH_SEARCH_CANDIDATE": {"candidate_id", "lead_ids", "reason"},
        "REPORT_BUG": {"summary", "file_path", "line", "details", "evidence_refs", "resolved_lead_ids"},
        "REPORT_NO_BUG": {"summary", "scope_examined", "evidence_refs", "resolved_lead_ids"},
        "ANALYSIS_INCOMPLETE": {"missing_evidence", "open_lead_ids", "attempted_actions", "reason", "limit_reached", "declined_candidates"},
    }
    if not isinstance(action, str) or action not in fields:
        raise ActionValidationError("Unknown investigation action")
    optional_fields = {"ledger_updates"}
    if action == "ANALYSIS_INCOMPLETE":
        optional_fields.add("declined_candidates")
    expected = {"action", "step_summary", *(fields[action] - optional_fields)}
    if set(payload) - optional_fields != expected or set(payload) - (expected | optional_fields):
        raise ActionValidationError(f"Action fields must be: {', '.join(sorted(expected))}, with optional ledger_updates")
    step_summary = payload.get("step_summary")
    if not isinstance(step_summary, str) or not step_summary.strip():
        raise ActionValidationError("step_summary must be a non-empty string")
    validated = _normalize_provider_sentinels(payload)
    if action == "ANALYSIS_INCOMPLETE":
        validated.setdefault("declined_candidates", [])
    validated["ledger_updates"] = _validate_ledger_updates(
        validated.get("ledger_updates", []), active_ledger, set(known_chunk_ids), set(graph_node_ids), set(available_context_refs)
    )
    lead_map = _active_lead_map(active_ledger)
    offered_records = []
    visited = set(visited_dependencies)
    if allow_fetch and hops_used < MAX_HOPS:
        for record_candidate in candidate_records:
            cand = record_candidate.candidate
            if not cand.fetchable or cand.ambiguous or not cand.file_path:
                continue
            normalized_path = _normalize_path(cand.file_path)
            key = canonical_dependency_key(normalized_path, cand.symbol, cand.line)
            if key in visited or record_candidate.introduced_depth + 1 > effective_max_depth:
                continue
            offered_records.append(record_candidate)
            if len(offered_records) >= 50:
                break

    if action == "FETCH_DEPENDENCY":
        if not allow_fetch or hops_used >= MAX_HOPS:
            raise ActionValidationError("FETCH_DEPENDENCY is disabled by the current hop or turn budget")
        candidate_id = payload.get("candidate_id")
        record = next((r for r in offered_records if r.candidate_id == candidate_id), None)
        if record is None or not record.candidate.fetchable or record.candidate.ambiguous or not record.candidate.file_path:
            raise ActionValidationError("FETCH_DEPENDENCY must reference an offered fetchable candidate")
        cand = record.candidate
        normalized = _normalize_path(cand.file_path)
        key = canonical_dependency_key(normalized, cand.symbol, cand.line)
        if key in visited_dependencies:
            raise ActionValidationError("Dependency was already visited; recall its chunks or choose another candidate")
        if record.introduced_depth + 1 > effective_max_depth:
            raise ActionValidationError(f"Fetching this dependency would exceed effective_max_depth={effective_max_depth}")
        if not isinstance(payload.get("reason"), str) or not payload["reason"].strip():
            raise ActionValidationError("FETCH_DEPENDENCY requires a reason")
        lead_ids = _validate_lead_ids(payload.get("lead_ids"), lead_map, "lead_ids")
        if not lead_ids:
            raise ActionValidationError("FETCH_DEPENDENCY must identify an active lead it will investigate")
        validated.update({"symbol": cand.symbol, "file_path": normalized, "line": cand.line})

    elif action == "FETCH_SEARCH_CANDIDATE":
        if targeted_fetch_count >= max_targeted_fetches:
            raise ActionValidationError("FETCH_SEARCH_CANDIDATE targeted-fetch limit has been reached")
        candidate_id = payload.get("candidate_id")
        if not isinstance(candidate_id, str) or candidate_id not in set(offered_search_candidate_ids):
            raise ActionValidationError("FETCH_SEARCH_CANDIDATE must reference a candidate offered in this reasoning prompt")
        record = search_candidates.get(candidate_id)
        if not isinstance(record, Mapping) or record.get("status") != "not_supplied":
            raise ActionValidationError("FETCH_SEARCH_CANDIDATE must reference an unsupplied candidate in this analysis")
        if analysis_id is not None and record.get("analysis_id") != analysis_id:
            raise ActionValidationError("Search candidate belongs to another analysis")
        if workspace_id is not None and record.get("workspace_id") != workspace_id:
            raise ActionValidationError("Search candidate belongs to another workspace")
        depth = record.get("introduced_depth")
        if not isinstance(depth, int) or depth + 1 > effective_max_depth:
            raise ActionValidationError(f"Fetching this candidate would exceed effective_max_depth={effective_max_depth}")
        reason = payload.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ActionValidationError("FETCH_SEARCH_CANDIDATE requires a specific reason")
        lead_ids = _validate_lead_ids(payload.get("lead_ids"), lead_map, "lead_ids")
        associated_leads = set(record.get("lead_ids", []))
        if not lead_ids or not set(lead_ids).issubset(associated_leads):
            raise ActionValidationError("FETCH_SEARCH_CANDIDATE must identify only open leads associated with the introducing search")
        file_path = record.get("file_path")
        if not isinstance(file_path, str) or not file_path.strip():
            raise ActionValidationError("Search candidate has no validated workspace-relative path")
        normalized_path = _normalize_path(file_path)
        path_parts = normalized_path.split("/")
        if normalized_path.startswith("/") or ":" in path_parts[0] or any(part in {"", ".", ".."} for part in path_parts):
            raise ActionValidationError("Search candidate path is not workspace-relative")
        validated["file_path"] = normalized_path
        validated["search_record_id"] = record.get("search_record_id")

    elif action == "RECALL_CACHE":
        if not allow_recall or recall_count >= MAX_CACHE_RECALLS:
            raise ActionValidationError("RECALL_CACHE is disabled or its per-analysis limit was reached")
        ids = payload.get("chunk_ids")
        if (
            not isinstance(ids, list) or not ids or len(ids) > 8
            or any(not isinstance(chunk_id, str) for chunk_id in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ActionValidationError("RECALL_CACHE requires 1–8 unique offered chunk IDs")
        active = set(active_chunk_ids)
        recalled = set(recalled_chunk_ids)
        offered_recallable = [cid for cid in recallable_chunk_ids if cid not in active and cid not in recalled][:32]
        available = set(offered_recallable)
        cached = set(existing_cached_ids)
        for chunk_id in ids:
            if not isinstance(chunk_id, str) or chunk_id not in available or chunk_id not in cached:
                raise ActionValidationError("RECALL_CACHE may use only offered chunks that remain cached")
            if chunk_id in active or chunk_id in recalled:
                raise ActionValidationError("RECALL_CACHE cannot request active or previously recalled chunks")
        if not isinstance(payload.get("reason"), str) or not payload["reason"].strip():
            raise ActionValidationError("RECALL_CACHE requires a reason")
        _validate_lead_ids(payload.get("lead_ids"), lead_map, "lead_ids")

    elif action == "SEARCH_REPOSITORY":
        if not allow_search or repo_search_count >= MAX_REPO_SEARCHES:
            raise ActionValidationError("SEARCH_REPOSITORY is unavailable or its per-analysis limit was reached")
        query = payload.get("query")
        if not isinstance(query, str) or len(query.strip()) < 3 or len(query) > 300:
            raise ActionValidationError("SEARCH_REPOSITORY requires a focused 3–300 character query")
        if not isinstance(payload.get("reason"), str) or not payload["reason"].strip():
            raise ActionValidationError("SEARCH_REPOSITORY requires a separate reason")
        lead_ids = _validate_lead_ids(payload.get("lead_ids"), lead_map, "lead_ids")
        if not lead_ids:
            raise ActionValidationError("SEARCH_REPOSITORY must identify an active lead it will investigate")

    elif action in {"REPORT_BUG", "REPORT_NO_BUG"}:
        for field in ("summary", "evidence_refs", "resolved_lead_ids"):
            if field not in payload:
                raise ActionValidationError(f"{action} requires {field}")
        if not isinstance(payload["summary"], str) or not payload["summary"].strip():
            raise ActionValidationError(f"{action} requires a non-empty summary")
        if action == "REPORT_BUG":
            if not all(isinstance(payload.get(k), str) and payload[k].strip() for k in ("file_path", "details")):
                raise ActionValidationError("REPORT_BUG requires file_path and causal details")
            validated["file_path"] = _normalize_path(str(payload["file_path"]))
            if not isinstance(payload.get("line"), int) or isinstance(payload["line"], bool) or payload["line"] < 1:
                raise ActionValidationError("REPORT_BUG line must be a positive integer")
        elif not isinstance(payload.get("scope_examined"), str) or not payload["scope_examined"].strip():
            raise ActionValidationError("REPORT_NO_BUG requires scope_examined")
        refs = _validate_evidence_refs(payload.get("evidence_refs"), known_chunk_ids, graph_node_ids, set(available_context_refs))
        if not any(ref.get("source_type") == "chunk" for ref in refs):
            raise ActionValidationError(f"{action} must cite at least one retrieved source chunk")
        validated["evidence_refs"] = refs
        resolved_ids = _validate_lead_ids(payload.get("resolved_lead_ids"), lead_map, "resolved_lead_ids")
        close_updates = {
            update.get("lead_id"): update for update in validated["ledger_updates"]
            if update.get("operation") == "CLOSE"
        }
        implied_status = "confirmed" if action == "REPORT_BUG" else "ruled_out"
        for lead_id in set(resolved_ids).intersection(close_updates):
            if close_updates[lead_id].get("status") != implied_status:
                raise ActionValidationError(
                    f"CLOSE status for resolved lead {lead_id} must match {action} ({implied_status})"
                )
        unresolved_leads = {
            lead_id for lead_id in lead_map
            if lead_id not in close_updates and lead_id not in resolved_ids
            or (
                lead_id in close_updates
                and close_updates[lead_id].get("status") in {"confirmed", "ruled_out"}
                and lead_id not in resolved_ids
            )
        }
        if unresolved_leads:
            raise ActionValidationError(
                f"{action} must resolve or explicitly close/defer every active important lead before reporting"
            )
        validated["resolved_lead_ids"] = resolved_ids

    elif action == "ANALYSIS_INCOMPLETE":
        if not isinstance(payload.get("missing_evidence"), str) or not payload["missing_evidence"].strip():
            raise ActionValidationError("ANALYSIS_INCOMPLETE requires missing_evidence")
        if not isinstance(payload.get("reason"), str) or not payload["reason"].strip():
            raise ActionValidationError("ANALYSIS_INCOMPLETE requires a reason")
        if not isinstance(payload.get("attempted_actions"), list):
            raise ActionValidationError("ANALYSIS_INCOMPLETE attempted_actions must be a list")
        if len(payload["attempted_actions"]) > 8 or any(not isinstance(x, str) or not x.strip() for x in payload["attempted_actions"]):
            raise ActionValidationError("ANALYSIS_INCOMPLETE attempted_actions must be a bounded list of descriptions")
        if payload.get("limit_reached") is not None and not isinstance(payload.get("limit_reached"), str):
            raise ActionValidationError("limit_reached must be a string or null")
        open_lead_ids = _validate_lead_ids(payload.get("open_lead_ids"), lead_map, "open_lead_ids")
        closed_ids = {
            update.get("lead_id") for update in validated["ledger_updates"]
            if update.get("operation") == "CLOSE"
        }
        required_open_ids = set(lead_map) - closed_ids
        if set(open_lead_ids) != required_open_ids:
            raise ActionValidationError("ANALYSIS_INCOMPLETE must list every unresolved active lead and omit leads closed in this response")
        declined = payload.get("declined_candidates", [])
        if not isinstance(declined, list) or len(declined) > 8:
            raise ActionValidationError("declined_candidates must be a bounded list")
        offered_ids = {r.candidate_id for r in offered_records} | set(offered_search_candidate_ids)
        for item in declined:
            if (
                not isinstance(item, Mapping)
                or not isinstance(item.get("candidate_id"), str)
                or item.get("candidate_id") not in offered_ids
                or not str(item.get("reason", "")).strip()
            ):
                raise ActionValidationError("Each declined candidate must be offered and include a reason")

    return validated


def _validate_lead_ids(value: Any, leads: Mapping[str, Any], field: str) -> list[str]:
    if not isinstance(value, list) or len(value) > max(MAX_ACTIVE_LEADS, len(leads)):
        raise ActionValidationError(f"{field} must be a bounded list of active lead IDs")
    result = []
    for lead_id in value:
        if not isinstance(lead_id, str) or lead_id not in leads:
            raise ActionValidationError(f"{field} contains an unknown or inactive lead ID")
        if lead_id in result:
            raise ActionValidationError(f"{field} contains duplicate lead IDs")
        result.append(lead_id)
    return result


def _active_lead_map(active_ledger: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    leads: dict[str, Mapping[str, Any]] = {}
    for item in active_ledger:
        if not isinstance(item, Mapping):
            raise ActionValidationError("Active ledger entries must be objects")
        lead_id = item.get("lead_id")
        if not isinstance(lead_id, str) or not lead_id.strip():
            raise ActionValidationError("Active ledger contains a missing or empty lead ID")
        if lead_id in leads:
            raise ActionValidationError("Active ledger contains duplicate lead IDs")
        if item.get("status") != "open":
            raise ActionValidationError("Active ledger may contain only open leads")
        if not isinstance(item.get("importance"), str) or item.get("importance") not in {"high", "medium"}:
            raise ActionValidationError("Active ledger contains an invalid importance")
        if not isinstance(item.get("confidence"), str) or item.get("confidence") not in {"observed", "supported", "speculative"}:
            raise ActionValidationError("Active ledger contains an invalid confidence")
        if not isinstance(item.get("description"), str) or not item["description"].strip():
            raise ActionValidationError("Active ledger contains an empty description")
        if not isinstance(item.get("evidence_refs", []), list):
            raise ActionValidationError("Active ledger evidence_refs must be a list")
        next_question = item.get("next_question")
        if next_question is not None and (not isinstance(next_question, str) or not next_question.strip()):
            raise ActionValidationError("Active ledger next_question must be a non-empty string or null")
        leads[lead_id] = item
    return leads


def _validate_evidence_refs(
    value: Any,
    known_chunks: set[str],
    graph_nodes: Collection[str],
    available_context_refs: set[str],
) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value or len(value) > 12:
        raise ActionValidationError("evidence_refs must contain 1–12 structured references")
    refs: list[dict[str, Any]] = []
    seen: set[tuple[tuple[str, Any], ...]] = set()
    for raw in value:
        if not isinstance(raw, Mapping):
            raise ActionValidationError("Each evidence reference must be a structured object")
        allowed_fields = {"source_type", "chunk_id", "graph_node_id", "file_path", "start_line", "end_line", "description"}
        if set(raw) - allowed_fields:
            raise ActionValidationError("Evidence reference contains unsupported fields")
        source_type = raw.get("source_type")
        if not isinstance(source_type, str) or source_type not in {"chunk", "graph_node", "target_file", "error_context", "user_query"}:
            raise ActionValidationError("Evidence reference has an unknown source_type")
        ref = dict(raw)
        if source_type == "chunk":
            if not isinstance(ref.get("chunk_id"), str) or ref.get("chunk_id") not in known_chunks or "graph_node_id" in ref:
                raise ActionValidationError("Chunk evidence must reference a supplied chunk ID only")
        elif source_type == "graph_node":
            if not isinstance(ref.get("graph_node_id"), str) or ref.get("graph_node_id") not in graph_nodes or "chunk_id" in ref:
                raise ActionValidationError("Graph evidence must reference a supplied graph node ID only")
        elif source_type not in available_context_refs or "chunk_id" in ref or "graph_node_id" in ref:
            raise ActionValidationError("Context evidence must refer to context actually supplied in this analysis")
        if "file_path" in ref:
            if not isinstance(ref["file_path"], str) or not ref["file_path"].strip():
                raise ActionValidationError("Evidence file_path must be a non-empty repository-relative path")
            ref["file_path"] = _normalize_path(ref["file_path"])
        if ("start_line" in ref) != ("end_line" in ref):
            raise ActionValidationError("Evidence source ranges require both start_line and end_line")
        if "start_line" in ref and source_type not in {"chunk", "target_file"}:
            raise ActionValidationError("Source ranges are valid only for retrieved chunks or the target file")
        if "start_line" in ref and (
            not isinstance(ref["start_line"], int) or isinstance(ref["start_line"], bool)
            or not isinstance(ref["end_line"], int) or isinstance(ref["end_line"], bool)
            or ref["start_line"] < 1 or ref["end_line"] < ref["start_line"]
        ):
            raise ActionValidationError("Evidence source range is invalid")
        if "description" in ref and (
            not isinstance(ref["description"], str) or len(ref["description"]) > 240
        ):
            raise ActionValidationError("Evidence description must be a string of at most 240 characters")
        key = tuple(sorted(ref.items()))
        if key in seen:
            raise ActionValidationError("evidence_refs contains duplicate references")
        refs.append(ref)
        seen.add(key)
    return refs


def _validate_ledger_updates(
    value: Any,
    active_ledger: Sequence[Mapping[str, Any]],
    known_chunks: set[str],
    graph_nodes: set[str],
    available_context_refs: set[str],
) -> list[dict[str, Any]]:
    if value is None:
        return []
    max_updates = max(MAX_ACTIVE_LEADS, len(active_ledger) + MAX_ACTIVE_LEADS)
    if not isinstance(value, list) or len(value) > max_updates:
        raise ActionValidationError("ledger_updates must be a bounded list")
    leads = _active_lead_map(active_ledger)
    new_refs: set[str] = set()
    touched_leads: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for raw in value:
        if not isinstance(raw, Mapping):
            raise ActionValidationError("Each ledger update must be an object")
        op = raw.get("operation")
        allowed_fields = {
            "ADD": {"operation", "new_lead_ref", "importance", "confidence", "description", "next_question", "evidence_refs"},
            "UPDATE": {"operation", "lead_id", "importance", "confidence", "description", "next_question", "reason", "evidence_refs"},
            "CLOSE": {"operation", "lead_id", "status", "reason", "evidence_refs"},
        }
        if not isinstance(op, str) or op not in allowed_fields:
            raise ActionValidationError("Ledger operation must be ADD, UPDATE, or CLOSE")
        if set(raw) - allowed_fields[op]:
            raise ActionValidationError(f"{op} ledger update contains fields that do not apply to that operation")
        item = dict(raw)
        evidence_refs = raw.get("evidence_refs", [])
        if "evidence_refs" in raw and not isinstance(evidence_refs, list):
            raise ActionValidationError("Ledger evidence_refs must be a list of structured references")
        if evidence_refs:
            item["evidence_refs"] = _validate_evidence_refs(evidence_refs, known_chunks, graph_nodes, available_context_refs)
        if op == "ADD":
            ref = raw.get("new_lead_ref")
            if not isinstance(ref, str) or not ref.strip() or ref in new_refs:
                raise ActionValidationError("ADD requires a unique new_lead_ref")
            new_refs.add(ref)
            if not isinstance(raw.get("importance"), str) or raw.get("importance") not in {"high", "medium"}:
                raise ActionValidationError("Ledger leads must be high or medium importance")
            if not isinstance(raw.get("confidence"), str) or raw.get("confidence") not in {"observed", "supported", "speculative"}:
                raise ActionValidationError("ADD requires a valid confidence")
            if not isinstance(raw.get("description"), str) or not raw["description"].strip():
                raise ActionValidationError("ADD requires a description")
            if not evidence_refs:
                raise ActionValidationError("ADD requires at least one supplied evidence reference")
            if "next_question" in raw and (not isinstance(raw["next_question"], str) or not raw["next_question"].strip()):
                raise ActionValidationError("ADD next_question must be a non-empty string when supplied")
        elif op == "UPDATE":
            lead_id = raw.get("lead_id")
            if not isinstance(lead_id, str) or lead_id not in leads:
                raise ActionValidationError("UPDATE references an unknown or closed lead")
            if lead_id in touched_leads:
                raise ActionValidationError("A lead may be updated or closed only once per response")
            touched_leads.add(lead_id)
            changed = {"importance", "confidence", "description", "next_question", "evidence_refs"}.intersection(raw)
            if not changed or not isinstance(raw.get("reason"), str) or not raw["reason"].strip():
                raise ActionValidationError("UPDATE requires a changed field and reason")
            if "importance" in raw and (
                not isinstance(raw["importance"], str) or raw["importance"] not in {"high", "medium"}
            ):
                raise ActionValidationError("Active lead importance must be high or medium")
            if "confidence" in raw and (
                not isinstance(raw["confidence"], str)
                or raw["confidence"] not in {"observed", "supported", "speculative"}
            ):
                raise ActionValidationError("UPDATE confidence is invalid")
            for field in ("description", "next_question"):
                if field in raw and field == "description" and (not isinstance(raw[field], str) or not raw[field].strip()):
                    raise ActionValidationError(f"UPDATE {field} must be a non-empty string")
                if field == "next_question" and raw.get(field) is not None and (
                    not isinstance(raw[field], str) or not raw[field].strip()
                ):
                    raise ActionValidationError("UPDATE next_question must be a non-empty string or null")
        elif op == "CLOSE":
            if not isinstance(raw.get("lead_id"), str) or raw.get("lead_id") not in leads:
                raise ActionValidationError("CLOSE references an unknown or already closed lead")
            if raw.get("lead_id") in touched_leads:
                raise ActionValidationError("A lead may be updated or closed only once per response")
            touched_leads.add(raw.get("lead_id"))
            if not isinstance(raw.get("status"), str) or raw.get("status") not in {"confirmed", "ruled_out", "unavailable", "dismissed"}:
                raise ActionValidationError("CLOSE requires a valid closing status")
            if not isinstance(raw.get("reason"), str) or not raw["reason"].strip():
                raise ActionValidationError("CLOSE requires a reason")
        normalized.append(item)
    projected = len(leads) + sum(1 for x in normalized if x["operation"] == "ADD") - sum(1 for x in normalized if x["operation"] == "CLOSE")
    adds_medium = any(x["operation"] == "ADD" and x.get("importance") == "medium" for x in normalized)
    if projected > MAX_ACTIVE_LEADS and adds_medium:
        raise ActionValidationError("Ledger is at its five-lead target; merge duplicates or close a lead before adding another medium lead")
    return normalized
