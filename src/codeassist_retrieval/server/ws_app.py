from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from typing import Any, Callable

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from ..cache import RedisChunkStore
from ..orchestration.interfaces import (
    ChunkStore,
    WorkspaceSearchCandidate,
    LocalFileResult,
    WorkspaceSearchFile,
    WorkspaceSearchResult,
    normalize_cache_path,
)
from ..orchestration.orchestrator import AnalysisOrchestrator
from .gemini_client import GeminiAuthError, GeminiClientAdapter
from .protocol import (
    CancelAnalysisPayload,
    FileSavedPayload,
    InboundEnvelope,
    LocalFileResponsePayload,
    MAX_FILE_CONTENT_BYTES,
    MAX_WS_MESSAGE_BYTES,
    PipelineStage,
    StartAnalysisPayload,
    WorkspaceSearchResponsePayload,
    MAX_WORKSPACE_SEARCH_BYTES,
    MAX_WORKSPACE_SEARCH_CANDIDATES,
    MAX_WORKSPACE_SEARCH_FILES,
    make_envelope,
)
from .session_manager import ActiveAnalysis, PendingFileRequest, PendingWorkspaceSearchRequest, SessionRegistry

GeminiClientFactory = Callable[[str, str], Any]


def _safe_error_message(exc: Exception, api_key: str | None = None) -> str:
    """Bound and redact an error before sending it to logs or the extension UI."""
    message = str(exc) or type(exc).__name__
    if api_key:
        message = message.replace(api_key, "[REDACTED]")
    message = re.sub(
        r"(?i)(x-goog-api-key|api[_-]?key|authorization|bearer)\s*[:= ]\s*['\"]?[^\s,;'\"]+",
        r"\1=[REDACTED]",
        message,
    )
    return " ".join(message.split())[:800]


class _PauseForLocalFileProvider:
    """Signals LangGraph interrupt() on every cross-file dependency fetch."""

    def get_file(self, analysis_id: str, file_path: str, reason: str):
        return None


class _PauseForWorkspaceSearchProvider:
    """Signals LangGraph interrupt() so the Extension Host can search its workspace."""

    def search_workspace(self, analysis_id, query, reason, max_candidate_files, max_full_files, max_file_bytes, max_total_bytes):
        return None


def _format_diagnostics_as_text(payload: StartAnalysisPayload) -> str | None:
    err = payload.error_context
    if err is None:
        return None
    if err.source != "ide_diagnostics":
        return err.raw_log
    lines = []
    for item in err.diagnostics or ():
        code = f" [{item.code}]" if item.code else ""
        lines.append(f"{item.file_path}:{item.line} {item.severity}{code}: {item.message}")
    return "\n".join(lines)


def create_app(
    chunk_store: ChunkStore | None = None,
    gemini_factory: GeminiClientFactory | None = None,
    file_request_timeout: float = 15.0,
) -> FastAPI:
    app = FastAPI(title="CodeAssist Backend", version="0.2.0")
    store = chunk_store or RedisChunkStore.from_env()
    factory = gemini_factory or (lambda api_key, model: GeminiClientAdapter(api_key=api_key, model=model))
    sessions = SessionRegistry()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.websocket("/ws/analyze/{session_id}")
    async def analyze_ws(websocket: WebSocket, session_id: str) -> None:
        await websocket.accept()
        loop = asyncio.get_running_loop()
        send_lock = asyncio.Lock()

        async def send_msg(msg_type: str, analysis_id: str | None, payload: dict[str, Any]) -> None:
            async with send_lock:
                await websocket.send_json(make_envelope(msg_type, session_id, analysis_id, payload))

        async def run_analysis(active: ActiveAnalysis, payload: StartAnalysisPayload) -> None:
            analysis_id = active.analysis_id
            orchestrator: AnalysisOrchestrator | None = None
            try:
                await send_msg(
                    "STATUS_LOG",
                    analysis_id,
                    {
                        "stage": PipelineStage.CHANGE_0_INTAKE.value,
                        "message": f"Resolved target file `{payload.target_file.file_path}` ({payload.target_file.source}).",
                    },
                )
                try:
                    gemini_client = factory(payload.llm_config.api_key, payload.llm_config.model)
                except GeminiAuthError as exc:
                    await send_msg(
                        "ERROR_EVENT",
                        analysis_id,
                        {"code": "GEMINI_AUTH_ERROR", "message": str(exc), "recoverable": True},
                    )
                    return
                active.gemini_client = gemini_client

                model_limit_getter = getattr(gemini_client, "get_input_token_limit", None)
                model_input_limit = (
                    await asyncio.to_thread(model_limit_getter)
                    if callable(model_limit_getter)
                    else None
                )

                raw_error_log = _format_diagnostics_as_text(payload)
                error_source = payload.error_context.source if payload.error_context else "manual_paste"
                if raw_error_log:
                    await send_msg(
                        "STATUS_LOG",
                        analysis_id,
                        {
                            "stage": PipelineStage.CHANGE_3_ERROR_LOG.value,
                            "message": (
                                f"Prepared error context ({error_source}). "
                                f"{payload.error_context_status or 'Error context attached.'}"
                            ),
                        },
                    )
                else:
                    await send_msg(
                        "STATUS_LOG",
                        analysis_id,
                        {
                            "stage": PipelineStage.CHANGE_3_ERROR_LOG.value,
                            "message": (
                                f"{payload.error_context_status} Continuing with query-driven retrieval."
                                if payload.error_context_status
                                else "No error context supplied; continuing with query-driven retrieval."
                            ),
                        },
                    )

                def emit_status(stage: str, message: str) -> None:
                    pending_send = asyncio.run_coroutine_threadsafe(
                        send_msg("STATUS_LOG", analysis_id, {"stage": stage, "message": message}),
                        loop,
                    )
                    try:
                        pending_send.result(timeout=10)
                    except Exception:
                        pass

                def on_step_completed(node) -> None:
                    action = str(node.action_taken.get("action", "analysis"))
                    summary = node.step_summary.strip()
                    lead_changes = [
                        *(f"+{lead_id}" for lead_id in node.ledger_lead_ids_added or []),
                        *(f"~{lead_id}" for lead_id in node.ledger_lead_ids_updated or []),
                        *(f"-{lead_id}" for lead_id in node.ledger_lead_ids_closed or []),
                    ]
                    if lead_changes:
                        summary = f"{summary} Leads: {', '.join(lead_changes)}."
                    if len(summary) > 220:
                        summary = summary[:217].rstrip() + "..."
                    emit_status("CHANGE_4_LLM_LOOP", f"{node.node_id}: {action}. {summary}")

                orchestrator = AnalysisOrchestrator(
                    llm_caller=gemini_client.generate_action,
                    chunk_store=store,
                    file_provider=_PauseForLocalFileProvider(),
                    count_gemini_tokens=gemini_client.count_tokens,
                    model_input_limit=model_input_limit,
                    on_graph_node_added=on_step_completed,
                    on_status_event=emit_status,
                    workspace_search_provider=_PauseForWorkspaceSearchProvider(),
                )

                result = await asyncio.to_thread(
                    orchestrator.run,
                    session_id=session_id,
                    analysis_id=analysis_id,
                    workspace_id=payload.workspace_id,
                    file_path=payload.target_file.file_path,
                    source_text=payload.target_file.content,
                    user_query=payload.user_query,
                    user_max_depth=payload.max_depth,
                    llm_model=payload.llm_config.model,
                    raw_error_log=raw_error_log,
                    error_source=error_source,
                    cursor_line=payload.target_file.cursor_line,
                    selected_span=payload.target_file.selected_span,
                    cleanup_on_finish=False,
                )

                while result.interrupted and not active.cancelled and not active.stale:
                    req_payload = result.interrupt_payload or {}
                    request_id = f"req_{uuid.uuid4().hex[:12]}"
                    if req_payload.get("type") == "SEARCH_WORKSPACE":
                        query = str(req_payload.get("query", ""))
                        fut_search: asyncio.Future[WorkspaceSearchResult] = loop.create_future()
                        active.pending_search = PendingWorkspaceSearchRequest(
                            request_id=request_id,
                            analysis_id=analysis_id,
                            workspace_id=active.workspace_id,
                            query=query,
                            future=fut_search,
                        )
                        await send_msg(
                            "SEARCH_WORKSPACE",
                            analysis_id,
                            {
                                "request_id": request_id,
                                "workspace_id": active.workspace_id,
                                "query": query,
                                "lead_ids": list(req_payload.get("lead_ids", [])),
                                "reason": str(req_payload.get("reason", "")),
                                "limits": {
                                    "max_candidate_files": MAX_WORKSPACE_SEARCH_CANDIDATES,
                                    "max_full_files": MAX_WORKSPACE_SEARCH_FILES,
                                    "max_file_bytes": MAX_FILE_CONTENT_BYTES,
                                    "max_total_bytes": MAX_WORKSPACE_SEARCH_BYTES,
                                },
                            },
                        )
                        try:
                            search_result = await asyncio.wait_for(fut_search, timeout=file_request_timeout * 4)
                        except asyncio.TimeoutError:
                            search_result = WorkspaceSearchResult(
                                status="unavailable", files=[], reason="Timed out waiting for local workspace search."
                            )
                        finally:
                            active.pending_search = None
                        for search_file in search_result.files:
                            active.snapshot_manifest[normalize_cache_path(search_file.file_path)] = search_file.content_hash
                        resume_value = search_result
                    else:
                        req_path = str(req_payload.get("file_path", ""))
                        req_reason = str(req_payload.get("reason", "Requested dependency file"))
                        fut: asyncio.Future[LocalFileResult] = loop.create_future()
                        active.pending_file = PendingFileRequest(
                            request_id=request_id,
                            analysis_id=analysis_id,
                            file_path=req_path,
                            future=fut,
                        )
                        await send_msg(
                            "REQUEST_LOCAL_FILE",
                            analysis_id,
                            {"request_id": request_id, "file_path": req_path, "reason": req_reason},
                        )
                        try:
                            resume_value = await asyncio.wait_for(fut, timeout=file_request_timeout)
                        except asyncio.TimeoutError:
                            resume_value = LocalFileResult(
                                file_path=req_path,
                                status="unavailable",
                                reason=f"Timed out after {file_request_timeout:.0f}s waiting for local file.",
                            )
                        finally:
                            active.pending_file = None

                        if resume_value.status == "ok" and resume_value.content_hash:
                            active.snapshot_manifest[normalize_cache_path(resume_value.file_path)] = resume_value.content_hash

                    result = await asyncio.to_thread(orchestrator.resume, analysis_id, resume_value, False)

                if active.cancelled or active.stale:
                    return

                terminal = result.terminal_action
                summary = (
                    terminal.get("summary")
                    or terminal.get("reason")
                    or "Analysis finished."
                )
                await send_msg(
                    "STATUS_LOG",
                    analysis_id,
                    {"stage": "FINAL_RESULT", "message": f"Analysis finished: {terminal.get('action', 'DONE')}. {summary}"},
                )
                await send_msg(
                    "FINAL_RESULT",
                    analysis_id,
                    {
                        "terminal_action": terminal,
                        "exploration_graph": [n.to_dict() for n in result.exploration_graph],
                        "summary": summary,
                        "warnings": result.warnings,
                        "overall_summary": result.overall_summary,
                        "active_ledger": result.active_ledger or [],
                        "rejected_drafts": result.rejected_drafts or [],
                    },
                )
            except GeminiAuthError as exc:
                await send_msg(
                    "ERROR_EVENT",
                    analysis_id,
                    {"code": "GEMINI_AUTH_ERROR", "message": str(exc), "recoverable": True},
                )
            except asyncio.CancelledError:
                reason = "Analysis marked stale after a relevant file was saved." if active.stale else "Analysis cancelled."
                try:
                    await send_msg(
                        "FINAL_RESULT",
                        analysis_id,
                        {
                            "terminal_action": {"action": "ANALYSIS_INCOMPLETE", "reason": reason},
                            "exploration_graph": [],
                            "summary": reason,
                            "warnings": [],
                        },
                    )
                except Exception:
                    pass
                raise
            except Exception as exc:
                detail = _safe_error_message(exc, payload.llm_config.api_key)
                logging.getLogger(__name__).error("Analysis failed (%s): %s", type(exc).__name__, detail)
                try:
                    await send_msg(
                        "ERROR_EVENT",
                        analysis_id,
                        {
                            "code": "ANALYSIS_ERROR",
                            "message": f"Analysis failed ({type(exc).__name__}): {detail}",
                            "recoverable": True,
                        },
                    )
                except Exception:
                    pass
            finally:
                if orchestrator is not None:
                    orchestrator.cleanup_thread(analysis_id)
                sessions.clear(session_id, analysis_id)

        try:
            while True:
                raw_text = await websocket.receive_text()
                if len(raw_text.encode("utf-8", errors="replace")) > MAX_WS_MESSAGE_BYTES:
                    await send_msg(
                        "ERROR_EVENT",
                        None,
                        {"code": "MESSAGE_TOO_LARGE", "message": "Message exceeds size limit.", "recoverable": True},
                    )
                    continue
                try:
                    data = json.loads(raw_text)
                    envelope = InboundEnvelope.model_validate(data)
                except (json.JSONDecodeError, ValidationError) as exc:
                    await send_msg(
                        "ERROR_EVENT",
                        None,
                        {"code": "INVALID_MESSAGE", "message": f"Invalid message envelope: {exc}", "recoverable": True},
                    )
                    continue

                if envelope.session_id != session_id:
                    await send_msg(
                        "ERROR_EVENT",
                        envelope.analysis_id,
                        {"code": "SESSION_MISMATCH", "message": "Envelope session_id does not match socket session.", "recoverable": True},
                    )
                    continue

                if envelope.type == "START_ANALYSIS":
                    if not envelope.analysis_id:
                        await send_msg(
                            "ERROR_EVENT",
                            None,
                            {"code": "MISSING_ANALYSIS_ID", "message": "START_ANALYSIS requires analysis_id.", "recoverable": True},
                        )
                        continue
                    try:
                        payload = StartAnalysisPayload.model_validate(envelope.payload)
                    except ValidationError as exc:
                        await send_msg(
                            "ERROR_EVENT",
                            envelope.analysis_id,
                            {"code": "INVALID_START_PAYLOAD", "message": str(exc), "recoverable": True},
                        )
                        continue
                    if len(payload.target_file.content.encode("utf-8", errors="replace")) > MAX_FILE_CONTENT_BYTES:
                        await send_msg(
                            "ERROR_EVENT",
                            envelope.analysis_id,
                            {"code": "FILE_TOO_LARGE", "message": "Target file exceeds size limit.", "recoverable": True},
                        )
                        continue
                    norm_target = normalize_cache_path(payload.target_file.file_path)
                    active = ActiveAnalysis(
                        analysis_id=envelope.analysis_id,
                        session_id=session_id,
                        workspace_id=payload.workspace_id,
                        snapshot_manifest={norm_target: payload.target_file.content_hash},
                    )
                    if not sessions.register(active):
                        await send_msg(
                            "ERROR_EVENT",
                            envelope.analysis_id,
                            {"code": "ANALYSIS_ALREADY_ACTIVE", "message": "An analysis is already running in this session.", "recoverable": True},
                        )
                        continue
                    active.task = asyncio.create_task(run_analysis(active, payload))

                elif envelope.type == "LOCAL_FILE_RESPONSE":
                    try:
                        resp = LocalFileResponsePayload.model_validate(envelope.payload)
                    except ValidationError:
                        raw_payload = envelope.payload
                        request_id = raw_payload.get("request_id")
                        file_path = raw_payload.get("file_path")
                        if isinstance(request_id, str) and isinstance(file_path, str):
                            sessions.resolve_file_request(
                                session_id=session_id,
                                analysis_id=envelope.analysis_id,
                                request_id=request_id,
                                file_path=file_path,
                                result=LocalFileResult(
                                    file_path=file_path,
                                    status="unavailable",
                                    reason="Local-file response was invalid or its content hash did not match.",
                                ),
                            )
                        continue
                    if resp.content is not None and len(resp.content.encode("utf-8", errors="replace")) > MAX_FILE_CONTENT_BYTES:
                        file_res = LocalFileResult(resp.file_path, "unavailable", reason="File exceeds size limit.")
                    else:
                        file_res = LocalFileResult(
                            file_path=resp.file_path,
                            status=resp.status,
                            content=resp.content,
                            content_hash=resp.content_hash,
                            reason=resp.reason,
                        )
                    sessions.resolve_file_request(
                        session_id=session_id,
                        analysis_id=envelope.analysis_id,
                        request_id=resp.request_id,
                        file_path=resp.file_path,
                        result=file_res,
                    )

                elif envelope.type == "WORKSPACE_SEARCH_RESPONSE":
                    try:
                        resp = WorkspaceSearchResponsePayload.model_validate(envelope.payload)
                    except ValidationError as exc:
                        raw_payload = envelope.payload
                        request_id = raw_payload.get("request_id")
                        workspace_id = raw_payload.get("workspace_id")
                        if isinstance(request_id, str) and isinstance(workspace_id, str):
                            sessions.resolve_workspace_search(
                                session_id=session_id,
                                analysis_id=envelope.analysis_id,
                                request_id=request_id,
                                workspace_id=workspace_id,
                                result=WorkspaceSearchResult(
                                    status="unavailable", files=[], reason="Workspace-search response was invalid or exceeded limits."
                                ),
                            )
                        continue
                    result_files = [
                        WorkspaceSearchFile(
                            file_path=normalize_cache_path(item.file_path),
                            content=item.content,
                            content_hash=item.content_hash,
                            snippets=item.snippets,
                        )
                        for item in resp.files
                    ]
                    result_candidates = [
                        WorkspaceSearchCandidate(
                            file_path=normalize_cache_path(item.file_path),
                            rank=item.rank,
                            score=item.score,
                            snippets=item.snippets,
                            full_file_available=item.full_file_available,
                            content_hash=item.content_hash,
                            reason=item.reason,
                        )
                        for item in resp.candidates
                    ]
                    sessions.resolve_workspace_search(
                        session_id=session_id,
                        analysis_id=envelope.analysis_id,
                        request_id=resp.request_id,
                        workspace_id=resp.workspace_id,
                        result=WorkspaceSearchResult(
                            status=resp.status,
                            files=result_files,
                            reason=resp.reason,
                            candidate_count=resp.candidate_count,
                            candidates=result_candidates,
                            workspace_id=resp.workspace_id,
                        ),
                    )

                elif envelope.type == "FILE_SAVED":
                    try:
                        saved = FileSavedPayload.model_validate(envelope.payload)
                    except ValidationError:
                        continue
                    norm_saved = normalize_cache_path(saved.file_path)
                    store.evict_file(saved.workspace_id, session_id, norm_saved)
                    current = sessions.get(session_id)
                    if (
                        current is not None
                        and current.workspace_id == saved.workspace_id
                        and norm_saved in current.snapshot_manifest
                        and current.snapshot_manifest[norm_saved] != saved.content_hash
                    ):
                        current.stale = True
                        if current.task is not None and not current.task.done():
                            current.task.cancel()

                elif envelope.type == "CANCEL_ANALYSIS":
                    try:
                        CancelAnalysisPayload.model_validate(envelope.payload)
                    except ValidationError:
                        pass
                    current = sessions.get(session_id)
                    if current is not None and (envelope.analysis_id is None or current.analysis_id == envelope.analysis_id):
                        current.cancelled = True
                        if current.task is not None and not current.task.done():
                            current.task.cancel()

        except WebSocketDisconnect:
            current = sessions.get(session_id)
            if current is not None:
                current.cancelled = True
                if current.task is not None and not current.task.done():
                    current.task.cancel()
                sessions.clear(session_id, current.analysis_id)

    return app


app = create_app()
