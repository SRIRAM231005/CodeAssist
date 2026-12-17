import { useEffect, useState } from "react";

interface VsCodeApi {
  postMessage: (message: unknown) => void;
}

declare function acquireVsCodeApi(): VsCodeApi;

const vscode: VsCodeApi =
  typeof acquireVsCodeApi === "function"
    ? acquireVsCodeApi()
    : { postMessage: () => {} };

interface GraphNode {
  node_id: string;
  parent_node_id: string | null;
  requested_from_node_id: string | null;
  depth: number;
  direction: string;
  chunk_ids: string[];
  step_summary: string;
  action_taken: Record<string, unknown>;
  ledger_lead_ids_added?: string[];
  ledger_lead_ids_updated?: string[];
  ledger_lead_ids_closed?: string[];
}

interface LedgerLead {
  lead_id: string;
  importance: "high" | "medium";
  confidence: "observed" | "supported" | "speculative";
  status: "open";
  description: string;
  evidence_refs: Array<Record<string, unknown>>;
  next_question?: string | null;
}

interface StatusItem {
  stage: string;
  message: string;
}

interface FinalResult {
  terminal_action: Record<string, unknown>;
  exploration_graph: GraphNode[];
  summary: string;
  warnings: string[];
  overall_summary?: string;
  active_ledger?: LedgerLead[];
  rejected_drafts?: RejectedDraft[];
}

interface RejectedDraft {
  action: string;
  attempted_payload?: Record<string, unknown>;
  step_summary?: string;
  summary?: string;
  details?: string;
  file_path?: string;
  line?: number;
  scope_examined?: string;
  evidence_refs?: Array<Record<string, unknown>>;
  resolved_lead_ids?: string[];
  ledger_updates?: unknown;
  ledger_updates_truncated_count?: number;
  validation_error: string;
  attempt: string;
}

type CenterView = "idle" | "activity" | "result" | "trail" | "graph" | "ledger";

export default function App() {
  const [hasKey, setHasKey] = useState(false);
  const [apiKeyDraft, setApiKeyDraft] = useState("");
  const [model, setModel] = useState("gemini-3.8-flash");
  const [maxDepth, setMaxDepth] = useState(3);
  const [userQuery, setUserQuery] = useState("");
  const [manualErrorLog, setManualErrorLog] = useState("");
  const [attachTerminalOrProblems, setAttachTerminalOrProblems] = useState(true);
  const [manualFile, setManualFile] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [statuses, setStatuses] = useState<StatusItem[]>([]);
  const [finalResult, setFinalResult] = useState<FinalResult | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [centerView, setCenterView] = useState<CenterView>("idle");

  useEffect(() => {
    const onMessage = (event: MessageEvent) => {
      const msg = event.data;
      if (!msg || typeof msg !== "object") return;
      switch (msg.type) {
        case "KEY_STATUS":
          setHasKey(Boolean(msg.hasKey));
          break;
        case "MANUAL_FILE_SELECTED":
          setManualFile(msg.filePath ?? null);
          break;
        case "STATUS_LOG":
          setStatuses((prev) => [...prev, msg.payload]);
          break;
        case "FINAL_RESULT":
          setFinalResult(msg.payload);
          setRunning(false);
          setCenterView("result");
          break;
        case "ERROR_EVENT":
          setErrorMsg(msg.payload?.message ?? "Unknown error");
          setRunning(false);
          setCenterView("result");
          break;
      }
    };
    window.addEventListener("message", onMessage);
    vscode.postMessage({ type: "READY" });
    return () => window.removeEventListener("message", onMessage);
  }, []);

  const handleSaveKey = () => {
    if (!apiKeyDraft.trim()) return;
    vscode.postMessage({ type: "SAVE_API_KEY", apiKey: apiKeyDraft });
    // Clear input immediately; never persist API key in Webview state.
    setApiKeyDraft("");
  };

  const handleStart = () => {
    if (!userQuery.trim()) {
      setErrorMsg("Please enter a query.");
      setCenterView("result");
      return;
    }
    setErrorMsg(null);
    setStatuses([]);
    setFinalResult(null);
    setRunning(true);
    setCenterView("activity");
    vscode.postMessage({
      type: "START_ANALYSIS",
      userQuery,
      maxDepth,
      model,
      manualErrorLog,
      attachTerminalOrProblems,
    });
  };

  const handleCancel = () => {
    vscode.postMessage({ type: "CANCEL_ANALYSIS" });
  };

  const navigate = (filePath: unknown, line: unknown) => {
    if (typeof filePath !== "string" || !filePath) return;
    vscode.postMessage({
      type: "NAVIGATE_TO_LOCATION",
      filePath,
      line: typeof line === "number" ? line : 1,
    });
  };

  const labelForStage = (stage: string): string => {
    const labels: Record<string, string> = {
      CHANGE_0_INTAKE: "INTAKE",
      CHANGE_3_ERROR_LOG: "ERROR CONTEXT",
      CHANGE_1_PARSING: "PARSING",
      CHANGE_1_RETRIEVAL: "RETRIEVAL",
      CHANGE_2_STATIC_ANALYSIS: "STATIC CHECKS",
      CHANGE_4_LLM_LOOP: "ANALYSIS",
      DEPENDENCY: "DEPENDENCY",
      FINAL_RESULT: "RESULT",
      WORKSPACE_SEARCH: "WORKSPACE SEARCH",
    };
    return labels[stage] ?? stage.replace(/_/g, " ");
  };

  const formatEvidenceRef = (ref: Record<string, unknown>): string => {
    const source = String(ref.source_type ?? "evidence");
    const location = typeof ref.file_path === "string"
      ? `${ref.file_path}${typeof ref.start_line === "number" ? `:${ref.start_line}${typeof ref.end_line === "number" && ref.end_line !== ref.start_line ? `-${ref.end_line}` : ""}` : ""}`
      : String(ref.chunk_id ?? ref.graph_node_id ?? ref.description ?? source);
    return `${source}: ${location}`;
  };

  const renderTrail = (items: StatusItem[], labelStage: (stage: string) => string) => (
    <section className="section trail-view">
      <label>Analysis Trail</label>
      {items.map((item, idx) => (
        <details key={`${item.stage}-${idx}`} className="log-entry">
          <summary className="log-summary" title={`${labelStage(item.stage)}: ${item.message}`}>
            <strong className="log-label">[{labelStage(item.stage)}]</strong>
            <span className="log-message">{item.message}</span>
          </summary>
          <div className="log-full">{item.message}</div>
        </details>
      ))}
      {!items.length && <div className="muted">No trail entries were recorded.</div>}
    </section>
  );

  return (
    <div className="panel">
      <div className="section config-section">
        <label>Gemini BYOK ({hasKey ? "Key Saved in SecretStorage" : "Key Not Set"})</label>
        <div className="row">
          <input
            type="password"
            placeholder="Paste Gemini API key"
            value={apiKeyDraft}
            onChange={(e) => setApiKeyDraft(e.target.value)}
          />
          <button type="button" onClick={handleSaveKey}>
            Save
          </button>
        </div>
        <div className="row">
          <div style={{ flex: 1 }}>
            <label>Model</label>
            <select value={model} onChange={(e) => setModel(e.target.value)}>
              <option value="gemini-3.8-flash">gemini-3.8-flash</option>
              <option value="gemini-3.5-flash-lite">gemini-3.5-flash-lite</option>
            </select>
          </div>
          <div style={{ width: 90 }}>
            <label>max_depth</label>
            <select
              value={maxDepth}
              onChange={(e) => setMaxDepth(Number(e.target.value))}
            >
              {Array.from({ length: 11 }, (_, i) => (
                <option key={i} value={i}>
                  {i}
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>

      <main className="workspace-main">
        {centerView === "idle" && (
          <div className="idle-center">
            <h1>CodeAssist</h1>
            <p>Code analysis, with a clear trail from start to result.</p>
          </div>
        )}

        {centerView === "activity" && (
          <>
            <h2 className="view-heading">Analysis in progress</h2>
            {renderTrail(statuses, labelForStage)}
            {!statuses.length && <p className="empty-hint">Preparing the analysis...</p>}
          </>
        )}

        {centerView === "result" && (
          <>
            {errorMsg && <div className="error-box">{errorMsg}</div>}
            {finalResult && (
              <div className="section">
                <label>Final Result ({String(finalResult.terminal_action.action ?? "DONE")})</label>
                <div>{finalResult.summary}</div>
                {finalResult.overall_summary && finalResult.overall_summary !== finalResult.summary && (
                  <div className="muted">{finalResult.overall_summary}</div>
                )}
                {typeof finalResult.terminal_action.details === "string" && (
                  <div className="muted">{finalResult.terminal_action.details}</div>
                )}
                {typeof finalResult.terminal_action.file_path === "string" && (
                  <button
                    type="button"
                    className="link-btn"
                    onClick={() => navigate(finalResult.terminal_action.file_path, finalResult.terminal_action.line)}
                  >
                    Open {finalResult.terminal_action.file_path}:{String(finalResult.terminal_action.line ?? 1)}
                  </button>
                )}
              </div>
            )}
            {finalResult?.rejected_drafts?.map((draft, index) => (
              <div className="section rejected-draft" key={`${draft.attempt}-${index}`}>
                <label>Rejected Gemini response (unverified) · {draft.action}</label>
                <div className="rejected-reason">CodeAssist rejected this draft: {draft.validation_error}</div>
                {draft.summary && <div><strong>Conclusion:</strong> {draft.summary}</div>}
                {draft.step_summary && <div className="muted">Attempt summary: {draft.step_summary}</div>}
                {draft.details && <div>{draft.details}</div>}
                {draft.file_path && (
                  <div className="muted">Location proposed: {draft.file_path}{draft.line ? `:${draft.line}` : ""}</div>
                )}
                {draft.scope_examined && <div><strong>Scope:</strong> {draft.scope_examined}</div>}
                {!!draft.attempted_payload && Object.keys(draft.attempted_payload).length > 0 && (
                  <div className="rejected-ledger-updates">
                    <strong>Other attempted response fields (unverified):</strong>
                    <pre>{JSON.stringify(draft.attempted_payload, null, 2)}</pre>
                  </div>
                )}
                {!!draft.evidence_refs?.length && (
                  <div className="muted">Proposed evidence (not verified): {JSON.stringify(draft.evidence_refs)}</div>
                )}
                {draft.ledger_updates !== undefined && (
                  <div className="rejected-ledger-updates">
                    <strong>Attempted ledger updates (unverified; not applied):</strong>
                    <pre>{JSON.stringify(draft.ledger_updates, null, 2)}</pre>
                    {!!draft.ledger_updates_truncated_count && (
                      <div className="muted">{draft.ledger_updates_truncated_count} additional update(s) omitted to keep this diagnostic bounded.</div>
                    )}
                  </div>
                )}
              </div>
            ))}
            {(statuses.length > 0 || (finalResult?.exploration_graph.length ?? 0) > 0) && (
              <div className="section result-navigation">
                <label>Review this analysis</label>
                {statuses.length > 0 && (
                  <button type="button" className="secondary" onClick={() => setCenterView("trail")}>
                    View trail logs ({statuses.length})
                  </button>
                )}
                {(finalResult?.active_ledger?.length ?? 0) > 0 && (
                  <button type="button" className="secondary" onClick={() => setCenterView("ledger")}>
                    View investigation ledger ({finalResult!.active_ledger!.length})
                  </button>
                )}
                {(finalResult?.exploration_graph.length ?? 0) > 0 && (
                  <button type="button" className="secondary" onClick={() => setCenterView("graph")}>
                    View exploration graph ({finalResult!.exploration_graph.length})
                  </button>
                )}
              </div>
            )}
          </>
        )}

        {centerView === "trail" && (
          <>
            <button type="button" className="back-button" onClick={() => setCenterView("result")}>
              ← Back to results
            </button>
            {renderTrail(statuses, labelForStage)}
          </>
        )}

        {centerView === "graph" && finalResult && (
          <>
            <button type="button" className="back-button" onClick={() => setCenterView("result")}>
              ← Back to results
            </button>
            <section className="section graph-view">
              <label>Exploration Graph ({finalResult.exploration_graph.length} steps)</label>
              {finalResult.exploration_graph.map((node) => (
                <article key={node.node_id} className="node-card">
                  <div>
                    <strong>{node.node_id}</strong> ({node.direction}, depth={node.depth})
                    {node.parent_node_id ? ` ← branch ${node.parent_node_id}` : ""}
                    {node.requested_from_node_id ? `; requested by ${node.requested_from_node_id}` : ""}
                  </div>
                  <div>{node.step_summary}</div>
                  <div className="muted">Action: {JSON.stringify(node.action_taken)}</div>
                  <div className="muted">Chunks: {node.chunk_ids.join(", ")}</div>
                  {((node.ledger_lead_ids_added?.length ?? 0) + (node.ledger_lead_ids_updated?.length ?? 0) + (node.ledger_lead_ids_closed?.length ?? 0)) > 0 && (
                    <div className="muted">
                      Ledger: {[
                        ...(node.ledger_lead_ids_added ?? []).map((id) => `+${id}`),
                        ...(node.ledger_lead_ids_updated ?? []).map((id) => `~${id}`),
                        ...(node.ledger_lead_ids_closed ?? []).map((id) => `-${id}`),
                      ].join(", ")}
                    </div>
                  )}
                </article>
              ))}
            </section>
          </>
        )}

        {centerView === "ledger" && finalResult && (
          <>
            <button type="button" className="back-button" onClick={() => setCenterView("result")}>
              ← Back to results
            </button>
            <section className="section ledger-view">
              <label>Open investigation leads ({finalResult.active_ledger?.length ?? 0})</label>
              {(finalResult.active_ledger ?? []).map((lead) => (
                <article key={lead.lead_id} className="node-card">
                  <strong>{lead.lead_id} · {lead.importance.toUpperCase()} · {lead.confidence}</strong>
                  <div>{lead.description}</div>
                  {lead.next_question && <div className="muted">Next: {lead.next_question}</div>}
                  {!!lead.evidence_refs.length && <div className="muted">Evidence: {lead.evidence_refs.map(formatEvidenceRef).join(", ")}</div>}
                </article>
              ))}
              {!(finalResult.active_ledger?.length) && <div className="muted">No open important leads remain.</div>}
            </section>
          </>
        )}
      </main>

      <div className="section input-section">
        <label>Target File (@file override or active editor)</label>
        <div className="row">
          <button
            type="button"
            className="secondary"
            onClick={() => vscode.postMessage({ type: "PICK_FILE" })}
          >
            @file
          </button>
          <span className="muted file-name" title={manualFile ?? "Using active editor"}>
            {manualFile ?? "Using active editor"}
          </span>
          {manualFile && (
            <button
              type="button"
              className="secondary"
              onClick={() => vscode.postMessage({ type: "CLEAR_PICK_FILE" })}
            >
              Clear
            </button>
          )}
        </div>

        <label>Query</label>
        <textarea
          rows={3}
          placeholder="Why is regional tax failing on European orders?"
          value={userQuery}
          onChange={(e) => setUserQuery(e.target.value)}
        />

        <label>Optional Error Log</label>
        <textarea
          rows={3}
          placeholder="Paste stack trace or leave blank to use Terminal/Problems"
          value={manualErrorLog}
          onChange={(e) => setManualErrorLog(e.target.value)}
        />

        <label className="row attach-label">
          <input
            type="checkbox"
            checked={attachTerminalOrProblems}
            onChange={(e) => setAttachTerminalOrProblems(e.target.checked)}
          />
          Attach Terminal/Problems
        </label>

        <div className="row">
          <button type="button" disabled={running} onClick={handleStart} style={{ flex: 1 }}>
            {running ? "Analyzing..." : "Analyze"}
          </button>
          {running && (
            <button type="button" className="secondary" onClick={handleCancel}>
              Cancel
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
