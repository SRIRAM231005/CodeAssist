export type TargetSource = "manual_pick" | "active_editor";
export type ErrorSource = "manual_paste" | "terminal_auto" | "ide_diagnostics";

export interface TargetFileInput {
  file_path: string;
  content: string;
  content_hash: string;
  source: TargetSource;
  cursor_line?: number | null;
  selected_span?: [number, number] | null;
}

export interface DiagnosticItem {
  file_path: string;
  line: number;
  severity: string;
  message: string;
  code?: string | null;
}

export interface ErrorContextInput {
  source: ErrorSource;
  raw_log?: string;
  diagnostics?: DiagnosticItem[];
}

export interface StartAnalysisPayload {
  user_query: string;
  max_depth: number;
  workspace_id: string;
  target_file: TargetFileInput;
  error_context?: ErrorContextInput;
  error_context_status?: string;
  llm_config: {
    provider: "gemini";
    model: string;
    api_key: string;
  };
}

export interface WsEnvelope<T = Record<string, unknown>> {
  type: string;
  session_id: string;
  analysis_id: string | null;
  timestamp: string;
  payload: T;
}

export interface GraphNode {
  node_id: string;
  parent_node_id: string | null;
  requested_from_node_id: string | null;
  depth: number;
  direction: "initial" | "callee" | "caller_frame" | "recall";
  chunk_ids: string[];
  step_summary: string;
  action_taken: Record<string, unknown>;
  ledger_lead_ids_added?: string[];
  ledger_lead_ids_updated?: string[];
  ledger_lead_ids_closed?: string[];
}

export interface StatusLogPayload {
  stage: string;
  message: string;
  details?: Record<string, unknown>;
}

export interface RequestLocalFilePayload {
  request_id: string;
  file_path: string;
  reason: string;
}

export interface SearchWorkspaceRequestPayload {
  request_id: string;
  workspace_id: string;
  query: string;
  lead_ids: string[];
  reason: string;
  limits: {
    max_candidate_files: number;
    max_full_files: number;
    max_file_bytes: number;
    max_total_bytes: number;
  };
}

export interface WorkspaceSearchCandidate {
  file_path: string;
  rank: number;
  score: number;
  snippets: Array<Record<string, unknown>>;
  full_file_available: boolean;
  content_hash?: string | null;
  reason?: string | null;
}

export interface WorkspaceSearchFile {
  file_path: string;
  content: string;
  content_hash: string;
  snippets: Array<Record<string, unknown>>;
}

export interface WorkspaceSearchResponsePayload {
  request_id: string;
  workspace_id: string;
  status: "ok" | "no_results" | "unavailable";
  candidates: WorkspaceSearchCandidate[];
  files: WorkspaceSearchFile[];
  candidate_count: number;
  reason?: string | null;
}

export interface LedgerLead {
  lead_id: string;
  importance: "high" | "medium";
  confidence: "observed" | "supported" | "speculative";
  status: "open";
  description: string;
  evidence_refs: Array<Record<string, unknown>>;
  next_question?: string | null;
}

export interface FinalResultPayload {
  terminal_action: Record<string, unknown>;
  exploration_graph: GraphNode[];
  summary: string;
  warnings: string[];
  overall_summary?: string;
  active_ledger?: LedgerLead[];
}

export interface ErrorEventPayload {
  code: string;
  message: string;
  recoverable: boolean;
}
