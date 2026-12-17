import * as crypto from "crypto";
import * as vscode from "vscode";
import { resolveErrorContext, resolveTargetFile, trimTerminalOutput } from "./contextIntake";
import { SecretKeyManager } from "./secrets";
import { RequestLocalFilePayload, SearchWorkspaceRequestPayload, WsEnvelope } from "./types";
import { computeSha256, getWorkspaceId, readRequestedLocalFile, searchWorkspaceFiles, toWorkspaceRelative } from "./workspaceFiles";
import { BackendWsClient } from "./wsClient";

class CodeAssistSidebarProvider implements vscode.WebviewViewProvider {
  private view?: vscode.WebviewView;
  private manualPickUri?: vscode.Uri;
  private activeAnalysisId: string | null = null;
  private lastTerminalFailure?: string;
  private lastTerminalFailureAt = 0;
  private terminalCaptureStatus = "No failed terminal command has been captured in this VS Code window yet.";
  private pendingTerminalCapture?: Promise<void>;
  private workspaceSearchCancellation?: vscode.CancellationTokenSource;
  private readonly offeredCandidates = new Set<string>();

  constructor(
    private readonly extensionUri: vscode.Uri,
    private readonly secretManager: SecretKeyManager,
    private readonly wsClient: BackendWsClient
  ) {}

  captureTerminalExecution(event: vscode.TerminalShellExecutionEndEvent): void {
    if (event.exitCode === 0) {
      if (!this.hasRecentTerminalFailure()) {
        this.terminalCaptureStatus = "The most recent terminal command succeeded; there is no new failure output to attach.";
      }
      return;
    }
    if (event.exitCode === undefined) {
      this.terminalCaptureStatus = "A terminal command ended without a reported exit code, so its output was not captured as a failure.";
      return;
    }

    const capture = this.readTerminalFailure(event);
    this.pendingTerminalCapture = capture;
    void capture.finally(() => {
      if (this.pendingTerminalCapture === capture) this.pendingTerminalCapture = undefined;
    });
  }

  private async readTerminalFailure(event: vscode.TerminalShellExecutionEndEvent): Promise<void> {
    try {
      let output = "";
      for await (const chunk of event.execution.read()) {
        output += chunk;
        if (output.length > 64 * 1024) output = output.slice(-64 * 1024);
      }
      const trimmed = trimTerminalOutput(output);
      if (trimmed) {
        this.lastTerminalFailure = trimmed;
        this.lastTerminalFailureAt = Date.now();
        this.terminalCaptureStatus = "Captured output from the most recent failed VS Code terminal command.";
      } else {
        this.terminalCaptureStatus = "A terminal command failed, but VS Code returned no output. Paste the error log manually.";
      }
    } catch {
      this.terminalCaptureStatus = "A terminal command failed, but VS Code could not read its output. Paste the error log manually or check that Shell Integration is active.";
    }
  }

  private hasRecentTerminalFailure(): boolean {
    return Boolean(this.lastTerminalFailure && Date.now() - this.lastTerminalFailureAt <= 10 * 60 * 1000);
  }

  private async getRecentTerminalFailure(): Promise<string | undefined> {
    await this.pendingTerminalCapture;
    if (this.hasRecentTerminalFailure()) return this.lastTerminalFailure;
    if (this.lastTerminalFailure) {
      this.lastTerminalFailure = undefined;
      this.lastTerminalFailureAt = 0;
      this.terminalCaptureStatus = "The captured terminal failure is older than 10 minutes and was not attached.";
    }
    return undefined;
  }

  private getTerminalCaptureStatus(): string {
    if (this.hasRecentTerminalFailure()) return this.terminalCaptureStatus;
    const terminal = vscode.window.activeTerminal;
    if (!terminal) {
      return "No failed terminal output was captured. Run the failing command in a VS Code integrated terminal or paste its output manually.";
    }
    if (!terminal.shellIntegration) {
      return "No failed terminal output was captured. Shell Integration is unavailable in the active terminal; paste its output manually or enable Shell Integration.";
    }
    return this.terminalCaptureStatus;
  }

  resolveWebviewView(webviewView: vscode.WebviewView): void {
    this.view = webviewView;
    webviewView.webview.options = {
      enableScripts: true,
      localResourceRoots: [vscode.Uri.joinPath(this.extensionUri, "webview-ui", "dist")],
    };
    webviewView.webview.html = this.getHtml(webviewView.webview);

    webviewView.webview.onDidReceiveMessage(async (msg) => {
      switch (msg.type) {
        case "READY": {
          const hasKey = await this.secretManager.hasGeminiKey();
          this.postToWebview({ type: "KEY_STATUS", hasKey });
          break;
        }
        case "SAVE_API_KEY": {
          const ok = await this.secretManager.saveGeminiKey(String(msg.apiKey ?? ""));
          this.postToWebview({ type: "KEY_STATUS", hasKey: ok });
          break;
        }
        case "PICK_FILE": {
          const picked = await vscode.window.showOpenDialog({
            canSelectMany: false,
            openLabel: "Select target file for CodeAssist",
          });
          if (picked && picked[0]) {
            this.manualPickUri = picked[0];
            const rel = toWorkspaceRelative(picked[0]) ?? picked[0].fsPath;
            this.postToWebview({ type: "MANUAL_FILE_SELECTED", filePath: rel });
          }
          break;
        }
        case "CLEAR_PICK_FILE": {
          this.manualPickUri = undefined;
          this.postToWebview({ type: "MANUAL_FILE_SELECTED", filePath: null });
          break;
        }
        case "START_ANALYSIS": {
          await this.handleStartAnalysis(msg);
          break;
        }
        case "CANCEL_ANALYSIS": {
          this.workspaceSearchCancellation?.cancel();
          this.workspaceSearchCancellation?.dispose();
          this.workspaceSearchCancellation = undefined;
          if (this.activeAnalysisId) {
            try {
              this.wsClient.send("CANCEL_ANALYSIS", this.activeAnalysisId, { reason: "Cancelled from sidebar" });
            } catch {
              // Ignore if already disconnected
            }
          }
          break;
        }
        case "NAVIGATE_TO_LOCATION": {
          await this.navigateToLocation(String(msg.filePath ?? ""), Number(msg.line ?? 1));
          break;
        }
      }
    });
  }

  private async handleStartAnalysis(msg: {
    userQuery?: string;
    maxDepth?: number;
    model?: string;
    manualErrorLog?: string;
    attachTerminalOrProblems?: boolean;
  }): Promise<void> {
    const apiKey = await this.secretManager.getGeminiKey();
    if (!apiKey) {
      this.postToWebview({
        type: "ERROR_EVENT",
        payload: {
          code: "MISSING_API_KEY",
          message: "Please configure your Gemini API key before starting analysis.",
          recoverable: true,
        },
      });
      return;
    }

    const resolved = await resolveTargetFile(this.manualPickUri);
    if (!resolved) {
      this.postToWebview({
        type: "ERROR_EVENT",
        payload: {
          code: "NO_TARGET_FILE",
          message: "No active workspace editor or @file selected. Please open or pick a file.",
          recoverable: true,
        },
      });
      return;
    }

    await this.pendingTerminalCapture;
    const attachTerminalFailure = Boolean(msg.attachTerminalOrProblems);
    const terminalFailure = attachTerminalFailure ? await this.getRecentTerminalFailure() : undefined;
    const errorContextResolution = resolveErrorContext(
      msg.manualErrorLog,
      Boolean(msg.attachTerminalOrProblems),
      resolved.uri,
      resolved.target.file_path,
      terminalFailure,
      this.getTerminalCaptureStatus()
    );

    const analysisId = `analysis_${crypto.randomUUID().slice(0, 12)}`;
    this.activeAnalysisId = analysisId;
    this.offeredCandidates.clear();

    try {
      await this.wsClient.ensureConnected();
      this.wsClient.send("START_ANALYSIS", analysisId, {
        user_query: String(msg.userQuery ?? "").trim(),
        max_depth: Math.min(10, Math.max(0, Number(msg.maxDepth ?? 3))),
        workspace_id: getWorkspaceId(),
        target_file: resolved.target,
        error_context_status: errorContextResolution.status,
        ...(errorContextResolution.context ? { error_context: errorContextResolution.context } : {}),
        llm_config: {
          provider: "gemini",
          model: String(msg.model ?? "gemini-3.8-flash"),
          api_key: apiKey,
        },
      });
    } catch (err) {
      this.activeAnalysisId = null;
      this.postToWebview({
        type: "ERROR_EVENT",
        payload: {
          code: "WS_CONNECT_ERROR",
          message: `Failed to connect to CodeAssist backend: ${err instanceof Error ? err.message : String(err)}`,
          recoverable: true,
        },
      });
    }
  }

  async handleBackendEnvelope(env: WsEnvelope): Promise<void> {
    if (env.type === "SEARCH_WORKSPACE") {
      if (!this.activeAnalysisId || env.analysis_id !== this.activeAnalysisId) return;
      const req = env.payload as unknown as SearchWorkspaceRequestPayload;
      this.workspaceSearchCancellation?.dispose();
      const cancellation = new vscode.CancellationTokenSource();
      this.workspaceSearchCancellation = cancellation;
      let response;
      try {
        response = await searchWorkspaceFiles(req, cancellation.token);
      } catch (error) {
        response = {
          request_id: req.request_id,
          workspace_id: req.workspace_id,
          status: "unavailable" as const,
          candidates: [],
          files: [],
          candidate_count: 0,
          reason: `Workspace search failed (${error instanceof Error ? error.message : "unknown error"}).`,
        };
      } finally {
        if (this.workspaceSearchCancellation === cancellation) {
          cancellation.dispose();
          this.workspaceSearchCancellation = undefined;
        }
      }
      try {
        this.wsClient.send("WORKSPACE_SEARCH_RESPONSE", env.analysis_id, { ...response });
      } catch {
        // Socket closed or analysis cancelled while searching.
      }
      return;
    }

    if (env.type === "REQUEST_LOCAL_FILE") {
      const req = env.payload as unknown as RequestLocalFilePayload;
      if (!this.activeAnalysisId || env.analysis_id !== this.activeAnalysisId) {
        return;
      }
      const result = await readRequestedLocalFile(req.file_path);
      try {
        this.wsClient.send("LOCAL_FILE_RESPONSE", env.analysis_id, {
          request_id: req.request_id,
          file_path: result.file_path,
          status: result.status,
          content: result.content ?? null,
          content_hash: result.content_hash ?? null,
          reason: result.reason ?? null,
        });
      } catch {
        // Socket closed
      }
      return;
    }

    if (env.type === "FINAL_RESULT" || (env.type === "ERROR_EVENT" && !(env.payload as { recoverable?: boolean }).recoverable)) {
      this.activeAnalysisId = null;
    }
    this.postToWebview(env);
  }

  handleDisconnect(): void {
    this.activeAnalysisId = null;
    this.postToWebview({
      type: "ERROR_EVENT",
      payload: {
        code: "WS_DISCONNECTED",
        message: "Disconnected from backend. Start a new analysis to reconnect.",
        recoverable: true,
      },
    });
  }

  private async navigateToLocation(relPath: string, line: number): Promise<void> {
    const folder = vscode.workspace.workspaceFolders?.[0];
    if (!folder || !relPath) {
      return;
    }
    const targetUri = vscode.Uri.joinPath(folder.uri, ...relPath.replace(/\\/g, "/").split("/"));
    try {
      const doc = await vscode.workspace.openTextDocument(targetUri);
      const editor = await vscode.window.showTextDocument(doc);
      const pos = new vscode.Position(Math.max(0, line - 1), 0);
      editor.selection = new vscode.Selection(pos, pos);
      editor.revealRange(new vscode.Range(pos, pos), vscode.TextEditorRevealType.InCenter);
    } catch {
      vscode.window.showWarningMessage(`Could not open ${relPath}`);
    }
  }

  private postToWebview(message: unknown): void {
    this.view?.webview.postMessage(message);
  }

  private getHtml(webview: vscode.Webview): string {
    const distUri = vscode.Uri.joinPath(this.extensionUri, "webview-ui", "dist");
    const scriptUri = webview.asWebviewUri(vscode.Uri.joinPath(distUri, "assets", "index.js"));
    const styleUri = webview.asWebviewUri(vscode.Uri.joinPath(distUri, "assets", "index.css"));
    const nonce = crypto.randomBytes(16).toString("hex");
    return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src ${webview.cspSource} 'unsafe-inline'; script-src 'nonce-${nonce}';" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <link rel="stylesheet" href="${styleUri}" />
  <title>CodeAssist</title>
</head>
<body>
  <div id="root"></div>
  <script type="module" nonce="${nonce}" src="${scriptUri}"></script>
</body>
</html>`;
  }
}

export function activate(context: vscode.ExtensionContext): void {
  const sessionId = `sess_${crypto.randomUUID().slice(0, 12)}`;
  const secretManager = new SecretKeyManager(context.secrets);
  let provider: CodeAssistSidebarProvider;

  const wsClient = new BackendWsClient(
    () => vscode.workspace.getConfiguration("codeassist").get<string>("backendUrl", "wss://localhost:8000"),
    sessionId,
    (env) => void provider.handleBackendEnvelope(env),
    () => provider.handleDisconnect()
  );

  provider = new CodeAssistSidebarProvider(context.extensionUri, secretManager, wsClient);

  context.subscriptions.push(
    vscode.window.registerWebviewViewProvider("codeassist.sidebar", provider),
    vscode.workspace.onDidSaveTextDocument((doc) => {
      const rel = toWorkspaceRelative(doc.uri);
      if (!rel) {
        return;
      }
      try {
        wsClient.send("FILE_SAVED", null, {
          workspace_id: getWorkspaceId(),
          file_path: rel,
          content_hash: computeSha256(doc.getText()),
        });
      } catch {
        // Socket not connected yet
      }
    }),
    vscode.window.onDidEndTerminalShellExecution((event) => {
      provider.captureTerminalExecution(event);
    }),
    { dispose: () => wsClient.dispose() }
  );
}

export function deactivate(): void {}
