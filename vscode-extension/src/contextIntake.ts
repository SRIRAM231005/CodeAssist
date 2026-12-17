import * as vscode from "vscode";
import { DiagnosticItem, ErrorContextInput, TargetFileInput } from "./types";
import { computeSha256, toWorkspaceRelative } from "./workspaceFiles";

const MAX_TERMINAL_LINES = 150;
const MAX_TERMINAL_CHARS = 64 * 1024;

export interface ErrorContextResolution {
  context?: ErrorContextInput;
  status: string;
}

export async function resolveTargetFile(
  manualPickUri?: vscode.Uri
): Promise<{ target: TargetFileInput; uri: vscode.Uri } | null> {
  if (manualPickUri) {
    const rel = toWorkspaceRelative(manualPickUri);
    if (!rel) {
      return null;
    }
    const openDoc = vscode.workspace.textDocuments.find(
      (doc) => doc.uri.toString() === manualPickUri.toString()
    );
    let content: string;
    try {
      content = openDoc
        ? openDoc.getText()
        : Buffer.from(await vscode.workspace.fs.readFile(manualPickUri)).toString("utf8");
    } catch {
      return null;
    }
    const activeEditor = vscode.window.activeTextEditor;
    const isSameAsActive = activeEditor?.document.uri.toString() === manualPickUri.toString();
    return {
      uri: manualPickUri,
      target: {
        file_path: rel,
        content,
        content_hash: computeSha256(content),
        source: "manual_pick",
        cursor_line: isSameAsActive ? activeEditor.selection.active.line + 1 : null,
        selected_span:
          isSameAsActive && !activeEditor.selection.isEmpty
            ? [activeEditor.selection.start.line + 1, activeEditor.selection.end.line + 1]
            : null,
      },
    };
  }

  const editor = vscode.window.activeTextEditor;
  if (!editor) {
    return null;
  }
  const rel = toWorkspaceRelative(editor.document.uri);
  if (!rel) {
    return null;
  }
  const content = editor.document.getText();
  const sel = editor.selection;
  return {
    uri: editor.document.uri,
    target: {
      file_path: rel,
      content,
      content_hash: computeSha256(content),
      source: "active_editor",
      cursor_line: sel.active.line + 1,
      selected_span: !sel.isEmpty ? [sel.start.line + 1, sel.end.line + 1] : null,
    },
  };
}

export function trimTerminalOutput(raw: string): string {
  const lines = raw.split(/\r?\n/);
  return lines.slice(-MAX_TERMINAL_LINES).join("\n").trim().slice(-MAX_TERMINAL_CHARS);
}

export function resolveErrorContext(
  manualPaste: string | undefined,
  attachTerminalOrProblems: boolean,
  targetUri: vscode.Uri,
  targetRelPath: string,
  lastTerminalFailure: string | undefined,
  terminalCaptureStatus: string
): ErrorContextResolution {
  if (manualPaste && manualPaste.trim()) {
    return {
      context: {
        source: "manual_paste",
        raw_log: trimTerminalOutput(manualPaste),
      },
      status: "Attached the manually pasted error log.",
    };
  }
  if (!attachTerminalOrProblems) {
    return { status: "Terminal/Problems attachment is turned off; no automatic error context was attached." };
  }
  if (lastTerminalFailure && lastTerminalFailure.trim()) {
    const rawLog = trimTerminalOutput(lastTerminalFailure);
    if (!rawLog) {
      return { status: "A failed terminal command was detected, but its output was empty. Paste the error log manually." };
    }
    return {
      context: {
        source: "terminal_auto",
        raw_log: rawLog,
      },
      status: "Attached output from the most recent failed VS Code terminal command.",
    };
  }

  const relevant = vscode.languages.getDiagnostics(targetUri)
    .filter((diagnostic) =>
      diagnostic.severity === vscode.DiagnosticSeverity.Error ||
      diagnostic.severity === vscode.DiagnosticSeverity.Warning
    )
    .map((diagnostic) => ({ uri: targetUri, diagnostic }));
  if (relevant.length > 0) {
    const items: DiagnosticItem[] = relevant
      .flatMap(({ uri, diagnostic: d }) => {
        const filePath = toWorkspaceRelative(uri) ?? (uri.toString() === targetUri.toString() ? targetRelPath : null);
        return filePath ? [{ uri, diagnostic: d, filePath }] : [];
      })
      .slice(0, 25)
      .map(({ diagnostic: d, filePath }) => ({
        file_path: filePath,
        line: d.range.start.line + 1,
        severity: d.severity === vscode.DiagnosticSeverity.Error ? "error" : "warning",
        message: d.message,
        code:
          typeof d.code === "string" || typeof d.code === "number"
            ? String(d.code)
            : d.code && typeof d.code === "object"
            ? String(d.code.value)
            : null,
      }));
    if (items.length === 0) {
      return {
        status: `${terminalCaptureStatus} IDE diagnostics were found but none could be mapped to a workspace-relative file. Paste the log manually if needed.`,
      };
    }
    return {
      context: {
        source: "ide_diagnostics",
        diagnostics: items,
      },
      status: `Attached ${items.length} IDE error/warning diagnostic(s) from the target file.`,
    };
  }
  return {
    status: `${terminalCaptureStatus} No IDE errors or warnings were found for the target file in Problems. Paste the log manually if needed.`,
  };
}
