import * as crypto from "crypto";
import * as fs from "fs";
import * as path from "path";
import * as vscode from "vscode";
import { SearchWorkspaceRequestPayload, WorkspaceSearchFile, WorkspaceSearchResponsePayload } from "./types";

const MAX_LOCAL_FILE_BYTES = 1024 * 1024; // 1 MiB
const MAX_SEARCH_SCAN_FILES = 400;
const MAX_SEARCH_SCAN_BYTES = 32 * 1024 * 1024;
const MAX_SEARCH_SCAN_MS = 8_000;
const SEARCH_EXCLUDES = "**/{.git,node_modules,dist,build,.venv,venv,__pycache__,.next,coverage}/**";

export interface LocalFileReadResult {
  file_path: string;
  status: "ok" | "unavailable";
  content?: string;
  content_hash?: string;
  reason?: string;
}

export function computeSha256(text: string): string {
  return crypto.createHash("sha256").update(text, "utf8").digest("hex");
}

export function normalizeRelPath(relPath: string): string | null {
  const cleaned = relPath.replace(/\\/g, "/").replace(/^\.\//, "");
  if (!cleaned || cleaned.includes("\0") || cleaned.startsWith("/") || /^[A-Za-z]:/.test(cleaned)) {
    return null;
  }
  const parts = cleaned.split("/").filter((p) => p.length > 0 && p !== ".");
  if (parts.length === 0 || parts.some((p) => p === "..")) {
    return null;
  }
  return parts.join("/");
}

export function getWorkspaceId(): string {
  const folders = vscode.workspace.workspaceFolders;
  if (!folders?.length) {
    return "no_workspace";
  }
  const workspaceUris = folders.map((folder) => folder.uri.toString().replace(/\/+$/, "")).sort();
  return crypto.createHash("sha256").update(JSON.stringify(workspaceUris), "utf8").digest("hex").slice(0, 16);
}

export function toWorkspaceRelative(uri: vscode.Uri): string | null {
  const folder = vscode.workspace.getWorkspaceFolder(uri);
  if (!folder) {
    return null;
  }
  const rel = vscode.workspace.asRelativePath(uri, (vscode.workspace.workspaceFolders?.length ?? 0) > 1);
  return normalizeRelPath(rel);
}

function isProbablyBinary(bytes: Uint8Array): boolean {
  const sampleLen = Math.min(bytes.length, 4096);
  for (let i = 0; i < sampleLen; i++) {
    if (bytes[i] === 0) {
      return true;
    }
  }
  return false;
}

export async function readRequestedLocalFile(requestedPath: string): Promise<LocalFileReadResult> {
  const norm = normalizeRelPath(requestedPath);
  if (!norm) {
    return { file_path: requestedPath, status: "unavailable", reason: "Invalid or out-of-workspace path." };
  }
  const folders = vscode.workspace.workspaceFolders ?? [];
  if (!folders.length) {
    return { file_path: norm, status: "unavailable", reason: "No active workspace folder." };
  }

  const target = folders.flatMap((folder) => {
    const parts = norm.split("/");
    const variants = parts[0] === folder.name && parts.length > 1
      ? [parts.slice(1), parts]
      : [parts];
    return variants.map((relativeParts) => ({ folder, uri: vscode.Uri.joinPath(folder.uri, ...relativeParts) }));
  }).find(({ uri }) => toWorkspaceRelative(uri) === norm);
  if (!target) {
    return { file_path: norm, status: "unavailable", reason: "Path does not resolve inside an active workspace folder." };
  }
  const { folder, uri: targetUri } = target;

  if (folder.uri.scheme === "file" && targetUri.scheme === "file") {
    try {
      const rootReal = fs.realpathSync(folder.uri.fsPath);
      const targetReal = fs.realpathSync(targetUri.fsPath);
      const relCheck = path.relative(rootReal, targetReal);
      if (relCheck.startsWith("..") || path.isAbsolute(relCheck)) {
        return { file_path: norm, status: "unavailable", reason: "Symlink resolves outside the workspace." };
      }
    } catch {
      return { file_path: norm, status: "unavailable", reason: "Local file does not exist or cannot be accessed." };
    }
  } else {
    const rootStr = folder.uri.toString().replace(/\/+$/, "");
    const targetStr = targetUri.toString();
    if (!targetStr.startsWith(rootStr + "/")) {
      return { file_path: norm, status: "unavailable", reason: "URI resolves outside the workspace." };
    }
  }

  try {
    const stat = await vscode.workspace.fs.stat(targetUri);
    if (stat.size > MAX_LOCAL_FILE_BYTES) {
      return { file_path: norm, status: "unavailable", reason: "File exceeds 1 MiB size limit." };
    }
    const bytes = await vscode.workspace.fs.readFile(targetUri);
    if (bytes.byteLength > MAX_LOCAL_FILE_BYTES) {
      return { file_path: norm, status: "unavailable", reason: "File exceeds 1 MiB size limit." };
    }
    if (isProbablyBinary(bytes)) {
      return { file_path: norm, status: "unavailable", reason: "Binary files are not supported." };
    }
    const content = Buffer.from(bytes).toString("utf8");
    return {
      file_path: norm,
      status: "ok",
      content,
      content_hash: computeSha256(content),
    };
  } catch {
    return { file_path: norm, status: "unavailable", reason: "Failed to read file via workspace.fs." };
  }
}

interface RankedWorkspaceFile {
  uri: vscode.Uri;
  filePath: string;
  content: string;
  hash: string;
  score: number;
  snippets: Array<Record<string, unknown>>;
}

function searchTokens(query: string): string[] {
  return [...new Set((query.match(/[A-Za-z_][A-Za-z0-9_]*/g) ?? []).map((token) => token.toLowerCase()))].slice(0, 24);
}

async function withinDeadline<T>(operation: Thenable<T> | Promise<T>, deadline: number): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      Promise.resolve(operation),
      new Promise<T>((_, reject) => {
        timer = setTimeout(() => reject(new Error("Workspace search time limit reached.")), Math.max(0, deadline - Date.now()));
      }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

function workspaceSearchSnippet(content: string, tokens: string[]): { score: number; snippets: Array<Record<string, unknown>> } {
  const lines = content.split(/\r?\n/);
  const hits: Array<{ line: number; score: number }> = [];
  let score = 0;
  for (let index = 0; index < lines.length; index++) {
    const lowered = lines[index].toLowerCase();
    const matched = tokens.filter((token) => lowered.includes(token));
    if (matched.length) {
      score += matched.length;
      hits.push({ line: index + 1, score: matched.length });
    }
  }
  const topHits = hits.sort((a, b) => b.score - a.score || a.line - b.line).slice(0, 5).sort((a, b) => a.line - b.line);
  const snippets = topHits.map(({ line }) => {
    const start = Math.max(1, line - 2);
    const end = Math.min(lines.length, line + 2);
    return {
      start_line: start,
      end_line: end,
      text: lines.slice(start - 1, end).map((text, offset) => {
        const boundedLine = text.length > 240 ? `${text.slice(0, 237)}...` : text;
        return `${start + offset}: ${boundedLine}`;
      }).join("\n"),
    };
  });
  return { score, snippets };
}

export async function searchWorkspaceFiles(
  request: SearchWorkspaceRequestPayload,
  token?: vscode.CancellationToken
): Promise<WorkspaceSearchResponsePayload> {
  const searchDeadline = Date.now() + MAX_SEARCH_SCAN_MS;
  const folders = vscode.workspace.workspaceFolders ?? [];
  if (!folders.length) {
    return { request_id: request.request_id, workspace_id: request.workspace_id, status: "unavailable", candidates: [], files: [], candidate_count: 0, reason: "No active workspace folder." };
  }
  if (request.workspace_id !== getWorkspaceId()) {
    return { request_id: request.request_id, workspace_id: getWorkspaceId(), status: "unavailable", candidates: [], files: [], candidate_count: 0, reason: "Active workspace does not match the pending search request." };
  }
  if (!vscode.workspace.isTrusted) {
    return { request_id: request.request_id, workspace_id: request.workspace_id, status: "unavailable", candidates: [], files: [], candidate_count: 0, reason: "Workspace Trust is required before searching source files." };
  }
  const query = request.query.trim();
  const tokens = searchTokens(query);
  if (tokens.length === 0) {
    return { request_id: request.request_id, workspace_id: request.workspace_id, status: "no_results", candidates: [], files: [], candidate_count: 0, reason: "Search query contained no searchable identifiers or words." };
  }

  let uris: vscode.Uri[] = [];
  try {
    uris = await withinDeadline(vscode.workspace.findFiles("**/*", SEARCH_EXCLUDES, 5000, token), searchDeadline);
  } catch (error) {
    return {
      request_id: request.request_id,
      workspace_id: request.workspace_id,
      status: "unavailable",
      candidates: [],
      files: [],
      candidate_count: 0,
      reason: `VS Code could not enumerate workspace files (${error instanceof Error ? error.message : "search failed"}).`,
    };
  }

  const symbolUris = new Set<string>();
  try {
    const symbols = await withinDeadline(
      vscode.commands.executeCommand<vscode.SymbolInformation[]>("vscode.executeWorkspaceSymbolProvider", query),
      searchDeadline,
    );
    for (const symbol of symbols ?? []) {
      if (symbol.location?.uri) symbolUris.add(symbol.location.uri.toString());
    }
  } catch {
    // Language symbol providers are optional; filename and bounded content search remain available.
  }

  const pathRanked = uris
    .map((uri) => {
      const filePath = toWorkspaceRelative(uri);
      if (!filePath) return null;
      const lower = filePath.toLowerCase();
      const pathScore = tokens.reduce((sum, token) => sum + (lower.includes(token) ? 4 : 0), 0);
      const symbolScore = symbolUris.has(uri.toString()) ? 3 : 0;
      return { uri, filePath, pathScore, symbolScore };
    })
    .filter((entry): entry is NonNullable<typeof entry> => entry !== null)
    .sort((a, b) => (b.pathScore + b.symbolScore) - (a.pathScore + a.symbolScore) || a.filePath.localeCompare(b.filePath));

  const ranked: RankedWorkspaceFile[] = [];
  const unavailableCandidates: Array<{ filePath: string; score: number; reason: string }> = [];
  let scannedFiles = 0;
  let scannedBytes = 0;
  for (const candidate of pathRanked) {
    if (token?.isCancellationRequested) {
      return { request_id: request.request_id, workspace_id: request.workspace_id, status: "unavailable", candidates: [], files: [], candidate_count: ranked.length, reason: "Workspace search was cancelled." };
    }
    if (scannedFiles >= MAX_SEARCH_SCAN_FILES || scannedBytes >= MAX_SEARCH_SCAN_BYTES || Date.now() >= searchDeadline) break;
    scannedFiles++;
    try {
      const openDoc = vscode.workspace.textDocuments.find((doc) => doc.uri.toString() === candidate.uri.toString());
      let content: string;
      if (openDoc) {
        content = openDoc.getText();
      } else {
        const stat = await withinDeadline(vscode.workspace.fs.stat(candidate.uri), searchDeadline);
        if (stat.size > Math.min(request.limits.max_file_bytes, MAX_LOCAL_FILE_BYTES)) {
          if (candidate.pathScore + candidate.symbolScore > 0) {
            unavailableCandidates.push({ filePath: candidate.filePath, score: candidate.pathScore + candidate.symbolScore, reason: "Candidate exceeds the complete-file size limit." });
          }
          continue;
        }
        const bytes = await withinDeadline(vscode.workspace.fs.readFile(candidate.uri), searchDeadline);
        if (bytes.byteLength > Math.min(request.limits.max_file_bytes, MAX_LOCAL_FILE_BYTES)) {
          if (candidate.pathScore + candidate.symbolScore > 0) {
            unavailableCandidates.push({ filePath: candidate.filePath, score: candidate.pathScore + candidate.symbolScore, reason: "Candidate exceeds the complete-file size limit." });
          }
          continue;
        }
        if (isProbablyBinary(bytes)) continue;
        content = Buffer.from(bytes).toString("utf8");
      }
      const contentBytes = Buffer.byteLength(content, "utf8");
      if (contentBytes > Math.min(request.limits.max_file_bytes, MAX_LOCAL_FILE_BYTES)) continue;
      scannedBytes += contentBytes;
      if (scannedBytes > MAX_SEARCH_SCAN_BYTES) break;
      const textMatch = workspaceSearchSnippet(content, tokens);
      const score = candidate.pathScore + candidate.symbolScore + textMatch.score;
      if (score <= 0) continue;
      ranked.push({
        uri: candidate.uri,
        filePath: candidate.filePath,
        content,
        hash: computeSha256(content),
        score,
        snippets: textMatch.snippets,
      });
    } catch {
      // An unreadable/virtual file is skipped; other workspace candidates remain searchable.
      if (candidate.pathScore + candidate.symbolScore > 0) {
        unavailableCandidates.push({ filePath: candidate.filePath, score: candidate.pathScore + candidate.symbolScore, reason: "Candidate could not be read completely from the active workspace." });
      }
    }
  }

  ranked.sort((a, b) => b.score - a.score || a.filePath.localeCompare(b.filePath));
  const maxCandidates = Math.max(1, Math.min(request.limits.max_candidate_files, 20));
  const maxFiles = Math.max(1, Math.min(request.limits.max_full_files, 5));
  const maxTotal = Math.max(1, Math.min(request.limits.max_total_bytes, 5 * 1024 * 1024));
  const selectedCandidates = [
    ...ranked.map((candidate) => ({
      filePath: candidate.filePath,
      score: candidate.score,
      snippets: candidate.snippets,
      readable: true,
      reason: undefined as string | undefined,
    })),
    ...unavailableCandidates.map((candidate) => ({
      filePath: candidate.filePath,
      score: candidate.score,
      snippets: [] as Array<Record<string, unknown>>,
      readable: false,
      reason: candidate.reason,
    })),
  ].sort((a, b) => b.score - a.score || a.filePath.localeCompare(b.filePath)).slice(0, maxCandidates);
  const totalCandidateCount = ranked.length + unavailableCandidates.length;
  const selectedReadablePaths = new Set(selectedCandidates.filter((candidate) => candidate.readable).map((candidate) => candidate.filePath));
  const files: WorkspaceSearchFile[] = [];
  let returnedBytes = 0;
  for (const candidate of ranked) {
    if (!selectedReadablePaths.has(candidate.filePath)) continue;
    if (files.length >= maxFiles) break;
    const size = Buffer.byteLength(candidate.content, "utf8");
    if (size > request.limits.max_file_bytes || returnedBytes + size > maxTotal) continue;
    files.push({
      file_path: candidate.filePath,
      content: candidate.content,
      content_hash: candidate.hash,
      snippets: candidate.snippets,
    });
    returnedBytes += size;
  }

  const fullPaths = new Set(files.map((file) => file.file_path));
  const candidates = selectedCandidates.map((candidate, index) => ({
    file_path: candidate.filePath,
    rank: index + 1,
    score: candidate.score,
    snippets: candidate.snippets,
    full_file_available: candidate.readable && fullPaths.has(candidate.filePath),
    ...(candidate.readable ? { content_hash: ranked.find((item) => item.filePath === candidate.filePath)?.hash } : {}),
    ...(!candidate.readable
      ? { reason: candidate.reason }
      : !fullPaths.has(candidate.filePath)
        ? { reason: "Candidate was ranked but omitted by the complete-file response limits." }
        : {}),
  }));
  while (files.length > 0 && Buffer.byteLength(JSON.stringify({ request_id: request.request_id, workspace_id: request.workspace_id, status: "ok", candidates, files, candidate_count: totalCandidateCount }), "utf8") > 7 * 1024 * 1024) {
    files.pop();
  }
  const returnedPaths = new Set(files.map((file) => file.file_path));
  for (const candidate of candidates) {
    candidate.full_file_available = returnedPaths.has(candidate.file_path);
    if (!candidate.full_file_available && !candidate.reason) {
      candidate.reason = "Candidate was omitted by the complete-file response-size cap.";
    }
  }
  return files.length
    ? { request_id: request.request_id, workspace_id: request.workspace_id, status: "ok", candidates, files, candidate_count: totalCandidateCount }
    : candidates.length
      ? { request_id: request.request_id, workspace_id: request.workspace_id, status: "ok", candidates, files: [], candidate_count: totalCandidateCount, reason: "Candidates were found, but no complete source file fit the response limits." }
      : { request_id: request.request_id, workspace_id: request.workspace_id, status: "no_results", candidates: [], files: [], candidate_count: totalCandidateCount, reason: "No matching readable source files were found within the workspace scan and response-size limits." };
}
