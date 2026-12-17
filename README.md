# CodeAssist

CodeAssist is a VS Code coding assistant for investigating bugs in a selected source file. A VS Code extension collects the question, file snapshot, and optional diagnostics, then sends them to a Python backend. The backend retrieves relevant code, builds static context, and uses Gemini to investigate the issue. Progress is streamed into a concise trail; the final answer is shown in the extension, with the trail and exploration graph available to review.

## How an analysis works

1. The extension resolves the target from an `@file` selection or the active editor and captures its current contents, cursor or selection, and optional Terminal/Problems diagnostics.
2. The backend sanitizes and anchors supplied error logs, parses the file with Tree-sitter, creates syntax-aware chunks, and retrieves relevant code using dense CodeBERT embeddings and BM25 keyword search. It fuses candidate rankings and falls back to source order when retrieval is unavailable or weak.
3. Static analysis builds control-flow and data-flow context, identifies supported dependencies, and prepares bounded prompt context. Cross-file dependencies are requested from the extension, which reads files locally and returns their content to the active analysis.
4. Gemini explores the context through validated structured actions. The backend streams stage and analysis updates over WebSocket and returns a final result with warnings and an exploration graph.

Investigations maintain an evidence-backed ledger of unresolved questions. Gemini can request bounded local workspace searches and targeted retrieval of a specific unsupplied search candidate; the extension reads only the backend-selected workspace-relative path. Retrieved files are processed through the same parsing, retrieval, and static-analysis pipeline as the target file. Earlier chunks remain cached for explicit recall, while each prompt focuses on the currently relevant code.

Terminal reports are validated against retrieved source evidence and the active ledger. `resolved_lead_ids` closes the listed leads as `confirmed` for a bug report or `ruled_out` for a no-bug report. Other leads must be explicitly deferred with a valid ledger closure such as `unavailable` or `dismissed`. The backend records accepted closures in ledger history and the exploration graph; rejected model responses never modify the ledger.

The backend also maintains a session-scoped Redis chunk cache with a 30-minute sliding TTL, content-hash checks, and file-save invalidation. If Redis is not configured or unavailable, it uses an in-memory fallback.

## Repository layout

```text
src/codeassist_retrieval/   Python backend and analysis pipeline
tests/                      Backend tests
vscode-extension/           VS Code extension
vscode-extension/webview-ui/ React webview for the sidebar
STAGE_2_DESIGN_SPEC.md      Detailed architecture and protocol specification
```

## Requirements

- Python 3.11+
- Node.js and npm
- VS Code 1.93+
- Gemini API key
- CodeBERT-compatible embedding HTTP endpoint
- Redis (optional; in-memory caching is used when it is not configured)

## Configure and run the backend

From the repository root, create a virtual environment and install the Python package:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

Copy `.env.example` to `.env` and configure the services used by your environment:

```dotenv
HF_EMBEDDING_API=https://your-embedding-endpoint
HF_TOKEN=
REDIS_HOST=your-redis-host
REDIS_PORT=6379
REDIS_PASSWORD=your-redis-password
REDIS_SSL=true
```

The embedding endpoint accepts `{"text":"..."}` and returns an `embedding` numeric vector. `HF_TOKEN` is optional and is only used for endpoints that require a bearer token. Redis can be left unset for local use. Never commit `.env` or share service credentials.

Start the API:

```powershell
.\.venv\Scripts\python.exe -m uvicorn codeassist_retrieval.server.ws_app:app --host 127.0.0.1 --port 8000
```

The health endpoint is `http://localhost:8000/health` and should return `{"status":"ok"}`. The extension connects to `/ws/analyze/{session_id}`.

## Build and launch the extension

In a second terminal:

```powershell
cd vscode-extension
npm ci
npm.cmd run build:webview
npm.cmd run build
code --new-window --extensionDevelopmentPath="$PWD" "$PWD\.."
```

The last command opens a VS Code Extension Development Host with this repository as the workspace. Click the CodeAssist icon in the Activity Bar to open the sidebar.

For a local backend without TLS, set **CodeAssist: Backend Url** to `ws://localhost:8000`. The extension setting defaults to `wss://localhost:8000`, for a TLS-enabled backend. If you test the extension with a different workspace, set this in the Extension Development Host's User Settings (JSON):

```json
"codeassist.backendUrl": "ws://localhost:8000"
```

Open a source file in the workspace (or choose one with `@file`), enter a Gemini API key, write a question, and click **Analyze**. The key is stored using VS Code SecretStorage and sent to the backend for the analysis. While the request runs, the center area shows the trail. When it completes, it shows the result, with buttons to open the trail or exploration graph and a back button to return to the result.

## Development checks

Run backend tests from the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Run extension checks from `vscode-extension`:

```powershell
npm.cmd run typecheck
npm.cmd run build:webview
npm.cmd run build
```

The Redis integration tests need a reachable Redis instance. End-to-end analysis needs the configured embedding service and a valid Gemini API key.

## Security and operating notes

- The backend does not use a global Gemini key; the extension provides the user's key for each analysis.
- Workspace source is read by the extension and sent to the configured backend. The backend may send relevant code and sanitized diagnostics to Gemini and text to the configured embedding endpoint.
- Do not expose the local non-TLS `ws://` endpoint to an untrusted network. Use TLS (`wss://`) for a deployed backend.
- Analysis is bounded by file and message size limits, prompt token budgeting, retrieval and targeted-fetch limits, model-call budgets, and configurable maximum exploration depth.
- Cross-file source is not read directly by the backend. The extension responds to dependency requests using files in the open workspace.

See [STAGE_2_DESIGN_SPEC.md](STAGE_2_DESIGN_SPEC.md) for chunk schemas, retrieval policy, static analysis, diagnostics handling, orchestration, cache behavior, message formats, and safety limits.
