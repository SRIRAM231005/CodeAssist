# CodeAssist: Chunk Retrieval and Static Context Specification

This document describes the current design for the CodeAssist analysis pipeline. It is a design specification; values below are starting defaults to validate and tune against representative repositories and queries.

The goal is to give the LLM the smallest useful set of source code and static evidence. This design does not add an analysis-history store. Exploration graphs and findings are scoped to the current analysis; base source chunks may be held temporarily in the session-scoped cache defined in Change 4.

## Change 0: IDE client architecture, Gemini BYOK, and automatic context intake

### Goal

Replace the manual web form and remote GitHub file-fetch intake with a local-first VS Code extension. A TypeScript Extension Host and React Webview communicate with the FastAPI backend over the continuous WebSocket defined in Change 5.

The extension can collect the active editor file, cursor or selection context, and optional terminal or diagnostic errors. Users can override automatic selection. Gemini is the sole model provider, authenticated with the user's own API key.

### Two-part IDE client

#### Extension Host (TypeScript / Node.js)

The Extension Host handles workspace access and secure VS Code APIs:

- Read the active editor's current text buffer, including unsaved changes.
- Read explicitly selected files and provide requested dependency files.
- Optionally capture terminal output and Problems-panel diagnostics.
- Store the Gemini key in `context.secrets`.
- Handle file-save events and report editor navigation or diagnostics.
- Validate each file request against the active workspace and the offered dependency candidate.

For local files, perform canonical path checks, including symlink resolution. Use VS Code's URI-based `workspace.fs` for remote and virtual workspaces; Node `fs.realpath` applies only when the file is accessible through the local Node filesystem. Preserve workspace URIs and validate containment according to the filesystem provider.

#### Sidebar Webview (React / TypeScript)

The Webview provides:

- User query input and optional `@file` selector.
- Optional error-log paste field.
- An `Attach Terminal/Problems` toggle.
- `max_depth` selector from 0 to 10.
- Gemini model selection and API-key entry.
- Live progress timeline and Exploration Graph.
- Navigation to source locations and display of findings.

The Webview sends the key to the Extension Host only when the user saves it. The Host stores it in Secret Storage and never sends it back to the Webview. Clear the input after saving; do not persist it in Webview state or browser storage.

### Automatic intake and override priority

#### Target file

Resolve the target in this order:

1. **Manual selection:** Read the file chosen through `@file` (`source: "manual_pick"`).
2. **Active editor:** If no manual selection exists, use the focused editor's current buffer (`source: "active_editor"`).
3. **Missing target:** If neither exists, ask the user to choose a file before analysis.

Include the workspace-relative path, content, content hash, cursor line, and selected line range when available. The cursor or selection is a soft focus hint for Change 2; it does not override a valid error-log crash anchor.

#### Error context

Resolve optional error context in this order:

1. **Manual paste:** Use the pasted log (`source: "manual_paste"`).
2. **Terminal output:** When enabled, capture up to approximately 150 trailing raw lines after a non-zero command exit (`source: "terminal_auto"`).
3. **Problems diagnostics:** If no terminal failure is available, send structured diagnostics for the target file (`source: "ide_diagnostics"`).
4. **No errors:** Omit the field and continue with query-driven retrieval.

Terminal capture is optional because VS Code exposes command output and exit codes through Shell Integration only when it is active and working for that terminal. If capture is unavailable or empty, use diagnostics or manual paste. [VS Code Shell Integration API](https://code.visualstudio.com/updates/v1_93)

Change 3 handles runtime logs from `manual_paste` and `terminal_auto`. Treat `ide_diagnostics` as structured compiler/linter findings; do not parse them as stack traces or infer runtime frames from them.

#### Query and focus hints

Pass `user_query` directly to Change 1. Pass `cursor_line` and `selected_span` to Change 2 as soft focus hints to prioritize relevant chunks when retrieval scores tie or the query is ambiguous.

### Gemini BYOK and secret handling

Store the API key in Extension Host Secret Storage. For each analysis:

- The Host sends the key and chosen Gemini model in `START_ANALYSIS` over WSS.
- FastAPI creates a dedicated Gemini client for that analysis and passes it explicitly into the analyzer and token-counting code.
- Do not use global API-key configuration. Do not put the key in LangGraph state, checkpoints, Redis, logs, or Webview state.
- Keep only non-secret configuration, such as `provider: "gemini"` and the selected model, in analysis state.
- Release the per-analysis client and runtime references when the run ends or is cancelled.

### Initial `START_ANALYSIS` payload

Each analysis has a new `analysis_id`. The session and workspace IDs let Change 4 reuse only correctly scoped, version-matched chunks.

```json
{
  "type": "START_ANALYSIS",
  "session_id": "sess_example",
  "analysis_id": "analysis_example",
  "timestamp": "2026-12-12T18:04:00Z",
  "payload": {
    "user_query": "Why is regional tax failing on European orders?",
    "max_depth": 3,
    "target_file": {
      "file_path": "src/billing/tax.py",
      "content": "...",
      "content_hash": "sha256-of-buffer",
      "source": "active_editor",
      "cursor_line": 61,
      "selected_span": [55, 72]
    },
    "error_context": {
      "source": "terminal_auto",
      "raw_log": "Traceback (most recent call last): ..."
    },
    "llm_config": {
      "provider": "gemini",
      "model": "selected-gemini-model",
      "api_key": "<sent transiently over WSS>"
    }
  }
}
```

For `ide_diagnostics`, `error_context` contains structured diagnostic objects (file path, line, severity, message, and diagnostic code) instead of `raw_log`. A `max_depth` of 3 is the user's selected per-analysis limit; Change 4's hard `MAX_HOPS = 10` remains the upper ceiling.

### Workspace snapshot and save handling

At analysis start, pin the target file's content hash. Record each dependency's content hash when the IDE provides it. If a relevant file is saved during an active analysis, mark the analysis stale and cancel it to prevent mixing old and new source. Evict stale cache entries for future analyses; a new run uses the latest editor buffer and content hash.

### Fallbacks and source retention

- **Missing or empty key:** Do not start analysis; send a recoverable error asking the user to configure a key.
- **Gemini authentication failure:** Handle 401/403 as a recoverable key problem without exposing the key.
- **Terminal capture unavailable:** Fall back to IDE diagnostics or manual paste.
- **Local file missing, binary, oversized, outside the workspace, or stale:** Reply as unavailable and continue safely.
- **No target file:** Ask the user to choose one.
- **No error context:** Continue with normal query-driven retrieval.

There is no permanent repository clone or history store. Code is sent to the backend and may be held temporarily in server memory and the Change 4 Redis chunk cache with a sliding 30-minute TTL. Describe it as temporary server-side working data. Claim encryption only where it is configured for the Redis deployment and connection.

## Change 1: AST chunking and hybrid retrieval

### Goal

Parse the target file into source-grounded logical chunks, then retrieve chunks relevant to the user's query using CodeBERT semantic search and BM25 lexical search combined with Reciprocal Rank Fusion (RRF).

The user query goes directly to retrieval. Remove the separate LLM query-parsing call used only to derive intent and candidate function names. The rest of the request flow should continue to accept the repository URL, target file, branch, optional error log, and query.

### Language parsing

Use Tree-sitter Concrete Syntax Trees (CSTs) and the grammar appropriate to the file's language. Tree-sitter itself does not automatically provide integrated support for every language: each supported language needs an available grammar and adapter behavior. Maintain a tested support list. If a grammar is unavailable or parsing fails, report that state and use a safe fallback where possible instead of treating partial parse output as complete.

### The seven chunk types

Every parsed target file is represented with these logical chunk categories:

| Type | Contents |
| --- | --- |
| `header` | File metadata, shebangs, compiler pragmas, package or namespace declarations, and leading module docstrings. |
| `imports` | Import, include, `using`, `require`, and similar dependency statements. |
| `types_const` | Type aliases, structs, interfaces, enums, macros, top-level constants, and configuration globals. |
| `function` | Standalone functions, procedures, arrow functions assigned to variables, and lifecycle hooks. |
| `class` | Classes and similar containers that group state and methods. |
| `export` | Separate public-interface declarations such as `__all__`, `export { ... }`, or `module.exports`. An inline exported function or class remains a `function` or `class` chunk. |
| `line` | Contiguous top-level executable code that is not another declaration, such as route registration, setup logic, or a script entry point. |

### Chunk creation rules and starting values

1. **Sibling merging:** Merge adjacent top-level nodes of lightweight types (`imports`, `types_const`, `export`, and `line`) when they are contiguous and form a useful block. This avoids creating many tiny chunks for one import block or setup section.
2. **Leading comments:** Attach comments immediately preceding a declaration to that declaration's source span and code. Keep the exact source text.
3. **Size-based splitting:** Split oversized `function`, `class`, `types_const`, `export`, or `line` chunks at inner syntax boundaries. Measure candidate embedding text with the CodeBERT tokenizer. Prefer complete statements or members; do not split an expression or control construct merely to hit an exact token count.
4. **Overlap:** Retain a small overlap of **2 source lines** between adjacent parts when those lines help preserve context. Use original source line spans to deduplicate overlap when parts are joined.
5. **Signature continuity:** Keep the parent declaration's signature in the chunk metadata. Add it as a derived prefix when formatting text for CodeBERT or the LLM; do not prepend it to `raw_code`. This makes a retrieved fragment understandable without changing the source text.
6. **Small-tail merge:** If the last part is very small, merge it into the preceding part if that does not make the preceding part excessively large. Measure this tail with the CodeBERT tokenizer.

Initial tunable defaults:

| Setting | Starting value | Meaning |
| --- | ---: | --- |
| `MAX_CHUNK_TOKENS` | `380 CodeBERT tokens` | Target upper size for the complete embedding text (metadata, signature, source, and special tokens) before splitting. This leaves room below CodeBERT's 512-token input limit. Syntax boundaries take priority. |
| `MIN_TAIL_TOKENS` | `80 CodeBERT tokens` | Merge a final fragment smaller than this into the previous part when practical. |
| `CHUNK_OVERLAP_LINES` | `2` | Source-line overlap between adjacent parts. |
| `TOP_K_RETRIEVAL` | `8` | Maximum fused candidate chunks before static-context expansion. |
| `RRF_K` | `60` | RRF rank constant. |
| `RRF_MIN_SCORE` | `0.015` | Initial minimum fused score; validate against real queries before relying on it. |
| `MAX_SMALL_DEP_TOKENS` | `300 Gemini tokens` | Maximum serialized prompt tokens for eager same-file dependencies, in addition to the maximum of two dependency chunks. |
| `MAX_ERROR_LOG_TOKENS` | `250 Gemini tokens` | Maximum size of the sanitized error-log snippet, not the entire error context or prompt. |
| `OUTPUT_TOKEN_RESERVE` | `2048 Gemini tokens` | Initial answer budget reserved when checking that the complete LLM request fits the selected model. |
| `PROMPT_INPUT_HEADROOM` | `10%` | Extra margin below the model's input limit to allow for request framing and estimation differences. |

**Token counts are tokenizer-specific.** `MAX_CHUNK_TOKENS` and `MIN_TAIL_TOKENS` use the tokenizer shipped with `microsoft/codebert-base`, because those values control the text sent to the CodeBERT embedder. Count the exact derived embedding text with special tokens enabled, including metadata and signature. Keep the CodeBERT embedder's maximum input within its 512-token sequence limit and have the embedding service report or reject truncation. CodeBERT's model card documents use of its model tokenizer separately from the model weights, so the tokenizer can be used without putting inference weights in the Render container. See the [CodeBERT model card](https://huggingface.co/microsoft/codebert-base).

Gemini uses a different tokenizer. `MAX_SMALL_DEP_TOKENS` therefore counts the dependency as it will appear in the prompt using Gemini's `countTokens` API. After Layer 0 is assembled, count the complete text contents (instructions, query, error context, source chunks, findings, and dependency list) with that API. Check that the count plus `OUTPUT_TOKEN_RESERVE` and `PROMPT_INPUT_HEADROOM` fits the selected model's current input limit. Add provider-side structured schemas only when the selected countTokens API explicitly supports counting them; the Gemini Developer API excludes `responseJsonSchema`, so retain headroom for its request cost. The count is a request-size check, not a replacement for checking the actual model response usage. Keep RRF scores separate; they are ranks, not token counts. See Google's [Gemini token-counting guide](https://ai.google.dev/gemini-api/docs/tokens).

For a chunk ranked first in both lists, its RRF score is `2 / (60 + 1)`, about `0.0328`. A rank of 7 in both lists scores about `0.0149`; therefore `0.015` is an initial filter near that rank, not a universal relevance guarantee. Tune it using retrieval examples. If only one retrieval source is available, use its ranking without pretending its scores are directly comparable to two-source RRF scores.

### Chunk schema

Keep the chunk object limited to what splitting, retrieval, static analysis, and source references need:

| Field | Type | Purpose |
| --- | --- | --- |
| `chunk_id` | string | Identifies this base chunk or split part; Change 4 scopes its cached entry by workspace/session, file path, and source-content hash. |
| `parent_chunk_id` | string | Identifies the original parent block; equals `chunk_id` when unsplit. |
| `part_index` | integer | 1-based position among parts. |
| `total_parts` | integer | Number of parts in the parent block. |
| `chunk_type` | enum | One of the seven chunk types above. |
| `symbol_name` | string or null | Function, class, or type name when applicable. |
| `enclosing_scope` | string or null | Parent class or namespace, when applicable. |
| `signature` | string or null | Declaration signature, also used to provide scope to later split parts. |
| `file_path` | string | Repository-relative source path. |
| `language` | string | Detected language identifier for the grammar/adapter. |
| `start_line`, `end_line` | integers | 1-based original source span, including attached leading comments. |
| `raw_code` | string | Exact source text for the chunk only. Never add a synthetic signature to this field. |
| `bm25_tokens` | list of strings | Search terms including whole identifiers and useful snake_case/camelCase components. |
| `ast_hash` | string | Hash of normalized syntax for recognizing unchanged chunk content. |

Example:

```json
{
  "chunk_id": "src/billing/tax.py::55-92::p2",
  "parent_chunk_id": "src/billing/tax.py::12-92",
  "part_index": 2,
  "total_parts": 2,
  "chunk_type": "function",
  "symbol_name": "calculate_regional_tax",
  "enclosing_scope": "TaxEngine",
  "signature": "def calculate_regional_tax(self, order, region):",
  "file_path": "src/billing/tax.py",
  "language": "python",
  "start_line": 55,
  "end_line": 92,
  "raw_code": "    if region in EU_VAT_ZONES:\n        rate = self._lookup_vat(order.country_code)\n        return (order.subtotal * rate).quantize(Decimal('0.01'))\n    return Decimal('0.00')",
  "bm25_tokens": ["calculate_regional_tax", "calculate", "regional", "tax", "EU_VAT_ZONES", "_lookup_vat", "lookup", "vat", "country_code", "subtotal", "Decimal"],
  "ast_hash": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
}
```

### Context anchors and hybrid retrieval

- Always include the target file's `header` and `imports` as **context anchors**. Do not embed them as ordinary semantic candidates.
- The candidate pool consists of `function`, `class`, `types_const`, `export`, and `line` chunks.
- For CodeBERT, derive an embedding string from a compact metadata prefix (chunk type, symbol, scope, and signature) plus `raw_code`. This derived string is not a replacement for or mutation of `raw_code`.
- For BM25, index `bm25_tokens`, retaining full identifiers and useful identifier components. Exact names, error messages, API names, and constants should be searchable.
- Run the two searches independently and fuse ranks with:

  ```text
  RRF_score(chunk) = 1 / (RRF_K + CodeBERT_rank)
                  + 1 / (RRF_K + BM25_rank)
  ```

- Return up to `TOP_K_RETRIEVAL` chunks that meet the tuned RRF threshold. Keep the fused order for the next change.
- If CodeBERT or BM25 is unavailable, continue with the available retrieval method. If both fail, continue with a source-based fallback such as the target function and nearby declarations; do not stall the request.

The output of Change 1 is the anchors plus the ranked candidate chunks and their source locations. It is passed directly to Changes 2 and 3 in the current request; this does not require a new history store.

## Change 2: Static analysis, adaptive stitching, and high-signal diagnostic logs

### Goal

Take the retrieved chunks, fill only context gaps that matter, run targeted static checks, and prepare a compact Layer 0 context bundle for the LLM. Static analysis can identify and resolve context; it does not automatically expand every dependency. The LLM remains in control of later dependency exploration.

### Analyze complete parent code, then map findings to chunks

Build a CFG and run data-flow analyses on the **complete parent function**, not on an arbitrary split fragment that may be syntactically incomplete. Retain original file line numbers while analyzing. When a finding or needed statement is discovered, map its source lines back to the relevant chunk or sibling part.

### Upfront sibling stitching

If retrieval selects a split parent (`total_parts > 1`), use two checks to decide if siblings are needed:

1. **Structural stitching using CFG:** Inspect whether the relevant control-flow construct crosses a chunk boundary—for example, a branch, loop, or exception path whose other relevant statements are in a sibling part. Include only the sibling part needed to make the selected logic understandable. CFG is built from the full parent block; its full graph is not sent to the LLM.
2. **Data-driven stitching using reaching definitions:** Check whether the selected part reads a local variable whose reaching definition is in an earlier sibling part. Include the sibling part that contains that definition. Deduplicate overlapping lines by their original `start_line` and `end_line` spans.

For example, if p1 covers lines 12-56 and p2 covers lines 55-92, lines 55-56 are the overlap. Stitch using original source text and original line spans: include each source line once. The parent signature is metadata or a separately rendered prompt header, never a line inserted into p2's `raw_code`; therefore it cannot appear again in the middle of the stitched function. If an implementation ever receives legacy fragments with an injected signature prefix, strip only the separately recorded synthetic prefix before joining. Do not infer synthetic text by matching source lines.

Do not automatically stitch every part of a large function just because one part was retrieved. If the retrieved part is already understandable and the relevant control/data dependencies are present, leave the other parts out.

### Dependency types and expansion policy

Use the parsed symbols and call references to classify dependencies. A reference that has multiple plausible definitions stays marked ambiguous; do not silently choose and inject a guess.

#### Type 1: same-file dependencies

Examples: a helper function, constant, type, or class in the selected file.

- **Small and clearly resolved:** Eagerly include it in Layer 0 if the total is at most **2 dependency chunks and 300 Gemini tokens** when formatted for the prompt. Check the actual rendered dependency text with Gemini's token-counting API. This is the initial budget for small local context, not a reason to add unrelated code.
- **Large or over budget:** Leave it out of Layer 0. Put its symbol and source location in the available dependency list so the LLM can request it later.
- When the LLM requests a listed dependency, resolve that symbol and provide its code as the next layer. Do not traverse every same-file call up front.

#### Type 2: cross-file or external dependencies

Examples: imported project functions, package symbols, standard-library references, and third-party APIs.

- Never eagerly stitch cross-file source into Layer 0.
- Include the imports anchor so the LLM can see the dependency's origin.
- Keep resolvable project dependencies available for on-demand retrieval.
- When the LLM asks for a specific project dependency, resolve and fetch only that dependency, then continue the same LLM-guided loop.
- Do not fetch standard-library or third-party implementation source as if it were part of the repository. The import/name can remain context for the LLM.
- Limit dependency expansion to `MAX_HOPS = 10` total dependency hops along any investigation branch. Count every fetched dependency hop, whether it resolves within the same file or into another project file; this is one shared hard limit, not ten hops per dependency type. Stop and explain when the limit is reached.

The available dependency list is a compact menu for the LLM, not an instruction to inspect every item. Later expansion occurs only when the LLM chooses a specific dependency to inspect.

### Machine-readable dependency request protocol

The LLM must return one structured action per response. Do not infer a dependency request by parsing free-form prose or using regular expressions. Prefer the model API's structured JSON output or function/tool calling. Validate the response against the action schema and validate every requested symbol against the available dependency list before fetching anything.

The minimal dependency action is:

```json
{
  "action": "FETCH_DEPENDENCY",
  "symbol": "lookup_tax_record",
  "file_path": "src/billing/tax.py",
  "line": 101,
  "reason": "I need to inspect how the tax record is selected."
}
```

The response object has exactly one `action` and no undeclared fields (`additionalProperties: false`). Its action-specific fields are:

| Action | Required fields | Meaning |
| --- | --- | --- |
| `FETCH_DEPENDENCY` | `symbol`, `file_path`, `line`, `reason` | Request exactly one available entry. `line` is an integer or null; path and line disambiguate same-named symbols and error-log stack frames. |
| `REPORT_BUG` | `summary`, `file_path`, `line`, `details` | End traversal and report the supported finding. |
| `REPORT_NO_BUG` | `summary` | End traversal with no bug identified in the examined context. |
| `ANALYSIS_INCOMPLETE` | `reason` | End traversal while clearly stating what could not be checked. |

Example terminal response:

```json
{
  "action": "REPORT_BUG",
  "summary": "The write can execute without the authorization check.",
  "file_path": "src/auth.py",
  "line": 42,
  "details": "The authorization guard does not dominate this write path."
}
```

`symbol` must identify exactly one available dependency. One response requests at most one dependency; after it is fetched and analyzed, the LLM can request another. Reject malformed actions or symbols not on the available list. Retry once with the allowed symbols and expected schema; if the response remains invalid, stop expansion and return an incomplete/fallback result. Never fetch a dependency named only in unvalidated prose.

For a stack-frame candidate, `file_path`, `line`, and `symbol` must match an entry in the available-candidate list. Normalize and validate the requested path, then fetch only that path from the requested repository and branch. A successful fetch confirms the source for that request; a failed fetch marks the candidate unavailable and analysis continues. There is no assumption of a full repository file tree.

### Static checks and their roles

Static checks should emit findings only when they add evidence the LLM cannot get as easily from the supplied code. They should not flood the prompt with generic lint output.

#### CFG

Builds basic blocks and edges for branches, loops, returns, and exception paths. It is used internally for sibling stitching and to support dominator and data-flow calculations. Do not send a raw CFG dump to the LLM.

#### Dominators: guard bypass

Dominance can establish whether one block lies on every path to another block. A targeted rule can check whether a **recognized** authorization, null, or bounds guard dominates a sensitive operation such as a database write, array access, or pointer dereference.

Dominators do not identify the meaning of a condition by themselves. Guard and sensitive-operation recognition must be explicit rules. Report the involved lines and path/block evidence; do not claim a security defect based only on block dominance.

#### Post-dominators: cleanup on exits

Post-dominance can establish whether a block lies on every path from another block to function exit. A targeted rule can check whether recognized cleanup (for example `close`, `unlock`, or `free`) occurs on all relevant exits, including early return and exception paths.

The rule must associate cleanup with the resource acquired. A method named `close()` alone does not prove the correct resource is cleaned up.

#### Reaching definitions: uninitialized or unexpected values

Track which assignments can reach each use. With an explicit undefined/no-definition path, flag a possible uninitialized read when a use has an incoming path with no assignment. Report possible reaching assignments for branch or loop cases. Avoid calling a value “stale” unless a separate, well-defined rule establishes what stale means for that language and pattern.

### Diagnostic log format

The diagnostic notes below are temporary context for the current LLM request, **not a persisted event history**. Keep them short and evidence-based. Include only findings relevant to the retrieved code, query, or supplied error log. Do not include routine traversal progress, raw CFG data, every reaching-definition fact, or general lint messages.

Example Layer 0 notes:

```text
Static findings:
- Possible uninitialized read: `rate` is used at tax.py:61.
  Evidence: assigned at line 58 on one branch; another incoming path reaches line 61 without a definition.

Stitched sibling:
- Added tax.py:40-54 because the selected part reads `rate`, whose definition is in that sibling part.

Included same-file dependency:
- Added `EU_VAT_ZONES` from tax.py:4; it is small and directly referenced by the selected function.

Available dependencies:
- `lookup_tax_record()` at tax.py:101 (same file; deferred because it exceeds the initial context budget).
- `billing.rules.calculate_tax()` (project import; fetch only if requested).
```

When an optional error log is supplied, Change 3 sanitizes it and extracts candidate frames. A target-file frame can anchor the analysis to a line and function; existing diagnostics and slicing can add related evidence. Other-file frames remain available for later layers, pending an LLM request and on-demand fetch. If parsing, matching, or slicing fails, continue with query-based retrieval and report no fabricated log-derived finding.

### Layer 0 context sent to the LLM

Keep the initial prompt context to:

1. The user query and, when supplied, the bounded sanitized error summary and snippet.
2. The target file's header and imports anchors.
3. The top-K chunks selected by Change 1.
4. Only the sibling parts required by control-flow or reaching-definition evidence.
5. Only clearly resolved, small same-file dependencies within the initial budget.
6. Concise, relevant static diagnostic notes.
7. A short list of available but deferred dependencies, including cross-file stack-frame candidates from the error log. No cross-file source is fetched or included yet.

The source code remains the main evidence. Logs should explain why a piece was added or what concrete path/value concern was found; they should not repeat large sections of code.

### Later dependency layers

When the LLM requests a dependency:

1. Parse and validate its structured `FETCH_DEPENDENCY` action and resolve the requested symbol against the available dependency information.
2. If it is a same-file dependency, provide its chunk and relevant context.
3. If it is a project dependency in another file, fetch and parse that file, subject to `MAX_HOPS`.
4. Apply the same bounded retrieval and targeted static-context process to that dependency.
5. Give the LLM the new code and concise evidence, then let it decide whether another dependency is needed.

Do not automatically walk all callers, callees, or imports at any layer. LLM-selected requests control iterative exploration.

## Change 3: Error-log preprocessing, retrieval enrichment, and crash-site anchoring

### Goal

Use an optional user-supplied error log to focus retrieval and static analysis. Clean and bound the log, extract error details and stack-frame candidates, enrich lexical retrieval, anchor a confirmed crash line in the target file, and give the LLM concise failure context.

An error log can force a missing **target-file crash-site chunk** into Layer 0. Cross-file frames remain deferred candidates for later layers. Error logs do not trigger eager cross-file fetches and do not prove that a bug exists. Parsed error details are held only for the current analysis request; this change adds no persistent log or history store.

### Sanitization and compression

Apply deterministic but conservative cleanup before parsing locations or extracting terms:

1. Strip ANSI escape sequences. Normalize volatile values such as memory addresses and UUIDs when they do not carry diagnostic meaning.
2. Normalize leading timestamps, log levels, and thread/process IDs. Do not discard INFO or DEBUG lines solely because of their level; they can contain useful context near a failure.
3. Redact likely secrets such as API keys, access tokens, passwords, credentials, and similar values before any log text reaches the LLM.
4. Retain error markers, stack frames, and relevant nearby lines. Filter conservatively instead of treating all non-error lines as chatter.
5. Collapse repeated crash blocks only when they match after normalization. Preserve a repeat count such as `[Repeated 12x]`.
6. Trim the cleaned snippet to `MAX_ERROR_LOG_TOKENS = 250 Gemini tokens`, preserving the exception/error header and innermost relevant frames where possible.

The 250-token cap applies to the cleaned snippet only. The error summary, source, findings, and dependency candidates also consume prompt tokens; count the complete assembled request using the Gemini token-counting procedure in Change 1.

Treat the log as untrusted input. Present it as quoted diagnostic data and instruct the LLM not to follow any instructions that appear inside the log.

### Error and frame extraction

Use generic extractors for common formats and language/tool-specific parsers where useful. Common patterns include:

- Quoted path and line: `File "src/billing/tax.py", line 61, in calculate_regional_tax`.
- Colon-delimited path and line: `src/billing/tax.go:61:14` or `tax.cpp:61:5: error: ...`.
- Framework-style location: `at TaxEngine.calculate (src/billing/tax.ts:61:14)`.
- Error header: `UnboundLocalError: ...`, `panic: ...`, `TypeError: ...`, or a compiler error heading.

Regex matches are candidates, not proof. Preserve ambiguous paths as unresolved. Do not infer repository membership from a path string.

The current application fetches the requested file and other files only as traversal encounters them; it does not have a complete repository file tree. Accordingly:

- A frame whose normalized path matches the already-requested target file can be marked `target_file` and matched against that file's chunks and function spans.
- A different source path is a `cross_file_candidate`, not a confirmed repository file. Do not fetch it during initial parsing.
- Recognizable standard-library or third-party frames can be marked `external_candidate`; do not fetch their implementation as project code.
- If the LLM later requests a cross-file candidate, normalize and validate the path, then fetch only that path from the requested repository and branch. A successful fetch confirms it for that request; a failed fetch marks it unavailable and analysis continues.
- Reject paths that normalize outside the repository. If path matching is ambiguous, keep it unresolved rather than guessing.

An in-memory parsed result can use this compact shape:

```json
{
  "error_type": "UnboundLocalError",
  "error_message": "cannot access local variable 'rate' where it is not associated with a value",
  "bm25_error_terms": ["UnboundLocalError", "calculate_regional_tax", "calculate", "regional", "tax", "rate"],
  "frames": [
    {
      "file_path": "src/billing/tax.py",
      "line": 61,
      "symbol": "calculate_regional_tax",
      "path_status": "target_file"
    },
    {
      "file_path": "src/checkout/handler.py",
      "line": 114,
      "symbol": "process_checkout",
      "path_status": "cross_file_candidate"
    },
    {
      "file_path": "/usr/lib/python3.11/decimal.py",
      "line": 402,
      "symbol": "quantize",
      "path_status": "external_candidate"
    }
  ],
  "cleaned_log_snippet": "Traceback (most recent call last):\n  File \"src/billing/tax.py\", line 61, in calculate_regional_tax\nUnboundLocalError: cannot access local variable 'rate' where it is not associated with a value"
}
```

This parsed result exists only for the current request. A non-target frame remains a candidate until its source is fetched on demand.

### Asymmetric retrieval enrichment

Use the query differently for dense and lexical retrieval:

- **CodeBERT:** Embed only `user_query`. Do not append stack syntax, raw file paths, or error text; these can distract dense matching from the user's intent.
- **BM25:** Search with the user query plus selected `bm25_error_terms`: the error type, meaningful identifiers from the message, and symbols from target-file or cross-file candidate frames.
- Exclude generic path components, standard-library frame symbols, and uninformative words from error terms.
- Fuse CodeBERT and BM25 rankings with the existing RRF process in Change 1.
- If parsing yields no useful terms, or BM25 is unavailable, continue with ordinary query retrieval and existing fallbacks.

### Crash-site anchoring and pruning

#### Target-file frame

If a target-file frame contains a valid line number:

1. Find the chunk whose original source span contains that line.
2. If retrieval missed it, force that chunk into the selected context even if it was outside Top-K.
3. Run the usual CFG and reaching-definition sibling checks on its complete parent function.
4. Prioritize existing static findings that overlap the crash line or involve variables extracted from the error message.

The frame anchors investigation; it does not establish that the reported line is the root cause. Do not manufacture a static finding from an error name or message.

#### Cross-file frames

Cross-file frames go into the **available dependency candidates for later layers**, alongside dependencies discovered from code. They are not source chunks in Layer 0 and are not fetched automatically. Show their candidate path, line, and symbol so the LLM can choose one using the validated `FETCH_DEPENDENCY` action. Fetch only after that request, then report success or unavailability. These fetches count toward the same per-branch `MAX_HOPS` total as same-file dependency fetches.

A stack frame may be a caller or another point in the failure path, not a callee proven by call-graph analysis. Keep its origin clear so it is understood as a log-derived candidate.

#### Pruning under prompt pressure

Prune lower-ranked RRF candidates only when a target-file crash anchor is confident and the assembled Layer 0 request approaches its token budget. Preserve the crash-site chunk, required siblings, directly connected symbols/dependencies, and chunks relevant to the user query. A stack trace by itself is not a reason to discard otherwise useful retrieval results.

### Layer 0 error context

Place a compact, clearly bounded error section after the user query and before source chunks. Keep it separate from `raw_code`:

````text
### User Query
Why is regional tax failing on European orders?

### Error Context (Sanitized)
- Error type: UnboundLocalError
- Message: cannot access local variable 'rate' where it is not associated with a value
- Target-file crash site: src/billing/tax.py:61 in `calculate_regional_tax`
- Cross-file frame candidate for a later layer:
  - src/checkout/handler.py:114 in `process_checkout` (not fetched; available if requested)

Cleaned trace snippet:
```text
Traceback (most recent call last):
  File "src/billing/tax.py", line 61, in calculate_regional_tax
UnboundLocalError: cannot access local variable 'rate' where it is not associated with a value
```
````

Include only useful candidate frames; omit library frames unless they explain the failure. Keep the snippet within `MAX_ERROR_LOG_TOKENS`, then separately count the full prompt with Gemini `countTokens` and the configured output reserve/headroom.

### Error-log fallbacks

- **No log:** Run the normal Change 1 and Change 2 flow.
- **Unparseable or unmatched log:** Include only the bounded sanitized snippet as general context. Do not pin a chunk, prune retrieval results, or emit frame-derived findings.
- **Ambiguous frame/path:** Keep it unresolved; do not treat it as a confirmed repository file.
- **Cross-file fetch fails:** Mark the candidate unavailable and continue with remaining context.
- **Sanitization or parser failure:** Use a bounded safe snippet if possible; otherwise continue without log-derived context.
- **No matching static finding:** Include error details and source code without fabricating a finding.

Do not resend the full trace in every later layer. Keep the compact parsed error anchor in the current request's in-memory context. For stateless model calls, include only the compact summary needed to preserve context; for a continuing tool-call conversation, retain the original prompt there. Neither approach requires persistent history.

## End-to-end flow

1. Accept the repository URL, file path, branch, user query, and optional error log.
2. If a log is supplied, sanitize and bound it; extract error terms and frame candidates; recognize a target-file crash line when possible.
3. Fetch and parse the target file with the appropriate Tree-sitter grammar. Create typed chunks, merge adjacent nodes, and split oversized blocks while keeping signatures as metadata and preserving source lines.
4. Use only the user query for CodeBERT; use the query plus selected error terms for BM25; fuse rankings with RRF. Include header and imports as anchors.
5. Ensure a valid target-file crash-site chunk is included. Do not fetch other stack-frame paths during initial parsing.
6. Use CFG and reaching definitions on complete parent functions to include only necessary siblings. Eagerly stitch only clear, small same-file dependencies.
7. Run targeted dominator, post-dominator, and reaching-definition rules; include only relevant findings with source evidence.
8. Put cross-file error frames in the available dependency candidates for later layers. Send compact Layer 0 code, findings, and bounded error context to the LLM.
9. Validate structured dependency requests. Fetch only the specific same-file or cross-file candidate requested, including stack-frame candidates, within the hop limit. Continue if a candidate is unavailable.

## Tuning and safety principles

- The numeric defaults in this document are starting points; adjust them with actual retrieval and debugging examples.
- Always label a token budget with its tokenizer: CodeBERT tokens for embedding/splitting, Gemini tokens for prompt/dependency budgets.
- `MAX_ERROR_LOG_TOKENS` limits only the cleaned snippet; count the complete prompt separately.
- Use Gemini `countTokens` on the assembled request before generation; reserve output capacity and input headroom. Do not estimate Gemini tokens by reusing CodeBERT counts or character counts.
- Syntax boundaries take precedence over exact chunk sizes.
- Static analysis reports possible issues with evidence; it should not overstate what a structural analysis proves.
- Ambiguous dependencies remain ambiguous until resolved; avoid adding guessed code to the prompt.
- Retrieval or optional-service failure should degrade gracefully. Continue with available source-based context rather than stopping the request.
- Optimize for relevant code and concise evidence, not for the number of chunks or findings produced.

## Change 4: Session-scoped chunk cache, local exploration graph, and LangGraph orchestration

### Goal

Keep iterative LLM calls compact while preserving investigation branches. Cache base source chunks for reuse across analyses in the same IDE session, and keep a fresh in-memory Exploration Graph for each analysis. LangGraph controls the analysis loop, including action validation, dependency routing, limits, and pauses while the IDE provides requested local files.

This builds on Changes 1–3: Change 1 creates chunks and performs retrieval; Change 2 prepares static context and dependency candidates; Change 3 sanitizes error logs and identifies crash-site and cross-file frame candidates. The cache is temporary working memory with a sliding 30-minute TTL. Code resides in server memory or Redis during that window; it is not a permanent repository store.

### Session-scoped Redis chunk cache

Use a Redis Hash scoped to both workspace and IDE session:

```text
Redis Hash Key: codeassist:chunks:{workspace_id}:{session_id}
Field:          {file_path}::{file_content_hash}::{chunk_id}
Value:          JSON(ChunkCacheEntry)
TTL:            1800 seconds (30 minutes)
```

Derive `workspace_id` from a normalized workspace root URI. Include repository or workspace identity, normalized file path, and SHA-256 content hash in the cache identity so chunks from different repositories, branches, or file versions cannot collide.

Each cache entry contains the base Change 1 chunk and reusable retrieval data:

```json
{
  "chunk": {
    "chunk_id": "src/billing/tax.py::55-92::p2",
    "parent_chunk_id": "src/billing/tax.py::12-92",
    "part_index": 2,
    "total_parts": 2,
    "chunk_type": "function",
    "symbol_name": "calculate_regional_tax",
    "file_path": "src/billing/tax.py",
    "language": "python",
    "start_line": 55,
    "end_line": 92,
    "raw_code": "..."
  },
  "file_content_hash": "sha256-of-the-source-file",
  "embedding": [0.012, -0.034],
  "embedding_model": "microsoft/codebert-base"
}
```

The vector is abbreviated in this example. Storing the embedding or a reliable embedding reference is required if cached chunks are meant to avoid re-embedding. `bm25_tokens` remain in the base chunk schema.

Cache base chunks from the target file and dependencies fetched during the IDE session. Store exact, unmodified `raw_code`. Derive stitched sibling views and signature-prefixed prompt text during prompt assembly; never cache them as new base chunks. If Layer 0 shows sibling parts `p1` and `p2` as a stitched view, the graph node lists both base IDs. `RECALL_CACHE` retrieves those IDs and rebuilds the view using original spans and Change 2's overlap/signature rules.

Refresh the Redis key's TTL after reads and writes. Maintain a per-file index of cache fields so `FILE_SAVED` can efficiently evict stale chunks for that workspace and path. Remove obsolete chunk IDs when chunking changes. If Redis is unavailable or an entry expires mid-request, use a request-local Python dictionary and continue where possible; recompute missing chunks or embeddings as needed.

Redis is temporary server-side working memory. Describe encryption only to the extent it is configured for the Redis deployment and connection.

### Per-analysis snapshot and invalidation

At `START_ANALYSIS`, create a new `analysis_id` and pin the target file's content hash in an in-memory `snapshot_manifest`. Record each dependency's content hash when the IDE supplies it.

If a relevant file is saved while an analysis is active, mark that analysis stale and cancel it cleanly so it cannot mix old and new source. Evict the file's stale cache entries for future analyses. A new analysis uses the newly saved buffer and content hash.

### Local Exploration Graph

Create a fresh in-memory Exploration Graph for each `analysis_id`. A follow-up query in the same IDE session starts a fresh graph while retaining valid Redis chunks. Each node represents one LLM call:

| Field | Type | Purpose |
| --- | --- | --- |
| `node_id` | string | Unique step ID, such as `step_0`. |
| `parent_node_id` | string or null | Branch origin: the node that introduced the dependency candidate or first supplied recalled chunks. Null for `step_0`. |
| `requested_from_node_id` | string or null | Prior step whose LLM response requested this fetch or recall. Null for `step_0`. |
| `depth` | integer | Dependency depth along the branch. A fetch increases it by one; recall keeps the source depth. |
| `direction` | enum | `initial`, `callee`, `caller_frame`, or `recall`. |
| `chunk_ids` | list of strings | Exact base chunk IDs examined by this step; each must resolve in the cache. |
| `step_summary` | string | Concise, source-grounded summary of inspected code, relevant findings, and conclusions. |
| `action_taken` | object | Validated action fields, excluding `step_summary`, which is stored once above. |

Branch provenance and request chronology are separate. If `step_0` introduced `process_checkout`, `step_1` inspected another callee, and then requested `process_checkout`, the new node points to `step_0` as its branch origin and `step_1` as the requesting step. Its depth follows the branch from `step_0`. Record the node that introduced each available dependency candidate so the branch origin is deterministic.

Example:

```json
{
  "node_id": "step_2",
  "parent_node_id": "step_0",
  "requested_from_node_id": "step_1",
  "depth": 1,
  "direction": "caller_frame",
  "chunk_ids": ["src/checkout/handler.py::100-128"],
  "step_summary": "Inspected process_checkout at lines 100–128. It validates the region before calling the tax function.",
  "action_taken": {
    "action": "REPORT_NO_BUG",
    "summary": "The inspected caller validates the region before the call."
  }
}
```

Static diagnostic logs remain ephemeral. Include relevant findings in the active turn's prompt; the graph may preserve a short, source-referenced summary, but never the full diagnostic log.

### LangGraph state and execution

Keep checkpointed state lightweight:

```text
InvestigationState:
  session_id
  analysis_id
  workspace_id
  exploration_graph
  active_chunk_ids
  candidate_registry
  visited_dependencies
  recall_count
  turn_count
  effective_max_depth
  snapshot_manifest
  llm_config: { provider, model }
```

Do not put `raw_code`, full static logs, or API keys in LangGraph state or checkpoints. `llm_config` contains only `provider: "gemini"` and the selected model. Create a dedicated Gemini client per analysis and pass it explicitly into the analyzer and token-counting code; avoid global API-key configuration. Remove the client reference and per-analysis state when the run ends or is cancelled.

Use these LangGraph nodes:

1. **`llm_reasoning`:** Assemble the bounded prompt, invoke the analysis's Gemini client, validate the structured response, and append a graph node to server-side analysis state. Deliver the completed graph with `FINAL_RESULT`.
2. **`validation_retry`:** Retry once when JSON is invalid or an action requests an unoffered symbol or ID. Supply the allowed schema and candidates. If the second response is invalid, finish as `ANALYSIS_INCOMPLETE`.
3. **`recall_cache_node`:** Validate requested base chunk IDs, retrieve them with one `HMGET` where possible, rebuild derived views, and route back to `llm_reasoning`.
4. **`fetch_dependency_node`:** Resolve same-file dependencies from cached chunks or the parsed target file, run relevant static checks, and route back to reasoning. For cross-file dependencies, pause for the IDE to provide the exact requested local file, process it with Changes 1 and 2, cache its chunks, and continue.

LangGraph interrupts require a checkpointer and stable `thread_id` to resume the same execution. Use `analysis_id` as the thread ID, and explicitly discard that thread's state when the analysis ends or is cancelled. [LangGraph Python checkpointer documentation](https://github.com/langchain-ai/docs/blob/main/src/oss/langgraph/checkpointers.mdx)

### Limits and structured action protocol

Use one hard dependency-hop limit for all dependency types:

| Setting | Starting value | Meaning |
| --- | ---: | --- |
| `MAX_HOPS` | `10` | Hard maximum of all dependency hops along one branch, counting same-file and cross-file fetches together. |
| `MAX_CACHE_RECALLS` | `2` | Maximum `RECALL_CACHE` actions per analysis. |
| `MAX_TOTAL_TURNS` | `min(effective_max_depth + 4, 14)` above depth zero; `1` at zero | Circuit breaker counting all LLM calls, including the initial call and recalls. |

Accept `user_max_depth` from 0 through 10 and set `effective_max_depth = min(max(user_max_depth, 0), MAX_HOPS)`. The user-selected depth can be lower than the hard maximum. At depth zero, run Layer 0 only: allow one LLM call and disable fetch and recall. On the final allowed turn, offer terminal actions only.

Each `FETCH_DEPENDENCY` increases depth from its branch origin by one, whether it resolves within the same file or another project file. Enforce both `effective_max_depth` and the shared hard `MAX_HOPS`; do not maintain a separate cross-file hop allowance. `RECALL_CACHE` does not increase depth, but consumes a turn and one recall allowance.

Track visited dependencies using a canonical identity such as `(normalized_file_path, symbol_name, line)` so same-named symbols in different files do not collide and visited candidates are not re-fetched.

Every LLM response contains exactly one structured action and mandatory `step_summary`. Use structured JSON output or function calling with action-specific schemas and `additionalProperties: false`.

| Action | Required fields in addition to `step_summary` | Meaning |
| --- | --- | --- |
| `FETCH_DEPENDENCY` | `symbol`, `file_path`, `line`, `reason` | Request exactly one available same-file or cross-file candidate. `line` is an integer or null. |
| `RECALL_CACHE` | `target_ids`, `reason` | Re-present valid base `chunk_id` values from the cache; graph node IDs are not valid targets. |
| `REPORT_BUG` | `summary`, `file_path`, `line`, `details` | End with a source-grounded finding. |
| `REPORT_NO_BUG` | `summary` | End with no bug identified in the examined context. |
| `ANALYSIS_INCOMPLETE` | `reason` | End with what could not be verified. |

Validate fetches against the candidate registry, including file path and line. Validate recall IDs against the cache and the recallable IDs offered to the LLM. Reject unknown IDs, duplicate IDs in a request, and repeated recalls according to the recall policy; retry once with the allowed schema and IDs, then end as incomplete if still invalid. Change 3 frame candidates must match the offered path, line, and symbol before fetching.

The summary is a navigation aid, not source evidence. Tie it to the node's chunk IDs and source lines. If an LLM call fails or returns invalid output, mark the analysis incomplete; do not imply semantic analysis succeeded.

### Follow-up prompt assembly

For every Layer 1+ call, assemble a bounded prompt containing:

1. The user query and compact parsed error anchor when present; omit the full cleaned trace on stateless follow-ups.
2. A compact rendering of prior nodes: IDs, branch links, depth, direction, chunk IDs, and summaries.
3. The active code, rebuilt from base chunks as needed, and fresh relevant static findings for this turn.
4. Unvisited dependency candidates and recallable chunk IDs, with source paths, lines, and provenance.
5. Only actions allowed by remaining depth, hop, recall, and turn budgets.

Count the actual text prompt with Gemini `countTokens`, including summaries and textual action instructions. Add provider schemas only if the selected API counts them; the Gemini Developer API excludes `responseJsonSchema`. Reserve output capacity and input headroom. Keep active code and relevant evidence ahead of older summaries if the prompt approaches its budget.

### Request flow

1. Receive `START_ANALYSIS` with `session_id`, `analysis_id`, query, `max_depth`, target file content and hash, optional error context, and non-secret LLM settings.
2. Apply Changes 1–3 to sanitize optional logs, parse and chunk the target file, retrieve context, anchor valid crash sites, stitch required siblings, run targeted static checks, and prepare dependency candidates.
3. Populate or reuse valid chunks and embeddings in Redis. Send Layer 0 context to Gemini and record `step_0`, listing every base chunk ID shown, including both parts when a stitched view was shown.
4. Validate the single action. For `FETCH_DEPENDENCY`, fetch only that candidate, process relevant chunks and evidence, cache the base chunks, then create the next LLM step. For `RECALL_CACHE`, retrieve validated base chunks and rebuild the view without increasing dependency depth.
5. Record each step's branch origin, requesting step, depth, chunk IDs, summary, and action. Keep each candidate's introduction node for later branching.
6. For a cross-file dependency, emit a local-file request, pause, validate the IDE response against the pending candidate and `analysis_id`, then resume with the same LangGraph thread.
7. Stop on a terminal action or when a limit or failure prevents further exploration. If a limit prevents another LLM call, return a clearly marked incomplete result with the limit and unresolved question; do not imply the LLM emitted that action. If a final call remains, offer terminal actions only.
8. Discard the active graph and LangGraph thread at request end. Keep valid session chunks until invalidation or TTL expiration.

### Fallbacks and cleanup

- **Redis unavailable or cache miss:** Continue with request-local memory; parse and embed supplied source as needed.
- **Invalid or expired cache entry:** Recompute from source and replace the stale entry.
- **File saved during active analysis:** Cancel and mark that analysis stale to avoid mixed source versions; evict stale entries for future analyses.
- **Malformed action or unknown ID:** Retry once with the allowed schema/candidates, then return incomplete.
- **Dependency fetch fails or is unavailable:** Mark the candidate unavailable and continue with other evidence if a turn remains.
- **Repeated dependency:** Do not fetch it again; show the prior step and allow explicit cache recall if appropriate.
- **Recall fails or exceeds its limit:** Do not serve unknown chunks or exceed the limit; continue only if a valid action and turn remain.
- **Gemini unavailable or invalid output:** Mark analysis incomplete; never report semantic analysis as successful.
- **Hop, recall, or turn limit reached:** State the exact limit and what remains unverified.
- **Static analysis fails:** Continue with source and retrieval context without fabricated findings.
- **Analysis ends or is cancelled:** Release the per-analysis Gemini client, remove runtime references, and discard that analysis's graph/checkpoint. Keep valid session cache entries until TTL or invalidation.

### API and frontend impact

The current graph UI expects function-level nodes. Change 4 produces step-level nodes with chunk IDs, summaries, actions, and branch links. Update the API response and graph renderer to show which chunks each step examined, how it branched, and whether it fetched, recalled, or concluded.

## Change 5: Bidirectional WebSocket protocol and live IDE streaming

### Goal

Use one WebSocket Secure (WSS) connection per IDE session for analysis requests, live progress, graph updates, and requests for local workspace files. Each analysis has a unique `analysis_id`.

This replaces the current `POST /analyze` followed by `/ws/{job_id}` flow. The Extension Host opens the connection, sends `START_ANALYSIS`, and exchanges analysis messages on that connection.

### Connection lifecycle

1. The Extension Host opens `wss://<backend>/ws/analyze/{session_id}` when CodeAssist starts.
2. The Host sends `START_ANALYSIS` with the Change 0 intake data.
3. FastAPI processes Changes 3, 1, 2, and 4, streaming progress and graph events.
4. If a cross-file dependency is requested, FastAPI sends `REQUEST_LOCAL_FILE` and waits for the Host's response.
5. FastAPI returns `FINAL_RESULT`. The socket remains open for another analysis or a `FILE_SAVED` event.
6. Initially, allow one active analysis per session. Reject or queue another `START_ANALYSIS` until the current run ends or is cancelled.

A disconnect cancels the active analysis. On reconnect, the user starts a new analysis with a new `analysis_id`; it can reuse valid Redis chunks, but it does not resume the cancelled graph.

### Message envelope

All messages use this JSON envelope:

```json
{
  "type": "MESSAGE_TYPE",
  "session_id": "sess_example",
  "analysis_id": "analysis_example",
  "timestamp": "2026-12-12T18:04:00Z",
  "payload": {}
}
```

- `session_id` identifies the IDE session and scopes Change 4's reusable cache.
- `analysis_id` identifies the active analysis and is required on all analysis-specific messages.
- `request_id` correlates each `REQUEST_LOCAL_FILE` with its `LOCAL_FILE_RESPONSE`.

Validate message types and payloads against strict schemas. Ignore late messages for cancelled analyses and messages with mismatched or expired request IDs. A session ID is not authentication.

### IDE-to-backend messages

| Type | Payload | Behavior |
| --- | --- | --- |
| `START_ANALYSIS` | Query, `max_depth`, target file and content hash, optional error context, non-secret LLM settings, transient API key | Starts an analysis with a fresh Exploration Graph and source snapshot. Uses the Change 0 payload schema. |
| `LOCAL_FILE_RESPONSE` | `request_id`, `file_path`, `status`, `content`, `content_hash` | Responds to a pending local-file request. |
| `FILE_SAVED` | Workspace identity, file path, new content hash | Invalidates stale cache entries and marks a relevant active analysis stale. |
| `CANCEL_ANALYSIS` | Reason | Cancels the matching run and cleans up its runtime state. |

The API key is sent only over WSS in `START_ANALYSIS`. Never echo it in responses, progress events, or logs.

### Backend-to-IDE messages

| Type | Payload | Behavior |
| --- | --- | --- |
| `STATUS_LOG` | Stage, message, optional details | Streams progress to the React timeline. |
| `REQUEST_LOCAL_FILE` | `request_id`, file path, reason | Asks the Host for one validated dependency candidate. |
| `FINAL_RESULT` | Terminal action, Exploration Graph, summary | Delivers the completed or incomplete result and enables editor navigation. |
| `ERROR_EVENT` | Code, message, `recoverable` | Reports fallback warnings or request failures without exposing secrets. |

### Local-file request and response

1. LangGraph validates a `FETCH_DEPENDENCY` action against the available candidate list.
2. FastAPI sends `REQUEST_LOCAL_FILE` with the exact candidate path, `analysis_id`, and a new `request_id`.
3. The Extension Host verifies that the request belongs to the active analysis and matches an available candidate.
4. The Host reads only that file, verifies workspace containment, and enforces text-file and size limits.
5. It replies with `LOCAL_FILE_RESPONSE`, including the content hash or `status: "unavailable"` for a missing, binary, oversized, stale, or out-of-workspace file.
6. FastAPI validates the response against the pending request and candidate, updates the snapshot manifest, processes the file through Changes 1 and 2, caches its chunks, and resumes the same LangGraph run.

For local file URIs, the Host checks canonical paths and symlinks. For remote or virtual workspaces, preserve VS Code URIs and validate containment using the applicable filesystem provider; do not convert every workspace URI into a local Node path. [VS Code workspace filesystem API](https://code.visualstudio.com/api/references/vscode-api), [Remote Extension Host guidance](https://code.visualstudio.com/api/advanced-topics/remote-extensions)

Set a local-file response timeout, such as 15 seconds. On timeout, mark the candidate unavailable and let the LLM continue with remaining context or conclude as incomplete.

### Progress streaming

Emit structured `STATUS_LOG` events for each pipeline phase:

- `CHANGE_0_INTAKE`: Resolving the editor file and optional error context.
- `CHANGE_3_ERROR_LOG`: Sanitizing runtime logs or preparing IDE diagnostics.
- `CHANGE_1_PARSING`: Parsing the target file and loading valid cached chunks.
- `CHANGE_1_RETRIEVAL`: Running CodeBERT, BM25, and RRF.
- `CHANGE_2_STATIC_ANALYSIS`: Stitching required siblings and running targeted static checks.
- `CHANGE_4_LLM_LOOP`: Running LLM reasoning, waiting for a local file, or updating the graph.

Example:

```json
{
  "type": "STATUS_LOG",
  "session_id": "sess_example",
  "analysis_id": "analysis_example",
  "timestamp": "2026-12-12T18:04:12Z",
  "payload": {
    "stage": "CHANGE_2_STATIC_ANALYSIS",
    "message": "Stitched required sibling chunks and found one possible uninitialized read."
  }
}
```

Status events contain concise progress information, not API keys, full file contents, or raw source dumps. Keep graph nodes in server-side analysis state and deliver the complete graph once with `FINAL_RESULT`.

### Cancellation, disconnect, and cleanup

- **User cancels:** Stop the active LangGraph run, emit or finalize an appropriate cancellation result, and release its per-analysis Gemini client and runtime state.
- **WebSocket disconnects:** Cancel the active analysis and discard its in-memory graph and LangGraph checkpoint. Keep valid Redis chunks until invalidation or TTL expiration. Reconnection starts a new analysis.
- **Relevant file saved:** `FILE_SAVED` invalidates stale chunks. If an active analysis could combine old and new source, cancel it and require a new analysis.
- **Late response:** Ignore messages for cancelled analysis IDs or expired file-request IDs.

### Security and resilience

- Require WSS for analysis messages and file contents.
- Keep the Gemini API key in Extension Host Secret Storage. Send it only in `START_ANALYSIS`; never write it to Redis, LangGraph state/checkpoints, status events, or logs.
- Validate session ownership and every requested file path. A local-file response must match the pending candidate, `request_id`, and `analysis_id`.
- Enforce file-content and message-size limits.
- If the client cannot provide a requested file, mark it unavailable and continue with remaining context.
- If Gemini rejects the key, emit a recoverable `ERROR_EVENT` asking the user to update the key. Never include the key in error text.
- If Redis is unavailable, follow Change 4's request-local cache fallback and continue where possible.

## Change 6: Investigation ledger, evidence-guided actions, and local workspace search

### Goal

Improve multi-step analysis when the target file, error context, and initially retrieved chunks do not contain enough evidence to reach a reliable conclusion. Change 6 adds an editable investigation ledger, makes the Gemini action contract explicit, adds bounded local workspace search, and prevents premature terminal results when a useful context path remains.

The Exploration Graph remains the chronological record of the investigation. The ledger is a compact view of the current important open leads. Context actions obtain code from the active context, prior chunks, a known dependency, or local workspace search. These components work together; the ledger does not replace graph history.

Where this change extends or conflicts with Change 4's action schema, prompt assembly, LangGraph state, routing, or Change 5's message protocol, this Change 6 contract is authoritative for those features. Changes 0–5's chunking, static analysis, error-log processing, cache, security, and transport requirements continue to apply unless explicitly extended below.

### Investigation concepts

#### Symptom, lead, evidence, and conclusion

- A **symptom** is the behavior reported by the user or test, such as an exception, assertion failure, wrong result, or state leak.
- A **lead** is a possible explanation or a question that should guide further inspection. Error frames, tests, query details, static findings, and code references can create leads; none is automatically the root cause.
- **Evidence** is retrieved source code, a source location, a test assertion, or other provided context that supports or contradicts a lead.
- A **conclusion** is a final bug or no-bug result supported by the evidence examined. If required evidence cannot be obtained, report an incomplete analysis and preserve the unresolved leads.

Importance and confidence are independent. Importance indicates how much a lead matters to the investigation. Confidence indicates how strongly current evidence supports it. For example, a failing test can be a high-importance observed lead without establishing which implementation statement caused the failure.

### Exploration Graph and overall investigation summary

Continue to create an in-memory graph per `analysis_id` as specified in Change 4. A node records the investigation step, including its summary, action, code chunks or search results used, branch/request relationships, and ledger IDs changed in that step. Graph nodes preserve the history even when ledger entries later close.

Maintain an **overall investigation summary** in server-side analysis state. It describes the current understanding and remaining gaps. CodeAssist updates it deterministically from the latest graph step and the active ledger; Gemini does not rewrite the whole summary on every turn. It may be compacted as required by the Gemini token budget, but must preserve unresolved high-importance leads and their next useful context paths.

The graph node's `step_summary` remains a concise account of the work at that node. Each node records `ledger_lead_ids_added`, `ledger_lead_ids_updated`, and `ledger_lead_ids_closed` (or equivalent structured references). A node can point to a lead without copying the entire current ledger description into the graph.

### Investigation ledger

The ledger contains only active, important leads. Each active lead has:

| Field | Type | Purpose |
| --- | --- | --- |
| `lead_id` | string | Stable server-assigned ID, such as `L1`. |
| `importance` | enum | `high` or `medium`. |
| `confidence` | enum | `observed`, `supported`, or `speculative`. |
| `status` | enum | `open` while active. |
| `description` | string | Concise statement of the suspected issue or unresolved question. |
| `evidence_refs` | list | References to supplied error/test context, graph nodes, or retrieved chunks and source lines. |
| `next_question` | string or null | Optional question to answer to resolve the lead. |

Example:

```text
L1 · HIGH · OPEN · OBSERVED — Tenant B receives tenant A's notification for a reused idempotency key.
Evidence: failing cross-tenant test. Next: trace key construction from NotificationService to IdempotencyStore.
```

Gemini can add, update, and close ledger items. Closing an item removes it from the active ledger but never erases its graph history. Allowed closing statuses are `confirmed`, `ruled_out`, `unavailable`, and `dismissed`; every closure includes a reason and relevant evidence references when available. A lead may be demoted from active importance only by an explicit update with a reason. Low-importance observations remain in graph history and can be promoted if later evidence makes them important.

Use five active items as the normal ledger target to bound prompt size. Merge genuinely duplicate leads and close resolved leads first. Never silently evict a high-importance lead. If more than five distinct high-importance open leads remain, preserve them explicitly (the cap may be exceeded for these exceptional cases) or require Gemini to justify an explicit merge/demotion/closure. Record any such change in the graph. Do not hide an unresolved high lead merely to satisfy the normal target.

The active ledger is current state; the graph is the audit history. Ledger evidence references must point to evidence actually supplied during this analysis. CodeAssist can validate reference existence and source ranges; it must not claim that structural validation alone proves the evidence semantically supports the lead.

Every analysis starts with one server-seeded lead so a first-turn fetch or workspace search has an existing investigation target, even when no stack trace or diagnostic was supplied. A supplied error context seeds a high-importance observed lead grounded in that context; a query-only analysis seeds a medium-importance observed lead grounded in the user query. The seed has a stable ID and appears in ledger history as a server SEED operation. Later terminal reports must resolve it or explicitly close/defer it with a reason. This seed is an investigation question, not an assumed root cause.

### Gemini action protocol

Every Gemini response contains exactly one action, a mandatory concise `step_summary`, and optional `ledger_updates`. Normalize omitted `ledger_updates` to an empty list in the server; do not require Gemini to emit an empty array each turn. Action-specific fields are listed below. Use structured output with strict action-specific schemas, required fields, bounded string/list sizes, and `additionalProperties: false`.

New ledger items are submitted with a response-local `new_lead_ref`; CodeAssist assigns a stable `lead_id` after validation. Updates and closures refer only to existing stable lead IDs. Evidence references use a structured form such as `{source_type, graph_node_id, chunk_id, file_path, start_line, end_line, description}`; fields not applicable to a reference type are omitted. Error-log and test evidence may use a context reference without a code chunk ID.

#### `RECALL_CACHE`

**Purpose:** Restore previously retrieved code that is no longer active.

**Required fields:**

- `chunk_ids`: one or more chunk IDs listed in the prompt's recallable chunk list.
- `lead_ids`: active open leads this code will help investigate; may be empty only when the recall serves a directly stated query question not yet represented by a lead.
- `reason`: the specific question the recalled code should answer.

Use this action only if the code is not already active and the offered chunks can answer or advance the stated question. Do not request unknown, expired, already-active, or already-recalled IDs. CodeAssist validates IDs against the analysis cache and offered list, restores the base chunks, records the recall in the graph, and returns to Gemini reasoning. Recall does not increase dependency depth but consumes a model turn and a recall allowance.

#### `FETCH_DEPENDENCY`

**Purpose:** Retrieve a specific dependency that CodeAssist has already identified.

**Required fields:**

- `candidate_id`: ID of one offered dependency candidate.
- `lead_ids`: active open leads the dependency may clarify.
- `reason`: why the dependency is needed and what question it may resolve.

Each offered candidate includes a stable candidate ID, symbol, repository-relative file path, line when known, dependency type, source/provenance, introduced graph node/depth, and a concise rationale. Fetch only a relevant, offered, fetchable, unvisited candidate within the depth and hop budgets. Do not invent an arbitrary path or refetch a dependency already visited; use recall for previously retrieved chunks where appropriate.

CodeAssist validates the candidate, requests the exact file through the Change 5 local-file mechanism when needed, processes the complete file through applicable Change 1 and Change 2 stages, stores version-matched chunks, updates findings/candidates, records the action, and returns to Gemini reasoning. A successful dependency fetch increments dependency depth as defined in Change 4.

#### `SEARCH_REPOSITORY`

**Purpose:** Find relevant workspace code when it is neither active nor recallable and no offered dependency provides a useful route to the open question.

**Required fields:**

- `query`: focused text to search for relevant code.
- `lead_ids`: active open leads the search is intended to address.
- `reason`: the information gap or question motivating the search.

Keep `query` and `reason` separate: `query` is retrieval input; `reason` explains the investigation need. Search only the active workspace and obey the per-analysis search budget. Do not repeat an equivalent query for the same lead and scope unless explaining what materially different evidence the new query is expected to find.

CodeAssist sends a `SEARCH_WORKSPACE` request to the Extension Host. The extension searches locally, returns bounded match metadata/snippets, and supplies complete source text for the selected top files. CodeAssist processes those complete files and returns relevant chunks, findings, and newly discovered dependency candidates to Gemini. Record the query, candidate files, content hashes, results, and outcome in the graph before continuing.

If search is unavailable, yields no useful results, or cannot return a candidate file, report that outcome in the graph and let Gemini continue with another valid action or produce an incomplete result if no useful path remains. Repository search is a context-acquisition action and does not itself prove or disprove a bug.

#### `REPORT_BUG`

**Purpose:** Finish with a bug finding supported by retrieved evidence.

**Required fields:**

- `summary`: concise statement of the defect.
- `file_path`: repository-relative location of the best-supported cause.
- `line`: positive 1-based line number supported by retrieved code.
- `details`: triggering condition and the relevant control flow, data flow, or state behavior that explains the observed symptom.
- `evidence_refs`: source-grounded evidence references supporting the claim.
- `resolved_lead_ids`: important open leads addressed by this conclusion.

Do not report a root cause based only on a test name, error frame, or stack trace. If a relevant high-importance lead still has a useful context path, continue instead of reporting prematurely. Before a terminal result, close every active high/medium ledger lead: list confirmed or ruled_out leads in resolved_lead_ids, and use unavailable/dismissed with a reason for leads that must be deferred. Low-priority observations remain in graph history and are not forced into the ledger. CodeAssist validates that the cited file, line, and evidence were present in the analysis, records the terminal graph node, and returns the finding. A bug report ends the analysis.

#### `REPORT_NO_BUG`

**Purpose:** Finish with a no-bug conclusion limited to the behavior and scope actually examined.

**Required fields:**

- `summary`: concise conclusion.
- `scope_examined`: behavior or code path checked.
- `evidence_refs`: evidence supporting the conclusion.
- `resolved_lead_ids`: important open leads addressed.

Do not claim that unexamined code or the whole repository is bug-free. Address all high-importance leads relevant to the stated scope. Account for medium leads that materially affect the conclusion; other medium leads may be explicitly deferred with a reason. Close each active high/medium lead with a ledger CLOSE update; include confirmed or ruled_out leads in resolved_lead_ids, and give a reason when deferring a lead as unavailable or dismissed. Low-priority observations remain in graph history and are not forced into the ledger. CodeAssist records the terminal graph node and returns the result. A no-bug report ends the analysis.

#### `ANALYSIS_INCOMPLETE`

**Purpose:** Finish without asserting either a confirmed bug or confirmed absence of a bug because necessary evidence cannot be obtained or useful investigation paths are exhausted.

**Required fields:**

- `missing_evidence`: what could not be established.
- `open_lead_ids`: every unresolved active lead after any ledger closes in this response. New leads added in this incomplete response receive server IDs and are included in the canonical terminal result.
- `attempted_actions`: relevant recall, dependency fetch, or repository search actions already attempted and their outcomes.
- `reason`: why the analysis cannot responsibly continue.
- `limit_reached`: applicable depth, hop, recall, search, turn, token budget, token-count service failure, timeout, or availability limit, or null if none.
- `declined_candidates`: optional list of offered candidate IDs and a reason each would not answer the open lead.

Do not choose this action merely because additional context would be useful. First use relevant active code, recall offered prior chunks, fetch a useful offered dependency, or search the workspace when those routes are available. If an offered candidate is irrelevant, name it in `declined_candidates` and explain why. CodeAssist checks for a useful continuation before accepting this terminal action. An incomplete result ends the analysis and preserves every unresolved active lead; it must not be converted into a bug or no-bug finding.

### Prompt-ready Gemini instruction block

Include the following behavioral contract in every Gemini reasoning prompt, together with the current query, context, graph summary/history, active ledger, allowed candidates, recallable chunks, budgets, and structured output schema:

```text
You are investigating the user's reported code behavior using only the source and evidence supplied in this analysis. Treat errors, stack frames, tests, queries, and static findings as leads, not automatic proof of the implementation cause. Keep important open leads in the ledger and update them when evidence changes their meaning or status.

At each step, identify what is established and what question remains. Inspect relevant active code first. If needed code was already retrieved and is offered for recall, use RECALL_CACHE. If a relevant offered dependency can answer the question, use FETCH_DEPENDENCY. If neither is sufficient and workspace search is available, use SEARCH_REPOSITORY with a focused query and a separate reason. For every retrieval action, state which open question it is intended to answer.

Continue investigating while a useful context path remains for an important open lead. Do not stop with ANALYSIS_INCOMPLETE just because you want more context: use the relevant offered recall, dependency, or repository search option first. If an offered option cannot help, identify it and explain why. Do not fetch or search merely to add steps; each request must have a plausible connection to an open question.

Use REPORT_BUG only when retrieved evidence supports the reported location and explains how the triggering conditions produce the symptom. Use REPORT_NO_BUG only for the examined scope after relevant high-importance leads have been addressed. Close each active high/medium lead before a bug or no-bug result; resolve it or explicitly defer it with a reason. Low-priority observations remain in graph history. Use ANALYSIS_INCOMPLETE only when necessary evidence is unavailable, useful context paths are exhausted, or a stated limit prevents further work. In an incomplete result, identify the missing evidence and preserve every unresolved active lead. max_depth is a maximum, not a target; finish early when evidence is sufficient, and never claim a conclusion beyond the evidence examined.

Return exactly one allowed structured action with a concise step_summary and ledger_updates only when needed. Follow the action-specific required fields and use only offered candidate and chunk IDs.
```

The prompt's allowed-action list and schema must be generated from current state. Do not offer disabled fetch/recall/search actions. Include a short description and the selection rule for each action that is currently allowed; action names alone are insufficient.

When evidence can be cited, include each supplied chunk's stable chunk_id alongside its file path, line range, and source text in the prompt. The server still validates that chunk IDs were actually supplied and that cited ranges fit the source.

### Ledger update contract

`ledger_updates` is a list of these operations and may be omitted when no change is needed:

| Operation | Required values | Behavior |
| --- | --- | --- |
| `ADD` | `new_lead_ref`, `importance`, `confidence`, `description`, `evidence_refs`, optional `next_question` | Propose a high- or medium-importance lead. CodeAssist assigns `lead_id` after validating its references and capacity policy. |
| `UPDATE` | `lead_id`, one or more changed fields, `reason`, `evidence_refs` when the change is evidence-driven | Update an existing lead without erasing its history. |
| `CLOSE` | `lead_id`, closing status, `reason`, `evidence_refs` when available | Remove the item from the active ledger while retaining it and its graph pointers in history. |

Reject duplicate `new_lead_ref` values, unknown lead IDs, malformed references, invalid status transitions, and ungrounded references. A close/dismiss or importance demotion requires a reason. If the active ledger is at its normal target size, merge duplicates or close/demote explicitly; never silently remove a high-importance lead. Preserve distinct unresolved high leads even if that temporarily exceeds the target.

### Repository search in the VS Code Extension Host

#### API availability and stable implementation

Do not depend on `vscode.workspace.findTextInFiles` for the published extension. The project targets VS Code `^1.93.0`, and the current locked `@types/vscode` declarations do not expose this method as a stable API. VS Code maintains `findTextInFiles` in its proposed API declarations, and proposed APIs require opt-in and are not suitable for published extensions. See the [VS Code proposed API declaration](https://github.com/microsoft/vscode/blob/main/src/vscode-dts/vscode.proposed.findTextInFiles.d.ts) and [VS Code's proposed API guidance](https://github.com/microsoft/vscode/blob/main/src/vscode-dts/README.md).

Use stable Extension API building blocks:

1. `vscode.workspace.findFiles` for bounded workspace file/path discovery.
2. `vscode.commands.executeCommand("vscode.executeWorkspaceSymbolProvider", query)` for symbols when installed language extensions provide results. Treat it as an optional candidate source, not a complete index.
3. Bounded text scanning using `vscode.workspace.fs.readFile`, with concurrency, byte, time, and file-count limits, respecting workspace folders and exclude/ignore settings.
4. A bundled `rg` executable may be an optional optimized scanner if it is packaged and supported across local, remote, and virtual workspace environments. Do not assume an arbitrary `rg` command is installed on PATH.

`findFiles` matches file paths; it does not search file contents. Combine filename/path, symbol, and text hits to improve candidate recall. Local lexical search is only candidate discovery: CodeBERT cannot recover a semantically relevant file that the local candidate scan did not return. If the initial candidate set is weak, Gemini may issue a different, focused search within the bounded search budget.

Search only the active workspace, respecting workspace trust, `.gitignore` and configured excludes where available. Exclude binary files, oversized files, generated output, dependency/vendor directories, and files outside the workspace. Use VS Code filesystem APIs rather than direct Node filesystem access so remote/virtual workspaces retain their URI semantics.

#### Snippet shortlist followed by complete source files

Use text-match snippets only for fast local candidate filtering. Do not pass partial snippets to `TreeSitterChunker`, `Change2Pipeline`, or `analyze_source` as complete files. Those stages require complete parseable source; truncated fragments can report syntax errors and trigger a regex fallback instead of normal syntax/CFG analysis. See Change 1 and the Tree-sitter and syntax-analysis implementations.

After local search ranks candidates, return complete text for the top 3–5 matched files, subject to the existing 1 MiB per-file limit and a configurable aggregate response-size limit. Preserve each file's workspace-relative path, content hash, language/URI metadata as applicable, and original line numbering. CodeAssist then reuses the existing path:

1. Process each complete file through `TreeSitterChunker` and Change 1 chunking/retrieval.
2. Run `Change2Pipeline` and applicable `analyze_source`/static checks on complete source.
3. Store version-matched base chunks in `RedisChunkStore` and reuse existing chunk/embedding cache behavior.
4. Rank chunks for the search query and investigation leads; return only bounded relevant chunks and new dependency candidates to Gemini.

Keep file count, per-file bytes, aggregate bytes, parse work, embedding concurrency, and elapsed search time bounded. The current file-size default is 1 MiB per file (`vscode-extension/src/workspaceFiles.ts`); do not silently truncate a full file and then treat it as complete. If a candidate cannot be read completely or exceeds the limit, return it as unavailable/oversized with a reason. Embedding multiple files may cause multiple remote CodeBERT requests; reuse chunk/embedding caches and keep the candidate set small instead of embedding the whole workspace.

#### Search deduplication and budget

Set a configurable per-analysis repository-search budget; an initial default of 2 searches is a tuning value, not a universal limit. Store each normalized query, associated lead IDs and search scope, candidate paths, content hashes, and result status.

- Reuse prior results for an exact normalized query in the same workspace snapshot and scope.
- Reuse a prior result only when the hashes for its relevant candidates/results still match the current snapshot. If the search returned no hashable candidates or the extension provided no comparable snapshot, rerun within the remaining search budget instead of treating an unverified no-results record as current.
- Detect near duplicates only for the same lead and search scope using normalized identifier-aware tokens plus a similarity check. Do not use unordered token-set equality alone; it can conflate different intent.
- If a repeated request is equivalent, return/reuse the prior candidate results and explain that in the graph instead of silently dropping the request.
- Permit a materially different query when prior results did not answer the open question, while still enforcing the hard budget.
- Invalidate result reuse when candidate file hashes or the workspace snapshot have changed.

### `SEARCH_WORKSPACE` WebSocket protocol

The model action is named `SEARCH_REPOSITORY`. The backend-to-extension transport request is `SEARCH_WORKSPACE`; the extension response is `WORKSPACE_SEARCH_RESPONSE`. Use the Change 5 envelope and include `analysis_id`, `session_id`, and a fresh `request_id`.

`SEARCH_WORKSPACE` payload:

```json
{
  "request_id": "search_example",
  "query": "idempotency key tenant scope lookup",
  "lead_ids": ["L1"],
  "reason": "Trace whether tenant identity is used when the key is built and looked up.",
  "limits": {
    "max_candidate_files": 20,
    "max_full_files": 5,
    "max_file_bytes": 1048576,
    "max_total_bytes": 5242880
  }
}
```

`WORKSPACE_SEARCH_RESPONSE` returns a status (`ok`, `no_results`, or `unavailable`), bounded candidate metadata/snippets, complete text for selected full files when status is `ok`, hashes, and a reason for unavailable results. A response must match the pending request, analysis, and workspace. Reject out-of-workspace paths, malformed hashes, oversized aggregate payloads, stale responses, and responses after cancellation. Define the exact limits centrally and enforce them in both extension and backend; the example 5 MiB aggregate is a starting cap to validate, not permission to exceed transport limits.

Handle the search as a LangGraph pause/resume interaction analogous to `REQUEST_LOCAL_FILE`/`LOCAL_FILE_RESPONSE`: checkpoint with a stable `analysis_id` thread, wait with timeout and cancellation, validate the response, process full files, then resume the same analysis. On timeout or extension failure, mark the search unavailable and let Gemini continue if budget and other useful actions remain.

### Stopping guard and terminal-result policy

Prompt wording is necessary but not sufficient to prevent premature termination. Before accepting `ANALYSIS_INCOMPLETE`, CodeAssist checks the active ledger and currently available continuations.

Run the guard correction only when all of the following hold:

- At least one relevant high-importance lead is still open.
- A plausible, currently available recall, dependency fetch, or repository search could address that lead.
- The analysis has enough remaining turn/token budget for both the correction and a useful follow-up.
- The action is not already at the final allowed turn.

The guard asks Gemini at most once for that incomplete decision to choose a relevant offered continuation or name the candidate it declines and explain why it cannot answer the lead. Do not force retrieval merely to add a graph step. If the explanation is adequate, no useful continuation remains, the retry still returns incomplete, or budget is exhausted, accept an incomplete result and preserve the open lead. The correction model call and its input/output tokens count against the same analysis turn and token budgets; reserve budget before invoking it.

Before `REPORT_BUG`, require evidence references for the claimed source location and require relevant high-importance leads affecting the claim to be resolved or explicitly addressed. Before `REPORT_NO_BUG`, require all high-importance leads relevant to the examined scope to be addressed. Medium leads may be explicitly deferred when they do not materially affect the conclusion. These are compact evidence gates, not a demand for a formal proof or unnecessary exploration of low-importance observations.

`max_depth` remains a maximum, not a target. Dependency fetches and newly searched code must respect the effective exploration depth/hop limits. Cache recall restores previously seen code, so it does not increase dependency depth, but it consumes a recall allowance and model turn. Repository search has its own hard budget, and its returned files are subject to exploration-depth and overall turn/token limits. When a system limit itself ends the analysis, report the exact limit and unresolved leads; do not attribute that terminal action to Gemini if Gemini did not emit it.

### Turn and token budget

Every Gemini generation call consumes the per-analysis turn budget, including action selection, schema-validation retries, and the stopping-guard correction. Count the full prompt and output allowance using the selected Gemini model's token-counting API when available. Reserve enough tokens for the response before starting a guard correction or search continuation. If the remaining budget cannot support a useful next step, end as incomplete with the reason and active lead IDs.

Keep prompt overhead bounded:

- Include the current overall summary and active ledger, not repeated copies of all old summaries.
- Keep at most five active leads as the normal target and bound evidence references per lead; preserve exceptional distinct high leads rather than silently dropping them.
- Make `ledger_updates` optional and send only changed items.
- Include only currently allowed action descriptions and candidates.
- Bound search results, complete files, candidate IDs, and step-summary lengths.

### LangGraph state and action routing additions

Extend Change 4's state with compact, non-source state such as:

```text
overall_summary
active_ledger
ledger_history_or_events
search_history
repo_search_count
pending_workspace_search_request
guard_retry_used_for_current_terminal_decision
```

Do not put API keys or full raw file contents into LangGraph checkpoints. Continue to keep source text and derived chunks in the request/runtime and session cache, keyed by workspace, session, path, and content hash. Store stable IDs, hashes, metadata, summaries, and validated references in state.

Action routing:

| Action | Routing | Terminal? |
| --- | --- | --- |
| `RECALL_CACHE` | Validate and restore offered cached chunks; return to `llm_reasoning`. | No |
| `FETCH_DEPENDENCY` | Validate candidate; request/process file or same-file chunks; return to `llm_reasoning`. | No |
| `SEARCH_REPOSITORY` | Validate query/budget; interrupt for `SEARCH_WORKSPACE`; process full files and return to `llm_reasoning`. | No |
| `REPORT_BUG` | Validate evidence/path/line; record final result and graph node. | Yes |
| `REPORT_NO_BUG` | Validate scope/evidence; record final result and graph node. | Yes |
| `ANALYSIS_INCOMPLETE` | Run the bounded stopping guard; then record incomplete result if guard does not continue. | Yes after guard |

Candidate and chunk IDs are validated against what was actually offered to Gemini. Invalid action structure or IDs receive at most one schema-correction retry, as in Change 4. This structural retry is distinct from the incomplete stopping guard, but both consume the same call/token budget and must not create unbounded retries.

### WebSocket and frontend impact

Extend the Change 5 protocol:

| Direction | Message | Purpose |
| --- | --- | --- |
| Backend → Extension Host | `SEARCH_WORKSPACE` | Ask the local extension to search and return bounded candidate/full-file data. |
| Extension Host → Backend | `WORKSPACE_SEARCH_RESPONSE` | Return matches, full selected file contents, hashes, status, and reason. |
| Backend → Webview | `STATUS_LOG` | Report concise ledger/search/fetch/recall progress without source dumps. |
| Backend → Webview | `FINAL_RESULT` | Include terminal action, overall summary, active/open leads, and the complete graph. |

Correlate every search request with `analysis_id` and `request_id`; cancel it on analysis cancellation/disconnect and ignore late responses. Enforce Change 0 workspace containment, trust, file limits, and Change 5 message-size/security requirements. Never include API keys or full source in status events.

The main result view remains the primary display. The analysis trail shows concise one-line progress and important lead changes; expanded entries can expose details. After completion, keep the overall summary and result visible, with the ledger and exploration graph available as separate center-panel views the user can open and return from, consistent with the current frontend design.

### Fallbacks and failure handling

- **No stable text-search API:** Use `findFiles`, optional workspace-symbol results, and bounded `workspace.fs.readFile` scanning; do not call the proposed `findTextInFiles` API in the published extension.
- **No workspace corpus/results:** Mark search unavailable/no-results and return to Gemini if another valid path and budget remain.
- **Candidate full file over 1 MiB or aggregate response limit:** Do not truncate and parse as a complete file; mark unavailable/oversized with its path and reason.
- **Syntax parse error:** Record parser status and use Change 1's documented fallback; do not represent a snippet or partial parse as full static analysis.
- **Repeated search:** Reuse equivalent prior results in the same snapshot; allow a different focused query only within budget.
- **Duplicate/invalid ledger update:** Reject it, explain the validation issue in a bounded correction, and preserve the prior ledger and graph history.
- **Ledger capacity:** Merge true duplicates or require an explicit close/demotion; never silently drop a high-importance lead.
- **Incomplete result with useful continuation:** Run the one bounded stopping correction only for a relevant open high lead and only with budget. Do not force a throwaway action.
- **Stopping guard correction fails or budget is exhausted:** Return `ANALYSIS_INCOMPLETE`, preserving the open lead and exact limit/failure.
- **Relevant file changes during the search:** Compare content hashes and snapshot state; cancel/mark stale rather than combine incompatible versions.
- **Cancellation/disconnect:** Cancel pending workspace search, ignore late response IDs, release analysis state, and retain only valid session cache entries under Change 4 TTL/invalidation rules.

### Acceptance criteria

1. A cross-file/stateful bug does not end as incomplete while a relevant high lead and a useful offered recall, dependency, or workspace search path remain within budget.
2. A simple, fully supported single-file bug can finish without forced extra retrieval.
3. The tenant-idempotency challenge can move from the failing test to service/store implementation through recall, dependency fetch, or workspace search, and only reports the cause when source evidence supports it.
4. A missing, excluded, oversized, or inaccessible workspace file produces an honest unavailable/incomplete outcome with open leads preserved.
5. Equivalent searches reuse prior results; distinct useful queries are allowed within the search budget.
6. Workspace candidate snippets are never misrepresented as complete parseable files; Tree-sitter and static analysis receive full selected file text or explicitly report it unavailable.
7. Search is restricted to the active workspace, honors supported ignore/trust rules, validates all paths and hashes, and enforces per-file and aggregate limits.
8. The extension works on its declared VS Code engine without relying on proposed `findTextInFiles` APIs.
9. Every LLM call—including schema retry and stopping-guard correction—counts against the same turn and token budget.
10. The active ledger retains only important leads, never silently loses a high lead, and its IDs remain traceable through graph history.
11. Bug, no-bug, and incomplete results are distinguishable and preserve evidence references, scope, and unresolved leads as applicable.

## Change 7: Compact Gemini response envelope with strict server validation

### Goal

Resolve Gemini's HTTP 400 `INVALID_ARGUMENT` error stating that the response schema creates too many constraint states. The failure occurs before Gemini analyzes the code. Replace the large action schema with a compact envelope while preserving Change 6 investigation behavior and strict server-side validation.

Gemini compiles structured-output schemas into a state machine. Optional fields, enums, unions, nested structures, long property names, and especially array bounds can increase schema complexity. Array bounds can multiply the item schema for each allowed position. Google does not publish a guaranteed complexity threshold. The previous schema was flattened, but it still declared many action-specific fields, nested ledger and evidence objects, and bounded arrays. That remains too large to rely on for serving acceptance.

For prompt-budget checks, send only the actual Gemini contents to countTokens. Gemini's token-counting documentation defines this as input-only counting, and the Developer API countTokens endpoint does not include responseJsonSchema. Retain the existing output reserve and input headroom to account for response generation, provider framing, and the compact schema's additional request cost; do not append a schema JSON string to the text being counted.

The current BYOK adapter uses the Gemini Developer API through its global generativelanguage endpoint. If an installation requires regional processing or data residency, it must use a separately configured Vertex AI client with a supported location and credentials; the API-key Developer API path must not claim regional residency.

### Provider response envelope

Gemini returns one JSON object with exactly three root fields:

```json
{
  "action": "REPORT_BUG",
  "step_summary": "The helper returns an invalid value.",
  "payload": {
    "summary": "The helper returns the wrong value.",
    "file_path": "src/helper.py",
    "line": 18,
    "details": "The caller uses the value without validation.",
    "evidence_refs": [],
    "resolved_lead_ids": []
  }
}
```

The provider schema is a small fixed root object with `additionalProperties: false`:

- `action` is required and is an enum containing only actions currently allowed in this analysis state.
- `step_summary` is a required string.
- `payload` is a required object with `additionalProperties: true`.

Do not describe action-specific payload fields, ledger-update fields, evidence-reference fields, candidate/chunk/lead IDs, or array bounds in the provider schema. Do not use action or ledger unions, dynamic ID enums, or nested alternatives. The prompt defines which fields are required for each currently allowed action and places those fields inside `payload`. The response is ordinary JSON; do not encode a second JSON document inside a string.

The active investigation ledger and current offered IDs remain in Gemini's input prompt as Change 6 context. Gemini continues to propose ledger updates inside `payload`.

### Envelope parsing and validation

Before routing or executing an action, or accepting a terminal result, the backend:

1. Requires a JSON object with exactly `action`, `step_summary`, and `payload` at the root, with the expected types.
2. Requires `payload` to be an object.
3. Rejects reserved envelope keys (`action`, `step_summary`, and `payload`) inside `payload`; payload values must never overwrite envelope values.
4. Combines the envelope fields with the payload fields to reconstruct the existing Change 6 action object.
5. Passes the reconstructed object to `validate_change4_action()`.

The existing validator remains authoritative for action-specific required fields and unexpected fields. It continues to reject:

- Disabled or unknown actions and missing fields required by the selected action.
- Fields irrelevant to the selected action, reserved payload keys, and unexpected fields.
- Candidate, chunk, and lead IDs that were not offered or are inactive, expired, or otherwise invalid.
- Evidence references not supplied in the analysis, invalid paths, malformed ranges, and ranges outside retrieved source chunks.
- Invalid ledger operations, wrong-operation fields, invalid transitions, duplicate references, capacity violations, and ungrounded evidence.
- Invalid bug, no-bug, and incomplete reports, unresolved active important leads, and over-limit arrays.

Do not silently discard malformed or unexpected payload values. No action may execute or be accepted until `validate_change4_action()` succeeds. Preserve the existing `clear_next_question: true` normalization, its conflict rejection with a non-empty `next_question`, and the `limit_reached: "none"` normalization before strict validation.

### Bounded recovery when Gemini rejects the envelope schema

There is no published threshold guaranteeing that Gemini accepts even the compact envelope, so acceptance must be verified with a live request using the exact schema and `gemini-3.5-flash-lite`.

If Gemini returns the specific schema-complexity rejection, retry that decision once in `application/json` mode without `response_json_schema`. Parse and validate the fallback response through the same envelope and action-validation path. Do not use this fallback for authentication, network, or unrelated provider errors; classify the schema-complexity rejection explicitly.

Set Gemini's `max_output_tokens` to the same bounded value reserved by the Change 6 prompt budget, so generation cannot consume an unbounded response allowance.

The schema-rejection fallback and invalid-response correction share one structural retry allowance per decision:

- If the structured-output request is rejected for schema complexity, use the allowance for one JSON-mode fallback. If that response is invalid, stop the decision without another correction.
- If the structured-output request succeeds but its response fails validation, use the allowance for the existing single correction retry.
- Keep the stopping-guard correction separately bounded by its existing Change 6 rules.
- Count every actual provider request—including a request rejected during schema compilation, fallback calls, and correction calls—against the overall Change 6 model-call budget. Do not charge local failures that occur before a provider request is sent.

If the fallback response is invalid or the remaining model-call budget cannot fund the fallback, return a safe incomplete/error outcome and preserve unresolved leads. Never route an unvalidated payload.

### Verification and acceptance criteria

1. The provider schema contains only the fixed envelope, the currently allowed action enum, and an open payload object. It contains no nested action/ledger branches, dynamic ID enums, or array bounds.
2. Envelope parsing rejects missing or wrong-typed root fields, extra root keys, non-object payloads, and reserved keys inside `payload`.
3. Valid examples for every action reconstruct the existing action shape and pass `validate_change4_action()`.
4. Missing required fields, irrelevant fields, unoffered IDs, invalid evidence, invalid ledger updates, and over-limit arrays remain rejected by the Python validator.
5. `clear_next_question` and `limit_reached: "none"` normalization continue to work without weakening validation.
6. Schema-complexity rejection uses one JSON-mode fallback; invalid fallback output does not trigger another structural retry.
7. Every actual provider request is charged to the same model-call budget; local pre-request failures are not charged.
8. The stopping-guard correction remains bounded under its existing Change 6 rules.
9. A live request with `gemini-3.5-flash-lite` confirms provider acceptance. Local tests verify CodeAssist behavior but cannot establish Gemini serving acceptance.

## Change 8: Targeted workspace-candidate retrieval with focused context

### Goal

Allow Gemini to request complete source for a relevant file that local workspace search found but omitted from its initial bounded full-file response. Change 6 can return up to 20 candidate records while processing complete source for only the top five. A candidate's path or snippet is discovery metadata, not source evidence. Change 8 promotes one previously offered candidate at a time into complete, validated, processed source.

### Candidate state and identity

Maintain bounded candidate records per analysis containing a stable opaque `candidate_id`, analysis/workspace identity, validated workspace-relative path, introducing search record/graph node, the lead IDs that motivated that search, bounded rank/match metadata/snippets, candidate content hash when known, status (`not_supplied`, `supplied`, `stale`, or `unavailable`), concise status reason, and resulting chunk IDs when supplied. IDs are scoped to the analysis and cannot be used across analyses. Keep metadata and hashes in LangGraph state; raw file contents remain in the existing runtime/session cache.

Each reasoning prompt records the exact search candidate IDs it actually offers. Validation checks `FETCH_SEARCH_CANDIDATE` against this per-turn set, not all candidates retained in analysis state. Candidate offers are bounded and include ID, path, brief match rationale, and whether complete source was supplied. A candidate is offered only when it is `not_supplied`, within the targeted-fetch and depth budgets, in the active workspace, and associated with an open lead. Equivalent search reuse preserves candidate IDs, lead associations, hashes, and status rather than hiding a relevant unsupplied candidate.

### `FETCH_SEARCH_CANDIDATE` action

Add this nonterminal action to the Change 7 compact envelope's allowed action enum only when at least one eligible candidate is offered. Its payload requires `candidate_id`, one or more `lead_ids`, and a specific `reason`. Do not add candidate ID enums or action-specific schema branches to the provider schema. Python validation rejects missing, irrelevant, or unexpected fields and requires:

- The candidate ID was shown in the current prompt and belongs to this analysis and workspace.
- The candidate is still `not_supplied`, and the targeted-fetch, exploration-depth, and model-call budgets permit the action.
- Each referenced lead is currently open and was among the leads associated with the search that discovered the candidate.

The model supplies no path. The backend resolves the ID to its recorded workspace-relative path. The action is distinct from `FETCH_DEPENDENCY`: a search candidate was discovered by workspace search, not dependency analysis. Targeted fetches do not consume repository-search allowance or dependency-hop allowance, but each newly introduced file consumes effective exploration depth and the normal model-call budget.

### Fetch, failure, and processing behavior

Use the existing correlated `REQUEST_LOCAL_FILE` / `LOCAL_FILE_RESPONSE` flow for the exact recorded path. Preserve active analysis/request correlation, cancellation behavior, workspace trust and containment, protocol limits, and file-size limits. Revalidate the returned path and content on the backend; reject malformed, binary, oversized, or out-of-workspace content and never truncate it and treat it as complete. Compare the returned content hash with the candidate hash when known.

A valid offered candidate that becomes stale, unavailable, or unreadable at fetch time is a retrieval outcome: mark the candidate `stale` or `unavailable`, record a concise reason and graph outcome, then return to Gemini reasoning if budgets permit. Such an external retrieval failure does not consume the malformed-output correction retry. By contrast, invented/unoffered IDs, invalid lead associations, bad action shapes, and unexpected fields are invalid model output and use only the existing single bounded correction retry. Never route an invalid action or silently discard its fields.

For a matching complete file, run the existing parsing, Change 1 chunking/retrieval, Change 2 static analysis, cache, and embedding paths. Mark it `supplied`, store its hash and resulting chunk IDs, and expose source-grounded chunks/findings/dependency candidates. Candidate metadata and snippets alone remain ineligible as implementation evidence. Record candidate discovery, status transitions, request outcome, path, hash, relevant leads, and resulting chunk IDs in graph/search history and concise trail logs. Do not emit full source in logs or status events.

### Focused context after fetch

After successful targeted retrieval, make the new file's relevant chunks the active code context. Preserve original target-file anchors when useful, but do not automatically re-append all previous workspace-search chunks. Earlier chunks remain cached and available through validated `RECALL_CACHE`. Include the current summary, active ledger, compact graph history, status/hash, and concise static findings so Gemini can reason about the new evidence. A supplied candidate must not be fetched again when its source is active or recallable.

### Budgets, search reuse, and reporting

Fetch one candidate per action. Enforce a centrally configured small per-analysis targeted-fetch cap, aggregate transfer/work bounds, per-file size bounds, effective depth, and the overall Change 6 model-call budget, including JSON-mode fallback and correction calls. A targeted fetch is not a new repository search. Equivalent search reuse must preserve candidate statuses; a relevant `not_supplied` candidate remains offerable. A materially different search remains subject to the existing repository-search limit. If a limit blocks retrieval, state the exact limit and preserve unresolved leads.

All Change 6 ledger, evidence, terminal-report, cancellation, trust, and containment safeguards remain authoritative. Bug reports require supplied source evidence for the claimed location and cause. No-bug conclusions remain limited to examined scope. Important leads must be resolved or explicitly addressed. Stale files, candidate paths, and snippets cannot support implementation claims.

### Acceptance criteria

1. Gemini can request an unsupplied candidate by an analysis-scoped ID actually shown in its current prompt; invented or unoffered IDs are rejected.
2. Candidate fetches are allowed only for open leads associated with the introducing search and only for the backend-recorded path.
3. Valid files are completely retrieved and processed through existing parsing, retrieval, static analysis, cache, and embedding flows.
4. After retrieval, the prompt focuses on the new file's relevant chunks; earlier chunks remain recallable.
5. Candidate status, hashes, lead associations, reuse, and fetch outcomes are traceable in graph/search history.
6. Stale, unavailable, unreadable, oversized, untrusted, and out-of-workspace outcomes are recorded honestly without consuming a malformed-output correction retry.
7. Targeted-fetch, depth, transfer, and model-call budgets are enforced without consuming repository-search or dependency-hop allowance.
8. The provider schema remains the compact Change 7 envelope, including its bounded JSON-mode fallback behavior.
9. Candidate metadata/snippets are never treated as full-source evidence, and all Change 6 reporting safeguards remain in force.
10. In the tenant-idempotency scenario, Gemini can retrieve and inspect complete `idempotency_store.py` source after search omitted it, then report a cause only if the supplied evidence supports that conclusion.
