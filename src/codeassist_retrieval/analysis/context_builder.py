from __future__ import annotations

import posixpath
import re
from collections import defaultdict
from typing import Callable, Mapping, Sequence
from math import ceil

from ..chunking.models import Chunk, ChunkType
from ..chunking.treesitter_chunker import is_retrieval_candidate
from ..retrieval.pipeline import Change1Pipeline, Change1Result
from .context_models import (
    ActionValidationError, CodeSegment, DependencyCandidate, DependencyType,
    Layer0Bundle, MAX_EAGER_DEPENDENCY_CHUNKS, MAX_EAGER_DEPENDENCY_TOKENS,
    MAX_HOPS, OUTPUT_TOKEN_RESERVE, PROMPT_INPUT_HEADROOM, PromptBudgetResult,
    StaticFinding, StitchedView,
)
from .error_log import error_frame_candidates, parse_error_log, render_error_context
from .error_models import MAX_ERROR_LOG_TOKENS, ParsedErrorContext, PathStatus
from .syntax_analysis import FunctionAnalysis, analyze_source, identifier_references


def _identifier_tokens(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z_$][\w$]*", text))


def _clean_chunk_path(path: str) -> str:
    cleaned = posixpath.normpath(path.replace("\\", "/"))
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def _span_distance(start_line: int, end_line: int,
                   cursor_line: int | None, selected_span: tuple[int, int] | None) -> int:
    if selected_span is not None:
        sel_start, sel_end = selected_span
        if start_line <= sel_end and end_line >= sel_start:
            return 0
        return min(abs(start_line - sel_end), abs(end_line - sel_start),
                   abs(start_line - sel_start), abs(end_line - sel_end))
    if cursor_line is not None:
        if start_line <= cursor_line <= end_line:
            return 0
        return min(abs(start_line - cursor_line), abs(end_line - cursor_line))
    return 0


def _resolve_relative_path(base_file: str, rel_path: str) -> str | None:
    base_dir = posixpath.dirname(base_file)
    joined = posixpath.normpath(posixpath.join(base_dir, rel_path)) if base_dir else posixpath.normpath(rel_path)
    if joined.startswith(("../", "/")) or joined in {"", ".", ".."}:
        return None
    return joined


def _normalize_path(path: str) -> str:
    raw = path.replace("\\", "/")
    if (not raw or "\x00" in raw or raw.startswith("/")
            or (len(raw) > 1 and raw[1] == ":")
            or any(part == ".." for part in raw.split("/"))):
        raise ActionValidationError("Dependency path must stay inside the repository")
    normalized = posixpath.normpath(raw)
    if normalized in {"", "."} or normalized.startswith("../"):
        raise ActionValidationError("Dependency path must be a normalized repository-relative path")
    return normalized


def _chunk_group(chunks: Sequence[Chunk], chunk: Chunk) -> list[Chunk]:
    group = [item for item in chunks if item.parent_chunk_id == chunk.parent_chunk_id]
    return sorted(group, key=lambda item: (item.part_index, item.start_line))


def _format_chunk(chunk: Chunk) -> str:
    prefix = f"[{chunk.file_path}:{chunk.start_line}-{chunk.end_line} | {chunk.chunk_type.value}]"
    if chunk.total_parts > 1 and chunk.signature:
        prefix += f"\nSignature: {chunk.signature}"
    numbered = "\n".join(f"L{chunk.start_line + offset}: {line}"
                          for offset, line in enumerate(chunk.raw_code.splitlines()))
    return prefix + "\n" + numbered


def _build_stitched_view(parent_id: str, chunks: list[Chunk], source_lines: list[str]) -> StitchedView:
    ordered = sorted(chunks, key=lambda c: (c.start_line, c.end_line))
    spans: list[tuple[int, int]] = []
    for chunk in ordered:
        if spans and chunk.start_line <= spans[-1][1] + 1:
            spans[-1] = (spans[-1][0], max(spans[-1][1], chunk.end_line))
        else:
            spans.append((chunk.start_line, chunk.end_line))
    segments = [CodeSegment(start, end, "".join(source_lines[start - 1:end])) for start, end in spans]
    signature = next((c.signature for c in ordered if c.signature), None)
    return StitchedView(parent_id, [c.chunk_id for c in ordered], signature, segments)


def _is_control_block(kind: str) -> bool:
    return kind in {"condition", "branch_gate", "loop_condition", "loop_body",
                    "loop_exit", "try", "except_gate", "finally_gate"}


class Change2Pipeline:
    """Sibling stitching, same-file symbol resolution, Tree-sitter CFG checks, and Layer 0 assembly."""

    def __init__(self, count_gemini_tokens: Callable[[str], int] | None = None):
        self.count_gemini_tokens = count_gemini_tokens

    def run(self, change1: Change1Result, file_path: str, source_text: str,
            user_query: str, external_candidates: Sequence[DependencyCandidate] = (),
            cursor_line: int | None = None,
            selected_span: tuple[int, int] | None = None,
            error_context: ParsedErrorContext | None = None,
            model_input_limit: int | None = None) -> Layer0Bundle:
        normalized_file = _clean_chunk_path(file_path)
        chunks = list(change1.chunking.chunks)
        ranked_candidates = list(change1.candidates)
        if cursor_line is not None or selected_span is not None:
            ranked_candidates.sort(key=lambda r: (
                0 if r.score is not None else 1,
                -(r.score or 0.0),
                r.dense_rank if r.source == "dense" and r.dense_rank is not None else 0,
                r.sparse_rank if r.source == "bm25" and r.sparse_rank is not None else 0,
                _span_distance(r.chunk.start_line, r.chunk.end_line, cursor_line, selected_span),
                r.chunk.start_line,
            ))
        selected = _dedupe_chunks([r.chunk for r in ranked_candidates])
        lines = source_text.splitlines(keepends=True)
        anchored_ids, crash_lines = self._anchor_crash_sites(
            selected, chunks, len(lines), error_context
        )
        warnings = list(change1.warnings)
        if error_context and error_context.warnings:
            warnings.extend(error_context.warnings)
        combined_external = [*external_candidates, *error_frame_candidates(error_context)]

        bundle = self._assemble_bundle(
            change1, normalized_file, source_text, lines, user_query,
            selected, combined_external, warnings, cursor_line, selected_span,
            error_context, crash_lines,
        )
        if anchored_ids and self.count_gemini_tokens is not None and model_input_limit is not None:
            pruned = list(selected)
            while len(pruned) > len(anchored_ids):
                budget = check_full_prompt_budget(
                    render_layer0(bundle), self.count_gemini_tokens, model_input_limit
                )
                if budget.fits:
                    break
                drop_index = next(
                    (i for i in range(len(pruned) - 1, -1, -1)
                     if pruned[i].chunk_id not in anchored_ids),
                    None,
                )
                if drop_index is None:
                    break
                pruned.pop(drop_index)
                bundle = self._assemble_bundle(
                    change1, normalized_file, source_text, lines, user_query,
                    pruned, combined_external, warnings, cursor_line, selected_span,
                    error_context, crash_lines,
                )
        return bundle

    @staticmethod
    def _anchor_crash_sites(selected: list[Chunk], all_chunks: list[Chunk],
                            total_lines: int,
                            error_context: ParsedErrorContext | None) -> tuple[set[str], set[int]]:
        anchored_ids: set[str] = set()
        crash_lines: set[int] = set()
        if error_context is None:
            return anchored_ids, crash_lines
        selected_ids = {c.chunk_id for c in selected}
        for frame in error_context.frames:
            if frame.path_status != PathStatus.TARGET_FILE or frame.line is None:
                continue
            if not 1 <= frame.line <= total_lines:
                continue
            crash_lines.add(frame.line)
            match = next(
                (c for c in all_chunks
                 if is_retrieval_candidate(c) and c.start_line <= frame.line <= c.end_line),
                None,
            )
            if match is None:
                match = next((c for c in all_chunks if c.start_line <= frame.line <= c.end_line), None)
            if match is not None:
                anchored_ids.add(match.chunk_id)
                if match.chunk_id not in selected_ids:
                    selected.insert(0, match)
                    selected_ids.add(match.chunk_id)
        return anchored_ids, crash_lines

    def _assemble_bundle(self, change1: Change1Result, normalized_file: str,
                         source_text: str, lines: list[str], user_query: str,
                         selected: list[Chunk], external_candidates: Sequence[DependencyCandidate],
                         base_warnings: Sequence[str], cursor_line: int | None,
                         selected_span: tuple[int, int] | None,
                         error_context: ParsedErrorContext | None,
                         crash_lines: set[int]) -> Layer0Bundle:
        chunks = list(change1.chunking.chunks)
        anchors = list(change1.anchors)
        warnings = list(base_warnings)
        selected_spans = [(c.start_line, c.end_line) for c in selected]
        analyses: list[FunctionAnalysis] = []
        findings: list[StaticFinding] = []
        if change1.chunking.parser_used and selected_spans:
            analyses, findings, warning = analyze_source(
                source_text, normalized_file, change1.chunking.language, selected_spans
            )
            if warning:
                warnings.append(warning)
        elif selected_spans:
            warnings.append("Tree-sitter parsing was unavailable; kept retrieved code without static-analysis claims.")

        selected_ids = {c.chunk_id for c in selected}
        siblings: dict[str, Chunk] = {}
        for chunk in selected:
            if chunk.total_parts <= 1:
                continue
            siblings.update(self._needed_siblings(chunk, chunks, analyses))
        context_base = _dedupe_chunks([*selected, *siblings.values()])
        stitched: list[StitchedView] = []
        by_parent: dict[str, list[Chunk]] = defaultdict(list)
        for chunk in context_base:
            if chunk.total_parts > 1:
                by_parent[chunk.parent_chunk_id].append(chunk)
        for parent_id, group in by_parent.items():
            if any(c.chunk_id not in selected_ids for c in group):
                stitched.append(_build_stitched_view(parent_id, group, lines))

        context_base_spans = [(c.start_line, c.end_line) for c in context_base]
        same_file, import_refs, dependency_warning = self._dependencies(
            normalized_file, chunks, context_base, anchors, change1.chunking.symbols,
            source_text, change1.chunking.language, context_base_spans,
            change1.chunking.parser_used)
        if dependency_warning:
            warnings.append(dependency_warning)
        eager, deferred = self._eager_dependencies(same_file, [*anchors, *context_base], chunks, warnings)
        external = [c for c in external_candidates if c.fetchable and not c.ambiguous]
        deferred.extend(external)
        available = _dedupe_dependencies([*deferred, *import_refs,
                                          *(c for c in same_file if c.ambiguous)])
        context_chunks = _dedupe_chunks([*context_base, *eager])
        if analyses:
            context_spans = [(c.start_line, c.end_line) for c in context_chunks]
            filtered_findings: list[StaticFinding] = []
            seen_findings: set[tuple[str, int, str]] = set()
            for analysis in analyses:
                for item in analysis.findings:
                    if any(begin <= item.line <= finish for begin, finish in context_spans):
                        key = (item.code, item.line, item.message)
                        if key not in seen_findings:
                            seen_findings.add(key)
                            filtered_findings.append(item)
            error_terms = {t.casefold() for t in (error_context.bm25_error_terms if error_context else ())}
            if crash_lines or error_terms or cursor_line is not None or selected_span is not None:
                def finding_priority(item: StaticFinding) -> tuple[int, int, int, int, str]:
                    on_crash = 0 if item.line in crash_lines else 1
                    symbol = str(item.evidence.get("symbol", "")).casefold()
                    mentions_term = 0 if (symbol in error_terms or any(t in item.message.casefold() for t in error_terms)) else 1
                    focus_dist = _span_distance(item.line, item.line, cursor_line, selected_span)
                    return (on_crash, mentions_term, focus_dist, item.line, item.code)
                filtered_findings.sort(key=finding_priority)
            findings = filtered_findings
        return Layer0Bundle(
            file_path=normalized_file, user_query=user_query, anchors=anchors,
            retrieved_chunks=selected, context_chunks=context_chunks,
            stitched_views=stitched, eager_dependencies=eager,
            available_dependencies=available, static_findings=findings,
            warnings=_dedupe_strings(warnings),
            error_context=error_context,
        )

    def _needed_siblings(self, selected: Chunk, all_chunks: list[Chunk],
                         analyses: list[FunctionAnalysis]) -> dict[str, Chunk]:
        siblings = {c.chunk_id: c for c in _chunk_group(all_chunks, selected)
                    if c.chunk_id != selected.chunk_id}
        needed: dict[str, Chunk] = {}
        for sibling in siblings.values():
            # Structural: a control-flow construct in the complete parent
            # crosses a chunk boundary between the retrieved part and this sibling.
            for analysis in analyses:
                for block in analysis.graph.blocks.values():
                    if not _is_control_block(block.kind):
                        continue
                    if block.end_line < selected.start_line or block.start_line > selected.end_line:
                        continue
                    if selected.start_line <= block.start_line and block.end_line <= selected.end_line:
                        continue
                    if block.end_line >= sibling.start_line and block.start_line <= sibling.end_line:
                        needed[sibling.chunk_id] = sibling
            # Data-driven: a use in the active part reaches a definition in a
            # sibling part that is not already covered by the selected span.
            for analysis in analyses:
                for use in analysis.uses:
                    if not selected.start_line <= use.line <= selected.end_line:
                        continue
                    if any(sibling.start_line <= def_line <= sibling.end_line
                           and not (selected.start_line <= def_line <= selected.end_line)
                           for def_line in use.definitions):
                        needed[sibling.chunk_id] = sibling
        return needed

    def _dependencies(self, file_path: str, chunks: list[Chunk],
                      selected: list[Chunk], anchors: list[Chunk], symbol_index,
                      source_text: str, language: str,
                      selected_spans: list[tuple[int, int]], parser_used: bool):
        # Symbol definitions are indexed from Tree-sitter nodes separately
        # from chunks, since one merged types/constants chunk may define
        # several symbols while the chunk schema has a single symbol_name.
        definitions: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
        for definition in symbol_index:
            definitions[definition.symbol_name].append(
                (definition.line, definition.parent_chunk_id, definition.chunk_id))
        if not symbol_index:
            for chunk in chunks:
                if chunk.symbol_name:
                    definitions[chunk.symbol_name].append(
                        (chunk.start_line, chunk.parent_chunk_id, chunk.chunk_id))
        selected_parents = {chunk.parent_chunk_id for chunk in selected}
        used_names = set().union(*(_identifier_tokens(chunk.raw_code) for chunk in selected)) if selected else set()
        dependency_warning = None
        if parser_used and selected_spans:
            try:
                used_names = identifier_references(source_text, language, selected_spans)
            except Exception as exc:
                dependency_warning = f"Tree-sitter reference extraction failed ({type(exc).__name__}); used conservative lexical matching."
        same_file: list[DependencyCandidate] = []
        for symbol in sorted(used_names):
            matches = definitions.get(symbol, [])
            unique = {(line, parent, chunk_id) for line, parent, chunk_id in matches
                      if parent not in selected_parents}
            if not unique:
                continue
            if len(unique) > 1:
                same_file.append(DependencyCandidate(
                    symbol, file_path, None, DependencyType.SAME_FILE,
                    "Multiple same-file definitions could satisfy this reference.", False,
                    ambiguous=True, source="tree_sitter_symbol_index"))
                continue
            definition_line, _, _ = next(iter(unique))
            same_file.append(DependencyCandidate(
                symbol, file_path, definition_line, DependencyType.SAME_FILE,
                "The identifier occurs in the retrieved syntax and has one same-file definition.",
                True, source="tree_sitter_symbol_index"))

        imported_names: set[str] = set()
        relative_paths: dict[str, set[str]] = defaultdict(set)
        suffix = posixpath.splitext(file_path)[1] or ".py"
        for anchor in anchors:
            if anchor.chunk_type != ChunkType.IMPORTS:
                continue
            imported_names.update(_identifier_tokens(anchor.raw_code))
            self._collect_relative_imports(anchor.raw_code, file_path, suffix, relative_paths)
        imports = []
        same_names = {candidate.symbol for candidate in same_file}
        for symbol in sorted((used_names & imported_names) - same_names):
            paths = relative_paths.get(symbol, set())
            if len(paths) == 1:
                resolved = next(iter(paths))
                imports.append(DependencyCandidate(
                    symbol, resolved, None, DependencyType.CROSS_FILE,
                    "Referenced by retrieved code and resolved from an exact relative import.",
                    True, source="relative_import"))
            elif len(paths) > 1:
                imports.append(DependencyCandidate(
                    symbol, None, None, DependencyType.CROSS_FILE,
                    "Multiple relative import statements bind this symbol.",
                    False, ambiguous=True, source="relative_import"))
            else:
                imports.append(DependencyCandidate(
                    symbol, None, None, DependencyType.IMPORT_REFERENCE,
                    "Referenced by retrieved code and present in the imports anchor; project path is unresolved without a workspace file index.",
                    False, source="imports_anchor"))
        return same_file, imports, dependency_warning

    @staticmethod
    def _collect_relative_imports(raw_code: str, file_path: str, py_suffix: str,
                                  relative_paths: dict[str, set[str]]) -> None:
        # Python: from .mod import sym [as alias]
        for match in re.finditer(
            r"from\s+(\.+)([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s+import\s+(\([^)]+\)|[^\n;#]+)",
            raw_code,
        ):
            dots, module, clause = match.groups()
            prefix = "../" * (len(dots) - 1)
            rel_target = prefix + module.replace(".", "/") + (py_suffix if py_suffix in {".py", ".pyi"} else ".py")
            resolved = _resolve_relative_path(file_path, rel_target)
            if not resolved:
                continue
            cleaned = clause.strip("() \t\r\n")
            for item in cleaned.split(","):
                item = item.strip()
                if not item or item == "*":
                    continue
                alias_match = re.match(r"^[A-Za-z_]\w*\s+as\s+([A-Za-z_]\w*)$", item)
                name = alias_match.group(1) if alias_match else item.split()[0]
                if re.match(r"^[A-Za-z_]\w*$", name):
                    relative_paths[name].add(resolved)
        # JS/TS: import ... from './rel/path.ext' (only when explicit extension is present)
        for match in re.finditer(
            r"""import\s+([^'"]+?)\s+from\s+['"](\.\.?/[^'"]+\.[A-Za-z0-9]+)['"]""",
            raw_code,
        ):
            clause, rel_target = match.groups()
            resolved = _resolve_relative_path(file_path, rel_target)
            if not resolved:
                continue
            for item in re.split(r"[,{}]", clause):
                item = item.strip()
                if not item:
                    continue
                alias_match = re.match(r"^(?:\*|[A-Za-z_$][\w$]*)\s+as\s+([A-Za-z_$][\w$]*)$", item)
                name = alias_match.group(1) if alias_match else item
                if re.match(r"^[A-Za-z_$][\w$]*$", name) and name not in {"type", "default"}:
                    relative_paths[name].add(resolved)

    def _eager_dependencies(self, candidates: list[DependencyCandidate],
                            current_context: list[Chunk], all_chunks: list[Chunk],
                            warnings: list[str]):
        if not candidates:
            return [], []
        if self.count_gemini_tokens is None:
            warnings.append("Gemini countTokens is not connected yet; same-file dependencies were deferred instead of estimated.")
            return [], candidates
        eager: list[Chunk] = []
        deferred: list[DependencyCandidate] = []
        current_parents = {c.parent_chunk_id for c in current_context}
        for candidate_index, candidate in enumerate(candidates):
            if candidate.ambiguous or not candidate.fetchable:
                deferred.append(candidate)
                continue
            # Dependency chunk resolution is unambiguous by symbol and source line.
            target = next((c for c in all_chunks
                           if c.file_path == candidate.file_path and candidate.line is not None
                           and c.start_line <= candidate.line <= c.end_line), None)
            if target is None:
                deferred.append(candidate)
                continue
            group = _chunk_group(all_chunks, target)
            if target.parent_chunk_id in current_parents or any(
                    c.parent_chunk_id == target.parent_chunk_id for c in eager):
                continue
            proposed = _dedupe_chunks([*eager, *group])
            if len(proposed) > MAX_EAGER_DEPENDENCY_CHUNKS:
                deferred.append(candidate)
                continue
            # Enforce the dependency-only ceiling here. The eventual complete
            # Gemini request is counted separately by the later LLM stage.
            rendered = "\n".join(_format_chunk(c) for c in proposed)
            try:
                token_count = self.count_gemini_tokens(rendered)
            except Exception:
                warnings.append("Gemini countTokens failed; remaining same-file dependencies were deferred.")
                deferred.extend([candidate, *candidates[candidate_index + 1:]])
                break
            if token_count <= MAX_EAGER_DEPENDENCY_TOKENS:
                eager = proposed
            else:
                deferred.append(candidate)
        return _dedupe_chunks(eager), _dedupe_dependencies(deferred)


def _dedupe_chunks(chunks: Sequence[Chunk]) -> list[Chunk]:
    result = []
    seen = set()
    for chunk in chunks:
        if chunk.chunk_id not in seen:
            seen.add(chunk.chunk_id)
            result.append(chunk)
    return result


def _dedupe_dependencies(candidates: Sequence[DependencyCandidate]) -> list[DependencyCandidate]:
    result = []
    seen = set()
    for candidate in candidates:
        key = (candidate.symbol, candidate.file_path, candidate.line,
               candidate.dependency_type, candidate.ambiguous)
        if key not in seen:
            seen.add(key)
            result.append(candidate)
    return result


def _dedupe_strings(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(values))


def validate_action(payload: Mapping[str, object],
                    available_dependencies: Sequence[DependencyCandidate],
                    hops_used: int = 0, require_step_summary: bool = False,
                    max_hops: int = MAX_HOPS) -> dict[str, object]:
    """Strict Change 2 action validation; rejects prose guesses and extra fields."""
    if not isinstance(payload, Mapping):
        raise ActionValidationError("Action must be a JSON object")
    action = payload.get("action")
    fields = {
        "FETCH_DEPENDENCY": {"symbol", "file_path", "line", "reason"},
        "REPORT_BUG": {"summary", "file_path", "line", "details"},
        "REPORT_NO_BUG": {"summary"},
        "ANALYSIS_INCOMPLETE": {"reason"},
    }
    if not isinstance(action, str) or action not in fields:
        raise ActionValidationError("Unknown action; expected FETCH_DEPENDENCY, REPORT_BUG, REPORT_NO_BUG, or ANALYSIS_INCOMPLETE")
    expected = {"action", *fields[action]}
    if require_step_summary:
        expected.add("step_summary")
    if set(payload) != expected:
        raise ActionValidationError(f"Action fields must be exactly: {', '.join(sorted(expected))}")
    if require_step_summary and (not isinstance(payload.get("step_summary"), str) or not payload["step_summary"].strip()):
        raise ActionValidationError("step_summary must be a non-empty string")
    if action == "FETCH_DEPENDENCY":
        if not isinstance(hops_used, int) or isinstance(hops_used, bool) or hops_used < 0:
            raise ActionValidationError("hops_used must be a non-negative integer")
        if not isinstance(max_hops, int) or isinstance(max_hops, bool):
            raise ActionValidationError("max_hops must be an integer")
        effective_max_hops = min(max(0, max_hops), MAX_HOPS)
        if hops_used >= effective_max_hops:
            raise ActionValidationError(f"Dependency expansion reached MAX_HOPS={effective_max_hops}")
        symbol, file_path, line = payload["symbol"], payload["file_path"], payload["line"]
        reason = payload["reason"]
        if not isinstance(symbol, str) or not symbol.strip() or not isinstance(file_path, str):
            raise ActionValidationError("FETCH_DEPENDENCY requires a symbol and repository-relative file_path")
        normalized = _normalize_path(file_path)
        if line is not None and (not isinstance(line, int) or isinstance(line, bool) or line < 1):
            raise ActionValidationError("line must be a positive integer or null")
        if not isinstance(reason, str) or not reason.strip():
            raise ActionValidationError("reason must be a non-empty string")
        match = False
        for candidate in available_dependencies:
            if not candidate.fetchable or candidate.ambiguous or candidate.symbol != symbol or candidate.file_path is None:
                continue
            try:
                candidate_path = _normalize_path(candidate.file_path)
            except ActionValidationError:
                continue
            if candidate_path == normalized and candidate.line == line:
                match = True
                break
        if not match:
            allowed = "; ".join(
                f"{item.symbol}@{item.file_path}:{item.line}"
                for item in available_dependencies
                if item.fetchable and not item.ambiguous and item.file_path
            ) or "(none)"
            raise ActionValidationError(
                "Requested dependency is not an exact fetchable entry in the available list. "
                f"Allowed entries: {allowed}"
            )
    elif action == "REPORT_BUG":
        if not all(isinstance(payload.get(k), str) and payload[k].strip() for k in ("summary", "file_path", "details")):
            raise ActionValidationError("REPORT_BUG requires non-empty summary, file_path, and details")
        _normalize_path(payload["file_path"])
        line = payload["line"]
        if not isinstance(line, int) or isinstance(line, bool) or line < 1:
            raise ActionValidationError("REPORT_BUG line must be a positive integer")
    elif action == "REPORT_NO_BUG":
        if not isinstance(payload.get("summary"), str) or not payload["summary"].strip():
            raise ActionValidationError("REPORT_NO_BUG requires a non-empty summary")
    elif action == "ANALYSIS_INCOMPLETE":
        if not isinstance(payload.get("reason"), str) or not payload["reason"].strip():
            raise ActionValidationError("ANALYSIS_INCOMPLETE requires a non-empty reason")
    validated = dict(payload)
    if action in {"FETCH_DEPENDENCY", "REPORT_BUG"}:
        validated["file_path"] = _normalize_path(str(payload["file_path"]))
    return validated


def action_schema(require_step_summary: bool = False) -> dict[str, object]:
    """Return the machine-readable Change 2 action contract for structured output."""
    actions = {
        "FETCH_DEPENDENCY": {"symbol": {"type": "string", "minLength": 1},
                             "file_path": {"type": "string", "minLength": 1},
                             "line": {"anyOf": [{"type": "integer", "minimum": 1}, {"type": "null"}]},
                             "reason": {"type": "string", "minLength": 1}},
        "REPORT_BUG": {"summary": {"type": "string", "minLength": 1},
                       "file_path": {"type": "string", "minLength": 1},
                       "line": {"type": "integer", "minimum": 1},
                       "details": {"type": "string", "minLength": 1}},
        "REPORT_NO_BUG": {"summary": {"type": "string", "minLength": 1}},
        "ANALYSIS_INCOMPLETE": {"reason": {"type": "string", "minLength": 1}},
    }
    variants = []
    for action, properties in actions.items():
        props: dict[str, object] = {"action": {"const": action}, **properties}
        required = ["action", *properties]
        if require_step_summary:
            props["step_summary"] = {"type": "string", "minLength": 1}
            required.append("step_summary")
        variants.append({"type": "object", "properties": props,
                         "required": required, "additionalProperties": False})
    return {"oneOf": variants}


def validate_action_with_retry(payload: object,
                               available_dependencies: Sequence[DependencyCandidate],
                               retry_callback: Callable[[str, Sequence[DependencyCandidate], dict[str, object]], object] | None,
                               hops_used: int = 0, require_step_summary: bool = False,
                               max_hops: int = MAX_HOPS) -> dict[str, object]:
    """Validate once, request one schema-guided correction, then stop safely."""
    try:
        return validate_action(payload, available_dependencies, hops_used,
                               require_step_summary, max_hops)
    except (ActionValidationError, TypeError, ValueError) as first_error:
        if retry_callback is not None:
            try:
                corrected = retry_callback(str(first_error), available_dependencies,
                                           action_schema(require_step_summary))
                return validate_action(corrected, available_dependencies, hops_used,
                                       require_step_summary, max_hops)
            except Exception as retry_error:
                reason = f"Structured action remained invalid after one retry; no dependency was fetched ({type(retry_error).__name__})."
        else:
            reason = "Structured action was invalid and no retry callback was configured; no dependency was fetched."
        incomplete: dict[str, object] = {"action": "ANALYSIS_INCOMPLETE", "reason": reason}
        if require_step_summary:
            incomplete["step_summary"] = "Stopped after structured-action validation failed."
        return incomplete


def resolve_same_file_dependency(candidate: DependencyCandidate,
                                 chunks: Sequence[Chunk]) -> list[Chunk] | None:
    """Resolve only an exact, validated same-file candidate to its base chunk group."""
    if (candidate.dependency_type != DependencyType.SAME_FILE or not candidate.fetchable
            or candidate.ambiguous or not candidate.file_path or candidate.line is None):
        return None
    normalized_path = _clean_chunk_path(candidate.file_path)
    matches = [chunk for chunk in chunks
               if _clean_chunk_path(chunk.file_path) == normalized_path
               and chunk.start_line <= candidate.line <= chunk.end_line]
    if not matches:
        return None
    parents = {chunk.parent_chunk_id for chunk in matches}
    if len(parents) != 1:
        return None
    return _chunk_group(chunks, matches[0])


def check_full_prompt_budget(full_prompt: str,
                             count_gemini_tokens: Callable[[str], int],
                             model_input_limit: int,
                             output_reserve: int = OUTPUT_TOKEN_RESERVE,
                             headroom_fraction: float = PROMPT_INPUT_HEADROOM) -> PromptBudgetResult:
    """Count the actual text sent as Gemini contents, plus output reserve and headroom.

    Gemini's countTokens endpoint does not count responseJsonSchema. The generation
    request still includes that schema, so the configured headroom helps cover
    provider-side framing and the compact schema's small additional cost.
    """
    if model_input_limit <= 0 or output_reserve < 0 or not 0 <= headroom_fraction < 1:
        raise ValueError("Invalid model limit, output reserve, or prompt headroom")
    headroom = ceil(model_input_limit * headroom_fraction)
    try:
        count = int(count_gemini_tokens(full_prompt))
    except Exception as exc:
        return PromptBudgetResult(None, model_input_limit, output_reserve, headroom, False,
                                  f"Gemini countTokens failed ({type(exc).__name__}): {exc}")
    fits = count + output_reserve + headroom <= model_input_limit
    reason = None if fits else "Complete prompt plus output reserve and headroom exceeds the model input limit."
    return PromptBudgetResult(count, model_input_limit, output_reserve, headroom, fits, reason)


def render_layer0(bundle: Layer0Bundle) -> str:
    """Render bounded, source-grounded Layer 0 context without a raw CFG dump."""
    parts = ["### User Query\n" + bundle.user_query]
    if bundle.error_context is not None:
        parts.append(render_error_context(bundle.error_context))
    if bundle.anchors:
        parts.append("### File Anchors\n" + "\n\n".join(_format_chunk(c) for c in bundle.anchors))
    represented = {cid for view in bundle.stitched_views for cid in view.chunk_ids}
    ordinary = [c for c in bundle.context_chunks if c.chunk_id not in represented]
    if ordinary:
        parts.append("### Retrieved and Required Code\n" + "\n\n".join(_format_chunk(c) for c in ordinary))
    for view in bundle.stitched_views:
        body = []
        if view.signature:
            body.append("Signature: " + view.signature)
        for segment in view.segments:
            numbered = "\n".join(
                f"L{segment.start_line + offset}: {line}"
                for offset, line in enumerate(segment.raw_code.splitlines())
            )
            body.append(f"[{bundle.file_path}:{segment.start_line}-{segment.end_line}]\n{numbered}")
        parts.append("### Stitched Sibling View\n" + "\n".join(body))
    notes = bundle.render_static_notes()
    if notes:
        parts.append("### Static Findings and Dependency Menu\n" + notes)
    if bundle.warnings:
        parts.append("### Analysis Notes\n" + "\n".join(f"- {warning}" for warning in bundle.warnings))
    return "\n\n".join(parts)


class Change3Pipeline:
    """End-to-end Change 3 -> Change 1 -> Change 2 Layer 0 pipeline."""

    def __init__(self, change1: Change1Pipeline | None = None,
                 change2: Change2Pipeline | None = None,
                 count_gemini_tokens: Callable[[str], int] | None = None):
        self.count_gemini_tokens = count_gemini_tokens
        self.change1 = change1 or Change1Pipeline()
        self.change2 = change2 or Change2Pipeline(count_gemini_tokens=count_gemini_tokens)
        if self.change2.count_gemini_tokens is None and count_gemini_tokens is not None:
            self.change2.count_gemini_tokens = count_gemini_tokens

    def run(self, file_path: str, source_text: str, user_query: str,
            raw_error_log: str | None = None, error_source: str = "manual_paste",
            language: str | None = None, cursor_line: int | None = None,
            selected_span: tuple[int, int] | None = None,
            external_candidates: Sequence[DependencyCandidate] = (),
            model_input_limit: int | None = None,
            max_error_log_tokens: int = MAX_ERROR_LOG_TOKENS) -> Layer0Bundle:
        parsed = parse_error_log(
            raw_error_log,
            file_path,
            count_gemini_tokens=self.count_gemini_tokens,
            max_tokens=max_error_log_tokens,
            source=error_source,
        )
        error_terms = parsed.bm25_error_terms if parsed is not None else ()
        stage1 = self.change1.run(
            file_path=file_path,
            source_text=source_text,
            user_query=user_query,
            language=language,
            focus_line=cursor_line,
            error_terms=error_terms,
        )
        return self.change2.run(
            change1=stage1,
            file_path=file_path,
            source_text=source_text,
            user_query=user_query,
            external_candidates=external_candidates,
            cursor_line=cursor_line,
            selected_span=selected_span,
            error_context=parsed,
            model_input_limit=model_input_limit,
        )
