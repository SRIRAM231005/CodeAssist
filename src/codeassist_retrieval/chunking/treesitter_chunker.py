from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from .models import Chunk, ChunkType, ChunkingResult, SymbolDefinition
from .tokenization import CodeBertTokenCounter, code_tokens

MAX_CHUNK_TOKENS = 380
MIN_TAIL_TOKENS = 80
CHUNK_OVERLAP_LINES = 2
_LOGIC = {ChunkType.FUNCTION, ChunkType.CLASS, ChunkType.TYPES_CONST,
          ChunkType.EXPORT, ChunkType.LINE}

EXTENSION_LANGUAGE = {
    ".py": "python", ".pyi": "python", ".js": "javascript", ".jsx": "javascript",
    ".mjs": "javascript", ".cjs": "javascript", ".ts": "typescript", ".tsx": "tsx",
    ".java": "java", ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp",
    ".cxx": "cpp", ".hpp": "cpp", ".go": "go", ".rs": "rust", ".rb": "ruby",
    ".php": "php", ".cs": "c_sharp", ".swift": "swift", ".kt": "kotlin",
    ".scala": "scala", ".lua": "lua", ".sh": "bash", ".json": "json",
    ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".html": "html",
    ".css": "css", ".sql": "sql",
}
_FUNCTIONS = {"function_definition", "function_declaration", "function_item",
              "method_definition", "method_declaration", "function", "arrow_function",
              "generator_function", "constructor_declaration", "lambda_expression"}
_CLASSES = {"class_definition", "class_declaration", "class_specifier", "impl_item", "trait_item"}
_IMPORTS = {"import_statement", "import_from_statement", "import_declaration",
            "use_declaration", "include_directive", "preproc_include", "package_clause",
            "using_declaration"}
_TYPES = {"type_alias_declaration", "type_definition", "typedef_declaration",
          "const_declaration", "enum_declaration", "struct_declaration", "struct_item",
          "interface_declaration",
          "macro_definition", "preproc_def", "variable_declaration",
          "lexical_declaration"}
_COMMENTS = {"comment", "line_comment", "block_comment"}


def _hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(normalized.encode("utf-8", errors="replace")).hexdigest()


def _tokens(text: str) -> list[str]:
    return code_tokens(text)


def _text(source: bytes, node: Any) -> str:
    return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _syntax_hash(node: Any, source: bytes) -> str:
    """Hash CST structure and normalized leaf text, excluding comment nodes."""
    parts: list[str] = []

    def visit(current: Any) -> None:
        if current.type in _COMMENTS:
            return
        parts.append(current.type)
        # Include anonymous punctuation/operator nodes as syntax too; a change
        # from `+` to `-` must invalidate a chunk hash.
        children = list(current.children)
        if children:
            for child in children:
                visit(child)
        else:
            leaf = _text(source, current)
            parts.append(re.sub(r"\s+", " ", leaf).strip())

    visit(node)
    return hashlib.sha256("\x1f".join(parts).encode("utf-8", errors="replace")).hexdigest()


def _symbol(node: Any, source: bytes) -> str | None:
    for field in ("name", "declarator"):
        child = node.child_by_field_name(field)
        if child is not None:
            match = re.search(r"[A-Za-z_$][\w$]*", _text(source, child))
            if match:
                return match.group(0)
    first = _text(source, node).splitlines()[0] if node.start_byte < node.end_byte else ""
    assigned = re.search(r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=", first)
    if assigned:
        return assigned.group(1)
    match = re.search(r"(?:class|struct|interface|enum|function|def|fn|func|type)\s+([\w$]+)", first)
    return match.group(1) if match else None


def _classify(node: Any, text: str) -> ChunkType:
    kind = node.type
    if kind in {"package_clause", "package_declaration", "namespace_definition", "namespace_declaration"}:
        return ChunkType.HEADER
    if re.match(r"\s*#\s*(?:pragma|line)\b", text):
        return ChunkType.HEADER
    if kind in {"module", "module_documentation"}:
        return ChunkType.HEADER
    if kind in {"expression_statement", "string"} and not text.lstrip().startswith(("export", "module.exports")):
        # Leading module docstrings are metadata, not executable code.
        if text.lstrip().startswith(('"""', "'''", '"', "'")):
            return ChunkType.HEADER
    if kind in _IMPORTS or kind.startswith("import_") or re.search(r"\brequire\s*\(", text):
        return ChunkType.IMPORTS
    if kind in _CLASSES:
        return ChunkType.CLASS
    if kind in _FUNCTIONS:
        return ChunkType.FUNCTION
    if kind in {"lexical_declaration", "variable_declaration"} and re.search(
            r"(?:=>|\bfunction\b|\basync\s+function\b)", text):
        return ChunkType.FUNCTION
    if "decorat" in kind or "annotation_wrapper" in kind:
        child_types = {child.type for child in node.named_children}
        if child_types & _FUNCTIONS:
            return ChunkType.FUNCTION
        if child_types & _CLASSES:
            return ChunkType.CLASS
    if kind in _TYPES or kind.startswith(("type_alias", "enum_", "struct_")):
        return ChunkType.TYPES_CONST
    if kind in {"export_statement", "export_declaration"}:
        children = list(node.named_children)
        if children and children[0].type in _FUNCTIONS:
            return ChunkType.FUNCTION
        if children and children[0].type in _CLASSES:
            return ChunkType.CLASS
        if children and children[0].type in {"lexical_declaration", "variable_declaration"}:
            child_text = text
            if re.search(r"(?:=>|\bfunction\b)", child_text):
                return ChunkType.FUNCTION
            if re.search(r"\b(?:const|let|var)\s+[A-Z][A-Z0-9_]*\b", child_text):
                return ChunkType.TYPES_CONST
        return ChunkType.EXPORT
    if "export" in kind or re.match(r"\s*(export\s*\{|module\.exports|exports\.|__all__\s*=)", text):
        return ChunkType.EXPORT
    if kind in {"expression_statement", "assignment", "assignment_expression"} and re.match(
            r"\s*(?:[A-Z][A-Z0-9_]*\s*=|(?:const|let|var)\s+[A-Z][A-Z0-9_]*)", text):
        return ChunkType.TYPES_CONST
    return ChunkType.LINE


_BODY_TYPES = {
    "block", "class_body", "declaration_list", "compound_statement",
    "field_declaration_list", "enum_body", "enumerator_list", "interface_body",
}


def _body_node(declaration: Any) -> Any | None:
    body = declaration.child_by_field_name("body")
    if body is None:
        body = next((c for c in declaration.named_children if c.type in _BODY_TYPES), None)
    return body


@dataclass
class _Unit:
    kind: ChunkType
    start: int
    end: int
    symbol: str | None
    scope: str | None
    signature: str | None
    raw: str
    boundaries: list[int]
    syntax_hash: str
    syntax_children: list[tuple[int, int, str]] = field(default_factory=list)


class TreeSitterChunker:
    """Tree-sitter chunking with explicit degraded fallback status."""

    def __init__(self, tokenizer: Any = None, max_chunk_tokens: int = MAX_CHUNK_TOKENS,
                 min_tail_tokens: int = MIN_TAIL_TOKENS,
                 overlap_lines: int = CHUNK_OVERLAP_LINES):
        self.token_counter = tokenizer if hasattr(tokenizer, "count") else None
        self.tokenizer = tokenizer if hasattr(tokenizer, "encode") else None
        self.max_tokens = max_chunk_tokens
        self.min_tail = min_tail_tokens
        self.overlap = overlap_lines
        self.grammar_status: dict[str, str] = {}

    @staticmethod
    def language_for(file_path: str) -> str | None:
        suffix = PurePosixPath(file_path).suffix.casefold()
        if not suffix:
            return None
        # Known aliases map to Tree-sitter grammar identifiers; unknown
        # extensions fall back to the extension as a grammar hint. Callers can
        # always supply an explicit grammar identifier through `language=`.
        return EXTENSION_LANGUAGE.get(suffix, suffix.lstrip(".").replace("-", "_").replace("+", "p"))

    @staticmethod
    def parse_source(source_text: str, language: str):
        """Parse source with the selected Tree-sitter grammar."""
        from tree_sitter_language_pack import get_parser
        parser = get_parser(language)
        return parser.parse(source_text.encode("utf-8"))

    def _count(self, text: str) -> int:
        if self.token_counter is not None:
            try:
                return self.token_counter.count(text)
            except Exception:
                return max(1, (len(text) + 3) // 4)
        if self.tokenizer is None:
            self.token_counter = CodeBertTokenCounter()
            if not self.token_counter.load():
                # Degraded boundary estimate only. Dense retrieval can still
                # work when the remote Space checks and rejects overlong input.
                return max(1, (len(text) + 3) // 4)
        return len(self.tokenizer.encode(text, add_special_tokens=True)) if self.tokenizer else self.token_counter.count(text)

    @property
    def exact_tokenizer_available(self) -> bool:
        return self.tokenizer is not None or bool(getattr(self.token_counter, "available", False))

    def chunk(self, file_path: str, source_text: str, language: str | None = None) -> ChunkingResult:
        path = PurePosixPath(file_path.replace("\\", "/")).as_posix()
        while path.startswith("./"):
            path = path[2:]
        language = language or self.language_for(path)
        if not language:
            return ChunkingResult("unknown", self._fallback(path, source_text, "unknown"), False,
                                  "No grammar mapping for this file extension; used source-order fallback.")
        try:
            self.grammar_status[language] = "loaded"
            source = source_text.encode("utf-8")
            tree = self.parse_source(source_text, language)
            if tree.root_node.has_error:
                self.grammar_status[language] = "parse_error"
                return ChunkingResult(language, self._fallback(path, source_text, language), False,
                                      "Tree-sitter syntax errors; used source-order fallback.")
            units = self._units(tree.root_node, source, source_text)
            if not units:
                self.grammar_status[language] = "empty_parse"
                return ChunkingResult(language, self._fallback(path, source_text, language), False,
                                      "No top-level syntax units; used source-order fallback.")
            chunks = self._build(path, language, source_text, units)
            symbols = self._symbol_index(tree.root_node, source, chunks)
            self.grammar_status[language] = "parsed"
            warning = None if self.exact_tokenizer_available else (
                "CodeBERT tokenizer unavailable; approximate counts were used for split boundaries. "
                "Dense retrieval will be skipped unless exact input length can be verified; lexical fallback remains available.")
            return ChunkingResult(language, chunks, True, warning, symbols)
        except Exception as exc:
            self.grammar_status[language] = f"unavailable:{type(exc).__name__}"
            return ChunkingResult(language, self._fallback(path, source_text, language), False,
                                  f"Tree-sitter unavailable ({type(exc).__name__}); used source-order fallback.")

    def _units(self, root: Any, source: bytes, source_text: str) -> list[_Unit]:
        lines = source_text.splitlines(keepends=True)
        units: list[_Unit] = []
        pending: list[Any] = []
        covered = 0
        scope: str | None = None
        for node in root.named_children:
            if node.type in _COMMENTS:
                pending.append(node)
                continue
            start = node.start_point.row
            end = node.end_point.row + (1 if node.end_point.column else 0)
            if pending:
                preamble = [c for c in pending if re.match(
                    r"\s*(?:#!|#\s*(?:pragma|!))", _text(source, c))]
                if preamble:
                    hstart = min(c.start_point.row for c in preamble)
                    hend = max(c.end_point.row + (1 if c.end_point.column else 0) for c in preamble)
                    header_raw = "".join(lines[hstart:hend])
                    units.append(_Unit(ChunkType.HEADER, hstart, hend, None, None,
                                       None, header_raw, [hend], _hash(header_raw)))
                    covered = max(covered, hend)
                    pending = [c for c in pending if c not in preamble]
            if pending:
                next_start = start
                for comment_node in reversed(pending):
                    cend = comment_node.end_point.row + (1 if comment_node.end_point.column else 0)
                    between = "".join(lines[cend:next_start])
                    if "\n" not in between and not between.strip():
                        next_start = comment_node.start_point.row
                    else:
                        break
                start = next_start
                pending.clear()
            if start > covered:
                gap = "".join(lines[covered:start])
                if gap.strip():
                    units.append(_Unit(ChunkType.HEADER if not units else ChunkType.LINE,
                                       covered, start, None, scope, None, gap, [start], _hash(gap)))
                elif gap and units:
                    units[-1].raw += gap
                    units[-1].end = start
            text = _text(source, node)
            kind = _classify(node, text)
            declaration = node
            if "decorat" in node.type.casefold() or "annotation_wrapper" in node.type.casefold():
                declaration = next((child for child in node.named_children
                                    if child.type in _FUNCTIONS | _CLASSES), node)
            name = _symbol(declaration, source)
            body = _body_node(declaration)
            if body is not None:
                signature = source[declaration.start_byte:body.start_byte].decode("utf-8", errors="replace").strip()
                if body.type in {"block", "class_body", "compound_statement"} and signature and not signature.endswith((":", "{")):
                    signature += " {"
            else:
                signature = text.splitlines()[0].strip() if text.splitlines() else None
                if "=>" in (signature or ""):
                    signature = signature.split("=>", 1)[0].rstrip() + " =>"
                elif signature and "{" in signature:
                    signature = signature.split("{", 1)[0].rstrip() + " {"
            actual_end = min(end, len(lines))
            syntax_boundaries = []
            syntax_children: list[tuple[int, int, str]] = []
            if body is not None:
                for child in body.named_children:
                    child_start = child.start_point.row
                    boundary = child.end_point.row + (1 if child.end_point.column else 0)
                    if start < boundary <= actual_end:
                        syntax_boundaries.append(boundary)
                        syntax_children.append((child_start, boundary, _syntax_hash(child, source)))
                        if kind == ChunkType.CLASS and (
                                child.type in (_FUNCTIONS | _CLASSES) or "decorat" in child.type.casefold()):
                            method_decl = next((m for m in child.named_children
                                                if m.type in _FUNCTIONS | _CLASSES), child)
                            method_body = _body_node(method_decl)
                            if method_body is not None:
                                for stmt in method_body.named_children:
                                    stmt_boundary = stmt.end_point.row + (1 if stmt.end_point.column else 0)
                                    if start < stmt_boundary <= actual_end:
                                        syntax_boundaries.append(stmt_boundary)
            else:
                syntax_children.append((start, actual_end, _syntax_hash(node, source)))
            syntax_boundaries.append(actual_end)
            units.append(_Unit(kind, start, actual_end, name, scope, signature,
                               "".join(lines[start:actual_end]) or text,
                               sorted(set(syntax_boundaries)), _syntax_hash(node, source), syntax_children))
            covered = max(covered, actual_end)
        if covered < len(lines):
            tail = "".join(lines[covered:])
            if tail.strip():
                units.append(_Unit(ChunkType.HEADER if not units else ChunkType.LINE,
                                   covered, len(lines), None, scope, None, tail, [len(lines)], _hash(tail)))
        return self._merge(units)

    @staticmethod
    def _merge(units: list[_Unit]) -> list[_Unit]:
        out: list[_Unit] = []
        lightweight = {ChunkType.HEADER, ChunkType.IMPORTS, ChunkType.TYPES_CONST,
                       ChunkType.EXPORT, ChunkType.LINE}
        for item in units:
            if out and item.kind == out[-1].kind and item.kind in lightweight:
                prev = out[-1]
                prev.raw += item.raw
                prev.end = item.end
                prev.symbol = prev.signature = None
                prev.boundaries = sorted(set(prev.boundaries + item.boundaries))
                prev.syntax_hash = _hash(prev.syntax_hash + item.syntax_hash)
                prev.syntax_children.extend(item.syntax_children)
            else:
                out.append(item)
        return out

    @staticmethod
    def _embed_text(chunk: Chunk) -> str:
        meta = [f"type:{chunk.chunk_type.value}"]
        if chunk.symbol_name:
            meta.append(f"symbol:{chunk.symbol_name}")
        if chunk.enclosing_scope:
            meta.append(f"scope:{chunk.enclosing_scope}")
        if chunk.signature:
            meta.append(f"signature:{chunk.signature}")
        return " ".join(meta) + "\n" + chunk.raw_code

    def _build(self, path: str, language: str, text: str, units: list[_Unit]) -> list[Chunk]:
        lines = text.splitlines(keepends=True)
        chunks: list[Chunk] = []
        for unit in units:
            if unit.start >= unit.end:
                continue
            parent_id = f"{path}::{unit.start + 1}-{unit.end}"
            raw = "".join(lines[unit.start:unit.end])
            base = Chunk(parent_id, parent_id, 1, 1, unit.kind, unit.symbol, unit.scope,
                         unit.signature, path, language, unit.start + 1, unit.end,
                         raw, _tokens(raw), unit.syntax_hash)
            if unit.kind not in _LOGIC or self._count(self._embed_text(base)) <= self.max_tokens:
                chunks.append(base)
                continue
            spans = self._split(unit, lines, path, language)
            if len(spans) <= 1:
                chunks.append(base)
                continue
            total = len(spans)
            for part_index, (start, end) in enumerate(spans, 1):
                part_raw = "".join(lines[start:end])
                cid = f"{path}::{start + 1}-{end}::p{part_index}"
                covered_hashes = [digest for child_start, child_end, digest in unit.syntax_children
                                  if child_end > start and child_start < end]
                if covered_hashes:
                    normalized_nodes = (unit.kind.value + "\x1f" + (unit.signature or "") + "\x1f" +
                                        "\x1f".join(covered_hashes))
                else:
                    normalized_nodes = (unit.kind.value + "\x1f" + (unit.signature or "") + "\x1f" +
                                        _hash(part_raw))
                part_ast_hash = hashlib.sha256(normalized_nodes.encode("utf-8", errors="replace")).hexdigest()
                chunk = Chunk(cid, parent_id, part_index, total, unit.kind, unit.symbol,
                              unit.scope, unit.signature, path, language, start + 1, end,
                              part_raw, _tokens(part_raw), part_ast_hash)
                chunks.append(chunk)
        return chunks

    def _split(self, unit: _Unit, lines: list[str], path: str, language: str) -> list[tuple[int, int]]:
        # Boundaries come from direct CST body children (statements/members).
        # If no suitable child boundary fits, keep the full syntax construct.
        boundaries = sorted(set([unit.end, *unit.boundaries]))
        spans: list[tuple[int, int]] = []
        cursor = unit.start
        while cursor < unit.end:
            choices = [b for b in boundaries if b > cursor]
            best = None
            source_start = max(unit.start, cursor - self.overlap) if spans else cursor
            for boundary in choices:
                candidate = "".join(lines[source_start:boundary])
                trial = Chunk("", "", 1, 1, unit.kind, unit.symbol, unit.scope,
                              unit.signature, path, language, source_start + 1, boundary,
                              candidate, [], "")
                if self._count(self._embed_text(trial)) > self.max_tokens:
                    break
                best = boundary
            if best is None:
                # Keep an oversized single syntax construct intact rather than collapsing the whole parent.
                best = choices[0]
            spans.append((cursor, best))
            cursor = best
        if len(spans) < 2:
            return spans
        spans = [(max(unit.start, start - self.overlap) if i else start, end)
                 for i, (start, end) in enumerate(spans)]
        last_start, last_end = spans[-1]
        tail_raw = "".join(lines[last_start:last_end])
        tail_trial = Chunk("", "", 1, 1, unit.kind, unit.symbol, unit.scope,
                           unit.signature, path, language, last_start + 1, last_end,
                           tail_raw, [], "")
        if self._count(self._embed_text(tail_trial)) < self.min_tail:
            prev_start, _ = spans[-2]
            merged_raw = "".join(lines[prev_start:last_end])
            merged_trial = Chunk("", "", 1, 1, unit.kind, unit.symbol, unit.scope,
                                 unit.signature, path, language, prev_start + 1, last_end,
                                 merged_raw, [], "")
            # Merge a small tail only when the complete embedding text stays
            # within the configured chunk target, including metadata/signature.
            if self._count(self._embed_text(merged_trial)) <= self.max_tokens:
                spans[-2:] = [(prev_start, last_end)]
        return spans

    @staticmethod
    def _symbol_index(root: Any, source: bytes, chunks: list[Chunk]) -> list[SymbolDefinition]:
        """Index declarations by CST structure without per-language analysis branches."""
        results: list[SymbolDefinition] = []
        stack: list[tuple[Any, str | None, bool]] = [(root, None, False)]
        seen: set[tuple[str, int, str | None]] = set()
        while stack:
            node, scope, inside_function = stack.pop()
            text = _text(source, node)
            kind = _classify(node, text)
            declaration = node
            if "decorat" in node.type.casefold() or "annotation_wrapper" in node.type.casefold():
                declaration = next((child for child in node.named_children
                                    if child.type in _FUNCTIONS | _CLASSES), node)
                kind = _classify(declaration, _text(source, declaration))
            symbol = _symbol(declaration, source)
            line = declaration.start_point.row + 1
            indexable = kind in {ChunkType.FUNCTION, ChunkType.CLASS} or (
                kind == ChunkType.TYPES_CONST and not inside_function)
            if symbol and indexable:
                key = (symbol, line, scope)
                if key not in seen:
                    matching = [chunk for chunk in chunks
                                if chunk.file_path and chunk.start_line <= line <= chunk.end_line]
                    if matching:
                        chosen = next((chunk for chunk in matching if chunk.symbol_name == symbol), matching[0])
                        results.append(SymbolDefinition(symbol, chosen.file_path, line,
                                                        chosen.chunk_id, chosen.parent_chunk_id,
                                                        chosen.chunk_type, scope))
                        seen.add(key)
            child_scope = symbol if kind == ChunkType.CLASS and symbol else scope
            child_inside_function = inside_function or kind == ChunkType.FUNCTION
            for child in reversed(list(node.named_children)):
                stack.append((child, child_scope, child_inside_function))
        return results

    @staticmethod
    def _fallback(path: str, text: str, language: str) -> list[Chunk]:
        lines = text.splitlines(keepends=True)
        if not lines:
            return []
        spans: list[tuple[int, int]] = []
        start = 0
        for i in range(1, len(lines)):
            if not lines[i].strip() and lines[i - 1].strip():
                spans.append((start, i))
                start = i + 1
        if start < len(lines):
            spans.append((start, len(lines)))
        result = []
        for idx, (start, end) in enumerate(spans):
            raw = "".join(lines[start:end])
            stripped = raw.lstrip()
            if re.match(r"(?:#!|#\s*pragma|package\s+|namespace\s+)", stripped):
                kind = ChunkType.HEADER
            elif re.match(r"(?:from\s+\S+\s+import\s+|import\s+|#include\s*|using\s+|require\s*\()", stripped):
                kind = ChunkType.IMPORTS
            elif re.match(r"(?:export\s*\{|module\.exports|__all__\s*=)", stripped):
                kind = ChunkType.EXPORT
            elif re.match(r"(?:class|struct|interface|enum)\s+", stripped):
                kind = ChunkType.CLASS
            elif re.match(r"(?:async\s+)?(?:def|function|fn|func)\s+", stripped):
                kind = ChunkType.FUNCTION
            elif re.match(r"(?:type|typedef|#define)\s+|[A-Z][A-Z0-9_]*\s*=", stripped):
                kind = ChunkType.TYPES_CONST
            else:
                kind = ChunkType.LINE
            cid = f"{path}::{start + 1}-{end}"
            result.append(Chunk(cid, cid, 1, 1, kind, None, None, None, path,
                                language, start + 1, end, raw, _tokens(raw), _hash(raw)))
        return result


def embedding_text(chunk: Chunk) -> str:
    return TreeSitterChunker._embed_text(chunk)


def is_retrieval_candidate(chunk: Chunk) -> bool:
    return chunk.chunk_type in _LOGIC
