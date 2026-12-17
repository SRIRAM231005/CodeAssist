from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from .context_models import StaticFinding


@dataclass(slots=True)
class BasicBlock:
    block_id: int
    kind: str
    start_line: int
    end_line: int
    node: Any = None
    text: str = ""
    definitions: dict[str, int] = field(default_factory=dict)
    successors: set[int] = field(default_factory=set)
    predecessors: set[int] = field(default_factory=set)


@dataclass(slots=True)
class ControlBranch:
    condition_block: int
    true_gate: int
    false_gate: int
    category: str
    safe_when_true: bool


@dataclass(slots=True)
class ControlFlowGraph:
    blocks: dict[int, BasicBlock]
    edges: list[tuple[int, int, str]]
    entry: int
    exit: int
    branches: list[ControlBranch]


@dataclass(slots=True)
class ReachingUse:
    symbol: str
    line: int
    definitions: tuple[int, ...]
    may_be_undefined: bool


@dataclass(slots=True)
class FunctionAnalysis:
    name: str
    start_line: int
    end_line: int
    graph: ControlFlowGraph
    dominators: dict[int, set[int]]
    postdominators: dict[int, set[int]]
    uses: list[ReachingUse]
    findings: list[StaticFinding]


@dataclass(slots=True)
class _Context:
    break_to: int | None = None
    continue_to: int | None = None
    return_to: int | None = None
    exception_targets: tuple[int, ...] = ()


_CONTAINER_WORDS = ("block", "body", "statement_list", "declaration_list",
                    "program", "source_file", "translation_unit", "suite", "clause", "alternative")
_IDENTIFIER_WORDS = ("identifier", "variable_name", "simple_name", "name")
_FUNCTION_WORDS = ("function", "method", "constructor", "procedure", "lambda")
_ASSIGNMENT_WORDS = ("assignment", "declarator", "binding", "declaration")
_PARAM_WORDS = ("parameter", "argument_declaration")


def _kind(node: Any) -> str:
    return str(getattr(node, "type", "")).casefold()


def _children(node: Any) -> list[Any]:
    return list(getattr(node, "named_children", ()) or ())


def _field(node: Any, names: Iterable[str]) -> Any | None:
    getter = getattr(node, "child_by_field_name", None)
    if getter is None:
        return None
    for name in names:
        try:
            value = getter(name)
        except Exception:
            value = None
        if value is not None:
            return value
    return None


def _line(node: Any, end: bool = False) -> int:
    point = getattr(node, "end_point" if end else "start_point", None)
    if point is None:
        return 1
    row = int(getattr(point, "row", 0))
    column = int(getattr(point, "column", 0))
    if not end:
        return row + 1
    return row + (1 if column else 0)


def _node_text(node: Any, source: bytes) -> str:
    value = getattr(node, "text", None)
    if value is not None:
        return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)
    start, end = getattr(node, "start_byte", 0), getattr(node, "end_byte", 0)
    return source[start:end].decode("utf-8", errors="replace")


def _is_container(node: Any) -> bool:
    kind = _kind(node)
    return any(word in kind for word in _CONTAINER_WORDS)


def _sequence(node: Any) -> list[Any]:
    result: list[Any] = []
    for child in _children(node):
        if _is_container(child) and not _is_control(child):
            result.extend(_sequence(child))
        else:
            result.append(child)
    return result


def _is_function(node: Any) -> bool:
    # Match declaration/expression nodes, not helper nodes such as
    # `function_body` or `function_type`.
    kind = _kind(node)
    if "body" in kind or "type" in kind or "parameter" in kind:
        return False
    return (kind == "function" or
            (any(word in kind for word in _FUNCTION_WORDS) and
             kind.endswith(("_definition", "_declaration", "_item", "_expression",
                            "_literal", "_statement", "_function"))))


def _is_control(node: Any) -> bool:
    kind = _kind(node)
    return any(word in kind for word in (
        "if_statement", "if_expression", "elif_clause", "conditional_expression",
        "while_statement", "for_statement", "for_in_statement", "for_expression",
        "loop_statement", "loop_expression", "try_statement", "try_expression",
        "switch_statement", "match_statement", "with_statement",
    ))


def _body(node: Any) -> Any | None:
    body = _field(node, ("body", "consequence", "then", "block"))
    if body is not None:
        return body
    return next((child for child in _children(node) if _is_container(child)), None)


def _same_node(left: Any, right: Any) -> bool:
    return (left is right or
            (getattr(left, "start_byte", None) == getattr(right, "start_byte", None)
             and getattr(left, "end_byte", None) == getattr(right, "end_byte", None)))


def _alternatives(node: Any) -> list[Any]:
    getter = getattr(node, "children_by_field_name", None)
    if callable(getter):
        alts = list(getter("alternative") or ())
        if alts:
            return alts
    single = _field(node, ("alternative", "else", "else_clause", "orelse"))
    if single is not None:
        return [single]
    return [child for child in _children(node)
            if any(word in _kind(child) for word in ("else", "elif", "alternative"))]


def _branches(node: Any) -> tuple[list[Any], list[Any]]:
    yes: list[Any] = []
    no: list[Any] = []
    yes_body = _field(node, ("consequence", "then", "body"))
    alts = _alternatives(node)
    children = _children(node)
    if yes_body is not None:
        yes = _sequence(yes_body) if _is_container(yes_body) else [yes_body]
    if alts:
        for alt in alts:
            if "elif" in _kind(alt):
                no.append(alt)
            else:
                no.extend(_sequence(alt) if _is_container(alt) else [alt])
    if yes_body is None:
        condition = _condition(node)
        for child in children:
            if child is condition or any(_same_node(child, alt) for alt in alts):
                continue
            if _is_container(child) or any(word in _kind(child) for word in ("consequence", "then", "body")):
                yes.extend(_sequence(child) if _is_container(child) else [child])
    return yes, no


def _condition(node: Any) -> Any:
    value = _field(node, ("condition", "test", "predicate", "value"))
    if value is not None:
        return value
    children = _children(node)
    body = _body(node)
    return next((child for child in children if child is not body and not _is_container(child)), node)


def _identifier_nodes(node: Any) -> list[Any]:
    found: list[Any] = []
    stack = [node]
    while stack:
        current = stack.pop()
        kind = _kind(current)
        if any(word in kind for word in _IDENTIFIER_WORDS) and not _children(current):
            found.append(current)
        else:
            stack.extend(reversed(_children(current)))
    return found


def _definition_nodes(node: Any) -> list[Any]:
    found: list[Any] = []
    stack = [node]
    while stack:
        current = stack.pop()
        kind = _kind(current)
        if any(word in kind for word in _ASSIGNMENT_WORDS + _PARAM_WORDS):
            named = _field(current, ("left", "name", "target", "pattern", "declarator", "variable"))
            if named is not None:
                id_nodes = _identifier_nodes(named)
                if "augmented" in kind:
                    found.extend((item, False) for item in id_nodes)
                else:
                    found.extend(id_nodes)
            else:
                text = getattr(current, "text", b"")
                sample = text.decode("utf-8", errors="replace") if isinstance(text, bytes) else str(text)
                match = re.match(r"\s*(?:let|const|var|mut)?\s*([A-Za-z_$][\w$]*)\s*(?::=|:=|<-|=)", sample)
                if match:
                    found.append((match.group(1), _line(current)))
        elif "as_pattern_target" in kind:
            found.extend(_identifier_nodes(current))
        stack.extend(reversed(_children(current)))
    return found


def _node_key(node: Any) -> tuple[Any, ...]:
    start = getattr(node, "start_byte", None)
    end = getattr(node, "end_byte", None)
    if start is not None and end is not None:
        return (start, end, _kind(node))
    return (id(node),)


def _names_for_node(node: Any, source: bytes) -> tuple[dict[str, int], set[str]]:
    definitions: dict[str, int] = {}
    definition_keys: set[tuple[Any, ...]] = set()
    for item in _definition_nodes(node):
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            name, line = item
            definitions[name] = line
            continue
        exclude_as_use = True
        if isinstance(item, tuple):
            item, exclude_as_use = item
        text = _node_text(item, source).strip()
        if text:
            definitions[text] = _line(item)
            if exclude_as_use:
                definition_keys.add(_node_key(item))
    names = {
        _node_text(item, source).strip()
        for item in _identifier_nodes(node)
        if _node_key(item) not in definition_keys
    }
    names.discard("")
    return definitions, names


def _identifier_names(node: Any, source: bytes) -> set[str]:
    return {_node_text(item, source).strip() for item in _identifier_nodes(node)
            if _node_text(item, source).strip()}


class TreeSitterCFGBuilder:
    """Language-neutral CFG over Tree-sitter node structure and common fields."""

    def __init__(self, function: Any, source: bytes):
        self.function = function
        self.source = source
        self.blocks: dict[int, BasicBlock] = {}
        self.edges: list[tuple[int, int, str]] = []
        self.branches: list[ControlBranch] = []
        self.next_id = 0
        self.entry = self._new("entry", function, "").block_id
        self.exit = self._new("exit", function, "").block_id

    def _new(self, kind: str, node: Any, text: str) -> BasicBlock:
        block = BasicBlock(self.next_id, kind, _line(node), _line(node, True), node, text)
        self.blocks[block.block_id] = block
        self.next_id += 1
        return block

    def _edge(self, source: int, target: int, label: str = "next") -> None:
        if (source, target, label) in self.edges:
            return
        self.edges.append((source, target, label))
        self.blocks[source].successors.add(target)
        self.blocks[target].predecessors.add(source)

    def _connect(self, sources: Iterable[int], target: int, label: str = "next") -> None:
        for source in sources:
            self._edge(source, target, label)

    def _possible_exception(self, block: BasicBlock, context: _Context) -> None:
        if not re.search(r"[A-Za-z_$][\w$]*\s*\(|\[[^\]]+\]", block.text):
            return
        targets = context.exception_targets or (self.exit,)
        for target in targets:
            self._edge(block.block_id, target, "exception")

    def build(self) -> ControlFlowGraph:
        body = _body(self.function)
        if body is None:
            body = _field(self.function, ("value", "expression", "body"))
        if body is None:
            children = _children(self.function)
            body = children[-1] if children else None
        sequence = _sequence(body) if body is not None and _is_container(body) else ([body] if body is not None else [])
        exits = self._sequence_nodes(sequence, [self.entry], _Context())
        self._connect(exits, self.exit)
        return ControlFlowGraph(self.blocks, self.edges, self.entry, self.exit, self.branches)

    def _if_chain(self, node: Any, trailing: list[Any], incoming: list[int], context: _Context) -> list[int]:
        cond_node = _condition(node)
        condition = self._new("condition", cond_node, _node_text(cond_node, self.source))
        self._connect(incoming, condition.block_id)
        self._possible_exception(condition, context)
        yes_gate = self._new("branch_gate", node, "")
        no_gate = self._new("branch_gate", node, "")
        self._edge(condition.block_id, yes_gate.block_id, "true")
        self._edge(condition.block_id, no_gate.block_id, "false")
        category, safe_true = _guard_kind(condition.text)
        if category:
            self.branches.append(ControlBranch(condition.block_id, yes_gate.block_id,
                                               no_gate.block_id, category, safe_true))
        yes_nodes, no_nodes = _branches(node)
        yes_exits = self._sequence_nodes(yes_nodes, [yes_gate.block_id], context)
        all_no = no_nodes + trailing
        if all_no and "elif" in _kind(all_no[0]):
            no_exits = self._if_chain(all_no[0], all_no[1:], [no_gate.block_id], context)
        elif all_no:
            no_exits = self._sequence_nodes(all_no, [no_gate.block_id], context)
        else:
            no_exits = [no_gate.block_id]
        return yes_exits + no_exits

    def _sequence_nodes(self, nodes: list[Any], incoming: list[int], context: _Context) -> list[int]:
        active = list(incoming)
        for node in nodes:
            if not active:
                break
            kind = _kind(node)
            text = _node_text(node, self.source)
            if _is_control(node) and ("if" in kind or "elif" in kind):
                active = self._if_chain(node, [], active, context)
            elif _is_control(node) and any(word in kind for word in ("for", "while", "loop")):
                clause = next((c for c in _children(node)
                               if any(w in _kind(c) for w in ("for_clause", "range_clause"))), node)
                initializer = _field(clause, ("initializer", "init"))
                if initializer is not None:
                    init_block = self._new("statement", initializer, _node_text(initializer, self.source))
                    self._connect(active, init_block.block_id)
                    self._possible_exception(init_block, context)
                    active = [init_block.block_id]
                target_node = _field(clause, ("left", "target", "pattern", "variable", "name"))
                body = _body(node)
                cond_node = _field(clause, ("condition", "test", "predicate"))
                if cond_node is None:
                    cond_node = _field(clause, ("right", "value", "iterable", "collection"))
                if cond_node is None:
                    cond_node = next((c for c in _children(clause)
                                      if c is not body and c is not target_node and c is not initializer
                                      and not _is_container(c)), node)
                condition = self._new("loop_condition", cond_node, _node_text(cond_node, self.source))
                self._connect(active, condition.block_id)
                self._possible_exception(condition, context)
                body_gate = self._new("loop_body", node, "")
                after = self._new("loop_exit", node, "")
                if target_node is not None:
                    for variable in _identifier_names(target_node, self.source):
                        body_gate.definitions[variable] = _line(target_node)
                self._edge(condition.block_id, body_gate.block_id, "loop")
                self._edge(condition.block_id, after.block_id, "exit")
                body_nodes = _sequence(body) if body is not None else []
                update_node = _field(clause, ("update", "increment"))
                loop_context = _Context(break_to=after.block_id,
                                        continue_to=condition.block_id,
                                        return_to=context.return_to,
                                        exception_targets=context.exception_targets)
                body_exits = self._sequence_nodes(body_nodes, [body_gate.block_id], loop_context)
                if update_node is not None and body_exits:
                    upd_block = self._new("statement", update_node, _node_text(update_node, self.source))
                    self._connect(body_exits, upd_block.block_id)
                    self._possible_exception(upd_block, loop_context)
                    body_exits = [upd_block.block_id]
                self._connect(body_exits, condition.block_id, "back")
                active = [after.block_id]
            elif _is_control(node) and any(word in kind for word in ("switch", "match")):
                condition = self._new("condition", _condition(node), _node_text(_condition(node), self.source))
                self._connect(active, condition.block_id)
                self._possible_exception(condition, context)
                body = _body(node)
                case_nodes = [child for child in _walk(body) if any(word in _kind(child) for word in ("case", "arm"))] if body is not None else []
                after = self._new("branch_join", node, "")
                branch_exits = []
                has_default = any("default" in _kind(case) for case in case_nodes)
                for case in case_nodes:
                    gate = self._new("branch_gate", case, "")
                    self._edge(condition.block_id, gate.block_id, "case")
                    branch_exits.extend(self._sequence_nodes(_sequence(case), [gate.block_id], context))
                if not has_default:
                    self._edge(condition.block_id, after.block_id, "no_case")
                self._connect(branch_exits, after.block_id)
                active = [after.block_id]
            elif _is_control(node) and "try" in kind:
                gate = self._new("try", node, "")
                self._connect(active, gate.block_id)
                children = _children(node)
                body = _body(node)
                body_nodes = _sequence(body) if body is not None else []
                handler_nodes = [child for child in children
                                 if any(word in _kind(child) for word in ("catch", "except", "handler"))]
                final_node = _field(node, ("finally", "finalizer"))
                final_nodes = [child for child in children if "finally" in _kind(child)]
                if final_node is not None and not any(_same_node(final_node, item) for item in final_nodes):
                    final_nodes.append(final_node)
                final_gate = self._new("finally_gate", final_nodes[0], "") if final_nodes else None
                handler_gates = [self._new("except_gate", handler, "") for handler in handler_nodes]
                for hgate in handler_gates:
                    self._edge(gate.block_id, hgate.block_id, "exception")
                if final_gate is not None:
                    self._edge(gate.block_id, final_gate.block_id, "exception")
                targets = tuple(h.block_id for h in handler_gates)
                if final_gate is not None:
                    targets += (final_gate.block_id,)
                elif not targets:
                    targets = context.exception_targets or (self.exit,)
                try_context = _Context(
                    break_to=final_gate.block_id if final_gate is not None and context.break_to is not None else context.break_to,
                    continue_to=final_gate.block_id if final_gate is not None and context.continue_to is not None else context.continue_to,
                    return_to=final_gate.block_id if final_gate is not None else context.return_to,
                    exception_targets=targets,
                )
                body_exits = self._sequence_nodes(body_nodes, [gate.block_id], try_context)
                handler_exits: list[int] = []
                handler_context = _Context(
                    break_to=final_gate.block_id if final_gate is not None and context.break_to is not None else context.break_to,
                    continue_to=final_gate.block_id if final_gate is not None and context.continue_to is not None else context.continue_to,
                    return_to=final_gate.block_id if final_gate is not None else context.return_to,
                    exception_targets=((final_gate.block_id,) if final_gate is not None
                                       else context.exception_targets or (self.exit,)),
                )
                for handler, hgate in zip(handler_nodes, handler_gates):
                    param = _field(handler, ("parameter",))
                    if param is not None:
                        for variable in _identifier_names(param, self.source):
                            hgate.definitions[variable] = _line(param)
                    handler_exits.extend(self._sequence_nodes(_sequence(handler), [hgate.block_id], handler_context))
                normal_exits = body_exits + handler_exits
                if final_gate is not None:
                    self._connect(normal_exits, final_gate.block_id)
                    final_exits = self._sequence_nodes(_sequence(final_nodes[0]), [final_gate.block_id], context)
                    # The shared finally body resumes normal flow and conservatively
                    # models pending return/break/continue/exception completions.
                    continuation = self._new("try_continuation", node, "")
                    self._connect(final_exits, continuation.block_id)
                    self._connect(final_exits, context.return_to or self.exit, "return")
                    if context.break_to is not None:
                        self._connect(final_exits, context.break_to, "break")
                    if context.continue_to is not None:
                        self._connect(final_exits, context.continue_to, "continue")
                    for target in context.exception_targets:
                        self._connect(final_exits, target, "exception")
                    active = [continuation.block_id]
                else:
                    active = normal_exits
            elif _is_control(node) and "with_statement" in kind:
                body = _body(node)
                for child in _children(node):
                    if body is not None and _same_node(child, body):
                        continue
                    wblock = self._new("statement", child, _node_text(child, self.source))
                    self._connect(active, wblock.block_id)
                    self._possible_exception(wblock, context)
                    active = [wblock.block_id]
                if body is not None:
                    active = self._sequence_nodes(_sequence(body), active, context)
            elif "break" in kind:
                block = self._new("break", node, text)
                self._connect(active, block.block_id)
                if context.break_to is not None:
                    self._edge(block.block_id, context.break_to, "break")
                active = []
            elif "continue" in kind:
                block = self._new("continue", node, text)
                self._connect(active, block.block_id)
                if context.continue_to is not None:
                    self._edge(block.block_id, context.continue_to, "continue")
                active = []
            elif any(word in kind for word in ("return", "throw", "raise")):
                block = self._new("terminal", node, text)
                self._connect(active, block.block_id)
                self._possible_exception(block, context)
                if any(word in kind for word in ("throw", "raise")):
                    for target in context.exception_targets or (self.exit,):
                        self._edge(block.block_id, target, "exception")
                else:
                    self._edge(block.block_id, context.return_to or self.exit, "return")
                active = []
            else:
                block = self._new("statement", node, text)
                self._connect(active, block.block_id)
                self._possible_exception(block, context)
                active = [block.block_id]
        return active


def _guard_kind(text: str) -> tuple[str | None, bool]:
    folded = text.casefold().strip()
    words = set(re.findall(r"[a-z_$][\w$]*", folded))
    auth_words = {"authenticated", "authorized", "permission", "has_permission", "check_permission", "can_write", "is_admin", "is_authenticated", "is_authorized"}
    inverted = bool(re.match(r"^(?:!|not\b)", folded) or re.search(r"(?:==|===|is)\s*(?:false|0)\b", folded))
    if words & auth_words:
        return "authorization", not inverted
    if re.search(r"(?:!=|!==|is\s+not)\s*(?:null|nil|none)\b", folded):
        return "null", True
    if re.search(r"(?:==|===|is)\s*(?:null|nil|none)\b", folded):
        return "null", False
    if (re.search(r"\b\w+\s*<\s*(?:len\s*\(|\w*(?:length|size)\b)", folded)
            or re.search(r"(?:len\s*\([^)]*\)|\w*(?:length|size))\s*>\s*\w+", folded)):
        return "bounds", True
    return None, False


def _reachable(graph: ControlFlowGraph, start: int, blocked: set[int] | None = None) -> set[int]:
    blocked = blocked or set()
    seen: set[int] = set()
    stack = [start] if start not in blocked else []
    while stack:
        current = stack.pop()
        if current in seen or current in blocked:
            continue
        seen.add(current)
        stack.extend(graph.blocks[current].successors - seen - blocked)
    return seen


def _dominators(graph: ControlFlowGraph) -> dict[int, set[int]]:
    reachable = _reachable(graph, graph.entry)
    dom = {n: ({n} if n == graph.entry else set(reachable)) for n in reachable}
    changed = True
    while changed:
        changed = False
        for node in reachable - {graph.entry}:
            preds = graph.blocks[node].predecessors & reachable
            shared = set.intersection(*(dom[p] for p in preds)) if preds else set()
            updated = shared | {node}
            if updated != dom[node]:
                dom[node] = updated
                changed = True
    return dom


def _reachable_reverse(graph: ControlFlowGraph, start: int) -> set[int]:
    seen: set[int] = set()
    stack = [start]
    while stack:
        current = stack.pop()
        if current not in seen:
            seen.add(current)
            stack.extend(graph.blocks[current].predecessors - seen)
    return seen


def _postdominators(graph: ControlFlowGraph) -> dict[int, set[int]]:
    reachable = _reachable_reverse(graph, graph.exit)
    post = {n: ({n} if n == graph.exit else set(reachable)) for n in reachable}
    changed = True
    while changed:
        changed = False
        for node in reachable - {graph.exit}:
            succ = graph.blocks[node].successors & reachable
            shared = set.intersection(*(post[s] for s in succ)) if succ else set()
            updated = shared | {node}
            if updated != post[node]:
                post[node] = updated
                changed = True
    return post


def _reaching_definitions(graph: ControlFlowGraph, variables: set[str]):
    undefined = {name: (frozenset(), True) for name in variables}
    in_state = {node: dict(undefined) for node in graph.blocks}
    out_state = {node: dict(undefined) for node in graph.blocks}
    changed = True
    while changed:
        changed = False
        for node_id, block in graph.blocks.items():
            preds = block.predecessors
            incoming = {}
            for variable in variables:
                definitions: set[tuple[int, int]] = set()
                may_undefined = not preds
                for pred in preds:
                    reaching, undefined_path = out_state[pred].get(variable, (frozenset(), True))
                    definitions.update(reaching)
                    may_undefined |= undefined_path
                incoming[variable] = (frozenset(definitions), may_undefined)
            outgoing = dict(incoming)
            for variable, line in block.definitions.items():
                if variable in variables:
                    outgoing[variable] = (frozenset({(line, node_id)}), False)
            if incoming != in_state[node_id] or outgoing != out_state[node_id]:
                in_state[node_id], out_state[node_id] = incoming, outgoing
                changed = True
    return in_state


def _sensitive(text: str) -> list[tuple[str, int, str]]:
    result = []
    for match in re.finditer(r"\b([A-Za-z_$][\w$]*)\s*\(", text):
        name = match.group(1).casefold()
        if name in {"write", "execute", "executemany", "insert", "update", "delete", "save", "commit"}:
            result.append(("write", text.count("\n", 0, match.start()) + 1, name))
    if re.search(r"\[[^\]]+\]", text):
        result.append(("bounds", 1, "index_access"))
    if re.search(r"(?:->|\*\s*[A-Za-z_$])", text):
        result.append(("null", 1, "pointer_access"))
    return result


def _resource_effects(blocks: dict[int, BasicBlock]):
    acquired: list[tuple[int, str, int]] = []
    cleaned: dict[str, set[int]] = {}
    acquire_words = {"open", "acquire", "lock", "malloc"}
    cleanup_words = {"close", "release", "unlock", "free", "dispose", "disconnect"}
    for block_id, block in blocks.items():
        calls = list(re.finditer(r"([A-Za-z_$][\w$]*)\s*\(", block.text))
        lhs = re.match(r"\s*([A-Za-z_$][\w$]*)\s*(?::[^=]+)?\s*(?:=|:=)", block.text)
        receiver = re.search(r"\b([A-Za-z_$][\w$]*)\s*\.\s*(?:acquire|lock|close|release|unlock|free|dispose|disconnect)\s*\(", block.text)
        for call in calls:
            name = call.group(1).casefold()
            if name in acquire_words:
                resource = (lhs.group(1) if lhs else
                            receiver.group(1) if receiver and name in {"acquire", "lock"} else None)
                if resource:
                    acquired.append((block_id, resource, block.start_line))
            elif name in cleanup_words:
                resource = receiver.group(1) if receiver else None
                if resource is None:
                    call_args = re.search(r"\b" + re.escape(name) + r"\s*\(\s*([A-Za-z_$][\w$]*)", block.text)
                    resource = call_args.group(1) if call_args else None
                if resource:
                    cleaned.setdefault(resource, set()).add(block_id)
    return acquired, cleaned


def _analyze_function(function: Any, source: bytes, file_path: str) -> FunctionAnalysis:
    graph = TreeSitterCFGBuilder(function, source).build()
    dominators = _dominators(graph)
    postdominators = _postdominators(graph)
    parameters = _field(function, ("parameters", "parameter_list", "arguments"))
    parameter_defs = _definition_nodes(parameters) if parameters is not None else []
    local_names: set[str] = set()
    syntax_blocks = {"condition", "loop_condition", "statement", "terminal"}
    for block in graph.blocks.values():
        names = {}
        if block.kind in syntax_blocks and block.node is not None:
            names, _ = _names_for_node(block.node, source)
        block.definitions.update(names)
        local_names.update(block.definitions)
    for item in parameter_defs:
        if isinstance(item, tuple):
            name, line = item
        else:
            name, line = _node_text(item, source).strip(), _line(item)
        if name:
            local_names.add(name)
            graph.blocks[graph.entry].definitions[name] = line
    in_state = _reaching_definitions(graph, local_names)
    uses: list[ReachingUse] = []
    findings: list[StaticFinding] = []
    reachable = _reachable(graph, graph.entry)
    for block_id, block in graph.blocks.items():
        if block_id not in reachable or block.kind not in syntax_blocks or block.node is None:
            continue
        _, used_names = _names_for_node(block.node, source)
        used = used_names & local_names
        for symbol in used:
            reaching, may_undefined = in_state[block_id].get(symbol, (frozenset(), True))
            lines = tuple(sorted({line for line, _ in reaching}))
            uses.append(ReachingUse(symbol, block.start_line, lines, may_undefined))
            if may_undefined:
                findings.append(StaticFinding(
                    "possible_uninitialized_read", f"Possible uninitialized read of {symbol}",
                    file_path, block.start_line,
                    {"symbol": symbol, "reaching_definition_lines": list(lines),
                     "undefined_incoming_path": True},
                ))
    for branch in graph.branches:
        safe = branch.true_gate if branch.safe_when_true else branch.false_gate
        unsafe = branch.false_gate if branch.safe_when_true else branch.true_gate
        unsafe_reachable = _reachable(graph, unsafe)
        bypass = _reachable(graph, graph.entry, {branch.condition_block})
        cond_node = graph.blocks[branch.condition_block].node
        cond_names = _identifier_names(cond_node, source) if cond_node is not None else set()
        for block_id, block in graph.blocks.items():
            if safe in dominators.get(block_id, set()):
                continue
            if block_id not in unsafe_reachable and block_id not in bypass:
                continue
            sink_names = _identifier_names(block.node, source) if block.node is not None else set()
            for sink_type, _, operation in _sensitive(block.text):
                if branch.category == "authorization" and sink_type == "write":
                    matched = True
                elif branch.category in {"null", "bounds"} and sink_type in {"bounds", "null"}:
                    matched = (branch.category == sink_type) or bool(cond_names & sink_names)
                else:
                    matched = False
                if matched:
                    findings.append(StaticFinding(
                        "guard_bypass", f"Sensitive {operation} may execute outside the recognized {branch.category} guard",
                        file_path, block.start_line,
                        {"guard_line": graph.blocks[branch.condition_block].start_line,
                         "safe_branch": "true" if branch.safe_when_true else "false",
                         "unsafe_path_reaches_sink": block_id in unsafe_reachable,
                         "guard_bypass_path_reaches_sink": block_id in bypass,
                         "sink_block": block_id},
                    ))
    acquired, cleanup = _resource_effects(graph.blocks)
    for acquire_id, resource, line in acquired:
        cleanup_blocks = cleanup.get(resource, set())
        exits_without_cleanup: set[int] = set()
        normal_successors = {dst for src, dst, label in graph.edges
                             if src == acquire_id and label != "exception"}
        for successor in normal_successors:
            exits_without_cleanup |= _reachable(graph, successor, cleanup_blocks)
        if graph.exit in exits_without_cleanup:
            findings.append(StaticFinding(
                "possible_resource_cleanup_omission",
                f"Resource {resource} may reach function exit without recognized cleanup",
                file_path, line,
                {"resource": resource,
                 "cleanup_lines": sorted(graph.blocks[node].start_line for node in cleanup_blocks),
                 "exit_postdominated_by_cleanup": any(node in postdominators.get(acquire_id, set())
                                                       for node in cleanup_blocks)},
            ))
    name_node = _field(function, ("name",))
    function_name = _node_text(name_node, source).strip() if name_node is not None else "function"
    return FunctionAnalysis(function_name or "function",
                            _line(function), _line(function, True), graph,
                            dominators, postdominators, uses, _dedupe(findings))


def _dedupe(findings: list[StaticFinding]) -> list[StaticFinding]:
    unique = {}
    for finding in findings:
        unique[(finding.code, finding.line, finding.message)] = finding
    return list(unique.values())


def identifier_references(source_text: str, language: str,
                         spans: list[tuple[int, int]]) -> set[str]:
    """Return identifier leaves from selected spans using only CST structure."""
    from ..chunking.treesitter_chunker import TreeSitterChunker
    tree = TreeSitterChunker.parse_source(source_text, language)
    root = tree.root_node
    source = source_text.encode("utf-8")
    result: set[str] = set()
    for node in _walk(root):
        if not any(start <= _line(node) <= end for start, end in spans):
            continue
        kind = _kind(node)
        if not any(word in kind for word in _IDENTIFIER_WORDS) or _children(node):
            continue
        name = _node_text(node, source).strip()
        if name:
            result.add(name)
    return result


def analyze_source(source_text: str, file_path: str, language: str,
                   selected_spans: list[tuple[int, int]]) -> tuple[list[FunctionAnalysis], list[StaticFinding], str | None]:
    try:
        from ..chunking.treesitter_chunker import TreeSitterChunker
        source = source_text.encode("utf-8")
        tree = TreeSitterChunker.parse_source(source_text, language)
        root = tree.root_node
    except Exception as exc:
        return [], [], f"Tree-sitter analysis unavailable ({type(exc).__name__}); kept retrieval context without static claims."
    if getattr(root, "has_error", False):
        return [], [], "Tree-sitter reported syntax errors; static checks were skipped and retrieval context was retained."
    return analyze_tree(root, source, file_path, selected_spans)


def analyze_tree(root: Any, source: bytes, file_path: str,
                 selected_spans: list[tuple[int, int]]) -> tuple[list[FunctionAnalysis], list[StaticFinding], str | None]:
    functions: list[Any] = []
    stack = list(reversed(_children(root)))
    while stack:
        node = stack.pop()
        if _is_function(node):
            functions.append(node)
        stack.extend(reversed(_children(node)))
    analyses: list[FunctionAnalysis] = []
    findings: list[StaticFinding] = []
    warnings: list[str] = []
    for function in functions:
        start, end = _line(function), _line(function, True)
        if not any(start <= selected_end and end >= selected_start
                   for selected_start, selected_end in selected_spans):
            continue
        try:
            analysis = _analyze_function(function, source, file_path)
        except Exception as exc:
            warnings.append(f"A relevant function could not be analyzed ({type(exc).__name__}); its code remains in context.")
            continue
        analyses.append(analysis)
        findings.extend(item for item in analysis.findings
                        if any(begin <= item.line <= finish for begin, finish in selected_spans))
    if selected_spans and not analyses and not warnings:
        warnings.append("No supported Tree-sitter function structure overlapped the retrieved spans; static checks were skipped.")
    return analyses, _dedupe(findings), "; ".join(warnings) or None


def _walk(node: Any) -> Iterable[Any]:
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(_children(current)))
