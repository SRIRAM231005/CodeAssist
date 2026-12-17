from __future__ import annotations

import re
import unittest

from codeassist_retrieval import (
    ActionValidationError,
    AnalysisOrchestrator,
    CandidateRecord,
    Change1Pipeline,
    ChunkCacheEntry,
    DependencyCandidate,
    DependencyType,
    HybridRetriever,
    InMemoryChunkStore,
    InMemoryDependencyFileProvider,
    LocalFileResult,
    NodeDirection,
    TreeSitterChunker,
    change4_action_schema,
    compute_content_hash,
    compute_max_total_turns,
    validate_change4_action,
)


class FakeTokenizer:
    available = True

    def count(self, text: str) -> int:
        return len(text.split())


def response_envelope(action: dict, prompt: str = "") -> dict:
    if set(action) == {"action", "step_summary", "payload"}:
        return action
    action = dict(action)
    name = action.get("action")
    leads = re.findall(r"^- (L\d+) \[", prompt, re.MULTILINE)
    chunks = re.findall(r"\[chunk_id=([^\]]+)\]\n\[([^:\]]+):(\d+)-(\d+)", prompt)
    recall_section = re.search(r"### Recallable Chunk IDs\n(.*?)(?:\n### |\Z)", prompt, re.DOTALL)
    recall_ids = re.findall(r"^- ([^\s]+)$", recall_section.group(1), re.MULTILINE) if recall_section else []
    if name == "FETCH_DEPENDENCY":
        wanted, symbol = action.get("file_path"), action.get("symbol")
        for match in re.finditer(r"^- (dep_[^:]+): ([^(]+) \(([^;]+);", prompt, re.MULTILINE):
            if ((not wanted or match.group(3).split(":", 1)[0].replace("\\", "/") == wanted.replace("\\", "/"))
                    and (not symbol or match.group(2).strip() == symbol)):
                action["candidate_id"] = match.group(1)
                break
        for field in ("symbol", "file_path", "line"):
            action.pop(field, None)
        action.setdefault("lead_ids", leads[:1])
    elif name == "RECALL_CACHE":
        action["chunk_ids"] = recall_ids[:1] or action.get("chunk_ids", action.get("target_ids", []))
        action.pop("target_ids", None)
        action.setdefault("lead_ids", leads[:1])
    elif name in {"REPORT_BUG", "REPORT_NO_BUG"}:
        path, line = action.get("file_path"), action.get("line")
        evidence = next((item for item in chunks if path and item[1].replace("\\", "/") == path.replace("\\", "/")
                         and (line is None or int(item[2]) <= line <= int(item[3]))), None)
        if evidence is None and chunks:
            evidence = chunks[0]
        if "evidence_refs" not in action:
            action["evidence_refs"] = ([{
                "source_type": "chunk", "chunk_id": evidence[0], "file_path": evidence[1],
                "start_line": int(evidence[2]), "end_line": int(evidence[3]),
            }] if evidence else [])
        action.setdefault("resolved_lead_ids", leads)
        if name == "REPORT_NO_BUG":
            action.setdefault("scope_examined", "the supplied implementation and retrieved code")
    elif name == "ANALYSIS_INCOMPLETE":
        action.setdefault("open_lead_ids", leads)
        action.setdefault("attempted_actions", [])
        action.setdefault("reason", "A necessary evidence path is unavailable.")
        action.setdefault("limit_reached", "none")
    return {
        "action": action.get("action"),
        "step_summary": action.get("step_summary", ""),
        "payload": {key: value for key, value in action.items() if key not in {"action", "step_summary"}},
    }


class _InterruptingFileProvider:
    """Signals LangGraph interrupt() on first call by returning None."""

    def get_file(self, analysis_id: str, file_path: str, reason: str):
        return None


class Change4CoreTests(unittest.TestCase):
    def test_in_memory_chunk_store_eviction_and_snapshot_check(self) -> None:
        chunker = TreeSitterChunker(tokenizer=FakeTokenizer())
        source = "def f():\n    return 1\n"
        res = chunker.chunk("src/a.py", source)
        h = compute_content_hash(source)
        store = InMemoryChunkStore()
        store.put_chunks(
            "ws1",
            "sess1",
            "src/a.py",
            h,
            [ChunkCacheEntry(c, h) for c in res.chunks],
        )
        cid = res.chunks[0].chunk_id
        self.assertEqual(store.has_chunks("ws1", "sess1", [cid], {"src/a.py": h}), {cid})
        # Mismatched snapshot hash rejects stale entry
        self.assertEqual(store.has_chunks("ws1", "sess1", [cid], {"src/a.py": "other-hash"}), set())
        # Evict removes file entries
        removed = store.evict_file("ws1", "sess1", "src/a.py")
        self.assertEqual(removed, len(res.chunks))
        self.assertEqual(store.get_file_chunks("ws1", "sess1", "src/a.py", h), [])

    def test_limits_schema_and_validation_rules(self) -> None:
        self.assertEqual(compute_max_total_turns(0), 1)
        self.assertEqual(compute_max_total_turns(3), 7)
        self.assertEqual(compute_max_total_turns(10), 14)

        schema_d0 = change4_action_schema(allow_fetch=False, allow_recall=False)
        actions_d0 = set(schema_d0["properties"]["action"]["enum"])
        self.assertEqual(actions_d0, {"REPORT_BUG", "REPORT_NO_BUG", "ANALYSIS_INCOMPLETE"})
        self.assertEqual(schema_d0["type"], "object")
        self.assertFalse(schema_d0["additionalProperties"])
        self.assertEqual(set(schema_d0["properties"]), {"action", "step_summary", "payload"})
        self.assertTrue(schema_d0["properties"]["payload"]["additionalProperties"])
        self.assertNotIn("oneOf", schema_d0)

        rec = CandidateRecord(
            DependencyCandidate("helper", "src/a.py", 10, DependencyType.SAME_FILE, "local", True),
            introduced_by_node_id="step_0",
            introduced_depth=0,
        )
        # Rejects graph node IDs in RECALL_CACHE
        with self.assertRaises(ActionValidationError):
            validate_change4_action(
                {"action": "RECALL_CACHE", "target_ids": ["step_0"], "reason": "r", "step_summary": "s"},
                [rec],
                visited_dependencies=(),
                recallable_chunk_ids=["src/a.py::1-5"],
                active_chunk_ids=["src/a.py::10-20"],
                existing_cached_ids=["src/a.py::1-5"],
                graph_node_ids=["step_0"],
            )
        # Rejects already-visited dependency
        with self.assertRaises(ActionValidationError):
            validate_change4_action(
                {"action": "FETCH_DEPENDENCY", "symbol": "helper", "file_path": "src/a.py", "line": 10, "reason": "r", "step_summary": "s"},
                [rec],
                visited_dependencies={("src/a.py", "helper", 10)},
                recallable_chunk_ids=[],
                active_chunk_ids=[],
                existing_cached_ids=[],
            )

    def test_langgraph_fetch_recall_branch_provenance_and_retry(self) -> None:
        tax_src = (
            "from .rules import calculate_tax\n\n"
            "def process_order(order, region):\n"
            "    if region == 'EU':\n"
            "        return calculate_tax(order)\n"
            "    return order\n"
        )
        rules_src = (
            "def calculate_tax(order):\n"
            "    if not order:\n"
            "        return 0\n"
            "    return order * 0.2\n"
        )
        store = InMemoryChunkStore()
        provider = InMemoryDependencyFileProvider({"src/billing/rules.py": rules_src})
        events = []

        responses = [
            # Turn 0: invalid action -> triggers validation_retry
            {"action": "FETCH_DEPENDENCY", "symbol": "nonexistent", "file_path": "src/x.py", "line": 1, "reason": "bad", "step_summary": "bad"},
            # Retry succeeds: fetch relative cross-file dependency
            {
                "action": "FETCH_DEPENDENCY",
                "symbol": "calculate_tax",
                "file_path": "src/billing/rules.py",
                "line": None,
                "reason": "Inspect calculate_tax implementation",
                "step_summary": "Checked process_order; need calculate_tax.",
            },
            # Turn 1: recall step_0 chunk from cache
            {
                "action": "RECALL_CACHE",
                "target_ids": ["src/billing/tax.py::3-6"],
                "reason": "Re-check call site in process_order",
                "step_summary": "Inspected calculate_tax; recalling process_order call site.",
            },
            # Turn 2: terminal finding
            {
                "action": "REPORT_NO_BUG",
                "summary": "Tax calculation handles empty and EU orders.",
                "step_summary": "Confirmed both caller and callee handle orders safely.",
            },
        ]
        prompts_seen: list[str] = []

        def fake_llm(prompt: str, schema: dict) -> dict:
            prompts_seen.append(prompt)
            return response_envelope(responses.pop(0), prompt)

        orchestrator = AnalysisOrchestrator(
            llm_caller=fake_llm,
            chunk_store=store,
            file_provider=provider,
            change1=Change1Pipeline(
                chunker=TreeSitterChunker(tokenizer=FakeTokenizer()),
                retriever=HybridRetriever(embed_query=None, embed_documents=None),
            ),
            on_graph_node_added=events.append,
        )

        # Verify no secrets/raw_code in initial state
        init_state = orchestrator.build_initial_state(
            "sess1", "analysis1", "ws1", "src/billing/tax.py", tax_src, "Is EU tax safe?", user_max_depth=3
        )
        self.assertEqual(init_state["llm_config"], {"provider": "gemini", "model": "gemini-3.8-flash"})
        self.assertNotIn("api_key", init_state["llm_config"])

        result = orchestrator.run(
            "sess1", "analysis1", "ws1", "src/billing/tax.py", tax_src, "Is EU tax safe?", user_max_depth=3
        )
        self.assertFalse(result.interrupted)
        self.assertEqual(result.terminal_action["action"], "REPORT_NO_BUG")
        self.assertEqual(len(result.exploration_graph), 3)
        self.assertEqual(len(events), 3)

        step0, step1, step2 = result.exploration_graph
        self.assertEqual(step0.node_id, "step_0")
        self.assertEqual(step0.depth, 0)
        self.assertEqual(step0.direction, NodeDirection.INITIAL)

        self.assertEqual(step1.node_id, "step_1")
        self.assertEqual(step1.parent_node_id, "step_0")
        self.assertEqual(step1.requested_from_node_id, "step_0")
        self.assertEqual(step1.depth, 1)
        self.assertEqual(step1.direction, NodeDirection.CALLEE)

        # Recall keeps source depth (0) and links branch origin to step_0, requester to step_1
        self.assertEqual(step2.node_id, "step_2")
        self.assertEqual(step2.parent_node_id, "step_0")
        self.assertEqual(step2.requested_from_node_id, "step_1")
        self.assertEqual(step2.depth, 0)
        self.assertEqual(step2.direction, NodeDirection.RECALL)

    def test_langgraph_interrupt_and_resume_on_cross_file(self) -> None:
        tax_src = (
            "from .rules import calculate_tax\n\n"
            "def process_order(order):\n"
            "    return calculate_tax(order)\n"
        )
        rules_src = "def calculate_tax(order):\n    return order * 0.2\n"
        responses = [
            {
                "action": "FETCH_DEPENDENCY",
                "symbol": "calculate_tax",
                "file_path": "src/billing/rules.py",
                "line": None,
                "reason": "Need rules.py",
                "step_summary": "Checked process_order.",
            },
            {
                "action": "REPORT_NO_BUG",
                "summary": "Verified calculate_tax.",
                "step_summary": "Checked calculate_tax in rules.py.",
            },
        ]
        orchestrator = AnalysisOrchestrator(
            llm_caller=lambda p, s: response_envelope(responses.pop(0), p),
            chunk_store=InMemoryChunkStore(),
            file_provider=_InterruptingFileProvider(),
            change1=Change1Pipeline(
                chunker=TreeSitterChunker(tokenizer=FakeTokenizer()),
                retriever=HybridRetriever(embed_query=None, embed_documents=None),
            ),
        )
        paused = orchestrator.run(
            "sess1", "analysis_pause", "ws1", "src/billing/tax.py", tax_src, "Check tax", user_max_depth=2
        )
        self.assertTrue(paused.interrupted)
        self.assertEqual(paused.interrupt_payload["type"], "REQUEST_LOCAL_FILE")
        self.assertEqual(paused.interrupt_payload["file_path"], "src/billing/rules.py")

        resumed = orchestrator.resume(
            "analysis_pause",
            LocalFileResult("src/billing/rules.py", "ok", content=rules_src),
        )
        self.assertFalse(resumed.interrupted)
        self.assertEqual(resumed.terminal_action["action"], "REPORT_NO_BUG")
        self.assertEqual(len(resumed.exploration_graph), 2)

    def test_cross_file_fetch_with_line_number_does_not_raise_typeerror(self) -> None:
        caller_src = "def run():\n    return 1\n"
        callee_src = "def helper(x):\n    if x:\n        y = 1\n    return y\n"
        err_log = (
            "Traceback (most recent call last):\n"
            '  File "src/callee.py", line 4, in helper\n'
            "    return y\n"
            "UnboundLocalError: cannot access local variable 'y'\n"
        )
        responses = [
            {
                "action": "FETCH_DEPENDENCY",
                "symbol": "helper",
                "file_path": "src/callee.py",
                "line": 4,
                "reason": "Inspect crash line",
                "step_summary": "Checked caller.",
            },
            {
                "action": "REPORT_BUG",
                "summary": "y is uninitialized when x is falsy.",
                "file_path": "src/callee.py",
                "line": 4,
                "details": "y is only assigned inside if x.",
                "step_summary": "Confirmed UnboundLocalError in helper.",
            },
        ]
        orch = AnalysisOrchestrator(
            llm_caller=lambda p, s: response_envelope(responses.pop(0), p),
            chunk_store=InMemoryChunkStore(),
            file_provider=InMemoryDependencyFileProvider({"src/callee.py": callee_src}),
            change1=Change1Pipeline(
                chunker=TreeSitterChunker(tokenizer=FakeTokenizer()),
                retriever=HybridRetriever(embed_query=None, embed_documents=None),
            ),
        )
        res = orch.run(
            "s1", "a_line", "w1", "src/caller.py", caller_src,
            "Why UnboundLocalError?", user_max_depth=2, raw_error_log=err_log,
        )
        self.assertEqual(res.terminal_action["action"], "REPORT_BUG", res.terminal_action)
        self.assertEqual(len(res.exploration_graph), 2)

    def test_depth_zero_and_double_invalid_retry_stop(self) -> None:
        src = "def f():\n    return 1\n"
        # Depth 0: only 1 turn allowed, terminal actions only
        orch_d0 = AnalysisOrchestrator(
            llm_caller=lambda p, s: response_envelope({"action": "REPORT_NO_BUG", "summary": "ok", "step_summary": "ok"}, p),
            change1=Change1Pipeline(
                chunker=TreeSitterChunker(tokenizer=FakeTokenizer()),
                retriever=HybridRetriever(embed_query=None, embed_documents=None),
            ),
        )
        res_d0 = orch_d0.run("s", "a0", "w", "a.py", src, "check", user_max_depth=0)
        self.assertEqual(res_d0.terminal_action["action"], "REPORT_NO_BUG")
        self.assertEqual(len(res_d0.exploration_graph), 1)

        # Double invalid action -> ANALYSIS_INCOMPLETE
        orch_bad = AnalysisOrchestrator(
            llm_caller=lambda p, s: response_envelope({"action": "BAD"}),
            change1=Change1Pipeline(
                chunker=TreeSitterChunker(tokenizer=FakeTokenizer()),
                retriever=HybridRetriever(embed_query=None, embed_documents=None),
            ),
        )
        res_bad = orch_bad.run("s", "a_bad", "w", "a.py", src, "check", user_max_depth=1)
        self.assertEqual(res_bad.terminal_action["action"], "ANALYSIS_INCOMPLETE")
        self.assertEqual(res_bad.exploration_graph, [])


if __name__ == "__main__":
    unittest.main()
