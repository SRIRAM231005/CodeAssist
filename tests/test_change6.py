from __future__ import annotations

import unittest

from codeassist_retrieval import (
    ActionValidationError,
    AnalysisOrchestrator,
    CandidateRecord,
    Change1Pipeline,
    DependencyCandidate,
    DependencyType,
    HybridRetriever,
    InMemoryChunkStore,
    TreeSitterChunker,
    change4_action_schema,
    normalize_change7_envelope,
    validate_change4_action,
)
from codeassist_retrieval.server.gemini_client import GeminiSchemaComplexityError
from codeassist_retrieval.orchestration.orchestrator import assemble_turn_prompt


class FakeTokenizer:
    available = True

    def count(self, text: str) -> int:
        return len(text.split())


def make_orchestrator() -> AnalysisOrchestrator:
    return AnalysisOrchestrator(
        llm_caller=lambda _prompt, _schema: {},
        chunk_store=InMemoryChunkStore(),
        change1=Change1Pipeline(
            chunker=TreeSitterChunker(tokenizer=FakeTokenizer()),
            retriever=HybridRetriever(embed_query=None, embed_documents=None),
        ),
    )


class Change6Tests(unittest.TestCase):
    def _validate_search_with_updates(self, updates):
        return validate_change4_action(
            payload={
                "action": "SEARCH_REPOSITORY",
                "query": "tenant idempotency key",
                "lead_ids": ["L1"],
                "reason": "Trace key construction.",
                "step_summary": "Need to inspect the store implementation.",
                "ledger_updates": updates,
            },
            candidate_records=[],
            visited_dependencies=(),
            recallable_chunk_ids=[],
            active_chunk_ids=[],
            existing_cached_ids=[],
            allow_fetch=False,
            allow_recall=False,
            allow_search=True,
            active_ledger=[{
                "lead_id": "L1", "importance": "medium", "confidence": "observed",
                "status": "open", "description": "Key scope needs checking.",
                "evidence_refs": [], "next_question": "Does the key include tenant ID?",
            }],
            known_chunk_ids=[],
        )

    def test_change7_provider_schema_is_a_compact_state_filtered_envelope(self) -> None:
        schema = change4_action_schema(
            allow_fetch=False,
            allow_recall=False,
            allow_search=False,
            candidate_ids=["dep_offered"],
            recallable_ids=["chunk_offered"],
            allowed_lead_ids=["L1"],
        )
        self.assertEqual(schema["type"], "object")
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(schema["properties"]), {"action", "step_summary", "payload"})
        self.assertEqual(schema["required"], ["action", "step_summary", "payload"])
        self.assertEqual(schema["properties"]["payload"], {"type": "object", "additionalProperties": True})
        self.assertEqual(
            set(schema["properties"]["action"]["enum"]),
            {"REPORT_BUG", "REPORT_NO_BUG", "ANALYSIS_INCOMPLETE"},
        )

        def walk(node):
            if isinstance(node, dict):
                self.assertNotIn("oneOf", node)
                self.assertNotIn("anyOf", node)
                self.assertNotIn("const", node)
                self.assertNotIn("maxItems", node)
                yield node
                for value in node.values():
                    yield from walk(value)
            elif isinstance(node, list):
                for value in node:
                    yield from walk(value)

        schemas = list(walk(schema))
        enums = [value for item in schemas for value in item.get("enum", [])]
        self.assertNotIn("dep_offered", enums)
        self.assertNotIn("chunk_offered", enums)
        self.assertNotIn("L1", enums)

        enabled = change4_action_schema(
            allow_fetch=True, allow_recall=True, allow_search=True,
            candidate_ids=["dep_offered"], recallable_ids=["chunk_offered"],
            allowed_lead_ids=["L1"],
        )
        enabled_actions = set(enabled["properties"]["action"]["enum"])
        self.assertIn("FETCH_DEPENDENCY", enabled_actions)
        self.assertIn("RECALL_CACHE", enabled_actions)
        self.assertIn("SEARCH_REPOSITORY", enabled_actions)

    def test_change7_envelope_is_unwrapped_without_overwriting_reserved_fields(self) -> None:
        envelope = {
            "action": "SEARCH_REPOSITORY",
            "step_summary": "Need to find the store implementation.",
            "payload": {"query": "tenant key", "lead_ids": ["L1"], "reason": "Trace construction."},
        }
        self.assertEqual(
            normalize_change7_envelope(envelope),
            {
                "action": "SEARCH_REPOSITORY", "step_summary": "Need to find the store implementation.",
                "query": "tenant key", "lead_ids": ["L1"], "reason": "Trace construction.",
            },
        )
        for invalid in (
            {"action": "SEARCH_REPOSITORY", "step_summary": "x"},
            {"action": "SEARCH_REPOSITORY", "step_summary": "x", "payload": [], "extra": True},
            {"action": "SEARCH_REPOSITORY", "step_summary": "x", "payload": []},
            {"action": "SEARCH_REPOSITORY", "step_summary": "x", "payload": {"action": "REPORT_BUG"}},
            {"action": "SEARCH_REPOSITORY", "step_summary": "x", "payload": {"step_summary": "override"}},
            {"action": "SEARCH_REPOSITORY", "step_summary": "x", "payload": {"payload": {}}},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ActionValidationError):
                normalize_change7_envelope(invalid)

    def test_change7_schema_rejection_uses_one_json_mode_fallback(self) -> None:
        calls = []

        def llm(prompt, schema):
            calls.append((prompt, schema))
            if len(calls) == 1:
                raise GeminiSchemaComplexityError("too many states")
            return {"action": "REPORT_NO_BUG", "step_summary": "Checked scope.", "payload": {}}

        orchestrator = AnalysisOrchestrator(llm_caller=llm, chunk_store=InMemoryChunkStore())
        response, request_count, fallback_used = orchestrator._invoke_llm_with_schema_fallback(
            "prompt", change4_action_schema(), remaining_calls=2
        )
        self.assertEqual(response["action"], "REPORT_NO_BUG")
        self.assertEqual(request_count, 2)
        self.assertTrue(fallback_used)
        self.assertIsNotNone(calls[0][1])
        self.assertIsNone(calls[1][1])

    def test_change7_schema_fallback_respects_call_budget_and_error_classification(self) -> None:
        calls = []

        def schema_rejected(prompt, schema):
            calls.append(schema)
            raise GeminiSchemaComplexityError("too many states")

        orchestrator = AnalysisOrchestrator(llm_caller=schema_rejected, chunk_store=InMemoryChunkStore())
        with self.assertRaises(Exception) as caught:
            orchestrator._invoke_llm_with_schema_fallback("prompt", change4_action_schema(), remaining_calls=1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(caught.exception.provider_calls_made, 1)
        self.assertTrue(caught.exception.budget_exhausted)

        calls.clear()

        def unrelated_error(prompt, schema):
            calls.append(schema)
            raise RuntimeError("unrelated provider error")

        orchestrator = AnalysisOrchestrator(llm_caller=unrelated_error, chunk_store=InMemoryChunkStore())
        with self.assertRaises(Exception) as caught:
            orchestrator._invoke_llm_with_schema_fallback("prompt", change4_action_schema(), remaining_calls=4)
        self.assertEqual(len(calls), 1)
        self.assertEqual(caught.exception.provider_calls_made, 1)
        self.assertFalse(caught.exception.budget_exhausted)

    def test_change7_invalid_json_fallback_is_not_corrected_again(self) -> None:
        calls = []

        def llm(prompt, schema):
            calls.append(schema)
            if len(calls) == 1:
                raise GeminiSchemaComplexityError("too many states")
            return {"action": "REPORT_NO_BUG", "step_summary": "Checked scope.", "payload": {}}

        orchestrator = AnalysisOrchestrator(
            llm_caller=llm,
            chunk_store=InMemoryChunkStore(),
            change1=Change1Pipeline(
                chunker=TreeSitterChunker(tokenizer=FakeTokenizer()),
                retriever=HybridRetriever(embed_query=None, embed_documents=None),
            ),
        )
        state = orchestrator.build_initial_state(
            "s", "a", "w", "src/a.py", "def f():\n    return 1\n", "Check f", user_max_depth=1
        )
        result = orchestrator._node_llm_reasoning(state)
        self.assertIsNotNone(result["terminal_result"])
        self.assertTrue(result["retry_used"])
        self.assertEqual(result["llm_call_count"], 2)
        self.assertIsNotNone(calls[0])
        self.assertIsNone(calls[1])

    def test_change7_provider_errors_consume_call_budget(self) -> None:
        def llm(_prompt, _schema):
            raise RuntimeError("provider request failed")

        orchestrator = AnalysisOrchestrator(
            llm_caller=llm,
            chunk_store=InMemoryChunkStore(),
            change1=Change1Pipeline(
                chunker=TreeSitterChunker(tokenizer=FakeTokenizer()),
                retriever=HybridRetriever(embed_query=None, embed_documents=None),
            ),
        )
        state = orchestrator.build_initial_state(
            "s", "a", "w", "src/a.py", "def f():\n    return 1\n", "Check f", user_max_depth=1
        )
        result = orchestrator._node_llm_reasoning(state)
        self.assertEqual(result["llm_call_count"], state["llm_call_count"] + 1)

    def test_change7_compact_envelope_reaches_terminal_validator(self) -> None:
        envelope = {
            "action": "REPORT_NO_BUG",
            "step_summary": "Checked the target function.",
            "payload": {
                "summary": "No defect found in the inspected function.",
                "scope_examined": "function f",
                "evidence_refs": [],
                "resolved_lead_ids": ["L1"],
                "ledger_updates": [{
                    "operation": "CLOSE", "lead_id": "L1", "status": "ruled_out",
                    "reason": "The supplied evidence rules out this lead.",
                }],
            },
        }
        orchestrator = AnalysisOrchestrator(
            llm_caller=lambda _prompt, _schema: envelope,
            chunk_store=InMemoryChunkStore(),
            change1=Change1Pipeline(
                chunker=TreeSitterChunker(tokenizer=FakeTokenizer()),
                retriever=HybridRetriever(embed_query=None, embed_documents=None),
            ),
        )
        state = orchestrator.build_initial_state(
            "s", "a", "w", "src/a.py", "def f():\n    return 1\n", "Check f", user_max_depth=0
        )
        envelope["payload"]["evidence_refs"] = [{
            "source_type": "chunk", "chunk_id": state["active_chunk_ids"][0],
        }]
        result = orchestrator._node_llm_reasoning(state)
        self.assertEqual(result["terminal_result"]["action"], "REPORT_NO_BUG")
        self.assertEqual(result["llm_call_count"], 1)

    def test_change6_token_preflight_counts_the_actual_prompt_not_provider_schema(self) -> None:
        orchestrator = make_orchestrator()
        state = orchestrator.build_initial_state(
            "s", "a", "w", "src/a.py", "def f():\n    return 1\n",
            "Check f", user_max_depth=0,
        )
        counted = []
        schema = change4_action_schema(allow_fetch=False, allow_recall=False, allow_search=False)
        prompt = assemble_turn_prompt(
            state, orchestrator.chunk_store, False, False,
            count_gemini_tokens=lambda text: counted.append(text) or len(text.split()),
            model_input_limit=10000, output_schema=schema,
        )
        self.assertEqual(counted, [prompt])
        self.assertIn(f"chunk_id={state['active_chunk_ids'][0]}", prompt)
        self.assertNotIn('"additionalProperties": true', counted[0])

    def test_change6_count_tokens_failure_is_not_reported_as_a_reached_token_budget(self) -> None:
        orchestrator = make_orchestrator()
        orchestrator.model_input_limit = 10000

        def count_failure(_text):
            raise RuntimeError("count service unavailable")

        orchestrator.count_gemini_tokens = count_failure
        state = orchestrator.build_initial_state(
            "s", "a", "w", "src/a.py", "def f():\n    return 1\n",
            "Check f", user_max_depth=0,
        )
        result = orchestrator._node_llm_reasoning(state)
        self.assertEqual(result["terminal_result"]["limit_reached"], "TOKEN_COUNT_FAILED")

    def test_change7_validator_accepts_a_valid_shape_for_each_action(self) -> None:
        lead = {
            "lead_id": "L1", "importance": "medium", "confidence": "observed",
            "status": "open", "description": "Check helper behavior.",
            "evidence_refs": [], "next_question": "What does helper return?",
        }
        candidate = CandidateRecord(
            DependencyCandidate("helper", "src/helper.py", 1, DependencyType.CROSS_FILE, "test", True),
            introduced_by_node_id="step_0", introduced_depth=0,
        )
        evidence = [{"source_type": "chunk", "chunk_id": "chunk1", "file_path": "src/main.py", "start_line": 1, "end_line": 2}]
        common = {
            "candidate_records": [candidate], "visited_dependencies": (),
            "recallable_chunk_ids": ["chunk1"], "active_chunk_ids": [],
            "existing_cached_ids": ["chunk1"], "allow_fetch": True,
            "allow_recall": True, "allow_search": True, "active_ledger": [lead],
            "known_chunk_ids": ["chunk1"],
        }
        responses = [
            {"action": "FETCH_DEPENDENCY", "candidate_id": candidate.candidate_id, "lead_ids": ["L1"], "reason": "Inspect helper.", "step_summary": "Fetch helper."},
            {"action": "RECALL_CACHE", "chunk_ids": ["chunk1"], "lead_ids": ["L1"], "reason": "Review caller.", "step_summary": "Recall caller."},
            {"action": "SEARCH_REPOSITORY", "query": "helper return value", "lead_ids": ["L1"], "reason": "Find the implementation.", "step_summary": "Search helper."},
            {"action": "REPORT_BUG", "summary": "Helper returns the wrong value.", "file_path": "src/main.py", "line": 1, "details": "The caller receives the invalid value.", "evidence_refs": evidence, "resolved_lead_ids": ["L1"], "ledger_updates": [{"operation": "CLOSE", "lead_id": "L1", "status": "confirmed", "reason": "The evidence confirms this lead."}], "step_summary": "Report the supported defect."},
            {"action": "REPORT_NO_BUG", "summary": "The examined behavior is correct.", "scope_examined": "main calls helper", "evidence_refs": evidence, "resolved_lead_ids": ["L1"], "ledger_updates": [{"operation": "CLOSE", "lead_id": "L1", "status": "ruled_out", "reason": "The evidence rules out this lead."}], "step_summary": "Report the inspected scope."},
            {"action": "ANALYSIS_INCOMPLETE", "missing_evidence": "Could not inspect another caller.", "open_lead_ids": ["L1"], "attempted_actions": [], "reason": "No more useful path is available.", "limit_reached": "none", "declined_candidates": [], "step_summary": "Preserve the unresolved lead."},
        ]
        for response in responses:
            with self.subTest(action=response["action"]):
                envelope = {
                    "action": response["action"],
                    "step_summary": response["step_summary"],
                    "payload": {key: value for key, value in response.items() if key not in {"action", "step_summary"}},
                }
                validated = validate_change4_action(**common, payload=normalize_change7_envelope(envelope))
                self.assertEqual(validated["action"], response["action"])

        invalid = dict(responses[0], candidate_id="dep_not_offered")
        with self.assertRaises(ActionValidationError):
            validate_change4_action(**common, payload=invalid)

    def test_change7_clear_next_question_normalizes_before_ledger_validation(self) -> None:
        normalized = self._validate_search_with_updates([{
            "operation": "UPDATE",
            "lead_id": "L1",
            "clear_next_question": True,
            "reason": "The question has been answered.",
        }])
        update = normalized["ledger_updates"][0]
        self.assertIsNone(update["next_question"])
        self.assertNotIn("clear_next_question", update)

    def test_change7_clear_and_nonempty_next_question_is_rejected(self) -> None:
        with self.assertRaisesRegex(ActionValidationError, "cannot be combined"):
            self._validate_search_with_updates([{
                "operation": "UPDATE",
                "lead_id": "L1",
                "clear_next_question": True,
                "next_question": "Keep investigating the store.",
                "reason": "Conflicting instructions.",
            }])

    def test_change7_limit_none_sentinel_normalizes_to_none(self) -> None:
        normalized = validate_change4_action(
            payload={
                "action": "ANALYSIS_INCOMPLETE",
                "missing_evidence": "Store implementation was unavailable.",
                "open_lead_ids": [],
                "attempted_actions": [],
                "reason": "No useful context path remains.",
                "limit_reached": "none",
                "declined_candidates": [],
                "step_summary": "Could not inspect the store.",
            },
            candidate_records=[], visited_dependencies=(), recallable_chunk_ids=[],
            active_chunk_ids=[], existing_cached_ids=[], allow_fetch=False,
            allow_recall=False, allow_search=False, active_ledger=[], known_chunk_ids=[],
        )
        self.assertIsNone(normalized["limit_reached"])

    def test_change7_server_rejects_over_limit_arrays(self) -> None:
        evidence_ref = {"source_type": "chunk", "chunk_id": "chunk1"}
        with self.assertRaisesRegex(ActionValidationError, "1–12"):
            validate_change4_action(
                payload={
                    "action": "REPORT_NO_BUG", "summary": "Inspected scope.",
                    "scope_examined": "target function",
                    "evidence_refs": [dict(evidence_ref) for _ in range(13)],
                    "resolved_lead_ids": [], "step_summary": "Checked the target.",
                },
                candidate_records=[], visited_dependencies=(), recallable_chunk_ids=[],
                active_chunk_ids=[], existing_cached_ids=[], allow_fetch=False,
                allow_recall=False, allow_search=False, active_ledger=[],
                known_chunk_ids=["chunk1"],
            )

        with self.assertRaisesRegex(ActionValidationError, "bounded list"):
            self._validate_search_with_updates([
                {"operation": "UPDATE", "lead_id": "L1", "description": "Question 1", "reason": "reason"}
                for _ in range(7)
            ])

        with self.assertRaisesRegex(ActionValidationError, "bounded list of descriptions"):
            validate_change4_action(
                payload={
                    "action": "ANALYSIS_INCOMPLETE", "missing_evidence": "Still missing evidence.",
                    "open_lead_ids": [], "attempted_actions":[f"action {i}" for i in range(9)],
                    "reason": "The relevant path is unavailable.", "limit_reached": None,
                    "step_summary": "Stopped after failed attempts.",
                },
                candidate_records=[], visited_dependencies=(), recallable_chunk_ids=[],
                active_chunk_ids=[], existing_cached_ids=[], allow_fetch=False,
                allow_recall=False, allow_search=False, active_ledger=[], known_chunk_ids=[],
            )

    def test_change6_rejects_duplicate_evidence_and_malformed_active_leads(self) -> None:
        duplicate_ref = {"source_type": "user_query"}
        with self.assertRaisesRegex(ActionValidationError, "duplicate"):
            self._validate_search_with_updates([{
                "operation": "UPDATE", "lead_id": "L1", "reason": "Rechecking evidence.",
                "evidence_refs": [duplicate_ref, duplicate_ref],
            }])

        base = {
            "payload": {
                "action": "SEARCH_REPOSITORY", "query": "tenant key lookup",
                "lead_ids": ["L1"], "reason": "Find the key lookup.",
                "step_summary": "Search for the key lookup.",
            },
            "candidate_records": [], "visited_dependencies": (),
            "recallable_chunk_ids": [], "active_chunk_ids": [],
            "existing_cached_ids": [], "allow_fetch": False,
            "allow_recall": False, "allow_search": True,
            "known_chunk_ids": [],
        }
        for leads in (
            [{"lead_id": "", "importance": "high", "status": "open"}],
            [
                {"lead_id": "L1", "importance": "high", "confidence": "observed", "status": "open", "description": "A lead."},
                {"lead_id": "L1", "importance": "medium", "confidence": "observed", "status": "open", "description": "Another lead."},
            ],
        ):
            with self.subTest(leads=leads), self.assertRaisesRegex(ActionValidationError, "lead ID"):
                validate_change4_action(**base, active_ledger=leads)

    def test_change6_terminal_report_requires_explicit_medium_lead_disposition(self) -> None:
        response = {
            "action": "REPORT_NO_BUG", "summary": "No defect found.",
            "scope_examined": "the target implementation",
            "evidence_refs": [{"source_type": "chunk", "chunk_id": "chunk1"}],
            "resolved_lead_ids": [], "step_summary": "Report the inspected scope.",
        }
        with self.assertRaisesRegex(ActionValidationError, "every active important lead"):
            validate_change4_action(
                payload=response, candidate_records=[], visited_dependencies=(),
                recallable_chunk_ids=[], active_chunk_ids=[], existing_cached_ids=[],
                allow_fetch=False, allow_recall=False, allow_search=False,
                active_ledger=[{
                    "lead_id": "L1", "importance": "medium", "confidence": "observed",
                    "status": "open", "description": "Check the requested behavior.",
                }],
                known_chunk_ids=["chunk1"],
            )

    def test_terminal_report_resolves_lead_without_duplicate_close_update(self) -> None:
        for action, expected_status in (("REPORT_BUG", "confirmed"), ("REPORT_NO_BUG", "ruled_out")):
            response = {
                "action": action, "summary": "The supplied evidence resolves the lead.",
                "file_path": "src/main.py", "line": 1, "details": "The source establishes the behavior.",
                "scope_examined": "the supplied function",
                "evidence_refs": [{"source_type": "chunk", "chunk_id": "chunk1"}],
                "resolved_lead_ids": ["L1"], "step_summary": "Report the validated conclusion.",
            }
            if action == "REPORT_BUG":
                response.pop("scope_examined")
            else:
                response.pop("file_path")
                response.pop("line")
                response.pop("details")
            validated = validate_change4_action(
                payload=response, candidate_records=[], visited_dependencies=(),
                recallable_chunk_ids=[], active_chunk_ids=[], existing_cached_ids=[],
                allow_fetch=False, allow_recall=False, allow_search=False,
                active_ledger=[{
                    "lead_id": "L1", "importance": "high", "confidence": "supported",
                    "status": "open", "description": "Check the reported behavior.", "evidence_refs": [],
                }],
                known_chunk_ids=["chunk1"],
            )
            self.assertEqual(validated["resolved_lead_ids"], ["L1"])
            self.assertEqual(validated["ledger_updates"], [])

    def test_server_applies_implied_terminal_closure_once_to_history_and_graph(self) -> None:
        orchestrator = make_orchestrator()
        state = orchestrator.build_initial_state(
            "session", "analysis", "workspace", "src/main.py",
            "def value():\n    return 1\n", "Check the returned value.", user_max_depth=0,
        )
        chunk_id = state["active_chunk_ids"][0]
        entry = orchestrator.chunk_store.get_chunks(
            "workspace", "session", [chunk_id], state["snapshot_manifest"],
        )[chunk_id]
        chunk = entry.chunk
        response = {
            "action": "REPORT_BUG",
            "step_summary": "Report the validated behavior.",
            "payload": {
                "summary": "The function returns the wrong value.",
                "file_path": "src/main.py",
                "line": chunk.start_line,
                "details": "The supplied implementation returns an invalid value.",
                "evidence_refs": [{
                    "source_type": "chunk", "chunk_id": chunk_id, "file_path": "src/main.py",
                    "start_line": chunk.start_line, "end_line": chunk.end_line,
                }],
                "resolved_lead_ids": ["L1"],
            },
        }
        result = orchestrator._validate_and_record(state, response, False, False, False)
        self.assertEqual(result["active_ledger"], [])
        closed = [item for item in result["ledger_history"] if item.get("operation") == "CLOSE"]
        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0]["lead_id"], "L1")
        self.assertEqual(closed[0]["status"], "confirmed")
        self.assertEqual(closed[0]["evidence_refs"], response["payload"]["evidence_refs"])
        self.assertEqual(result["exploration_graph"][0]["ledger_lead_ids_closed"], ["L1"])
        self.assertEqual(result["terminal_result"]["applied_terminal_closures"][0]["lead_id"], "L1")

    def test_terminal_report_rejects_unknown_resolved_id_and_unaccounted_lead(self) -> None:
        base = {
            "action": "REPORT_NO_BUG", "summary": "No issue in the examined scope.",
            "scope_examined": "the supplied function",
            "evidence_refs": [{"source_type": "chunk", "chunk_id": "chunk1"}],
            "resolved_lead_ids": ["L2"], "step_summary": "Report the inspected behavior.",
        }
        kwargs = dict(
            candidate_records=[], visited_dependencies=(), recallable_chunk_ids=[], active_chunk_ids=[],
            existing_cached_ids=[], allow_fetch=False, allow_recall=False, allow_search=False,
            active_ledger=[{
                "lead_id": "L1", "importance": "medium", "confidence": "observed",
                "status": "open", "description": "Check behavior.", "evidence_refs": [],
            }], known_chunk_ids=["chunk1"],
        )
        with self.assertRaisesRegex(ActionValidationError, "unknown or inactive"):
            validate_change4_action(payload=base, **kwargs)

        base["resolved_lead_ids"] = []
        with self.assertRaisesRegex(ActionValidationError, "every active important lead"):
            validate_change4_action(payload=base, **kwargs)

    def test_terminal_report_allows_deferring_other_lead_and_rejects_conflicting_close(self) -> None:
        lead = {
            "lead_id": "L1", "importance": "medium", "confidence": "observed",
            "status": "open", "description": "Check behavior.", "evidence_refs": [],
        }
        common = dict(
            candidate_records=[], visited_dependencies=(), recallable_chunk_ids=[], active_chunk_ids=[],
            existing_cached_ids=[], allow_fetch=False, allow_recall=False, allow_search=False,
            active_ledger=[lead], known_chunk_ids=["chunk1"],
        )
        response = {
            "action": "REPORT_NO_BUG", "summary": "The examined behavior is correct.",
            "scope_examined": "the supplied function",
            "evidence_refs": [{"source_type": "chunk", "chunk_id": "chunk1"}],
            "resolved_lead_ids": [], "step_summary": "Report the limited scope.",
            "ledger_updates": [{
                "operation": "CLOSE", "lead_id": "L1", "status": "unavailable",
                "reason": "The remaining behavior was not observable in supplied code.",
            }],
        }
        accepted = validate_change4_action(payload=response, **common)
        self.assertEqual(accepted["ledger_updates"][0]["status"], "unavailable")

        response["resolved_lead_ids"] = ["L1"]
        response["ledger_updates"] = [{
            "operation": "CLOSE", "lead_id": "L1", "status": "confirmed", "reason": "Contradicts no-bug report.",
        }]
        with self.assertRaisesRegex(ActionValidationError, "must match REPORT_NO_BUG"):
            validate_change4_action(payload=response, **common)

    def test_search_reuse_requires_same_leads_and_ordered_intent(self) -> None:
        prior = {
            "normalized_query": "tenant idempotency key lookup",
            "lead_ids": ["L1"],
            "workspace_id": "ws1",
        }
        same_scope = AnalysisOrchestrator._same_search_scope
        self.assertTrue(same_scope(prior, "tenant idempotency key lookup", ["L1"], "ws1"))
        self.assertTrue(same_scope(prior, "tenant idempotency key lookup path", ["L1"], "ws1"))
        self.assertFalse(same_scope(prior, "tenant idempotency key lookup", ["L2"], "ws1"))
        self.assertFalse(same_scope(prior, "key tenant lookup idempotency", ["L1"], "ws1"))
        self.assertFalse(same_scope(prior, "tenant idempotency key lookup", ["L1"], "ws2"))

    def test_chunk_evidence_range_must_fit_referenced_chunk(self) -> None:
        source = "def calculate():\n    value = 1\n    return value\n"
        orchestrator = make_orchestrator()
        state = orchestrator.build_initial_state(
            "s1", "a1", "ws1", "src/calc.py", source, "Check calculate", user_max_depth=0
        )
        chunk_id = state["active_chunk_ids"][0]
        invalid_result = {
            "action": "REPORT_NO_BUG",
            "step_summary": "Checked calculate.",
            "payload": {
                "summary": "No defect found in the inspected function.",
                "scope_examined": "calculate",
                "evidence_refs": [{
                    "source_type": "chunk",
                    "chunk_id": chunk_id,
                    "file_path": "src/calc.py",
                    "start_line": 99,
                    "end_line": 100,
                }],
                "resolved_lead_ids": ["L1"],
                "ledger_updates": [{
                    "operation": "CLOSE", "lead_id": "L1", "status": "ruled_out",
                    "reason": "The inspected scope rules out this lead.",
                }],
            },
        }
        with self.assertRaisesRegex(ValueError, "outside its retrieved chunk"):
            orchestrator._validate_and_record(state, invalid_result, False, False, False)

    def test_stopping_guard_recognizes_search_for_open_high_lead(self) -> None:
        orchestrator = make_orchestrator()
        state = {
            "max_total_turns": 5,
            "llm_call_count": 1,
            "active_ledger": [{
                "lead_id": "L1", "importance": "high", "status": "open",
                "description": "Tenant identity may be missing from key construction.",
                "next_question": "Does the store key include tenant identity?",
            }],
            "repo_search_count": 0,
        }
        self.assertTrue(orchestrator._has_relevant_continuation(
            state, {"missing_evidence": "Need store implementation."},
            allow_fetch=False, allow_recall=False, allow_search=True,
        ))
        self.assertFalse(orchestrator._has_relevant_continuation(
            {**state, "max_total_turns": 4}, {"missing_evidence": "Need store implementation."},
            allow_fetch=False, allow_recall=False, allow_search=True, current_decision_calls=2,
        ))
        self.assertFalse(orchestrator._has_relevant_continuation(
            {**state, "active_ledger": []}, {"missing_evidence": "Need store implementation."},
            allow_fetch=False, allow_recall=False, allow_search=True,
        ))


if __name__ == "__main__":
    unittest.main()
