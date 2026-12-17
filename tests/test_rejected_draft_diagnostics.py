from __future__ import annotations

import json
from pathlib import Path
import unittest

from codeassist_retrieval import ActionValidationError, validate_change4_action
from codeassist_retrieval.orchestration.orchestrator import (
    AnalysisOrchestrator,
    _rejected_report_draft,
)


class RejectedDraftLedgerDiagnosticsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.active_ledger = [{
            "lead_id": "L1",
            "importance": "high",
            "confidence": "observed",
            "status": "open",
            "description": "Verify tenant scoping.",
            "evidence_refs": [],
            "next_question": "Does the cache key contain tenant ID?",
        }]

    def test_rejected_report_preserves_raw_ledger_update_without_applying_it(self) -> None:
        attempted_updates = [{
            "operation": "UPDATE",
            "lead_id": "L1",
            "reason": "Gemini's proposed change.",
            "description": "The cache key is tenant scoped.",
            "evidence_refs": [{"source_type": "chunk", "chunk_id": "not-offered"}],
        }]
        before = [dict(lead) for lead in self.active_ledger]
        rejected_response = {
            "action": "REPORT_BUG",
            "step_summary": "Report the likely defect.",
            "payload": {
                "summary": "The cache key omits the tenant.",
                "ledger_updates": attempted_updates,
            },
        }

        with self.assertRaises(ActionValidationError):
            validate_change4_action(
                payload={
                    "action": "REPORT_BUG",
                    "step_summary": rejected_response["step_summary"],
                    "summary": rejected_response["payload"]["summary"],
                    "file_path": "store.py",
                    "line": 10,
                    "details": "The key omits tenant identity.",
                    "evidence_refs": [],
                    "resolved_lead_ids": [],
                    "ledger_updates": attempted_updates,
                },
                candidate_records=[],
                visited_dependencies=(),
                recallable_chunk_ids=[],
                active_chunk_ids=[],
                existing_cached_ids=[],
                active_ledger=self.active_ledger,
            )

        draft = _rejected_report_draft(rejected_response, "Ledger evidence references an unoffered chunk.", "initial")
        self.assertIsNotNone(draft)
        self.assertEqual(draft["ledger_updates"], attempted_updates)
        self.assertEqual(self.active_ledger, before)
        incomplete = AnalysisOrchestrator._system_incomplete({
            "active_ledger": self.active_ledger,
            "exploration_graph": [],
            "rejected_drafts": [draft],
        }, "The correction retry also failed.")
        self.assertEqual(incomplete["action"], "ANALYSIS_INCOMPLETE")
        self.assertEqual(incomplete["rejected_drafts"][0]["ledger_updates"], attempted_updates)

    def test_rejected_incomplete_response_and_ledger_updates_are_retained(self) -> None:
        updates = [{"operation": "UPDATE", "lead_id": "L1", "reason": "Close stale question."}]
        draft = _rejected_report_draft({
            "action": "ANALYSIS_INCOMPLETE",
            "step_summary": "Could not finish the investigation.",
            "payload": {
                "reason": "The store source is missing.",
                "ledger_updates": updates,
            },
        }, "ANALYSIS_INCOMPLETE requires missing_evidence.", "correction")

        self.assertEqual(draft["action"], "ANALYSIS_INCOMPLETE")
        self.assertEqual(draft["attempted_payload"]["reason"], "The store source is missing.")
        self.assertEqual(draft["ledger_updates"], updates)

    def test_accepted_updates_remain_a_separate_ledger_result(self) -> None:
        accepted_update = {
            "operation": "UPDATE",
            "lead_id": "L1",
            "reason": "The retrieved source confirms tenant scoping.",
            "description": "The cache key includes the tenant ID.",
        }
        rejected = _rejected_report_draft({
            "action": "REPORT_BUG",
            "step_summary": "Unverified attempt.",
            "payload": {"ledger_updates": [{"operation": "CLOSE", "lead_id": "L1", "status": "confirmed"}]},
        }, "The report lacked source evidence.", "initial")

        updated_ledger, _history, _next_id, _changes = AnalysisOrchestrator._apply_ledger_updates(
            [accepted_update], self.active_ledger, [], 2, 0,
        )
        self.assertEqual(self.active_ledger[0]["description"], "Verify tenant scoping.")
        self.assertEqual(updated_ledger[0]["description"], accepted_update["description"])
        self.assertEqual(rejected["ledger_updates"], [{"operation": "CLOSE", "lead_id": "L1", "status": "confirmed"}])
        self.assertNotEqual(rejected["ledger_updates"], [accepted_update])

    def test_large_and_malformed_ledger_updates_are_bounded_and_json_safe(self) -> None:
        attempted = [None, "malformed update"] + [
            {"operation": "UPDATE", "lead_id": "L1", "description": "x" * 5000, "nested": {"values": list(range(30))}}
            for _ in range(11)
        ]
        draft = _rejected_report_draft({
            "action": "REPORT_NO_BUG",
            "step_summary": "Attempted no-bug report.",
            "payload": {"ledger_updates": attempted},
        }, "The proposed updates were rejected.", "correction")

        self.assertEqual(len(draft["ledger_updates"]), 8)
        self.assertEqual(draft["ledger_updates_truncated_count"], 5)
        self.assertIsNone(draft["ledger_updates"][0])
        self.assertEqual(draft["ledger_updates"][1], "malformed update")
        self.assertEqual(draft["ledger_updates"][2]["operation"], "UPDATE")
        self.assertLess(len(json.dumps(draft)), 15_000)
        json.dumps(draft)  # malformed values remain safely serializable for the UI.

    def test_webview_labels_and_renders_updates_as_unverified_text(self) -> None:
        app_source = (Path(__file__).parents[1] / "vscode-extension" / "webview-ui" / "src" / "App.tsx").read_text(encoding="utf-8")
        self.assertIn("Rejected Gemini response (unverified)", app_source)
        self.assertIn("Attempted ledger updates (unverified; not applied)", app_source)
        self.assertIn("JSON.stringify(draft.attempted_payload, null, 2)", app_source)
        self.assertIn("JSON.stringify(draft.ledger_updates, null, 2)", app_source)


if __name__ == "__main__":
    unittest.main()
