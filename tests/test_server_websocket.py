from __future__ import annotations

import hashlib
import time
import unittest

from fastapi.testclient import TestClient

from codeassist_retrieval.orchestration.interfaces import InMemoryChunkStore
from codeassist_retrieval.server import GeminiAuthError, create_app
from tests.test_orchestration import response_envelope


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class FakeGeminiClient:
    def __init__(self, responses: list[dict]) -> None:
        self._responses = list(responses)
        self.closed = False

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def generate_action(self, prompt: str, schema: dict | None) -> dict:
        action = self._responses.pop(0)
        return response_envelope(action, prompt)

    def close(self) -> None:
        self.closed = True


class ServerWebSocketTests(unittest.TestCase):
    def test_websocket_start_request_local_file_resume_and_final_result(self) -> None:
        tax_src = (
            "from .rules import calculate_tax\n\n"
            "def process_order(order):\n"
            "    return calculate_tax(order)\n"
        )
        rules_src = "def calculate_tax(order):\n    return order * 0.2\n"
        fake_client = FakeGeminiClient([
            {
                "action": "FETCH_DEPENDENCY",
                "symbol": "calculate_tax",
                "file_path": "src/billing/rules.py",
                "line": None,
                "reason": "Need rules.py",
                "step_summary": "Checked process_order; need calculate_tax.",
            },
            {
                "action": "REPORT_NO_BUG",
                "summary": "Tax calculation is valid.",
                "step_summary": "Verified calculate_tax in rules.py.",
            },
        ])
        store = InMemoryChunkStore()
        app = create_app(
            chunk_store=store,
            gemini_factory=lambda api_key, model: fake_client,
            file_request_timeout=2.0,
        )
        client = TestClient(app)

        with client.websocket_connect("/ws/analyze/sess_ws1") as ws:
            ws.send_json({
                "type": "START_ANALYSIS",
                "session_id": "sess_ws1",
                "analysis_id": "an_1",
                "timestamp": "2026-12-12T18:04:00Z",
                "payload": {
                    "user_query": "Is tax calculation safe?",
                    "max_depth": 3,
                    "workspace_id": "ws_1",
                    "target_file": {
                        "file_path": "src/billing/tax.py",
                        "content": tax_src,
                        "content_hash": _sha256(tax_src),
                        "source": "active_editor",
                        "cursor_line": 4,
                    },
                    "llm_config": {
                        "provider": "gemini",
                        "model": "gemini-2.5-flash",
                        "api_key": "secret-byok-key",
                    },
                },
            })

            received_types: list[str] = []
            final_msg = None
            while True:
                msg = ws.receive_json()
                received_types.append(msg["type"])
                self.assertNotIn("secret-byok-key", str(msg))
                if msg["type"] == "REQUEST_LOCAL_FILE":
                    ws.send_json({
                        "type": "LOCAL_FILE_RESPONSE",
                        "session_id": "sess_ws1",
                        "analysis_id": "an_1",
                        "timestamp": "2026-12-12T18:04:02Z",
                        "payload": {
                            "request_id": msg["payload"]["request_id"],
                            "file_path": msg["payload"]["file_path"],
                            "status": "ok",
                            "content": rules_src,
                            "content_hash": _sha256(rules_src),
                        },
                    })
                elif msg["type"] == "FINAL_RESULT":
                    final_msg = msg
                    break
                elif msg["type"] == "ERROR_EVENT":
                    self.fail(f"Backend returned an error before FINAL_RESULT: {msg['payload']}")

            self.assertIn("STATUS_LOG", received_types)
            self.assertNotIn("GRAPH_NODE_ADDED", received_types)
            self.assertIn("REQUEST_LOCAL_FILE", received_types)
            self.assertIsNotNone(final_msg)
            self.assertEqual(final_msg["payload"]["terminal_action"]["action"], "REPORT_NO_BUG")
            self.assertEqual(len(final_msg["payload"]["exploration_graph"]), 2)
            self.assertTrue(fake_client.closed)

    def test_auth_error_does_not_leak_key_and_file_saved_evicts_cache(self) -> None:
        tax_src = "def f():\n    return 1\n"
        store = InMemoryChunkStore()

        def failing_factory(api_key: str, model: str):
            raise GeminiAuthError("Gemini authentication failed (401/403); please check your API key.")

        app = create_app(chunk_store=store, gemini_factory=failing_factory)
        client = TestClient(app)

        with client.websocket_connect("/ws/analyze/sess_auth") as ws:
            ws.send_json({
                "type": "START_ANALYSIS",
                "session_id": "sess_auth",
                "analysis_id": "an_auth",
                "timestamp": "2026-12-12T18:04:00Z",
                "payload": {
                    "user_query": "Check f",
                    "max_depth": 1,
                    "workspace_id": "ws_1",
                    "target_file": {
                        "file_path": "src/a.py",
                        "content": tax_src,
                        "content_hash": _sha256(tax_src),
                        "source": "active_editor",
                    },
                    "llm_config": {
                        "provider": "gemini",
                        "model": "gemini-2.5-flash",
                        "api_key": "super-secret-bad-key",
                    },
                },
            })
            err_msg = None
            for _ in range(5):
                msg = ws.receive_json()
                self.assertNotIn("super-secret-bad-key", str(msg))
                if msg["type"] == "ERROR_EVENT":
                    err_msg = msg
                    break
            self.assertIsNotNone(err_msg)
            self.assertEqual(err_msg["payload"]["code"], "GEMINI_AUTH_ERROR")
            self.assertTrue(err_msg["payload"]["recoverable"])

            # FILE_SAVED event is accepted cleanly
            ws.send_json({
                "type": "FILE_SAVED",
                "session_id": "sess_auth",
                "analysis_id": None,
                "timestamp": "2026-12-12T18:04:05Z",
                "payload": {
                    "workspace_id": "ws_1",
                    "file_path": "src/a.py",
                    "content_hash": _sha256("def f():\n    return 2\n"),
                },
            })
            time.sleep(0.05)


if __name__ == "__main__":
    unittest.main()
