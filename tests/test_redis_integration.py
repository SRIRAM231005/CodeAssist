from __future__ import annotations

import hashlib
import unittest

from fastapi.testclient import TestClient

from codeassist_retrieval import (
    ChunkCacheEntry,
    DEFAULT_CHUNK_CACHE_TTL,
    RedisChunkStore,
    TreeSitterChunker,
    compute_content_hash,
)
from codeassist_retrieval.server import create_app
from tests.test_orchestration import response_envelope


class FakeTokenizer:
    available = True

    def count(self, text: str) -> int:
        return len(text.split())


class FakeRedisClient:
    def __init__(self) -> None:
        self.hashes: dict[str, dict[str, str]] = {}
        self.sets: dict[str, set[str]] = {}
        self.ttls: dict[str, int] = {}

    def hset(self, key: str, mapping: dict[str, str]) -> int:
        bucket = self.hashes.setdefault(key, {})
        bucket.update(mapping)
        return len(mapping)

    def hmget(self, key: str, fields: list[str]) -> list[str | None]:
        bucket = self.hashes.get(key, {})
        return [bucket.get(f) for f in fields]

    def hdel(self, key: str, *fields: str) -> int:
        bucket = self.hashes.get(key, {})
        removed = 0
        for f in fields:
            if bucket.pop(f, None) is not None:
                removed += 1
        return removed

    def sadd(self, key: str, *members: str) -> int:
        s = self.sets.setdefault(key, set())
        before = len(s)
        s.update(members)
        return len(s) - before

    def srem(self, key: str, *members: str) -> int:
        s = self.sets.get(key, set())
        before = len(s)
        s.difference_update(members)
        return before - len(s)

    def smembers(self, key: str) -> set[str]:
        return set(self.sets.get(key, set()))

    def delete(self, *keys: str) -> int:
        removed = 0
        for k in keys:
            if self.hashes.pop(k, None) is not None or self.sets.pop(k, None) is not None:
                removed += 1
        return removed

    def expire(self, key: str, ttl: int) -> bool:
        self.ttls[key] = ttl
        return True


class BrokenRedisClient:
    def __getattr__(self, name: str):
        def _boom(*args, **kwargs):
            raise ConnectionError("Redis unreachable")
        return _boom


class FakeGeminiClient:
    def __init__(self, responses: list[dict]) -> None:
        self._responses = list(responses)

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def generate_action(self, prompt: str, schema: dict | None) -> dict:
        action = self._responses.pop(0)
        return response_envelope(action, prompt)

    def close(self) -> None:
        pass


class RedisIntegrationTests(unittest.TestCase):
    def test_redis_chunk_store_keys_ttl_hmget_and_eviction(self) -> None:
        redis_client = FakeRedisClient()
        store = RedisChunkStore(client=redis_client)
        chunker = TreeSitterChunker(tokenizer=FakeTokenizer())
        src = "def alpha():\n    return 1\n\ndef beta():\n    return 2\n"
        res = chunker.chunk("src/mod.py", src)
        h = compute_content_hash(src)

        store.put_chunks("ws1", "sess1", "src/mod.py", h, [ChunkCacheEntry(c, h, [0.1, 0.2]) for c in res.chunks])

        hkey = "codeassist:chunks:ws1:sess1"
        self.assertIn(hkey, redis_client.hashes)
        self.assertEqual(redis_client.ttls[hkey], DEFAULT_CHUNK_CACHE_TTL)

        cid = res.chunks[0].chunk_id
        expected_field = f"src/mod.py::{h}::{cid}"
        self.assertIn(expected_field, redis_client.hashes[hkey])

        got = store.get_chunks("ws1", "sess1", [cid], {"src/mod.py": h})
        self.assertIn(cid, got)
        self.assertEqual(got[cid].embedding, [0.1, 0.2])
        self.assertEqual(store.get_chunks("ws1", "sess1", [cid], {"src/mod.py": "stale-hash"}), {})

        removed = store.evict_file("ws1", "sess1", "src/mod.py")
        self.assertEqual(removed, len(res.chunks))
        self.assertEqual(redis_client.hashes[hkey], {})

    def test_redis_unavailable_falls_back_to_in_memory(self) -> None:
        store = RedisChunkStore(client=BrokenRedisClient())
        chunker = TreeSitterChunker(tokenizer=FakeTokenizer())
        src = "def f():\n    return 1\n"
        res = chunker.chunk("src/f.py", src)
        h = compute_content_hash(src)

        store.put_chunks("ws1", "sess1", "src/f.py", h, [ChunkCacheEntry(c, h) for c in res.chunks])
        cid = res.chunks[0].chunk_id
        got = store.get_chunks("ws1", "sess1", [cid], {"src/f.py": h})
        self.assertIn(cid, got)

        # from_env() with empty REDIS_HOST uses in-memory fallback cleanly
        env_store = RedisChunkStore.from_env()
        self.assertIsNotNone(env_store)

    def test_websocket_end_to_end_with_redis_store_fetch_and_recall(self) -> None:
        redis_client = FakeRedisClient()
        store = RedisChunkStore(client=redis_client)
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
                "step_summary": "Checked process_order.",
            },
            {
                "action": "RECALL_CACHE",
                "target_ids": ["src/billing/tax.py::3-4"],
                "reason": "Re-verify call site",
                "step_summary": "Checked calculate_tax; recalling process_order.",
            },
            {
                "action": "REPORT_NO_BUG",
                "summary": "Both functions are safe.",
                "step_summary": "Verified caller and callee.",
            },
        ])
        app = create_app(
            chunk_store=store,
            gemini_factory=lambda api_key, model: fake_client,
            file_request_timeout=2.0,
        )
        client = TestClient(app)
        tax_hash = hashlib.sha256(tax_src.encode("utf-8")).hexdigest()
        rules_hash = hashlib.sha256(rules_src.encode("utf-8")).hexdigest()

        with client.websocket_connect("/ws/analyze/sess_e2e") as ws:
            ws.send_json({
                "type": "START_ANALYSIS",
                "session_id": "sess_e2e",
                "analysis_id": "an_e2e",
                "timestamp": "2026-12-12T18:04:00Z",
                "payload": {
                    "user_query": "Is tax safe?",
                    "max_depth": 3,
                    "workspace_id": "ws_e2e",
                    "target_file": {
                        "file_path": "src/billing/tax.py",
                        "content": tax_src,
                        "content_hash": tax_hash,
                        "source": "active_editor",
                    },
                    "llm_config": {
                        "provider": "gemini",
                        "model": "gemini-2.5-flash",
                        "api_key": "test-key",
                    },
                },
            })
            final_msg = None
            while True:
                msg = ws.receive_json()
                if msg["type"] == "REQUEST_LOCAL_FILE":
                    ws.send_json({
                        "type": "LOCAL_FILE_RESPONSE",
                        "session_id": "sess_e2e",
                        "analysis_id": "an_e2e",
                        "timestamp": "2026-12-12T18:04:01Z",
                        "payload": {
                            "request_id": msg["payload"]["request_id"],
                            "file_path": msg["payload"]["file_path"],
                            "status": "ok",
                            "content": rules_src,
                            "content_hash": rules_hash,
                        },
                    })
                elif msg["type"] == "FINAL_RESULT":
                    final_msg = msg
                    break
                elif msg["type"] == "ERROR_EVENT":
                    self.fail(f"Backend returned an error before FINAL_RESULT: {msg['payload']}")

            self.assertIsNotNone(final_msg)
            self.assertEqual(final_msg["payload"]["terminal_action"]["action"], "REPORT_NO_BUG")
            self.assertEqual(len(final_msg["payload"]["exploration_graph"]), 3)
            self.assertIn("codeassist:chunks:ws_e2e:sess_e2e", redis_client.hashes)


if __name__ == "__main__":
    unittest.main()
