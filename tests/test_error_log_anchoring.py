from __future__ import annotations

import unittest

from codeassist_retrieval import (
    Change1Pipeline,
    Change2Pipeline,
    Change3Pipeline,
    DependencyType,
    HybridRetriever,
    PathStatus,
    RetrievalResult,
    TreeSitterChunker,
    parse_error_log,
    render_layer0,
    sanitize_error_log,
    validate_action,
)


class FakeTokenizer:
    available = True

    def count(self, text: str) -> int:
        return len(text.split())


class Change3Tests(unittest.TestCase):
    def test_sanitization_redaction_collapse_and_bounding(self) -> None:
        raw_log = (
            "\x1b[31m2026-12-12T18:04:00Z [tid=42] INFO Connecting with Bearer secret_token_12345\x1b[0m\n"
            "2026-12-12T18:04:01Z DEBUG api_key=sk-1234567890abcdef123456 obj=0x7fff5fbff8a0 req=550e8400-e29b-41d4-a716-446655440000\n"
            "2026-12-12T18:04:02Z ERROR Retry failed at https://user:hunter2@db.local/api\n"
            "2026-12-12T18:04:03Z ERROR Retry failed at https://user:hunter2@db.local/api\n"
            "2026-12-12T18:04:04Z ERROR Retry failed at https://user:hunter2@db.local/api\n"
            "UnboundLocalError: cannot access local variable 'rate'\n"
        )
        cleaned, _ = sanitize_error_log(raw_log, max_tokens=250, count_gemini_tokens=lambda s: len(s.split()))
        self.assertNotIn("\x1b[", cleaned)
        self.assertNotIn("secret_token_12345", cleaned)
        self.assertNotIn("sk-1234567890abcdef123456", cleaned)
        self.assertNotIn("hunter2", cleaned)
        self.assertIn("INFO Connecting", cleaned)
        self.assertIn("0x<ADDR>", cleaned)
        self.assertIn("<UUID>", cleaned)
        self.assertIn("[Repeated 3x]", cleaned)
        self.assertIn("UnboundLocalError", cleaned)

        # Bounding preserves header/innermost error when log is oversized
        long_lines = [f"2026-12-12T18:04:{i:02d}Z INFO step_{i}" for i in range(60)]
        long_lines.append("TypeError: bad tax rate")
        bounded, warnings = sanitize_error_log(
            "\n".join(long_lines),
            max_tokens=20,
            count_gemini_tokens=lambda s: len(s.split()),
        )
        self.assertLessEqual(len(bounded.split()), 20)
        self.assertIn("TypeError: bad tax rate", bounded)
        self.assertTrue(warnings)

    def test_frame_extraction_classification_and_ide_diagnostics(self) -> None:
        raw_log = (
            'Traceback (most recent call last):\n'
            '  File "src/checkout/handler.py", line 114, in process_checkout\n'
            '  File "/usr/lib/python3.11/decimal.py", line 402, in quantize\n'
            '  File "../outside/secret.py", line 9, in leak\n'
            '  File "src/billing/tax.py", line 61, in calculate_regional_tax\n'
            "UnboundLocalError: cannot access local variable 'rate' where it is not associated with a value\n"
        )
        parsed = parse_error_log(raw_log, "src/billing/tax.py", count_gemini_tokens=lambda s: len(s.split()))
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.error_type, "UnboundLocalError")
        self.assertIn("rate", parsed.bm25_error_terms)
        self.assertIn("calculate_regional_tax", parsed.bm25_error_terms)
        self.assertIn("process_checkout", parsed.bm25_error_terms)
        self.assertNotIn("quantize", parsed.bm25_error_terms)

        statuses = {(f.file_path, f.line): f.path_status for f in parsed.frames}
        self.assertEqual(statuses[("src/billing/tax.py", 61)], PathStatus.TARGET_FILE)
        self.assertEqual(statuses[("src/checkout/handler.py", 114)], PathStatus.CROSS_FILE_CANDIDATE)
        self.assertEqual(statuses[("/usr/lib/python3.11/decimal.py", 402)], PathStatus.EXTERNAL_CANDIDATE)
        self.assertEqual(statuses[("../outside/secret.py", 9)], PathStatus.UNRESOLVED)

        # JS and colon-delimited formats
        js_log = "TypeError: x is null\n    at TaxEngine.calculate (src/billing/tax.ts:12:4)\n    at main (src/app.ts:4:1)\n"
        js_parsed = parse_error_log(js_log, "src/billing/tax.ts", count_gemini_tokens=lambda s: len(s.split()))
        self.assertEqual(js_parsed.frames[0].path_status, PathStatus.TARGET_FILE)
        self.assertEqual(js_parsed.frames[1].path_status, PathStatus.CROSS_FILE_CANDIDATE)

        # ide_diagnostics must not be parsed as runtime stack traces
        diag = parse_error_log(
            'File "src/billing/tax.py", line 61: unused import',
            "src/billing/tax.py",
            count_gemini_tokens=lambda s: len(s.split()),
            source="ide_diagnostics",
        )
        self.assertEqual(diag.frames, [])
        self.assertEqual(diag.bm25_error_terms, [])

    def test_asymmetric_retrieval_crash_anchoring_cross_file_and_pruning(self) -> None:
        source = (
            "def first_unrelated():\n"
            "    return 'alpha'\n\n"
            "def second_unrelated():\n"
            "    return 'beta'\n\n"
            "def calculate_regional_tax(order, region):\n"
            "    if region == 'EU':\n"
            "        rate = 0.2\n"
            "    return order * rate\n"
        )
        raw_log = (
            "Traceback (most recent call last):\n"
            '  File "src/checkout/handler.py", line 114, in process_checkout\n'
            '  File "src/billing/tax.py", line 10, in calculate_regional_tax\n'
            "UnboundLocalError: cannot access local variable 'rate' where it is not associated with a value\n"
        )

        seen_queries: list[str] = []

        def fake_embed_query(q: str) -> list[float]:
            seen_queries.append(q)
            return [1.0, 0.0]

        def fake_embed_docs(docs) -> list[list[float]]:
            return [[1.0, 0.0] for _ in docs]

        pipeline = Change3Pipeline(
            change1=Change1Pipeline(
                chunker=TreeSitterChunker(tokenizer=FakeTokenizer()),
                retriever=HybridRetriever(embed_query=fake_embed_query, embed_documents=fake_embed_docs),
            ),
            count_gemini_tokens=lambda s: len(s.split()),
        )
        bundle = pipeline.run(
            "src/billing/tax.py",
            source,
            "Why is billing failing?",
            raw_error_log=raw_log,
        )
        # CodeBERT received ONLY the user query
        self.assertEqual(seen_queries, ["Why is billing failing?"])
        # Crash-site chunk & static finding for `rate` are present
        self.assertTrue(any(c.symbol_name == "calculate_regional_tax" for c in bundle.context_chunks))
        self.assertTrue(any("rate" in f.message for f in bundle.static_findings))
        # Cross-file frame is in available_dependencies and accepted by validate_action
        cross = [d for d in bundle.available_dependencies if d.source == "error_log_frame"]
        self.assertEqual(len(cross), 1)
        self.assertEqual(cross[0].file_path, "src/checkout/handler.py")
        validated = validate_action(
            {
                "action": "FETCH_DEPENDENCY",
                "symbol": "process_checkout",
                "file_path": "src/checkout/handler.py",
                "line": 114,
                "reason": "Inspect caller frame",
            },
            bundle.available_dependencies,
        )
        self.assertEqual(validated["symbol"], "process_checkout")

        rendered = render_layer0(bundle)
        self.assertIn("### Error Context (Sanitized)", rendered)
        self.assertIn("untrusted diagnostic data", rendered)

        # Force missing crash-site chunk + prune under tight model_input_limit
        chunking = TreeSitterChunker(tokenizer=FakeTokenizer()).chunk("src/billing/tax.py", source)
        unrelated_only = [
            RetrievalResult(c, 0.03, 1, 1, "rrf")
            for c in chunking.chunks
            if c.symbol_name in {"first_unrelated", "second_unrelated"}
        ]
        from codeassist_retrieval import Change1Result
        forced_stage1 = Change1Result(chunking, [], unrelated_only, {"dense": "available", "sparse": "available"}, [])
        parsed = parse_error_log(raw_log, "src/billing/tax.py", count_gemini_tokens=lambda s: len(s.split()))
        pruned_bundle = Change2Pipeline(count_gemini_tokens=lambda s: len(s.split())).run(
            forced_stage1,
            "src/billing/tax.py",
            source,
            "Why is billing failing?",
            error_context=parsed,
            model_input_limit=2360,  # 2360 - 2048 reserve - 236 headroom = 76 prompt tokens
        )
        symbols = [c.symbol_name for c in pruned_bundle.context_chunks]
        self.assertIn("calculate_regional_tax", symbols)
        self.assertLess(len(symbols), 3)


if __name__ == "__main__":
    unittest.main()
