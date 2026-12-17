from __future__ import annotations

import unittest

from codeassist_retrieval import (
    ActionValidationError,
    Change1Pipeline,
    Change2Pipeline,
    ChunkType,
    CodeBertTokenCounter,
    DependencyCandidate,
    DependencyType,
    HuggingFaceSpaceEmbedder,
    HybridRetriever,
    TreeSitterChunker,
    action_schema,
    check_full_prompt_budget,
    embedding_text,
    render_layer0,
    resolve_same_file_dependency,
    validate_action,
    validate_action_with_retry,
)
from codeassist_retrieval.analysis.syntax_analysis import analyze_source


class FakeTokenizer:
    """Deterministic whitespace/punctuation token counter for fast unit tests."""

    available = True

    def count(self, text: str) -> int:
        return len(text.split())


class Change1Tests(unittest.TestCase):
    def test_all_seven_chunk_types_and_leading_comments_python(self) -> None:
        source = (
            '"""Module docstring for billing."""\n'
            "\n"
            "import os\n"
            "from decimal import Decimal\n"
            "\n"
            "EU_VAT_ZONES = {'DE', 'FR'}\n"
            "DEFAULT_TAX = Decimal('0.00')\n"
            "\n"
            "# Leading helper comment\n"
            "def helper(x):\n"
            "    return x + 1\n"
            "\n"
            "class TaxEngine:\n"
            "    def calc(self, amount):\n"
            "        return amount\n"
            "\n"
            "__all__ = ['TaxEngine', 'helper']\n"
            "\n"
            "engine = TaxEngine()\n"
        )
        chunker = TreeSitterChunker(tokenizer=FakeTokenizer())
        result = chunker.chunk("./src/billing/tax.py", source)
        self.assertTrue(result.parser_used)
        self.assertEqual(result.language, "python")
        self.assertEqual(chunker.grammar_status["python"], "parsed")

        kinds = [c.chunk_type for c in result.chunks]
        self.assertIn(ChunkType.HEADER, kinds)
        self.assertIn(ChunkType.IMPORTS, kinds)
        self.assertIn(ChunkType.TYPES_CONST, kinds)
        self.assertIn(ChunkType.FUNCTION, kinds)
        self.assertIn(ChunkType.CLASS, kinds)
        self.assertIn(ChunkType.EXPORT, kinds)
        self.assertIn(ChunkType.LINE, kinds)

        imports_chunks = [c for c in result.chunks if c.chunk_type == ChunkType.IMPORTS]
        self.assertEqual(len(imports_chunks), 1)
        self.assertIn("import os", imports_chunks[0].raw_code)
        self.assertIn("from decimal import Decimal", imports_chunks[0].raw_code)

        fn_chunk = next(c for c in result.chunks if c.symbol_name == "helper")
        self.assertEqual(fn_chunk.start_line, 9)
        self.assertTrue(fn_chunk.raw_code.startswith("# Leading helper comment\ndef helper(x):"))
        self.assertEqual(fn_chunk.signature, "def helper(x):")
        self.assertIsNone(fn_chunk.enclosing_scope)

        cls_chunk = next(c for c in result.chunks if c.chunk_type == ChunkType.CLASS)
        self.assertEqual(cls_chunk.symbol_name, "TaxEngine")
        self.assertIsNone(cls_chunk.enclosing_scope)

    def test_multi_language_parsing_and_fallbacks(self) -> None:
        samples = [
            ("app.js", "import { x } from './x.js';\nexport function run() { return x; }\n", "javascript"),
            ("types.ts", "interface Item { id: string; }\nexport const run = (a: number) => a;\n", "typescript"),
            ("main.go", "package main\nimport \"fmt\"\nfunc main() { fmt.Println(1) }\n", "go"),
            ("App.java", "package demo;\nimport java.util.List;\nclass App { int f() { return 1; } }\n", "java"),
            ("lib.rs", "use std::io;\nstruct S { x: i32 }\nfn run() -> i32 { 1 }\n", "rust"),
            ("main.c", "#include <stdio.h>\n#define LIMIT 10\nint main() { return 0; }\n", "c"),
        ]
        chunker = TreeSitterChunker(tokenizer=FakeTokenizer())
        for path, code, expected_lang in samples:
            res = chunker.chunk(path, code)
            self.assertTrue(res.parser_used, msg=f"Failed parsing {path}: {res.warning}")
            self.assertEqual(res.language, expected_lang)
        java_res = chunker.chunk("App.java", samples[3][1])
        self.assertEqual(java_res.chunks[0].chunk_type, ChunkType.HEADER)

        broken = chunker.chunk("broken.py", "def bad(:\n    pass\n")
        self.assertFalse(broken.parser_used)
        self.assertEqual(chunker.grammar_status["python"], "parse_error")
        self.assertTrue(broken.chunks)

        unknown = chunker.chunk("notes", "hello world\n")
        self.assertFalse(unknown.parser_used)
        self.assertEqual(unknown.language, "unknown")

    def test_splitting_overlap_small_tail_and_comment_invariant_ast_hash(self) -> None:
        lines = ["def big(a, b):"]
        for i in range(1, 18):
            lines.append(f"    v{i} = a + b + {i}")
        lines.append("    return v17")
        source_a = "\n".join(lines) + "\n"
        lines_with_comment = lines[:5] + ["    # comment only edit"] + lines[5:]
        source_b = "\n".join(lines_with_comment) + "\n"

        chunker = TreeSitterChunker(tokenizer=FakeTokenizer(), max_chunk_tokens=30, min_tail_tokens=12, overlap_lines=2)
        res_a = chunker.chunk("mod.py", source_a)
        res_b = chunker.chunk("mod.py", source_b)

        parts_a = [c for c in res_a.chunks if c.chunk_type == ChunkType.FUNCTION]
        self.assertGreater(len(parts_a), 1)
        self.assertEqual(parts_a[0].part_index, 1)
        self.assertEqual(parts_a[0].total_parts, len(parts_a))
        self.assertEqual(parts_a[0].parent_chunk_id, parts_a[1].parent_chunk_id)
        # Verify 2-line overlap without injecting synthetic signature into raw_code
        self.assertEqual(parts_a[1].start_line, parts_a[0].end_line - 1)
        self.assertNotIn("def big", parts_a[1].raw_code)
        self.assertIn("signature:def big(a, b):", embedding_text(parts_a[1]))

        parts_b = [c for c in res_b.chunks if c.chunk_type == ChunkType.FUNCTION]
        self.assertEqual(parts_a[0].ast_hash, parts_b[0].ast_hash)

    def test_exact_codebert_tokenizer_if_cached(self) -> None:
        counter = CodeBertTokenCounter()
        if not counter.load():
            self.skipTest("CodeBERT tokenizer not cached locally")
        self.assertGreaterEqual(counter.count("def f(): return 1"), 4)

    def test_embedder_rejects_oversized_input_with_tokenizer(self) -> None:
        embedder = HuggingFaceSpaceEmbedder(
            endpoint="http://localhost:9999/embed",
            token_counter=FakeTokenizer(),
            max_tokens=5,
        )
        with self.assertRaises(ValueError):
            embedder.embed("one two three four five six")

    def test_hybrid_retrieval_anchors_query_only_dense_rrf_and_fallbacks(self) -> None:
        source = (
            "import decimal\n\n"
            "def unrelated():\n"
            "    return 1\n\n"
            "def calculate_regional_tax(order, region):\n"
            "    EU_VAT_ZONES = {'FR', 'DE'}\n"
            "    if region in EU_VAT_ZONES:\n"
            "        rate = 0.2\n"
            "    return order * rate\n"
        )
        chunker = TreeSitterChunker(tokenizer=FakeTokenizer())
        chunking = chunker.chunk("src/tax.py", source)

        seen_queries: list[str] = []
        seen_docs: list[str] = []

        def fake_embed_query(q: str) -> list[float]:
            seen_queries.append(q)
            return [1.0, 0.0]

        def fake_embed_docs(docs) -> list[list[float]]:
            seen_docs.extend(docs)
            return [[0.1, 0.9] if "unrelated" in d else [0.95, 0.05] for d in docs]

        retriever = HybridRetriever(embed_query=fake_embed_query, embed_documents=fake_embed_docs)
        results = retriever.retrieve(
            "Why does tax fail?",
            chunking.chunks,
            error_terms=["UnboundLocalError", "calculate_regional_tax", "rate"],
        )
        self.assertEqual(seen_queries, ["Why does tax fail?"])
        self.assertTrue(all("import decimal" not in d for d in seen_docs))
        self.assertEqual(len(retriever.anchor_chunks), 1)
        self.assertEqual(retriever.anchor_chunks[0].chunk_type, ChunkType.IMPORTS)
        self.assertEqual(results[0].chunk.symbol_name, "calculate_regional_tax")
        self.assertEqual(results[0].source, "rrf")
        self.assertEqual(retriever.last_status, {"dense": "available", "sparse": "available"})

        # Dense unavailable -> BM25-only without RRF scores
        bm25_only = HybridRetriever(embed_query=None, embed_documents=None)
        res_bm25 = bm25_only.retrieve("unrelated", chunking.chunks)
        self.assertEqual(res_bm25[0].source, "bm25")
        self.assertIsNone(res_bm25[0].score)

        # Both miss -> source_fallback honors containing focus_line
        res_fallback = bm25_only.retrieve("nonexistent_token_xyz", chunking.chunks, focus_line=9)
        self.assertEqual(res_fallback[0].source, "source_fallback")
        self.assertEqual(res_fallback[0].chunk.symbol_name, "calculate_regional_tax")


class Change2Tests(unittest.TestCase):
    def test_cfg_if_elif_else_and_loop_no_false_positives(self) -> None:
        safe_code = (
            "def summarize(items, flag):\n"
            "    total = 0\n"
            "    for x in items:\n"
            "        if flag == 1:\n"
            "            step = x\n"
            "        elif flag == 2:\n"
            "            step = x * 2\n"
            "        else:\n"
            "            step = 0\n"
            "        total += step\n"
            "    return total\n"
        )
        _, findings, warning = analyze_source(safe_code, "a.py", "python", [(1, 11)])
        self.assertIsNone(warning)
        self.assertEqual(findings, [])

        unsafe_code = (
            "def summarize(flag):\n"
            "    if flag == 1:\n"
            "        rate = 0.2\n"
            "    elif flag == 2:\n"
            "        rate = 0.1\n"
            "    return rate\n"
        )
        _, findings_unsafe, _ = analyze_source(unsafe_code, "a.py", "python", [(1, 6)])
        self.assertTrue(any(f.code == "possible_uninitialized_read" and "rate" in f.message for f in findings_unsafe))

    def test_dominators_guard_bypass_and_postdominators_cleanup(self) -> None:
        guarded = (
            "def save_guarded(is_authorized, db, rec):\n"
            "    if not is_authorized:\n"
            "        return\n"
            "    db.write(rec)\n"
        )
        _, guarded_findings, _ = analyze_source(guarded, "auth.py", "python", [(1, 4)])
        self.assertFalse(any(f.code == "guard_bypass" for f in guarded_findings))

        unguarded = (
            "def save_unguarded(is_authorized, db, rec):\n"
            "    if is_authorized:\n"
            "        log('ok')\n"
            "    db.write(rec)\n"
        )
        _, unguarded_findings, _ = analyze_source(unguarded, "auth.py", "python", [(1, 4)])
        self.assertTrue(any(f.code == "guard_bypass" for f in unguarded_findings))

        cleanup_ok = (
            "def read_safe(path):\n"
            "    f = open(path)\n"
            "    try:\n"
            "        return f.read()\n"
            "    finally:\n"
            "        f.close()\n"
        )
        _, cleanup_ok_findings, _ = analyze_source(cleanup_ok, "io.py", "python", [(1, 6)])
        self.assertFalse(any(f.code == "possible_resource_cleanup_omission" for f in cleanup_ok_findings))

        cleanup_leak = (
            "def read_leak(path, fast):\n"
            "    f = open(path)\n"
            "    if fast:\n"
            "        return ''\n"
            "    data = f.read()\n"
            "    f.close()\n"
            "    return data\n"
        )
        _, cleanup_leak_findings, _ = analyze_source(cleanup_leak, "io.py", "python", [(1, 7)])
        self.assertTrue(any(f.code == "possible_resource_cleanup_omission" for f in cleanup_leak_findings))

    def test_sibling_stitching_eager_deps_relative_imports_and_layer0(self) -> None:
        source = (
            "from .rules import calculate_tax\n"
            "from decimal import Decimal\n\n"
            "EU_VAT = {'FR', 'DE'}\n\n"
            "def big_helper(x):\n"
            "    a = x + 1\n"
            "    b = a + 2\n"
            "    c = b + 3\n"
            "    d = c + 4\n"
            "    e = d + 5\n"
            "    return e\n\n"
            "def process_order(order, region):\n"
            "    rate = Decimal('0.10')\n"
            "    if region in EU_VAT:\n"
            "        base = calculate_tax(order)\n"
            "    else:\n"
            "        base = order\n"
            "    extra = big_helper(base)\n"
            "    return extra * rate\n"
        )
        chunker = TreeSitterChunker(tokenizer=FakeTokenizer(), max_chunk_tokens=18, min_tail_tokens=5, overlap_lines=2)
        pipeline1 = Change1Pipeline(
            chunker=chunker,
            retriever=HybridRetriever(embed_query=None, embed_documents=None),
        )
        # Query targets the tail of process_order which uses `rate` defined in p1
        stage1 = pipeline1.run("./src/billing/tax.py", source, "extra rate big_helper")

        # Verify process_order was split into multiple parts, then simulate retrieving only the final part
        all_process_parts = [c for c in stage1.chunking.chunks if c.symbol_name == "process_order"]
        self.assertGreater(len(all_process_parts), 1)
        last_part = max(all_process_parts, key=lambda c: c.part_index)
        from codeassist_retrieval import RetrievalResult
        stage1.candidates = [RetrievalResult(last_part, None, None, 1, "bm25")]

        stage2 = Change2Pipeline(count_gemini_tokens=lambda s: len(s.split())).run(
            stage1,
            "./src/billing/tax.py",
            source,
            "Why does extra * rate fail?",
        )

        # Sibling part defining `rate` should be stitched without duplicating overlap lines
        self.assertTrue(stage2.stitched_views)
        stitched_ids = stage2.stitched_views[0].chunk_ids
        self.assertGreaterEqual(len(stitched_ids), 2)

        # big_helper is split or > 1 chunk/budgeted, EU_VAT is small same-file dep if referenced in retrieved part
        dep_symbols = {c.symbol: c for c in stage2.available_dependencies}
        eager_symbols = {c.symbol_name for c in stage2.eager_dependencies}
        self.assertTrue("big_helper" in dep_symbols or "big_helper" in eager_symbols)
        self.assertIn("calculate_tax", dep_symbols)
        self.assertEqual(dep_symbols["calculate_tax"].dependency_type, DependencyType.CROSS_FILE)
        self.assertEqual(dep_symbols["calculate_tax"].file_path, "src/billing/rules.py")
        self.assertTrue(dep_symbols["calculate_tax"].fetchable)

        self.assertIn("Decimal", dep_symbols)
        self.assertEqual(dep_symbols["Decimal"].dependency_type, DependencyType.IMPORT_REFERENCE)
        self.assertFalse(dep_symbols["Decimal"].fetchable)

        rendered = render_layer0(stage2)
        self.assertIn("### Stitched Sibling View", rendered)
        self.assertNotIn("BasicBlock", rendered)

    def test_cursor_focus_hint_tie_breaker(self) -> None:
        source = (
            "def first_fn():\n"
            "    return 1\n\n"
            "def second_fn():\n"
            "    return 2\n"
        )
        pipeline1 = Change1Pipeline(
            chunker=TreeSitterChunker(tokenizer=FakeTokenizer()),
            retriever=HybridRetriever(embed_query=None, embed_documents=None),
        )
        stage1 = pipeline1.run("app.py", source, "nonexistent_query_xyz")
        stage2 = Change2Pipeline().run(stage1, "app.py", source, "nonexistent_query_xyz", cursor_line=5)
        self.assertEqual(stage2.retrieved_chunks[0].symbol_name, "second_fn")

    def test_action_validation_retry_resolution_and_prompt_budget(self) -> None:
        candidates = [
            DependencyCandidate(
                symbol="lookup_tax_record",
                file_path="src/billing/tax.py",
                line=101,
                dependency_type=DependencyType.SAME_FILE,
                reason="Deferred same-file helper",
                fetchable=True,
            ),
            DependencyCandidate(
                symbol="calculate_tax",
                file_path="src/billing/rules.py",
                line=None,
                dependency_type=DependencyType.CROSS_FILE,
                reason="Relative import",
                fetchable=True,
            ),
            DependencyCandidate(
                symbol="ambig",
                file_path="src/billing/tax.py",
                line=None,
                dependency_type=DependencyType.SAME_FILE,
                reason="Ambiguous",
                fetchable=False,
                ambiguous=True,
            ),
        ]

        valid = validate_action(
            {
                "action": "FETCH_DEPENDENCY",
                "symbol": "lookup_tax_record",
                "file_path": "src/billing/tax.py",
                "line": 101,
                "reason": "Inspect record lookup",
            },
            candidates,
        )
        self.assertEqual(valid["symbol"], "lookup_tax_record")

        # Reject extra fields, unknown symbols, traversal paths, and exceeding MAX_HOPS
        with self.assertRaises(ActionValidationError):
            validate_action({"action": "REPORT_NO_BUG", "summary": "ok", "extra": 1}, candidates)
        with self.assertRaises(ActionValidationError):
            validate_action(
                {"action": "FETCH_DEPENDENCY", "symbol": "ambig", "file_path": "src/billing/tax.py", "line": None, "reason": "x"},
                candidates,
            )
        with self.assertRaises(ActionValidationError):
            validate_action(
                {"action": "FETCH_DEPENDENCY", "symbol": "lookup_tax_record", "file_path": "../secret.py", "line": 101, "reason": "x"},
                candidates,
            )
        with self.assertRaises(ActionValidationError):
            validate_action(
                {"action": "FETCH_DEPENDENCY", "symbol": "lookup_tax_record", "file_path": "src/billing/tax.py", "line": 101, "reason": "x"},
                candidates,
                hops_used=10,
            )

        # Retry callback succeeds once, or stops safely as ANALYSIS_INCOMPLETE
        retried = validate_action_with_retry(
            {"action": "FETCH_DEPENDENCY", "symbol": "wrong", "file_path": "src/billing/tax.py", "line": 1, "reason": "x"},
            candidates,
            retry_callback=lambda err, deps, schema: {
                "action": "FETCH_DEPENDENCY",
                "symbol": "calculate_tax",
                "file_path": "src/billing/rules.py",
                "line": None,
                "reason": "Valid cross-file relative import",
            },
        )
        self.assertEqual(retried["symbol"], "calculate_tax")

        stopped = validate_action_with_retry(
            {"action": "BOGUS"},
            candidates,
            retry_callback=lambda err, deps, schema: {"action": "BOGUS_AGAIN"},
        )
        self.assertEqual(stopped["action"], "ANALYSIS_INCOMPLETE")

        # Action schema has additionalProperties: False on every variant
        schema = action_schema(require_step_summary=True)
        self.assertEqual(len(schema["oneOf"]), 4)
        for variant in schema["oneOf"]:
            self.assertFalse(variant["additionalProperties"])
            self.assertIn("step_summary", variant["required"])

        # Prompt budget check
        budget_ok = check_full_prompt_budget("hello world", lambda s: 1000, model_input_limit=10000)
        self.assertTrue(budget_ok.fits)
        budget_fail = check_full_prompt_budget("hello world", lambda s: 8000, model_input_limit=10000)
        self.assertFalse(budget_fail.fits)

        # Same-file resolution
        chunking = TreeSitterChunker(tokenizer=FakeTokenizer()).chunk(
            "src/billing/tax.py",
            "def helper():\n    return 1\n",
        )
        resolved = resolve_same_file_dependency(
            DependencyCandidate("helper", "src/billing/tax.py", 1, DependencyType.SAME_FILE, "test", True),
            chunking.chunks,
        )
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved[0].symbol_name, "helper")


if __name__ == "__main__":
    unittest.main()
