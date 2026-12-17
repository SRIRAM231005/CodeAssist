from __future__ import annotations

import unittest

from google.genai.errors import ClientError

from codeassist_retrieval.server.gemini_client import GeminiClientAdapter, GeminiSchemaComplexityError


class FakeModels:
    def __init__(self, response=None, error=None, generation_response=None):
        self.response = response
        self.error = error
        self.call = None
        self.generation_response = generation_response or type("GenerationResponse", (), {"text": "{}"})()
        self.generation_call = None

    def count_tokens(self, **kwargs):
        self.call = kwargs
        if self.error:
            raise self.error
        return self.response

    def generate_content(self, **kwargs):
        self.generation_call = kwargs
        if self.error:
            raise self.error
        return self.generation_response


class FakeClient:
    def __init__(self, models):
        self.models = models


def make_adapter(models: FakeModels) -> GeminiClientAdapter:
    adapter = GeminiClientAdapter.__new__(GeminiClientAdapter)
    adapter.model = "gemini-3.8-flash"
    adapter._api_key = "secret-key-value"
    adapter._client = FakeClient(models)
    return adapter


class GeminiClientTests(unittest.TestCase):
    def test_count_tokens_uses_selected_model_and_documented_contents_argument(self) -> None:
        models = FakeModels(response=type("CountResponse", (), {"total_tokens": 23})())
        adapter = make_adapter(models)

        self.assertEqual(adapter.count_tokens("prompt text"), 23)
        self.assertEqual(models.call, {"model": "gemini-3.8-flash", "contents": "prompt text"})

    def test_count_tokens_preserves_safe_provider_diagnostics_and_redacts_key(self) -> None:
        error = ClientError(400, {
            "status": "INVALID_ARGUMENT",
            "message": "Request rejected: key=secret-key-value is invalid for this request.",
            "details": "private response details",
        })
        adapter = make_adapter(FakeModels(error=error))

        with self.assertRaises(RuntimeError) as caught:
            adapter.count_tokens("prompt text")

        message = str(caught.exception)
        self.assertIn("gemini-3.8-flash", message)
        self.assertIn("HTTP 400", message)
        self.assertIn("INVALID_ARGUMENT", message)
        self.assertIn("Request rejected", message)
        self.assertNotIn("secret-key-value", message)
        self.assertNotIn("private response details", message)

    def test_generate_action_uses_compact_schema_when_provided(self) -> None:
        models = FakeModels(generation_response=type("GenerationResponse", (), {"text": '{"action":"REPORT_NO_BUG"}'})())
        adapter = make_adapter(models)
        schema = {"type": "object", "additionalProperties": False}

        self.assertEqual(adapter.generate_action("prompt", schema), {"action": "REPORT_NO_BUG"})
        config = models.generation_call["config"]
        self.assertEqual(config.response_mime_type, "application/json")
        self.assertEqual(config.max_output_tokens, 2048)
        self.assertEqual(config.response_json_schema, schema)
        self.assertEqual(models.generation_call["model"], "gemini-3.8-flash")

    def test_generate_action_can_fall_back_to_json_mode_without_schema(self) -> None:
        models = FakeModels()
        adapter = make_adapter(models)

        self.assertEqual(adapter.generate_action("prompt", None), {})
        config = models.generation_call["config"]
        self.assertEqual(config.response_mime_type, "application/json")
        self.assertEqual(config.max_output_tokens, 2048)
        self.assertIsNone(config.response_json_schema)

    def test_generate_action_classifies_only_schema_complexity_rejection(self) -> None:
        schema_error = ClientError(400, {
            "status": "INVALID_ARGUMENT",
            "message": "The specified schema produces a constraint that has too many states for serving.",
        })
        adapter = make_adapter(FakeModels(error=schema_error))
        with self.assertRaises(GeminiSchemaComplexityError) as caught:
            adapter.generate_action("prompt", {"type": "object"})
        self.assertTrue(caught.exception.schema_complexity_rejected)
        self.assertEqual(caught.exception.provider_call_count, 1)

        unrelated_error = ClientError(400, {
            "status": "INVALID_ARGUMENT",
            "message": "The request contains an unrelated invalid argument.",
        })
        adapter = make_adapter(FakeModels(error=unrelated_error))
        with self.assertRaisesRegex(RuntimeError, "Gemini generation failed") as unrelated:
            adapter.generate_action("prompt", {"type": "object"})
        self.assertNotIsInstance(unrelated.exception, GeminiSchemaComplexityError)

    def test_generate_action_rejects_duplicate_json_keys(self) -> None:
        models = FakeModels(
            generation_response=type("GenerationResponse", (), {"text": '{"action":"REPORT_BUG","action":"REPORT_NO_BUG"}'})()
        )
        adapter = make_adapter(models)
        with self.assertRaisesRegex(RuntimeError, "duplicate key 'action'"):
            adapter.generate_action("prompt", None)


if __name__ == "__main__":
    unittest.main()
