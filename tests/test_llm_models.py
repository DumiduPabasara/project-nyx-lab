import os
import unittest
from unittest.mock import Mock, patch

import llm_models
from llm_models import (
    _is_free_text_chat_model,
    _validate_vectors,
    discover_free_models,
    discover_free_model_ids,
    evaluate_llm_models,
    predict_next,
    resolve_free_model,
)
from model import ALPHABET


def catalog_item(model_id, prompt="0", completion="0", output=("text",), name=None):
    return {
        "id": model_id,
        "name": name or model_id,
        "architecture": {"output_modalities": list(output)},
        "pricing": {"prompt": prompt, "completion": completion},
    }


def history_rows(count=400):
    return [
        {"draw_number": i + 1, "letter": ALPHABET[i % len(ALPHABET)],
         "digits": f"{i % 1000000:06d}"}
        for i in range(count)
    ]


class LLMModelTests(unittest.TestCase):
    def setUp(self):
        llm_models._CATALOG_CACHE = None

    def tearDown(self):
        llm_models._CATALOG_CACHE = None

    def test_probability_vectors_are_normalized(self):
        vectors = [[1.0] * len(ALPHABET)] + [[1.0] * 10 for _ in range(6)]
        result = _validate_vectors({"vectors": vectors})
        self.assertEqual(len(result), 7)
        for vector in result:
            self.assertAlmostEqual(sum(vector), 1.0)

    def test_invalid_vector_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            _validate_vectors({"vectors": [[1.0]] * 7})

    def test_catalogue_accepts_any_free_text_model_with_zero_input_output_price(self):
        self.assertTrue(_is_free_text_chat_model(catalog_item("provider/model-a:free")))
        self.assertTrue(_is_free_text_chat_model(catalog_item("openai/gpt-oss-20b:free")))
        self.assertFalse(_is_free_text_chat_model(catalog_item("provider/model-a", "0", "0")))
        self.assertFalse(_is_free_text_chat_model(catalog_item("provider/model-a:free", "0.1", "0")))
        self.assertFalse(_is_free_text_chat_model(catalog_item("provider/model-a:free", "0", "0.1")))
        self.assertFalse(_is_free_text_chat_model(catalog_item("provider/model-a:free", output=("image",))))

    @patch("llm_models.requests.get")
    def test_discovery_returns_all_eligible_families_and_caches(self, get):
        response = Mock()
        response.json.return_value = {"data": [
            catalog_item("meta-llama/llama-3.3:free"),
            catalog_item("openai/gpt-oss-20b:free"),
            catalog_item("google/gemma-3:free"),
            catalog_item("paid/model", "0", "0"),
            catalog_item("provider/not-free:free", "0.1", "0"),
        ]}
        response.raise_for_status.return_value = None
        get.return_value = response
        models = discover_free_models()
        ids = [m["id"] for m in models]
        self.assertEqual(ids, sorted([
            "meta-llama/llama-3.3:free",
            "openai/gpt-oss-20b:free",
            "google/gemma-3:free",
        ]))
        discover_free_models()
        get.assert_called_once()

    @patch("llm_models.requests.get")
    def test_resolve_prefers_requested_live_free_model(self, get):
        response = Mock()
        response.json.return_value = {"data": [
            catalog_item("provider/model-b:free"),
            catalog_item("provider/model-a:free"),
        ]}
        response.raise_for_status.return_value = None
        get.return_value = response
        self.assertEqual(resolve_free_model("provider/model-b:free"), "provider/model-b:free")
        self.assertEqual(resolve_free_model(), "provider/model-a:free")

    def test_paid_model_id_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "ending in :free"):
            resolve_free_model("openai/gpt-4.1-mini")

    @patch("llm_models.requests.get")
    def test_stale_model_preference_is_not_silently_replaced(self, get):
        response = Mock()
        response.json.return_value = {"data": [catalog_item("provider/model-a:free")]}
        response.raise_for_status.return_value = None
        get.return_value = response
        with self.assertRaisesRegex(RuntimeError, "not currently listed"):
            resolve_free_model("provider/stale-model:free")

    def test_evaluation_is_gracefully_unavailable_without_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            result = evaluate_llm_models([])
        self.assertFalse(result["available"])
        self.assertIn("not configured", result["reason"])

    @patch("llm_models.predict_next")
    @patch("llm_models.discover_free_models")
    def test_evaluation_benchmarks_arbitrary_free_models_and_logs_ids(self, discover, predict):
        discover.return_value = [
            {"id": "provider/a:free", "name": "A", "context_length": 1000,
             "prompt_price": "0", "completion_price": "0"},
            {"id": "provider/b:free", "name": "B", "context_length": 1000,
             "prompt_price": "0", "completion_price": "0"},
        ]
        vectors = [[1.0 / size] * size for size in llm_models.SYMBOL_SIZES]
        predict.side_effect = [(vectors, 0.1)] * 8
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test", "NYX_LLM_MAX_MODELS": "2"}, clear=True):
            result = evaluate_llm_models(history_rows(), max_cases=2)
        self.assertEqual(set(result["scores"]), {"provider/a:free", "provider/b:free"})
        self.assertEqual(len(result["model_usage"]), 8)
        self.assertTrue(all(event["model_id"] in result["scores"] for event in result["model_usage"]))

    @patch("llm_models.requests.get")
    @patch("llm_models.requests.post")
    def test_predict_logs_exact_model_and_provider_response_id(self, post, get):
        catalog = Mock()
        catalog.json.return_value = {"data": [catalog_item("provider/test:free")]}
        catalog.raise_for_status.return_value = None
        get.return_value = catalog

        vectors = [[1.0] * size for size in llm_models.SYMBOL_SIZES]
        body = {"id": "gen-123", "model": "provider/test:free",
                "choices": [{"message": {"content": json_payload(vectors)}}]}
        response = Mock()
        response.status_code = 200
        response.json.return_value = body
        response.raise_for_status.return_value = None
        post.return_value = response

        usage = []
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test"}, clear=True):
            result, elapsed = predict_next(history_rows(1), "provider/test:free", usage_log=usage)
        self.assertEqual(len(result), 7)
        self.assertEqual(usage[0]["model_id"], "provider/test:free")
        self.assertEqual(usage[0]["returned_model_id"], "provider/test:free")
        self.assertEqual(usage[0]["response_id"], "gen-123")
        self.assertEqual(usage[0]["status"], "success")


def json_payload(vectors):
    import json
    return json.dumps({"vectors": vectors})


if __name__ == "__main__":
    unittest.main()
