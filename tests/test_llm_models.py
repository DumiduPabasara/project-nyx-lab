import os
import unittest
from unittest.mock import Mock, patch

import llm_models
from llm_models import (
    _is_free_text_chat_model,
    _validate_vectors,
    discover_family_models,
    discover_free_models,
    evaluate_llm_models,
    resolve_free_model,
)
from model import ALPHABET


def catalog_item(model_id, prompt="0", completion="0", output=("text",)):
    return {
        "id": model_id,
        "name": model_id,
        "architecture": {"output_modalities": list(output)},
        "pricing": {"prompt": prompt, "completion": completion},
    }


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

    def test_catalogue_accepts_only_free_text_models_with_zero_input_and_output_price(self):
        self.assertTrue(_is_free_text_chat_model(catalog_item("openai/gpt-oss-20b:free")))
        self.assertFalse(_is_free_text_chat_model(catalog_item("openai/gpt-oss-20b", "0", "0")))
        self.assertFalse(_is_free_text_chat_model(catalog_item("openai/gpt-oss-20b:free", "0.1", "0")))
        self.assertFalse(_is_free_text_chat_model(catalog_item("openai/gpt-oss-20b:free", "0", "0.1")))
        self.assertFalse(_is_free_text_chat_model(catalog_item("openai/gpt-oss-20b:free", output=("image",))))

    @patch("llm_models.requests.get")
    def test_discovery_filters_catalogue_and_caches(self, get):
        response = Mock()
        response.json.return_value = {"data": [
            catalog_item("meta-llama/llama-3.3-70b:free"),
            catalog_item("openai/gpt-oss-20b:free"),
            catalog_item("openai/gpt-4.1-mini", "0", "0"),
            catalog_item("other/model:free", "0.01", "0"),
        ]}
        response.raise_for_status.return_value = None
        get.return_value = response
        models = discover_free_models()
        self.assertEqual([m["id"] for m in models], [
            "meta-llama/llama-3.3-70b:free", "openai/gpt-oss-20b:free"
        ])
        discover_free_models()
        get.assert_called_once()

    @patch("llm_models.requests.get")
    def test_stale_configured_model_falls_back_only_within_same_family(self, get):
        response = Mock()
        response.json.return_value = {"data": [
            catalog_item("openai/gpt-oss-20b:free"),
            catalog_item("meta-llama/llama-3.3-70b:free"),
        ]}
        response.raise_for_status.return_value = None
        get.return_value = response
        self.assertEqual(resolve_free_model("gpt", "openai/gpt-oss-old:free"),
                         "openai/gpt-oss-20b:free")
        self.assertEqual(resolve_free_model("llama", "meta-llama/llama-old:free"),
                         "meta-llama/llama-3.3-70b:free")
        self.assertEqual(discover_family_models("gpt"), ["openai/gpt-oss-20b:free"])

    def test_zero_cost_mode_rejects_paid_model_ids(self):
        with self.assertRaisesRegex(ValueError, "ending in :free"):
            resolve_free_model("gpt", "openai/gpt-4.1-mini")

    @patch("llm_models.requests.get")
    def test_missing_gpt_or_llama_family_is_not_cross_substituted(self, get):
        response = Mock()
        response.json.return_value = {"data": [catalog_item("other/provider-model:free")]}
        response.raise_for_status.return_value = None
        get.return_value = response
        with self.assertRaisesRegex(RuntimeError, "No currently available zero-cost GPT-OSS"):
            resolve_free_model("gpt")
        with self.assertRaisesRegex(RuntimeError, "No currently available zero-cost Llama"):
            resolve_free_model("llama")

    def test_provider_config_uses_one_openrouter_key(self):
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}, clear=True):
            config = llm_models.provider_config()
        self.assertTrue(config["gpt"]["enabled"])
        self.assertTrue(config["llama"]["enabled"])

    def test_llm_evaluation_is_gracefully_unavailable_without_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            result = evaluate_llm_models([])
        self.assertFalse(result["available"])
        self.assertIn("not configured", result["reason"])


if __name__ == "__main__":
    unittest.main()
