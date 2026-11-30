import unittest

from llm_models import (_validate_vectors, provider_config, evaluate_llm_models,
                        resolve_free_model)
from model import ALPHABET


class LLMModelTests(unittest.TestCase):
    def test_probability_vectors_are_normalized(self):
        vectors = [[1.0] * len(ALPHABET)] + [[1.0] * 10 for _ in range(6)]
        result = _validate_vectors({"vectors": vectors})
        self.assertEqual(len(result), 7)
        for vector in result:
            self.assertAlmostEqual(sum(vector), 1.0)

    def test_invalid_vector_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            _validate_vectors({"vectors": [[1.0]] * 7})

    def test_llm_evaluation_is_gracefully_unavailable_without_configuration(self):
        # Environment-dependent providers may be configured in CI; this test checks
        # the report contract without making any network calls.
        import os
        if os.getenv("OPENROUTER_API_KEY"):
            self.skipTest("LLM provider configured in this environment")
        result = evaluate_llm_models([])
        self.assertFalse(result["available"])
        self.assertIn("not configured", result["reason"])

    def test_zero_cost_mode_rejects_paid_model_ids(self):
        with self.assertRaisesRegex(ValueError, "ending in :free"):
            resolve_free_model("gpt", "openai/gpt-4.1-mini")

    def test_provider_config_uses_one_openrouter_key(self):
        import os
        from unittest.mock import patch
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}, clear=True):
            config = provider_config()
        self.assertTrue(config["gpt"]["enabled"])
        self.assertTrue(config["llama"]["enabled"])
        self.assertTrue(config["gpt"]["model"].endswith(":free"))
        self.assertTrue(config["llama"]["model"].endswith(":free"))


if __name__ == "__main__":
    unittest.main()
