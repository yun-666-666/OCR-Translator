import unittest

from tools.benchmark_custom_ai_translation import (
    profile_public_metadata,
    summarize,
    usage_value,
)


class CustomAITranslationBenchmarkTests(unittest.TestCase):
    def test_profile_metadata_never_contains_credentials(self):
        metadata = profile_public_metadata(
            {
                "name": "test",
                "model": "gpt-test",
                "base_url": "https://relay.example/v1",
                "api_key": "secret",
                "api_key_ref": "credential-ref",
            }
        )

        self.assertEqual(metadata["host"], "relay.example")
        self.assertNotIn("api_key", metadata)
        self.assertNotIn("api_key_ref", metadata)

    def test_usage_value_accepts_chat_and_responses_names(self):
        self.assertEqual(usage_value({"prompt_tokens": 12}, "input_tokens", "prompt_tokens"), 12)
        self.assertEqual(usage_value({"input_tokens": 14}, "input_tokens", "prompt_tokens"), 14)

    def test_summary_aggregates_quality_and_latency(self):
        records = [
            {
                "seconds": 1.0,
                "char2_f1": 0.8,
                "term_pass": True,
                "protected_pass": True,
                "combined": 0.9,
                "input_tokens": 10,
                "output_tokens": 4,
            },
            {
                "seconds": 2.0,
                "char2_f1": 0.6,
                "term_pass": False,
                "protected_pass": True,
                "combined": 0.7,
                "input_tokens": 12,
                "output_tokens": 6,
            },
        ]

        summary = summarize(records)

        self.assertEqual(summary["median_seconds"], 1.5)
        self.assertEqual(summary["term_pass_rate"], 0.5)
        self.assertEqual(summary["protected_pass_rate"], 1.0)
        self.assertAlmostEqual(summary["combined_quality"], 0.8)


if __name__ == "__main__":
    unittest.main()
