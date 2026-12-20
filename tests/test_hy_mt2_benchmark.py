import unittest
from unittest.mock import patch

from tools.benchmark_hy_mt2 import (
    DEFAULT_CORPUS,
    PROTECTED_TOKEN_RE,
    ROOT,
    build_payload,
    build_prompt,
    load_corpus,
    run_profiles_interleaved,
    terminology_hints,
    repair_chinese_placeholder_units,
    repair_protected_tokens,
)


class HyMt2BenchmarkTests(unittest.TestCase):
    def test_holdout_corpus_is_frozen_and_disjoint_from_development(self):
        development = load_corpus(DEFAULT_CORPUS)
        holdout = load_corpus(ROOT / "benchmarks" / "hy_mt2_en_zh_game_holdout.jsonl")

        self.assertEqual(len(holdout), 30)
        self.assertTrue(
            {sample["id"] for sample in development}.isdisjoint(
                sample["id"] for sample in holdout
            )
        )
        self.assertTrue(
            {sample["source"] for sample in development}.isdisjoint(
                sample["source"] for sample in holdout
            )
        )

    def test_optimized_payload_uses_deterministic_user_only_generation(self):
        payload, protected = build_payload(
            "hy-mt2-1.8b-q8",
            "Damage: {damage}",
            "optimized",
        )

        self.assertEqual([message["role"] for message in payload["messages"]], ["user"])
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(payload["top_k"], 1)
        self.assertEqual(payload["top_p"], 1.0)
        self.assertEqual(protected, [])

    def test_compact_prompt_is_shorter_and_keeps_required_contract(self):
        source = "Damage: {damage} / Cooldown: {seconds}s"

        optimized = build_prompt(source, False, "optimized")
        compact = build_prompt(source, False, "compact")

        self.assertLess(len(compact), len(optimized))
        self.assertIn("只输出译文", compact)
        self.assertIn("保留占位符", compact)
        self.assertIn(source, compact)

    def test_minimal_profile_remains_deterministic(self):
        payload, protected = build_payload(
            "hy-mt2-1.8b-q8",
            "New Game",
            "minimal",
        )

        self.assertEqual(payload["messages"][0]["role"], "user")
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(payload["top_k"], 1)
        self.assertEqual(protected, [])

    def test_expanded_lexicon_adds_only_game_domain_terms(self):
        source = "No signal. The party has no mana."

        self.assertEqual(terminology_hints(source), [])
        self.assertEqual(
            terminology_hints(source, expanded=True),
            [("mana", "法力"), ("no signal", "无信号"), ("party", "队伍")],
        )

    def test_percentage_followed_by_word_is_not_printf_placeholder(self):
        source = "Increase movement speed by 8% for {duration}s."

        self.assertEqual(PROTECTED_TOKEN_RE.findall(source), ["{duration}"])
        self.assertEqual(
            PROTECTED_TOKEN_RE.findall("Player %s dealt %02d damage."),
            ["%s", "%02d"],
        )

    def test_interleaved_runner_alternates_profile_order(self):
        samples = [
            {"id": "one", "source": "One", "reference": "一"},
            {"id": "two", "source": "Two", "reference": "二"},
        ]
        calls = []

        def fake_run_request(
            _session,
            _endpoint,
            _model,
            sample,
            profile,
            run_number,
            _timeout,
        ):
            calls.append((sample["id"], profile))
            return {
                "run": run_number,
                "id": sample["id"],
                "seconds": 0.1,
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "char2_f1": 1.0,
                "term_pass": True,
                "protected_pass": True,
                "has_chinese": True,
                "combined": 1.0,
            }

        with patch("tools.benchmark_hy_mt2.run_request", side_effect=fake_run_request):
            results = run_profiles_interleaved(
                "http://example.test",
                "model",
                samples,
                ("optimized", "direct"),
                1,
                1.0,
            )

        self.assertEqual(
            calls,
            [
                ("one", "optimized"),
                ("one", "direct"),
                ("two", "direct"),
                ("two", "optimized"),
            ],
        )
        self.assertEqual([result["summary"]["requests"] for result in results], [2, 2])

    def test_repair_protected_tokens_restores_source_tokens_in_order(self):
        source = "Damage: {damage} / Cooldown: {seconds}s"
        translated = "伤害：{damage} / 冷却时间：{秒}秒"

        self.assertEqual(
            repair_protected_tokens(source, translated),
            "伤害：{damage} / 冷却时间：{seconds}秒",
        )

    def test_repair_leaves_mismatched_token_counts_unchanged(self):
        source = "[PLAYER] found {item}."
        translated = "玩家找到了物品。"

        self.assertEqual(repair_protected_tokens(source, translated), translated)

    def test_repair_keeps_exact_tokens_when_translation_reorders_them(self):
        source = "Revive [ALLY_NAME] within {seconds}s."
        translated = "在{seconds}秒内复活[ALLY_NAME]。"

        self.assertEqual(repair_protected_tokens(source, translated), translated)

    def test_repair_changes_only_one_unmatched_token(self):
        source = "Damage: {damage} / Cooldown: {seconds}s"
        translated = "伤害：{damage} / 冷却时间：{秒}"

        self.assertEqual(
            repair_protected_tokens(source, translated),
            "伤害：{damage} / 冷却时间：{seconds}",
        )

    def test_repair_leaves_multiple_ambiguous_tokens_unchanged(self):
        source = "{player} dealt {amount} damage."
        translated = "{玩家}造成了{数值}点伤害。"

        self.assertEqual(repair_protected_tokens(source, translated), translated)

    def test_repair_restores_chinese_unit_after_placeholder(self):
        self.assertEqual(
            repair_chinese_placeholder_units(
                "Cooldown: {seconds}s",
                "冷却时间：{seconds}",
            ),
            "冷却时间：{seconds}秒",
        )


if __name__ == "__main__":
    unittest.main()
