"""Fail-closed Stage 6D AI budget regressions."""
from __future__ import annotations

import tempfile
import json
from pathlib import Path
from unittest.mock import patch
import unittest

from studio import ai_budget, cinematic


class AIBudgetTests(unittest.TestCase):
    def test_manual_story_budget_is_preserved_and_zero_can_be_local(self):
        options = cinematic.normalize_options(cinematic.story_product_options({
            "director_budget_usd": "1.25", "ai_mode": "enabled"}))
        self.assertEqual(options["director_budget_usd"], 1.25)
        self.assertEqual(options["ai_director_output_token_limit"], 4096)
        local = cinematic.normalize_options(cinematic.story_product_options({
            "director_budget_usd": "0.00", "ai_mode": "disabled"}))
        self.assertEqual(local["director_budget_usd"], 0.0)
        self.assertEqual(local["ai_mode"], "disabled")

    def test_manual_budget_rejects_non_finite_and_negative_values(self):
        for value in ("-0.01", "NaN", "Infinity", "-Infinity"):
            with self.assertRaises(ValueError):
                cinematic.normalize_options(cinematic.story_product_options({"director_budget_usd": value}))

    def test_zero_budget_blocks_before_brain_ask_ai(self):
        with tempfile.TemporaryDirectory() as root:
            job = {"dir": root}
            options = {"ai_budget_usd": 0.0, "ai_output_token_limit": 128}
            with patch("studio.brain.ask_ai") as ask:
                with self.assertRaises(ai_budget.BudgetBlocked):
                    cinematic._ask_ai_with_budget(job, options, "director prompt", purpose="test", model="m",
                                                  images=[(b"image", "image/jpeg")])
                ask.assert_not_called()

            ledger = ai_budget.BudgetLedger(Path(root) / "ai-budget-ledger.json", 0.0)
            snapshot = ledger.snapshot()
            self.assertEqual(len(snapshot["attempts"]), 1)
            self.assertEqual(snapshot["attempts"][0]["status"], "blocked")

    def test_successful_rejected_answer_remains_in_ledger_and_cache(self):
        with tempfile.TemporaryDirectory() as root:
            ledger = ai_budget.BudgetLedger(Path(root) / "ledger.json", 1.0)
            key = ledger.request_key("p", "m", "test")
            reservation = ledger.reserve(request_key=key, purpose="test", model="m", estimated_cost_usd=0.25)
            ledger.settle(reservation["reservation_id"], status="rejected", actual_cost_usd=0.25,
                          response_hash="abc")
            snapshot = ledger.snapshot()
            self.assertEqual(snapshot["spent_usd"], 0.25)
            self.assertEqual(snapshot["attempts"][0]["status"], "rejected")
            cached = ledger.reserve(request_key=key, purpose="test", model="m", estimated_cost_usd=0.25)
            self.assertEqual(cached["status"], "cached")

    def test_budget_change_preserves_spend_and_blocks_below_spend(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "ledger.json"
            ledger = ai_budget.BudgetLedger(path, 1.0)
            key = ledger.request_key("p", "m", "test")
            reservation = ledger.reserve(request_key=key, purpose="test", model="m", estimated_cost_usd=0.4)
            ledger.settle(reservation["reservation_id"], status="success", actual_cost_usd=0.4)
            snapshot = ledger.set_budget("0.20")
            self.assertEqual(snapshot["budget_usd"], 0.2)
            self.assertEqual(snapshot["spent_usd"], 0.4)
            with self.assertRaises(ai_budget.BudgetBlocked):
                ledger.reserve(request_key="new", purpose="test", model="m", estimated_cost_usd=0.01)

    def test_truncated_provider_answer_is_paid_but_not_cached_as_success(self):
        with tempfile.TemporaryDirectory() as root:
            job = {"dir": root, "source_sha256": "sha"}
            options = {"ai_budget_usd": 0.2, "ai_output_token_limit": 128}

            def provider_answer(*_args, **kwargs):
                kwargs["audit"].update({"input_tokens": 10, "output_tokens": 20,
                                         "provider_cost_usd": 0.012, "finish_reason": "length"})
                return ({"partial": True}, "google/gemini-3.1-flash-lite", 30)

            with patch("studio.brain.ask_ai", side_effect=provider_answer):
                result = cinematic._ask_ai_with_budget(
                    job, options, "compact director", purpose="Cinematic final semantic plan",
                    model="google/gemini-3.1-flash-lite", audit={})
            self.assertTrue(result[0]["partial"])
            artifact = json.loads((Path(root) / "ai-request-director.json").read_text(encoding="utf-8"))
            ledger = ai_budget.BudgetLedger(Path(root) / "ai-budget-ledger.json", 0.2).snapshot()
            self.assertEqual(artifact["status"], "TRUNCATED")
            self.assertEqual(ledger["attempts"][0]["status"], "rejected")
            self.assertAlmostEqual(ledger["spent_usd"], 0.012, places=8)


if __name__ == "__main__":
    unittest.main()
