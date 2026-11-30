"""Fail-closed Stage 6D AI budget regressions."""
from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest

from studio import ai_budget, cinematic


class AIBudgetTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
