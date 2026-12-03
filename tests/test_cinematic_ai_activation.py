"""Regression coverage for the ordinary UI AI Director activation path."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import ai_budget, cinematic


class CinematicAIActivationTests(unittest.TestCase):
    def test_explicit_ai_modes_are_normalized_without_changing_local_default(self):
        local = cinematic.normalize_options({})
        enabled = cinematic.normalize_options({"ai_mode": "enabled", "director_budget_usd": 0.20})
        cached = cinematic.normalize_options({"ai_mode": "cached"})
        disabled_semantic = cinematic.normalize_options({"ai_mode": "disabled", "planning_mode": "semantic_director"})
        self.assertEqual(local["ai_mode"], "disabled")
        self.assertEqual(enabled["ai_mode"], "enabled")
        self.assertTrue(enabled["ai_scene_selector"])
        self.assertEqual(cached["ai_mode"], "cached")
        self.assertFalse(cached["ai_scene_selector"])
        self.assertEqual(disabled_semantic["planning_mode"], "stage6c5")
        self.assertFalse(disabled_semantic["semantic_director_v3"])
        self.assertEqual(local["discovery_model"], "google/gemini-3.1-flash-lite")
        self.assertEqual(local["director_model"], "google/gemini-3.1-pro-preview")

    def test_current_multimodal_model_has_bounded_nonzero_estimate(self):
        estimate = ai_budget.estimate_request(
            "google/gemini-3.1-flash-lite", "source-backed prompt", 512,
            image_count=2, image_tokens_per_image=ai_budget.IMAGE_TOKENS_PER_IMAGE,
            retry_attempts=3)
        self.assertEqual(estimate["status"], "AVAILABLE")
        self.assertGreater(estimate["image_tokens"], 0)
        self.assertGreater(estimate["max_expected_usd"], 0)

    def test_zero_budget_writes_request_manifest_before_provider_call(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-ai-activation-") as tmp:
            root = Path(tmp)
            job = {"dir": str(root)}
            options = {"ai_budget_usd": 0.0, "ai_output_token_limit": 512,
                       "director_retry_attempts": 1}
            with patch("studio.brain.ask_ai", side_effect=AssertionError("provider must not be called")) as ask:
                with self.assertRaises(ai_budget.BudgetBlocked):
                    cinematic._ask_ai_with_budget(
                        job, options, "bounded source-backed prompt", purpose="Cinematic semantic montage",
                        model="google/gemini-3.1-flash-lite", images=[(b"frame", "image/jpeg")])
            ask.assert_not_called()
            artifact = json.loads((root / "ai-request-discovery.json").read_text(encoding="utf-8"))
            self.assertEqual(artifact["status"], "BLOCKED")
            self.assertEqual(artifact["payload"]["image_count"], 1)
            self.assertFalse(artifact["paid_call_made"])

    def test_cache_key_changes_for_director_inputs(self):
        base = cinematic.normalize_options({"ai_mode": "cached"})
        changed = cinematic.normalize_options({"ai_mode": "cached", "duration": 45})
        self.assertNotEqual(cinematic._ai_cache_key(base), cinematic._ai_cache_key(changed))


if __name__ == "__main__":
    unittest.main()
