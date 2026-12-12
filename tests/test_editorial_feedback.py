import unittest

from studio import editorial_feedback as feedback


SOURCE = "a" * 64


class EditorialFeedbackTests(unittest.TestCase):
    def test_human_partial_reference_does_not_change_global_weights(self):
        row = feedback.record(
            candidate_id="c02",
            source_sha256=SOURCE,
            kind="human_feedback",
            role="partial_reference",
            notes="Про паука почти нормально вышло",
            evidence={"strategy_signals": ["cross_scene_montage", "immediate_hook"]},
        )
        summary = feedback.summarize([row], source_sha256=SOURCE)
        alignment = feedback.partial_reference_alignment(
            [row], "c02", strategy="comedy")
        self.assertEqual(summary["global_weight_update"], "NOT_APPLIED")
        self.assertEqual(summary["artistic_acceptance"], "PENDING_USER_REVIEW")
        self.assertEqual(alignment["numeric_bonus"], 0.0)
        self.assertEqual(alignment["weight_update"], "NOT_APPLIED")
        self.assertIn("cross_scene_montage", alignment["signals"])

    def test_feedback_classes_remain_separate(self):
        rows = [
            feedback.record(candidate_id="c", source_sha256=SOURCE,
                            kind="ai_review", role="measurement", score=68.75),
            feedback.record(candidate_id="c", source_sha256=SOURCE,
                            kind="technical_quality", role="measurement", score=100),
        ]
        summary = feedback.summarize(rows, source_sha256=SOURCE)
        self.assertEqual(summary["by_kind"]["ai_review"]["count"], 1)
        self.assertEqual(summary["by_kind"]["technical_quality"]["count"], 1)
        self.assertEqual(summary["by_kind"]["measured_retention"]["count"], 0)


if __name__ == "__main__":
    unittest.main()
