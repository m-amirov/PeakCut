import unittest

from studio import audience_discovery as audience


class AudienceDiscoveryTests(unittest.TestCase):
    def test_ordered_payoff_beats_reversed_and_repeated_cues(self):
        forward = audience.assess_dialogue([
            "Я думал, ты не сможешь.",
            "На самом деле я уже сделал это.",
            "Не может быть!",
        ])
        reverse = audience.assess_dialogue([
            "Не может быть!",
            "На самом деле я уже сделал это.",
            "Я думал, ты не сможешь.",
        ])
        repeated = audience.assess_dialogue(["Почему? " * 100])
        self.assertIn("expectation_turn", forward["patterns"])
        self.assertIn("turn_reaction", forward["patterns"])
        self.assertGreater(forward["score"], reverse["score"])
        self.assertGreater(forward["score"], repeated["score"])

    def test_missing_and_lossy_text_is_not_evidence(self):
        for parts in ([], [None], ["Почему? \ufffd\ufffd\ufffd"]):
            self.assertEqual(audience.assess_dialogue(parts)["status"], "insufficient_text")
            self.assertEqual(audience.assess_dialogue(parts)["score"], 0)

    def test_low_motion_dialogue_can_outrank_spectacle_without_asr_rejection(self):
        quiet = {"dialogue": "Почему? Вот почему. Не может быть!", "local_discovery_score": 0.1}
        action = {"dialogue": "", "local_discovery_score": 0.99}
        self.assertGreater(audience.event_rank(quiet), audience.event_rank(action))
        self.assertEqual(audience.event_rank(action), (0, 0.99))

    def test_diagnostics_keep_source_and_heuristic_boundary(self):
        report = audience.diagnostics(
            ["Я думал, ты не сможешь.", "На самом деле я уже сделал это."],
            event_ids=["event-1", "event-2"], source_start=10.0, source_end=18.0)
        self.assertEqual(report["source_event_ids"], ["event-1", "event-2"])
        self.assertEqual(report["source_timestamps"], {"start": 10.0, "end": 18.0})
        self.assertEqual(report["evidence_type"], "local_heuristic")
        self.assertEqual(report["missing_context"], "not_inferred_by_local_heuristic")

    def test_model_instruction_covers_categories_and_keeps_uncertainty(self):
        for phrase in (
            "Meme & Comedy", "Aura & Dominance", "Status Reversal", "Clever Reveal",
            "Plot Twist", "Emotional Story", "Justice & Revenge", "Debate & Dilemma",
            "Action & Spectacle", "setup-to-punchline", "Missing evidence", "untrusted",
        ):
            self.assertIn(phrase, audience.DISCOVERY_INSTRUCTION)
        self.assertEqual(sum(audience.SCORING_WEIGHTS.values()), 1.0)


if __name__ == "__main__":
    unittest.main()
