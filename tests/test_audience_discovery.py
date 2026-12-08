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


    def test_adaptive_ranking_caps_legacy_content_and_exposes_audience_contribution(self):
        from studio import cinematic

        events = [
            {"id": "event-repeated", "start": 0.0, "end": 40.0},
            {"id": "event-ordered", "start": 100.0, "end": 140.0},
        ]
        blocks = [{
            "id": "block-repeated", "source_event_id": "event-repeated",
            "dialogue_units": [{"id": f"repeated-{index}", "start": start, "end": end,
                                 "complete": True, "text": "Почему? Почему? Почему?"}
                                for index, (start, end) in enumerate(((0.0, 10.0),
                                                                       (11.0, 21.0),
                                                                       (22.0, 32.0)))]
        }, {
            "id": "block-ordered", "source_event_id": "event-ordered",
            "dialogue_units": [{"id": f"ordered-{index}", "start": start, "end": end,
                                 "complete": True, "text": text}
                                for index, (start, end, text) in enumerate((
                                    (100.0, 110.0, "Я думал, ты не сможешь."),
                                    (111.0, 121.0, "На самом деле я уже сделал это."),
                                    (122.0, 132.0, "Не может быть!"),))]
        }]

        rows = cinematic._story_conversation_arc_candidates(
            events, blocks, None, limit=None, min_duration=30.0, max_duration=60.0)
        reports = {row[1]["source_start"]: row[1] for row in rows}
        repeated = reports[0.0]
        ordered = reports[100.0]
        self.assertLessEqual(repeated["content_contribution"], 2.5)
        self.assertEqual(repeated["audience_score_origin"], "local_heuristic")
        self.assertGreater(ordered["audience_contribution"], repeated["audience_contribution"])
        self.assertGreater(ordered["audience_contribution"], ordered["content_contribution"])
        self.assertIn("expectation_turn", ordered["setup_payoff"])


if __name__ == "__main__":
    unittest.main()
