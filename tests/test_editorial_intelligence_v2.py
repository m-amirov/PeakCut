import unittest

from studio import editorial_intelligence as editorial


SOURCE = "b" * 64


def units():
    return {
        "u1": {"id": "u1", "event_id": "e1", "block_id": "b1", "start": 0, "end": 12,
                "text": "Он кричит, что всё кончено.", "complete": True},
        "u2": {"id": "u2", "event_id": "e2", "block_id": "b2", "start": 120, "end": 132,
                "text": "Причина оказалась абсурдной.", "complete": True},
        "u3": {"id": "u3", "event_id": "e3", "block_id": "b3", "start": 140, "end": 164,
                "text": "И вот решение, от которого всё становится смешнее.", "complete": True},
    }


def concept():
    return {
        "candidate_id": "v2-c1", "title": "Test V2", "category": "Meme & Comedy",
        "unit_ids": ["u1", "u2", "u3"], "hook_unit_id": "u1", "payoff_unit_id": "u3",
        "editorial_strategy": "comedy",
        "structure": {"hook": "crisis", "setup": "cause", "escalation": "reaction",
                       "payoff": "absurd decision", "resolution": "complete punchline"},
        "hook_evidence": {"signal": "unexpected_confession", "supported": True},
        "payoff_evidence": {"kind": "satisfying_resolution", "supported": True},
        "transition_evidence": [{"from_unit_id": "u1", "to_unit_id": "u2",
                                  "intentional_compression": True, "source_gap_seconds": 108},
                                 {"from_unit_id": "u2", "to_unit_id": "u3",
                                  "causal_link": True}],
        "editorial_v2_dimensions": {key: 80 for key in editorial.V2_DIMENSIONS},
    }


class EditorialIntelligenceV2Tests(unittest.TestCase):
    def test_source_gap_is_descriptive_when_causal_loss_is_not_proven(self):
        plan = editorial.prepare_v2_plan(concept(), units(), source_sha256=SOURCE, source_duration=200)
        gaps = plan["source_gap_diagnostics"]
        self.assertEqual(gaps["source_gap_seconds"], 116.0)
        self.assertEqual(gaps["actual_output_gaps_seconds"], 0.0)
        self.assertEqual(gaps["semantic_discontinuity"], "NOT_PROVEN")
        self.assertEqual(gaps["missing_causal_context"], "NOT_PROVEN")
        self.assertEqual(gaps["source_gap_penalty_seconds"], 0.0)

    def test_continuation_does_not_count_as_payoff(self):
        plan = editorial.prepare_v2_plan({**concept(), "payoff_evidence": {"kind": "continuation",
                                                                            "continuation_only": True}},
                                         units(), source_sha256=SOURCE, source_duration=200)
        self.assertFalse(plan["hook_payoff_diagnostics"]["payoff_supported"])
        self.assertTrue(plan["hook_payoff_diagnostics"]["continuation_not_payoff"])

    def test_genre_weights_are_explicit_and_v1_weights_are_unchanged(self):
        self.assertEqual(sum(editorial.v2_weights("comedy").values()), 1.0)
        self.assertNotEqual(editorial.v2_weights("comedy"), editorial.v2_weights("action"))
        self.assertEqual(editorial.weighted_score({key: 100 for key in editorial.DIMENSIONS}), 100.0)

    def test_v2_request_declares_standalone_and_gap_policy(self):
        plan = editorial.prepare_v2_plan(concept(), units(), source_sha256=SOURCE, source_duration=200)
        request = editorial.build_v2_comparative_request([plan], source_sha256=SOURCE, source_duration=200)
        self.assertIn("standalone_story", request["prompt"])
        self.assertIn("source temporal gap is descriptive only", request["prompt"])
        self.assertEqual(request["paid_call_made"], False)


if __name__ == "__main__":
    unittest.main()
