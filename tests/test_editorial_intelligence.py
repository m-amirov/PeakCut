import unittest

from studio import editorial_intelligence as editorial


SOURCE = "a" * 64


def units():
    return {
        "u1": {"id": "u1", "event_id": "e1", "block_id": "b1", "start": 0, "end": 10,
                "text": "Вы все умрёте.", "complete": True},
        "u2": {"id": "u2", "event_id": "e2", "block_id": "b2", "start": 12, "end": 22,
                "text": "Но вместе, как семья.", "complete": True},
        "u3": {"id": "u3", "event_id": "e3", "block_id": "b3", "start": 32, "end": 42,
                "text": "Мы никому не расскажем.", "complete": True},
    }


def concept(**changes):
    row = {
        "candidate_id": "c1", "title": "Test", "category": "Meme & Comedy",
        "unit_ids": ["u1", "u2", "u3"], "hook_unit_id": "u1", "payoff_unit_id": "u2",
        "hook": "Immediate conflict", "setup": "Setup", "development": "Development",
        "payoff": "Payoff", "resolution": "Resolution", "why_watch": "Why watch",
        "risk": "Risk", "editorial_hypothesis": {
            "hook_strength": 90, "payoff_strength": 80, "entertainment_value": 70,
            "narrative_clarity": 90, "pacing": 80, "economy_of_dialogue": 100,
        },
    }
    row.update(changes)
    return row


class EditorialIntelligenceTests(unittest.TestCase):
    def test_weights_and_score_are_the_declared_initial_heuristic(self):
        self.assertEqual(sum(editorial.WEIGHTS.values()), 1.0)
        values = {key: 100 for key in editorial.DIMENSIONS}
        self.assertEqual(editorial.weighted_score(values), 100.0)
        self.assertEqual(editorial.weighted_score({**values, "hook_strength": 0}), 75.0)

    def test_unknown_reviews_are_not_zero_and_boring_is_a_valid_verdict(self):
        boring = {"candidate_id": "boring", **{key: 40 for key in editorial.DIMENSIONS},
                  "verdict": "technically_coherent_but_boring", "reason": "Too much setup."}
        unknown = {"candidate_id": "unknown", "hook_strength": 100}
        ranked = editorial.rank_reviews([unknown, boring])
        self.assertEqual(ranked[0]["candidate_id"], "boring")
        self.assertEqual(ranked[0]["editorial_score"], 40.0)
        self.assertIsNone(ranked[1]["editorial_score"])

    def test_preview_uses_complete_units_and_omits_source_gaps_from_output_duration(self):
        plan = editorial.prepare_preview_plan(concept(), units(), source_sha256=SOURCE, source_duration=100)
        self.assertEqual(plan["planned_output_duration_seconds"], 30.0)
        self.assertEqual(plan["source_envelope_seconds"], 42.0)
        self.assertEqual(plan["source_gap_seconds"], 12.0)
        self.assertEqual(plan["hook_offset_seconds"], 0.0)
        self.assertEqual(plan["payoff_offset_seconds"], 10.0)
        self.assertFalse(plan["rendered"])
        self.assertEqual(plan["new_paid_ai_calls"], 0)

    def test_comparative_request_is_exactly_bound_to_candidate_units(self):
        plan = editorial.prepare_preview_plan(concept(), units(), source_sha256=SOURCE, source_duration=100)
        request = editorial.build_comparative_request([plan], source_sha256=SOURCE, source_duration=100, max_candidates=3)
        self.assertEqual(request["payload"]["source_sha256"], SOURCE)
        self.assertEqual(request["payload"]["candidates"][0]["dialogue_units"][1]["unit_id"], "u2")
        self.assertEqual(request["schema"]["required"], ["reviews"])
        self.assertEqual(request["schema"]["properties"]["reviews"]["maxItems"], 1)

    def test_validation_rejects_unknown_anchor_without_rejecting_boring_result(self):
        plan = editorial.prepare_preview_plan(concept(), units(), source_sha256=SOURCE, source_duration=100)
        request = editorial.build_comparative_request([plan], source_sha256=SOURCE, source_duration=100)
        response = {"reviews": [{"candidate_id": plan["candidate_id"],
                                  **{key: 40 for key in editorial.DIMENSIONS},
                                  "hook_unit_id": "unknown", "payoff_unit_id": "u2",
                                  "verdict": "technically_coherent_but_boring", "reason": "Late payoff."}]}
        result = editorial.validate_reviews(response, request)
        self.assertEqual(result["status"], "NOT_AVAILABLE")
        self.assertIn("review_anchor_scope_invalid", result["errors"])

        response["reviews"][0]["hook_unit_id"] = "u1"
        result = editorial.validate_reviews(response, request)
        self.assertEqual(result["status"], "AI_ESTIMATE")
        self.assertEqual(result["reviews"][0]["verdict"], "technically_coherent_but_boring")
        self.assertEqual(result["reviews"][0]["editorial_score"], 40.0)

    def test_incomplete_unit_is_fail_closed(self):
        broken = units()
        broken["u2"] = {**broken["u2"], "complete": False}
        with self.assertRaisesRegex(ValueError, "complete_units"):
            editorial.prepare_preview_plan(concept(), broken, source_sha256=SOURCE, source_duration=100)


if __name__ == "__main__":
    unittest.main()
