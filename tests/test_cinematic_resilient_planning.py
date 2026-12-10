"""Offline regressions for canonical Director recovery and the fast planner."""
from __future__ import annotations

import unittest

from studio import cinematic, cinematic_stage6d


def _director_fixture():
    blocks = [
        {"id": "block-0100", "source_event_id": "event-0100",
         "source_event_ids": ["event-0100", "event-0101"],
         "dialogue_units": [{"id": "unit-0262", "start": 1.0, "end": 2.0, "complete": True}]},
        {"id": "block-0101", "source_event_id": "event-0101",
         "source_event_ids": ["event-0101", "event-0102"],
         "dialogue_units": [{"id": "unit-0263", "start": 2.0, "end": 3.0, "complete": True}]},
    ]
    rows = [
        {"event_id": "event-0101", "source_shot_ids": ["shot-1"],
         "semantic_anchor": {"block_id": "block-0100",
                              "source_event_ids": ["event-0100", "event-0101"],
                              "dialogue_unit_ids": ["unit-0262"]}},
        {"event_id": "event-0102", "source_shot_ids": ["shot-2"],
         "semantic_anchor": {"block_id": "block-0101",
                              "source_event_ids": ["event-0101", "event-0102"],
                              "dialogue_unit_ids": ["unit-0263"]}},
    ]
    answer = {
        "theme": "theme", "concept": "concept", "emotional_direction": "emotion",
        "opening_hook": "hook", "build_up": "build", "climax": "climax",
        "resolution": "resolution", "caption_intent": "caption",
        "scene_order": ["event-0100", "event-0102"],
        "sequence": [
            {"block_id": "block-0100", "phase": "hook", "reason": "setup",
             "transition_reason": "", "required_dialogue_unit_ids": ["unit-0262"]},
            {"block_id": "block-0101", "phase": "climax", "reason": "payoff",
             "transition_reason": "continue", "required_dialogue_unit_ids": ["unit-0263"]},
        ],
    }
    return blocks, rows, answer


class CanonicalDirectorRecoveryTests(unittest.TestCase):
    def test_event_0100_is_recovered_from_block_0100_without_nearest_id_guessing(self):
        blocks, rows, answer = _director_fixture()
        normalized, validation = cinematic._normalize_director_transport_response(
            answer, rows, blocks, {}, {"edit_mode": "cinematic_story"})
        self.assertEqual(validation["status"], "PASS")
        self.assertEqual(normalized["scene_order"], ["event-0101", "event-0102"])
        self.assertEqual(normalized["recovery_status"], "AI_PLAN_RECOVERED")
        self.assertEqual(normalized["recovered_fields"], ["scene_order"])

    def test_valid_block_sequence_with_incompatible_event_order_is_recovered(self):
        blocks, rows, answer = _director_fixture()
        answer["scene_order"] = ["event-0100"]
        normalized, validation = cinematic._normalize_director_transport_response(
            answer, rows, blocks, {}, {"edit_mode": "cinematic_story"})
        self.assertEqual(validation["status"], "PASS")
        self.assertEqual(normalized["scene_order"], ["event-0101", "event-0102"])

    def test_unknown_block_id_remains_fail_closed(self):
        blocks, rows, answer = _director_fixture()
        answer["sequence"][0]["block_id"] = "block-9999"
        _normalized, validation = cinematic._normalize_director_transport_response(
            answer, rows, blocks, {}, {"edit_mode": "cinematic_story"})
        self.assertEqual(validation["status"], "FAIL")
        self.assertIn("unknown_sequence_block_id:block-9999", validation["errors"])

    def test_unit_from_another_block_is_not_admitted(self):
        blocks, rows, answer = _director_fixture()
        answer["sequence"][0]["required_dialogue_unit_ids"] = ["unit-0263"]
        _normalized, validation = cinematic._normalize_director_transport_response(
            answer, rows, blocks, {}, {"edit_mode": "cinematic_story"})
        self.assertEqual(validation["status"], "FAIL")
        self.assertIn("sequence_0:dialogue_unit_not_in_block:unit-0263", validation["errors"])

    def test_transport_schema_contains_only_current_scope_enums(self):
        blocks, rows, _answer = _director_fixture()
        scope = cinematic._director_candidate_scope(rows, blocks)
        schema = cinematic._director_transport_schema(scope)
        properties = schema["properties"]["sequence"]["items"]["properties"]
        self.assertEqual(properties["block_id"]["enum"], ["block-0100", "block-0101"])
        self.assertEqual(properties["required_dialogue_unit_ids"]["items"]["enum"],
                         ["unit-0262", "unit-0263"])


class FastConnectedEpisodePlannerTests(unittest.TestCase):
    def _blocks(self):
        return [{
            "id": f"block-{index}",
            "source_event_id": f"event-{index}",
            "source_event_ids": [f"event-{index}"],
            "source_intervals": [{"source_id": f"scene-{index}",
                                  "start": index * 10.0, "end": index * 10.0 + 10.0}],
            "dialogue_units": [{"id": f"unit-{index}", "start": index * 10.0,
                                 "end": index * 10.0 + 10.0, "complete": True,
                                 "text": f"line {index}"}],
        } for index in range(3)]

    def _sequence(self):
        return {"block_ids": [f"block-{index}" for index in range(3)],
                "rows": [{"block_id": f"block-{index}", "required": True,
                          "required_dialogue_unit_ids": [f"unit-{index}"],
                          "phase": "build", "reason": "source", "transition_reason": "continue"}
                         for index in range(3)]}

    def test_fallback_builds_a_complete_30_second_episode_without_interval_scan(self):
        result = cinematic_stage6d.fast_connected_episode_plan(
            self._blocks(), self._sequence(), 900, fps=30,
            min_target_frames=900, max_target_frames=1800,
            limits={"wall_clock_seconds": 2, "max_states": 100,
                    "max_combinations": 1000, "max_block_options": 20,
                    "max_variants_per_block": 3})
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["method"], "fast_connected_episode_sliding_window_v1")
        self.assertEqual(result["total_frames"], 900)
        self.assertEqual(result["required_dialogue_unit_ids"], ["unit-0", "unit-1", "unit-2"])
        self.assertTrue(result["fast_fallback"])
        intervals = result["source_intervals"]
        self.assertEqual(len({row["source_id"] for row in intervals}), len(intervals))
        self.assertEqual([row["parent_shot_id"] for row in intervals],
                         ["scene-0", "scene-1", "scene-2"])

    def test_fallback_rejects_a_block_that_does_not_cover_its_complete_unit(self):
        blocks = self._blocks()
        blocks[1]["source_intervals"][0]["end"] = 19.0
        result = cinematic_stage6d.fast_connected_episode_plan(
            blocks, self._sequence(), 900, fps=30,
            min_target_frames=900, max_target_frames=1800,
            limits={"wall_clock_seconds": 2, "max_states": 100,
                    "max_combinations": 1000, "max_block_options": 20,
                    "max_variants_per_block": 3})
        self.assertEqual(result["status"], "BLOCKED")
        self.assertTrue(any(row["reason"] == "complete_unit_not_covered"
                            for row in result["candidate_rejections"]))


if __name__ == "__main__":
    unittest.main()
