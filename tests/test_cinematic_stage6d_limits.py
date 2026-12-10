"""Bounded Stage 6D search, cancellation and small exhaustive regressions."""
from __future__ import annotations

import itertools
import time
import unittest

from studio import cinematic_stage6d as stage6d


def _variant(variant_id, frames, start, *, anchor="target_character", kind="visual_interlude", required=None):
    end = start + frames / 30.0
    identity_credited = anchor != "context_face"
    interval = {
        "source_id": f"source-{variant_id}", "parent_shot_id": f"source-{variant_id}",
        "source_in": start, "source_out": end, "anchor_class": anchor,
        "identity_evidence": {"status": "confirmed", "identity_credited": identity_credited},
    }
    return {
        "variant_id": variant_id, "block_id": "", "source_intervals": [interval],
        "duration": frames / 30.0, "duration_frames": frames,
        "required_dialogue_unit_ids": list(required or []), "variant_kind": kind,
        "complete_dialogue_atomic": bool(required), "eligible": True,
        "identity_credited": identity_credited, "anchor_classes": [anchor],
    }


def _fixture_blocks(rows):
    return [{"block_id": block_id, "variants": variants} for block_id, variants in rows]


def _sequence(block_ids, rows=None):
    return {"block_ids": list(block_ids), "rows": list(rows or [])}


class Stage6DBoundedSearchTests(unittest.TestCase):
    def test_valid_plan_survives_limit_hit_during_later_optimization(self):
        first = _variant("a", 30, 0.0)
        first["block_id"] = "a"
        result = stage6d.solve_semantic_timeline(
            _fixture_blocks([("a", [first]), ("b", [])]), _sequence(["a", "b"]), 30,
            limits={"max_combinations": 7, "max_states": 100, "wall_clock_seconds": 10},
        )
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["reachability_status"], "FEASIBLE")
        self.assertEqual(result["search_status"], "SEARCH_LIMIT_REACHED_AFTER_FEASIBLE")
        self.assertIn("max_combinations", result["search_budget"]["limit_reasons"])
        self.assertEqual(result["total_frames"], 30)

    def test_exhausted_search_is_distinguished_from_resource_limit(self):
        first = _variant("a", 10, 0.0)
        first["block_id"] = "a"
        result = stage6d.solve_semantic_timeline(
            _fixture_blocks([("a", [first])]), _sequence(["a"]), 30,
            limits={"max_combinations": 1000, "max_states": 100},
        )
        self.assertEqual(result["reachability_status"], "INSUFFICIENT_VERIFIED_MATERIAL")
        self.assertEqual(result["search_status"], "SEARCH_EXHAUSTED")
        self.assertFalse(result["search_budget"]["limit_reached"])

    def test_exponential_visual_frontier_is_bounded_during_generation(self):
        left = [_variant(f"a-{index}", 1, index * 2.0) for index in range(300)]
        right = [_variant(f"b-{index}", 1, index * 2.0) for index in range(300)]
        for variant in left:
            variant["block_id"] = "a"
        for variant in right:
            variant["block_id"] = "b"
        result = stage6d.solve_semantic_timeline(
            _fixture_blocks([("a", left), ("b", right)]), _sequence(["a", "b"]), 300,
            limits={"max_block_options": 64, "max_combinations": 100000, "max_states": 2048},
        )
        self.assertEqual(result["reachability_status"], "SEARCH_LIMIT_REACHED")
        self.assertIn("max_block_options", result["search_budget"]["limit_reasons"])
        self.assertLessEqual(result["search_budget"]["combinations_checked"], 100001)

    def test_thousands_of_overlapping_variants_use_deduplicated_conflict_records(self):
        left = [_variant(f"a-{index}", 2, 10.0) for index in range(1000)]
        right = [_variant(f"b-{index}", 2, 10.0) for index in range(1000)]
        for variant in left:
            variant["block_id"] = "a"
        for variant in right:
            variant["block_id"] = "b"
        result = stage6d.solve_semantic_timeline(
            _fixture_blocks([("a", left), ("b", right)]), _sequence(["a", "b"]), 4,
            limits={"max_block_options": 2048, "max_combinations": 20000},
        )
        self.assertLessEqual(result["conflict_index"]["records"], 2000)
        self.assertEqual(result["conflict_index"]["merged_block_union_intervals"], 2)
        self.assertNotIn("max_block_options", result["search_budget"]["limit_reasons"])

    def test_mixed_target_context_preserves_accounting_at_900_and_1350_frames(self):
        rows = [
            ("target-a", [_variant("target-a-870", 870, 0.0)]),
            ("context", [_variant("context-30", 30, 30.0, anchor="context_face")]),
            ("target-b", [_variant("target-b-450", 450, 40.0)]),
        ]
        for block_id, variants in rows:
            for variant in variants:
                variant["block_id"] = block_id
        blocks = _fixture_blocks(rows)
        sequence = _sequence(["target-a", "context", "target-b"])
        for target in (900, 1350):
            result = stage6d.solve_semantic_timeline(
                blocks, sequence, target, max_context_frames=30,
                limits={"max_combinations": 10000, "max_states": 256},
            )
            self.assertEqual(result["reachability_status"], "FEASIBLE")
            self.assertEqual(result["total_frames"], target)
            self.assertEqual(result["context_frames"], 30)
            self.assertEqual(result["unknown_frames"], 0)

    def test_required_dialogue_variant_remains_atomic(self):
        dialogue = _variant("dialogue-1", 30, 0.0, kind="dialogue_block", required=["u1"])
        dialogue["block_id"] = "dialogue"
        visual = _variant("visual-1", 30, 2.0)
        visual["block_id"] = "visual"
        result = stage6d.solve_semantic_timeline(
            _fixture_blocks([("dialogue", [dialogue]), ("visual", [visual])]),
            _sequence(["dialogue", "visual"], [{"block_id": "dialogue", "required": True,
                                                "required_dialogue_unit_ids": ["u1"]}]), 60,
        )
        self.assertEqual(result["reachability_status"], "FEASIBLE")
        self.assertEqual(result["required_dialogue_unit_ids"], ["u1"])
        self.assertEqual(result["selected_variant_ids"][0], "dialogue-1")

    def test_dialogue_terminal_trim_requires_explicit_source_backed_tail_proof(self):
        blocks = [{"id": "story", "source_intervals": [
            {"source_id": "s1", "start": 0.0, "end": 1.0},
            {"source_id": "s2", "start": 1.0, "end": 2.0},
        ], "dialogue_units": [{"id": "u1", "start": 0.2, "end": 0.5, "complete": True}]}]
        scenes = [{"id": "s1", "start": 0.0, "end": 1.0}, {"id": "s2", "start": 1.0, "end": 2.0}]
        approved = [{"id": "s1", "source_in": 0.0, "source_out": 1.0,
                     "dialogue_boundary_evidence": {"status": "confirmed",
                                                     "safe_intervals": [{"start": 0.0, "end": 1.0}]}},
                    {"id": "s2", "source_in": 1.0, "source_out": 2.0,
                     "dialogue_boundary_evidence": {"status": "confirmed",
                                                     "safe_intervals": [{"start": 1.0, "end": 2.0}]}}]
        variants = stage6d.block_capacity_variants(
            blocks, scenes, approved, require_identity_evidence=False,
            require_crop_evidence=False, allow_visual_frame_trims=False,
            allow_dialogue_terminal_frame_trims=True)
        generated = variants[0]["variants"]
        terminal = next(row for row in generated if row.get("duration_frames") == 45)
        self.assertEqual(terminal["duration_variation"]["type"], "dialogue_terminal_source_frame_trim")
        self.assertEqual(terminal["source_intervals"][-1]["source_out"], 1.5)

    def test_dialogue_terminal_trim_does_not_treat_missing_evidence_as_silence(self):
        blocks = [{"id": "story", "source_intervals": [
            {"source_id": "s1", "start": 0.0, "end": 1.0},
            {"source_id": "s2", "start": 1.0, "end": 2.0},
        ], "dialogue_units": [{"id": "u1", "start": 0.2, "end": 0.5, "complete": True}]}]
        scenes = [{"id": "s1", "start": 0.0, "end": 1.0}, {"id": "s2", "start": 1.0, "end": 2.0}]
        approved = [{"id": "s1", "source_in": 0.0, "source_out": 1.0,
                     "dialogue_boundary_evidence": {"status": "pass"}},
                    {"id": "s2", "source_in": 1.0, "source_out": 2.0,
                     "dialogue_boundary_evidence": {"status": "pass"}}]
        variants = stage6d.block_capacity_variants(
            blocks, scenes, approved, require_identity_evidence=False,
            require_crop_evidence=False, allow_visual_frame_trims=False,
            allow_dialogue_terminal_frame_trims=True)[0]["variants"]
        self.assertFalse(any(row.get("duration_variation", {}).get("type") ==
                             "dialogue_terminal_source_frame_trim" for row in variants))

    def test_vad_visual_interlude_trim_keeps_a_renderable_minimum(self):
        blocks = [{"id": "pause", "block_type": "visual_interlude", "source_intervals": [
            {"source_id": "scene-1", "start": 0.0, "end": 1.0}], "dialogue_units": []}]
        scenes = [{"id": "scene-1", "start": 0.0, "end": 1.0}]
        approved = [{"id": "scene-1", "source_in": 0.0, "source_out": 1.0,
                     "source_interval_kind": "vad_safe_visual_subinterval",
                     "dialogue_boundary_evidence": {"status": "confirmed",
                                                     "safe_intervals": [{"start": 0.0, "end": 1.0}]}}]
        variants = stage6d.block_capacity_variants(
            blocks, scenes, approved, require_identity_evidence=False,
            require_crop_evidence=False, allow_visual_frame_trims=True,
            visual_trim_steps=None)[0]["variants"]
        self.assertGreaterEqual(min(row["duration_frames"] for row in variants), 15)

    def test_story_block_does_not_admit_same_scene_candidate_from_another_block(self):
        blocks = [{"id": "pause", "block_type": "visual_interlude", "source_intervals": [
            {"source_id": "scene-1", "start": 0.0, "end": 1.0}], "dialogue_units": []}]
        scenes = [{"id": "scene-1", "start": 0.0, "end": 1.0}]
        approved = [{"id": "scene-1::story-dialogue", "semantic_block_id": "dialogue",
                     "source_in": 0.0, "source_out": 1.0,
                     "dialogue_boundary_evidence": {"status": "confirmed"}}]
        variants = stage6d.block_capacity_variants(
            blocks, scenes, approved, require_identity_evidence=False,
            require_crop_evidence=False)
        self.assertEqual(variants[0]["variants"], [])

    def test_small_fixture_matches_exhaustive_frame_reachability(self):
        rows = [
            ("a", [_variant("a-2", 2, 0.0), _variant("a-3", 3, 1.0)]),
            ("b", [_variant("b-3", 3, 4.0), _variant("b-4", 4, 6.0)]),
            ("c", [_variant("c-4", 4, 10.0), _variant("c-5", 5, 15.0)]),
        ]
        for block_id, variants in rows:
            for variant in variants:
                variant["block_id"] = block_id
        target = 9
        exhaustive = [sum(choice["duration_frames"] for choice in choices)
                      for choices in itertools.product(*(variants for _block, variants in rows))]
        expected = target in exhaustive
        result = stage6d.solve_semantic_timeline(
            _fixture_blocks(rows), _sequence(["a", "b", "c"]), target,
            beam_width=32, limits={"max_combinations": 10000, "max_states": 256},
        )
        self.assertEqual(result["reachability_status"] == "FEASIBLE", expected)
        self.assertEqual(result["total_frames"], target if expected else max(exhaustive))

    def test_state_and_combination_limits_return_explicit_blocker(self):
        variants = [_variant(f"a-{index}", index + 1, index * 2.0) for index in range(8)]
        for variant in variants:
            variant["block_id"] = "a"
        result = stage6d.solve_semantic_timeline(
            _fixture_blocks([("a", variants)]), _sequence(["a"]), 100,
            limits={"max_states": 2, "max_combinations": 10000},
        )
        self.assertEqual(result["reachability_status"], "SEARCH_LIMIT_REACHED")
        self.assertIn("max_states", result["search_budget"]["limit_reasons"])

    def test_cancellation_during_generation_and_search_is_under_two_seconds(self):
        block = {"id": "generation", "source_intervals": [{"source_id": f"s-{index}"}
                                                         for index in range(60)],
                 "dialogue_units": []}
        scenes = [{"id": f"s-{index}", "start": index * 2.0, "end": index * 2.0 + 1.0}
                  for index in range(60)]
        approved = [{"id": f"s-{index}", "source_in": index * 2.0, "source_out": index * 2.0 + 1.0,
                     "identity_evidence": {"status": "confirmed"}, "crop_evidence": {"status": "confirmed"},
                     "dialogue_boundary_evidence": {"status": "confirmed"}}
                    for index in range(60)]
        generation_calls = [0]

        def cancel_generation():
            generation_calls[0] += 1
            return generation_calls[0] > 4

        started = time.perf_counter()
        with self.assertRaises(stage6d.SearchCancelled):
            stage6d.block_capacity_variants([block], scenes, approved, cancel=cancel_generation)
        self.assertLess(time.perf_counter() - started, 2.0)

        variants = [_variant(f"a-{index}", 1, index * 2.0) for index in range(400)]
        for variant in variants:
            variant["block_id"] = "a"
        search_calls = [0]

        def cancel_search():
            search_calls[0] += 1
            return search_calls[0] > 20

        started = time.perf_counter()
        with self.assertRaises(stage6d.SearchCancelled):
            stage6d.solve_semantic_timeline(
                _fixture_blocks([("a", variants)]), _sequence(["a"]), 300,
                cancel=cancel_search,
            )
        self.assertLess(time.perf_counter() - started, 2.0)

    def test_time_budget_is_explicit_and_never_claims_insufficient_material(self):
        variants = [_variant(f"a-{index}", 1, index * 2.0) for index in range(3000)]
        for variant in variants:
            variant["block_id"] = "a"
        result = stage6d.solve_semantic_timeline(
            _fixture_blocks([("a", variants)]), _sequence(["a"]), 3000,
            limits={"wall_clock_seconds": 0.1, "max_combinations": 10000000},
        )
        self.assertEqual(result["reachability_status"], "SEARCH_LIMIT_REACHED")
        self.assertIn("wall_clock_timeout", result["search_budget"]["limit_reasons"])
        self.assertNotEqual(result["reachability_status"], "INSUFFICIENT_VERIFIED_MATERIAL")


if __name__ == "__main__":
    unittest.main()
