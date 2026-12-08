"""Regression coverage for source-bound adaptive Cinematic Story duration."""
import unittest

from studio import cinematic, cinematic_stage6d


def _dialogue_event(index, start, end):
    event_id = f"event-{index}"
    unit_id = f"unit-{index}"
    return (
        {"id": event_id, "start": start, "end": end, "duration": end - start,
         "shot_ids": [f"scene-{index}"], "dialogue": f"turn {index}",
         "local_discovery_score": 0.8},
        {"id": f"block-{index}", "source_event_id": event_id,
         "dialogue_units": [{"id": unit_id, "start": start, "end": end,
                              "complete": True, "text": f"turn {index}"}]},
    )


class AdaptiveDurationTests(unittest.TestCase):
    def test_new_story_profile_is_adaptive_but_legacy_story_options_stay_fixed(self):
        adaptive = cinematic.normalize_options(cinematic.story_product_options({"duration": 45}))
        self.assertEqual(adaptive["duration_mode"], "adaptive")
        self.assertEqual(adaptive["duration"], 0)
        self.assertEqual(adaptive["duration_min_seconds"], cinematic.STORY_MIN_DURATION_SECONDS)
        self.assertEqual(adaptive["duration_max_seconds"], cinematic.STORY_MAX_DURATION_SECONDS)

        legacy = cinematic.normalize_options({
            "product_profile": cinematic.STORY_PRODUCT_PROFILE,
            "duration": 45,
            "music_track_id": "trk-legacy",
        })
        self.assertEqual(legacy["duration_mode"], "fixed")
        self.assertEqual(legacy["duration"], 45)

    def test_adaptive_candidates_use_natural_bounds_without_a_fixed_target(self):
        events, blocks = [], []
        for index, start in enumerate((0.0, 11.0, 22.0, 33.0)):
            event, block = _dialogue_event(index, start, start + 8.0)
            events.append(event)
            blocks.append(block)

        candidates = cinematic._story_conversation_arc_candidates(
            events, blocks, None, limit=12, min_duration=30.0, max_duration=60.0)
        self.assertTrue(candidates)
        self.assertTrue(all(30.0 <= row[1]["source_span_seconds"] <= 60.0 for row in candidates))
        self.assertTrue(all(row[1]["method"].endswith("adaptive_natural_bounds") for row in candidates))

    def test_story_candidates_retain_units_split_across_legacy_event_blocks(self):
        event = {"id": "event-legacy", "start": 0.0, "end": 50.0,
                 "dialogue": "complete source conversation", "local_discovery_score": 1.0}
        blocks = [{
            "id": f"block-legacy-{index}", "source_event_id": "event-legacy",
            "source_start": start, "source_end": end,
            "dialogue_units": [{"id": f"unit-{index}", "start": start, "end": end,
                                 "complete": True, "text": f"turn {index}"}],
        } for index, (start, end) in enumerate(((0.0, 10.0), (15.0, 25.0), (35.0, 45.0)))]

        candidates = cinematic._story_conversation_arc_candidates(
            [event], blocks, None, limit=4, min_duration=30.0, max_duration=60.0)
        self.assertTrue(candidates)
        self.assertEqual(candidates[0][1]["complete_unit_count"], 3)
        self.assertEqual(candidates[0][1]["complete_unit_ids"], ["unit-0", "unit-1", "unit-2"])

    def test_story_solver_aggregates_legacy_event_blocks_without_losing_units(self):
        event = {"id": "event-legacy", "start": 0.0, "end": 50.0}
        blocks = [{
            "id": f"block-legacy-{index}", "source_event_id": "event-legacy",
            "source_start": start, "source_end": end,
            "source_intervals": [{"source_id": f"scene-{index}", "start": start, "end": end}],
            "dialogue_units": [{"id": f"unit-{index}", "start": start, "end": end,
                                 "complete": True, "text": f"turn {index}"}],
        } for index, (start, end) in enumerate(((0.0, 10.0), (15.0, 25.0), (35.0, 45.0)))]
        scenes = [{"id": f"scene-{index}", "start": start, "end": end}
                  for index, (start, end) in enumerate(((0.0, 10.0), (15.0, 25.0), (35.0, 45.0)))]

        solved = cinematic._story_solver_blocks(blocks, [event], scenes, [event])
        self.assertEqual(len(solved), 1)
        self.assertEqual([unit["id"] for unit in solved[0]["dialogue_units"]],
                         ["unit-0", "unit-1", "unit-2"])

    def test_comma_pause_does_not_close_a_canonical_dialogue_unit(self):
        units = cinematic_stage6d.build_dialogue_units([
            {"w": "Большинство,", "s": 0.0, "e": 0.6},
            {"w": "большинство", "s": 1.2, "e": 1.8},
            {"w": "сказала", "s": 1.8, "e": 2.2},
            {"w": "бы,", "s": 2.2, "e": 2.5},
            {"w": "чемодан", "s": 2.6, "e": 3.2},
            {"w": "это", "s": 3.2, "e": 3.5},
            {"w": "поезд.", "s": 3.5, "e": 4.0, "context_end_proven": True},
        ], context_complete=True)
        self.assertEqual(len(units), 1)
        self.assertIn("сказала", units[0]["text"])
        self.assertTrue(units[0]["complete"])

    def test_solver_accepts_a_source_bound_frame_target_inside_adaptive_range(self):
        variant = {
            "variant_id": "block-1:variant-001", "block_id": "block-1",
            "source_intervals": [{"source_id": "scene-1", "source_in": 10.0, "source_out": 45.0}],
            "duration": 35.0, "duration_frames": 1050, "eligible": True,
            "variant_kind": "dialogue_block", "required_dialogue_unit_ids": ["unit-1"],
            "complete_dialogue_atomic": True, "semantic_score": 4.0,
            "full_dialogue_text": ["answer"],
        }
        result = cinematic_stage6d.solve_semantic_timeline(
            [{"block_id": "block-1", "variants": [variant]}],
            {"block_ids": ["block-1"], "rows": [{"block_id": "block-1", "required": True,
                                                     "required_dialogue_unit_ids": ["unit-1"]}]},
            target_frames=1200, preferred_target_frames=1050,
            min_target_frames=900, max_target_frames=1800, fps=30)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["total_frames"], 1050)
        self.assertEqual(result["target_frames"], 1200)
        self.assertEqual(result["min_target_frames"], 900)
        self.assertEqual(result["max_target_frames"], 1800)

    def test_speed_scaled_frames_remain_frame_accounted(self):
        variant = {
            "variant_id": "block-1:variant-001", "block_id": "block-1",
            "source_intervals": [{"source_id": "scene-1", "source_in": 0.0, "source_out": 40.0}],
            "duration": 40.0, "duration_frames": 1200, "eligible": True,
            "variant_kind": "dialogue_block", "required_dialogue_unit_ids": ["unit-1"],
            "complete_dialogue_atomic": True, "semantic_score": 4.0,
            "full_dialogue_text": ["answer"],
        }
        result = cinematic_stage6d.solve_semantic_timeline(
            [{"block_id": "block-1", "variants": [variant]}],
            {"block_ids": ["block-1"], "rows": [{"block_id": "block-1", "required": True,
                                                     "required_dialogue_unit_ids": ["unit-1"]}]},
            target_frames=1090, preferred_target_frames=1090,
            min_target_frames=900, max_target_frames=1800, fps=30,
            duration_scale=1 / 1.1)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["total_frames"], 1090)
        self.assertAlmostEqual(result["total_seconds"], 1090 / 30, places=3)
        self.assertEqual(result["duration_scale"], 1 / 1.1)

    def test_adaptive_duration_contract_is_frame_bounded_and_legacy_is_unchanged(self):
        segment = {"source_id": "scene-1", "source_in": 0, "source_out": 30,
                   "timeline_in": 0, "timeline_out": 30, "playback_speed": 1,
                   "transition": {"duration": 0}}
        valid = {"duration_mode": "adaptive", "requested_duration": 30,
                 "total_duration": 30, "segments": [segment]}
        self.assertEqual(cinematic.validate_duration_contract(valid), [])
        short = {**valid, "requested_duration": 29, "total_duration": 29,
                 "segments": [{**segment, "source_out": 29, "timeline_out": 29}]}
        self.assertIn("adaptive_duration_out_of_range", cinematic.validate_duration_contract(short))

        legacy = {"requested_duration": 45, "total_duration": 45,
                  "segments": [{**segment, "source_out": 45, "timeline_out": 45}]}
        self.assertEqual(cinematic.validate_duration_contract(legacy), [])

    def test_adaptive_plan_gate_uses_actual_total_not_preferred_midpoint(self):
        plan = {
            "duration_mode": "adaptive", "duration_range": {"min_seconds": 30, "max_seconds": 60},
            "requested_duration": 30, "total_duration": 30, "source_duration": 60,
            "segments": [{"source_id": "scene-1", "source_in": 0, "source_out": 30,
                           "timeline_in": 0, "timeline_out": 30, "playback_speed": 1,
                           "transition": {"duration": 0}}],
            "semantic_timeline": {"status": "PASS", "target_frames": 1200,
                                  "total_frames": 900, "min_target_frames": 900,
                                  "max_target_frames": 1800, "source_intervals": []},
        }
        gate = cinematic.plan_only_gate(plan, 60)
        self.assertEqual(gate["status"], "PASS")
        self.assertEqual(gate["full_sequence"]["target_frames"], 1200)
        self.assertEqual(gate["full_sequence"]["total_frames"], 900)

    def test_story_renderer_contract_does_not_add_video_tail_or_fades(self):
        source = (cinematic.Path(__file__).resolve().parent.parent /
                  "data" / "users" / "u_local" / "cinematic" /
                  "cin-c25759997c4643" / "source.mkv")
        if not source.is_file():
            self.skipTest("historical Bullet Train source is not available")
        graph = cinematic._story_video_finish_filter(45.0, active_speaker_plan=False)
        self.assertNotIn("tpad=stop_mode=clone", graph)
        self.assertNotIn("fade=t=in", graph)
        self.assertNotIn("fade=t=out", graph)
        self.assertIn("trim=end_frame=1350", graph)


if __name__ == "__main__":
    unittest.main()
