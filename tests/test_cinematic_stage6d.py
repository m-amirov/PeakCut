"""Stage 6D semantic units and dialogue-boundary regressions."""
from __future__ import annotations

import copy
from pathlib import Path
import unittest
from unittest.mock import patch

from studio import cinematic
from studio import cinematic_stage6d as stage6d


def _scenes():
    return [
        {"id": "s1", "start": 0.0, "end": 1.0, "duration": 1.0, "visual_group_id": "g1"},
        {"id": "s2", "start": 1.0, "end": 2.0, "duration": 1.0, "visual_group_id": "g1"},
        {"id": "s3", "start": 5.0, "end": 6.0, "duration": 1.0, "visual_group_id": "g2"},
    ]


def _events():
    return [
        {"id": "event-1", "start": 0.0, "end": 2.0, "duration": 2.0,
         "shot_ids": ["s1", "s2"], "dialogue": "I can do this now.",
         "dominant_visual_group": "g1", "face_shot_count": 2},
        {"id": "event-2", "start": 5.0, "end": 6.0, "duration": 1.0,
         "shot_ids": ["s3"], "dialogue": "Run.",
         "dominant_visual_group": "g2", "face_shot_count": 1},
    ]


class Stage6DTests(unittest.TestCase):
    def test_story_visual_roles_do_not_promote_listener_to_speaker(self):
        role, evidence = cinematic._story_visual_subject_role(
            {"face_detected": True}, 10.0, 11.0, True, None)
        self.assertEqual(role, "listener_reaction")
        self.assertEqual(evidence["status"], "NOT_CONFIRMED")

        role, evidence = cinematic._story_visual_subject_role(
            {"face_detected": True, "face_box": {"x": 0.25, "y": 0.2, "w": 0.2, "h": 0.35},
             "subject_detections": [{"track_id": "subject-1", "x": 0.25, "y": 0.2, "w": 0.2, "h": 0.35}]},
            10.0, 11.0, True,
            {"eligible_intervals": [{"status": "ELIGIBLE", "source_start": 10.0,
                                      "source_end": 11.0, "face_track_id": "track-1",
                                      "crop_trajectory": {"actual_safe_vertical": True, "points": [
                                          {"time": 10.0, "box": {"x": 0.25, "y": 0.2, "w": 0.2, "h": 0.35}},
                                          {"time": 11.0, "box": {"x": 0.25, "y": 0.2, "w": 0.2, "h": 0.35}}]}}]})
        self.assertEqual(role, "speaking_subject")
        self.assertEqual(evidence["status"], "CONFIRMED")
        self.assertEqual(evidence["matched_subject_id"], "subject-1")
        self.assertTrue(evidence["crop_anchor"]["actual_safe_vertical"])

    def test_story_visual_roles_reject_asd_for_a_different_face(self):
        role, evidence = cinematic._story_visual_subject_role(
            {"face_detected": True, "face_box": {"x": 0.70, "y": 0.2, "w": 0.15, "h": 0.35},
             "subject_detections": [{"track_id": "subject-right", "x": 0.70, "y": 0.2, "w": 0.15, "h": 0.35}]},
            10.0, 11.0, True,
            {"eligible_intervals": [{"status": "ELIGIBLE", "source_start": 10.0,
                                      "source_end": 11.0, "face_track_id": "track-left",
                                      "crop_trajectory": {"actual_safe_vertical": True, "points": [
                                          {"time": 10.0, "box": {"x": 0.25, "y": 0.2, "w": 0.15, "h": 0.35}},
                                          {"time": 11.0, "box": {"x": 0.25, "y": 0.2, "w": 0.15, "h": 0.35}}]}}]})
        self.assertEqual(role, "listener_reaction")
        self.assertEqual(evidence["status"], "NOT_CONFIRMED")
        self.assertEqual(evidence["asd_match_status"], "asd_subject_match_not_unique")

    def test_story_solver_candidates_do_not_claim_safe_composition(self):
        candidates = cinematic._story_solver_candidates(
            [{"id": "block-1", "source_event_id": "event-1",
              "source_intervals": [{"source_id": "shot-1", "start": 0.0, "end": 1.0}],
              "dialogue_units": []}],
            [{"id": "shot-1", "start": 0.0, "end": 1.0, "reframe_center_x": 0.5,
              "reframe_center_y": 0.5}])
        self.assertEqual(len(candidates), 1)
        self.assertFalse(candidates[0]["crop_anchor"]["actual_safe_vertical"])
        self.assertEqual(candidates[0]["crop_anchor"]["composition_status"], "NOT_PROVEN")

    def test_story_caption_recheck_replaces_only_bounded_source_words(self):
        words = [
            {"w": "What", "s": 10.0, "e": 10.3, "source_s": 10.0, "source_e": 10.3},
            {"w": "you", "s": 10.3, "e": 10.5, "source_s": 10.3, "source_e": 10.5},
            {"w": "need", "s": 10.5, "e": 11.0, "source_s": 10.5, "source_e": 11.0},
            {"w": "keep", "s": 12.0, "e": 12.3, "source_s": 12.0, "source_e": 12.3},
        ]
        result, report = cinematic._apply_story_caption_recheck(
            words,
            {"segments": [{"source_id": "scene-1", "source_in": 9.0, "source_out": 11.5}]},
            {"_story_caption_recheck": {"version": "test", "model": {"provider": "cpu"},
                                         "source_sha256": "source", "canonical_index_sha256": "index",
                                         "paid_ai_calls": 0, "replacements": [{
                                             "source_start": 10.0, "source_end": 11.0,
                                             "words": [{"w": "Очень", "source_s": 10.1, "source_e": 10.6}]}]}})
        self.assertEqual(report["status"], "APPLIED")
        self.assertEqual([row["w"] for row in result], ["Очень", "keep"])
        self.assertEqual(result[0]["source_segment"], "scene-1")

    def test_story_local_variant_rejects_partial_complete_dialogue_unit(self):
        block = {"dialogue_units": [{"id": "unit-1", "start": 1.0, "end": 2.0,
                                     "complete": True}]}
        self.assertFalse(cinematic._story_variant_preserves_complete_units(
            {"source_intervals": [{"source_in": 1.0, "source_out": 1.999}]}, block))
        self.assertTrue(cinematic._story_variant_preserves_complete_units(
            {"source_intervals": [{"source_in": 1.0, "source_out": 2.0}]}, block))

    def test_local_story_quality_checks_only_selected_complete_units(self):
        units = [
            {"id": "unit-1", "start": 0.0, "end": 1.0, "complete": True,
             "words": [{"word_id": "word-1", "w": "hello", "s": 0.1, "e": 0.3}]},
            {"id": "unit-2", "start": 1.0, "end": 2.0, "complete": True,
             "words": [{"word_id": "word-2", "w": "later", "s": 1.1, "e": 1.3}]},
        ]
        plan = {
            "semantic_status": "local_conversation",
            "semantic_blocks": [{"id": "block-1", "source_connected": True,
                                  "source_event_id": "event-1", "source_event_ids": ["event-1"],
                                  "source_intervals": [{"source_id": "shot-1", "start": 0.0, "end": 2.0}],
                                  "required_dialogue_unit_ids": ["unit-1", "unit-2"]}],
            "semantic_dialogue_units": units,
            "semantic_timeline": {"required_dialogue_unit_ids": ["unit-1"]},
            "director_sequence": {"block_ids": ["block-1"], "transition_reasons": []},
            "segments": [{"source_id": "shot-1", "event_id": "event-1",
                           "semantic_block_id": "block-1", "source_in": 0.0, "source_out": 1.0}],
            "retained_dialogue_timeline": {"words": [units[0]["words"][0]]},
        }
        report = stage6d.semantic_quality_report(plan)
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["checks"]["dialogue_boundary_integrity"])
        self.assertTrue(report["checks"]["caption_coverage"])

    def test_search_budget_enforces_absolute_memory_limit(self):
        with patch.object(stage6d, "_private_memory_bytes", side_effect=[100, 201]):
            budget = stage6d.SearchBudget({"absolute_memory_limit_bytes": 200})
            self.assertFalse(budget.tick())
        self.assertIn("absolute_memory_bytes", budget.report()["limit_reasons"])

    def test_search_budget_accepts_stage_memory_baseline(self):
        with patch.object(stage6d, "_private_memory_bytes", return_value=500):
            budget = stage6d.SearchBudget({"memory_baseline_bytes": 200, "max_memory_bytes": 250})
            self.assertEqual(budget.report()["baseline_private_bytes"], 200)
            self.assertEqual(budget.report()["memory_baseline_source"], "provided")

    def _variant(self, block_id, source_id, start, end, *, text="", required=None,
                 parent_shot_id=None, semantic_relevance="source-backed character action"):
        return {
            "block_id": block_id,
            "variant_id": f"{block_id}:variant-1",
            "source_intervals": [{
                "source_id": source_id,
                "parent_shot_id": parent_shot_id or source_id,
                "source_in": start,
                "source_out": end,
                "identity_evidence": {"status": "confirmed", "source": "test"},
                "crop_evidence": {"status": "confirmed", "source": "test"},
                "dialogue_boundary_evidence": {"status": "confirmed", "source": "test"},
            }],
            "duration_frames": round((end - start) * 30),
            "required_dialogue_unit_ids": list(required or []),
            "dialogue_continuity": {"status": "PASS"},
            "crop_evidence": {"status": "PASS"},
            "semantic_relevance": semantic_relevance,
            "allowed_edit_boundaries": [start, end],
            "allowed_transitions": ["hard_cut"],
            "full_dialogue_text": [text] if text else [],
            "eligible": True,
        }

    def test_41_seconds_is_not_reduced_by_legacy_pacing_cap(self):
        variants = [self._variant(f"block-{index:02d}", f"scene-{index:02d}", index * 10, index * 10 + 10)
                    for index in range(4)]
        solved = stage6d.solve_semantic_timeline(
            variants, {"block_ids": [f"block-{index:02d}" for index in range(4)]},
            target_frames=900)
        self.assertEqual(solved["status"], "PASS")
        self.assertEqual(solved["total_frames"], 900)
        self.assertEqual(len(solved["source_intervals"]), 3)

    def test_complete_long_utterance_is_atomic_against_pacing_max(self):
        variant = self._variant("block-01", "speech", 0, 6, text="A complete long line.", required=["dialogue-1"])
        solved = stage6d.solve_semantic_timeline(
            [variant], {"block_ids": ["block-01"]}, target_frames=180)
        self.assertEqual(solved["status"], "PASS")
        self.assertEqual(solved["source_intervals"][0]["source_out"], 6)
        self.assertEqual(solved["required_dialogue_unit_ids"], ["dialogue-1"])

    def test_duration_scale_selects_source_frames_before_output_speed(self):
        variant = self._variant("block-01", "speech", 0, 2, text="A complete line.", required=["dialogue-1"])
        solved = stage6d.solve_semantic_timeline(
            [variant], {"block_ids": ["block-01"]}, target_frames=30, duration_scale=0.5)
        self.assertEqual(solved["status"], "PASS")
        self.assertEqual(solved["target_frames"], 30)
        self.assertEqual(solved["total_frames"], 30)
        self.assertEqual(solved["duration_scale"], 0.5)
        self.assertEqual(solved["source_intervals"][0]["source_duration_frames"], 60)
        self.assertEqual(solved["source_intervals"][0]["output_duration_frames"], 30)

    def test_speed_accounting_uses_source_intervals_not_ceil_variant_frames(self):
        variant = self._variant("block-01", "speech", 0, 1.24, required=["dialogue-1"])
        variant["duration_frames"] = 38
        # A variant duration may be ceil-quantized to 38 source frames, while
        # its immutable interval contains only 37.2 frames. Speed-up must not
        # turn that fractional reserve into extra output capacity.
        self.assertEqual(stage6d._scaled_variant_frames(variant, 1 / 1.1, 30), 33)

    def test_solver_uses_block_variants_and_preserves_director_order(self):
        variants = [
            self._variant("block-a", "a", 0, 2, text="First."),
            self._variant("block-b", "b", 10, 14, text="Second."),
            self._variant("block-c", "c", 20, 24, text="Third."),
        ]
        solved = stage6d.solve_semantic_timeline(
            variants, {"block_ids": ["block-a", "block-b", "block-c"]}, target_frames=300)
        self.assertEqual(solved["status"], "PASS")
        self.assertEqual(solved["selected_block_ids"], ["block-a", "block-b", "block-c"])
        self.assertEqual([row["source_id"] for row in solved["source_intervals"]], ["a", "b", "c"])
        self.assertEqual(solved["full_dialogue_text"], ["First.", "Second.", "Third."])

    def test_solver_preserves_variant_frames_when_expanding_multiple_visual_intervals(self):
        variant = self._variant("block-a", "a", 0, 4.11)
        variant["source_intervals"] = [
            {"source_id": "a", "parent_shot_id": "a", "source_in": 0.0, "source_out": 4.11},
            {"source_id": "b", "parent_shot_id": "b", "source_in": 5.0, "source_out": 5.25},
        ]
        variant["duration_frames"] = 131
        solved = stage6d.solve_semantic_timeline(
            [variant], {"block_ids": ["block-a"]}, target_frames=131)
        self.assertEqual(solved["status"], "PASS")
        self.assertEqual(sum(row["output_duration_frames"] for row in solved["source_intervals"]), 131)
        self.assertEqual([row["output_duration_frames"] for row in solved["source_intervals"]], [123, 8])

    def test_solver_rejects_impossible_plan_before_render(self):
        variant = self._variant("block-a", "a", 0, 2)
        solved = stage6d.solve_semantic_timeline(
            [variant], {"block_ids": ["block-a"]}, target_frames=900)
        self.assertEqual(solved["status"], "BLOCKED")
        self.assertEqual(solved["total_frames"], 60)
        gate = cinematic.plan_only_gate({"requested_duration": 30, "total_duration": 2,
                                         "segments": [], "semantic_timeline": solved}, 60)
        self.assertEqual(gate["status"], "BLOCKED")
        self.assertIn("duration", gate["errors"])

    def test_overlapping_intervals_are_not_counted_twice(self):
        block = {"id": "block-1", "source_event_id": "event-1", "source_intervals": [
            {"source_id": "s1", "start": 0, "end": 3}], "dialogue_units": [],
            "required_dialogue_unit_ids": [], "allowed_edit_boundaries": [0, 3]}
        variants = stage6d.block_capacity_variants(
            [block], [{"id": "s1", "start": 0, "end": 3}], [
                {"id": "s1", "start": 0, "end": 2, "target_subject_evidence": {"status": "confirmed"}},
                {"id": "s1::sub-1.0-3.0", "start": 1, "end": 3,
                 "target_subject_evidence": {"status": "confirmed"}},
            ])
        self.assertEqual(variants[0]["capacity_seconds"], 2.0)

    def test_variant_pruning_preserves_the_longest_reachable_duration(self):
        scenes = [{"id": f"s{index}", "start": float(index), "end": float(index + 1), "duration": 1.0}
                  for index in range(100)]
        block = {"id": "block-long", "source_event_id": "event-long",
                 "source_intervals": [{"source_id": row["id"], "start": row["start"], "end": row["end"]}
                                       for row in scenes], "dialogue_units": [],
                 "required_dialogue_unit_ids": [], "allowed_edit_boundaries": [0, 100]}
        approved = [{"id": row["id"], "start": row["start"], "end": row["end"],
                     "identity_evidence": {"status": "confirmed"}, "crop_evidence": {"status": "confirmed"},
                     "dialogue_boundary_evidence": {"status": "PASS", "active_intervals": []}}
                    for row in scenes]
        result = stage6d.block_capacity_variants([block], scenes, approved)[0]
        self.assertEqual(result["capacity_seconds"], 100.0)
        self.assertEqual(result["variants_before_pruning"], result["variants_after_pruning"])

    def test_dialogue_block_can_select_one_complete_utterance(self):
        block = {"id": "block-dialogue", "source_event_id": "event-dialogue",
                 "source_intervals": [{"source_id": "s1", "start": 0, "end": 2}],
                 "dialogue_units": [{"id": "u1", "start": 0.2, "end": 0.8, "complete": True, "text": "First."},
                                     {"id": "u2", "start": 1.2, "end": 1.8, "complete": True, "text": "Second."}],
                 "required_dialogue_unit_ids": ["u1", "u2"], "allowed_edit_boundaries": [0, 2]}
        approved = [{"id": "s1", "start": 0, "end": 1,
                     "identity_evidence": {"status": "confirmed"}, "crop_evidence": {"status": "confirmed"},
                     "dialogue_boundary_evidence": {"status": "PASS"}}]
        result = stage6d.block_capacity_variants([block], [{"id": "s1", "start": 0, "end": 2}], approved)[0]
        selected = [row for row in result["variants"] if row["eligible"] and row["required_dialogue_unit_ids"]]
        self.assertTrue(selected)
        self.assertEqual(selected[0]["required_dialogue_unit_ids"], ["u1"])
        self.assertNotIn("u2", selected[0]["required_dialogue_unit_ids"])

    def test_solver_keeps_same_duration_states_with_different_source_footprints(self):
        first = self._variant("block-a", "a-first", 0, 1)
        second = self._variant("block-a", "a-second", 10, 11)
        only_followup = self._variant("block-b", "b-followup", 0.5, 1.5)
        solved = stage6d.solve_semantic_timeline(
            [first, second, only_followup], {"block_ids": ["block-a", "block-b"]}, target_frames=60)
        self.assertEqual(solved["status"], "PASS")
        self.assertEqual(solved["reachability_status"], "FEASIBLE")
        self.assertEqual(solved["total_frames"], 60)
        self.assertEqual([row["source_id"] for row in solved["source_intervals"]], ["a-second", "b-followup"])

    def test_solver_exact_duration_dp_keeps_reachable_target_with_many_trim_variants(self):
        grouped = []
        block_ids = []
        for block_index in range(10):
            block_id = f"trim-{block_index}"
            block_ids.append(block_id)
            variants = []
            for frames in range(1, 101):
                start = block_index * 10.0
                end = start + frames / 30.0
                variant = self._variant(block_id, f"source-{block_index}-{frames}", start, end)
                variant["variant_id"] = f"{block_id}:variant-{frames:03d}"
                variant["variant_kind"] = "visual_interlude"
                variants.append(variant)
            grouped.append({"block_id": block_id, "variants": variants,
                            "variants_before_pruning": len(variants),
                            "variants_after_pruning": len(variants)})
        solved = stage6d.solve_semantic_timeline(grouped, {"block_ids": block_ids}, target_frames=900)
        self.assertEqual(solved["status"], "PASS")
        self.assertEqual(solved["reachability_status"], "FEASIBLE")
        self.assertEqual(solved["total_frames"], 900)

    def test_solver_rejects_actual_overlap_between_trim_variants(self):
        full = self._variant("block-visual", "visual", 0, 2)
        full["variant_kind"] = "visual_interlude"
        trimmed = self._variant("block-visual", "visual-trim", 0, 1.9)
        trimmed["variant_kind"] = "visual_interlude"
        solved = stage6d.solve_semantic_timeline(
            [full, trimmed], {"block_ids": ["block-visual"]}, target_frames=117)
        self.assertEqual(solved["status"], "BLOCKED")
        self.assertEqual(solved["reachability_status"], "INSUFFICIENT_VERIFIED_MATERIAL")
        self.assertEqual(solved["total_frames"], 60)

    def test_planning_mode_keeps_stage6c5_stable_and_semantic_explicit(self):
        stable = cinematic.normalize_options({})
        self.assertEqual(stable["planning_mode"], "stage6c5")
        self.assertFalse(stable["semantic_director_v3"])
        self.assertFalse(stable["semantic_director_only"])
        semantic = cinematic.normalize_options({"planning_mode": "semantic_director"})
        self.assertEqual(semantic["planning_mode"], "semantic_director")
        self.assertTrue(semantic["semantic_director_v3"])
        self.assertTrue(semantic["semantic_director_only"])
        legacy = cinematic.normalize_options({"semantic_director_v3": True})
        self.assertEqual(legacy["planning_mode"], "semantic_director")
        with self.assertRaises(ValueError):
            cinematic.normalize_options({"planning_mode": "hidden_downgrade"})

    def test_incomplete_dialogue_rejects_only_actual_selected_interval_overlap(self):
        incomplete = {"complete": False, "source_segments": ["scene-1"],
                      "source_s": 10.0, "source_e": 11.0, "words": []}
        outside = {"segments": [{"source_id": "scene-1::sub-1.0-2.0", "source_in": 1.0,
                                  "source_out": 2.0}],
                   "retained_dialogue_timeline": {"phrases": [incomplete]}}
        self.assertEqual(cinematic._incomplete_dialogue_shot_ids(outside), [])
        overlapping = copy.deepcopy(outside)
        overlapping["segments"][0] = {"source_id": "scene-1::sub-10.2-11.8", "source_in": 10.2,
                                       "source_out": 11.8}
        self.assertEqual(cinematic._incomplete_dialogue_shot_ids(overlapping),
                         ["scene-1::sub-10.2-11.8"])

        preserved_audio = copy.deepcopy(overlapping)
        preserved_audio["retained_dialogue_timeline"]["all_source_audio"] = True
        self.assertEqual(cinematic._incomplete_dialogue_shot_ids(preserved_audio), [])

    def test_caption_timeline_restores_selected_semantic_completion_proof(self):
        plan = {
            "segments": [{"source_id": "scene-1", "source_in": 10.0, "source_out": 10.4,
                          "required_dialogue_unit_ids": ["u1"]}],
            "semantic_dialogue_units": [{"id": "u1", "start": 10.0, "end": 10.4, "complete": True,
                                         "words": [{"w": "Done.", "s": 10.0, "e": 10.4}]}],
        }
        words = [{"w": "Done.", "s": 10.0, "e": 10.4, "source_segment": "scene-1",
                  "source_s": 10.0, "source_e": 10.4}]
        timeline = cinematic._dialogue_timeline(words, plan, {"audio_mode": "dialogue_music"})
        self.assertEqual(len(timeline["phrases"]), 1)
        self.assertTrue(timeline["phrases"][0]["complete"])
        self.assertEqual(timeline["phrases"][0]["boundary_proof"], "semantic_complete_source_interval")

    def test_visual_vad_silent_interval_has_bounded_frame_trim_variants(self):
        block = {"id": "block-visual", "source_event_id": "event-visual", "source_intervals": [
            {"source_id": "s1", "start": 0, "end": 3}], "dialogue_units": [],
            "required_dialogue_unit_ids": [], "allowed_edit_boundaries": [0, 3]}
        variants = stage6d.block_capacity_variants(
            [block], [{"id": "s1", "start": 0, "end": 3}], [{
                "id": "s1", "start": 0, "end": 3,
                "target_subject_evidence": {"status": "confirmed"},
                "crop_evidence": {"status": "confirmed"},
                "dialogue_boundary_evidence": {"status": "PASS", "safe_intervals": [{"start": 0, "end": 3}]},
            }])
        rows = variants[0]["variants"]
        self.assertTrue(any(row["duration_frames"] == 90 for row in rows))
        self.assertTrue(any(row["duration_frames"] == 60 for row in rows))
        trimmed = next(row for row in rows if row["duration_frames"] == 85)
        self.assertEqual(trimmed["duration_variation"]["type"], "visual_vad_silent_frame_trim")
        self.assertEqual(trimmed["source_intervals"][0]["source_out"], 2.833)

    def test_visual_capacity_uses_vad_safe_subinterval_inside_speech_shot(self):
        block = {"id": "block-visual", "source_event_id": "event-visual", "source_intervals": [
            {"source_id": "s1", "start": 0, "end": 3}], "dialogue_units": [],
            "required_dialogue_unit_ids": [], "allowed_edit_boundaries": [0, 3]}
        approved = [{"id": "s1", "start": 0, "end": 3,
                     "identity_evidence": {"status": "confirmed"},
                     "crop_evidence": {"status": "confirmed"},
                     "dialogue_boundary_evidence": {"status": "PASS",
                                                     "active_intervals": [{"start": 0, "end": 1}],
                                                     "safe_intervals": [{"start": 1, "end": 3}]}}]
        result = stage6d.block_capacity_variants([block], [{"id": "s1", "start": 0, "end": 3}], approved)[0]
        self.assertTrue(any(row["source_intervals"][0]["source_in"] == 1.0 and
                            row["source_intervals"][0]["source_out"] == 3.0
                            for row in result["variants"]))
        self.assertFalse(any(row["source_intervals"][0]["source_in"] == 0.0 and
                             row["source_intervals"][0]["source_out"] == 3.0
                             for row in result["variants"]))

    def test_vad_uses_selected_audio_track(self):
        source_info = {"audio_streams": [
            {"audio_ordinal": 0, "language": "ru"},
            {"audio_ordinal": 1, "language": "en"},
        ]}
        seen = []
        with patch.object(cinematic, "_audio_samples", side_effect=lambda *args, **kwargs: seen.append(kwargs["audio_ordinal"]) or __import__("numpy").ones(8000)), \
             patch.object(cinematic, "_energy_vad_windows", return_value=[]):
            safe, evidence = cinematic._safe_visual_intervals_from_vad(
                Path("source.mkv"), source_info, 0, 1, {"audio_track_index": 1, "audio_language": "ru"})
        self.assertEqual(seen, [1])
        self.assertEqual(evidence["audio_track"]["audio_ordinal"], 1)
        self.assertEqual(safe, [(0, 1)])

    def test_preflight_checks_all_candidates_not_accepted_count(self):
        scenes = [{"id": f"s{index}", "start": index * 2.0, "end": index * 2.0 + 1.0,
                   "duration": 1.0, "target_subject_evidence": {"status": "confirmed"}}
                  for index in range(4)]
        notes = {"status": "available", "global_candidate_shot_ids": [row["id"] for row in scenes]}
        events = [{"id": f"e{index}", "start": row["start"], "end": row["end"],
                   "shot_ids": [row["id"]]} for index, row in enumerate(scenes)]
        with patch.object(cinematic, "_sample_segment_crop", return_value=((0.5, 0.5), "test", [{"x": 0.5}], {"coverage": 1.0})):
            accepted, report = cinematic._strict_vertical_preflight(
                Path("source.mkv"), {"duration": 10, "audio_streams": []}, scenes, events, scenes[:1], notes,
                {"id": "ref"}, options={"audio_track_index": 0})
        self.assertEqual(report["candidate_count"], 4)
        self.assertEqual(len(accepted), 4)
        self.assertNotIn("early_stop", report)

    def test_unverified_intervals_are_not_rejections(self):
        audit = stage6d.capacity_audit(
            scenes=[{"id": "s1", "start": 0, "end": 2}], blocks=[],
            strict_vertical={"interval_audit": [{"source_id": "s1", "status": "not_checked",
                                                  "stage": "crop", "reason": "pending"}]},
            requested_duration=2)
        self.assertEqual(audit["interval_status_counts"]["not_checked"], 1)
        self.assertEqual(audit["interval_status_counts"]["rejected"], 0)
    def test_finished_dialogue_can_cross_sequential_shots(self):
        words = [
            {"w": "I", "s": 0.20, "e": 0.35},
            {"w": "can", "s": 0.40, "e": 0.55},
            {"w": "do", "s": 0.80, "e": 0.92},
            {"w": "this", "s": 1.08, "e": 1.24},
            {"w": "now.", "s": 1.30, "e": 1.60, "context_end_proven": True},
        ]
        units = stage6d.build_dialogue_units(words, _scenes(), context_complete=True)
        self.assertEqual(len(units), 1)
        self.assertTrue(units[0]["complete"])
        self.assertEqual(units[0]["source_shot_ids"], ["s1", "s2"])
        self.assertEqual(units[0]["text"], "I can do this now.")

    def test_caption_coverage_normalises_edge_punctuation_between_asr_passes(self):
        unit_word = {"w": "море.", "s": 1.0, "e": 1.4}
        retained = [{"w": "море", "s": 1.0, "e": 1.4}]
        self.assertTrue(stage6d._caption_word_present(unit_word, retained))

    def test_punctuation_without_a_real_pause_does_not_prove_a_boundary(self):
        words = [
            {"w": "Really.", "s": 0.10, "e": 0.25},
            {"w": "Yes", "s": 0.27, "e": 0.40},
            {"w": "now.", "s": 1.00, "e": 1.20},
        ]
        units = stage6d.build_dialogue_units(words, _scenes())
        self.assertEqual(len(units), 2)
        self.assertEqual(units[0]["text"], "Really. Yes")
        self.assertFalse(units[0]["boundary_proof"] == "punctuation_only")

    def test_forced_max_split_is_not_a_finished_utterance(self):
        words = [
            {"w": "I", "s": 0.10, "e": 0.20},
            {"w": "need", "s": 0.24, "e": 0.36},
            {"w": "to", "s": 0.40, "e": 0.48},
            {"w": "leave", "s": 0.52, "e": 0.70},
        ]
        units = stage6d.build_dialogue_units(words, _scenes(), max_words=2, context_complete=True)
        self.assertEqual([unit["text"] for unit in units], ["I need to leave"])
        self.assertFalse(units[0]["complete"])
        self.assertEqual(units[0]["boundary_proof"], "unproven_context_boundary")

    def test_terminal_punctuation_without_context_or_vad_is_unproven(self):
        words = [{"w": "Finished.", "s": 0.10, "e": 0.35}]
        units = stage6d.build_dialogue_units(words, _scenes())
        self.assertFalse(units[0]["complete"])
        self.assertEqual(units[0]["boundary_proof"], "unproven_context_boundary")

    def test_vad_silence_after_last_word_can_prove_boundary(self):
        words = [{"w": "Finished.", "s": 0.10, "e": 0.35, "context_end": 1.0}]
        units = stage6d.build_dialogue_units(
            words, _scenes(), vad_windows=[{"start": 0.0, "end": 0.35}], context_complete=True)
        self.assertTrue(units[0]["complete"])
        self.assertEqual(units[0]["boundary_proof"], "vad_pause_after")

    def test_unrelated_phrases_of_one_character_are_not_one_block(self):
        words = [
            {"w": "I", "s": 0.20, "e": 0.35}, {"w": "can", "s": 0.40, "e": 0.55},
            {"w": "do", "s": 0.80, "e": 0.92}, {"w": "this", "s": 1.08, "e": 1.24},
            {"w": "now.", "s": 1.30, "e": 1.60},
            {"w": "Run.", "s": 5.10, "e": 5.40},
        ]
        blocks = stage6d.build_semantic_blocks(_events(), _scenes(), words)
        self.assertEqual(len(blocks), 2)
        self.assertNotEqual(blocks[0]["id"], blocks[1]["id"])
        self.assertEqual(blocks[0]["dialogue_units"][0]["text"], "I can do this now.")
        self.assertEqual(blocks[1]["dialogue_units"][0]["text"], "Run.")
        self.assertFalse(blocks[0]["transition_to_next"]["reason"])

    def test_director_sequence_preserves_non_chronological_order_and_requires_links(self):
        blocks = stage6d.build_semantic_blocks(_events(), _scenes(), [])
        notes = {
            "semantic_status": "available",
            "sequence": [
                {"block_id": blocks[1]["id"], "reason": "Hook", "transition_reason": "Cut from command to setup."},
                {"block_id": blocks[0]["id"], "reason": "Payoff", "transition_reason": "Return to the earlier setup."},
            ],
        }
        sequence = stage6d.director_sequence(notes, blocks)
        self.assertEqual(sequence["block_ids"], [blocks[1]["id"], blocks[0]["id"]])
        self.assertEqual(sequence["transition_reasons"], ["Cut from command to setup.", "Return to the earlier setup."])
        self.assertEqual(sequence["status"], "PASS")

    def test_semantic_quality_rejects_missing_transition_justification(self):
        blocks = stage6d.build_semantic_blocks(_events(), _scenes(), [])
        plan = {
            "semantic_blocks": blocks,
            "director_sequence": {"block_ids": [blocks[0]["id"], blocks[1]["id"]],
                                   "transition_reasons": [""]},
            "segments": [
                {"source_id": "s1", "event_id": "event-1", "semantic_block_id": blocks[0]["id"],
                 "source_in": 0, "source_out": 1, "timeline_in": 0, "timeline_out": 1,
                 "playback_speed": 1.0, "transition": {"duration": 0}},
                {"source_id": "s3", "event_id": "event-2", "semantic_block_id": blocks[1]["id"],
                 "source_in": 5, "source_out": 6, "timeline_in": 1, "timeline_out": 2,
                 "playback_speed": 1.0, "transition": {"duration": 0}},
            ],
        }
        report = stage6d.semantic_quality_report(plan)
        self.assertFalse(report["checks"]["transition_reasoning"])
        self.assertIn("transition_reasoning", report["errors"])

    def test_quality_report_does_not_mutate_plan(self):
        blocks = stage6d.build_semantic_blocks(_events(), _scenes(), [])
        plan = {"semantic_blocks": blocks, "segments": [], "director_sequence": {"block_ids": []}}
        before = copy.deepcopy(plan)
        stage6d.semantic_quality_report(plan)
        self.assertEqual(plan, before)

    def test_source_connected_is_not_constant_true(self):
        events = [{"id": "event-x", "start": 0.0, "end": 2.0, "shot_ids": ["missing"], "dialogue": ""}]
        blocks = stage6d.build_semantic_blocks(events, _scenes(), [])
        self.assertFalse(blocks[0]["source_connected"])

    def test_quality_report_rejects_missing_and_repeated_director_blocks(self):
        blocks = stage6d.build_semantic_blocks(_events(), _scenes(), [])
        plan = {
            "semantic_blocks": blocks,
            "director_sequence": {"block_ids": [blocks[0]["id"], blocks[1]["id"]],
                                   "transition_reasons": ["to second", "back again"]},
            "segments": [
                {"source_id": "s1", "semantic_block_id": blocks[0]["id"], "source_in": 0, "source_out": 1},
                {"source_id": "s3", "semantic_block_id": blocks[1]["id"], "source_in": 5, "source_out": 6},
                {"source_id": "s2", "semantic_block_id": blocks[0]["id"], "source_in": 1, "source_out": 2},
            ],
        }
        report = stage6d.semantic_quality_report(plan)
        self.assertFalse(report["checks"]["director_order_applied"])
        self.assertIn("director_order_applied", report["errors"])

    def test_quality_report_allows_source_bound_local_story_subset_in_order(self):
        blocks = stage6d.build_semantic_blocks(_events(), _scenes(), [])
        plan = {
            "semantic_status": "local_conversation",
            "semantic_blocks": blocks,
            "director_sequence": {"block_ids": [blocks[0]["id"], blocks[1]["id"]],
                                   "transition_reasons": ["continue"]},
            "segments": [
                {"source_id": "s1", "semantic_block_id": blocks[0]["id"], "source_in": 0, "source_out": 1},
            ],
        }
        report = stage6d.semantic_quality_report(plan)
        self.assertTrue(report["checks"]["director_order_applied"])

    def test_quality_report_uses_caption_word_ids_not_substrings(self):
        words = [{"w": "hello", "s": 0.1, "e": 0.3, "word_id": "w1", "context_end_proven": True}]
        blocks = stage6d.build_semantic_blocks(_events(), _scenes(), words)
        plan = {"semantic_blocks": blocks, "semantic_dialogue_units": blocks[0]["dialogue_units"],
                "director_sequence": {"block_ids": [blocks[0]["id"]], "transition_reasons": []},
                "segments": [{"source_id": "s1", "semantic_block_id": blocks[0]["id"],
                              "source_in": 0, "source_out": 1}],
                "retained_dialogue_timeline": {"words": [{"w": "shelloworld", "word_id": "other", "s": 0.1, "e": 0.3}]}}
        report = stage6d.semantic_quality_report(plan)
        self.assertFalse(report["checks"]["caption_coverage"])

    def test_quality_report_accepts_canonical_boundary_realignment(self):
        words = [{"w": "hello", "s": 0.10, "e": 0.30, "word_id": "legacy-window"}]
        blocks = stage6d.build_semantic_blocks(_events(), _scenes(), words)
        unit = blocks[0]["dialogue_units"][0]
        plan = {"semantic_blocks": blocks, "semantic_dialogue_units": [unit],
                "director_sequence": {"block_ids": [blocks[0]["id"]], "transition_reasons": []},
                "segments": [{"source_id": "s1", "semantic_block_id": blocks[0]["id"],
                              "source_in": 0, "source_out": 1}],
                "retained_dialogue_timeline": {"words": [{"w": "hello", "word_id": "canonical-index",
                                                             "source_s": 0.10, "source_e": 0.34}]}}
        report = stage6d.semantic_quality_report(plan)
        self.assertTrue(report["checks"]["caption_coverage"])

    def test_block_capacity_variant_keeps_complete_dialogue_atomic(self):
        blocks = stage6d.build_semantic_blocks(_events(), _scenes(), [])
        variants = stage6d.block_capacity_variants(
            blocks, _scenes(), [{"id": "s1", "start": 0.0, "end": 1.0}])
        first = next(row for row in variants if row["block_id"] == blocks[0]["id"])
        self.assertEqual(first["capacity_seconds"], 1.0)
        self.assertTrue(first["variants"][0]["complete_dialogue_atomic"])

    def test_quality_report_rejects_insufficient_block_capacity_for_utterance(self):
        words = [
            {"w": "I", "s": 0.20, "e": 0.35}, {"w": "can", "s": 0.40, "e": 0.55},
            {"w": "do", "s": 0.80, "e": 0.92}, {"w": "this", "s": 1.08, "e": 1.24},
            {"w": "now.", "s": 1.30, "e": 1.60},
        ]
        blocks = stage6d.build_semantic_blocks(_events(), _scenes(), words)
        units = stage6d.build_dialogue_units(words, _scenes())
        plan = {"semantic_blocks": blocks, "semantic_dialogue_units": units,
                "director_sequence": {"block_ids": [blocks[0]["id"]], "transition_reasons": []},
                "segments": [{"semantic_block_id": blocks[0]["id"], "source_in": 0.0, "source_out": 1.0}]}
        report = stage6d.semantic_quality_report(plan)
        self.assertFalse(report["checks"]["dialogue_boundary_integrity"])
        self.assertIn("dialogue_boundary_integrity", report["errors"])

    def test_music_accent_cannot_cut_a_required_cross_shot_utterance(self):
        scenes = [{"id": f"s{index}", "start": (index - 1) * 3.0, "end": index * 3.0,
                   "duration": 3.0, "excluded": False, "motion_intensity": 0.2,
                   "sharpness": 0.5, "brightness": 0.5, "reframe_center_x": 0.5,
                   "reframe_center_y": 0.5, "focus_mode": "saliency_or_center"}
                  for index in range(1, 6)]
        events = [{"id": f"event-{index}", "start": (index - 1) * 3.0, "end": index * 3.0,
                   "duration": 3.0, "shot_ids": [f"s{index}"], "dialogue": "",
                   "focus_mode": "saliency_or_center", "local_discovery_score": 0.5}
                  for index in range(1, 6)]
        events[0]["end"] = 6.0
        events[0]["duration"] = 6.0
        events[0]["shot_ids"] = ["s1", "s2"]
        for index, event in enumerate(events[1:], 2):
            start = float(index + 1) * 3.0
            event["start"], event["end"], event["duration"] = start, start + 3.0, 3.0
            event["shot_ids"] = [f"s{index + 1}"]
        events = events[:4]
        words = [{"w": "I", "s": 2.70, "e": 2.85}, {"w": "know", "s": 2.95, "e": 3.20},
                 {"w": "now.", "s": 3.22, "e": 3.40, "context_end_proven": True}]
        blocks = stage6d.build_semantic_blocks(events, scenes, words)
        notes = {"status": "available", "semantic_blocks": blocks,
                 "sequence": [{"block_id": block["id"], "reason": "source-backed", "transition_reason": "source-backed transition"}
                              for block in blocks]}
        options = cinematic.normalize_options({"duration": 15, "music_source": "original_audio",
                                               "audio_mode": "original_audio", "edit_mode": "cinematic_story",
                                               "caption_mode": "off", "beat_sync": True, "smooth_transitions": False})
        plan = cinematic.make_plan(Path("semantic-fixture.mp4"), {"duration": 20.0}, scenes, options, None,
                                   {"duration": 20.0, "strong_accents": [2.5]}, "test", [],
                                   ai_notes=notes, events=events)
        self.assertEqual(plan["segments"][0]["source_out"], 3.0)
        self.assertTrue(any("dialogue-0001" in row.get("required_dialogue_unit_ids", [])
                            for row in plan["segments"]))
        self.assertFalse(stage6d.semantic_quality_report({**plan, "semantic_director_required": True})["errors"])

    def test_visual_interlude_inside_speech_block_is_allowed_but_speech_overlap_is_not(self):
        block = {
            "dialogue_units": [{
                "start": 2.0, "end": 3.0, "complete": False,
                "source_interval": {"start": 2.0, "end": 3.0},
                "source_shot_ids": ["speech"],
            }]
        }
        self.assertFalse(cinematic._shot_overlaps_unproven_dialogue(
            {"start": 0.0, "end": 1.0}, block))
        self.assertTrue(cinematic._shot_overlaps_unproven_dialogue(
            {"start": 2.5, "end": 3.5}, block))

        complete = {
            "dialogue_units": [{
                "start": 2.0, "end": 4.0, "complete": True,
                "source_interval": {"start": 2.0, "end": 4.0},
                "source_shot_ids": ["speech-a", "speech-b"],
            }]
        }
        self.assertFalse(cinematic._shot_overlaps_unproven_dialogue(
            {"start": 0.0, "end": 1.0}, complete, {"speech-a"}))
        self.assertTrue(cinematic._shot_overlaps_unproven_dialogue(
            {"start": 2.0, "end": 2.8}, complete, {"speech-a"}))
        self.assertFalse(cinematic._shot_overlaps_unproven_dialogue(
            {"start": 2.0, "end": 2.8}, complete, {"speech-a", "speech-b"}))

    def test_complete_utterance_contained_in_selected_interval_survives_noisy_source_ids(self):
        complete = {"dialogue_units": [{
            "start": 2.0, "end": 2.8, "complete": True,
            "source_interval": {"start": 2.0, "end": 2.8},
            "source_shot_ids": ["speech-a", "adjacent-noise"],
        }]}
        self.assertFalse(cinematic._shot_overlaps_unproven_dialogue(
            {"start": 1.5, "end": 3.0}, complete, {"speech-a"}))

    def test_unproven_caption_phrase_produces_source_time_protection_interval(self):
        plan = {"retained_dialogue_timeline": {"phrases": [{
            "complete": False, "source_segments": ["s1"],
            "words": [{"source_segment": "s1", "source_s": 10.2, "source_e": 10.8}],
        }]}}
        self.assertEqual(cinematic._incomplete_dialogue_speech_intervals(plan),
                         {"s1": [{"start": 10.2, "end": 10.8}]})

    def test_insufficient_footage_summary_does_not_parse_error_text_as_capacity(self):
        summary = cinematic._duration_summary(
            {"error": "Insufficient suitable footage: approved shots provide about 18.0 seconds."},
            {}, {})
        self.assertEqual(summary["available"], 0.0)
        self.assertEqual(summary["available_provenance"], "NOT_MEASURED")

    def test_visual_role_is_optional_and_legacy_phase_is_normalized(self):
        blocks = stage6d.build_semantic_blocks(_events(), _scenes(), [])
        sequence = stage6d.director_sequence({"sequence": [
            {"block_id": blocks[0]["id"], "phase": "build_up", "reason": "build",
             "transition_reason": "cut", "visual_role": "build"},
            {"block_id": blocks[1]["id"], "phase": "resolution", "reason": "resolve",
             "transition_reason": "fade"},
        ]}, blocks)
        self.assertEqual([row["visual_role"] for row in sequence["rows"]], ["build", "resolution"])

    def test_solver_preserves_required_director_spine_around_optional_capacity_fallback(self):
        variants = [
            self._variant("hook", "hook-source", 0, 1),
            self._variant("build", "build-source", 10, 11),
            self._variant("fallback", "fallback-source", 20, 21),
            self._variant("climax", "climax-source", 30, 32),
        ]
        solved = stage6d.solve_semantic_timeline(
            variants,
            {"block_ids": ["hook", "build", "fallback", "climax"], "rows": [
                {"block_id": "hook", "required": True, "transition_reason": "hook to build"},
                {"block_id": "build", "required": True, "transition_reason": "build to fallback"},
                {"block_id": "fallback", "capacity_fallback": True, "transition_reason": "fallback to climax"},
                {"block_id": "climax", "required": True, "transition_reason": "climax"},
            ]},
            target_frames=150)
        self.assertEqual(solved["status"], "PASS")
        self.assertEqual(solved["selected_block_ids"], ["hook", "build", "fallback", "climax"])
        self.assertTrue(solved["source_intervals"][2]["capacity_fallback"])

    def test_caption_timeline_splits_unrelated_source_audio_at_short_gap(self):
        plan = {"segments": [
            {"source_id": "source-a", "source_in": 0, "source_out": 1,
             "timeline_in": 0, "timeline_out": 1},
            {"source_id": "source-b", "source_in": 10, "source_out": 11,
             "timeline_in": 1, "timeline_out": 2},
        ]}
        words = [
            {"w": "Davno", "s": 0.10, "e": 0.30, "source_segment": "source-a", "source_s": 0.10, "source_e": 0.30},
            {"w": "vas", "s": 1.00, "e": 1.20, "source_segment": "source-b", "source_s": 10.80, "source_e": 11.00},
        ]
        timeline = cinematic._dialogue_timeline(words, plan, {"audio_mode": "dialogue_music"})
        self.assertEqual([phrase["text"] for phrase in timeline["phrases"]], ["Davno", "vas"])


if __name__ == "__main__":
    unittest.main()
