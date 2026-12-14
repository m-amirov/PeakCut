import unittest
from unittest.mock import patch
from types import SimpleNamespace
from studio import editorial_quality_v1 as eq


class EditorialQualityTests(unittest.TestCase):
    def plan(self, **kw):
        return {"edit_mode": "cinematic_story", "total_duration": 53.233,
                "segments": [{"timeline_in": 0, "timeline_out": 53.233,
                              "visual_role": "payoff", "visual_subject_role": "speaking_subject"}], **kw}

    def codes(self, r):
        return {f["code"] for f in r["findings"]}

    def test_decoded_short_unplanned_tail(self):
        r = eq.report(self.plan(), tail={"status": "MEASURED", "cuts": [52.867]})
        f = next(f for f in r["findings"] if f["code"] == "short_decoded_tail_cut")
        self.assertAlmostEqual(f["evidence"]["tail_seconds"], .366)
        self.assertFalse(f["evidence"]["matches_planned_cut"])
        self.assertEqual(r["auto_repair"], "NOT_APPLIED")

    def test_intentional_short_tail_still_review_only(self):
        p = self.plan(segments=[{"timeline_in": 0, "timeline_out": 52.9},
                                {"timeline_in": 52.9, "timeline_out": 53.233, "visual_role": "resolution"}])
        r = eq.report(p, tail={"status": "MEASURED", "cuts": [52.91]})
        f = next(f for f in r["findings"] if f["code"] == "short_decoded_tail_cut")
        self.assertTrue(f["evidence"]["matches_planned_cut"])
        self.assertEqual(r["artistic_acceptance"], "NOT_RUN")
        self.assertIn("short_planned_final_segment", self.codes(r))

    def test_clipped_and_unresolved_distinct(self):
        crop = {"crop_diagnostics": [
            {"visual_subject_role": "speaking_subject", "subject_framing_v2":
                {"status": "SAMPLED_PATH_PROVEN", "applied_path_audit":
                    {"status": "MEASURED", "clipped_samples": 2, "sample_count": 8}}},
            {"visual_subject_role": "listener_reaction"},
            {"visual_subject_role": "meaningful_object"}]}
        codes = self.codes(eq.report(self.plan(), crop))
        self.assertIn("subject_clipped_samples", codes)
        self.assertIn("subject_focus_unproven", codes)

    def test_music_and_caption_evidence(self):
        p = self.plan(music_climax_alignment={"status": "MEASURED_HEURISTIC",
            "target_role": "heuristic_70_percent", "target_montage_time": 37,
            "alignment_error_seconds": -1.056})
        codes = self.codes(eq.report(p, captions={"words": [{"s": 53, "e": 54, "w": "word"}]}))
        self.assertTrue({"music_payoff_target_unproven", "music_peak_alignment_offset",
                         "caption_word_beyond_output"} <= codes)

    def test_tail_probe_relative_time_and_timeout(self):
        with patch.object(eq.subprocess, "run", return_value=SimpleNamespace(
                returncode=0, stderr="n: 0 pts_time:2.633659")):
            result = eq.decoded_tail_cuts("clip.mp4", 53.233)
        self.assertEqual(result["cuts"], [52.867])
        with patch.object(eq.subprocess, "run", side_effect=OSError):
            self.assertEqual(eq.decoded_tail_cuts("clip.mp4", 53)["status"], "NOT_MEASURED")

    def test_no_evidence_not_acceptance_and_non_story(self):
        r = eq.report(self.plan(segments=[]))
        self.assertEqual(r["evidence_coverage"]["decoded_tail"], "NOT_MEASURED")
        self.assertEqual(r["artistic_acceptance"], "NOT_RUN")
        self.assertEqual(r["status"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(eq.report({})["status"], "NOT_APPLICABLE")

    def test_missing_plan_does_not_invent_unplanned_cut_or_payoff(self):
        r = eq.report(self.plan(segments=[]), tail={"status": "MEASURED", "cuts": [52.867]})
        self.assertEqual(self.codes(r), {"short_decoded_tail_cut"})
        self.assertIsNone(r["findings"][0]["evidence"]["matches_planned_cut"])

    def correction_plan(self, **kw):
        plan = {
            "edit_mode": "cinematic_story", "total_duration": 30.3, "requested_duration": 30.3,
            "duration_mode": "adaptive", "duration_range": {"min_seconds": 30, "max_seconds": 60},
            "source_scene_boundaries": [{"id": "scene-0001", "start": 90.0},
                                         {"id": "scene-0002", "start": 105.5}],
            "segments": [
                {"source_id": "scene-0001::dialogue-1", "event_id": "event-1",
                 "semantic_block_id": "block-1",
                 "source_in": 100.0, "source_out": 105.0, "timeline_in": 0.0, "timeline_out": 30.0,
                 "visual_role": "payoff", "visual_subject_role": "speaking_subject",
                 "required_dialogue_unit_ids": ["dialogue-1"]},
                {"source_id": "scene-0002::story-vad-gap-1", "event_id": "story-vad-gap-1",
                 "semantic_block_id": "gap-1",
                 "source_in": 107.0, "source_out": 107.3, "timeline_in": 30.0, "timeline_out": 30.3,
                 "visual_role": "resolution", "visual_subject_role": "action_or_object",
                 "required_dialogue_unit_ids": []},
            ],
            "retained_dialogue_timeline": {"words": [{"w": "готово", "s": 4.5, "e": 4.9,
                "source_s": 104.5, "source_e": 104.9, "source_segment": "scene-0001::dialogue-1"}]},
            "semantic_timeline": {"status": "PASS", "fps": 30, "total_frames": 159,
                "total_seconds": 5.3, "selected_block_ids": ["block-1", "gap-1"],
                "selected_variant_ids": ["block-1:variant", "gap-1:variant"],
                "source_intervals": [{"source_id": "scene-0001::dialogue-1", "start": 100,
                                      "end": 105, "source_in": 100, "source_out": 105,
                                      "semantic_block_id": "block-1", "required_dialogue_unit_ids": ["dialogue-1"]},
                                     {"source_id": "scene-0002::story-vad-gap-1", "start": 107,
                                      "end": 107.3, "source_in": 107, "source_out": 107.3,
                                      "semantic_block_id": "gap-1"}]},
            "director_sequence": {"block_ids": ["block-1", "gap-1"],
                                  "rows": [{"block_id": "block-1"}, {"block_id": "gap-1"}],
                                  "transition_reasons": ["source-bound"]},
            "captions": {"word_count": 1},
        }
        plan.update(kw)
        return plan

    def test_source_bound_terminal_vad_gap_is_corrected(self):
        original = self.correction_plan()
        corrected, report = eq.apply_bounded_corrections(original)
        self.assertEqual(report["status"], "CORRECTED_RECHECK_PENDING")
        self.assertEqual(report["cycles"], 1)
        self.assertEqual(len(corrected["segments"]), 1)
        self.assertEqual(corrected["total_duration"], 30.0)
        self.assertEqual(corrected["retained_dialogue_timeline"]["words"][0]["w"], "готово")
        self.assertEqual(corrected["editorial_correction"]["source_bound_evidence"]["candidate_scene"], "scene-0002")
        self.assertEqual(corrected["semantic_timeline"]["selected_block_ids"], ["block-1"])

    def test_dialogue_near_endpoint_is_review_only(self):
        original = self.correction_plan(retained_dialogue_timeline={"words": [{
            "w": "нет", "s": 5.05, "e": 5.2, "source_s": 107.05, "source_e": 107.2,
            "source_segment": "scene-0002::story-vad-gap-1"}]})
        corrected, report = eq.apply_bounded_corrections(original)
        self.assertEqual(report["status"], "REVIEW_REQUIRED")
        self.assertEqual(report["unresolved_findings"][0]["evidence"]["dialogue"]["status"], "PROVEN_DIALOGUE")
        self.assertEqual(corrected["total_duration"], original["total_duration"])

    def test_intentional_reaction_never_auto_removed(self):
        original = self.correction_plan(segments=[
            {"source_id": "scene-0001::dialogue-1", "source_in": 100, "source_out": 105,
             "timeline_in": 0, "timeline_out": 5, "visual_role": "payoff",
             "visual_subject_role": "speaking_subject", "required_dialogue_unit_ids": ["dialogue-1"]},
            {"source_id": "scene-0002::story-vad-gap-reaction", "event_id": "story-vad-gap-reaction",
             "source_in": 107, "source_out": 107.3, "timeline_in": 5, "timeline_out": 5.3,
             "visual_role": "resolution", "visual_subject_role": "listener_reaction",
             "required_dialogue_unit_ids": []},
        ])
        corrected, report = eq.apply_bounded_corrections(original)
        self.assertEqual(report["status"], "REVIEW_REQUIRED")
        self.assertEqual(len(corrected["segments"]), 2)

    def test_missing_scene_boundary_evidence_is_review_only(self):
        original = self.correction_plan(source_scene_boundaries=[])
        corrected, report = eq.apply_bounded_corrections(original)
        self.assertEqual(report["status"], "REVIEW_REQUIRED")
        self.assertEqual(report["unresolved_findings"][0]["evidence"]["reason"], "scene_boundary_evidence_missing")
        self.assertEqual(corrected["segments"][-1]["source_id"], original["segments"][-1]["source_id"])

    def test_correction_cancel_rolls_back(self):
        original = self.correction_plan()
        corrected, report = eq.apply_bounded_corrections(original, cancel=lambda: True)
        self.assertEqual(report["status"], "CANCELLED")
        self.assertEqual(corrected, original)

    def test_corrected_recheck_status_requires_clean_measured_report(self):
        plan = self.correction_plan()
        plan["source_scene_boundaries"].insert(0, {"id": "scene-0000", "start": 80.0})
        plan["segments"] = [
            {"source_id": "scene-0000::hook", "source_in": 90, "source_out": 91,
             "timeline_in": 0, "timeline_out": 1, "visual_role": "hook",
             "visual_subject_role": "action_or_object", "required_dialogue_unit_ids": []},
            {**plan["segments"][0], "timeline_in": 1, "timeline_out": 30},
            {**plan["segments"][1], "timeline_in": 30, "timeline_out": 30.3},
        ]
        plan["total_duration"] = plan["requested_duration"] = 30.3
        corrected, _ = eq.apply_bounded_corrections(plan)
        result = eq.report(corrected, tail={"status": "MEASURED", "cuts": []})
        self.assertEqual(result["status"], "CORRECTED_RECHECK_PASSED")
        self.assertEqual(result["auto_repair"], "APPLIED_SOURCE_BOUND")


if __name__ == "__main__":
    unittest.main()
