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


if __name__ == "__main__":
    unittest.main()
