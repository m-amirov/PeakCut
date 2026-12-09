"""Regression coverage for experimental visual direction and FFmpeg clock."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from studio import cinematic, visual_editing as ve


def fixture():
    options = {"visual_editing_policy": ve.VERSION, "product_profile": "cinematic-story-v3",
               "edit_mode": "cinematic_story", "duration_mode": "adaptive",
               "visual_preset": "natural_cinematic", "effects_intensity_percent": 100,
               "effect_micro_zoom": True, "dynamic_zoom": True, "color_grading": True,
               "effect_color_grading": True, "effect_music_accents": True}
    plan = {"product_profile": "cinematic-story-v3",
            "editing_profile": {"version": "profile-aware-editing-v1", "name": "reaction_dialogue"}}
    seg = {"source_in": 4.0, "source_out": 5.2, "timeline_in": 1.0,
           "timeline_out": 2.2, "output_duration_frames": 36,
           "visual_subject_role": "listener_reaction"}
    points = [{"time": 4 + i * 0.2, "center_x": 0.5, "center_y": 0.5,
               "box": {"x": 0.46, "y": 0.32, "w": 0.08, "h": 0.30}}
              for i in range(7)]
    return options, plan, seg, points


class VisualEditingTests(unittest.TestCase):
    def effect(self, options, plan, seg, points, **kw):
        return ve.segment_effects(ve.profile_for_plan(plan, options), plan, seg, options,
                                  trajectory=points, render_trajectory=points,
                                  width=1920, height=1080, fps=30,
                                  base_crop_safe=kw.get("safe", True),
                                  music_available=kw.get("music", False))

    def test_profile_and_legacy(self):
        opts, plan, seg, points = fixture()
        profile = ve.profile_for_plan(plan, opts)
        self.assertEqual(profile["name"], "meme_comedy")
        self.assertEqual(profile["reference_evidence"], ve.REFERENCE_STATUS)
        self.assertEqual(profile["artistic_acceptance"], "NOT_RUN")
        self.assertIsNone(ve.profile_for_plan(plan, {**opts, "visual_editing_policy": "legacy"}))
        self.assertIsNone(ve.profile_for_plan(plan, {**opts, "duration_mode": "fixed"}))
        self.assertIsNone(ve.profile_for_plan({**plan, "active_speaker_vertical_required": True}, opts))
        self.assertEqual(ve.profile_for_plan(plan, {**opts, "visual_preset": "emotional"})["name"],
                         "emotional_drama")

    def test_narrative_focus_maps_roles_without_inventing_identity(self):
        self.assertEqual(ve.narrative_focus({"visual_subject_role": "speaking_subject"}), "dialogue")
        self.assertEqual(ve.narrative_focus({"visual_subject_role": "listener_reaction"}), "reaction")
        self.assertEqual(ve.narrative_focus({"visual_subject_role": "action_or_object",
                                             "visual_role": "payoff"}), "payoff")
        policy = ve.framing_policy({"visual_subject_role": "narrative_context", "visual_role": "build"})
        self.assertEqual(policy["focus"], "dialogue")
        self.assertIn("off_without_measured_necessity", policy["camera_motion"])

    def test_off_zero_and_grade(self):
        opts, plan, seg, points = fixture()
        for patch in ({"effects_intensity_percent": 0}, {"visual_preset": "off"}):
            o = {**opts, **patch}
            self.assertEqual(ve.segment_grade(ve.profile_for_plan(plan, o), o, seg), (1, 1, 0))
            self.assertEqual(self.effect(o, plan, seg, points)[0], "null")
        profile = ve.profile_for_plan(plan, opts)
        reaction = ve.segment_grade(profile, opts, seg)
        speaker = ve.segment_grade(profile, opts, {**seg, "visual_subject_role": "speaking_subject"})
        self.assertGreater(reaction[0], speaker[0])
        self.assertEqual(ve.segment_grade(profile, {**opts, "effect_color_grading": False}, seg),
                         (1, 1, 0))

    def test_zoom_reserve_and_rejection(self):
        opts, plan, seg, points = fixture()
        graph, row = self.effect(opts, plan, seg, points)
        self.assertIn("zoompan", graph)
        self.assertEqual(row["micro_zoom"], "PLANNED_SAMPLED_RESERVE")
        self.assertEqual(self.effect(opts, plan, seg, points, safe=False)[0], "null")
        self.assertEqual(self.effect(opts, plan, seg, points[:2])[0], "null")
        self.assertEqual(self.effect(opts, plan, seg, [points[0], points[3], points[-1]])[0], "null")
        edge = [{**p, "box": {"x": 0.35, "y": 0.32, "w": 0.12, "h": 0.3}} for p in points]
        self.assertEqual(self.effect(opts, plan, seg, edge)[0], "null")
        malformed = [{**p, "box": {"x": float("nan"), "y": 0, "w": 0.1, "h": 0.1}} for p in points]
        self.assertEqual(self.effect(opts, plan, seg, malformed)[0], "null")

    def test_marker_requires_real_music_and_aligned_non_dialogue_cut(self):
        opts, plan, seg, points = fixture()
        opts["visual_preset"] = "phonk_aura"
        plan.update(beat_sync=True, sync_mode="beats", rhythm_confidence=0.8, music_offset=2.0)
        seg.update(visual_subject_role="action_or_object", music_beat_reference=3.0,
                   sync_error_frames=0, sync_point_type="hard_cut")
        graph, row = self.effect(opts, plan, seg, points, music=True)
        self.assertIn("eq=brightness", graph)
        self.assertEqual(row["music_accents"], "PLANNED_CUT_MARKER_ACCENT")
        self.assertEqual(self.effect(opts, plan, seg, points)[0], "null")
        self.assertEqual(self.effect(opts, plan, {**seg, "music_beat_reference": 3.2}, points, music=True)[0], "null")
        self.assertEqual(self.effect(opts, plan, {**seg, "required_dialogue_unit_ids": ["unit"]}, points, music=True)[0], "null")

    def test_inline_budget_drops_only_optional_filters(self):
        opts, plan, seg, points = fixture()
        optional, visual = self.effect(opts, plan, seg, points)
        rows = [{"micro_zoom": visual["micro_zoom"], "music_accents": visual["music_accents"],
                 "visual_editing": visual}]
        original = f"[0:v]crop=1080:1920,vignette,{optional},hflip,setsar=1[v0];[1:v]null[v1]"
        result = ve.drop_inline_effects(original, [(0, optional)], rows, "hflip")
        self.assertEqual(result, "[0:v]crop=1080:1920,vignette,hflip,setsar=1[v0];[1:v]null[v1]")
        self.assertEqual(rows[0]["micro_zoom"], "SKIPPED_INLINE_GRAPH_BUDGET")
        self.assertEqual(visual["planned_filters"], [])
        self.assertNotIn("zoom_max", visual)

    def test_inline_budget_reserves_windows_encode_tail(self):
        # The graph is checked before codec/metadata arguments are appended.
        # This size used to be reported as fitting, then failed with WinError
        # 206 on the installed Windows FFmpeg when the tail was added.
        self.assertFalse(cinematic._inline_filter_graph_fits(
            ["ffmpeg", "-filter_complex"], "x" * 32200))

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg unavailable")
    def test_ffmpeg_graph_file_support_is_runtime_verified(self):
        # FFmpeg 9 accepts -/filter_complex <file>; help text alone used to
        # report the removed -filter_complex_script spelling incorrectly.
        self.assertTrue(cinematic._ffmpeg_supports_filter_complex_script())

    def test_stale_saved_segment_frames_follow_timeline_clock(self):
        segments = [{"timeline_in": 0, "timeline_out": 8.545, "output_duration_frames": 48}]
        self.assertEqual(cinematic._segment_frame_counts(segments, 256), [256])
        self.assertEqual(cinematic._segment_frame_counts(
            [{"timeline_in": 0, "timeline_out": 8.545, "output_duration_frames": 256}], 256), [256])
        stale = [{"timeline_in": 0, "timeline_out": 1, "output_duration_frames": 48},
                 {"timeline_in": 1, "timeline_out": 2, "output_duration_frames": 48}]
        self.assertEqual(cinematic._segment_frame_counts(stale, 60), [30, 30])

    def test_story_segment_frames_reconcile_rounding_to_aggregate_clock(self):
        segments = [{"timeline_in": 0, "timeline_out": 2.582},
                    {"timeline_in": 2.582, "timeline_out": 8.109},
                    {"timeline_in": 8.109, "timeline_out": 9.018}]
        counts = cinematic._segment_frame_counts(segments, 271)
        self.assertEqual(sum(counts), 271)
        self.assertEqual(counts[-1], 28)

    def test_v11_zoom_and_nested_optional_fallback(self):
        from studio import visual_finishing as vf
        opts, plan, seg, points = fixture()
        opts["visual_editing_policy"] = vf.POLICY
        profile = ve.profile_for_plan(plan, opts)
        self.assertEqual(profile["version"], vf.POLICY)
        graph, visual = self.effect(opts, plan, seg, points)
        self.assertIn("1-cos", graph)
        self.assertNotIn("sin(PI", graph)
        visual["finishing"] = {"planned_filters": ["highlight_luma_bloom"],
                               "grade": [1, 1, 0, 1], "semantic_impact": "PLANNED_EXISTING_SEMANTIC_CUT"}
        rows = [{"micro_zoom": visual["micro_zoom"], "music_accents": visual["music_accents"],
                 "visual_editing": visual}]
        original = f"[0:v]crop=1080:1920,{graph},hflip,setsar=1[v0]"
        result = ve.drop_inline_effects(original, [(0, graph)], rows, "hflip", reason="SKIPPED_OPTIONAL_FILTER_ERROR")
        self.assertEqual(result, "[0:v]crop=1080:1920,hflip,setsar=1[v0]")
        self.assertEqual(visual["finishing"]["planned_filters"], [])
        self.assertEqual(visual["finishing"]["semantic_impact"], "SKIPPED_OPTIONAL_FILTER_ERROR")
        self.assertNotIn("grade", visual["finishing"])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg unavailable")
    def test_render_preserves_frames_geometry_and_changes_pixels(self):
        opts, plan, seg, points = fixture()
        graph, _ = self.effect(opts, plan, seg, points)
        with tempfile.TemporaryDirectory(prefix="peakcut-visual-") as directory:
            root = Path(directory)
            hashes = []
            for name, vf in (("before", "null"), ("after", graph)):
                output = root / (name + ".mkv")
                subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                                "testsrc2=s=1080x1920:r=30:d=1.2",
                                "-vf", vf, "-c:v", "ffv1", "-threads", "2", str(output)], check=True)
                probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames",
                    "-select_streams", "v:0", "-show_entries", "stream=width,height,nb_read_frames,r_frame_rate",
                    "-of", "json", str(output)]))["streams"][0]
                self.assertEqual((probe["width"], probe["height"], probe["nb_read_frames"], probe["r_frame_rate"]),
                                 (1080, 1920, "36", "30/1"))
                digest = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(output),
                                                  "-f", "framemd5", "-"])
                hashes.append([line.split(b",")[-1].strip() for line in digest.splitlines()
                               if line and not line.startswith(b"#")])
            self.assertEqual([len(x) for x in hashes], [36, 36])
            self.assertNotEqual(hashes[0], hashes[1])


if __name__ == "__main__":
    unittest.main()
