"""Reference-informed finishing: evidence, optionality, timing and real graph."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from studio import visual_finishing as vf


def fixture():
    profile = {"enabled": True, "name": "clever_reveal"}
    options = {"effects_intensity_percent": 80, "color_grading": True,
               "effect_color_grading": True, "effect_transitions": True, "effect_music_accents": True}
    segment = {"visual_role": "payoff", "visual_subject_role": "action_or_object",
               "visual_subject_evidence": {"dialogue_active": False}, "required_dialogue_unit_ids": [],
               "source_in": 8, "source_out": 10, "timeline_in": 24, "timeline_out": 26,
               "transition": {"duration": 0},
               "visual_source_features": vf.scene_features({"brightness": .45, "sharpness": 130, "motion_intensity": .15})}
    plan = {"total_duration": 35, "segments": [segment], "semantic_dialogue_units": [{"start": 1, "end": 3}]}
    return profile, options, segment, plan


class FinishingTests(unittest.TestCase):
    def test_features_are_bounded(self):
        self.assertEqual(vf.scene_features({"brightness": float("nan"), "sharpness": -5, "motion_intensity": 2}), {})
        self.assertEqual(vf.scene_features({"brightness": .2}), {"origin": "cached_scene_proxy", "brightness": .2})

    def test_exposure_guards(self):
        profile, opts, seg, plan = fixture()
        for brightness, direction in ((.1, 1), (.9, -1)):
            segment = {**seg, "visual_source_features": vf.scene_features({"brightness": brightness, "sharpness": 100})}
            _, row = vf.finishing(profile, opts, segment, (1.10, 1.03, -.02), index=0, impact_index=None)
            c, s, b, gamma = row["grade"]
            self.assertLessEqual(c, 1.0)
            self.assertGreater((gamma - 1) * direction, 0)
            self.assertNotIn("bounded_luma_detail", row["planned_filters"])
        # A low-mid exposure can still contain deep shadows in the final crop.
        segment = {**seg, "visual_source_features": vf.scene_features({"brightness": .29, "sharpness": 100})}
        _, row = vf.finishing(profile, opts, segment, (1.10, 1.03, -.02), index=0, impact_index=None)
        self.assertEqual(row["grade"][0], 1.0)
        self.assertGreaterEqual(row["grade"][2], 0)
        self.assertNotIn("cool_shadows_warm_highlights", row["planned_filters"])
        self.assertNotIn("bounded_luma_detail", row["planned_filters"])
        _, row = vf.finishing(profile, opts, {**seg, "visual_source_features": {}}, (1.1, 1.03, -.02), index=0, impact_index=None)
        self.assertEqual(row["planned_filters"], ["exposure_guarded_grade"])

    def test_climax_eligibility_and_one_accent(self):
        profile, opts, seg, plan = fixture()
        self.assertEqual(vf.choose_impact(plan, profile, opts), 0)
        self.assertEqual(vf.choose_impact({**plan, "segments": [seg, {**seg, "timeline_in": 28, "timeline_out": 30}]}, profile, opts), 1)
        for patch in ({"visual_role": "build"}, {"required_dialogue_unit_ids": ["u"]},
                      {"visual_subject_evidence": {}}, {"transition": {"duration": .1}},
                      {"timeline_in": 1, "timeline_out": 3}, {"visual_subject_role": "speaking_subject"}):
            self.assertIsNone(vf.choose_impact({**plan, "segments": [{**seg, **patch}]}, profile, opts))
        self.assertIsNone(vf.choose_impact({**plan, "semantic_dialogue_units": [{"start": 7, "end": 9}]}, profile, opts))
        self.assertIsNone(vf.choose_impact({**plan, "semantic_dialogue_units": None}, profile, opts))
        self.assertIsNone(vf.choose_impact(plan, {**profile, "name": "emotional_drama"}, opts))
        self.assertIsNone(vf.choose_impact(plan, profile, {**opts, "effect_transitions": False}))

    def test_optional_climax_montage_uses_unique_existing_source_intervals(self):
        segments = [
            {"source_id": "scene-1::a", "event_id": "event-1", "source_in": 90,
             "source_out": 91.5, "timeline_in": 30, "timeline_out": 31.5,
             "visual_role": "resolution", "visual_subject_role": "action_or_object",
             "visual_subject_evidence": {"dialogue_active": False}, "required_dialogue_unit_ids": []},
            {"source_id": "scene-1::b", "event_id": "event-1", "source_in": 92,
             "source_out": 93.8, "timeline_in": 31.5, "timeline_out": 33.3,
             "visual_role": "resolution", "visual_subject_role": "action_or_object",
             "visual_subject_evidence": {"dialogue_active": False}, "required_dialogue_unit_ids": []},
        ]
        result = vf.choose_climax_montage({"total_duration": 35, "segments": segments},
                                          {"climax_montage_enabled": True})
        self.assertEqual(result["status"], "SELECTED_SOURCE_BOUND_MONTAGE")
        self.assertEqual(result["segment_indices"], [0, 1])
        self.assertEqual(result["music_sync"], "NOT_PROVEN")
        self.assertEqual(result["selection_mode"], "semantic_blocks_then_existing_plan_suffix")
        self.assertEqual([row["cut"] for row in result["sequence"]], ["hard_cut", "hard_cut"])
        self.assertEqual(vf.choose_climax_montage({"total_duration": 35, "segments": segments}, {} )["status"], "DISABLED")

    def test_climax_montage_rejects_dialogue_and_duplicate_intervals(self):
        _profile, _opts, seg, _plan = fixture()
        sequence = [{**seg, "source_id": "scene-1::a", "timeline_in": 30, "timeline_out": 31.5,
                     "source_in": 90, "source_out": 91.5, "visual_role": "resolution",
                     "visual_subject_role": "action_or_object", "visual_subject_evidence": {"dialogue_active": False},
                     "required_dialogue_unit_ids": [], "transition": {"duration": 0}},
                    {**seg, "source_id": "scene-1::b", "timeline_in": 31.5, "timeline_out": 33.3,
                     "source_in": 92, "source_out": 93.8, "visual_role": "resolution",
                     "visual_subject_role": "action_or_object", "visual_subject_evidence": {"dialogue_active": False},
                     "required_dialogue_unit_ids": [], "transition": {"duration": 0}}]
        base = {"total_duration": 35, "segments": sequence,
                "semantic_dialogue_units": [{"start": 1, "end": 3}],
                "retained_dialogue_timeline": {"ducking": {"windows": [{"start": 1, "end": 3}]}}}
        self.assertEqual(vf.choose_climax_montage(base, {"climax_montage_enabled": True})["status"],
                         "SELECTED_SOURCE_BOUND_MONTAGE")
        with_dialogue = {**base, "semantic_dialogue_units": [{"start": 92.5, "end": 93.0}]}
        self.assertEqual(vf.choose_climax_montage(with_dialogue, {"climax_montage_enabled": True})["status"],
                         "NO_ELIGIBLE_SOURCE_SEQUENCE")
        duplicate = [sequence[0], {**sequence[1], "source_id": sequence[0]["source_id"],
                                   "source_in": sequence[0]["source_in"], "source_out": sequence[0]["source_out"]}]
        self.assertEqual(vf.choose_climax_montage({**base, "segments": duplicate},
                                                   {"climax_montage_enabled": True})["status"],
                         "NO_ELIGIBLE_SOURCE_SEQUENCE")

    def test_finishing_toggles_and_accent_provenance(self):
        profile, opts, seg, plan = fixture()
        graph, row = vf.finishing(profile, opts, seg, (1.1, 1.03, 0), index=0, impact_index=0, music_aligned=True)
        self.assertIn("highlight_luma_bloom", row["planned_filters"])
        self.assertIn("two_frame_motion_blend", row["planned_filters"])
        self.assertEqual(row["music_accents"], "PLANNED_CUT_MARKER_ACCENT")
        _, montage_row = vf.finishing(profile, opts, seg, (1.1, 1.03, 0), index=0, impact_index=None,
                                      impact_indices={0})
        self.assertEqual(montage_row["semantic_impact"], "PLANNED_SOURCE_BOUND_CLIMAX_MONTAGE_CUT")
        _, row = vf.finishing(profile, opts, seg, (1.1, 1.03, 0), index=1, impact_index=0)
        self.assertNotIn("highlight_luma_bloom", row["planned_filters"])
        unknown = {**seg, "visual_source_features": {}}
        graph, unknown_row = vf.finishing(profile, opts, unknown, (1.1, 1.03, 0), index=0,
                                          impact_index=None, impact_indices={0})
        self.assertIn("highlight_luma_bloom", unknown_row["planned_filters"])
        self.assertNotIn("single_semantic_light_lift", unknown_row["planned_filters"])
        self.assertEqual(unknown_row["semantic_impact"], "PLANNED_SOURCE_BOUND_CLIMAX_MONTAGE_CUT")
        self.assertNotEqual(graph, "null")
        off, _ = vf.finishing({**profile, "enabled": False}, opts, seg, (1.1, 1, 0), index=0, impact_index=0)
        self.assertEqual(off, "null")
        off, _ = vf.finishing(profile, {**opts, "effect_color_grading": False, "effect_transitions": False}, seg, (1.1, 1, 0), index=0, impact_index=0)
        self.assertEqual(off, "null")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg unavailable")
    def test_render_graph_concat_and_audio_clock(self):
        profile, opts, seg, plan = fixture()
        graph, _ = vf.finishing(profile, opts, seg, (1.1, 1.03, 0), index=0, impact_index=0)
        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "out.mp4"
            # Both streams have 30 frames; concatenate with the next untouched shot.
            filtergraph = f"[0:v]settb=1/30,setpts=N,{graph},setsar=1[v0];[1:v]settb=1/30,setpts=N,setsar=1[v1];[v0][v1]concat=n=2:v=1:a=0,settb=1/30,setpts=N[v]"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-filter_complex_threads", "2",
                            "-f", "lavfi", "-i", "testsrc2=s=1080x1920:r=30:d=1",
                            "-f", "lavfi", "-i", "testsrc2=s=1080x1920:r=30:d=1",
                            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:d=2",
                            "-filter_complex", filtergraph, "-map", "[v]", "-map", "2:a",
                            "-c:v", "libx264", "-preset", "ultrafast", "-threads", "2", "-r", "30", "-fps_mode", "cfr", "-c:a", "aac", str(output)], check=True)
            data = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(output)]))
            v, a = data["streams"]
            self.assertEqual((v["width"], v["height"], v["nb_read_frames"], v["r_frame_rate"]), (1080, 1920, "60", "30/1"))
            self.assertAlmostEqual(float(v["duration"]), 2.0, places=2)
            self.assertAlmostEqual(float(a["duration"]), 2.0, places=2)
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(output), "-f", "null", "-"], check=True)


if __name__ == "__main__":
    unittest.main()
