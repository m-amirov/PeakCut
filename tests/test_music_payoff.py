import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from studio import music_payoff as mp

SR = 8000


def pulse(at, length=40):
    t = np.arange(int(length * SR)) / SR
    return .02 * np.sin(2*np.pi*220*t) + .32 * np.sin(2*np.pi*110*t) * ((t >= at) & (t < at+.15))


def fixture():
    seg = {"timeline_in": 30.0, "timeline_out": 31.4, "source_in": 100, "source_out": 101.4,
           "visual_role": "payoff", "visual_subject_role": "action_or_object",
           "visual_subject_evidence": {"dialogue_active": False}, "required_dialogue_unit_ids": [],
           "transition": {"duration": 0}}
    plan = {"product_profile": "cinematic-story-v3", "total_duration": 40, "music_offset": 7.0,
            "segments": [seg], "semantic_dialogue_units": [{"start": 92, "end": 99}],
            "retained_dialogue_timeline": {"ducking": {"windows": [{"start": 1, "end": 28}]}}}
    opts = {"sound_design_policy": mp.VERSION, "product_profile": "cinematic-story-v3", "edit_mode": "cinematic_story",
            "duration_mode": "adaptive", "audio_mode": "dialogue_music", "beat_sync": True, "effect_music_accents": True}
    return plan, opts


def design(plan, opts, samples, sr=SR):
    return mp.build(plan, opts, samples, sr, bounds={0: (900, 942)})


class MusicPayoffTests(unittest.TestCase):
    def test_onset_measured_not_bpm(self):
        attacks = mp.onsets(pulse(30.12), SR)
        self.assertTrue(any(abs(x["time"]-30.12) <= .01 for x in attacks))
        t = np.arange(2*SR)/SR
        self.assertEqual(mp.onsets(.2*np.sin(2*np.pi*220*t), SR), [])
        self.assertEqual(mp.onsets(np.zeros(2*SR), SR), [])

    def test_source_offset_and_frame_aligned_in_shot_accent(self):
        plan, opts = fixture()
        report = design(plan, opts, pulse(30.12))
        cue = report["cue"]
        self.assertEqual(report["sync_evidence"], "SOURCE_ENERGY_ATTACK_MEASURED_NOT_BEAT")
        self.assertAlmostEqual(cue["source_track_time"], 37.12, places=2)
        self.assertLessEqual(abs(cue["effect_error_ms"]), 1000/30)
        self.assertGreater(cue["cut_error_ms"], 1000/30)
        self.assertTrue(all(-3 <= row[1] <= 0 for row in report["gain_points"]))
        self.assertEqual(plan["music_offset"], 7)
        self.assertEqual(mp.verify_stem(report, pulse(30.12), SR, True)["status"], "STEM_ATTACK_WITHIN_ONE_FRAME")
        self.assertEqual(mp.verify_stem(report, pulse(30.5), SR, True)["status"], "STEM_ATTACK_NOT_ALIGNED")
        self.assertEqual(mp.verify_stem(report, pulse(30.12), SR, False)["status"], "VISUAL_ACCENT_NOT_APPLIED")

    def test_intro_delay_maps_selected_music_to_output(self):
        plan, opts = fixture()
        opts["audio_mode"] = "dialogue_intro_music"
        plan["retained_dialogue_timeline"]["music_start_after_intro"] = 2.5
        report = design(plan, opts, pulse(27.62))
        self.assertAlmostEqual(report["cue"]["source_onset_timeline"], 30.12, places=2)
        self.assertAlmostEqual(report["cue"]["source_track_time"], 34.62, places=2)
        self.assertEqual(report["music_delay"], 2.5)

    def test_legacy_and_missing_or_unproven_evidence(self):
        plan, opts = fixture()
        self.assertEqual(mp.build(plan, {**opts, "sound_design_policy": "legacy"}, pulse(30.12), SR)["status"], "NOT_APPLICABLE")
        self.assertEqual(mp.build(plan, opts, None, SR)["status"], "MUSIC_PCM_NOT_AVAILABLE")
        self.assertEqual(mp.build(plan, opts, pulse(.1, 1), SR)["status"], "MUSIC_PCM_INCOMPLETE")
        self.assertIsNone(mp.build(plan, opts, pulse(20), SR)["cue"])
        self.assertIsNone(mp.build(plan, {**opts, "beat_sync": False}, pulse(30.12), SR)["cue"])
        for patch in ({"required_dialogue_unit_ids": ["u"]}, {"visual_subject_evidence": {}},
                      {"transition": {"duration": .1}}, {"visual_subject_role": "speaking_subject"}):
            bad = {**plan, "segments": [{**plan["segments"][0], **patch}]}
            self.assertIsNone(design(bad, opts, pulse(30.12))["cue"])
        bad = {**plan, "semantic_dialogue_units": [{"start": 100.1, "end": 100.4}]}
        self.assertIsNone(design(bad, opts, pulse(30.12))["cue"])
        bad = {**plan, "retained_dialogue_timeline": {"ducking": {"windows": [{"start": 30, "end": 31}]}}}
        self.assertIsNone(design(bad, opts, pulse(30.12))["cue"])
        self.assertEqual(mp.volume_filter({"gain_points": [[0, 1], [4, 0]]}), "")

    def test_integer_frame_clock_and_phase_ceiling(self):
        plan, opts = fixture()
        seg = plan["segments"][0]
        plan["segments"] = [{"timeline_in": 0, "timeline_out": 30, "transition": {"duration": 0}}, seg,
                            {"timeline_in": 31.4, "timeline_out": 40, "transition": {"duration": 0}}]
        bounds = mp.frame_bounds(plan, [900, 42, 258])
        self.assertEqual(bounds[1], (900, 942))
        self.assertEqual(mp.build(plan, opts, pulse(30.12), SR, bounds=bounds)["cue"]["segment_index"], 1)
        self.assertEqual(mp.frame_bounds(plan, [898, 42, 260]), {})
        plan["segments"][2]["transition"]["duration"] = .1
        self.assertEqual(mp.frame_bounds(plan, [900, 42, 258]), {})
        self.assertEqual(mp.phase_options({**opts, "effects_intensity_percent": 70}, {"visual_role": "build"})["effects_intensity_percent"], 52)
        self.assertEqual(mp.phase_options({**opts, "effects_intensity_percent": 70}, seg)["effects_intensity_percent"], 70)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg unavailable")
    def test_actual_frame_indexed_visual_accent(self):
        plan, opts = fixture()
        report = design(plan, opts, pulse(30.12))
        seg = {**plan["segments"][0], "visual_source_features": {"origin": "cached_scene_proxy", "brightness": .4}}
        opts = {**opts, "effect_transitions": True, "effects_intensity_percent": 70}
        vf = mp.accent_filter(report, {"enabled": True}, opts, seg, 0)
        self.assertTrue(vf)
        cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=64x64:r=30:d=1",
               "-vf", vf, "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"]
        data = np.frombuffer(subprocess.check_output(cmd), dtype=np.uint8).reshape(30, -1)[:, :4096]
        start = report["cue"]["local_frame"]
        self.assertEqual(int(data[start-1].mean()), int(data[0].mean()))
        self.assertGreater(data[start].mean(), data[0].mean())
        self.assertEqual(int(data[-1].mean()), int(data[0].mean()))
        self.assertEqual(mp.accent_filter(report, {"enabled": True}, opts, {**seg, "visual_source_features": {}}, 0), "")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg unavailable")
    def test_ffmpeg_gain_preserves_audio_clock_and_ceiling(self):
        report = {"gain_points": [[0, -2], [1, -2], [2, 0], [4, 0]]}
        vf = mp.volume_filter(report)
        cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:d=4",
               "-af", vf, "-f", "f32le", "-"]
        processed = np.frombuffer(subprocess.check_output(cmd), dtype=np.float32)
        cmd[cmd.index("-af")+1] = "anull"
        base = np.frombuffer(subprocess.check_output(cmd), dtype=np.float32)
        self.assertEqual(len(processed), len(base))
        self.assertEqual(len(base), 192000)
        self.assertLessEqual(np.max(np.abs(processed)), np.max(np.abs(base)) + 1e-7)
        ratio = np.linalg.norm(processed[:24000]) / np.linalg.norm(base[:24000])
        self.assertAlmostEqual(float(ratio), 10**(-2/20), places=5)
        np.testing.assert_allclose(processed[144000:], base[144000:], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
