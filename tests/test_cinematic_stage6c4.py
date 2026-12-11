"""Stage 6C.4 regressions for strict vertical composition and final-mix speech."""
import json
import hashlib
import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT))

from studio import cinematic  # noqa: E402


class Stage6C4Tests(unittest.TestCase):
    def test_character_edit_requires_exact_fullscreen_vertical_crop(self):
        plan = {
            "edit_mode": "character_edit",
            "target_subject_reference": {"id": "guy"},
            "segments": [
                {"timeline_in": 0, "timeline_out": 2},
                {"timeline_in": 2, "timeline_out": 4},
            ],
        }
        rows = [
            {"mode": "adaptive_foreground", "target_time_coverage": 1.0},
            {"mode": "letterbox_safe", "target_time_coverage": 1.0},
        ]
        report = cinematic.character_coverage_report(plan, rows)
        self.assertEqual(report["vertical_composition_target"], 1.0)
        self.assertEqual(report["vertical_composition_seconds"], 0.0)
        self.assertEqual(report["vertical_composition_status"], "BLOCKED")

    def test_quality_gate_rejects_music_only_final_mix_when_dialogue_stem_exists(self):
        with tempfile.TemporaryDirectory(prefix="pc-stage6c4-audio-") as temp:
            root = pathlib.Path(temp)
            output = root / "result.mp4"
            dialogue = root / "dialogue-component.wav"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                "-i", "sine=frequency=440:sample_rate=48000", "-t", "2",
                "-ac", "2", str(dialogue),
            ], check=True)
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                "-i", "color=c=black:s=1080x1920:r=30:d=2",
                "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000",
                "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "48000", "-ac", "2", str(output),
            ], check=True)
            plan = {
                "requested_duration": 2,
                "total_duration": 2,
                "source_duration": 2,
                "edit_mode": "cinematic_story",
                "track_id": "trk-test",
                "captions": {"mode": "off", "audio_mode": "dialogue_music"},
                "retained_dialogue_timeline": {
                    "selection": "selected_dialogue",
                    "words": [{"w": "Говори", "s": 0.5, "e": 1.5}],
                    "windows": [{"source_segment": "s0", "source_s": 0.5, "source_e": 1.5}],
                },
                "segments": [{
                    "source_id": "s0", "source_in": 0, "source_out": 2,
                    "timeline_in": 0, "timeline_out": 2,
                    "playback_speed": 1.0, "transition": {"duration": 0},
                }],
            }
            verification = cinematic._verify_final_audio_presence(
                output, dialogue, [{"start": 0.5, "end": 1.5}])
            self.assertEqual(verification["status"], "FAIL", json.dumps(verification, indent=2))
            (root / "audio-metrics.json").write_text(json.dumps({
                "version": "cinematic-audio-6c1",
                "final_mix": {"true_peak": {"status": "MEASURED", "dbtp": -2},
                               "loudness": {"status": "MEASURED", "integrated_lufs": -15,
                                             "short_term_lufs": {"samples": 1}}},
                "speech_music_balance": {"status": "MEASURED", "within_default_target": True},
                "final_audio_verification": verification,
            }), encoding="utf-8")
            result = cinematic.quality_gate(plan, output)
            self.assertFalse(result["checks"]["final_mix_speech_presence"])
            self.assertIn("final_mix_speech_presence", result["technical_errors"])

    def test_quality_gate_accepts_render_options_for_staged_signature_metadata(self):
        with tempfile.TemporaryDirectory(prefix="pc-stage6c4-signature-") as temp:
            root = pathlib.Path(temp)
            output = root / "result.mp4"
            captions_timeline = root / "captions-timeline.json"
            captions_ass = root / "captions.ass"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                "-i", "color=c=black:s=1080x1920:r=30:d=2",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", "-ac", "2",
                str(output),
            ], check=True)
            captions_ass.write_text("[Script Info]\n[Events]\n", encoding="utf-8")
            captions_timeline.write_text(json.dumps({
                "source": "render-time-source-bound-signature",
                "render_policy": "peakcut-signature-v3.1",
                "ass_sha256": hashlib.sha256(captions_ass.read_bytes()).hexdigest(),
                "words": [],
            }), encoding="utf-8")
            plan = {
                "requested_duration": 2, "total_duration": 2, "source_duration": 2,
                "edit_mode": "cinematic_story", "product_profile": "cinematic-story-v3",
                "caption_render_policy": "peakcut-signature-v3.1",
                "captions": {"mode": "on", "audio_mode": "original_audio"},
                "segments": [{
                    "source_id": "s0", "source_in": 0, "source_out": 2,
                    "timeline_in": 0, "timeline_out": 2, "playback_speed": 1.0,
                    "transition": {"duration": 0},
                }],
            }
            result = cinematic.quality_gate(
                plan, output, captions_timeline, captions_ass,
                {"caption_mode": "on", "caption_render_policy": "peakcut-signature-v3.1"},
            )
            self.assertNotIn("name 'options' is not defined", result["technical_errors"])


if __name__ == "__main__":
    unittest.main()
