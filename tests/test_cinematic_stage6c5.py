"""Stage 6C.5 regressions for dialogue preservation and balanced ducking."""
import copy
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from studio import cinematic  # noqa: E402


class Stage6C5Tests(unittest.TestCase):
    def test_dialogue_music_marks_every_selected_segment_as_source_audio(self):
        plan = {
            "segments": [{"source_id": "shot-1", "source_in": 10, "source_out": 12,
                          "timeline_in": 0, "timeline_out": 2, "playback_speed": 1.0}],
            "total_duration": 2,
        }
        timeline = cinematic._dialogue_timeline([], plan, {"audio_mode": "dialogue_music"})
        self.assertTrue(timeline["all_source_audio"])
        self.assertEqual(timeline["selection"], "all_source_audio")

    def test_short_reply_is_not_dropped_when_another_phrase_has_punctuation(self):
        words = [
            {"w": "Да", "s": 0.10, "e": 0.24, "source_segment": "s1", "source_s": 10.10, "source_e": 10.24},
            {"w": "Понятно.", "s": 1.80, "e": 2.20, "source_segment": "s2", "source_s": 20.80, "source_e": 21.20},
        ]
        result = cinematic._dialogue_timeline(words, {"total_duration": 3}, {"audio_mode": "dialogue_music"})
        self.assertEqual([row["w"] for row in result["words"]], ["Да", "Понятно."])
        self.assertEqual(result["dropped_incomplete_phrases"], 0)

    def test_ducking_uses_one_union_envelope_and_new_defaults(self):
        options = cinematic.normalize_options({"audio_mode": "dialogue_music"})
        self.assertEqual(options["ducking_depth_db"], 6.0)
        self.assertEqual(options["ducking_attack_ms"], 80)
        self.assertEqual(options["ducking_release_ms"], 350)
        expression = cinematic._ducking_volume_expression(
            {"retained_dialogue_timeline": {"ducking": {"windows": [
                {"start": 1.0, "end": 2.0}, {"start": 1.5, "end": 2.5}
            ]}}}, options)
        self.assertEqual(expression.count("volume="), 1)
        self.assertIn("0.501187", expression)

    def test_balanced_envelope_is_accepted_by_ffmpeg(self):
        with tempfile.TemporaryDirectory(prefix="pc-stage6c5-duck-") as temp:
            root = pathlib.Path(temp)
            music = root / "music.wav"
            output = root / "music-component.wav"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                            "-i", "sine=frequency=880:sample_rate=48000", "-t", "3", str(music)], check=True)
            plan = {"total_duration": 3, "music_offset": 0, "retained_dialogue_timeline": {
                "ducking": {"windows": [{"start": 0.4, "end": 0.9}, {"start": 1.4, "end": 1.9},
                                            {"start": 2.1, "end": 2.5}]}}}
            options = cinematic.normalize_options({"audio_mode": "dialogue_music", "music_volume_db": -8})
            cinematic._render_music_component(music, plan, options, output)
            self.assertTrue(output.is_file() and output.stat().st_size > 0)

    def test_final_asr_failure_never_removes_immutable_dialogue_windows(self):
        plan = {"total_duration": 4, "retained_dialogue_timeline": {
            "audio_windows": [
                {"start": 0.5, "end": 1.2, "source_segment": "s1", "source_s": 10, "source_e": 10.7},
                {"start": 2.0, "end": 2.8, "source_segment": "s2", "source_s": 20, "source_e": 20.8},
            ],
            "immutable_speech_intervals": [
                {"start": 0.5, "end": 1.2, "source_segment": "s1"},
                {"start": 2.0, "end": 2.8, "source_segment": "s2"},
            ],
            "windows": [], "phrases": [], "words": [], "ducking": {"windows": []},
        }}
        before = copy.deepcopy(plan)
        with tempfile.TemporaryDirectory(prefix="pc-stage6c5-retry-") as temp:
            changed = cinematic._filter_dialogue_after_final_asr(
                plan, {"audio_mode": "dialogue_music"}, {
                    "status": "FAIL",
                    "unsupported_windows": [{"start": 2.0, "end": 2.8}],
                    "windows": [{"start": 0.5, "end": 1.2, "status": "PASS", "final_asr_word_count": 2},
                                {"start": 2.0, "end": 2.8, "status": "FAIL", "final_asr_word_count": 0}],
                }, None, pathlib.Path(temp))
        self.assertFalse(changed)
        self.assertEqual(plan, before)


if __name__ == "__main__":
    unittest.main()
