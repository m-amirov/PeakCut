"""Focused regressions for audio-only rebalancing and FFmpeg process safety."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("PEAKCUT_DATA", tempfile.mkdtemp(prefix="peakcut-render-resilience-data-"))
os.environ.setdefault("DATABASE_URL", "")
sys.path.insert(0, str(ROOT))

from studio import cinematic  # noqa: E402


class CinematicRenderResilienceTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg unavailable")
    def test_audio_only_mux_keeps_decoded_video_frames(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-audio-only-") as directory:
            root = Path(directory)
            source = root / "source.mp4"
            speech = root / "speech.wav"
            music = root / "music.wav"
            output = root / "rebalanced.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                "-i", "testsrc2=size=128x72:rate=15", "-f", "lavfi",
                "-i", "sine=frequency=440:sample_rate=48000", "-t", "1.5",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(source),
            ], check=True)
            for path, frequency in ((speech, 330), (music, 880)):
                subprocess.run([
                    "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                    "-i", f"sine=frequency={frequency}:sample_rate=48000", "-t", "1.5",
                    "-c:a", "pcm_s16le", str(path),
                ], check=True)
            options = {"export_metadata": {}, "audio_language": "ru", "caption_language": "ru"}
            before = cinematic._decoded_video_frame_digest(source)
            cinematic._mux_rebalanced_audio(source, speech, music, output, 1.5, options)
            after = cinematic._decoded_video_frame_digest(output)
            self.assertEqual(before["sha256"], after["sha256"])
            self.assertEqual(before["decoded_frames"], after["decoded_frames"])
            self.assertEqual(cinematic._probe(output)["has_audio"], True)

    def test_first_candidate_is_preserved_before_retry(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-preserve-candidate-") as directory:
            root = Path(directory)
            candidate = root / "result.candidate.mp4"
            candidate.write_bytes(b"first usable candidate")
            relative = cinematic._preserve_rebalance_candidate({"id": "cin-test", "dir": str(root)}, candidate)
            preserved = root / relative
            self.assertTrue(preserved.is_file())
            self.assertEqual(preserved.read_bytes(), candidate.read_bytes())
            self.assertTrue(candidate.is_file())

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg unavailable")
    def test_audio_only_rebalance_reuses_candidate_and_records_identity(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-audio-only-flow-") as directory:
            root = Path(directory)
            source = root / "first-candidate.mp4"
            music = root / "selected-music.wav"
            speech_stem = root / "dialogue-component.wav"
            music_stem = root / "music-component.wav"
            output = root / "rebalanced-candidate.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                "-i", "testsrc2=size=128x72:rate=15", "-f", "lavfi",
                "-i", "sine=frequency=440:sample_rate=48000", "-t", "1.5",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(source),
            ], check=True)
            for path, frequency in ((music, 880), (speech_stem, 330), (music_stem, 660)):
                subprocess.run([
                    "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                    "-i", f"sine=frequency={frequency}:sample_rate=48000", "-t", "1.5",
                    "-c:a", "pcm_s16le", str(path),
                ], check=True)
            plan = {
                "total_duration": 1.5,
                "music_offset": 0.0,
                "segments": [],
                "retained_dialogue_timeline": {
                    "audio_windows": [{"start": 0.2, "end": 1.0}],
                },
            }
            options = {"audio_mode": "test", "music_volume_db": -3.0,
                       "export_metadata": {}, "audio_language": "ru", "caption_language": "ru"}
            job = {"id": "cin-test", "dir": str(root)}
            report = cinematic._audio_only_rebalance(job, source, music, plan, options, output)
            self.assertEqual(report["status"], "PASS")
            self.assertTrue(report["audio_only"])
            self.assertEqual(report["video_stream"], "COPIED")
            self.assertTrue(report["video_frame_identity"]["decoded_video_frames_identical"])
            self.assertTrue((root / report["preserved_candidate"]).is_file())
            self.assertTrue((root / "audio-rebalance.json").is_file())
            self.assertTrue(output.is_file())

    def test_render_heartbeat_persists_real_frames_and_terminal_error(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-render-heartbeat-") as directory:
            root = Path(directory)
            report = cinematic._render_progress_reporter({"dir": str(root)})
            report({"stage": "Rendering video", "phase": "rendering_video", "fraction": 0.4,
                    "frame": 12, "total_frames": 30, "status": "complete"})
            payload = (root / "render-progress.json").read_text(encoding="utf-8")
            self.assertIn('"frame": 12', payload)
            report({"stage": "Rendering video", "phase": "terminal", "fraction": 0.4,
                    "status": "failed", "error": "watchdog"})
            payload = (root / "render-progress.json").read_text(encoding="utf-8")
            self.assertIn('"status": "failed"', payload)
            self.assertIn('"error": "watchdog"', payload)

    def test_stderr_is_drained_before_process_wait(self):
        script = "import sys; sys.stderr.write('x' * 200000); sys.stderr.flush()"
        cinematic._ffmpeg_cancel([sys.executable, "-c", script], watchdog_seconds=5)

    def test_watchdog_reports_inactive_stage(self):
        started = time.monotonic()
        with self.assertRaises(cinematic.FFmpegWatchdogTimeout):
            cinematic._ffmpeg_cancel([sys.executable, "-c", "import time; time.sleep(3)"],
                                     stage="watchdog-test", watchdog_seconds=0.4)
        self.assertLess(time.monotonic() - started, 2.5)

    def test_cancellation_terminates_child(self):
        started = time.monotonic()
        with self.assertRaises(cinematic.Cancelled):
            cinematic._ffmpeg_cancel([sys.executable, "-c", "import time; time.sleep(30)"],
                                     cancel=lambda: time.monotonic() - started > 0.25,
                                     stage="cancel-test", watchdog_seconds=5)
        self.assertLess(time.monotonic() - started, 5)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg unavailable")
    def test_ffmpeg_progress_callback_reports_real_completion(self):
        events = []
        cinematic._ffmpeg_cancel([
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
            "-i", "testsrc2=size=16x16:rate=10", "-t", "0.5", "-f", "null", "-",
        ], progress=events.append, stage="progress-test", expected_duration=0.5)
        self.assertTrue(events)
        self.assertTrue(any(event.get("status") == "complete" for event in events))
        self.assertTrue(any(float(event.get("fraction") or 0) > 0 for event in events))


if __name__ == "__main__":
    unittest.main()
