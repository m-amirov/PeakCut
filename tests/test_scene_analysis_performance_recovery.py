import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import cinematic


class SceneAnalysisPerformanceRecoveryTests(unittest.TestCase):
    def test_scene_aggregation_is_linear_and_keeps_source_boundaries(self):
        records = [{"t": i / 2, "motion": 0.25 if i in {4, 10} else 0.01,
                    "sharpness": float(i), "brightness": 0.5, "black_ratio": 0.0}
                   for i in range(24)]
        scenes, points = cinematic._aggregate_scene_records(records, 12.0)
        self.assertEqual(points[0], 0.0)
        self.assertEqual(points[-1], 12.0)
        self.assertEqual(len(scenes), 3)
        for scene in scenes:
            self.assertGreaterEqual(scene["representative_source_timestamp"], scene["start"])
            self.assertLessEqual(scene["representative_source_timestamp"], scene["end"])

    def test_checkpoint_integrity_and_provenance_fail_closed(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-scene-checkpoint-") as tmp:
            root = Path(tmp)
            source = root / "source.mkv"
            source.write_bytes(b"source")
            checkpoint = root / cinematic.SCENE_ANALYSIS_CHECKPOINT_FILE
            records = [{"t": 0.0, "motion": 0.0, "sharpness": 1.0, "brightness": 0.5, "black_ratio": 0.0}]
            scenes = [{"id": "scene-0001", "start": 0.0, "end": 1.0,
                       "representative_source_timestamp": 0.5, "representative_frame": ""}]
            with patch.object(cinematic, "validate_video", return_value={"duration": 1.0}):
                cinematic._write_scene_checkpoint(
                    checkpoint, source=source, source_sha256="source-sha", config_fingerprint=cinematic._scene_analysis_config_fingerprint(),
                    started=0.0, stage="scene_boundaries", records=records, scenes=scenes,
                    processed_representatives=0, total_representatives=1, detector_calls=0)
            accepted, reason = cinematic._load_scene_checkpoint(
                checkpoint, "source-sha", cinematic._scene_analysis_config_fingerprint())
            self.assertIsNotNone(accepted)
            self.assertEqual(reason, "accepted")
            stale, reason = cinematic._load_scene_checkpoint(
                checkpoint, "other-source", cinematic._scene_analysis_config_fingerprint())
            self.assertIsNone(stale)
            self.assertEqual(reason, "source_fingerprint_mismatch")
            payload = json.loads(checkpoint.read_text(encoding="utf-8"))
            payload["scenes"][0]["end"] = 2.0
            checkpoint.write_text(json.dumps(payload), encoding="utf-8")
            corrupt, reason = cinematic._load_scene_checkpoint(
                checkpoint, "source-sha", cinematic._scene_analysis_config_fingerprint())
            self.assertIsNone(corrupt)
            self.assertEqual(reason, "integrity_mismatch")

    def test_ffmpeg_subprocess_timeout_is_distinct_from_stall_watchdog(self):
        with self.assertRaises(cinematic.FFmpegSubprocessTimeout):
            cinematic._ffmpeg_cancel(
                [sys.executable, "-c", "import time; time.sleep(5)"],
                stage="checkpoint-test", watchdog_seconds=30, timeout_seconds=0.1)

    def test_complete_checkpoint_is_used_without_second_feature_decode(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-scene-resume-") as tmp:
            root = Path(tmp)
            source = root / "fixture.mp4"
            output = root / "job"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                            "-i", "testsrc2=size=320x180:rate=10", "-t", "2",
                            "-pix_fmt", "yuv420p", str(source)], check=True)
            first = cinematic.analyze_scenes(source, output)
            (output / "scene-analysis.json").unlink()
            with patch.object(cinematic, "_read_scene_features", side_effect=AssertionError("duplicate decode")):
                second = cinematic.analyze_scenes(source, output)
            self.assertEqual(len(first), len(second))
            self.assertEqual(json.loads((output / cinematic.SCENE_ANALYSIS_CHECKPOINT_FILE).read_text())["status"], "COMPLETE")

    def test_cached_scene_analysis_requires_v2_for_fingerprinted_jobs(self):
        job = {"source_sha256": "sha", "dir": "D:/missing"}
        self.assertFalse(cinematic._cached_scene_analysis_is_current({"version": "cinematic-scenes-1", "scenes": [{}]}, job))
        legacy = {"version": "cinematic-scenes-1", "scenes": [{"representative_frame": "", "excluded": False}]}
        self.assertTrue(cinematic._cached_scene_analysis_is_current(legacy, {"reuse_cached_scene_analysis": True, "dir": "D:/missing"}))

    def test_ui_exposes_scene_progress_and_explicit_batch_resume(self):
        html = Path("web/index.html").read_text(encoding="utf-8")
        api = Path("studio/cinematic_api.py").read_text(encoding="utf-8")
        self.assertIn("analysis_progress", html)
        self.assertIn("resume-batch", html)
        self.assertIn('/api/cinematic/jobs/{jid}/resume-batch', api)

    def test_rebuild_missing_scene_analysis_queues_local_resume_without_upload(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-scene-rebuild-") as tmp:
            root = Path(tmp)
            source = root / "source.mkv"
            source.write_bytes(b"source")
            job = {"id": "cin-scene-rebuild", "user": "u_local", "dir": str(root),
                   "source_path": str(source), "source_sha256": "source-sha", "status": "error",
                   "options": {"edit_mode": "cinematic_story", "batch_total": 4},
                   "effective_options": {"edit_mode": "cinematic_story", "batch_total": 4}}
            cinematic._jobs[job["id"]] = job
            try:
                with patch.object(cinematic, "_enqueue_saved_edit") as enqueue:
                    result = cinematic.rebuild("u_local", job["id"])
                self.assertEqual(result["status"], "error")
                self.assertTrue(enqueue.call_args.kwargs["scene_analysis_only"])
                plan = json.loads((root / "recovery-plan.json").read_text(encoding="utf-8"))
                self.assertFalse(plan["paid_operations_allowed"])
                self.assertEqual(plan["new_paid_ai_call_made"], False)
            finally:
                cinematic._jobs.pop(job["id"], None)

    def test_batch_children_reuse_compatible_source_analysis_once(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-shared-analysis-") as tmp:
            root = Path(tmp)
            source = root / "source.mkv"
            source.write_bytes(b"source")
            source_dir = root / "child-0"
            target_dir = root / "child-1"
            source_dir.mkdir()
            target_dir.mkdir()
            sha = "shared-source-sha"
            scene_payload = {"version": cinematic.SCENE_ANALYSIS_VERSION, "source_sha256": sha,
                             "configuration_fingerprint": cinematic._scene_analysis_config_fingerprint(),
                             "completed_stages": ["scene_features", "scene_boundaries", "scene_representatives", "visual_groups"],
                             "scenes": [{"id": "scene-0001", "start": 0.0, "end": 1.0,
                                         "representative_frame": "", "excluded": False}]}
            (source_dir / "scene-analysis.json").write_text(json.dumps(scene_payload), encoding="utf-8")
            source_job = {"id": "cin-shared-0", "user": "u_local", "dir": str(source_dir),
                          "source_path": str(source), "source_sha256": sha, "status": "done",
                          "created": 1, "options": {"batch_id": "batch-shared"}}
            target_job = {"id": "cin-shared-1", "user": "u_local", "dir": str(target_dir),
                          "source_path": str(source), "source_sha256": sha, "status": "queued",
                          "created": 2, "options": {"batch_id": "batch-shared"}}
            cinematic._jobs.update({source_job["id"]: source_job, target_job["id"]: target_job})
            try:
                with patch.object(cinematic, "_all_jobs", return_value=[source_job, target_job]):
                    reused = cinematic._seed_source_analysis_cache(target_job)
                self.assertIsNotNone(reused)
                self.assertTrue(target_job["reuse_cached_scene_analysis"])
                self.assertFalse(target_job["reuse_cached_event_analysis"])
                self.assertEqual(target_job["source_cache"]["new_paid_ai_calls"], 0)
                self.assertTrue((target_dir / "scene-analysis.json").is_file())
            finally:
                cinematic._jobs.pop(source_job["id"], None)
                cinematic._jobs.pop(target_job["id"], None)


if __name__ == "__main__":
    unittest.main()
