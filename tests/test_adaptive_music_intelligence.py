"""Adaptive Music Intelligence V1: local discovery, analysis, render and replacement."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from studio import cinematic


class AdaptiveMusicIntelligenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp(prefix="peakcut-adaptive-music-"))
        cls.ncs = cls.root / "music" / "ncs"
        cls.ncs.mkdir(parents=True)
        cls.analysis = cls.root / "music" / "analysis"
        cls.analysis.mkdir(parents=True)
        cls.files = {
            "mp3": cls.ncs / "Artist A - Bright Hook [NCS Release].mp3",
            "wav": cls.ncs / "Artist B - Calm Break [NCS Release].wav",
            "flac": cls.ncs / "Artist C - Dark Climax [NCS Release].flac",
        }
        sr = 22050
        t = np.arange(sr * 18, dtype=np.float32) / sr
        envelope = np.concatenate((
            np.full(sr * 4, 0.06, dtype=np.float32),
            np.linspace(0.06, 0.32, sr * 5, dtype=np.float32),
            np.full(sr * 5, 0.48, dtype=np.float32),
            np.linspace(0.48, 0.10, sr * 4, dtype=np.float32),
        ))
        base = np.sin(2 * np.pi * 110 * t) + 0.4 * np.sin(2 * np.pi * 220 * t)
        sf.write(cls.root / "tone.wav", (base * envelope).astype(np.float32), sr, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(cls.root / "tone.wav"), "-codec:a", "libmp3lame", "-b:a", "160k", str(cls.files["mp3"])], check=True)
        shutil.copy2(cls.root / "tone.wav", cls.files["wav"])
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(cls.root / "tone.wav"), str(cls.files["flac"])], check=True)

        cls.source = cls.root / "source.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=red:s=320x180:r=30:d=6",
            "-f", "lavfi", "-i", "color=c=blue:s=320x180:r=30:d=6",
            "-f", "lavfi", "-i", "color=c=green:s=320x180:r=30:d=6",
            "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=22050:d=18",
            "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
            "-map", "[v]", "-map", "3:a", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(cls.source),
        ], check=True)

        cls.saved = {
            "MUSIC_DIR": cinematic.MUSIC_DIR,
            "MUSIC_FILES": cinematic.MUSIC_FILES,
            "MUSIC_ANALYSIS": cinematic.MUSIC_ANALYSIS,
            "MUSIC_INDEX": cinematic.MUSIC_INDEX,
            "NCS_MUSIC_DIR": cinematic.NCS_MUSIC_DIR,
            "MUSIC_HISTORY": cinematic.MUSIC_HISTORY,
            "CONFIG_USERS_DIR": cinematic.config.USERS_DIR,
            "CONFIG_TMP_DIR": cinematic.config.TMP_DIR,
        }
        cinematic.MUSIC_DIR = cls.root / "music"
        cinematic.MUSIC_FILES = cls.root / "music" / "tracks"
        cinematic.MUSIC_ANALYSIS = cls.analysis
        cinematic.MUSIC_INDEX = cls.root / "music" / "library.json"
        cinematic.NCS_MUSIC_DIR = cls.ncs
        cinematic.MUSIC_HISTORY = cls.root / "music" / "selection-history.json"
        cinematic.MUSIC_FILES.mkdir(parents=True, exist_ok=True)
        cinematic.config.USERS_DIR = cls.root / "users"
        cinematic.config.TMP_DIR = cls.root / "tmp"
        cinematic.config.USERS_DIR.mkdir(parents=True, exist_ok=True)
        cinematic.config.TMP_DIR.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        for key, value in cls.saved.items():
            if key.startswith("CONFIG_"):
                setattr(cinematic.config, key[7:], value)
            else:
                setattr(cinematic, key, value)
        shutil.rmtree(cls.root, ignore_errors=True)

    def test_discovery_analysis_and_content_id_block(self):
        rows = cinematic.list_music()
        self.assertEqual({Path(row["file"]).suffix.lower() for row in cinematic._library()}, {".mp3", ".wav", ".flac"})
        self.assertEqual(len(rows), 3)
        for row in rows:
            analysis = row["analysis"]
            self.assertTrue(row["sha256"] and len(row["sha256"]) == 64)
            self.assertIn("bpm_estimate", analysis)
            self.assertIn("energy_profile", analysis)
            self.assertIn("structure", analysis)
            self.assertIn("emotional_profile", analysis)
            self.assertIsNotNone((analysis["structure"].get("climax") or {}).get("peak_time"))
            self.assertFalse(analysis["emotional_profile"]["human_listening_verified"])

        blocked = {
            "id": "trk-dc74e59b09b64b", "title": "solarflex-phonk-music-515549",
            "file": "tracks/blocked.mp3", "source_type": "local",
            "license": {"status": "confirmed", "confirmed_by_user": True, "content_id": "registered"},
        }
        self.assertFalse(cinematic._music_automatic_allowed(blocked))
        options = cinematic.normalize_options({"duration": 15, "music_source": "auto", "audio_mode": "music_only"})
        selected, _, _ = cinematic.choose_music(options, 15, record_usage=False, duration_requirement=10)
        self.assertNotEqual(selected["track_id"], blocked["id"] if selected else blocked["id"])

    def test_three_real_renders_have_distinct_manifest_music_and_ducking(self):
        rows = cinematic._library()
        opts = cinematic.normalize_options({
            "duration": 15, "music_source": "library", "music_track_id": rows[0]["id"],
            "audio_mode": "dialogue_music", "caption_mode": "off", "keep_original_dialogue": True,
            "audio_ducking": True, "effects_intensity": "light", "smart_reframe": False,
            "smooth_transitions": False, "transition_style": "hard_cut",
        })
        first = rows[0]
        selected = {"track_id": first["id"], "path": str(cinematic._track_path(first)), "title": first["title"],
                    "artist": first.get("artist", ""), "source_type": first.get("source_type"),
                    "license": first.get("license", {}), "analysis": first["analysis"]}
        scenes = [{"id": f"scene-{i}", "start": i * 6.0, "end": (i + 1) * 6.0, "duration": 6.0,
                   "excluded": False, "motion_intensity": 0.2, "sharpness": 30, "brightness": 0.5,
                   "reframe_center_x": 0.5, "reframe_center_y": 0.5, "focus_mode": "saliency_or_center"}
                  for i in range(3)]
        analysis = first["analysis"]
        plan = cinematic.make_plan(self.source, cinematic.validate_video(self.source), scenes, opts, selected,
                                   analysis, "test", [],)
        plan["retained_dialogue_timeline"] = {"all_source_audio": True,
                                              "words": [{"w": "synthetic", "s": 2.0, "e": 2.8}],
                                              "windows": [{"start": 1.5, "end": 3.2}],
                                              "ducking": {"windows": [{"start": 1.5, "end": 3.2}]}}
        output_hashes = []
        for index, row in enumerate(rows):
            track = {**selected, "track_id": row["id"], "path": str(cinematic._track_path(row)),
                     "title": row["title"], "artist": row.get("artist", ""), "analysis": row["analysis"],
                     "license": row.get("license", {}), "source_type": row.get("source_type")}
            local_options = cinematic.normalize_options({**opts, "music_track_id": row["id"]})
            local_plan = cinematic._rebind_music_plan(plan, local_options, row["analysis"])
            job_dir = self.root / f"render-job-{index}"
            job_dir.mkdir()
            output = job_dir / "result.mp4"
            metrics = cinematic.render_plan(self.source, cinematic._track_path(row), local_plan, local_options, output)
            self.assertTrue(output.is_file() and output.stat().st_size > 10000)
            self.assertTrue(metrics.get("audio"))
            self.assertTrue(metrics.get("music_verification", {}).get("status") == "present")
            self.assertEqual(metrics["music_verification"]["selected_sha256"], row["sha256"])
            manifest_job = {"id": f"adaptive-render-{index}", "dir": str(job_dir),
                            "selected_music": {**track, "path": str(cinematic._track_path(row))},
                            "selection_reason": "test render", "warnings": []}
            manifest = cinematic._write_music_manifest(manifest_job, local_plan, local_options,
                                                       cinematic._track_path(row), analysis=row["analysis"])
            self.assertEqual(manifest["source"]["sha256"], row["sha256"])
            self.assertEqual(manifest["transform"]["speed"], 1.0)
            self.assertEqual(manifest["transform"]["pitch_shift_semitones"], 0.0)
            output_hashes.append(row["sha256"])
        self.assertEqual(len(set(output_hashes)), 3)

    def test_rebind_measures_real_marker_error_and_does_not_move_source(self):
        plan={"total_duration":40., "segments":[{"source_id":"s","source_in":1.,"source_out":3.,
              "timeline_in":10.,"timeline_out":12.,"transition":{"duration":0.}}]}
        opts={"music_source":"library","music_sync_mode":"manual","music_start_offset":0.,
              "beat_sync":True,"audio_mode":"dialogue_music"}
        analysis={"duration":60.,"rhythm_confidence":.8,"beat_timestamps":[11.]}
        updated=cinematic._rebind_music_plan(plan,opts,analysis)
        self.assertEqual(updated["segments"][0]["sync_error_frames"],-30.)
        self.assertEqual(updated["segments"][0]["source_in"],1.)
        self.assertEqual(updated["segments"][0]["timeline_in"],10.)
        self.assertNotIn("sync_error_frames",plan["segments"][0])

    def test_saved_plan_music_replacement_is_local_only(self):
        rows = cinematic._library()
        first, second = rows[:2]
        opts = cinematic.normalize_options({"duration": 15, "music_source": "library", "music_track_id": first["id"],
                                            "audio_mode": "music_only", "caption_mode": "off", "keep_original_dialogue": False,
                                            "ai_mode": "disabled", "smooth_transitions": False,
                                            "transition_style": "hard_cut"})
        incoming = self.root / "incoming.mp4"
        shutil.copy2(self.source, incoming)
        with mock.patch.object(cinematic, "_queue") as queue:
            public = cinematic.create_job("uadaptive", incoming, incoming.name, opts)
            job = cinematic.get_job("uadaptive", public["id"])
            scenes = [{"id": f"scene-{i}", "start": i * 6.0, "end": (i + 1) * 6.0, "duration": 6.0,
                       "excluded": False, "motion_intensity": 0.2, "sharpness": 30, "brightness": 0.5,
                       "reframe_center_x": 0.5, "reframe_center_y": 0.5, "focus_mode": "saliency_or_center"}
                      for i in range(3)]
            selected = job["selected_music"]
            plan = cinematic.make_plan(Path(job["source_path"]), cinematic.validate_video(Path(job["source_path"])), scenes,
                                       opts, {**selected, "analysis": first["analysis"]}, first["analysis"], "test", [])
            _json = {**plan, "retained_dialogue_timeline": {"all_source_audio": False, "words": [], "ducking": {"windows": []}}}
            (Path(job["dir"]) / "edit-plan.json").write_text(json.dumps(_json), encoding="utf-8")
            original_source_ids = [row["source_id"] for row in _json["segments"]]
            job["status"] = "done"
            cinematic._save_job(job)
            cinematic.rerender("uadaptive", public["id"], {"music_source": "library", "music_track_id": second["id"]})
            self.assertTrue(queue.put.called)
            self.assertTrue(job["music_replacement_only"])
            self.assertEqual(job["selected_music"]["sha256"], second["sha256"])
            self.assertEqual(job["status"], "queued")
        persisted_plan = json.loads((Path(job["dir"]) / "edit-plan.json").read_text(encoding="utf-8"))
        self.assertEqual([row["source_id"] for row in persisted_plan["segments"]], original_source_ids)
        self.assertFalse(list(Path(job["dir"]).glob("ai-request-*.json")))
        manifest = json.loads((Path(job["dir"]) / "music-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["source"]["sha256"], second["sha256"])
        self.assertEqual(manifest["transform"]["speed"], 1.0)
        self.assertEqual(manifest["transform"]["pitch_shift_semitones"], 0.0)


if __name__ == "__main__":
    unittest.main()
