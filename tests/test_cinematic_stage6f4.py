from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from studio import cinematic
from studio import cinematic_stage6d
from studio import cinematic_stage6e


class ProductionParityDirectorTests(unittest.TestCase):
    def _fixture(self, root: Path):
        scenes = [{"id": "shot-1", "start": 0.0, "end": 2.0, "duration": 2.0}]
        events = [{"id": "event-1", "start": 0.0, "end": 2.0, "duration": 2.0,
                   "shot_ids": ["shot-1"], "shot_count": 1, "dialogue": "hello"}]
        blocks = cinematic_stage6d.build_semantic_blocks(events, scenes, [])
        provenance = cinematic_stage6e.semantic_provenance(
            source_sha256="source-sha", asr_reference={}, vad_reference={}, scenes=scenes, events=events)
        package = {
            "version": "cinematic-director-input-package-6f4",
            "candidates": [{"candidate_id": "candidate-1", "event_ids": ["event-1"],
                            "visual_candidates": [{"source_id": "shot-1", "source_in": 0.0, "source_out": 2.0}]}],
            "semantic_blocks": blocks,
            "semantic_provenance": provenance,
        }
        (root / "scene-analysis.json").write_text(json.dumps({"scenes": scenes}), encoding="utf-8")
        (root / "director-input-package.json").write_text(json.dumps(package), encoding="utf-8")
        options = cinematic.normalize_options({"edit_mode": "narrative_character_edit",
                                                "planning_mode": "semantic_director",
                                                "edit_focus_text": "Guy"})
        options["_stage6e_semantic_provenance"] = provenance
        job = {"dir": str(root), "ai_budget_ledger_path": str(root / "ledger.json")}
        return job, options, events, blocks, package, provenance

    def test_live_director_uses_exact_package_and_accepts_new_source_bound_response(self):
        with tempfile.TemporaryDirectory(prefix="stage6f4-director-") as tmp:
            root = Path(tmp)
            job, options, events, blocks, package, provenance = self._fixture(root)
            response = {"theme": "source-backed", "candidate_ids": ["candidate-1"],
                        "semantic_provenance": provenance,
                        "sequence": [{"block_id": blocks[0]["id"],
                                      "transition_reason": "source-backed transition"}]}
            with patch("studio.brain.ask_ai", return_value=(response, "mock-model", 3)) as provider:
                result = cinematic._ai_scene_notes(job, events, options, dialogue=[])
            provider.assert_called_once()
            prompt = provider.call_args.args[0]
            self.assertIn("AUTHORITATIVE_INPUT_PACKAGE_JSON", prompt)
            self.assertIn("candidate-1", prompt)
            self.assertNotIn("Director candidate batches", prompt)
            self.assertEqual(result["status"], "available")
            self.assertEqual(result["director_response_status"], "LIVE_SOURCE_BOUND")
            self.assertEqual(result["director_validation"]["status"], "PASS")

    def test_unknown_ids_are_rejected_after_provider_response(self):
        with tempfile.TemporaryDirectory(prefix="stage6f4-unknown-") as tmp:
            root = Path(tmp)
            job, options, events, blocks, _package, provenance = self._fixture(root)
            response = {"semantic_provenance": provenance,
                        "sequence": [{"block_id": "block-unknown", "transition_reason": "bad"}]}
            with patch("studio.brain.ask_ai", return_value=(response, "mock-model", 1)):
                result = cinematic._ai_scene_notes(job, events, options, dialogue=[])
            self.assertEqual(result["status"], "BLOCKED")
            self.assertIn("unknown_block_id:block-unknown", result["director_validation"]["errors"])

    def test_wrong_provenance_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="stage6f4-provenance-") as tmp:
            root = Path(tmp)
            job, options, events, blocks, _package, provenance = self._fixture(root)
            wrong = dict(provenance)
            wrong["source_sha256"] = "other-source"
            response = {"semantic_provenance": wrong,
                        "sequence": [{"block_id": blocks[0]["id"], "transition_reason": "bad"}]}
            with patch("studio.brain.ask_ai", return_value=(response, "mock-model", 1)):
                result = cinematic._ai_scene_notes(job, events, options, dialogue=[])
            self.assertEqual(result["status"], "BLOCKED")
            self.assertTrue(any(error in result["director_validation"]["errors"] for error in (
                "semantic_provenance_mismatch", "semantic_provenance_not_locally_verified")))

    def test_zero_budget_blocks_before_provider_call(self):
        with tempfile.TemporaryDirectory(prefix="stage6f4-zero-") as tmp:
            root = Path(tmp)
            job, options, events, _blocks, _package, _provenance = self._fixture(root)
            options["ai_budget_usd"] = 0.0
            with patch("studio.brain.ask_ai", side_effect=AssertionError("provider must not be called")) as provider:
                result = cinematic._ai_scene_notes(job, events, options, dialogue=[])
            provider.assert_not_called()
            self.assertEqual(result["status"], "BLOCKED")
            ledger = json.loads((root / "ledger.json").read_text(encoding="utf-8"))
            self.assertEqual(ledger["spent_usd"], 0.0)
            self.assertEqual(ledger["reserved_usd"], 0.0)

    def test_context_rechecks_old_target_rejection_with_independent_policy(self):
        scenes = [{"id": "shot-1", "start": 0.0, "end": 2.0, "duration": 2.0}]
        events = [{"id": "event-1", "shot_ids": ["shot-1"]}]
        notes = {"status": "available", "target_shot_ids": [], "context_shot_ids": ["shot-1"],
                 "semantic_blocks": [{"id": "block-1", "source_event_id": "event-1",
                                       "source_intervals": [{"source_id": "shot-1", "start": 0, "end": 2}]}]}
        cached = {"source_reference_verified": True, "technical_status": "PASS",
                  "rejected": [{"source_id": "shot-1", "reason": "target trajectory rejected"}]}
        with patch.object(cinematic, "_sample_segment_crop",
                          return_value=((0.5, 0.5), "context-safe", [(0.5, 0.5)],
                                        {"source_letterbox_detected": False})), \
             patch.object(cinematic, "_safe_visual_intervals_from_vad",
                          return_value=([], {"status": "NOT_AVAILABLE"})):
            accepted, report = cinematic._strict_vertical_preflight(
                Path("source.mkv"), {"duration": 10}, scenes, events, [], notes, {},
                cached_vertical=cached,
                options={"edit_mode": "narrative_character_edit", "planning_mode": "semantic_director"})
        self.assertEqual([row["id"] for row in accepted], ["shot-1"])
        self.assertNotIn("cache_reuse_rejected", [row.get("stage") for row in report["interval_audit"]])
        self.assertEqual(report["crop_cache_policy"]["context_reuses_target_rejections"], False)

    def test_ui_narrative_options_normalize_without_stage6c5_fallback(self):
        raw = {
            "edit_mode": "narrative_character_edit",
            "planning_mode": "semantic_director",
            "speech_activity_mode": "speech_specific",
            "target_character": "Гай (Guy), главный герой",
            "duration": 45,
            "music_source": "library",
            "music_track_id": "trk-stage6f4",
            "music_start_offset": 7.25,
            "visual_preset": "natural_cinematic",
            "effects_intensity_percent": 25,
            "caption_mode": "all_dialogue",
            "caption_style": "movie_original",
            "caption_language": "ru",
            "caption_size": 88,
            "caption_position": "bottom",
            "audio_mode": "dialogue_music",
            "narrative_context_policy": "allow_dialogue_context",
            "director_budget_usd": 0,
            "director_budget_permission": False,
        }
        normalized = cinematic.normalize_options(raw)
        self.assertEqual(normalized["edit_mode"], "narrative_character_edit")
        self.assertEqual(normalized["planning_mode"], "semantic_director")
        self.assertTrue(normalized["semantic_director_v3"])
        self.assertEqual(normalized["speech_activity_mode"], "speech_specific")
        self.assertEqual(normalized["target_character"], raw["target_character"])
        self.assertEqual(normalized["duration"], 45)
        self.assertEqual(normalized["music_track_id"], "trk-stage6f4")
        self.assertEqual(normalized["music_start_offset"], 7.25)
        self.assertEqual(normalized["visual_preset"], "natural_cinematic")
        self.assertEqual(normalized["effects_intensity_percent"], 25)
        self.assertEqual(normalized["caption_mode"], "all_dialogue")
        self.assertEqual(normalized["caption_style"], "movie_original")
        self.assertEqual(normalized["caption_language"], "ru")
        self.assertEqual(normalized["audio_mode"], "dialogue_music")
        self.assertEqual(normalized["narrative_context_policy"], "allow_dialogue_context")
        self.assertEqual(normalized["director_budget_usd"], 0.0)
        self.assertFalse(normalized["director_budget_permission"])

    def test_strict_character_and_legacy_stage6c5_contracts_are_preserved(self):
        strict = cinematic.normalize_options({
            "edit_mode": "character_edit",
            "planning_mode": "stage6c5",
            "target_character": "Guy",
        })
        legacy = cinematic.normalize_options({"edit_mode": "cinematic_story"})

        self.assertEqual(strict["edit_mode"], "character_edit")
        self.assertEqual(strict["planning_mode"], "stage6c5")
        self.assertFalse(strict["semantic_director_v3"])
        self.assertFalse(strict["semantic_director_only"])
        self.assertEqual(strict["target_character"], "Guy")
        self.assertEqual(legacy["edit_mode"], "cinematic_story")
        self.assertEqual(legacy["planning_mode"], "stage6c5")
        self.assertFalse(legacy["semantic_director_v3"])
        self.assertFalse(legacy["semantic_director_only"])

    def test_create_job_persists_narrative_options_and_effective_music_for_30_and_45(self):
        raw_base = {
            "edit_mode": "narrative_character_edit", "planning_mode": "semantic_director",
            "speech_activity_mode": "speech_specific", "target_character": "Guy",
            "music_source": "library", "music_track_id": "trk-stage6f4",
            "music_start_offset": 3.5, "visual_preset": "natural_cinematic",
            "effects_intensity_percent": 25, "caption_mode": "all_dialogue",
            "caption_style": "movie_original", "caption_language": "ru",
            "caption_size": 88, "caption_position": "bottom", "audio_mode": "dialogue_music",
            "narrative_context_policy": "allow_dialogue_context", "director_budget_usd": 0,
            "director_budget_permission": False,
        }
        with tempfile.TemporaryDirectory(prefix="stage6f4-create-") as tmp:
            root = Path(tmp)
            source = root / "source.mp4"
            source.write_bytes(b"source")
            music_path = root / "track.mp3"
            music_path.write_bytes(b"music")
            music = {"track_id": "trk-stage6f4", "title": "Stage 6F.4 track",
                     "path": str(music_path), "analysis": {"duration": 90.0},
                     "license": {"status": "local_test"}}
            selected = {"track_id": music["track_id"], "title": music["title"],
                        "path": str(root / "job-music.mp3"), "sha256": "music-sha", "duration": 90.0}
            info = {"duration": 60.0, "audio_streams": [{"audio_ordinal": 0}], "has_audio": True}
            with patch.object(cinematic.config, "user_dir", return_value=root / "user"), \
                 patch.object(cinematic, "validate_video", return_value=info), \
                 patch.object(cinematic, "choose_music", return_value=(music, "selected", [])), \
                 patch.object(cinematic, "verify_music_decode"), \
                 patch.object(cinematic, "_snapshot_music", return_value=selected), \
                 patch.object(cinematic, "_store_source_link", return_value=("source-sha", source)), \
                 patch.object(cinematic, "_queue") as work_queue:
                created = []
                for duration in (30, 45):
                    raw = {**raw_base, "duration": duration}
                    job = cinematic.create_job("u_local", source, "source.mp4", raw)
                    created.append(job)
                    saved = json.loads((root / "user" / "cinematic" / job["id"] / "job.json").read_text(encoding="utf-8"))
                    for record in (job, saved):
                        self.assertEqual(record["options"]["edit_mode"], "narrative_character_edit")
                        self.assertEqual(record["options"]["planning_mode"], "semantic_director")
                        self.assertEqual(record["options"]["speech_activity_mode"], "speech_specific")
                        self.assertEqual(record["options"]["target_character"], "Guy")
                        self.assertEqual(record["options"]["duration"], duration)
                        self.assertEqual(record["options"]["music_track_id"], "trk-stage6f4")
                        self.assertEqual(record["options"]["music_start_offset"], 3.5)
                        self.assertEqual(record["options"]["effects_intensity_percent"], 25)
                        self.assertEqual(record["options"]["caption_mode"], "all_dialogue")
                        self.assertEqual(record["options"]["audio_mode"], "dialogue_music")
                        self.assertEqual(record["options"]["narrative_context_policy"], "allow_dialogue_context")
                        self.assertEqual(record["options"]["director_budget_usd"], 0.0)
                        self.assertFalse(record["options"]["director_budget_permission"])
                    self.assertEqual(saved["effective_options"]["edit_mode"], "narrative_character_edit")
                    self.assertEqual(saved["effective_options"]["duration"], duration)
                    self.assertEqual(saved["effective_options"]["music_track_id"], "trk-stage6f4")
                    self.assertEqual(saved["effective_options"]["music_source"], "library")
                    self.assertEqual(saved["selected_music"]["track_id"], "trk-stage6f4")
                self.assertEqual(work_queue.put.call_count, 2)
                for job in created:
                    cinematic._jobs.pop(job["id"], None)

    def test_worker_reads_effective_options_before_legacy_options(self):
        with tempfile.TemporaryDirectory(prefix="stage6f4-worker-") as tmp:
            root = Path(tmp)
            legacy = cinematic.normalize_options({"edit_mode": "cinematic_story", "planning_mode": "stage6c5"})
            effective = cinematic.normalize_options({"edit_mode": "narrative_character_edit",
                                                     "planning_mode": "semantic_director",
                                                     "speech_activity_mode": "speech_specific",
                                                     "target_character": "Guy", "duration": 45,
                                                     "music_source": "library", "music_track_id": "trk-stage6f4",
                                                     "audio_mode": "dialogue_music", "caption_mode": "all_dialogue",
                                                     "director_budget_usd": 0})
            job = {"user": "u_local", "dir": str(root), "source_path": str(root / "missing.mp4"),
                   "options": legacy, "effective_options": effective, "cancel_requested": True,
                   "status": "queued", "progress": 0.0}
            with patch.object(cinematic, "_is_narrative_character_edit", return_value=False), \
                 patch.object(cinematic, "_update", side_effect=lambda record, **values: record.update(values)), \
                 patch.object(cinematic, "normalize_options", wraps=cinematic.normalize_options) as normalizer:
                cinematic._run_job(job)
            self.assertEqual(normalizer.call_args.args[0], effective)
            self.assertEqual(job["status"], "cancelled")

    def test_cached_director_response_without_current_scope_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="stage6f4-scope-") as tmp:
            root = Path(tmp)
            _job, _options, _events, blocks, package, provenance = self._fixture(root)
            package["director_scope"] = {"fingerprint": "current-scope"}
            response = {"director_response_mode": "cached_source_bound",
                        "semantic_provenance": provenance,
                        "sequence": [{"block_id": blocks[0]["id"]}]}
            validation = cinematic._validate_narrative_director_response(response, package, provenance, blocks)
            self.assertEqual(validation["status"], "BLOCKED")
            self.assertIn("director_response_scope_unproven", validation["errors"])


if __name__ == "__main__":
    unittest.main()
