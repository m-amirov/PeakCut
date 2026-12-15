"""Recovery, mode-routing and accounting regressions for Cinematic Story."""
from __future__ import annotations

import json
import hashlib
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import ai_budget, cinematic, cinematic_recovery, speech_index


class CinematicRecoveryTests(unittest.TestCase):
    def test_new_cinematic_story_defaults_are_the_accepted_v2_profile(self):
        options = cinematic.normalize_options({})
        self.assertEqual(options["duration"], 45)
        self.assertEqual(options["audio_mode"], "dialogue_music")
        self.assertEqual(options["music_volume_db"], -5.5)
        self.assertTrue(options["keep_original_dialogue"])
        self.assertEqual(options["caption_mode"], "all_dialogue")
        self.assertEqual(options["caption_language"], "ru")
        self.assertEqual(options["caption_style"], "cinematic")
        self.assertEqual(options["caption_size"], 104)
        self.assertEqual(options["caption_position"], "bottom")
        self.assertTrue(options["smart_reframe"])
        self.assertTrue(options["audio_ducking"])
        self.assertEqual(options["ducking_depth_db"], 6.0)
        self.assertEqual(options["ai_mode"], "disabled")

    def test_music_only_does_not_disable_full_story_speech_search(self):
        options = cinematic.normalize_options({
            "edit_mode": "cinematic_story", "audio_mode": "music_only",
            "caption_mode": "off", "ai_mode": "disabled",
        })
        self.assertTrue(cinematic._should_search_full_story_dialogue(
            options, {}, {"has_audio": True}, [], full_story_search=True))

    def test_truncated_director_response_is_never_valid(self):
        response = {
            "status": "available", "director_model": "google/gemini-3.1-pro-preview",
            "director_response_status": "RESPONSE_VALIDATION_FAILED",
            "director_generation_status": "TRUNCATED",
            "provider_usage": {"finish_reason": "length"},
            "attempts": [{"stage": "director", "status": "truncated"}],
        }
        self.assertFalse(cinematic._final_director_response_is_valid(response))

    def test_local_story_fallback_preserves_ai_failure_without_paid_calls(self):
        failure = {
            "status": "available", "director_response_status": "RESPONSE_TRUNCATED",
            "director_generation_status": "TRUNCATED", "new_paid_ai_calls": 2,
            "new_paid_ai_calls_usd": 0.04317415,
            "attempts": [{"stage": "discovery", "status": "success"},
                         {"stage": "director", "status": "truncated"}],
        }
        local = cinematic._local_story_fallback(failure)
        self.assertEqual(local["status"], "available")
        self.assertEqual(local["director_response_status"], "LOCAL_PLAN")
        self.assertEqual(local["plan_source"], "LOCAL_PLAN")
        self.assertEqual(local["ai_failure_or_unavailable"], failure)
        self.assertEqual(local["new_paid_ai_calls"], 0)
        self.assertEqual(local["new_paid_ai_calls_usd"], 0.0)

    def test_local_fallback_policy_covers_optional_modes_but_keeps_strict_gates(self):
        for mode in ("action_edit", "emotional_edit", "phonk_aura"):
            with self.subTest(mode=mode):
                options = cinematic.normalize_options({"edit_mode": mode, "ai_mode": "enabled"})
                self.assertTrue(cinematic._local_story_fallback_allowed(options))
        story_first = cinematic.normalize_options({
            "edit_mode": "cinematic_story", "ai_mode": "enabled", "story_arc_mode": "story_first",
        })
        self.assertFalse(cinematic._local_story_fallback_allowed(story_first))

        required = cinematic.normalize_options({
            "edit_mode": "action_edit", "ai_mode": "enabled", "semantic_director_only": True,
        })
        self.assertFalse(cinematic._local_story_fallback_allowed(required))
        required["semantic_director_only"] = False
        required["ai_director_required"] = True
        self.assertFalse(cinematic._local_story_fallback_allowed(required))

        active_speaker = cinematic.normalize_options({
            "edit_mode": "cinematic_story", "ai_mode": "enabled",
        })
        active_speaker["_active_speaker_vertical_enforced"] = True
        self.assertFalse(cinematic._local_story_fallback_allowed(active_speaker))

        character = cinematic.normalize_options({
            "edit_mode": "character_edit", "ai_mode": "enabled", "target_character": "Guy",
        })
        self.assertFalse(cinematic._local_story_fallback_allowed(character))
        character_notes = {
            "target_subject_reference": {"source_shot_ids": ["s1", "s2", "s3"]},
            "global_discovery": {"status": "ready", "confirmed_candidate_count": 3,
                                 "candidate_shot_ids": ["s1", "s2", "s3"]},
            "identity_track_evidence": True,
        }
        self.assertTrue(cinematic._local_story_fallback_allowed(character, character_notes))

        narrative = cinematic.normalize_options({
            "edit_mode": "narrative_character_edit", "ai_mode": "enabled",
            "planning_mode": "stage6c5", "target_character": "Guy",
        })
        self.assertFalse(cinematic._local_story_fallback_allowed(narrative))
        self.assertTrue(cinematic._local_story_fallback_allowed(narrative, character_notes))

    def test_truncated_discovery_is_classified_before_partial_rows_can_be_used(self):
        events = [{"id": f"event-{index}"} for index in range(15)]
        rows = [{"event_id": f"event-{index}", "score": 90 - index, "reason": "source-backed"}
                for index in range(14)]
        rows.append({"event_id": "event-14"})
        validation = cinematic._event_recommendation_validation(
            {"status": "available", "recommendations": rows}, events,
            allowed_event_ids=[row["id"] for row in events], require_reason=True)
        self.assertEqual(validation["status"], "FAIL")
        self.assertEqual(validation["valid_recommendation_count"], 14)
        self.assertEqual(len(validation["partial_recommendations"]), 14)
        self.assertEqual(cinematic._validated_event_recommendations(
            {"status": "available", "recommendations": rows}, events,
            allowed_event_ids=[row["id"] for row in events], strict_event_id=True), {})

    def test_local_story_variant_must_cover_owned_complete_dialogue(self):
        block = {"dialogue_units": [{"complete": True, "start": 10.0, "end": 12.0}]}
        self.assertFalse(cinematic._story_variant_preserves_complete_units(
            {"source_intervals": [{"source_in": 0.0, "source_out": 1.0}]}, block))
        self.assertFalse(cinematic._story_variant_preserves_complete_units(
            {"source_intervals": [{"source_in": 10.0, "source_out": 11.5}]}, block))
        self.assertTrue(cinematic._story_variant_preserves_complete_units(
            {"source_intervals": [{"source_in": 10.0, "source_out": 12.0}]}, block))

    def test_story_solver_deduplicates_units_and_keeps_a_measured_pause_explicit(self):
        unit = {"id": "u1", "start": 10.0, "end": 11.0, "complete": True}
        blocks = [
            {"id": "block-a", "source_event_id": "event-a", "dialogue_units": [unit],
             "source_intervals": [{"source_id": "scene-a", "start": 10.0, "end": 11.0}]},
            {"id": "block-b", "source_event_id": "event-b", "dialogue_units": [unit],
             "source_intervals": [{"source_id": "scene-a", "start": 10.0, "end": 11.0}]},
        ]
        events = [{"id": "event-a"}, {"id": "event-b"}]
        scenes = [{"id": "scene-a", "start": 10.0, "end": 11.0},
                  {"id": "scene-tail", "start": 11.2, "end": 12.8}]
        arc = [{"id": "event-a", "_story_block_id": "block-a"},
               {"id": "event-b", "_story_block_id": "block-b"}]
        solved = cinematic._story_solver_blocks(blocks, events, scenes, arc)
        self.assertEqual([u["id"] for row in solved for u in row["dialogue_units"]], ["u1"])
        with patch.object(cinematic, "_safe_visual_intervals_from_vad",
                          return_value=([(11.3, 12.2)], {"status": "PASS", "method": "test_vad"})):
            interlude = cinematic._story_safe_interlude_blocks(
                Path("source.mkv"), {"audio_streams": [{}]}, scenes, solved, blocks,
                {"audio_track_index": 0, "speech_activity_mode": "legacy_energy"})
        self.assertEqual(len(interlude), 1)
        evidence = interlude[0]["source_intervals"][0]["dialogue_boundary_evidence"]
        self.assertEqual(evidence["safe_intervals"], [{"start": 11.3, "end": 12.2}])

    def test_story_saved_unit_selection_keeps_following_complete_unit(self):
        blocks = [{
            "id": "block-a", "source_event_id": "event-a",
            "dialogue_units": [
                {"id": "u1", "start": 10.0, "end": 11.0, "complete": True},
                {"id": "u2", "start": 11.6, "end": 12.4, "complete": True},
            ],
            "source_intervals": [{"source_id": "scene-a", "start": 10.0, "end": 13.0}],
        }]
        solved = cinematic._story_solver_blocks(
            blocks, [{"id": "event-a", "start": 10.0, "end": 13.0}],
            [{"id": "scene-a", "start": 10.0, "end": 13.0}],
            [{"id": "event-a", "_story_block_id": "block-a", "_story_unit_ids": ["u1"]}],
        )
        self.assertEqual([u["id"] for row in solved for u in row["dialogue_units"]], ["u1", "u2"])

    def test_story_atomic_blocks_make_every_complete_unit_mandatory(self):
        unit = {"id": "u1", "start": 10.0, "end": 11.0, "complete": True,
                "words": [{"w": "слово", "s": 10.0, "e": 10.4}]}
        source_block = {"id": "block-a", "source_event_id": "event-a",
                        "dialogue_units": [unit], "source_intervals": [
                            {"source_id": "scene-a", "start": 9.0, "end": 11.5}]}
        atomic = cinematic._story_atomic_dialogue_blocks([source_block], [
            {"id": "scene-a", "start": 9.0, "end": 11.5}])
        self.assertEqual(len(atomic), 1)
        sequence = cinematic._story_local_sequence(atomic, 1.0)
        self.assertTrue(sequence["rows"][0]["required"])
        self.assertEqual(sequence["rows"][0]["required_dialogue_unit_ids"], ["u1"])

    def test_story_local_sequence_keeps_source_chronology_for_vad_pauses(self):
        sequence = cinematic._story_local_sequence([
            {"id": "vad-gap", "source_start": 12.0, "source_end": 13.0,
             "dialogue_units": [], "block_type": "visual_interlude"},
            {"id": "dialogue", "source_start": 10.0, "source_end": 12.0,
             "dialogue_units": [{"id": "u1", "complete": True}]},
        ], 3.0)
        self.assertEqual(sequence["block_ids"], ["dialogue", "vad-gap"])
        self.assertEqual(sequence["rows"][1]["source"], "measured_source_pause")

    def test_story_solver_candidates_preserve_vad_interlude_kind(self):
        blocks = [{"id": "gap", "source_event_id": "gap", "dialogue_units": [],
                   "source_intervals": [{"source_id": "scene-a", "start": 10.0, "end": 11.0,
                                         "source_interval_kind": "vad_safe_visual_subinterval",
                                         "dialogue_boundary_evidence": {"status": "confirmed"}}]}]
        candidates = cinematic._story_solver_candidates(blocks, [{"id": "scene-a", "start": 10.0, "end": 11.0}])
        self.assertEqual(candidates[0]["source_interval_kind"], "vad_safe_visual_subinterval")

    def test_caption_remap_keeps_word_that_leads_a_quantized_segment_boundary(self):
        remapped = cinematic.remap_caption_words(
            [{"w": "слово", "s": 9.94, "e": 10.24}],
            {"segments": [{"source_in": 10.0, "source_out": 11.0,
                            "timeline_in": 0.0, "timeline_out": 1.0,
                            "playback_speed": 1.0, "transition": {}}]},
        )
        self.assertEqual([row["w"] for row in remapped], ["слово"])

    def test_ai_director_error_is_not_reported_as_missing_footage(self):
        summary = cinematic._duration_summary({
            "status": "error",
            "error": "AI Director blocked: invalid source-bound response",
            "effective_options": {"duration": 30},
        })
        self.assertEqual(summary["reason_key"], "ai_director_response")
        self.assertEqual(summary["recommendation_key"], "rebuild_local_plan")

    def test_failed_decodable_render_is_saved_as_draft_without_replacing_final(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-draft-") as tmp:
            root = Path(tmp)
            job = {"dir": str(root)}
            candidate = root / "result.candidate.mp4"
            candidate.write_bytes(b"candidate")
            final = root / "result.mp4"
            final.write_bytes(b"accepted final")
            gate = {"technical_status": "FAIL", "actual_duration": 15,
                    "technical_errors": ["caption_artifacts"],
                    "checks": {"mp4_bytes": True, "vertical_geometry": True,
                               "audio_presence": True, "full_decode": True}}
            result = cinematic._retain_playable_draft(job, candidate, gate)
            self.assertFalse(result["publication_ready"])
            self.assertEqual((root / "result.draft.mp4").read_bytes(), b"candidate")
            self.assertEqual(final.read_bytes(), b"accepted final")
            self.assertFalse(candidate.exists())
            self.assertEqual(json.loads((root / "draft-status.json").read_text(encoding="utf-8")), result)

            candidate.write_bytes(b"not decoded")
            gate["checks"]["full_decode"] = False
            self.assertIsNone(cinematic._retain_playable_draft(job, candidate, gate))
            self.assertEqual((root / "result.draft.mp4").read_bytes(), b"candidate")
            self.assertEqual(final.read_bytes(), b"accepted final")

    def test_publish_render_preserves_previous_version(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-render-history-") as tmp:
            root = Path(tmp)
            final, candidate = root / "result.mp4", root / "candidate.mp4"
            final.write_bytes(b"accepted previous")
            candidate.write_bytes(b"new accepted")
            archive = cinematic_recovery.publish_render(candidate, final)
            self.assertEqual(archive.read_bytes(), b"accepted previous")
            self.assertEqual(final.read_bytes(), b"new accepted")
            self.assertFalse(candidate.exists())
            self.assertTrue(archive.is_relative_to(root / "recovery-history"))

    def test_publish_render_copy_fallback_preserves_previous_version(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-render-copy-") as tmp:
            root = Path(tmp)
            final, candidate = root / "result.mp4", root / "candidate.mp4"
            final.write_bytes(b"previous")
            candidate.write_bytes(b"new")
            with patch.object(cinematic_recovery.os, "link", side_effect=OSError("unsupported")):
                archive = cinematic_recovery.publish_render(candidate, final)
            self.assertEqual(archive.read_bytes(), b"previous")
            self.assertEqual(final.read_bytes(), b"new")

    def test_publish_render_preservation_failure_does_not_replace_final(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-render-failure-") as tmp:
            root = Path(tmp)
            final, candidate = root / "result.mp4", root / "candidate.mp4"
            final.write_bytes(b"previous")
            candidate.write_bytes(b"new")
            with patch.object(cinematic_recovery.os, "link", side_effect=OSError("unsupported")), patch.object(cinematic_recovery.shutil, "copy2", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    cinematic_recovery.publish_render(candidate, final)
            self.assertEqual(final.read_bytes(), b"previous")
            self.assertEqual(candidate.read_bytes(), b"new")

    def test_story_reference_is_ignored_but_character_reference_is_kept(self):
        story = cinematic.normalize_options({"edit_mode": "cinematic_story", "target_reference_times": [5929.775],
                                             "target_reference_shot_ids": ["scene-2320"]})
        character = cinematic.normalize_options({"edit_mode": "character_edit", "target_reference_times": [5929.775],
                                                 "target_reference_shot_ids": ["scene-2320"], "target_character": "Guy"})
        self.assertEqual(story["target_reference_times"], [])
        self.assertEqual(story["target_reference_shot_ids"], [])
        self.assertEqual(character["target_reference_times"], [5929.775])
        self.assertEqual(character["target_reference_shot_ids"], ["scene-2320"])

    def test_story_does_not_run_global_character_discovery(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-story-mode-") as tmp:
            root = Path(tmp)
            (root / "scene-analysis.json").write_text(json.dumps({"scenes": []}), encoding="utf-8")
            options = cinematic.normalize_options({"edit_mode": "cinematic_story", "ai_mode": "disabled",
                                                   "target_reference_times": [1.0]})
            job = {"dir": str(root), "source": {"duration": 10.0}}
            with patch.object(cinematic, "global_character_discovery", side_effect=AssertionError("story must not discover a face globally")):
                result = cinematic._ai_scene_notes(job, [], options)
            self.assertEqual(result["status"], "not_requested")

    def test_invalid_discovery_response_is_blocked_with_validation_reason(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-invalid-ai-") as tmp:
            root = Path(tmp)
            frame = root / "frame.jpg"
            frame.write_bytes(b"not-a-real-image-but-a-bounded-fixture")
            scenes = [{"id": "scene-1", "start": 0.0, "end": 2.0, "duration": 2.0,
                       "representative_frame": "frame.jpg", "excluded": False,
                       "subject_detections": [], "subject_detector": "none", "face_detected": False,
                       "reframe_center_x": 0.5, "reframe_center_y": 0.5, "focus_mode": "saliency_or_center",
                       "brightness": 0.5, "motion_intensity": 0.1, "sharpness": 1.0, "visual_group_id": "g1"}]
            event = {"id": "event-1", "start": 0.0, "end": 2.0, "duration": 2.0, "shot_ids": ["scene-1"],
                     "representative_frames": ["frame.jpg"], "representative_frame_times": [1.0], "shot_count": 1,
                     "dialogue": "", "focus_mode": "saliency_or_center", "subject_track_count": 0,
                     "subject_tracks": [], "face_shot_count": 0, "local_discovery_score": 0.1}
            (root / "scene-analysis.json").write_text(json.dumps({"version": "cinematic-scenes-6c", "scenes": scenes}), encoding="utf-8")
            options = cinematic.normalize_options({"edit_mode": "cinematic_story", "ai_mode": "enabled",
                                                   "director_budget_usd": 0.2, "director_budget_permission": True,
                                                   "duration": 15})
            options["ai_budget_usd"] = 0.2
            job = {"dir": str(root), "source": {"duration": 2.0}}
            fake_plan = {"status": "AVAILABLE", "max_expected_cost_usd": 0.01,
                         "requests": {"discovery": {"status": "AVAILABLE"}, "director": {"status": "AVAILABLE"}}}
            def fake_discovery(*_args, **kwargs):
                kwargs["audit"].update({"finish_reason": "length", "provider_request_id": "gen-test",
                                         "input_tokens": 10, "output_tokens": 10})
                return ({"recommendations": [{"event_id": "event-1", "score": 90},
                                               {"event_id": "event-1"}]},
                        "google/gemini-3.1-flash-lite", 20)
            with patch.object(cinematic, "_director_budget_plan", return_value=fake_plan), \
                 patch.object(cinematic, "_ask_ai_with_budget", side_effect=fake_discovery):
                result = cinematic._ai_scene_notes(job, [event], options)
            self.assertEqual(result["status"], "blocked")
            self.assertEqual(result["director_response_status"], "RESPONSE_TRUNCATED")
            self.assertEqual(result["failure_kind"], "RESPONSE_TRUNCATED")
            self.assertEqual(result["discovery_generation_status"], "TRUNCATED")
            self.assertEqual(result["provider_usage"]["finish_reason"], "length")
            self.assertNotEqual(result["status"], "fallback_local")

    def test_budget_report_uses_manifest_payload_and_provider_usage(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-budget-report-") as tmp:
            root = Path(tmp)
            ledger = ai_budget.BudgetLedger(root / "ai-budget-ledger.json", 0.20, 2048)
            reservation = ledger.reserve(request_key="k", purpose="discovery", model="google/gemini-3.1-flash-lite",
                                         estimated_cost_usd=0.17, input_tokens=100, output_tokens=2048)
            ledger.settle(reservation["reservation_id"], status="success", actual_cost_usd=0.1275855075,
                          usage_status="PROVIDER_USAGE", response_hash="hash")
            (root / "ai-request-discovery.json").write_text(json.dumps({
                "status": "SUCCESS", "model": "google/gemini-3.1-flash-lite", "paid_call_made": True,
                "payload": {"prompt_bytes": 551021, "image_count": 8},
                "estimate": {"status": "AVAILABLE", "one_attempt_usd": 0.0571825, "max_expected_usd": 0.1715475},
                "actual_cost_usd": 0.1275855075, "usage_status": "PROVIDER_USAGE", "response_hash": "hash",
                "audit": {"input_tokens": 513457, "output_tokens": 340, "provider_cost_usd": 0.1275855075,
                          "provider_request_id": "gen-test", "structured_output_mode": "json_schema"}
            }), encoding="utf-8")
            options = cinematic.normalize_options({"edit_mode": "cinematic_story", "ai_mode": "enabled",
                                                   "director_budget_usd": 0.20, "director_budget_permission": True})
            options["ai_budget_usd"] = 0.20
            report = cinematic._director_budget_report({"dir": str(root)}, options,
                                                       status="RESPONSE_VALIDATION_FAILED", source="ai-scene-selection")
            self.assertEqual(report["new_paid_ai_calls"], 1)
            self.assertAlmostEqual(report["new_paid_ai_calls_usd"], 0.1275855075, places=8)
            self.assertEqual(report["requests"]["discovery"]["payload"]["image_count"], 8)
            self.assertEqual(report["provider_usage"][0]["provider_request_id"], "gen-test")
            self.assertAlmostEqual(report["ledger_remaining_usd"], 0.07241449, places=8)

    def test_local_recovery_budget_separates_historical_manifest_from_new_calls(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-local-recovery-budget-") as tmp:
            root = Path(tmp)
            (root / "ai-request-director.json").write_text(json.dumps({
                "status": "SUCCESS", "paid_call_made": True, "actual_cost_usd": 0.03,
                "model": "google/gemini-3.1-pro-preview", "response_hash": "old-response",
                "audit": {"provider_request_id": "old-request"},
            }), encoding="utf-8")
            options = cinematic.normalize_options({"edit_mode": "cinematic_story", "ai_mode": "enabled",
                                                   "director_budget_usd": 1.0,
                                                   "director_budget_permission": True})
            report = cinematic._director_budget_report(
                {"dir": str(root), "recovery_local_only": True}, options,
                status="CACHED_RESPONSE_REUSED", source="recovery-local-only")
            self.assertEqual(report["historical_manifest_paid_calls"], 1)
            self.assertEqual(report["new_paid_ai_calls"], 0)
            self.assertEqual(report["new_paid_ai_calls_usd"], 0.0)

    def test_local_replay_reuses_saved_director_without_provider_request(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-local-replay-notes-") as tmp:
            root = Path(tmp)
            (root / "ai-scene-selection.json").write_text(json.dumps({
                "status": "available", "director_response_status": "LIVE_SOURCE_BOUND",
                "director_generation_status": "COMPLETE", "concept": "saved",
            }), encoding="utf-8")
            options = cinematic.normalize_options({"edit_mode": "cinematic_story", "ai_mode": "enabled"})
            with patch.object(cinematic, "_ask_ai_with_budget") as request:
                notes = cinematic._ai_scene_notes(
                    {"dir": str(root), "recovery_local_only": True}, [], options)
            self.assertEqual(notes["concept"], "saved")
            self.assertEqual(notes["new_paid_ai_calls"], 0)
            request.assert_not_called()

    def test_rebuild_preserves_failed_diagnostics_and_marks_ai_resume(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-rebuild-") as tmp:
            root = Path(tmp)
            source = root / "source.mkv"
            source.write_bytes(b"source")
            for name, value in (("scene-analysis.json", {"scenes": [{"id": "s"}]}),
                                ("event-analysis.json", {"version": cinematic.SEMANTIC_VERSION, "events": [{"id": "e"}]}),
                                ("music-analysis.json", {"duration": 60}),
                                ("error.json", {"error": "old provider failure"}),
                                ("director-budget-report.json", {"status": "REQUEST_FAILED"}),
                                ("ai-request-discovery.json", {"status": "FAILED"})):
                (root / name).write_text(json.dumps(value), encoding="utf-8")
            (root / "ai-scene-selection.json").write_text(json.dumps({
                "status": "available", "director_model": "google/gemini-3-flash-preview",
                "attempts": [{"stage": "discovery", "status": "success"},
                             {"stage": "director", "status": "failed"}],
                "final_model_note": "Final Director did not answer",
            }), encoding="utf-8")
            job = {"id": "cin-recovery-test", "user": "u_local", "dir": str(root), "source_path": str(source),
                   "source_sha256": "sha", "status": "error", "options": {"edit_mode": "cinematic_story", "ai_mode": "enabled"},
                   "effective_options": {"edit_mode": "cinematic_story", "ai_mode": "enabled"}, "progress": 0.95}
            cinematic._jobs[job["id"]] = job
            try:
                with patch.object(cinematic._queue, "put"):
                    result = cinematic.rebuild("u_local", job["id"])
                self.assertFalse(result["resume_from_ai_stage"])
                self.assertTrue(result["reuse_cached_event_analysis"])
                self.assertTrue(job["recovery_local_only"])
                recovery_plan = json.loads((root / "recovery-plan.json").read_text(encoding="utf-8"))
                self.assertFalse(recovery_plan["paid_operations_allowed"])
                self.assertTrue((root / "recovery-history").is_dir())
                snapshots = list((root / "recovery-history").glob("*/error.json"))
                self.assertEqual(len(snapshots), 1)
                self.assertEqual(json.loads(snapshots[0].read_text(encoding="utf-8"))["error"], "old provider failure")
            finally:
                cinematic._jobs.pop(job["id"], None)

    def test_ui_rebuild_restart_rehydrates_full_source_speech_reference(self):
        """Exercise rebuild persistence before the Story First planner entrypoint."""
        with tempfile.TemporaryDirectory(prefix="peakcut-story-rebuild-index-") as tmp:
            root = Path(tmp)
            source = root / "source.mkv"
            source.write_bytes(b"source")
            source_sha = hashlib.sha256(b"source").hexdigest()
            metadata = {
                "source_sha256": source_sha,
                "audio_track_id": "ordinal=0|stream=1|language=rus|title=Dub|codec=ac3|channels=2",
                "language": "ru", "model": {"model_id": "test-model"},
                "algorithm_version": speech_index.ALGORITHM_VERSION,
                "word_normalisation_version": speech_index.WORD_NORMALISATION_VERSION,
                "cache_key": "test-cache",
            }
            index = {
                "version": speech_index.INDEX_VERSION, "status": "complete",
                "metadata": metadata, "search_scope": "full_source",
                "timestamp_space": "source", "timeline_mapping": "not_present",
                "source": {"duration": 100.0},
                "build": {"status": "complete", "completed_windows": 1, "total_windows": 1},
                "hypotheses": [{"source_start": 0.0, "source_end": 100.0}],
                "intervals": [], "words": [],
                "stats": {"hypothesis_count": 1, "interval_count": 0, "word_count": 0},
            }
            (root / "dialogue-search.json").write_text(json.dumps({
                "status": "complete", "search_scope": "full_source",
                "metadata": metadata,
            }), encoding="utf-8")
            (root / "speech-index-stage6e1-test.json").write_text(json.dumps(index), encoding="utf-8")
            for name, value in (
                    ("scene-analysis.json", {"scenes": [{"id": "scene-1", "start": 0, "end": 10,
                                                          "end": 10, "duration": 10, "excluded": False}]}),
                    ("event-analysis.json", {"version": cinematic.SEMANTIC_VERSION, "events": []}),
                    ("music-analysis.json", {"duration": 10}),
                    ("ai-scene-selection.json", {"status": "blocked", "failure_kind": "RESPONSE_VALIDATION"}),
                    ("error.json", {"error": "saved failure"})):
                (root / name).write_text(json.dumps(value), encoding="utf-8")
            options = cinematic.normalize_options(cinematic.story_product_options({
                "ai_mode": "enabled", "director_budget_usd": 1.0,
                "director_budget_permission": True, "music_source": "none",
                "audio_mode": "original_audio", "caption_mode": "off",
            }))
            job = {"id": "cin-story-restart", "user": "u_local", "dir": str(root),
                   "source_path": str(source), "source_sha256": source_sha,
                   "source": {"name": source.name, "duration": 100.0},
                   "status": "error", "options": options, "effective_options": options,
                   "progress": 0.95, "audio_track": {"audio_ordinal": 0, "index": 1,
                   "language": "rus", "title": "Dub", "codec": "ac3", "channels": 2}}
            cinematic._jobs[job["id"]] = job
            seen = {}

            class StopBeforePlanner(Exception):
                pass

            def no_provider(_job, _events, recovered_options, **_kwargs):
                seen["speech_reference"] = recovered_options.get("_speech_index_reference")
                raise StopBeforePlanner("integration probe")

            try:
                with patch.object(cinematic._queue, "put"), \
                     patch.object(cinematic, "validate_video", return_value={
                         "duration": 100.0, "has_audio": True, "audio_streams": [job["audio_track"]],
                     }), \
                     patch.object(cinematic, "_selected_audio_stream", return_value=job["audio_track"]), \
                     patch.object(cinematic, "_cached_scene_analysis_is_current", return_value=True), \
                     patch.object(cinematic, "_cached_event_analysis_is_current", return_value=True), \
                     patch.object(cinematic, "_read_existing_dialogue", return_value=[]), \
                     patch.object(cinematic, "_preplan_dialogue_context", return_value=[]), \
                     patch.object(cinematic, "analyze_events", return_value=[]), \
                     patch.object(cinematic.cinematic_stage6d, "build_semantic_blocks", return_value=[]), \
                     patch.object(cinematic, "_prepare_stage6e_narrative_candidates", return_value={"status": "NOT_APPLICABLE"}), \
                     patch.object(cinematic, "_write_analysis_provenance"), \
                     patch.object(cinematic, "_write_full_source_semantic_cache", return_value={"status": "PASS"}), \
                     patch.object(cinematic, "_ai_scene_notes", side_effect=no_provider):
                    cinematic.rebuild("u_local", job["id"])
                    restarted = json.loads((root / "job.json").read_text(encoding="utf-8"))
                    restarted["user"] = "u_local"
                    cinematic._run_job(restarted)
            except StopBeforePlanner:
                self.fail("The worker swallowed the planner probe unexpectedly.")
            finally:
                cinematic._jobs.pop(job["id"], None)
            if not isinstance(seen.get("speech_reference"), dict):
                self.fail(f"planner was not reached: stage={restarted.get('stage')} error={restarted.get('error')}")
            self.assertEqual(seen["speech_reference"]["metadata"]["source_sha256"], source_sha)
            self.assertTrue(seen["speech_reference"]["full_source_search"])

    def test_action_rebuild_uses_saved_analysis_without_ai_resume(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-action-rebuild-") as tmp:
            root = Path(tmp)
            source = root / "source.mkv"
            source.write_bytes(b"source")
            for name, value in (("scene-analysis.json", {"scenes": [{"id": "s"}]}),
                                ("event-analysis.json", {"version": cinematic.SEMANTIC_VERSION, "events": [{"id": "e"}]}),
                                ("music-analysis.json", {"duration": 60}),
                                ("ai-scene-selection.json", {
                                    "status": "blocked", "failure_kind": "RESPONSE_VALIDATION",
                                    "director_response_status": "RESPONSE_VALIDATION_FAILED",
                                })):
                (root / name).write_text(json.dumps(value), encoding="utf-8")
            job = {"id": "cin-action-recovery-test", "user": "u_local", "dir": str(root),
                   "source_path": str(source), "source_sha256": "sha", "status": "error",
                   "options": {"edit_mode": "action_edit", "ai_mode": "enabled"},
                   "effective_options": cinematic.normalize_options({
                       "edit_mode": "action_edit", "ai_mode": "enabled",
                   })}
            with patch.object(cinematic, "get_job", return_value=job), \
                 patch.object(cinematic, "_enqueue_saved_edit") as enqueue:
                result = cinematic.rebuild("u_local", job["id"])
            self.assertEqual(result["status"], "error")
            kwargs = enqueue.call_args.kwargs
            self.assertFalse(kwargs["resume_from_ai_stage"])
            self.assertTrue(kwargs["rebuild_plan"])
            recovery_plan = json.loads((root / "recovery-plan.json").read_text(encoding="utf-8"))
            self.assertEqual(recovery_plan["resume_from"], "saved_analysis")
            self.assertFalse(recovery_plan["new_paid_ai_call_made"])

    def test_ai_resume_rebuild_enters_live_ai_path(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-ai-resume-") as tmp:
            root = Path(tmp)
            source = root / "source.mkv"
            music = root / "music.mp3"
            source.write_bytes(b"source")
            music.write_bytes(b"music")
            (root / "scene-analysis.json").write_text(json.dumps({
                "scenes": [{"id": "scene-1", "start": 0.0, "end": 15.0, "duration": 15.0,
                             "excluded": False, "representative_frame": ""}]}), encoding="utf-8")
            (root / "event-analysis.json").write_text(json.dumps({
                "version": cinematic.SEMANTIC_VERSION,
                "events": [{"id": "event-1", "start": 0.0, "end": 15.0, "duration": 15.0,
                             "shot_ids": ["scene-1"], "representative_frames": [],
                             "dialogue": "", "focus_mode": "saliency_or_center"}]}), encoding="utf-8")
            (root / "music-analysis.json").write_text(json.dumps({"duration": 30.0}), encoding="utf-8")
            options = cinematic.normalize_options({
                "music_source": "library", "audio_mode": "music_only", "caption_mode": "off",
                "duration": 15, "ai_mode": "enabled", "director_budget_usd": 0.20,
                "director_budget_permission": True,
            })
            ai_notes = {"status": "available", "model": "google/gemini-3-flash-preview",
                        "director_model": options["director_model"], "recommendations": [], "semantic_blocks": [],
                        "attempts": [{"stage": "discovery", "status": "success"},
                                     {"stage": "director", "status": "success"}]}
            plan = {"planner_version": cinematic.PLANNER_VERSION, "total_duration": 15.0,
                    "segments": [], "music_segment": {"start": 0.0, "end": 15.0}}
            job = {
                "id": "cin-ai-resume", "user": "u_local", "dir": str(root),
                "source_path": str(source), "source": {"name": "source.mkv", "duration": 15.0},
                "options": options, "effective_options": options, "selected_music": {
                    "track_id": "track-1", "title": "Test music", "path": str(music),
                }, "status": "queued", "progress": 0.0, "cancel_requested": False,
                "repeat": False, "rebuild_plan": True, "resume_from_ai_stage": True,
                "reuse_cached_scene_analysis": True, "reuse_cached_event_analysis": True,
                "reuse_cached_dialogue": True,
            }

            def fake_render(_source, _music_path, _plan, _options, output, **_kwargs):
                Path(output).write_bytes(b"mp4")
                return {"duration": 15.0}

            with patch.object(cinematic, "validate_video", return_value={
                "duration": 15.0, "has_audio": False, "audio_streams": [],
            }), patch.object(cinematic, "verify_music_decode", return_value={"sha256": "music-sha"}), \
                 patch.object(cinematic, "_cached_event_analysis_is_current", return_value=True), \
                 patch.object(cinematic, "_read_existing_dialogue", return_value=[]), \
                 patch.object(cinematic, "_preplan_dialogue_context", return_value=[]), \
                 patch.object(cinematic, "_write_analysis_provenance"), \
                 patch.object(cinematic, "_ai_scene_notes", return_value=ai_notes) as ai_call, \
                 patch.object(cinematic, "_make_plan_with_dialogue_boundaries", return_value=(plan, {})), \
                 patch.object(cinematic, "_persist_plan_only_reports"), \
                 patch.object(cinematic, "_ensure_renderable_plan"), \
                 patch.object(cinematic, "render_plan", side_effect=fake_render), \
                 patch.object(cinematic, "quality_gate", return_value={"technical_status": "PASS", "errors": []}):
                cinematic._run_job(job)

            self.assertEqual(job["status"], "done")
            ai_call.assert_called_once()
            self.assertEqual(json.loads((root / "ai-scene-selection.json").read_text(encoding="utf-8"))["status"], "available")

    def test_failed_final_director_cannot_be_replaced_by_discovery(self):
        failed = {
            "status": "available", "model": "google/gemini-3.1-flash-lite",
            "director_model": "google/gemini-3-flash-preview",
            "attempts": [{"stage": "discovery", "status": "success"},
                         {"stage": "director", "status": "failed"}],
            "final_model_note": "Final semantic model unavailable: The AI did not answer.",
        }
        self.assertFalse(cinematic._final_director_response_is_valid(failed))
        self.assertTrue(cinematic._final_director_response_is_valid({
            **failed, "final_model_note": "",
            "director_response_status": "LIVE_SOURCE_BOUND",
            "attempts": [{"stage": "discovery", "status": "success"},
                         {"stage": "director", "status": "success"}],
        }))

    def test_initial_plan_does_not_consume_dialogue_recovery_budget(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-recovery-clock-") as tmp:
            root = Path(tmp)
            source = root / "source.mkv"
            source.write_bytes(b"source")
            options = cinematic.normalize_options({
                "duration": 15, "ai_mode": "disabled", "audio_mode": "music_only",
            })
            options["_dialogue_boundary_max_seconds"] = 0.1
            plan = {"total_duration": 15.0, "segments": [], "retained_dialogue_timeline": {"phrases": []}}

            def slow_plan(*_args, **_kwargs):
                time.sleep(0.15)
                return dict(plan)

            with patch.object(cinematic, "make_plan", side_effect=slow_plan), \
                 patch.object(cinematic, "prepare_captions", return_value={}), \
                 patch.object(cinematic.cinematic_stage6d, "_private_memory_bytes", return_value=1000):
                result, _captions = cinematic._make_plan_with_dialogue_boundaries(
                    source, {"duration": 30.0}, [], options, None, None, "test", [], None, [],
                    {"dir": str(root)}, [], search_limits={"wall_clock_seconds": 1.0})

            self.assertEqual(result["total_duration"], 15.0)
            recovery = json.loads((root / "dialogue-boundary-recovery.json").read_text(encoding="utf-8"))
            self.assertEqual(recovery["status"], "NOT_NEEDED")
            self.assertGreaterEqual(recovery["initial_plan_elapsed_seconds"], 0.1)
            accounting = recovery["resource_accounting"]
            self.assertEqual(accounting["worker"]["baseline_private_bytes"], 1000)
            self.assertEqual(accounting["initial_planning"]["baseline_private_bytes"], 1000)
            self.assertEqual(accounting["recovery"]["baseline_private_bytes"], 1000)
            self.assertEqual(accounting["recovery"]["delta_private_bytes"], 0)
            self.assertIn("asr_vad", accounting)

    def test_event_analysis_reuses_existing_face_features(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-events-cache-") as tmp:
            root = Path(tmp)
            scenes = [{"id": "s1", "start": 0.0, "end": 2.0, "duration": 2.0,
                       "representative_frame": "", "excluded": False, "subject_detector": "none",
                       "subject_detections": [], "face_detected": False, "reframe_center_x": 0.5,
                       "reframe_center_y": 0.5, "focus_mode": "saliency_or_center", "brightness": 0.5,
                       "motion_intensity": 0.1, "sharpness": 1.0}]
            with patch.object(cinematic, "_detect_face_boxes", side_effect=AssertionError("face detector repeated")):
                events = cinematic.analyze_events(scenes, root)
            self.assertEqual(len(events), 1)
            self.assertTrue((root / "event-analysis.json").is_file())


if __name__ == "__main__":
    unittest.main()
