"""Bounded automatic recovery for source speech-boundary failures."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import cinematic


def _bad_plan(source_id="scene-1", *, phrase_start=0.2, phrase_end=1.2,
              source_out=1.0, approved_end=3.0, complete=False):
    return {
        "requested_duration": 1.0,
        "total_duration": 1.0,
        "segments": [{
            "source_id": source_id, "event_id": "event-1", "source_in": 0.0,
            "source_out": source_out, "approved_source_start": 0.0,
            "approved_source_end": approved_end, "timeline_in": 0.0,
            "timeline_out": 1.0, "playback_speed": 1.0,
            "crop": {"mode": "face_or_person", "center_x": 0.5, "center_y": 0.5,
                     "anchor_class": "target_character"},
        }],
        "strict_vertical_required": True,
        "retained_dialogue_timeline": {"phrases": [{
            "complete": complete, "source_segments": [source_id],
            "source_s": phrase_start, "source_e": phrase_end,
            "text": "unfinished phrase",
            "words": [{"w": "unfinished", "source_s": phrase_start,
                        "source_e": phrase_end, "source_segment": source_id}],
        }]},
    }


class DialogueBoundaryRecoveryTests(unittest.TestCase):
    def _run(self, mode, make_plan, *, source_bytes=b"source", **option_overrides):
        with tempfile.TemporaryDirectory(prefix="peakcut-dialogue-recovery-") as temp:
            root = Path(temp)
            source = root / "source.mkv"
            source.write_bytes(source_bytes)
            options = cinematic.normalize_options({
                "edit_mode": mode, "duration": 15, "audio_mode": "dialogue_music",
                "music_source": "original_audio", "smart_reframe": True,
                **option_overrides,
            })
            for key in ("_dialogue_boundary_max_attempts", "_dialogue_boundary_max_seconds"):
                if key in option_overrides:
                    options[key] = option_overrides[key]
            calls = []

            def fake_prepare(job, source_path, plan, opts, existing_words=None, cancel=None):
                return {"status": "ready", "word_count": 1}

            with patch.object(cinematic, "make_plan", side_effect=make_plan) as mocked_make, \
                 patch.object(cinematic, "prepare_captions", side_effect=fake_prepare):
                result = cinematic._make_plan_with_dialogue_boundaries(
                    source, {"duration": 10.0, "audio_streams": []},
                    [{"id": "scene-1", "start": 0.0, "end": 3.0, "duration": 3.0,
                      "excluded": False, "face_detected": True, "reframe_center_x": 0.5,
                      "reframe_center_y": 0.5}], options, None, None, "fixture", [], None,
                    [{"id": "event-1", "start": 0.0, "end": 3.0, "shot_ids": ["scene-1"]}],
                    {"dir": str(root)}, [], cancel=None)
                calls.extend(mocked_make.call_args_list)
            artifact = json.loads((root / "dialogue-boundary-recovery.json").read_text(encoding="utf-8"))
            return result, calls, artifact

    def test_story_rebuilds_after_invalid_first_plan(self):
        def fake_make(source, source_info, scenes, options, *args, **kwargs):
            if options.get("_dialogue_boundary_excluded_shot_ids"):
                return _bad_plan("scene-2", phrase_start=0.1, phrase_end=0.4,
                                 source_out=1.0, approved_end=1.0, complete=True)
            return _bad_plan()

        result, calls, artifact = self._run("cinematic_story", fake_make)
        self.assertEqual(result[0]["segments"][0]["source_id"], "scene-2")
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(artifact["status"], "RECOVERED")
        self.assertEqual(artifact["paid_ai_calls"], 0)
        self.assertTrue(any("scene-1" in call.args[3].get(
            "_dialogue_boundary_excluded_shot_ids", []) for call in calls[1:]))

    def test_natural_boundary_extension_is_tried_before_safe_subinterval(self):
        def fake_make(source, source_info, scenes, options, *args, **kwargs):
            if options.get("_dialogue_boundary_recovery_candidate_ids"):
                candidate_id = options["_dialogue_boundary_recovery_candidate_ids"][0]
                return _bad_plan(candidate_id, phrase_start=0.2, phrase_end=0.8,
                                 source_out=0.8, approved_end=0.8, complete=True)
            return _bad_plan()

        with patch.object(cinematic, "_dialogue_boundary_vad_proof",
                          return_value={"method": "test_vad_pause", "status": "MEASURED"}):
            result, calls, artifact = self._run("cinematic_story", fake_make)
        self.assertEqual(result[0]["segments"][0]["source_id"].split("::", 1)[0], "scene-1")
        self.assertIn("::boundary-", result[0]["segments"][0]["source_id"])
        self.assertEqual(artifact["recovered_strategy"], "natural_boundary")
        self.assertTrue(any("::boundary-" in value for value in calls[1].args[3].get(
            "_dialogue_boundary_recovery_candidate_ids", [])))

    def test_full_dialogue_between_neighboring_shots_is_kept_atomic(self):
        def fake_make(source, source_info, scenes, options, *args, **kwargs):
            plan = _bad_plan("scene-1", phrase_start=0.2, phrase_end=3.8,
                             source_out=2.0, approved_end=2.0)
            plan["segments"].append({"source_id": "scene-2", "source_in": 2.0,
                                     "source_out": 3.8, "approved_source_start": 2.0,
                                     "approved_source_end": 5.0, "timeline_in": 1.0,
                                     "timeline_out": 2.8})
            plan["retained_dialogue_timeline"]["phrases"][0].update(
                {"source_segments": ["scene-1", "scene-2"], "source_s": 0.2, "source_e": 3.8})
            return plan

        with patch.object(cinematic, "_dialogue_boundary_vad_proof",
                          return_value={"method": "test_vad_pause", "status": "MEASURED"}):
            result, calls, artifact = self._run("cinematic_story", fake_make)
        self.assertEqual(len(calls), 1)
        self.assertEqual(artifact["status"], "RECOVERED")
        self.assertEqual(artifact["recovered_strategy"], "natural_boundary")
        phrase = result[0]["retained_dialogue_timeline"]["phrases"][0]
        self.assertTrue(phrase["complete"])
        self.assertEqual(phrase["source_segments"], ["scene-1", "scene-2"])
        self.assertEqual(artifact["completed_intervals"][0]["coverage_source_ids"],
                         ["scene-1", "scene-2"])

    def test_safe_subinterval_replaces_problem_interval(self):
        def fake_make(source, source_info, scenes, options, *args, **kwargs):
            if options.get("_dialogue_boundary_recovery_candidate_ids"):
                candidate_id = options["_dialogue_boundary_recovery_candidate_ids"][0]
                return _bad_plan(candidate_id, phrase_start=0.2, phrase_end=0.4,
                                 source_out=0.8, approved_end=0.8, complete=True)
            return _bad_plan(phrase_start=1.5, phrase_end=2.0, source_out=3.0, approved_end=3.0)

        with patch.object(cinematic, "_dialogue_boundary_vad_proof", return_value=None), \
             patch.object(cinematic, "_safe_visual_intervals_from_vad",
                          return_value=([(0.0, 1.0)], {"status": "PASS", "safe_intervals": [{"start": 0.0, "end": 1.0}]})):
            result, calls, artifact = self._run("cinematic_story", fake_make)
        self.assertIn("::sub-", result[0]["segments"][0]["source_id"])
        self.assertEqual(artifact["recovered_strategy"], "safe_subinterval")
        self.assertTrue(any("::sub-" in value for value in calls[1].args[3].get(
            "_dialogue_boundary_recovery_candidate_ids", [])))

    def test_complete_dialogue_between_neighboring_shots_is_not_rebuilt(self):
        def fake_make(source, source_info, scenes, options, *args, **kwargs):
            plan = _bad_plan("scene-1", complete=True)
            plan["segments"].append({"source_id": "scene-2", "source_in": 3.0, "source_out": 4.0,
                                     "timeline_in": 1.0, "timeline_out": 2.0})
            plan["retained_dialogue_timeline"]["phrases"][0].update(
                {"source_segments": ["scene-1", "scene-2"], "source_s": 0.2, "source_e": 3.8})
            return plan

        result, calls, artifact = self._run("cinematic_story", fake_make)
        self.assertEqual(len(calls), 1)
        self.assertEqual(artifact["status"], "NOT_NEEDED")
        self.assertEqual(len(result[0]["segments"]), 2)

    def test_no_progress_stops_and_story_error_is_not_character_shortage(self):
        def fake_make(source, source_info, scenes, options, *args, **kwargs):
            return _bad_plan()

        with self.assertRaises(cinematic.InsufficientSuitableFootage) as raised:
            self._run("cinematic_story", fake_make)
        self.assertNotIn("character material", str(raised.exception).lower())
        recovery = raised.exception.diagnostics["dialogue_boundary_recovery"]
        self.assertEqual(recovery["status"], "BLOCKED")
        self.assertTrue(any(row["status"] == "STOPPED_NO_PROGRESS" for row in recovery["attempts"]))
        self.assertLessEqual(len([row for row in recovery["attempts"] if row["status"] == "REJECTED"]), 2)

    def test_cancellation_and_attempt_limit_are_fail_closed(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-dialogue-cancel-") as temp:
            root = Path(temp)
            source = root / "source.mkv"
            source.write_bytes(b"source")
            options = cinematic.normalize_options({"edit_mode": "action_edit", "duration": 15,
                                                   "audio_mode": "dialogue_music", "music_source": "original_audio",
                                                   "_dialogue_boundary_max_attempts": 1})
            with patch.object(cinematic, "make_plan") as make_plan:
                with self.assertRaises(cinematic.Cancelled):
                    cinematic._make_plan_with_dialogue_boundaries(
                        source, {"duration": 10.0, "audio_streams": []}, [], options, None, None,
                        "fixture", [], None, [], {"dir": str(root)}, [], cancel=lambda: True)
                make_plan.assert_not_called()

    def test_character_edit_keeps_character_boundary_label(self):
        def fake_make(source, source_info, scenes, options, *args, **kwargs):
            return _bad_plan()

        with self.assertRaises(cinematic.InsufficientSuitableFootage) as raised:
            self._run("character_edit", fake_make, _dialogue_boundary_max_attempts=1)
        self.assertIn("approved character material", str(raised.exception))

    def test_story_action_emotional_and_character_modes_recover_locally(self):
        for mode in ("cinematic_story", "action_edit", "emotional_edit", "character_edit"):
            def fake_make(source, source_info, scenes, options, *args, **kwargs):
                if options.get("_dialogue_boundary_excluded_shot_ids"):
                    return _bad_plan("scene-2", phrase_start=0.1, phrase_end=0.4,
                                     source_out=1.0, approved_end=1.0, complete=True)
                return _bad_plan()

            result, calls, artifact = self._run(mode, fake_make)
            self.assertEqual(result[0]["segments"][0]["source_id"], "scene-2", mode)
            self.assertGreaterEqual(len(calls), 2, mode)
            self.assertEqual(artifact["status"], "RECOVERED", mode)
            self.assertEqual(artifact["paid_ai_calls"], 0, mode)


if __name__ == "__main__":
    unittest.main()
