"""Regression coverage for the strict Cinematic Story active-speaker contract."""
from __future__ import annotations

import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from studio import cinematic, cinematic_active_speaker as active


def _track(track_id: str, center_x: float) -> dict:
    return {"track_id": track_id, "observations": [
        {"time": round(index / 25, 3), "box": {"x": center_x - 0.08, "y": 0.25,
                                                   "w": 0.16, "h": 0.30}, "confidence": 0.9}
        for index in range(80)
    ]}


def _synthetic_audio_streams() -> list[dict]:
    return [{"audio_ordinal": 0, "index": 1, "language": "eng", "title": "Original",
             "codec": "aac", "channels": 2, "start_time": 0.0, "duration": 7200.0,
             "disposition": {"original": 1}}]


class ActiveSpeakerContractTests(unittest.TestCase):
    def test_progressive_ranking_keeps_complete_connected_units_without_event_cap(self):
        blocks = [{
            "id": "block-a", "source_event_id": "event-a",
            "dialogue_units": [{"id": f"unit-{index}", "start": index * 2.0,
                                 "end": index * 2.0 + 1.5, "complete": True,
                                 "boundary_proof": "pause_after"} for index in range(40)],
        }]
        ranked = active.rank_semantic_dialogue_candidates(blocks, requested_duration=20.0)
        self.assertTrue(ranked)
        self.assertGreaterEqual(ranked[0]["complete_unit_count"], 10)
        self.assertEqual(ranked[0]["ranking_method"],
                         "complete_canonical_dialogue_units_connected_by_source_time")
        self.assertLessEqual(ranked[0]["max_dialogue_gap_seconds"], 2.0)

    def test_stale_checkpoint_rechecks_only_proven_problem_ranges(self):
        persisted = {
            "progressive_search": {"version": "active-speaker-progressive-search-1"},
            "eligibility_refinement": {
                "version": "lightasd-dialogue-boundary-refinement-1",
                "selected_units": [{"unit_id": "unit-refined", "source_start": 98.0,
                                    "source_end": 101.0, "status": "NOT_CONFIRMED"}],
            },
            "eligible_intervals": [{"source_start": 10.0, "source_end": 11.0}],
        }
        ranked = [
            {"candidate_id": "candidate-complete", "source_ranges": [[9.0, 21.0]]},
            {"candidate_id": "candidate-refined", "source_ranges": [[97.0, 102.0]]},
            {"candidate_id": "candidate-unrelated", "source_ranges": [[200.0, 220.0]]},
        ]
        summaries = [
            {"candidate_id": "candidate-complete", "source_ranges": [[9.0, 21.0]],
             "confirmed_complete_dialogue_unit_ids": ["unit-complete"]},
            {"candidate_id": "candidate-refined", "source_ranges": [[97.0, 102.0]],
             "confirmed_complete_dialogue_unit_ids": []},
            {"candidate_id": "candidate-unrelated", "source_ranges": [[200.0, 220.0]],
             "confirmed_complete_dialogue_unit_ids": []},
        ]
        result = active._checkpoint_reanalysis_ranges(persisted, summaries, ranked)
        self.assertEqual(set(result), {"candidate-complete", "candidate-refined"})
        self.assertNotIn("candidate-unrelated", result)
        self.assertEqual(result["candidate-refined"], [(97.0, 102.0)])

    def test_progressive_replay_passes_targeted_force_ranges_to_analyzer(self):
        speech_index = {
            "version": "stage6e1-canonical-speech-index-1", "status": "complete",
            "search_scope": "full_source", "source": {"duration": 20},
            "metadata": {"source_sha256": "source",
                          "audio_track_id": "ordinal=0|stream=1|language=eng|title=Original|codec=aac|channels=2",
                          "language": "eng", "model": {"model_id": "test"},
                          "algorithm_version": "test", "word_normalisation_version": "test"},
            "words": [{"w": "line", "s": 1.0, "e": 2.0}],
        }
        blocks = [{"id": "block-1", "dialogue_units": [{"id": "unit-1", "start": 1.0,
                                                            "end": 2.0, "complete": True}]}]
        ranked = [{"candidate_id": "candidate-1", "source_ranges": [[0.5, 2.5]],
                   "complete_dialogue_unit_ids": ["unit-1"], "semantic_block_ids": ["block-1"]}]
        persisted = {
            "version": active.VERSION,
            "settings": {"source_sha256": "source", "speech_index_fingerprint": "fingerprint",
                          "model_sha256": "model", "detection_fps": active.DETECTION_FPS,
                          "visual_fps": active.VISUAL_FPS, "inference_stride_seconds": active.INFERENCE_STRIDE_SECONDS},
            "progressive_search": {"version": "active-speaker-progressive-search-1",
                                    "candidate_results": [{"candidate_id": "candidate-1",
                                                           "source_ranges": [[0.5, 2.5]],
                                                           "complete_dialogue_unit_ids": ["unit-1"],
                                                           "confirmed_complete_dialogue_unit_ids": ["unit-1"]}],
                                    "analyzed_candidate_ids": ["candidate-1"]},
            "eligibility_refinement": {"version": "lightasd-dialogue-boundary-refinement-1",
                                        "selected_units": []},
            "eligible_intervals": [{"source_start": 1.0, "source_end": 2.0,
                                     "status": "ELIGIBLE"}],
        }
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.mkv"
            source.write_bytes(b"source")
            cache = Path(temporary) / "active-speaker-index.json"
            cache.write_text(json.dumps(persisted), encoding="utf-8")
            calls = []

            def fake_analyze(*_args, **kwargs):
                calls.append(kwargs.get("force_analysis_ranges"))
                return {"version": active.VERSION, "status": "PARTIAL", "index_completeness": "partial",
                        "eligible_intervals": [{"source_start": 0.5, "source_end": 2.5,
                                                 "status": "ELIGIBLE"}],
                        "rejected_intervals": [], "completed_source_ranges": [{"start": 0.5, "end": 2.5}],
                        "settings": {}, "progressive_search": {}}

            def fake_refine(*_args, **_kwargs):
                return _args[5]

            with patch.object(active, "_sha256", return_value="source"), \
                 patch.object(active, "model_provenance", return_value={"onnx_sha256": "model"}), \
                 patch.object(active, "_speech_index_provenance",
                              return_value={"fingerprint": "fingerprint", "scope": "full_source",
                                            "status": "complete", "word_count": 1,
                                            "interval_count": 1, "source_duration_seconds": 20}), \
                 patch.object(active, "rank_semantic_dialogue_candidates", return_value=ranked), \
                 patch.object(active, "analyze", side_effect=fake_analyze), \
                 patch.object(active, "refine_dialogue_units", side_effect=fake_refine):
                active.analyze_progressive(source, {"duration": 20}, [], [], speech_index, blocks,
                                           target_duration=1.0, cache_path=cache)
            self.assertEqual(calls, [[(0.5, 2.5)]])

    def test_conversation_windows_do_not_combine_unrelated_or_uncovered_utterances(self):
        def unit(i, start, end, complete=True):
            return {"id": str(i), "start": start, "end": end, "complete": complete}
        blocks = [{"id": "a", "dialogue_units": [unit(1, 0, 20), unit(2, 20, 25, False),
                                                   unit(3, 25, 50)]},
                  {"id": "b", "dialogue_units": [unit(4, 100, 145)]}]
        self.assertEqual(active.complete_conversation_windows(blocks, {"1", "3"}, 45), [])
        windows = active.complete_conversation_windows(blocks, {"1", "3", "4"}, 45)
        self.assertEqual(windows[0]["unit_ids"], ["4"])
        self.assertEqual(windows[0]["estimated_frames"], 1350)

    def test_conversation_windows_keep_full_cross_block_units_and_source_order(self):
        blocks = [{"id": "a", "dialogue_units": [{"id": "1", "start": 10, "end": 30, "complete": True}]},
                  {"id": "b", "dialogue_units": [{"id": "2", "start": 31, "end": 56, "complete": True}]}]
        windows = active.complete_conversation_windows(blocks, {"1", "2"}, 45)
        self.assertEqual(windows[0]["unit_ids"], ["1", "2"])
        self.assertEqual(windows[0]["required_by_block"], {"a": ["1"], "b": ["2"]})
        self.assertEqual(windows[0]["estimated_frames"], 1350)

    def test_conversation_near_target_requires_explicit_tolerance(self):
        blocks = [{"id": "a", "dialogue_units": [
            {"id": "1", "start": 10, "end": 53, "complete": True}]}]
        self.assertEqual(active.complete_conversation_windows(blocks, {"1"}, 45), [])
        windows = active.complete_conversation_windows(blocks, {"1"}, 45, near_seconds=3)
        self.assertEqual(windows[0]["estimated_frames"], 1290)
        self.assertEqual(windows[0]["target_frames"], 1350)

    def test_partial_checkpoint_resumes_remaining_source_range_and_stays_partial(self):
        speech_index = {
            "version": "stage6e1-canonical-speech-index-1", "status": "complete",
            "search_scope": "full_source", "source": {"duration": 20},
            "metadata": {"source_sha256": "source",
                          "audio_track_id": "ordinal=0|stream=1|language=eng|title=Original|codec=aac|channels=2"},
            "words": [{"w": "first", "s": 1.0, "e": 1.8},
                      {"w": "second", "s": 10.0, "e": 10.8}],
        }
        detected_ranges = []
        built_ranges = []

        def fake_detect(_source, ranges, _width, _height, cancel=None):
            detected_ranges.extend(ranges)
            return [], {"status": "NOT_DETECTED", "sample_count": 0, "black_edge_sample_count": 0}

        def fake_build(_source, _info, ranges, _tracks, _bars, _scenes, _events, **_kwargs):
            built_ranges.extend(ranges)
            return ([{"source_start": ranges[0][0], "source_end": ranges[0][1],
                      "available_duration": ranges[0][1] - ranges[0][0],
                      "status": "ELIGIBLE", "face_track_id": "face-1",
                      "crop_trajectory": {"points": []}}], [], 0)

        with TemporaryDirectory() as temporary:
            cache = Path(temporary) / "active-speaker-index.json"
            calls = {"count": 0}

            def cancel_after_first_batch():
                calls["count"] += 1
                return calls["count"] > 1

            with patch.object(active, "_sha256", return_value="source"), \
                 patch.object(active, "_detect_tracks", side_effect=fake_detect), \
                 patch.object(active, "_build_eligibility", side_effect=fake_build):
                with self.assertRaises(RuntimeError):
                    active.analyze("source.mkv", {"duration": 20, "width": 1920, "height": 1080,
                                                   "audio_streams": _synthetic_audio_streams()},
                                   scenes=[], events=[], speech_index=speech_index,
                                   cache_path=cache, analysis_ranges=[(1.0, 2.0), (10.0, 11.0)],
                                   cancel=cancel_after_first_batch)
                checkpoint = json.loads(cache.read_text(encoding="utf-8"))
                self.assertEqual(checkpoint["index_completeness"], "partial")
                self.assertEqual(checkpoint["completed_source_ranges"], [{"start": 1.0, "end": 2.0}])
                resumed = active.analyze("source.mkv", {"duration": 20, "width": 1920, "height": 1080,
                                                         "audio_streams": _synthetic_audio_streams()},
                                         scenes=[], events=[], speech_index=speech_index,
                                         cache_path=cache, analysis_ranges=[(1.0, 2.0), (10.0, 11.0)])
        self.assertEqual(detected_ranges, [(1.0, 2.0), (10.0, 11.0)])
        self.assertEqual(built_ranges, [(1.0, 2.0), (10.0, 11.0)])
        self.assertEqual(resumed["index_completeness"], "partial")
        self.assertFalse(resumed["complete_index"])
        self.assertEqual(resumed["settings"]["audio_content_alignment_status"], "NOT_RUN")

    def test_multi_event_dialogue_unit_uses_all_confirmed_source_intervals(self):
        scenes = [{"id": f"shot-{name}", "start": start, "end": start + 1.0, "duration": 1.0}
                  for name, start in (("a", 0.0), ("b", 1.0), ("c", 2.0))]
        block = {
            "id": "block-cross-event", "source_event_id": "event-a",
            "source_event_ids": ["event-a", "event-b", "event-c"],
            "source_intervals": [{"source_id": scene["id"], "start": scene["start"], "end": scene["end"]}
                                  for scene in scenes],
            "dialogue_units": [{"id": "unit-cross-event", "start": 0.0, "end": 3.0,
                                 "source_interval": {"start": 0.0, "end": 3.0},
                                 "source_shot_ids": [scene["id"] for scene in scenes],
                                 "complete": True, "text": "A complete line across three shots."}],
            "required_dialogue_unit_ids": ["unit-cross-event"], "duration": 3.0,
        }
        active_rows = []
        for index, (event_id, scene_id) in enumerate(zip(
                ("event-a", "event-b", "event-c"), ("shot-a", "shot-b", "shot-c"))):
            start = float(index)
            active_rows.append({
                "id": f"active-{event_id}", "source_start": start, "source_end": start + 1.0,
                "available_duration": 1.0, "event_id": event_id, "scene_id": scene_id,
                "speaker_id": f"speaker-{index}", "face_track_id": f"face-{index}",
                "status": "ELIGIBLE", "active_speaker_evidence": {"status": "CONFIRMED"},
                "crop_trajectory": {"points": [
                    {"time": start, "box": {"x": 0.4, "y": 0.2, "w": 0.1, "h": 0.2},
                     "center_x": 0.45, "center_y": 0.3},
                    {"time": start + 1.0, "box": {"x": 0.4, "y": 0.2, "w": 0.1, "h": 0.2},
                     "center_x": 0.45, "center_y": 0.3},
                ], "actual_safe_vertical": True},
                "temporal_association": {"status": "PASS"},
                "source_bars": {"status": "NOT_DETECTED"},
            })
        index = {"version": "test-active-index-multi-event", "status": "PASS",
                 "eligible_intervals": active_rows, "rejected_intervals": [],
                 "eligible_seconds": 3.0, "diarization_status": "NOT_AVAILABLE"}
        notes = {"semantic_blocks": [block],
                 "director_sequence": {"status": "PASS", "block_ids": [block["id"]],
                                        "rows": [{"block_id": block["id"], "phase": "build",
                                                  "required": True,
                                                  "required_dialogue_unit_ids": ["unit-cross-event"],
                                                  "transition_reason": "one complete cross-event line"}]}}
        options = {"duration": 3.0, "music_source": "original_audio", "music_start_offset": 0.0,
                   "color_grading": "clean", "atmosphere": "dramatic", "effects_intensity": 0.0}
        with patch.object(cinematic, "_ensure_active_speaker_index", return_value=index), \
             patch.object(active, "crop_points_for_interval",
                          side_effect=lambda row, start, end: row["crop_trajectory"]["points"]), \
             patch.object(cinematic.cinematic_contract, "trajectory_crop_safe", return_value=True):
            plan = cinematic._make_active_speaker_plan(
                Path("fixture.mkv"), {"duration": 100.0, "width": 1920, "height": 1080},
                scenes, [], options, None, None, "test", [], notes)

        self.assertEqual(plan["total_duration"], 3.0)
        self.assertEqual([row["event_id"] for row in plan["segments"]],
                         ["event-a", "event-b", "event-c"])
        self.assertEqual(plan["semantic_dialogue_units"][0]["id"], "unit-cross-event")
        self.assertEqual(plan["timeline_diagnostics"]["director_blocks"][0]["implementation_status"],
                         "IMPLEMENTED")

    def test_light_asd_window_audio_matches_visual_timestamp_with_source_offset(self):
        tracks = [_track("face-track-1", 0.5)]
        mfcc_starts = []

        class FakeSession:
            def run(self, _outputs, feeds):
                mfcc_starts.append(float(feeds["audio_mfcc"][0, 0, 0]))
                return [np.ones((25, 1), dtype=np.float32)]

        def fake_frames(_source, start, _end, _width, _height, _fps):
            for frame_index in range(90):
                yield start + frame_index / 25.0, np.zeros((8, 8, 3), dtype=np.uint8)

        def fake_mfcc(_samples):
            rows = np.zeros((500, 13), dtype=np.float32)
            rows[:, 0] = np.arange(500, dtype=np.float32)
            return rows

        with patch.object(active, "_frame_stream", side_effect=fake_frames), \
             patch.object(active, "_audio_samples", return_value=np.zeros(50000, dtype=np.float32)), \
             patch.object(active, "_mfcc", side_effect=fake_mfcc), \
             patch.object(active, "_face_crop", return_value=np.zeros((112, 112), dtype=np.uint8)), \
             patch.object(active, "_session", return_value=FakeSession()):
            eligible, _rejected, _switches = active._build_eligibility(
                source=None, source_info={"width": 1920, "height": 1080},
                speech_ranges=[(0.0, 2.6)], tracks=tracks,
                bars={"status": "NOT_DETECTED"}, scenes=[], events=[], cancel=None,
                audio_ordinal=3, audio_time_offset=0.125)

        windows = [window["inference_window"] for row in eligible
                   for window in (row.get("active_speaker_evidence") or {}).get("windows", [])]
        self.assertGreaterEqual(len(windows), 4)
        starts = [float(window["visual_window_start"]) for window in windows]
        targets = [float(window["inference_target_start"]) for window in windows]
        self.assertTrue(all(abs(start - target) <= 1 / 25 + 1e-6 for start, target in zip(starts, targets)))
        self.assertTrue(all(abs((right - left) - 0.5) <= 1 / 25 + 1e-6
                            for left, right in zip(targets, targets[1:])))
        self.assertTrue(all(abs(float(window["audio_window_start"]) -
                               float(window["visual_window_start"]) - 0.125) <= 1e-6
                            for window in windows))
        expected_mfcc = [round((float(window["visual_window_start"]) + 0.125) / 0.01)
                         for window in windows]
        self.assertEqual(mfcc_starts[:len(expected_mfcc)], [float(value) for value in expected_mfcc])
        self.assertTrue(all(float(window["source_start"]) == float(window["inference_window"]["visual_window_start"])
                            for row in eligible
                            for window in (row.get("active_speaker_evidence") or {}).get("windows", [])))

    def test_natural_pause_extension_requires_continuous_face_and_claims_no_score(self):
        unit = {"id": "unit-pause", "source_interval": {"start": 1.0, "end": 3.0},
                "complete": True}
        track = {"track_id": "face-track-1", "observations": [
            {"time": round(index / 10, 3),
             "box": {"x": 0.4, "y": 0.2, "w": 0.1, "h": 0.2}, "confidence": 0.9}
            for index in range(8, 33)
        ]}
        row = {"source_start": 1.4, "source_end": 2.7, "available_duration": 1.3,
               "face_track_id": "face-track-1", "active_speaker_evidence": {
                   "status": "CONFIRMED", "windows": [{"source_start": 1.4, "source_end": 2.4}]},
               "crop_trajectory": {"actual_safe_vertical": True},
               "source_bars": {"status": "NOT_DETECTED"}}
        extended = active._extend_row_over_natural_pause(
            row, unit, track, [], 1920, 1080)
        self.assertIsNotNone(extended)
        self.assertEqual((extended["source_start"], extended["source_end"]), (1.0, 3.0))
        self.assertTrue(extended["speech_activity"]["pause_is_not_speech"])
        self.assertTrue(extended["natural_pause_evidence"]["pause_intervals"])
        self.assertFalse(any("score_logit" in pause for pause in
                             extended["natural_pause_evidence"]["pause_intervals"]))

    def test_active_story_solver_never_assigns_unrelated_interval_to_director_block(self):
        scenes = [
            {"id": "conversation-a", "start": 10.0, "end": 12.0, "duration": 2.0},
            {"id": "conversation-b", "start": 12.0, "end": 14.0, "duration": 2.0},
            {"id": "unrelated", "start": 50.0, "end": 54.0, "duration": 4.0},
        ]
        blocks = [
            {"id": "block-0001", "source_event_id": "conversation-a",
             "source_event_ids": ["conversation-a"],
             "source_intervals": [{"source_id": "conversation-a", "start": 10.0, "end": 12.0}],
             "dialogue_units": [{"id": "unit-a", "start": 10.0, "end": 12.0,
                                 "complete": True, "text": "First complete line."}],
             "required_dialogue_unit_ids": ["unit-a"], "duration": 2.0},
            {"id": "block-0002", "source_event_id": "conversation-b",
             "source_event_ids": ["conversation-b"],
             "source_intervals": [{"source_id": "conversation-b", "start": 12.0, "end": 14.0}],
             "dialogue_units": [{"id": "unit-b", "start": 12.0, "end": 14.0,
                                 "complete": True, "text": "Second complete line."}],
             "required_dialogue_unit_ids": ["unit-b"], "duration": 2.0},
            {"id": "block-0003", "source_event_id": "unrelated",
             "source_event_ids": ["unrelated"],
             "source_intervals": [{"source_id": "unrelated", "start": 50.0, "end": 54.0}],
             "dialogue_units": [{"id": "unit-x", "start": 50.0, "end": 54.0,
                                 "complete": True, "text": "Unrelated line."}],
             "required_dialogue_unit_ids": ["unit-x"], "duration": 4.0},
        ]
        active_rows = []
        for source_id, start, end in (
                ("unrelated", 50.0, 54.0),
                ("conversation-a", 10.0, 12.0),
                ("conversation-b", 12.0, 14.0)):
            active_rows.append({
                "id": source_id, "source_start": start, "source_end": end,
                "available_duration": end - start, "event_id": source_id,
                "scene_id": source_id, "speaker_id": f"speaker-{source_id}",
                "face_track_id": f"face-{source_id}",
                "status": "ELIGIBLE",
                "active_speaker_evidence": {"status": "CONFIRMED"},
                "crop_trajectory": {"points": [
                    {"time": start, "box": {"x": 0.4, "y": 0.2, "w": 0.1, "h": 0.2},
                     "center_x": 0.45, "center_y": 0.3},
                    {"time": end, "box": {"x": 0.4, "y": 0.2, "w": 0.1, "h": 0.2},
                     "center_x": 0.45, "center_y": 0.3},
                ], "actual_safe_vertical": True},
                "temporal_association": {"status": "PASS"},
                "source_bars": {"status": "NOT_DETECTED"},
            })
        index = {"version": "test-active-index", "status": "PASS",
                 "eligible_intervals": active_rows, "rejected_intervals": [],
                 "eligible_seconds": 8.0, "diarization_status": "NOT_AVAILABLE"}
        notes = {
            "semantic_blocks": blocks,
            "director_sequence": {"status": "PASS", "block_ids": ["block-0001", "block-0002"],
                                   "rows": [
                                       {"block_id": "block-0001", "phase": "hook",
                                        "required_dialogue_unit_ids": ["unit-a"],
                                        "transition_reason": "question to answer"},
                                       {"block_id": "block-0002", "phase": "resolution",
                                        "required_dialogue_unit_ids": ["unit-b"],
                                        "transition_reason": "answer completes the thought"},
                                   ]},
        }
        options = {"duration": 4.0, "music_source": "original_audio",
                   "music_start_offset": 0.0, "color_grading": "clean",
                   "atmosphere": "dramatic",
                   "effects_intensity": 0.0}
        with patch.object(cinematic, "_ensure_active_speaker_index", return_value=index), \
             patch.object(active, "crop_points_for_interval",
                          side_effect=lambda row, start, end: row["crop_trajectory"]["points"]), \
             patch.object(cinematic.cinematic_contract, "trajectory_crop_safe", return_value=True):
            plan = cinematic._make_active_speaker_plan(
                Path("fixture.mkv"), {"duration": 100.0, "width": 1920, "height": 1080},
                scenes, [], options, None, None, "test", [], notes)

        self.assertEqual([row["event_id"] for row in plan["segments"]],
                         ["conversation-a", "conversation-b"])
        self.assertNotIn("unrelated", [row["event_id"] for row in plan["segments"]])
        self.assertTrue(plan["semantic_director_required"])
        self.assertTrue(plan["ai_recommendations_applied"])

    def test_story_is_strict_but_other_edit_modes_keep_their_contract(self):
        self.assertTrue(cinematic._is_active_speaker_vertical_story(
            {"edit_mode": "cinematic_story", "_active_speaker_vertical_enforced": True}))
        self.assertFalse(cinematic._is_active_speaker_vertical_story(
            {"edit_mode": "cinematic_story"}))
        self.assertFalse(cinematic._is_active_speaker_vertical_story({"edit_mode": "action_edit"}))
        self.assertFalse(cinematic._is_active_speaker_vertical_story({"edit_mode": "character_edit"}))

    def test_active_story_binds_interval_to_overlapping_block_and_selected_unit(self):
        scenes = [{"id": "shot-39", "start": 39.0, "end": 40.0, "duration": 1.0}]
        blocks = [
            {"id": "block-aggregate", "source_event_id": "event-39",
             "source_event_ids": ["event-39"],
             "source_intervals": [{"source_id": "shot-39", "start": 39.0, "end": 40.0}],
             "dialogue_units": [{"id": "unit-before", "start": 38.0, "end": 39.0,
                                 "source_interval": {"start": 38.0, "end": 39.0},
                                 "complete": True, "text": "Previous line."}],
             "required_dialogue_unit_ids": ["unit-before"]},
            {"id": "block-specific", "source_event_id": "event-39",
             "source_event_ids": ["event-39"],
             "source_intervals": [{"source_id": "shot-39", "start": 39.0, "end": 40.0}],
             "dialogue_units": [
                 {"id": "unit-target", "start": 39.0, "end": 40.0,
                  "source_interval": {"start": 39.0, "end": 40.0},
                  "complete": True, "text": "The selected line."},
                 {"id": "unit-unselected", "start": 50.0, "end": 51.0,
                  "source_interval": {"start": 50.0, "end": 51.0},
                  "complete": True, "text": "A different line."}],
             "required_dialogue_unit_ids": ["unit-target", "unit-unselected"]},
        ]
        index = {"version": "test-active-index-specific-block", "status": "PASS",
                 "eligible_intervals": [{
                     "id": "active-39", "source_start": 39.0, "source_end": 40.0,
                     "available_duration": 1.0, "event_id": "event-39", "scene_id": "shot-39",
                     "speaker_id": "speaker-39", "face_track_id": "face-39", "status": "ELIGIBLE",
                     "active_speaker_evidence": {"status": "CONFIRMED"},
                     "crop_trajectory": {"points": [
                         {"time": 39.0, "box": {"x": 0.4, "y": 0.2, "w": 0.1, "h": 0.2},
                          "center_x": 0.45, "center_y": 0.3},
                         {"time": 40.0, "box": {"x": 0.4, "y": 0.2, "w": 0.1, "h": 0.2},
                          "center_x": 0.45, "center_y": 0.3}],
                         "actual_safe_vertical": True},
                     "source_bars": {"status": "NOT_DETECTED"},
                 }], "rejected_intervals": [], "eligible_seconds": 1.0,
                 "diarization_status": "NOT_AVAILABLE"}
        notes = {"semantic_blocks": blocks,
                 "director_sequence": {"status": "PASS", "block_ids": ["block-specific"],
                                        "rows": [{"block_id": "block-specific", "phase": "hook",
                                                  "required": True, "required_dialogue_unit_ids": ["unit-target"],
                                                  "transition_reason": "specific source line"}]}}
        options = {"duration": 1.0, "music_source": "original_audio", "music_start_offset": 0.0,
                   "color_grading": "clean", "atmosphere": "dramatic", "effects_intensity": 0.0}
        with patch.object(cinematic, "_ensure_active_speaker_index", return_value=index), \
             patch.object(active, "crop_points_for_interval",
                          side_effect=lambda row, start, end: row["crop_trajectory"]["points"]), \
             patch.object(cinematic.cinematic_contract, "trajectory_crop_safe", return_value=True), \
             patch.object(cinematic.cinematic_stage6d, "block_capacity_variants",
                          wraps=cinematic.cinematic_stage6d.block_capacity_variants) as capacity_call:
            plan = cinematic._make_active_speaker_plan(
                Path("fixture.mkv"), {"duration": 100.0, "width": 1920, "height": 1080},
                scenes, [], options, None, None, "test", [], notes)

        self.assertEqual([row["semantic_block_id"] for row in plan["segments"]], ["block-specific"])
        solver_block = next(block for block in capacity_call.call_args.args[0]
                            if block["id"] == "block-specific")
        self.assertEqual([unit["id"] for unit in solver_block["dialogue_units"]], ["unit-target"])

    def test_dubbed_canonical_speech_track_resolves_original_active_audio_by_metadata(self):
        streams = [
            {"audio_ordinal": 0, "index": 1, "language": "rus", "title": "Dub",
             "codec": "ac3", "channels": 6, "start_time": "0.000", "duration": 9316.224,
             "disposition": {"dub": 1}},
            {"audio_ordinal": 3, "index": 4, "language": "eng", "title": "Original",
             "codec": "ac3", "channels": 6, "start_time": "0.000", "duration": 9317.248,
             "disposition": {"original": 0}},
        ]
        result = active._select_active_speaker_audio(
            streams, "ordinal=0|stream=1|language=rus|title=Dub|codec=ac3|channels=6")
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["active_track"]["audio_ordinal"], 3)
        self.assertEqual(result["timestamp_alignment"]["active_audio_time_offset_seconds"], 0.0)
        self.assertEqual(result["timestamp_alignment"]["timestamp_space"], "source_container_seconds")

    def test_short_crop_split_reuses_only_same_confirmed_track(self):
        row = {"crop_trajectory": {"points": [
            {"time": 10.1, "box": {"x": 0.4, "y": 0.2, "w": 0.1, "h": 0.2}},
            {"time": 10.3, "box": {"x": 0.41, "y": 0.2, "w": 0.1, "h": 0.2}},
        ]}}
        points = active.crop_points_for_interval(row, 10.0, 10.04)
        self.assertEqual(len(points), 2)
        self.assertEqual(points[0]["time"], 10.1)
        self.assertEqual(points[1]["time"], 10.3)

    def test_decoded_face_check_retries_bounded_scales_without_lowering_threshold(self):
        class FakeDetector:
            def __init__(self):
                self.size = None

            def setInputSize(self, size):
                self.size = size

            def detect(self, _frame):
                return 0, np.ones((1, 15), dtype=np.float32) if self.size == (540, 960) else None

        frame = np.zeros((1920, 1080, 3), dtype=np.uint8)
        count, scale = active._decoded_face_detection(FakeDetector(), frame)
        self.assertEqual(count, 1)
        self.assertEqual(scale, 0.5)

    def test_active_speaker_render_floor_is_not_a_search_pool_limit(self):
        self.assertEqual(cinematic.ACTIVE_SPEAKER_MIN_RENDERABLE_INTERVAL, 0.50)
        self.assertEqual(active._speech_ranges({"intervals": [
            {"source_start": 7000, "source_end": 7000.1, "status": "speech_detected"}
        ]}, 7200), [(7000.0, 7000.1)])

    def test_caption_coverage_accepts_exact_source_boundary_to_first_word(self):
        covered, reason = cinematic._caption_covers_speech_window(
            {"start": 34.2, "end": 34.32, "source_segment": "seg-1",
             "source_s": 1100.6, "source_e": 1100.72},
            [{"start": 34.32, "end": 35.52, "source_segment": "seg-1",
              "source_s": 1100.72, "source_e": 1101.92}],
        )
        self.assertTrue(covered)
        self.assertEqual(reason, "source_boundary_adjacency")

    def test_active_selection_follows_av_score_not_face_order_and_records_switch(self):
        tracks = [_track("face-track-large", 0.30), _track("face-track-speaking", 0.72)]
        calls = {"count": 0}

        def fake_scores(_audio, _rows, _tracks, start, _source_start):
            calls["count"] += 1
            if calls["count"] == 2:
                return []
            speaker = "face-track-speaking" if calls["count"] <= 2 else "face-track-large"
            other = "face-track-large" if speaker == "face-track-speaking" else "face-track-speaking"
            score = 1.2 if speaker == "face-track-speaking" else 1.8
            return [
                {"face_track_id": speaker, "score_logit": score, "frame_score_min": 0.4,
                 "frame_score_max": 1.8, "face_coverage": 1.0,
                 "source_start": start, "source_end": start + 1.0},
                {"face_track_id": other, "score_logit": -1.0, "frame_score_min": -1.4,
                 "frame_score_max": -0.5, "face_coverage": 1.0,
                 "source_start": start, "source_end": start + 1.0},
            ]

        def fake_frames(_source, start, _end, _width, _height, _fps):
            for index in range(80):
                yield start + index / 25.0, np.zeros((8, 8, 3), dtype=np.uint8)

        bars = {"status": "NOT_DETECTED", "sample_count": 1, "black_edge_sample_count": 0}
        with patch.object(active, "_frame_stream", side_effect=fake_frames), \
             patch.object(active, "_audio_samples", return_value=np.zeros(32000, dtype=np.float32)), \
             patch.object(active, "_mfcc", return_value=np.zeros((400, 13), dtype=np.float32)), \
             patch.object(active, "_face_crop", return_value=np.zeros((112, 112), dtype=np.uint8)), \
             patch.object(active, "_score_window", side_effect=fake_scores):
            eligible, rejected, switches = active._build_eligibility(
                source=None, source_info={"width": 1920, "height": 804},
                speech_ranges=[(0.0, 2.5)], tracks=tracks, bars=bars,
                scenes=[], events=[], cancel=None)
        self.assertGreaterEqual(len(eligible), 1)
        self.assertEqual(switches, 1)
        self.assertEqual(eligible[0]["face_track_id"], "face-track-speaking")
        self.assertTrue(any(row["face_track_id"] == "face-track-large" for row in eligible))
        self.assertFalse(any(row.get("face_track_id") == "face-track-speaking" and row.get("status") == "REJECTED"
                             for row in rejected))

    def test_overlapping_speaker_groups_preserve_uncontested_dialogue(self):
        def group(track, start, end, score):
            return {"face_track_id": track, "speaker_id": track,
                    "source_start": start, "source_end": end,
                    "windows": [{"source_start": start, "source_end": end, "score_logit": score}]}
        accepted, rejected = active._partition_speaker_groups([
            group("a", 0.0, 10.0, 0.0), group("b", 9.5, 15.0, 1.0)])
        self.assertEqual([(r["face_track_id"], r["source_start"], r["source_end"])
                          for r in accepted], [("a", 0.0, 9.5), ("b", 9.5, 15.0)])
        self.assertEqual(rejected, [])

    def test_ambiguous_speaker_overlap_rejects_only_intersection(self):
        def group(track, start, end):
            return {"face_track_id": track, "speaker_id": track,
                    "source_start": start, "source_end": end,
                    "windows": [{"source_start": start, "source_end": end, "score_logit": 1.0}]}
        accepted, rejected = active._partition_speaker_groups([
            group("a", 0.0, 10.0), group("b", 9.5, 15.0)])
        self.assertEqual([(r["source_start"], r["source_end"]) for r in accepted],
                         [(0.0, 9.5), (10.0, 15.0)])
        self.assertEqual([(r["source_start"], r["source_end"]) for r in rejected], [(9.5, 10.0)])

    def test_source_bars_reject_interval_instead_of_letterboxing(self):
        tracks = [_track("face-track-1", 0.5)]
        bars = {"status": "DETECTED", "sample_count": 10, "black_edge_sample_count": 10}
        def fake_scores(_audio, _rows, _tracks, start, _source_start):
            return [{"face_track_id": "face-track-1", "score_logit": 1.0,
                     "frame_score_min": 0.5, "frame_score_max": 1.5,
                     "face_coverage": 1.0, "source_start": start, "source_end": start + 1.0}]

        with patch.object(active, "_frame_stream", side_effect=lambda *_args: iter(
                (float(index) / 25.0, np.zeros((8, 8, 3), dtype=np.uint8)) for index in range(60))), \
             patch.object(active, "_audio_samples", return_value=np.zeros(32000, dtype=np.float32)), \
             patch.object(active, "_mfcc", return_value=np.zeros((400, 13), dtype=np.float32)), \
             patch.object(active, "_face_crop", return_value=np.zeros((112, 112), dtype=np.uint8)), \
             patch.object(active, "_score_window", side_effect=fake_scores):
            eligible, rejected, _ = active._build_eligibility(
                source=None, source_info={"width": 1920, "height": 804},
                speech_ranges=[(0.0, 2.0)], tracks=tracks, bars=bars,
                scenes=[], events=[], cancel=None)
        self.assertEqual(eligible, [])
        self.assertTrue(any("source_black_bars" in row.get("rejection_reasons", []) for row in rejected))

    def test_light_asd_uses_full_canonical_speech_index_not_event_pool(self):
        speech_index = {
            "version": "stage6e1-canonical-speech-index-1", "status": "complete",
            "search_scope": "full_source", "source": {"duration": 7200},
            "metadata": {"source_sha256": "source",
                          "audio_track_id": "ordinal=0|stream=1|language=eng|title=Original|codec=aac|channels=2"},
            "intervals": [{"source_start": 10, "source_end": 20, "status": "speech_detected"},
                          {"source_start": 7000, "source_end": 7010, "status": "speech_detected"}],
            "words": [{"w": "early", "s": 11, "e": 12}, {"w": "late", "s": 7001, "e": 7002}],
        }
        seen = []

        def fake_detect(_source, ranges, _width, _height, cancel=None):
            seen.extend(ranges)
            return [], {"status": "NOT_DETECTED", "sample_count": 0, "black_edge_sample_count": 0}

        with patch.object(active, "_sha256", return_value="source"), \
             patch.object(active, "_detect_tracks", side_effect=fake_detect):
            result = active.analyze("source.mkv", {"duration": 7200, "width": 1920, "height": 1080,
                                                    "audio_streams": _synthetic_audio_streams()},
                                    scenes=[], events=[{"id": "only-discovery-event", "start": 0, "end": 1}],
                                    speech_index=speech_index)
        self.assertEqual(seen, [(10.65, 12.35), (7000.65, 7002.35)])
        self.assertEqual(result["analysis_scope"], "full_source_canonical_speech_index")
        self.assertFalse(result["event_pool_used_for_ranges"])
        self.assertEqual(result["speech_index_interval_count"], 2)

    def test_full_audio_canonical_index_is_source_wide_provenance(self):
        speech_index = {
            "version": "stage6e1-canonical-speech-index-1", "status": "complete",
            "search_scope": "full_audio", "source": {"duration": 7200},
            "metadata": {"source_sha256": "source"},
            "intervals": [{"source_start": 10, "source_end": 20, "status": "speech_detected"}],
            "words": [],
        }
        with patch.object(active, "_sha256", return_value="source"), \
             patch.object(active, "_detect_tracks", return_value=([], {"status": "NOT_DETECTED"})):
            speech_index["metadata"]["audio_track_id"] = (
                "ordinal=0|stream=1|language=eng|title=Original|codec=aac|channels=2")
            result = active.analyze("source.mkv", {"duration": 7200, "width": 1920, "height": 1080,
                                                    "audio_streams": _synthetic_audio_streams()},
                                    scenes=[], events=[], speech_index=speech_index)
        self.assertEqual(result["analysis_scope"], "full_source_canonical_speech_index")

    def test_full_source_ranges_decode_audio_per_interval_not_across_film_gap(self):
        tracks = [{"track_id": "face-track-1", "observations": [
            {"time": 0.0, "box": {"x": 0.4, "y": 0.2, "w": 0.1, "h": 0.2}},
            {"time": 1.0, "box": {"x": 0.4, "y": 0.2, "w": 0.1, "h": 0.2}},
            {"time": 7000.0, "box": {"x": 0.4, "y": 0.2, "w": 0.1, "h": 0.2}},
            {"time": 7001.0, "box": {"x": 0.4, "y": 0.2, "w": 0.1, "h": 0.2}},
        ]}]
        audio_calls = []

        def fake_audio(_source, start, end, audio_ordinal=0):
            audio_calls.append((start, end))
            return np.zeros(32000, dtype=np.float32)

        def fake_frames(_source, start, _end, _width, _height, _fps):
            for index in range(80):
                yield max(0.0, start) + index / 25.0, np.zeros((8, 8, 3), dtype=np.uint8)

        def fake_scores(_audio, _rows, _tracks, start, _source_start):
            return [{"face_track_id": "face-track-1", "score_logit": 1.0,
                     "frame_score_min": 0.5, "frame_score_max": 1.5,
                     "face_coverage": 1.0, "source_start": start, "source_end": start + 1.0}]

        with patch.object(active, "_frame_stream", side_effect=fake_frames), \
             patch.object(active, "_audio_samples", side_effect=fake_audio), \
             patch.object(active, "_mfcc", return_value=np.zeros((400, 13), dtype=np.float32)), \
             patch.object(active, "_face_crop", return_value=np.zeros((112, 112), dtype=np.uint8)), \
             patch.object(active, "_score_window", side_effect=fake_scores):
            active._build_eligibility(
                source=None, source_info={"width": 1920, "height": 1080},
                speech_ranges=[(0.0, 2.0), (7000.0, 7002.0)], tracks=tracks,
                bars={"status": "NOT_DETECTED"}, scenes=[], events=[], cancel=None)
        self.assertEqual(len(audio_calls), 2)
        self.assertTrue(all(end - start <= 2.5 for start, end in audio_calls), audio_calls)

    def test_eligible_interval_ends_at_last_observed_face(self):
        result = {"eligible_intervals": [{
            "source_start": 10.0, "source_end": 12.0, "available_duration": 2.0,
            "crop_trajectory": {"points": [
                {"time": 10.0, "center_x": 0.5}, {"time": 11.0, "center_x": 0.5},
            ]},
            "active_speaker_evidence": {"status": "CONFIRMED"},
        }], "rejected_intervals": []}
        bounded = active._bound_eligible_intervals_to_face_observations(result)
        self.assertEqual(bounded["eligible_intervals"][0]["source_end"], 11.0)
        self.assertEqual(bounded["eligible_seconds"], 1.0)
        self.assertTrue(bounded["eligibility_bound"] == "face_track_observation_span")

    def test_short_active_draft_is_allowed_only_when_explicit(self):
        base = {"requested_duration": 45, "total_duration": 10.5,
                "segments": [{"timeline_in": 0, "timeline_out": 10.5}],
                "active_speaker_vertical_required": True,
                "allow_short_active_draft": True}
        self.assertEqual(cinematic.validate_duration_contract(base, None), [])
        base["allow_short_active_draft"] = False
        self.assertIn("requested_duration_not_reached", cinematic.validate_duration_contract(base, None))


if __name__ == "__main__":
    unittest.main()
