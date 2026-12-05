"""Regression coverage for the strict Cinematic Story active-speaker contract."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from studio import cinematic, cinematic_active_speaker as active


def _track(track_id: str, center_x: float) -> dict:
    return {"track_id": track_id, "observations": [
        {"time": round(index / 25, 3), "box": {"x": center_x - 0.08, "y": 0.25,
                                                   "w": 0.16, "h": 0.30}, "confidence": 0.9}
        for index in range(80)
    ]}


class ActiveSpeakerContractTests(unittest.TestCase):
    def test_story_is_strict_but_other_edit_modes_keep_their_contract(self):
        self.assertTrue(cinematic._is_active_speaker_vertical_story(
            {"edit_mode": "cinematic_story", "_active_speaker_vertical_enforced": True}))
        self.assertFalse(cinematic._is_active_speaker_vertical_story({"edit_mode": "action_edit"}))
        self.assertFalse(cinematic._is_active_speaker_vertical_story({"edit_mode": "character_edit"}))

    def test_short_crop_split_reuses_only_same_confirmed_track(self):
        row = {"crop_trajectory": {"points": [
            {"time": 10.1, "box": {"x": 0.4, "y": 0.2, "w": 0.1, "h": 0.2}},
            {"time": 10.3, "box": {"x": 0.41, "y": 0.2, "w": 0.1, "h": 0.2}},
        ]}}
        points = active.crop_points_for_interval(row, 10.0, 10.04)
        self.assertEqual(len(points), 2)
        self.assertEqual(points[0]["time"], 10.1)
        self.assertEqual(points[1]["time"], 10.3)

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
