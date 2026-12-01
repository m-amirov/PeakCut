"""Stage 6E speech-state and narrative-first regressions."""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from studio import cinematic
from studio import cinematic_stage6d as stage6d
from studio import cinematic_stage6e as stage6e
from studio import speech_activity


class SpeechActivityTests(unittest.TestCase):
    def test_speech_specific_mode_is_opt_in(self):
        self.assertEqual(cinematic.normalize_options({})["speech_activity_mode"], "legacy_energy")
        self.assertEqual(cinematic.normalize_options({"speech_activity_mode": "speech_specific"})[
                         "speech_activity_mode"], "speech_specific")

    def test_music_without_speech_is_non_speech_audio(self):
        result = speech_activity.classify_interval(
            0, 3, energy_windows=[{"start": 0, "end": 3}],
            non_speech_windows=[{"start": 0, "end": 3, "kind": "music"}])
        self.assertEqual(result["state"], speech_activity.NON_SPEECH_AUDIO)
        self.assertEqual(result["audio_policy"], "preserve_original")

    def test_transport_noise_without_speech_is_non_speech_audio(self):
        result = speech_activity.classify_interval(
            0, 2, energy_windows=[{"start": 0, "end": 2}],
            non_speech_windows=[{"start": 0, "end": 2, "kind": "transport"}])
        self.assertEqual(result["state"], speech_activity.NON_SPEECH_AUDIO)

    def test_loud_sound_effect_without_speech_is_non_speech_audio(self):
        result = speech_activity.classify_interval(
            1, 2, energy_windows=[{"start": 1, "end": 2}],
            non_speech_windows=[{"start": 1, "end": 2, "kind": "sound_effect"}])
        self.assertEqual(result["state"], speech_activity.NON_SPEECH_AUDIO)

    def test_quiet_speech_over_music_stays_speech_active(self):
        result = speech_activity.classify_interval(
            0, 2, energy_windows=[{"start": 0, "end": 2}],
            speech_windows=[{"start": 0.4, "end": 0.8}],
            non_speech_windows=[{"start": 0, "end": 2, "kind": "music"}])
        self.assertEqual(result["state"], speech_activity.SPEECH_ACTIVE)
        self.assertEqual(result["reason"], "speech_specific_vad")

    def test_asr_error_with_positive_speech_vad_is_not_silence(self):
        result = speech_activity.classify_interval(
            0, 1, energy_windows=[{"start": 0, "end": 1}],
            speech_windows=[{"start": 0.1, "end": 0.9}], asr_words=[])
        self.assertEqual(result["state"], speech_activity.SPEECH_ACTIVE)

    def test_active_without_asr_or_speech_vad_is_uncertain(self):
        result = speech_activity.classify_interval(
            0, 1, energy_windows=[{"start": 0, "end": 1}], asr_words=[])
        self.assertEqual(result["state"], speech_activity.UNCERTAIN)
        self.assertNotEqual(result["state"], speech_activity.NON_SPEECH_AUDIO)

    def test_silence_is_distinct_from_uncertain(self):
        result = speech_activity.classify_interval(0, 1, energy_windows=[])
        self.assertEqual(result["state"], speech_activity.SILENCE)

    def test_experimental_cinematic_gate_keeps_uncertain_out_of_safe_visuals(self):
        source_info = {"audio_streams": [{"audio_ordinal": 0, "language": "ru"}]}
        options = {"speech_activity_mode": "speech_specific", "audio_track_index": 0,
                   "audio_language": "ru"}
        with patch.object(cinematic, "_audio_samples", return_value=__import__("numpy").ones(8000)), \
             patch.object(cinematic, "_energy_vad_windows", return_value=[{"start": 0, "end": 1}]):
            safe, evidence = cinematic._safe_visual_intervals_from_vad(
                Path("source.mkv"), source_info, 0, 1, options)
        self.assertEqual(safe, [])
        self.assertEqual(evidence["activity_states"][0]["state"], speech_activity.UNCERTAIN)

        options["_non_speech_audio_windows"] = [{"start": 0, "end": 1, "kind": "music"}]
        with patch.object(cinematic, "_audio_samples", return_value=__import__("numpy").ones(8000)), \
             patch.object(cinematic, "_energy_vad_windows", return_value=[{"start": 0, "end": 1}]):
            safe, evidence = cinematic._safe_visual_intervals_from_vad(
                Path("source.mkv"), source_info, 0, 1, options)
        self.assertEqual(safe, [(0.0, 1.0)])
        self.assertEqual(evidence["activity_states"][0]["state"], speech_activity.NON_SPEECH_AUDIO)

    def test_original_audio_is_preserved_for_visual_non_speech_interval(self):
        states = speech_activity.classify_interval_states(
            0, 2, energy_windows=[{"start": 0, "end": 2}],
            non_speech_windows=[{"start": 0, "end": 2, "kind": "ambient"}])
        self.assertEqual(speech_activity.safe_visual_intervals(states), [(0.0, 2.0)])
        self.assertTrue(all(row["audio_policy"] == "preserve_original" for row in states))


class NarrativeFirstTests(unittest.TestCase):
    def test_finished_utterance_crosses_source_frames(self):
        scenes = [
            {"id": "s1", "start": 0, "end": 1, "visual_group_id": "g1"},
            {"id": "s2", "start": 1, "end": 2, "visual_group_id": "g1"},
        ]
        events = [{"id": "e1", "start": 0, "end": 2, "shot_ids": ["s1", "s2"],
                   "dominant_visual_group": "g1"}]
        words = [
            {"w": "I", "s": 0.2, "e": 0.35}, {"w": "can", "s": 0.4, "e": 0.55},
            {"w": "do", "s": 0.8, "e": 0.92}, {"w": "this", "s": 1.08, "e": 1.24},
            {"w": "now.", "s": 1.3, "e": 1.6, "context_end_proven": True},
        ]
        report = stage6e.narrative_first_candidates(words, scenes, events)
        self.assertEqual(report["complete_utterance_count"], 1)
        candidate = report["candidates"][0]
        self.assertEqual(candidate["source_shot_ids"], ["s1", "s2"])
        self.assertEqual(candidate["source_timestamps"], {"start": 0.2, "end": 1.6})

    def test_unrelated_same_character_conversations_are_not_joined(self):
        scenes = [
            {"id": "s1", "start": 0, "end": 1, "visual_group_id": "g1"},
            {"id": "s2", "start": 5, "end": 6, "visual_group_id": "g2"},
        ]
        events = [
            {"id": "e1", "start": 0, "end": 1, "shot_ids": ["s1"], "dominant_visual_group": "g1"},
            {"id": "e2", "start": 5, "end": 6, "shot_ids": ["s2"], "dominant_visual_group": "g2"},
        ]
        words = [
            {"w": "First.", "s": 0.1, "e": 0.3},
            {"w": "Second.", "s": 5.1, "e": 5.3, "context_end_proven": True},
        ]
        report = stage6e.narrative_first_candidates(words, scenes, events)
        self.assertEqual(len(report["possible_sequences"]), 2)
        self.assertTrue(all(row["theme_fit_status"] == "not_confirmed" for row in report["candidates"]))

    def test_neural_activity_pool_separates_speech_visual_conflict_and_unconfirmed(self):
        scenes = [{"id": "s1", "start": 0, "end": 2, "visual_group_id": "g1"},
                  {"id": "s2", "start": 3, "end": 4, "visual_group_id": "g2"}]
        events = [{"id": "e1", "start": 0, "end": 2, "shot_ids": ["s1"], "dominant_visual_group": "g1"},
                  {"id": "e2", "start": 3, "end": 4, "shot_ids": ["s2"], "dominant_visual_group": "g2"}]
        words = [{"w": "Done.", "s": 0.2, "e": 0.7, "context_end_proven": True}]
        activity_map = {"intervals": [
            {"start": 0.0, "end": 1.0, "state": speech_activity.SPEECH_ACTIVE, "conflicts": [],
             "boundary_confidence": {"overall": "high"}},
            {"start": 3.0, "end": 3.8, "state": speech_activity.NON_SPEECH_AUDIO, "conflicts": [],
             "boundary_confidence": {"overall": "high"}},
            {"start": 3.8, "end": 4.0, "state": speech_activity.NOT_CHECKED, "conflicts": [],
             "boundary_confidence": {"overall": "not_checked"}},
        ]}
        report = stage6e.speech_activity_candidate_pool(words, scenes, events, activity_map)
        counts = report["candidate_pool"]["counts"]
        self.assertEqual(counts["completed_speech_candidates"], 1)
        self.assertGreaterEqual(counts["visual_intervals_without_detected_speech"], 1)
        self.assertGreaterEqual(counts["unconfirmed_intervals"], 1)
        self.assertTrue(all(row["original_audio_policy"] == "preserve_original"
                            for row in report["candidate_pool"]["visual_intervals_without_detected_speech"]))

    def test_non_speech_activity_does_not_become_speech_capacity(self):
        block = {"id": "block-visual", "source_event_id": "event-visual",
                 "source_intervals": [{"source_id": "s1", "start": 0, "end": 2}],
                 "dialogue_units": [], "required_dialogue_unit_ids": [],
                 "allowed_edit_boundaries": [0, 2]}
        approved = [{"id": "s1", "start": 0, "end": 2,
                     "identity_evidence": {"status": "confirmed"},
                     "crop_evidence": {"status": "confirmed"},
                     "dialogue_boundary_evidence": {
                         "status": "MEASURED", "active_intervals": [{"start": 0, "end": 2}],
                         "activity_states": [{"start": 0, "end": 2,
                                               "state": speech_activity.NON_SPEECH_AUDIO}],
                     }}]
        result = stage6d.block_capacity_variants(
            [block], [{"id": "s1", "start": 0, "end": 2}], approved)[0]
        self.assertTrue(any(row["eligible"] and row["variant_kind"] == "visual_interlude"
                            for row in result["variants"]))

    def test_uncertain_activity_is_not_silent_visual_capacity(self):
        block = {"id": "block-uncertain", "source_event_id": "event-uncertain",
                 "source_intervals": [{"source_id": "s1", "start": 0, "end": 2}],
                 "dialogue_units": [], "required_dialogue_unit_ids": [],
                 "allowed_edit_boundaries": [0, 2]}
        approved = [{"id": "s1", "start": 0, "end": 2,
                     "identity_evidence": {"status": "confirmed"},
                     "crop_evidence": {"status": "confirmed"},
                     "dialogue_boundary_evidence": {
                         "status": "MEASURED", "active_intervals": [{"start": 0, "end": 2}],
                         "activity_states": [{"start": 0, "end": 2,
                                               "state": speech_activity.UNCERTAIN}],
                     }}]
        result = stage6d.block_capacity_variants(
            [block], [{"id": "s1", "start": 0, "end": 2}], approved)[0]
        self.assertFalse(any(row["eligible"] for row in result["variants"]))


if __name__ == "__main__":
    unittest.main()
