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
    def test_partial_semantic_cache_is_not_full_source_evidence(self):
        partial = {
            "version": stage6d.SEMANTIC_VERSION,
            "blocks": [{"id": "block-1"}],
            "source_sha256": "a" * 64,
        }
        self.assertFalse(cinematic._full_source_semantic_cache_is_valid(partial, "a" * 64))
        malformed = {**partial, "semantic_scope": cinematic.FULL_SOURCE_SEMANTIC_SCOPE,
                     "semantic_provenance": {"source_sha256": "a" * 64},
                     "speech_index_reference": {"full_source_search": True},
                     "event_count": "not-a-number", "scene_count": 1,
                     "complete_unit_count": 1}
        self.assertFalse(cinematic._full_source_semantic_cache_is_valid(malformed, "a" * 64))

        full = {
            "version": f"{stage6d.SEMANTIC_VERSION}-source-cache-1",
            "semantic_scope": cinematic.FULL_SOURCE_SEMANTIC_SCOPE,
            "source_sha256": "a" * 64,
            "scene_count": 2,
            "event_count": 2,
            "complete_unit_count": 1,
            "blocks": [{"id": "block-1"}],
            "semantic_provenance": {"source_sha256": "a" * 64},
            "speech_index_reference": {
                "full_source_search": True,
                "metadata": {"source_sha256": "a" * 64},
            },
        }
        self.assertTrue(cinematic._full_source_semantic_cache_is_valid(full, "a" * 64))

    def test_semantic_provenance_changes_when_asr_or_vad_changes(self):
        base = stage6e.semantic_provenance(
            source_sha256="a" * 64,
            asr_reference={"version": "asr-1", "metadata": {"cache_key": "asr-key"},
                           "word_count": 2, "word_fingerprint": "words-1"},
            vad_reference={"version": "vad-1", "metadata": {"cache_key": "vad-key"},
                           "map_sha256": "map-1", "status": "complete"},
            scenes=[{"id": "s1", "start": 0, "end": 1}], events=[])
        changed_asr = dict(base["asr"])
        changed_asr["cache_key"] = "asr-key-2"
        changed = dict(base)
        changed["asr"] = changed_asr
        changed["input_fingerprint"] = stage6e.fingerprint({key: value for key, value in changed.items()
                                                              if key != "input_fingerprint"})
        self.assertFalse(stage6e.provenance_matches(base, changed))

        changed_vad = dict(base)
        changed_vad["vad"] = {**base["vad"], "canonical_index_key": "different-asr-key"}
        changed_vad["input_fingerprint"] = stage6e.fingerprint({key: value for key, value in changed_vad.items()
                                                                  if key != "input_fingerprint"})
        self.assertFalse(stage6e.provenance_matches(base, changed_vad))

    def test_stale_semantic_blocks_are_rebuilt_from_current_words(self):
        scenes = [{"id": "s1", "start": 0, "end": 2, "visual_group_id": "g1"}]
        events = [{"id": "e1", "start": 0, "end": 2, "shot_ids": ["s1"]}]
        words = [{"w": "Current.", "s": 0.2, "e": 0.7, "context_end_proven": True}]
        current = stage6e.semantic_provenance(
            source_sha256="b" * 64,
            asr_reference={"version": "asr-2", "metadata": {"cache_key": "current"},
                           "word_count": 1, "word_fingerprint": stage6e.fingerprint(words)},
            vad_reference={"version": "vad-1", "metadata": {"cache_key": "vad-current"},
                           "map_sha256": "map-current", "status": "complete"},
            scenes=scenes, events=events)
        stale = {
            "semantic_blocks": [{"id": "block-0001", "source_event_id": "e1",
                                 "source_intervals": [{"source_id": "s1", "start": 0, "end": 2}],
                                 "dialogue_units": [{"id": "dialogue-old", "text": "Old."}]}],
            "semantic_provenance": {**current, "input_fingerprint": "old-fingerprint"},
        }
        rebuilt = cinematic._semantic_blocks(stale, events, scenes, words, current)
        self.assertEqual(rebuilt[0]["dialogue_units"][0]["text"], "Current.")
        self.assertNotEqual(rebuilt[0]["dialogue_units"][0]["id"], "dialogue-old")

    def test_partial_crop_evidence_keeps_parent_unconfirmed(self):
        scenes = [{"id": "s1", "start": 0, "end": 4, "visual_group_id": "g1"}]
        events = [{"id": "e1", "start": 0, "end": 4, "shot_ids": ["s1"],
                   "dominant_visual_group": "g1", "action_or_emotion": "decision"}]
        words = [{"w": "Choose.", "s": 0.2, "e": 0.7, "context_end_proven": True}]
        approved = [{"id": "s1::sub-1.000-2.000", "source_in": 1.0, "source_out": 2.0,
                     "identity_evidence": {"status": "confirmed"},
                     "crop_evidence": {"status": "confirmed"}}]
        candidate = stage6e.narrative_first_candidates(words, scenes, events,
                                                        approved_intervals=approved)["candidates"][0]
        self.assertEqual(candidate["visual_candidates"][0]["source_id"], "s1::sub-1.000-2.000")
        self.assertEqual(candidate["visual_candidates"][0]["source_in"], 1.0)
        self.assertEqual(candidate["visual_candidates"][0]["vertical_crop_status"], "confirmed")
        self.assertTrue(candidate["strict_vertical_crop_evidence"]["exact_interval_only"])

    def test_conflict_does_not_remove_complete_utterance_candidate(self):
        scenes = [{"id": "s1", "start": 0, "end": 2, "visual_group_id": "g1"}]
        events = [{"id": "e1", "start": 0, "end": 2, "shot_ids": ["s1"],
                   "dominant_visual_group": "g1"}]
        words = [{"w": "Done.", "s": 0.2, "e": 0.7, "context_end_proven": True}]
        activity = {"intervals": [{"start": 0, "end": 1, "state": speech_activity.SPEECH_ACTIVE,
                                    "conflicts": [{"type": "asr_positive_vad_negative"}]}]}
        report = stage6e.speech_activity_candidate_pool(words, scenes, events, activity)
        self.assertEqual(report["complete_utterance_count"], 1)
        self.assertEqual(report["candidates"][0]["text"], "Done.")
        self.assertEqual(report["candidate_pool"]["counts"]["conflicting_intervals"], 1)

    def test_local_director_sequence_is_passed_to_solver(self):
        scenes = [{"id": "s1", "start": 0, "end": 2, "visual_group_id": "g1",
                   "target_subject_evidence": {"status": "confirmed"}}]
        events = [{"id": "e1", "start": 0, "end": 2, "shot_ids": ["s1"],
                   "dominant_visual_group": "g1", "action_or_emotion": "decision"}]
        words = [{"w": "Choose.", "s": 0.2, "e": 0.7, "context_end_proven": True}]
        approved = [{"id": "s1", "source_in": 0, "source_out": 2,
                     "identity_evidence": {"status": "confirmed"},
                     "crop_evidence": {"status": "confirmed"}}]
        report = stage6e.narrative_first_candidates(words, scenes, events,
                                                    approved_intervals=approved)
        blocks = stage6d.build_semantic_blocks(events, scenes, words)
        director = stage6e.narrative_director_v4(report["candidates"], blocks,
                                                 target_character="Guy", target_duration=2)
        self.assertEqual(director["director_version"], stage6e.DIRECTOR_VERSION)
        variants = stage6d.block_capacity_variants(blocks, scenes, approved)
        solved = stage6d.solve_semantic_timeline(variants, director["director_sequence"], target_frames=60)
        self.assertIn(solved["status"], {"PASS", "FEASIBLE"})
        self.assertEqual(solved["selected_block_ids"], director["director_sequence"]["block_ids"])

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
