"""Stage 6E.1 canonical source-time speech-index regressions."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from studio import cinematic, cinematic_stage6d, speech_index


def _word(text, start, end, **extra):
    return {"w": text, "s": start, "e": end, **extra}


def _hypothesis(window_id, start, end, words, **extra):
    result = {"window_id": window_id, "source_start": start, "source_end": end,
              "words": words, "status": "speech_detected"}
    result.update(extra)
    return result


class SpeechIndexTests(unittest.TestCase):
    def test_shifted_duplicate_word_is_one_canonical_word(self):
        result = speech_index.reconcile_intervals([
            _hypothesis("a", 0, 3, [_word("hello", 1.00, 1.30)]),
            _hypothesis("b", 0.4, 3.4, [_word("hello", 1.05, 1.35)]),
        ])
        self.assertEqual([row["w"] for row in result["words"]], ["hello"])
        self.assertEqual(result["intervals"][0]["word_count"], 1)

    def test_conflicting_variant_is_selected_not_concatenated(self):
        result = speech_index.reconcile_intervals([
            _hypothesis("a", 0, 3, [_word("colour", 1.00, 1.30)]),
            _hypothesis("b", 0.4, 3.4, [_word("caller", 1.04, 1.34)]),
        ])
        self.assertEqual(len(result["words"]), 1)
        self.assertEqual(result["conflict_count"], 1)
        self.assertEqual(result["intervals"][0]["status"], "conflicting_asr_hypotheses")

    def test_later_overlap_does_not_replace_established_source_spelling(self):
        result = speech_index.reconcile_intervals([
            _hypothesis("first", 0, 3, [_word("состоит", 1.00, 1.30)]),
            _hypothesis("second", 0.4, 3.4, [_word("состои", 1.04, 1.34)]),
        ])
        self.assertEqual(result["words"][0]["w"], "состоит")
        self.assertEqual(result["words"][0]["conflicting_alternatives"], ["состои"])

    def test_long_overlap_discards_boundary_fragments_but_keeps_new_words(self):
        result = speech_index.reconcile_intervals([
            _hypothesis("first", 0, 12, [_word("состав", 6.0, 6.5)]),
            _hypothesis("second", 6, 18, [_word("сост", 6.1, 6.3), _word("продолжение", 7.0, 7.6)]),
        ])
        self.assertEqual([row["w"] for row in result["words"]], ["состав", "продолжение"])

    def test_compound_tokenisation_does_not_duplicate_adjacent_prefix(self):
        result = speech_index.reconcile_intervals([
            _hypothesis("first", 0, 3, [_word("не", 1.0, 1.3)]),
            _hypothesis("second", 0.4, 3.4, [_word("неизученное", 1.02, 1.8)]),
        ])
        self.assertEqual([row["w"] for row in result["words"]], ["неизученное"])

    def test_overlap_replacement_does_not_drop_unmatched_following_word(self):
        result = speech_index.reconcile_intervals([
            _hypothesis("first", 0, 12, [_word("какие-то", 7.0, 7.4), _word("шансы.", 7.45, 8.0)]),
            _hypothesis("second", 6, 18, [_word("какие-шансы.", 7.0, 7.6), _word("Я", 8.05, 8.35)]),
        ])
        self.assertEqual([row["w"] for row in result["words"]], ["какие-то", "шансы.", "Я"])

    def test_real_sequential_repetition_is_preserved(self):
        result = speech_index.reconcile_intervals([
            _hypothesis("a", 0, 3, [_word("yes", 1.00, 1.20), _word("yes", 1.32, 1.54)]),
            _hypothesis("b", 0.4, 3.4, [_word("yes", 1.04, 1.24), _word("yes", 1.36, 1.58)]),
        ])
        self.assertEqual([row["w"] for row in result["words"]], ["yes", "yes"])

    def test_context_expansion_replaces_old_sequence(self):
        result = speech_index.reconcile_intervals([
            _hypothesis("short", 1, 3, [_word("we", 1.10, 1.25), _word("go", 1.30, 1.50)]),
            _hypothesis("long", 0, 4, [_word("we", 1.05, 1.25), _word("go", 1.30, 1.50),
                                       _word("home", 1.55, 1.85)]),
        ])
        self.assertEqual([row["w"] for row in result["words"]], ["we", "go", "home"])

    def test_utterance_can_cross_source_window_boundary(self):
        result = speech_index.reconcile_intervals([
            _hypothesis("left", 0, 1.6, [_word("cross", 1.20, 1.45)]),
            _hypothesis("right", 1.0, 2.6, [_word("line.", 1.46, 1.70)]),
        ])
        self.assertEqual([row["w"] for row in result["words"]], ["cross", "line."])

    def test_same_index_is_deterministic_and_source_only(self):
        hypotheses = [_hypothesis("a", 0, 2, [_word("one", 0.2, 0.4)]),
                      _hypothesis("b", 0.3, 2.3, [_word("one", 0.22, 0.42)])]
        first = speech_index.build_index({"cache_key": "k"}, "film.mkv", 10, hypotheses)
        second = speech_index.build_index({"cache_key": "k"}, "film.mkv", 10, copy.deepcopy(hypotheses))
        self.assertEqual(first, second)
        self.assertEqual(first["timestamp_space"], "source")
        self.assertEqual(first["timeline_mapping"], "not_present")
        self.assertNotIn("timeline_s", first["words"][0])

    def test_track_language_and_model_change_cache_key(self):
        base = speech_index.cache_metadata("a" * 64, {"audio_ordinal": 0, "index": 1, "language": "rus"}, "ru",
                                           {"id": "parakeet-v3"})
        other_track = speech_index.cache_metadata("a" * 64, {"audio_ordinal": 1, "index": 2, "language": "eng"}, "ru",
                                                  {"id": "parakeet-v3"})
        other_language = speech_index.cache_metadata("a" * 64, {"audio_ordinal": 0, "index": 1, "language": "rus"}, "en",
                                                     {"id": "parakeet-v2"})
        self.assertNotEqual(base["cache_key"], other_track["cache_key"])
        self.assertNotEqual(base["cache_key"], other_language["cache_key"])
        self.assertIn("source_sha256", base)
        self.assertIn("audio_track_id", base)
        self.assertIn("algorithm_version", base)

    def test_stale_legacy_cache_is_not_read(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.mkv"
            source.write_bytes(b"new source")
            (root / "caption-asr-cache.json").write_text(json.dumps({
                "_meta": {"source_size": 1, "source_mtime_ns": 1},
                "entries": {"ru:0:1.000:2.000": [_word("stale", 1.1, 1.3)]},
            }), encoding="utf-8")
            words = cinematic._read_existing_dialogue({"dir": str(root), "source_path": str(source)})
            self.assertEqual(words, [])

    def test_full_source_search_does_not_inherit_ai_candidate_limit(self):
        ranges, scope = speech_index.full_source_search_ranges(7200)
        self.assertEqual(scope, "full_audio")
        self.assertEqual(ranges, [(0, 7200)])
        windows = speech_index.window_ranges(ranges, 7200)
        self.assertGreater(len(windows), 16)
        self.assertEqual(windows[0][0], 0)
        self.assertEqual(windows[-1][1], 7200)
        self.assertTrue(all(b[0] <= a[1] for a, b in zip(windows, windows[1:])))

    def test_only_complete_source_vad_can_narrow_search(self):
        vad = {"status": "complete", "source_start": 0, "source_end": 7200,
               "checked_seconds": 7200,
               "segments": [{"start": 10, "end": 20}, {"start": 7000, "end": 7010}]}
        ranges, scope = speech_index.full_source_search_ranges(
            7200, vad, [_word("missed", 4000, 4001)])
        self.assertEqual(scope, "full_source_vad")
        self.assertEqual(ranges, [(9.65, 20.35), (3999.65, 4001.35), (6999.65, 7010.35)])
        for partial in ({**vad, "checked_seconds": 30}, {**vad, "status": "cancelled"},
                        {**vad, "segments": []}, {**vad, "source_start": 100}):
            self.assertEqual(speech_index.full_source_search_ranges(7200, partial),
                             ([(0, 7200)], "full_audio"))

        near_complete = {**vad, "source_end": 7198.0, "checked_seconds": 7198.0}
        ranges, scope = speech_index.full_source_search_ranges(7200, near_complete)
        self.assertEqual(scope, "full_source_vad")
        self.assertEqual(ranges, [(9.65, 20.35), (6999.65, 7010.35), (7197.65, 7200.0)])

    def test_source_search_coverage_counts_unique_seconds_and_missing_windows(self):
        ranges = [(0, 24), (16, 40)]
        first = _hypothesis("asr:0.000:24.000", 0, 24, [], status="unverified")
        second = _hypothesis("asr:16.000:40.000", 16, 40, [_word("late", 30, 31)])
        partial = speech_index.search_coverage(ranges, {"hypotheses": [first]}, 40)
        self.assertEqual(partial["requested_seconds"], 40)
        self.assertEqual(partial["completed_seconds"], 24)
        self.assertFalse(partial["complete"])
        complete = speech_index.search_coverage(ranges, {"hypotheses": [first, second]}, 40)
        self.assertEqual(complete["completed_seconds"], 40)
        self.assertTrue(complete["complete"])

    def test_active_speaker_resolves_only_index_marked_source_wide(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            metadata = {"source_sha256": "source", "audio_track_id": "track", "language": "ru",
                        "model": {"model_id": "test-model"},
                        "algorithm_version": speech_index.ALGORITHM_VERSION,
                        "word_normalisation_version": speech_index.WORD_NORMALISATION_VERSION,
                        "cache_key": "test-cache"}
            bounded = speech_index.build_index(metadata, "film.mkv", 7200,
                                               [_hypothesis("bounded", 0, 24, [_word("early", 1, 2)])])
            full = speech_index.build_index(metadata, "film.mkv", 7200,
                                            [_hypothesis("full", 0, 7200, [_word("late", 7001, 7002)])])
            speech_index.atomic_write(root / "speech-index-stage6e1-000000000000000000000000.json", bounded)
            full["search_scope"] = "full_source"
            full["build"] = {"status": "complete", "completed_windows": 1, "total_windows": 1, "failures": []}
            speech_index.atomic_write(root / "speech-index-stage6e1-ffffffffffffffffffffffff.json", full)
            (root / "dialogue-search.json").write_text(json.dumps({
                "version": "cinematic-dialogue-search-2", "status": "complete", "search_scope": "full_source",
                "metadata": metadata,
            }), encoding="utf-8")
            data, path = cinematic._active_speaker_index_input({"_active_speaker_source_root": str(root)})
            self.assertEqual(path.name, "speech-index-stage6e1-ffffffffffffffffffffffff.json")
            self.assertEqual(data["search_scope"], "full_source")

    def test_full_source_vad_proof_uses_complete_vad_coverage_not_speech_hypothesis_union(self):
        metadata = {"source_sha256": "source", "audio_track_id": "track", "language": "ru",
                    "model": {"model_id": "test-model"},
                    "algorithm_version": speech_index.ALGORITHM_VERSION,
                    "word_normalisation_version": speech_index.WORD_NORMALISATION_VERSION,
                    "cache_key": "test-cache"}
        index = speech_index.build_index(
            metadata, "film.mkv", 1000.0,
            [_hypothesis("speech", 100.0, 110.0, [_word("word", 101, 102)])])
        index["search_scope"] = "full_source_vad"
        index["build"] = {"status": "complete", "completed_windows": 1,
                           "total_windows": 1, "failures": []}
        report = {"status": "complete", "search_scope": "full_source_vad",
                  "metadata": metadata, "source_duration_seconds": 1000.0,
                  "vad_checked_seconds": 999.0,
                  "coverage": {"requested_windows": 1, "completed_windows": 1,
                               "complete": True}}
        self.assertIsNone(speech_index.full_source_index_proof(index, expected_metadata=metadata))
        proof = speech_index.full_source_index_proof(
            index, expected_metadata=metadata, coverage_report=report)
        self.assertIsNotNone(proof)
        self.assertEqual(proof["coverage_proof"], "full_source_vad_report")
        self.assertEqual(proof["covered_seconds"], 1000.0)

    def test_no_asr_words_remain_unverified_and_no_boundary_is_invented(self):
        index = speech_index.build_index({"cache_key": "k"}, "film.mkv", 5,
                                         [_hypothesis("silent", 0, 5, [], status="unverified")])
        self.assertEqual(index["intervals"][0]["status"], "unverified")
        units = cinematic_stage6d.build_dialogue_units([_word("Finished.", 1, 1.3)], [])
        self.assertFalse(units[0]["complete"])
        self.assertEqual(units[0]["boundary_proof"], "unproven_context_boundary")


if __name__ == "__main__":
    unittest.main()
