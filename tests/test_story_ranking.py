import unittest

from studio import story_ranking


def arc(name, ids):
    return [], {"name": name, "event_ids": ids}


class StoryRankingTests(unittest.TestCase):
    def test_missing_is_unknown_not_zero_and_duplicate_ids_do_not_count(self):
        rows = story_ranking.rank_arcs([arc("partial", ["a", "a", "b"]), arc("unknown", ["c"])],
                                       {"a": {"score": 92}})
        report = rows[0][1]
        self.assertEqual(report["ai_conversation_score"], 92)
        self.assertEqual(report["ai_scored_event_count"], 1)
        self.assertEqual(report["ai_score_coverage"], 0.5)
        self.assertIsNone(rows[1][1]["ai_conversation_score"])

    def test_zero_is_valid_and_unscored_preserves_local_order(self):
        rows = story_ranking.rank_arcs([arc("first", ["a"]), arc("second", ["b"]), arc("zero", ["c"])],
                                       {"c": {"score": 0}})
        self.assertEqual([row[1]["name"] for row in rows], ["zero", "first", "second"])

    def test_fully_scored_arc_precedes_high_mean_partial_arc(self):
        rows = story_ranking.rank_arcs(
            [arc("full", ["a", "b"]), arc("partial", ["c", "d"])],
            {"a": {"score": 60}, "b": {"score": 60}, "c": {"score": 99}},
        )
        self.assertEqual(rows[0][1]["name"], "full")
        self.assertEqual(rows[0][1]["ai_score_coverage"], 1.0)
        self.assertEqual(rows[1][1]["ai_score_coverage"], 0.5)

    def test_rank_before_diversity_and_coverage_tie_break(self):
        rows = story_ranking.rank_arcs(
            [arc("weak", ["a"]), arc("strong", ["b", "c"]), arc("partial", ["d", "e"])],
            {"a": {"score": 60}, "b": {"score": 90}, "c": {"score": 90}, "d": {"score": 90}},
        )
        self.assertEqual([row[1]["name"] for row in rows], ["strong", "weak", "partial"])
    def test_rank_before_diversity_and_coverage_tie_break(self):
        rows = story_ranking.rank_arcs(
            [arc("weak", ["a"]), arc("strong", ["b", "c"]), arc("partial", ["d", "e"])],
            {"a": {"score": 60}, "b": {"score": 90}, "c": {"score": 90}, "d": {"score": 90}},
        )
        self.assertEqual([row[1]["name"] for row in rows], ["strong", "weak", "partial"])

    def test_director_exact_scope_not_raw_overlap(self):
        rows = story_ranking.rank_arcs([arc("broader", ["a", "b", "c"]), arc("exact", ["a", "b"])],
                                       {"c": {"score": 100}}, director_event_ids=["a", "b"])
        self.assertEqual(rows[0][1]["name"], "exact")
        self.assertTrue(rows[0][1]["ai_director_scope_exact_match"])

    def test_invalid_scores_are_not_evidence(self):
        rows = story_ranking.rank_arcs([arc("invalid", ["a", "b", "c"])],
                                       {"a": {"score": True}, "b": {"score": float("nan")}, "c": {"score": 101}})
        self.assertIsNone(rows[0][1]["ai_conversation_score"])

    def test_batch_does_not_skip_remaining_best(self):
        self.assertEqual(story_ranking.batch_ordinal({
            "batch_index": 2,
            "batch_excluded_source_intervals": [{"start": 10, "end": 20}],
        }), 0)
        self.assertEqual(story_ranking.batch_ordinal({"batch_index": 2}), 2)
        self.assertEqual(story_ranking.batch_ordinal({
            "batch_index": 2,
            "batch_excluded_source_intervals": [{"start": 20, "end": 10}],
        }), 2)

    def test_canonical_overlap_not_event_envelope(self):
        self.assertFalse(story_ranking.overlaps_consumed(40, 70, [(0, 40)]))
        self.assertTrue(story_ranking.overlaps_consumed(39, 70, [(0, 40)]))
        self.assertTrue(story_ranking.overlaps_consumed(10, 70, [(30, 40)]))


if __name__ == "__main__":
    unittest.main()
