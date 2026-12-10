import unittest
from studio import viral_scene_intelligence as v, story_ranking, signature_captions_v21 as sig


def cues(parts):
    return {"cues": [word for word in parts[0].split() if word in
                      {"question", "expectation", "turn", "reveal", "reaction", "dilemma"}]}


def unit(i, s, e, text, complete=True):
    return {"id": str(i), "start": s, "end": e, "text": text, "complete": complete}


def report(rows, end=40):
    return v.assess_window(rows, v.index_units([{"dialogue_units": rows}], cues), 0, end)


class ViralSceneTests(unittest.TestCase):
    def test_early_hook_and_late_payoff_beats_middle_fragment(self):
        strong = [unit(1, 0, 2, "question"), unit(2, 12, 14, "neutral"), unit(3, 35, 39, "reveal")]
        weak = [unit(1, 4, 6, "and neutral"), unit(2, 16, 20, "reveal"), unit(3, 35, 39, "question ?")]
        self.assertGreater(report(strong)["score"], report(weak)["score"])
        self.assertEqual(report(strong)["hook_offset_seconds"], 0)
        self.assertEqual(report(strong)["payoff_unit_id"], "3")
        self.assertIsNone(report(weak)["payoff_unit_id"])

    def test_same_unit_and_laughter_do_not_prove_comedy(self):
        rows = [unit(1, 0, 2, "turn reaction"), unit(2, 20, 22, "haha"), unit(3, 35, 39, "neutral")]
        self.assertIsNone(report(rows)["payoff_unit_id"])
        self.assertEqual(report(rows)["comedy_status"], "NOT_VERIFIED")

    def test_missing_and_incomplete_asr_are_unknown(self):
        rows = [unit(1, 0, 2, "question"), unit(2, 12, 14, "<unk>"), unit(3, 35, 39, "reveal", False)]
        self.assertIsNone(report(rows)["score"])
        self.assertEqual(v.ranking_delta(report(rows)), 0)

    def test_duplicate_units_and_outside_window(self):
        rows = [unit(1, 0, 2, "question"), unit(2, 12, 14, "neutral"), unit(3, 41, 43, "reveal")]
        self.assertIsNone(report(rows + [rows[0]])["score"])

    def test_delta_bounded_and_invalid_neutral(self):
        self.assertEqual(v.ranking_delta({"version": v.VERSION, "score": 100}, scale=8), 8)
        self.assertEqual(v.ranking_delta({"version": v.VERSION, "score": 0}, scale=8), -8)
        for bad in (float("nan"), True, 101, None):
            self.assertEqual(v.ranking_delta({"version": v.VERSION, "score": bad}), 0)

    def test_output_scope(self):
        phrases = [{**unit(i, a, b, text), "source_s": a + 100, "source_e": b + 100, "source_segment": "scene"}
                   for i, a, b, text in [(1, 0, 2, "question"), (2, 12, 14, "neutral"), (3, 35, 39, "reveal")]]
        plan = {"total_duration": 40, "segments": [{"source_in": 100, "source_out": 140}],
                "retained_dialogue_timeline": {"phrases": phrases}}
        self.assertEqual(v.output_report(plan, cues)["clock"], "output")
        self.assertIsNotNone(v.output_report(plan, cues)["score"])
        plan["segments"][0]["source_out"] = 120
        self.assertIsNone(v.output_report(plan, cues)["score"])

    def test_batch_unknown_last(self):
        rows = v.rank_batch([{"job_id": "a", "score": None}, {"job_id": "b", "score": 20}, {"job_id": "c", "score": 75}])
        self.assertEqual([x["job_id"] for x in rows], ["c", "b", "a"])

    def test_caption_center_prefers_clear_band(self):
        self.assertEqual(v.caption_center([]), 1094)
        self.assertEqual(v.caption_center([{"x": .3, "y": .1, "w": .2, "h": .2}]), 1094)
        self.assertNotEqual(v.caption_center([{"x": .3, "y": .49, "w": .2, "h": .14}]), 1094)
        self.assertEqual(v.caption_center([{"x": .0, "y": .49, "w": .05, "h": .14}]), 1094)


    def test_ai_score_preserved_and_bounded_editorial_rank(self):
        strong = ([], {"event_ids": ["a"], "viral_scene_intelligence": {"version": v.VERSION, "score": 75}})
        weak = ([], {"event_ids": ["b"], "viral_scene_intelligence": {"version": v.VERSION, "score": 25}})
        scores = {"a": {"score": 80}, "b": {"score": 83}}
        rows = story_ranking.rank_arcs([weak, strong], scores)
        self.assertEqual(rows[0][1]["event_ids"], ["a"])
        self.assertEqual(rows[0][1]["ai_conversation_score"], 80)
        self.assertEqual(rows[0][1]["ai_editorial_rank_score"], 88)
        scoped = story_ranking.rank_arcs([weak, strong], scores, director_event_ids=["b"])
        self.assertEqual(scoped[0][1]["event_ids"], ["b"])
        unknown = story_ranking.rank_arcs([weak, strong], {})
        self.assertEqual(unknown[0][1]["event_ids"], ["b"])
        self.assertIsNone(unknown[0][1]["ai_editorial_rank_score"])

    def test_partial_ai_coverage_cannot_beat_fully_scored_arc(self):
        strong = ([], {"event_ids": ["a", "b"], "viral_scene_intelligence": {"version": v.VERSION, "score": 100}})
        weak = ([], {"event_ids": ["c"], "viral_scene_intelligence": {"version": v.VERSION, "score": 0}})
        rows = story_ranking.rank_arcs([strong, weak], {"a": {"score": 98}, "c": {"score": 60}})
        self.assertEqual(rows[0][1]["event_ids"], ["c"])
        self.assertEqual(rows[1][1]["ai_score_coverage"], .5)

    def test_signature_anchor_changes_only_group_position(self):
        words = [{"w": "да", "s": .1, "e": .4}, {"w": "нет", "s": .45, "e": .7},
                 {"w": "ответ", "s": 1.5, "e": 1.8}]
        measure = lambda text, size: len(text) * size * .62
        default = sig.build_ass(words, 2, measure)
        moved = sig.build_ass(words, 2, measure, positions={0: 820})
        self.assertEqual(sig.group_windows(words, 2), [{"index": 0, "start": .1, "end": .86},
                                                      {"index": 1, "start": 1.5, "end": 1.96}])
        self.assertEqual(default.replace("1106.0", "832.0", 4).replace("1094.0", "820.0", 4), moved)
        self.assertEqual(default, sig.build_ass(words, 2, measure, positions={0: -1}))

    def test_output_insufficient_source_coverage_remains_unknown(self):
        phrases = [{**unit(i, a, b, text), "source_s": a + 100, "source_e": b + 100, "source_segment": "scene"}
                   for i, a, b, text in [(1, 0, 2, "question"), (2, 4, 6, "neutral"), (3, 10, 12, "reveal"),
                                        (4, 20, 21, "question"), (5, 23, 24, "neutral"), (6, 32, 34, "reveal")]]
        plan = {"total_duration": 40, "segments": [{"source_in": 100, "source_out": 115}],
                "retained_dialogue_timeline": {"phrases": phrases}}
        self.assertIsNone(v.output_report(plan, cues)["score"])


if __name__ == "__main__":
    unittest.main()
