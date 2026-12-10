import unittest

from studio import whole_story_intelligence as v, story_ranking, viral_viewer_judge as viewer

SOURCE = "a" * 64
BASE = {"type": "object", "required": ["recommendations"], "properties": {
    "recommendations": {"type": "array", "maxItems": 14}}}


def fixture(offset=0, prefix="u", lengths=(0, 5, 15, 30, 40)):
    units = [{"id": prefix + str(i), "start": float(offset + start),
              "end": float(offset + start + 2), "text": "Полная реплика " + str(i),
              "complete": True} for i, start in enumerate(lengths)]
    report = {"event_ids": [prefix + "-event"], "complete_unit_ids": [u["id"] for u in units],
              "source_span_seconds": units[-1]["end"] - units[0]["start"],
              "whole_story_text_digest": v.unit_text_digest(units),
              "required_dialogue_unit_intervals": [{"unit_id": u["id"], "start": u["start"], "end": u["end"]} for u in units]}
    return ([], report), {"dialogue_units": units}


def make_catalog(arc, block, **kwargs):
    return v.catalog([arc], [block], source_sha256=SOURCE, allowed_event_ids=arc[1]["event_ids"], **kwargs)


def answer(rows, **changes):
    row = rows[0]
    return {"stories": [{"story_id": row["story_id"], **{k: 90 for k in v.DIMENSIONS},
                        "mechanism": "misunderstanding", "hook_id": row["units"][0][0],
                        "payoff_id": row["units"][-1][0], **changes}]}


class WholeStoryTests(unittest.TestCase):
    def setUp(self):
        self.arc, self.block = fixture()
        self.rows = make_catalog(self.arc, self.block)
        self.assertEqual(len(self.rows), 1)

    def review(self, response=None):
        return v.validate(response if response is not None else answer(self.rows), self.rows,
                          source_sha256=SOURCE, model="mock")

    def test_exact_full_transcript_and_schema(self):
        self.assertEqual(len(self.rows[0]["units"]), 5)
        self.assertEqual(self.rows[0]["units"][0][3], "Полная реплика 0")
        self.assertIs(v.schema(BASE, []), BASE)
        schema = v.schema(BASE, self.rows)
        self.assertEqual(schema["properties"]["stories"]["items"]["properties"]["story_id"]["enum"],
                         [self.rows[0]["story_id"]])
        self.assertEqual(BASE["properties"]["recommendations"]["maxItems"], 14)
        self.assertEqual(schema["properties"]["recommendations"]["maxItems"], 8)
        self.assertNotIn("stories", schema["required"])

    def test_no_partial_story_on_payload_or_event_limit(self):
        self.assertEqual(make_catalog(self.arc, self.block, byte_limit=10), [])
        self.assertEqual(v.catalog([self.arc], [self.block], source_sha256=SOURCE, allowed_event_ids=[]), [])

    def test_changed_text_and_conflicting_unit_rejected(self):
        changed = {**self.block, "dialogue_units": [dict(u) for u in self.block["dialogue_units"]]}
        changed["dialogue_units"][0]["text"] = "другая реплика"
        self.assertEqual(make_catalog(self.arc, changed), [])
        self.assertEqual(v.catalog([self.arc], [self.block, changed], source_sha256=SOURCE,
                                   allowed_event_ids=self.arc[1]["event_ids"]), [])

    def test_explicit_unit_event_provenance_must_match_story_scope(self):
        scoped = {**self.block, "source_event_ids": ["different-event"]}
        self.assertEqual(make_catalog(self.arc, scoped), [])

    def test_valid_whole_story_score(self):
        review = self.review()
        self.assertEqual(review["status"], "AI_ESTIMATE")
        self.assertAlmostEqual(v.matching_score(self.arc[1], review)["score"], 90.)
        self.assertFalse(review["retention_measured"])

    def test_optional_malformed_rows_do_not_poison_other_rows(self):
        good = answer(self.rows)["stories"][0]
        result = self.review({"recommendations": [], "stories": [
            {"story_id": "invented"}, {**good, "story_id": ["bad"]}, good]})
        self.assertEqual(result["status"], "AI_ESTIMATE")
        self.assertEqual(len(result["rejected"]), 2)
        for bad in (True, float("nan"), 101, "90"):
            self.assertEqual(self.review(answer(self.rows, hook=bad))["status"], "NOT_AVAILABLE")
        self.assertEqual(self.review(answer(self.rows, mechanism={}))["status"], "NOT_AVAILABLE")

    def test_duplicate_story_and_outside_anchor_rejected(self):
        raw = answer(self.rows)["stories"][0]
        self.assertEqual(self.review({"stories": [raw, raw]})["scores"], {})
        self.assertEqual(self.review(answer(self.rows, hook_id="other"))["scores"], {})
        self.assertEqual(self.review(answer(self.rows, hook_id="u4", payoff_id="u0"))["scores"], {})

    def test_late_hook_and_tail_penalty(self):
        late = self.review(answer(self.rows, hook_id="u1", payoff_id="u2"))
        score = v.matching_score(self.arc[1], late)
        self.assertEqual(score["hook_offset_seconds"], 5.)
        self.assertEqual(score["tail_after_payoff_seconds"], 25.)
        self.assertLess(score["score"], 90.)
        self.assertLess(score["adjusted_dimensions"]["hook"], 90.)
        self.assertLess(score["adjusted_dimensions"]["pacing"], 90.)

    def test_comedy_without_mechanism_or_payoff_not_credited(self):
        for changes in ({"mechanism": "none"}, {"payoff_id": ""}):
            score = v.matching_score(self.arc[1], self.review(answer(self.rows, **changes)))
            self.assertEqual(score["adjusted_dimensions"]["comedy"], 0.)

    def test_exact_scope_and_source_only(self):
        review = self.review()
        changed = {**self.arc[1], "required_dialogue_unit_intervals": self.arc[1]["required_dialogue_unit_intervals"][:-1]}
        self.assertIsNone(v.matching_score(changed, review))
        changed_text = {**self.arc[1], "whole_story_text_digest": "0" * 64}
        self.assertIsNone(v.matching_score(changed_text, review))
        self.assertEqual(v.bound_review(review, "b" * 64), {})
        self.assertEqual(v.bound_review(review, SOURCE), review)

    def test_whole_story_ranking_overrides_event_average_but_not_director_scope(self):
        other, _ = fixture(100, "b")
        scores = {"u-event": {"score": 20}, "b-event": {"score": 80}}
        ranked = story_ranking.rank_arcs([other, self.arc], scores, whole_story_review=self.review())
        self.assertEqual(ranked[0][1]["event_ids"], ["u-event"])
        self.assertEqual(ranked[0][1]["ai_conversation_score"], 20.)
        self.assertEqual(ranked[0][1]["ai_story_score_origin"], "whole_story_ai_estimate")
        scoped = story_ranking.rank_arcs([other, self.arc], scores, director_event_ids=["b-event"], whole_story_review=self.review())
        self.assertEqual(scoped[0][1]["event_ids"], ["b-event"])
        self.assertEqual(story_ranking.rank_arcs([self.arc, other], scores)[0][1]["event_ids"], ["b-event"])

    def test_one_shorter_alternative(self):
        short, _ = fixture(lengths=(0, 5, 15, 30))
        other, _ = fixture(100, "b")
        result = v.review_candidates([self.arc, short, other], [self.arc, other])
        self.assertEqual(result, [self.arc, other, short])

    def test_caption_group_uses_two_frames_and_worst_overlap(self):
        face = {"x": .3, "y": .49, "w": .2, "h": .14}
        other = {"x": .3, "y": .35, "w": .2, "h": .13}
        self.assertEqual(v.caption_group_center([[face]]), 1094)
        self.assertEqual(v.caption_group_center([[face], []]), 1094)
        self.assertNotEqual(v.caption_group_center([[face], [face]]), 1094)
        self.assertEqual(v.caption_group_center([[face], [other]]), 1320)

    def test_independent_viewer_prompt_and_strict_score(self):
        prompt = viewer.build_prompt(SOURCE, 40., [{"start": .1, "end": 1., "text": "test", "score": 99}],
                                     [.3, 1.5, 39.2])
        self.assertIn("output_transcript", prompt)
        self.assertNotIn('"score":99', prompt)
        self.assertIn("no audio listening", prompt)
        answer = {**{k: 80 for k in viewer.DIMENSIONS}, "confidence": 60, "reason": "Weak opening"}
        result = viewer.validate(answer, SOURCE, "mock")
        self.assertAlmostEqual(result["score"], 80.)
        self.assertFalse(result["retention_measured"])
        self.assertEqual(result["listening_acceptance"], "NOT_RUN")
        with self.assertRaises(ValueError):
            viewer.validate({**answer, "hook": True}, SOURCE, "mock")


if __name__ == "__main__":
    unittest.main()
