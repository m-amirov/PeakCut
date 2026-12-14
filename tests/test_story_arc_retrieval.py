import unittest
from studio.story_arc_retrieval import (choose_detail_moments, prioritize_concepts,
                                        selected_ranges, source_duration_for_report, restrict_gaps)


def row(i, event, start, end, terms=()):
    return {"id": i, "event_id": event, "start": start, "end": end, "terms": terms}


def choose(rows, *, cap=6, fits=lambda ids: True):
    by_event = {}
    for r in rows:
        by_event.setdefault(r["event_id"], []).append(r)
    return choose_detail_moments(by_event, {"event_ids": ["a", "b"], "retrieval_terms": ["key"]},
                                 max_moments=cap, fits=fits, terms_for=lambda r: set(r["terms"]))


class StoryArcRetrievalTests(unittest.TestCase):
    def test_probes_do_not_starve_targeted_packets(self):
        probes = [{"id": i, "retrieval_origin": "temporal_coverage_probe"} for i in range(7)]
        targets = [{"id": i, "retrieval_origin": "lexical_retrieval", "retrieval_terms": ["key"]} for i in range(7, 12)]
        self.assertEqual(sum(r in targets for r in prioritize_concepts(probes+targets)[:6]), 4)

    def test_short_seed_context_before_duplicate_alternatives(self):
        rows = [row("a1", "a", 10, 15.272), row("a2", "a", 10, 14),
                row("b1", "b", 830, 834.6), row("b2", "b", 830, 834),
                row("c1", "c", 1200, 1221, ("key",))]
        ids, witness = choose(rows, cap=3)
        self.assertEqual(ids, ["a1", "b1", "c1"])
        self.assertEqual(witness, ids)
        self.assertAlmostEqual(sum(r["end"]-r["start"] for r in rows if r["id"] in witness), 30.872)

    def test_oversized_longest_alternative_does_not_drop_seed(self):
        rows = [row("a_long", "a", 10, 35), row("a_short", "a", 10, 20), row("b1", "b", 900, 920)]
        ids, witness = choose(rows, cap=2, fits=lambda ids: "a_long" not in ids)
        self.assertEqual(ids, ["a_short", "b1"])
        self.assertEqual(ids, witness)

    def test_no_unrelated_padding_or_overlap_in_witness(self):
        rows = [row("a1", "a", 10, 15), row("b1", "b", 900, 905),
                row("overlap", "c", 899, 925, ("key",)), row("unrelated", "d", 2000, 2025)]
        ids, witness = choose(rows, cap=3)
        self.assertEqual(witness, ["a1", "b1"])
        self.assertNotIn("unrelated", ids)

    def test_close_context_does_not_require_same_words(self):
        rows = [row("a1", "a", 10, 15), row("b1", "b", 900, 905), row("c1", "c", 905, 925)]
        self.assertEqual(choose(rows, cap=3)[1], ["a1", "b1", "c1"])

    def test_story_duration_uses_exact_intervals_not_envelope(self):
        report = {"story_first": True, "source_span_seconds": 2010,
                  "selected_source_intervals": [{"start": 10, "end": 25}, {"start": 2000, "end": 2020}]}
        self.assertEqual(source_duration_for_report(report), 35)
        self.assertEqual(source_duration_for_report({"source_span_seconds": 40}), 40)
        self.assertEqual(source_duration_for_report({**report, "selected_source_intervals": []}), 0)
        self.assertEqual(source_duration_for_report({**report, "selected_source_intervals": [
            {"start": 10, "end": 25}, {"start": 20, "end": 40}]}), 0)

    def test_vad_gap_never_reintroduces_skipped_movie(self):
        ranges = selected_ranges({"story_first": True, "selected_source_intervals": [
            {"start": 10, "end": 25}, {"start": 2000, "end": 2020}]})
        gaps = [(15, 16), (24, 2001), (2020, 2040)]
        self.assertEqual(restrict_gaps(gaps, ranges), [(15, 16), (24, 25), (2000, 2001)])
        self.assertEqual(restrict_gaps(gaps, ()), [])
        self.assertEqual(restrict_gaps(gaps, None), gaps)

    def test_duration_capable_witness_prefers_real_source_discontinuity(self):
        rows=[row("a_long","a",10,30),row("a_short","a",15,30),
              row("b_near","b",30,45),row("b_far","b",100,115)]
        self.assertIn("b_far",choose(rows,cap=2)[1])

    def test_semantic_context_can_expand_short_seed_without_words(self):
        rows=[row("a1","a",10,15),row("b1","b",900,905),
              row("c1","c",1700,1721),row("d1","d",2000,2025)]
        by_event={r["event_id"]:[r] for r in rows}
        ids,witness=choose_detail_moments(
            by_event, {"event_ids":["a","b"]}, max_moments=3, fits=lambda ids:True,
            terms_for=lambda r:set(), semantic_for=lambda a,b:.8 if b=="c" else 0.)
        self.assertEqual(witness,["a1","b1","c1"])
        self.assertNotIn("d1",ids)

    def test_three_event_witness_keeps_all_seeds_and_budget(self):
        rows=[row("a1","a",10,21),row("b1","b",900,911),row("c1","c",1700,1711)]
        by_event={r["event_id"]:[r] for r in rows}
        concept={"event_ids":["a","b","c"]}
        kwargs=dict(max_moments=3,terms_for=lambda r:set())
        ids,witness=choose_detail_moments(by_event,concept,fits=lambda ids:True,**kwargs)
        self.assertEqual(ids,["a1","b1","c1"])
        self.assertEqual(witness,ids)
        self.assertEqual(choose_detail_moments(by_event,concept,fits=lambda ids:len(ids)<3,**kwargs),([],[]))

    def test_impossible_pair_and_cap(self):
        rows = [row("a1", "a", 10, 30), row("b1", "b", 15, 40)]
        self.assertEqual(choose(rows), ([], []))
        self.assertEqual(choose(rows, cap=1), ([], []))


if __name__ == "__main__":
    unittest.main()
