import unittest
from studio import story_arc_expansion as expansion


def row(mid, start, end, text="полиция отвлечение", event=None):
    return {"id": mid, "event_id": event or mid, "start": start, "end": end,
            "units": [{"text": text}]}


def edge(a, b):
    return {"from": a, "to": b, "semantic_status": "UNCONFIRMED"}


def contextual_row(mid, start, end, event, scene="scene-1", complete=True,
                   text="завершённая каноническая реплика"):
    return {"id": mid, "event_id": event, "start": start, "end": end,
            "source_intervals": [{"source_id": scene, "start": start - 1,
                                   "end": end + 1}],
            "event_context": {"scene_type": "dialogue"},
            "units": [{"id": f"unit-{mid}", "start": start, "end": end,
                       "text": text, "complete": complete}]}


class StoryArcExpansionTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            row("a", 1842.378, 1847.618), row("b", 1854.938, 1863.590),
            row("c", 1863.870, 1870.310), row("d", 5538.842, 5546.082, "семья свадьба"),
            row("e", 5547.082, 5551.082, "семья свадьба"),
            row("f", 5553.050, 5561.810, "семья свадьба"),
            row("new", 3000, 3012), row("other", 4000, 4012, "самолёт аэропорт"),
            row("near", 1871, 1886), row("duplicate_event", 2100, 2115, event="a"),
        ]
        self.hypotheses = [edge("a", "b"), edge("b", "c"), edge("d", "e"), edge("e", "f")]
        self.seen = set("abcdef")

    def test_short_live_like_paths_are_preserved_without_scores(self):
        paths = expansion.seed_paths(self.rows, self.hypotheses)
        self.assertEqual(paths, [("a", "b", "c"), ("d", "e", "f")])
        self.assertAlmostEqual(expansion.duration(self.rows[:3]), 20.332)
        self.assertAlmostEqual(expansion.duration(self.rows[3:6]), 20.)

    def test_fresh_distant_context_can_supply_capacity_but_not_semantic_edges(self):
        ids = expansion.expand_seed(self.rows, ("a", "b", "c"), self.seen,
                                    fits=lambda ids: True)
        self.assertEqual(ids, ["a", "b", "c", "new"])
        self.assertAlmostEqual(expansion.duration([r for r in self.rows if r["id"] in ids]), 32.332)
        self.assertTrue(all(isinstance(mid, str) for mid in ids))

    def test_seen_unrelated_near_and_same_event_do_not_pad(self):
        self.assertEqual(expansion.expand_seed(self.rows, ("a", "b", "c"), self.seen | {"new"},
                                              fits=lambda ids: True), [])
        self.assertEqual(expansion.expand_seed(self.rows, ("d", "e", "f"), self.seen,
                                              fits=lambda ids: True), [])

    def test_packet_fit_and_moment_count_are_respected(self):
        self.assertEqual(expansion.expand_seed(self.rows, ("a", "b", "c"), self.seen,
                                              fits=lambda ids: len(ids) <= 3), [])
        self.assertEqual(expansion.expand_seed(self.rows, ("a", "b", "c"), self.seen,
                                              fits=lambda ids: True, max_moments=3), [])

    def test_preceding_context_keeps_chronology(self):
        rows = [row("left", 100, 115), row("a", 1000, 1008), row("b", 1100, 1110)]
        self.assertEqual(expansion.expand_seed(rows, ("a", "b"), {"a", "b"},
                                              fits=lambda ids: True), ["left", "a", "b"])

    def test_invalid_edges_and_search_bound(self):
        self.assertEqual(expansion.seed_paths(self.rows, [edge("b", "a"), edge("x", "a")]), [])
        self.assertEqual(expansion.seed_paths(self.rows, self.hypotheses, max_states=1), [])

    def test_contextual_boundary_expands_short_seed_with_multiple_duration_variants(self):
        rows = [
            contextual_row("setup", 716.666, 734.666, "event-0038", "scene-a"),
            contextual_row("payoff", 1854.938, 1863.590, "event-0149", "scene-b"),
            contextual_row("local-before", 1842.378, 1853.058, "event-0148", "scene-b"),
            contextual_row("local-after", 1863.870, 1870.310, "event-0150", "scene-b"),
            contextual_row("far", 3000, 3012, "event-far", "scene-far"),
        ]
        variants = expansion.contextual_boundary_alternatives(
            rows, ("setup", "payoff"), fits=lambda ids: True)
        durations = {row["natural_duration_seconds"] for row in variants}
        self.assertIn(37.332, durations)
        self.assertIn(33.092, durations)
        self.assertIn(43.772, durations)
        self.assertTrue(all(row["semantic_status"] == "UNCONFIRMED" for row in variants))
        self.assertTrue(all("setup" in row["anchor_moment_ids"] and
                            "payoff" in row["anchor_moment_ids"] for row in variants))
        self.assertTrue(all("far" not in row["moment_ids"] for row in variants))

    def test_contextual_boundary_rejects_incomplete_units_and_does_not_pad_gaps(self):
        rows = [
            contextual_row("setup", 100, 118, "event-a", "scene-a"),
            contextual_row("payoff", 1000, 1008, "event-b", "scene-b"),
            contextual_row("incomplete", 1008.1, 1025, "event-c", "scene-b", complete=False),
            contextual_row("complete", 1008.2, 1021, "event-d", "scene-b"),
        ]
        variants = expansion.contextual_boundary_alternatives(
            rows, ("setup", "payoff"), fits=lambda ids: True)
        self.assertTrue(variants)
        self.assertTrue(all("incomplete" not in row["moment_ids"] for row in variants))
        self.assertTrue(all(row["natural_duration_seconds"] == round(sum(
            next(item["end"] - item["start"] for item in rows if item["id"] == mid)
            for mid in row["moment_ids"]), 6) for row in variants))

    def test_contextual_boundary_can_replace_anchor_with_fuller_existing_moment(self):
        rows = [
            contextual_row("seed", 10, 28, "event-seed", "scene-a"),
            contextual_row("fuller", 10, 31, "event-seed", "scene-a",
                           text="более полная каноническая реплика"),
            contextual_row("payoff", 100, 108.652, "event-payoff", "scene-b"),
            contextual_row("context", 108.9, 119.5, "event-context", "scene-b"),
        ]
        rows[1]["units"] = [dict(rows[0]["units"][0]),
                            {"id": "unit-added", "start": 28, "end": 31,
                             "text": "Полный контекст", "complete": True}]
        variants = expansion.contextual_boundary_alternatives(
            rows, ("seed", "payoff"), fits=lambda ids: True)
        replaced = [row for row in variants if "fuller" in row["anchor_selected_ids"]]
        self.assertTrue(replaced)
        self.assertTrue(all("seed" not in row["moment_ids"] for row in replaced))
        self.assertTrue(all(row["semantic_status"] == "UNCONFIRMED" for row in replaced))

    def test_contextual_boundary_expands_character_seed_without_distant_padding(self):
        rows = [
            contextual_row("character", 1141.226, 1158.934, "event-0075", "scene-a"),
            contextual_row("payoff", 5538.842, 5546.082, "event-0432", "scene-b"),
            contextual_row("near-context", 5547.082, 5551.082, "event-0433", "scene-b"),
            contextual_row("later-context", 5553.05, 5561.81, "event-0434", "scene-b"),
            contextual_row("distant", 9000, 9015, "event-distant", "scene-distant"),
        ]
        variants = expansion.contextual_boundary_alternatives(
            rows, ("character", "payoff"), fits=lambda ids: True)
        self.assertTrue(variants)
        self.assertTrue(any(row["natural_duration_seconds"] >= 30 for row in variants))
        self.assertTrue(all("distant" not in row["moment_ids"] for row in variants))


    def test_boundary_only_expansion_without_extra_event(self):
        rows = [contextual_row("seed", 100, 118, "a", "sa"),
                contextual_row("payoff", 1000, 1008.652, "b", "sb"),
                contextual_row("fuller", 1000, 1013.652, "b", "sb")]
        rows[2]["units"] = [dict(rows[1]["units"][0]),
                           {"id": "extra-unit", "start": 1008.652, "end": 1013.652,
                            "text": "Завершение реакции", "complete": True}]
        variants = expansion.contextual_boundary_alternatives(
            rows, ("seed", "payoff"), fits=lambda ids: True, max_moments=2)
        self.assertEqual(len(variants), 1)
        self.assertEqual(variants[0]["moment_ids"], ["seed", "fuller"])
        self.assertEqual(variants[0]["context_moment_ids"], [])
        self.assertAlmostEqual(variants[0]["natural_duration_seconds"], 31.652)

    def test_longer_same_event_must_preserve_canonical_utterance(self):
        rows = [contextual_row("seed", 100, 118, "a", "sa"),
                contextual_row("payoff", 1000, 1008.652, "b", "sb"),
                contextual_row("unrelated", 1000, 1020, "b", "sb")]
        self.assertEqual(expansion.contextual_boundary_alternatives(
            rows, ("seed", "payoff"), fits=lambda ids: True), [])
        rows[2]["units"] = [{**rows[1]["units"][0], "text": "Подменённая реплика"}]
        self.assertEqual(expansion.contextual_boundary_alternatives(
            rows, ("seed", "payoff"), fits=lambda ids: True), [])



class SemanticExpansionTests(unittest.TestCase):
    def test_remote_semantic_context_requires_fresh_review(self):
        from studio import story_arc_expansion as expansion
        def row(mid, event, a, b):
            return {"id":mid,"event_id":event,"start":a,"end":b,
                    "units":[{"id":"u-"+mid,"text":mid,"complete":True,"start":a,"end":b}]}
        rows=[row("a","e1",10.,18.),row("b","e2",300.,308.),
              row("c","e3",1500.,1520.),row("d","e4",2000.,2025.)]
        variants=expansion.contextual_boundary_alternatives(
            rows,["a","b"],fits=lambda _:True,
            semantic_for=lambda a,b:.9 if b=="e3" else 0.)
        self.assertTrue(variants)
        self.assertEqual(variants[0]["moment_ids"],["a","b","c"])
        self.assertEqual(variants[0]["semantic_context_moment_ids"],["c"])
        self.assertEqual(variants[0]["semantic_status"],"UNCONFIRMED")
        self.assertTrue(all("d" not in v["moment_ids"] for v in variants))

if __name__ == "__main__":
    unittest.main()
