import unittest
from studio import story_arc_expansion as expansion


def row(mid, start, end, text="полиция отвлечение", event=None):
    return {"id": mid, "event_id": event or mid, "start": start, "end": end,
            "units": [{"text": text}]}


def edge(a, b):
    return {"from": a, "to": b, "semantic_status": "UNCONFIRMED"}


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


if __name__ == "__main__":
    unittest.main()
