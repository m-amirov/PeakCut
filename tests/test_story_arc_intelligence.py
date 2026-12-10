import unittest
from studio.story_arc_intelligence import build_catalog, plan_arcs

SOURCE = "a" * 64


def moment(i, start, end, event=None):
    return {"id": i, "event_id": event or i, "start": start, "end": end, "evidence_ids": ["u-" + i]}


def link(a, b, score=90):
    return {"from": a, "to": b, "score": score, "relation": "callback",
            "from_evidence": "u-" + a, "to_evidence": "u-" + b}


class StoryArcTests(unittest.TestCase):
    def setUp(self):
        self.catalog = build_catalog([moment("a", 10, 25), moment("b", 900, 920),
                                      moment("c", 2500, 2520), moment("d", 3500, 3532)],
                                     source_sha256=SOURCE, source_duration=4000)

    def review(self, *links, **changes):
        return {"source_sha256": SOURCE, "catalog_digest": self.catalog["catalog_digest"],
                "links": list(links), **changes}

    def test_far_apart_moments_use_sum_not_envelope(self):
        r = plan_arcs(self.catalog, self.review(link("a", "b"), link("b", "c")))
        self.assertEqual(r["arcs"][0]["moment_ids"], ["a", "b"])
        self.assertEqual(r["arcs"][0]["natural_duration_seconds"], 35)
        self.assertEqual(r["arcs"][0]["source_span_seconds"], 910)
        self.assertFalse(r["render_verified"])

    def test_multiple_independent_arcs_and_exclusions(self):
        review = self.review(link("a", "b"), link("c", "d"))
        r = plan_arcs(self.catalog, review)
        self.assertEqual([x["moment_ids"] for x in r["arcs"]], [["a", "b"], ["c", "d"]])
        r = plan_arcs(self.catalog, review, excluded_intervals=[{"start": 500, "end": 600}])
        self.assertEqual(len(r["arcs"]), 2)
        r = plan_arcs(self.catalog, review, excluded_intervals=[{"start": 12, "end": 13}])
        self.assertEqual([x["moment_ids"] for x in r["arcs"]], [["c", "d"]])

    def test_source_and_catalog_binding(self):
        self.assertEqual(plan_arcs(self.catalog, self.review(link("a", "b"), source_sha256="b" * 64))["status"], "NO_BOUND_REVIEW")
        self.assertEqual(plan_arcs(self.catalog, self.review(link("a", "b"), catalog_digest="bad"))["status"], "NO_BOUND_REVIEW")
        self.assertEqual(plan_arcs(self.catalog, None)["status"], "NO_BOUND_REVIEW")

    def test_invalid_links_do_not_create_story(self):
        r = plan_arcs(self.catalog, self.review(link("b", "a"), link("a", "missing"),
                      {**link("a", "b"), "from_evidence": "invented"}, link("c", "d", True),
                      {**link("c", "b"), "relation": []}, 42))
        self.assertEqual(r["arcs"], [])
        self.assertEqual(r["rejected_links"], 6)

    def test_duplicate_links_and_moments_rejected(self):
        r = plan_arcs(self.catalog, self.review(link("a", "b"), link("a", "b")))
        self.assertEqual(r["rejected_links"], 2)
        c = build_catalog([moment("a", 1, 10), moment("a", 2, 11), moment("b", 9, 20)],
                          source_sha256=SOURCE, source_duration=30)
        self.assertEqual([r["id"] for r in c["moments"]], ["b"])

    def test_limit_keeps_valid_result(self):
        r = plan_arcs(self.catalog, self.review(link("a", "b"), link("c", "d")), max_expansions=1)
        self.assertTrue(r["limit_reached"])
        self.assertEqual(r["status"], "CANDIDATES_AVAILABLE")
        self.assertEqual(r["arcs"][0]["moment_ids"], ["a", "b"])

    def test_three_moment_chain_and_provenance(self):
        c = build_catalog([moment("a", 10, 22), moment("b", 900, 912), moment("c", 2500, 2512)],
                          source_sha256=SOURCE, source_duration=4000)
        review = {"source_sha256": SOURCE, "catalog_digest": c["catalog_digest"],
                  "links": [link("a", "b"), link("b", "c")]}
        r = plan_arcs(c, review)
        self.assertEqual(r["arcs"][0]["moment_ids"], ["a", "b", "c"])
        self.assertEqual(r["arcs"][0]["natural_duration_seconds"], 36)
        self.assertEqual(r["arcs"][0]["link_evidence"], review["links"])

    def test_overlapping_moments_and_single_event_rejected(self):
        c = build_catalog([moment("a", 10, 35, "same"), moment("b", 30, 48),
                           moment("c", 100, 120, "same")], source_sha256=SOURCE, source_duration=200)
        review = {"source_sha256": SOURCE, "catalog_digest": c["catalog_digest"],
                  "links": [link("a", "b"), link("a", "c")]}
        r = plan_arcs(c, review)
        self.assertEqual(r["arcs"], [])
        self.assertEqual(r["rejected_links"], 1)

    def test_duration_and_missing_links(self):
        self.assertEqual(plan_arcs(self.catalog, self.review(link("a", "d")), maximum=40)["arcs"], [])
        self.assertEqual(plan_arcs(self.catalog, self.review())["status"], "NO_CANDIDATE")


if __name__ == "__main__":
    unittest.main()
