import unittest
from studio.story_arc_intelligence import (
    build_catalog, montage_source_metrics, plan_arcs, plan_hierarchical_arcs,
)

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

    @staticmethod
    def bound_review(catalog, *links):
        return {"source_sha256": SOURCE, "catalog_digest": catalog["catalog_digest"],
                "links": list(links)}

    def test_source_run_metrics_ignore_shot_labels_and_small_gaps(self):
        rows = [moment("a", 0., 10.), moment("b", 10., 20.), moment("c", 21., 30.)]
        contiguous = montage_source_metrics(rows)
        self.assertEqual(contiguous["source_run_count"], 1)
        self.assertEqual(contiguous["largest_contiguous_source_run_ratio"], 1.0)
        self.assertFalse(contiguous["has_editorial_source_cut"])
        distant = montage_source_metrics(rows + [moment("d", 300., 310.)])
        self.assertTrue(distant["has_editorial_source_cut"])
        self.assertEqual(distant["source_run_count"], 2)
        self.assertEqual(distant["largest_source_gap_seconds"], 270.0)
        self.assertEqual(distant["largest_contiguous_source_run_ratio"], .75)

    def test_metrics_distinguish_one_source_scene_from_semantic_event_count(self):
        rows = [
            {"source_scene_id": "scene-a", "source_id": f"shot-{i}",
             "event_id": f"event-{i}", "start": i * 4.0, "end": i * 4.0 + 4.0}
            for i in range(5)
        ]
        report = montage_source_metrics(rows)
        self.assertEqual(report["unique_source_scenes"], 1)
        self.assertEqual(report["unique_semantic_events"], 5)
        self.assertEqual(report["montage_classification"], "CONTIGUOUS_SOURCE_EXTRACT")
        self.assertEqual(report["structural_montage_score"], 0.0)

    def test_dominant_run_with_random_cut_is_not_a_strong_montage(self):
        report = montage_source_metrics([
            {"source_scene_id": "scene-a", "event_id": "event-a", "start": 0.0, "end": 95.0},
            {"source_scene_id": "scene-b", "event_id": "event-b", "start": 200.0, "end": 205.0},
        ])
        self.assertEqual(report["montage_classification"], "DOMINANT_CONTIGUOUS_EXTRACT")
        self.assertEqual(report["meaningful_editorial_cut_count"], 1)
        self.assertLess(report["structural_montage_score"], 50.0)

    def test_contiguous_source_is_not_montage_even_with_distinct_events(self):
        catalog = build_catalog([moment("a", 10., 25.), moment("b", 25., 40.),
                                 moment("c", 40.5, 55.), moment("d", 200., 215.)],
                                source_sha256=SOURCE, source_duration=300.)
        review = self.bound_review(catalog, link("a", "b"), link("b", "c"), link("c", "d"))
        for planner in (plan_arcs, plan_hierarchical_arcs):
            result = planner(catalog, review, disjoint=False)
            self.assertTrue(result["arcs"])
            self.assertTrue(all("d" in row["moment_ids"] for row in result["arcs"]))
            self.assertEqual(planner(catalog, self.bound_review(
                catalog, link("a", "b"), link("b", "c")))["arcs"], [])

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

    def test_v11_keeps_the_9872_second_seed_and_reports_missing_expansion(self):
        catalog = build_catalog([
            moment("seed", 831.482, 836.754),
            moment("payoff", 1651.546, 1656.146),
        ], source_sha256=SOURCE, source_duration=6593.696)
        result = plan_hierarchical_arcs(catalog, self.bound_review(catalog,
            link("seed", "payoff", score=75)))
        self.assertEqual(result["short_seed_count"], 1)
        self.assertEqual(result["seed_candidates"][0]["natural_duration_seconds"], 9.872)
        self.assertEqual(result["expansion_attempts"][0]["reason"], "no_supported_expansion")
        self.assertFalse(result["expansion_attempts"][0]["score_inherited"])
        self.assertEqual(result["status"], "NO_SUPPORTED_EXPANSION")
        self.assertEqual(result["failure_reason"], "no_supported_expansion")
        self.assertEqual(result["arcs"], [])

    def test_v11_expands_only_through_a_second_source_bound_link(self):
        catalog = build_catalog([
            moment("seed", 831.482, 836.754),
            moment("payoff", 1651.546, 1656.146),
            moment("resolution", 3000.0, 3021.0),
        ], source_sha256=SOURCE, source_duration=6593.696)
        result = plan_hierarchical_arcs(catalog, self.bound_review(catalog,
            link("seed", "payoff", score=75), link("payoff", "resolution", score=88)),
            disjoint=False)
        self.assertEqual(result["short_seed_count"], 2)
        expanded = next(row for row in result["arcs"] if row["moment_ids"] == ["seed", "payoff", "resolution"])
        self.assertEqual(expanded["candidate_stage"], "expanded_arc")
        self.assertEqual(expanded["natural_duration_seconds"], 30.872)
        self.assertEqual(len(expanded["expansion_evidence"]), 2)
        self.assertEqual(expanded["source_span_seconds"], 2189.518)
        self.assertEqual(expanded["score_origin"], "editorial_link_estimate")
        self.assertEqual(result["expansion_attempts"][0]["status"], "PASS")

    def test_v11_does_not_pad_a_seed_with_unrelated_material(self):
        catalog = build_catalog([
            moment("seed", 100.0, 105.0),
            moment("payoff", 1000.0, 1005.0),
            moment("unrelated", 2000.0, 2050.0),
        ], source_sha256=SOURCE, source_duration=3000)
        result = plan_hierarchical_arcs(catalog, self.bound_review(catalog,
            link("seed", "payoff", score=90)))
        self.assertEqual(result["arcs"], [])
        self.assertEqual(result["short_seed_count"], 1)
        self.assertEqual(result["failure_reason"], "no_supported_expansion")


    def test_preceding_context_expands_short_seed_and_preferred_review_survives(self):
        catalog = build_catalog([
            moment("context", 10., 32.), moment("seed", 100., 105.),
            moment("payoff", 1000., 1005.), moment("other1", 2000., 2020.),
            moment("other2", 3000., 3020.)], source_sha256=SOURCE, source_duration=4000.)
        review = self.bound_review(catalog, link("context", "seed", score=65),
                                   link("seed", "payoff", score=65),
                                   link("other1", "other2", score=99))
        result = plan_hierarchical_arcs(catalog, review, limit=1, disjoint=False,
                                        preferred_sequences=[["context", "seed", "payoff"]])
        self.assertEqual(result["arcs"][0]["moment_ids"], ["context", "seed", "payoff"])
        seed = next(row for row in result["expansion_attempts"]
                    if row["seed_moment_ids"] == ["seed", "payoff"])
        self.assertEqual(seed["status"], "PASS")
        self.assertEqual(seed["duration_variants"], [32.])

    def test_hierarchical_rejects_unhashable_ids_and_overlong_direct_pair(self):
        catalog = build_catalog([moment("a", 10., 35.), moment("b", 100., 125.)],
                                source_sha256=SOURCE, source_duration=200.)
        review = self.bound_review(catalog, link("a", "b"), {**link("a", "b"), "from": []})
        result = plan_hierarchical_arcs(catalog, review, maximum=40.)
        self.assertEqual(result["arcs"], [])
        self.assertEqual(result["diagnostics"]["rejected_links"], 1)


if __name__ == "__main__":
    unittest.main()
