import copy
import unittest

from studio import story_arc_intelligence as arc
from studio import story_arc_whole_selection as whole


def graph_fixture():
    moments = []
    evidence = {}
    for mid, start, end, event in (
            ("a", 100, 118, "setup"), ("b", 1000, 1014, "payoff"),
            ("c", 2000, 2017, "other-setup"), ("d", 3000, 3020, "other-payoff"),
            ("short", 4000, 4004, "short-event")):
        moments.append({"id": mid, "start": start, "end": end, "event_id": event,
                        "evidence_ids": ["unit-" + mid]})
        evidence[mid] = {"units": [{"id": "unit-" + mid, "start": start, "end": end,
                                    "text": "Complete dialogue " + mid, "complete": True}]}
    graph = {"catalog": arc.build_catalog(moments, source_sha256="a"*64, source_duration=5000),
             "evidence": evidence}
    return {**graph, "graph_digest": arc._digest(graph)}


class WholeArcSelectionTests(unittest.TestCase):
    def setUp(self):
        self.graph = graph_fixture()
        self.variants = [{"moment_ids": ["a", "b"], "hypothesis": "setup/payoff"},
                         {"moment_ids": ["c", "d"], "hypothesis": "character"}]
        self.contract = whole.build_contract(self.graph, self.variants)

    def review(self, index=0, accepted=True, score=87):
        candidate = self.contract["payload"]["candidates"][index]
        first, last = candidate["sequence"][0], candidate["sequence"][-1]
        moments = self.contract["payload"]["moments"]
        return {"id": candidate["id"], "accepted": accepted, "score": score,
                "reason": "Coherent setup and payoff" if accepted else "Missing context",
                "hook": moments[first]["dialogue"][0]["id"] if accepted else "",
                "payoff": moments[last]["dialogue"][-1]["id"] if accepted else ""}

    def validate(self, rows, contract=None, graph=None, **kwargs):
        return whole.validate(graph or self.graph, contract or self.contract,
                              {"reviews": rows}, **kwargs)

    def test_contiguous_source_variant_rejected_before_provider_review(self):
        graph = copy.deepcopy(self.graph)
        rows = graph["catalog"]["moments"]
        next(row for row in rows if row["id"] == "b").update(start=118.0, end=132.0)
        graph["evidence"]["b"]["units"][0].update(start=118.0, end=132.0)
        graph["catalog"]["catalog_digest"] = arc._digest({
            k: v for k, v in graph["catalog"].items() if k != "catalog_digest"})
        graph["graph_digest"] = arc._digest({k: v for k, v in graph.items() if k != "graph_digest"})
        self.assertIsNone(whole.exact_candidate(graph, ["a", "b"]))
        self.assertIsNone(whole.build_contract(graph, [self.variants[0]]))
        self.assertIsNotNone(whole.build_contract(graph, [self.variants[1]]))

    def test_exact_whole_arc_selected_without_fabricated_links(self):
        out = self.validate([self.review(), self.review(1, accepted=False)])
        self.assertEqual(out["status"], "PASS")
        self.assertEqual(len(out["selected"]), 1)
        selected = out["selected"][0]
        self.assertEqual(selected["moment_ids"], ["a", "b"])
        self.assertEqual(selected["natural_duration_seconds"], 32.)
        self.assertEqual(selected["link_evidence"], [])
        self.assertEqual(selected["relations"], [])
        self.assertEqual(selected["semantic_provenance"], "WHOLE_ARC_AI_REVIEW_ACCEPTED")
        self.assertEqual(selected["whole_arc_review"]["request_digest"], self.contract["request_digest"])
        self.assertFalse(out["render_verified"])

    def test_all_rejected_and_unreviewed_are_not_accepted(self):
        out = self.validate([self.review(0, False), self.review(1, False)])
        self.assertEqual(out["status"], "PASS")
        self.assertEqual(out["selected"], [])
        self.assertEqual(out["whole_arc_review_status"], "WHOLE_ARC_ALL_REJECTED")
        partial = self.validate([self.review(0, False)])
        self.assertEqual(partial["selected"], [])
        self.assertEqual(partial["unreviewed_candidate_ids"], ["c02"])
        self.assertEqual(self.validate([])["selected"], [])

    def test_unknown_candidate_duplicate_and_invalid_score_reject_response(self):
        for rows in ([{**self.review(), "id": "c99"}],
                     [self.review(), self.review()],
                     [{**self.review(), "score": True}],
                     [{**self.review(), "score": float("nan")}],
                     [{**self.review(), "accepted": "true"}]):
            out = self.validate(rows)
            self.assertEqual(out["status"], "FAIL")
            self.assertEqual(out["selected"], [])

    def test_other_candidate_evidence_and_reversed_anchors_rejected(self):
        row = self.review()
        for bad in ({**row, "hook": self.review(1)["hook"]},
                    {**row, "hook": row["payoff"], "payoff": row["hook"]},
                    {**row, "hook": []}, {**row, "hook": "e999"}):
            self.assertEqual(self.validate([bad])["status"], "FAIL")

    def test_graph_and_request_binding_detect_changes(self):
        changed = copy.deepcopy(self.contract)
        changed["payload"]["candidates"][0]["sequence"].reverse()
        self.assertEqual(self.validate([self.review()], contract=changed)["status"], "FAIL")
        changed["request_digest"] = arc._digest({k: v for k, v in changed.items() if k != "request_digest"})
        self.assertEqual(self.validate([self.review()], contract=changed)["status"], "FAIL")
        graph = copy.deepcopy(self.graph)
        graph["evidence"]["a"]["units"][0]["text"] = "Modified"
        graph["graph_digest"] = arc._digest({k: v for k, v in graph.items() if k != "graph_digest"})
        self.assertEqual(self.validate([self.review()], graph=graph)["status"], "FAIL")

    def test_candidate_scope_rejects_short_reversed_and_excluded(self):
        self.assertIsNone(whole.build_contract(self.graph, [{"moment_ids": ["a", "short"]}]))
        self.assertIsNone(whole.build_contract(self.graph, [{"moment_ids": ["b", "a"]}]))
        self.assertIsNone(whole.build_contract(self.graph, self.variants, max_bytes=1))
        excluded = [{"start": 110, "end": 111}]
        contract = whole.build_contract(self.graph, self.variants, excluded_intervals=excluded)
        self.assertEqual(contract["candidates"][0]["moment_ids"], ["c", "d"])
        self.assertEqual(self.validate([self.review()], excluded_intervals=excluded)["status"], "FAIL")

    def test_caller_can_preflight_candidates_without_semantic_approval(self):
        checked = []
        def check(row):
            checked.append(row["moment_ids"])
            return row["moment_ids"] == ["c", "d"]
        contract = whole.build_contract(self.graph, self.variants, feasible=check)
        self.assertEqual(checked, [["a", "b"], ["c", "d"]])
        self.assertEqual(len(contract["candidates"]), 1)
        self.assertEqual(contract["candidates"][0]["status"], "CANDIDATE_ONLY")
        self.assertEqual(contract["technical_admission"], "CALLER_CHECKED")

    def test_variant_cannot_replace_seed_with_unrelated_moment(self):
        variant = {"moment_ids": ["c", "d"], "seed_moment_ids": ["a", "b"],
                   "anchor_selected_ids": ["c", "d"]}
        self.assertIsNone(whole.build_contract(self.graph, [variant]))

    def test_prompt_uses_whole_candidates_not_pairwise_link_output(self):
        prompt = whole.prompt(self.contract)
        self.assertIn("Return exactly one JSON object with reviews", prompt)
        self.assertIn(self.contract["request_digest"], prompt)
        self.assertIn("Complete dialogue a", prompt)
        self.assertIn("Complete dialogue d", prompt)
        self.assertNotIn("Return story_links", prompt)

    def test_pairwise_response_cannot_authorize_whole_arc(self):
        out = whole.validate(self.graph, self.contract,
                             {"links": [{"a": "m001", "b": "m002", "r": "setup_payoff", "s": 85}]})
        self.assertEqual(out["status"], "FAIL")
        self.assertEqual(out["selected"], [])


if __name__ == "__main__":
    unittest.main()
