import unittest
from copy import deepcopy

from studio import movie_story_graph as graph, story_arc_intelligence as arc
from studio import story_arc_review as review

SOURCE = "a" * 64


def fixture():
    unit = {"id": "u1", "start": 10, "end": 25, "text": "Я нашёл ключ", "complete": True}
    block = {"id": "b1", "source_event_id": "e1", "source_connected": True,
             "source_intervals": [{"source_id": "s1", "start": 10, "end": 25}],
             "dialogue_units": [unit]}
    base = graph.build_movie_graph([block], [unit], source_sha256=SOURCE, source_duration=4000)
    intervals, frames, observations = [], [], []
    for i, t in enumerate((1000, 3000), 2):
        iid = "i" + str(i)
        ids = ["f" + str(i) + "-1", "f" + str(i) + "-2"]
        intervals.append({"id": iid, "event_id": "e" + str(i), "source_id": "s" + str(i),
                          "start": t, "end": t+20, "source_sha256": SOURCE,
                          "source_interval_kind": "vad_safe_visual_subinterval",
                          "dialogue_boundary_evidence": {"status": "measured",
                              "safe_intervals": [{"start": t, "end": t+20}]}})
        for j, fid in enumerate(ids):
            frames.append({"id": fid, "time": t+1+j*17, "source_sha256": SOURCE,
                           "frame_sha256": str(i+j)*64})
        observations.append({"interval_id": iid, "source_sha256": SOURCE,
                             "frame_ids": ids, "kind": "reaction",
                             "description": "Герой обнаруживает ключ"})
    return base, {"intervals": intervals, "canonical_units": [unit],
                  "frames": frames, "observations": observations}


def link(a, b, score):
    return {"from": a["id"], "to": b["id"], "from_evidence": a["evidence_ids"][0],
            "to_evidence": b["evidence_ids"][0], "relation": "callback", "score": score}


def rating(candidate, score, **changes):
    return {"arc_id": candidate["arc_id"], **{k: score for k in review.DIMENSIONS},
            "hook_id": candidate["moment_ids"][0], "payoff_id": candidate["moment_ids"][-1], **changes}


class StoryArcReviewTests(unittest.TestCase):
    def setUp(self):
        self.base, self.inputs = fixture()
        self.graph = graph.extend_with_visual_moments(self.base, **self.inputs)
        self.a, self.b, self.c = self.graph["catalog"]["moments"]
        self.discovery = graph.discovery_packets(self.graph)
        request_id = self.discovery["packets"][0]["payload"]["request_id"]
        self.links = graph.collect_links(self.graph, self.discovery, {
            request_id: {"request_id": request_id, "links": [link(self.a, self.b, 95), link(self.a, self.c, 70)]}})
        self.candidates = arc.plan_arcs(self.graph["catalog"], self.links, disjoint=False)["arcs"]
        self.packet = review.review_packet(self.graph, self.candidates)

    def answer(self, *ratings):
        return {"request_id": self.packet["payload"]["request_id"], "arcs": list(ratings)}

    def test_dialogue_and_visual_in_one_graph_and_arc(self):
        self.assertEqual(len(self.graph["catalog"]["moments"]), 3)
        self.assertNotEqual(self.base["graph_digest"], self.graph["graph_digest"])
        self.assertEqual(self.graph["evidence"][self.b["id"]]["units"], [])
        self.assertEqual(self.graph["evidence"][self.b["id"]]["visual"]["kind"], "reaction")
        self.assertEqual(len(self.links["links"]), 2)
        self.assertEqual(self.candidates[0]["natural_duration_seconds"], 35)
        self.assertEqual(self.candidates[0]["source_span_seconds"], 1010)
        self.assertFalse(self.graph["render_approved"])

    def test_missing_vad_proof_or_conflicting_speech_rejected(self):
        for proof in ({"status": "measured"}, {"status": "unknown", "safe_intervals": [{"start": 1000, "end": 1020}]},
                      {"status": "measured", "safe_intervals": [{"start": 1000, "end": 1020}],
                       "activity_states": [{"start": 1005, "end": 1006, "state": "uncertain"}]}):
            inputs = deepcopy(self.inputs)
            inputs["intervals"][0]["dialogue_boundary_evidence"] = proof
            result = graph.extend_with_visual_moments(self.base, **inputs)
            self.assertEqual(len(result["catalog"]["moments"]), 2)
        inputs = deepcopy(self.inputs)
        inputs["canonical_units"].append({"start": 1005, "end": 1006})
        self.assertEqual(len(graph.extend_with_visual_moments(self.base, **inputs)["catalog"]["moments"]), 2)

    def test_frame_source_scope_and_duplicate_observation(self):
        for changes in ({"source_sha256": "b"*64}, {"time": 3005}, {"frame_sha256": "bad"}):
            inputs = deepcopy(self.inputs)
            inputs["frames"][0].update(changes)
            self.assertEqual(len(graph.extend_with_visual_moments(self.base, **inputs)["catalog"]["moments"]), 2)
        inputs = deepcopy(self.inputs)
        inputs["observations"].append(deepcopy(inputs["observations"][0]))
        self.assertEqual(len(graph.extend_with_visual_moments(self.base, **inputs)["catalog"]["moments"]), 2)

    def test_visual_description_changes_identity(self):
        inputs = deepcopy(self.inputs)
        inputs["observations"][0]["description"] = "Герой закрывает дверь"
        changed = graph.extend_with_visual_moments(self.base, **inputs)
        self.assertNotEqual(changed["catalog"]["catalog_digest"], self.graph["catalog"]["catalog_digest"])

    def test_whole_arc_review_changes_batch_selection(self):
        self.assertEqual(len(self.candidates), 2)
        self.assertEqual(len(arc.plan_arcs(self.graph["catalog"], self.links)["arcs"]), 1)
        result = review.select_ranked_arcs(self.graph, self.candidates, self.packet,
                    self.answer(rating(self.candidates[0], 40), rating(self.candidates[1], 95)))
        self.assertEqual(result["arcs"][0]["arc_id"], self.candidates[1]["arc_id"])
        self.assertEqual(result["arcs"][0]["editorial_rank_score"], 95)
        self.assertEqual(len(result["arcs"]), 1)
        self.assertEqual(result["reviewed_candidate_count"], 2)
        self.assertFalse(result["retention_measured"])

    def test_missing_review_falls_back_to_link_score(self):
        result = review.select_ranked_arcs(self.graph, self.candidates, self.packet, None)
        self.assertEqual(result["arcs"][0]["arc_id"], self.candidates[0]["arc_id"])
        self.assertEqual(result["arcs"][0]["editorial_rank_origin"], "editorial_link_estimate")
        self.assertIsNone(result["arcs"][0]["whole_arc_review"])

    def test_optional_review_response_binds_exact_moment_sequence(self):
        candidate = self.candidates[0]
        row = {"moment_ids": list(candidate["moment_ids"]),
               **{key: 90 for key in review.DIMENSIONS},
               "hook_id": candidate["moment_ids"][0],
               "payoff_id": candidate["moment_ids"][-1]}
        bound = review.bind_review_response(self.packet, {"arcs": [row, {
            **row, "moment_ids": ["invented"]}]})
        self.assertEqual(len(bound["arcs"]), 1)
        self.assertEqual(bound["arcs"][0]["arc_id"], candidate["arc_id"])
        selected = review.select_ranked_arcs(self.graph, self.candidates, self.packet, bound)
        self.assertEqual(selected["reviewed_candidate_count"], 1)

    def test_invalid_reviews_and_missing_anchor_penalties(self):
        r = review.rank_review(self.packet, self.answer(rating(self.candidates[0], 90, hook_id="invented"),
                                                       rating(self.candidates[1], True)))
        self.assertEqual(r["scores"], {})
        self.assertEqual(r["rejected"], 2)
        r = review.rank_review(self.packet, self.answer(rating(self.candidates[0], 90, hook_id="", payoff_id="")))
        score = r["scores"][self.candidates[0]["arc_id"]]
        self.assertEqual(score["adjusted_dimensions"]["hook"], 45)
        self.assertEqual(score["adjusted_dimensions"]["payoff"], 45)
        self.assertLess(score["score"], 90)

    def test_duplicate_and_stale_review_ignored(self):
        row = rating(self.candidates[0], 90)
        self.assertEqual(review.rank_review(self.packet, self.answer(row, row))["scores"], {})
        self.assertEqual(review.rank_review(self.packet, {**self.answer(row), "request_id": "stale"})["scores"], {})
        tampered = deepcopy(self.packet)
        tampered["payload"]["arcs"][0]["moments"][0]["start"] += 1
        with self.assertRaisesRegex(ValueError, "invalid_packet"):
            review.rank_review(tampered, self.answer(row))

    def test_review_packet_scope_and_interval_exclusion(self):
        bad = deepcopy(self.candidates[0])
        bad["selected_source_intervals"][0]["end"] += 1
        self.assertEqual(review.review_packet(self.graph, [bad])["payload"]["arcs"], [])
        self.assertEqual(review.review_packet(self.graph, self.candidates, max_bytes=100)["payload"]["arcs"], [])
        result = review.select_ranked_arcs(self.graph, self.candidates,
                    excluded_intervals=[{"start": 1005, "end": 1006}])
        self.assertEqual(result["arcs"][0]["arc_id"], self.candidates[1]["arc_id"])
        with self.assertRaisesRegex(ValueError, "review_graph_mismatch"):
            review.select_ranked_arcs(self.base, self.candidates, self.packet, None)


    def test_malformed_optional_review_does_not_bind_after_filtering_ids(self):
        candidate = self.candidates[0]
        ids = candidate["moment_ids"]
        row = {"moment_ids": [ids[0], [], *ids[1:]], **{key: 90 for key in review.DIMENSIONS},
               "hook_id": ids[0], "payoff_id": ids[-1]}
        self.assertEqual(review.bind_review_response(self.packet, {"arcs": [row]})["arcs"], [])
        self.assertIsNone(review.bind_review_response(self.packet, {"arcs": 123}))
        result = review.rank_review(self.packet, self.answer(rating(candidate, 90, arc_type=[])))
        self.assertEqual(result["scores"], {})
        self.assertEqual(result["rejected"], 1)


if __name__ == "__main__":
    unittest.main()
