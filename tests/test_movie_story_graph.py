import unittest
from copy import deepcopy
from studio import movie_story_graph as g, story_arc_intelligence as arc

SOURCE = "a" * 64


def unit(i, start, end, text="Машина исчезла загадочно", complete=True):
    return {"id": i, "start": start, "end": end, "text": text, "complete": complete}


def block(i, units, intervals=None):
    return {"id": "block-" + i, "source_event_id": i, "source_connected": True,
            "dialogue_units": units, "source_intervals": intervals if intervals is not None else
            [{"source_id": "shot-" + i, "start": units[0]["start"], "end": units[-1]["end"]}]}


def graph(blocks, units=None):
    return g.build_movie_graph(blocks, units if units is not None else [u for b in blocks for u in b["dialogue_units"]],
                               source_sha256=SOURCE, source_duration=4000)


def link(a, b, **overrides):
    return {"from": a["id"], "to": b["id"], "from_evidence": a["evidence_ids"][0],
            "to_evidence": b["evidence_ids"][0], "relation": "callback", "score": 90, **overrides}


class MovieGraphTests(unittest.TestCase):
    def setUp(self):
        self.blocks = [block("a", [unit("u1", 10, 25)]), block("b", [unit("u2", 2000, 2020)]),
                       block("c", [unit("u3", 3500, 3520)])]
        self.graph = graph(self.blocks)
        self.discovery = g.discovery_packets(self.graph)
        self.packet = self.discovery["packets"][0]["payload"]
        self.a, self.b, self.c = self.graph["catalog"]["moments"]

    def review(self, *links, **changes):
        rid = self.packet["request_id"]
        return g.collect_links(self.graph, self.discovery, {rid: {"request_id": rid, "links": list(links), **changes}})

    def test_graph_deterministic_and_text_bound(self):
        self.assertEqual(self.graph, graph(list(reversed(self.blocks))))
        changed = deepcopy(self.blocks)
        changed[0]["dialogue_units"][0]["text"] = "Иной смысл"
        self.assertNotEqual(graph(changed)["catalog"]["catalog_digest"], self.graph["catalog"]["catalog_digest"])
        self.assertFalse(self.graph["render_approved"])

    def test_cross_movie_mock_to_candidate(self):
        review = self.review(link(self.a, self.b))
        result = arc.plan_arcs(self.graph["catalog"], review)
        self.assertEqual(result["arcs"][0]["natural_duration_seconds"], 35)
        self.assertEqual(result["arcs"][0]["source_span_seconds"], 2010)
        self.assertFalse(result["render_verified"])

    def test_partial_and_uncovered_speech_rejected(self):
        a, b = unit("a", 10, 15), unit("b", 16, 22)
        incomplete = unit("x", 14, 17, complete=False)
        self.assertEqual(graph([block("e", [a, b])], [a, b, incomplete])["catalog"]["moments"], [])
        self.assertEqual(graph([block("e", [a], [{"source_id": "s", "start": 10, "end": 12}])])["catalog"]["moments"], [])
        self.assertEqual(graph([block("e", [a])], [{**a, "text": "changed"}])["catalog"]["moments"], [])

    def test_conflicting_units_rejected(self):
        a = unit("a", 10, 15)
        with self.assertRaisesRegex(ValueError, "conflicting_canonical_units"):
            graph([block("e", [a])], [a, {**a, "end": 16}])

    def test_no_bridge_over_large_gap_inside_moment(self):
        rows = graph([block("e", [unit("a", 10, 15), unit("b", 25, 30)])])["catalog"]["moments"]
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["end"] - r["start"] == 5 for r in rows))

    def test_payload_limit_does_not_truncate_utterance(self):
        d = g.discovery_packets(self.graph, max_bytes=100)
        self.assertEqual(d["packets"], [])
        self.assertEqual(len(d["oversized_moment_ids"]), 3)
        self.assertEqual(d["covered_moment_count"], 0)
        self.assertEqual(self.packet["moments"][0]["units"][0]["text"], "Машина исчезла загадочно")

    def test_stratified_packets_and_limit(self):
        d = g.discovery_packets(self.graph, max_packets=1, max_moments=2)
        self.assertEqual(d["covered_moment_count"], 2)
        self.assertTrue(d["packet_limit_reached"])
        self.assertEqual(d["provider_calls"], 0)
        self.assertEqual(len(d["uncovered_moment_ids"]), 1)

    def test_packets_do_not_spend_story_link_slots_on_duplicate_event_moments(self):
        rows = graph([
            block("a", [unit("u1", 10, 15), unit("u2", 25, 30)]),
            block("b", [unit("u3", 2000, 2020)]),
            block("c", [unit("u4", 3500, 3520)]),
            block("d", [unit("u5", 3800, 3820)]),
        ])
        packet = g.discovery_packets(rows, max_packets=1, max_moments=4, max_bytes=14000)["packets"][0]
        event_ids = [moment["event_id"] for moment in packet["payload"]["moments"]]
        self.assertEqual(len(event_ids), len(set(event_ids)))

    def test_unknown_wrong_packet_reverse_and_invalid_scores(self):
        rows = [link(self.a, self.b, to="invented"), link(self.b, self.a),
                link(self.a, self.c, score=True), link(self.b, self.c, to_evidence="invented")]
        review = self.review(*rows)
        self.assertEqual(review["rejected_links"], 4)
        self.assertEqual(review["links"], [])
        self.assertEqual(self.review(link(self.a, self.b), request_id="stale")["responded_packets"], 0)
        self.assertEqual(self.review(link(self.a, self.b), link(self.a, self.b))["rejected_links"], 2)

    def test_packet_scope_and_integrity(self):
        d = g.discovery_packets(self.graph, max_packets=1, max_moments=2)
        p = d["packets"][0]["payload"]
        rid = p["request_id"]
        present = {r["id"] for r in p["moments"]}
        missing = next(r for r in (self.a, self.b, self.c) if r["id"] not in present)
        r = g.collect_links(self.graph, d, {rid: {"request_id": rid, "links": [link(self.a, missing)]}})
        self.assertEqual(r["links"], [])
        p["moments"][0]["units"][0]["text"] = "tampered"
        with self.assertRaisesRegex(ValueError, "invalid_packet_digest"):
            g.collect_links(self.graph, d, {})

    def test_cross_packet_conflict_is_not_a_valid_connection(self):
        d = deepcopy(self.discovery)
        second = deepcopy(d["packets"][0])
        p = second["payload"]
        p["moments"] = list(reversed(p["moments"]))
        p["request_id"] = "links-" + arc._digest([{k: v for k, v in p.items() if k != "request_id"}, second["schema"]])[:24]
        d["packets"].append(second)
        rid1, rid2 = self.packet["request_id"], p["request_id"]
        result = g.collect_links(self.graph, d, {
            rid1: {"request_id": rid1, "links": [link(self.a, self.b)]},
            rid2: {"request_id": rid2, "links": [link(self.a, self.b, relation="contrast")]}})
        self.assertEqual(result["conflicting_links"], 1)
        self.assertEqual(result["links"], [])

    def test_no_response_no_invented_link(self):
        review = g.collect_links(self.graph, self.discovery, {})
        self.assertEqual(review["status"], "NO_LINK_EVIDENCE")
        self.assertEqual(arc.plan_arcs(self.graph["catalog"], review)["arcs"], [])

    def test_global_probe_reaches_sparse_late_regions_without_shared_words(self):
        index = {"source_duration": 8000., "index_digest": "fixture",
                 "rows": [{"event_id": name, "moment_ids": [name], "source_start": start,
                           "source_end": start+20., "retrieval_terms": [name]}
                          for name,start in (("early",0.),("middle",4000.),("late",7800.))]}
        result=g.discover_concepts(index,max_concepts=3)
        self.assertTrue(any(row["event_ids"] == ["early","late"] for row in result["concepts"]))
        self.assertTrue(all(row["retrieval_origin"] == "temporal_coverage_probe"
                            and row["semantic_status"] == "UNCONFIRMED" for row in result["concepts"]))

    def test_sparse_single_region_keeps_disjoint_nonlexical_probe(self):
        index = {"source_duration": 8000., "index_digest": "fixture",
                 "rows": [{"event_id": name, "moment_ids": [name],
                           "source_start": start, "source_end": start+20.,
                           "retrieval_terms": [name]}
                          for name, start in (("setup", 10.), ("payoff", 500.))]}
        result = g.discover_concepts(index, max_concepts=1)
        self.assertEqual(len(result["concepts"]), 1)
        self.assertEqual(result["concepts"][0]["event_ids"], ["setup", "payoff"])
        self.assertEqual(result["concepts"][0]["semantic_status"], "UNCONFIRMED")

    def test_dense_retrieval_reaches_nonlexical_related_event(self):
        index = {"source_duration": 2000., "index_digest": "dense-fixture",
                 "semantic_neighbors": {"a": {"b": .94}},
                 "rows": [{"event_id": name, "moment_ids": [name], "source_start": start,
                           "source_end": start+20., "retrieval_terms": [name]}
                          for name, start in (("a",0.),("b",900.),("c",1800.))]}
        result = g.discover_concepts(index, max_concepts=1)
        self.assertEqual(result["concepts"][0]["event_ids"], ["a","b"])
        self.assertEqual(result["concepts"][0]["retrieval_origin"], "hybrid_semantic_retrieval")
        self.assertEqual(result["concepts"][0]["semantic_status"], "UNCONFIRMED")

    def test_nonlexical_quota_survives_generic_word_matches(self):
        rows = [{"event_id": "generic"+str(i), "moment_ids": ["g"+str(i)],
                 "source_start": float(i*100), "source_end": float(i*100+20),
                 "retrieval_terms": ["common"]} for i in range(8)]
        rows += [{"event_id": name, "moment_ids": [name], "source_start": start,
                  "source_end": start+20., "retrieval_terms": [name]}
                 for name, start in (("setup",850.),("payoff",950.))]
        index = {"source_duration": 1000., "index_digest": "quota-fixture",
                 "semantic_neighbors": {"setup": {"payoff": .7}}, "rows": rows}
        concepts = g.discover_concepts(index, max_concepts=4)["concepts"]
        self.assertEqual(len(concepts), 4)
        self.assertTrue(any(row["event_ids"] == ["setup","payoff"] and
                            row["semantic_status"] == "UNCONFIRMED" for row in concepts))

    def test_hybrid_packet_keeps_exact_units_and_budget(self):
        built = graph([block("a", [unit("u1", 10, 25, "The car was stolen")]),
                       block("b", [unit("u2", 2000, 2020, "Вернули машину владельцу")]),
                       block("c", [unit("u3", 3500, 3520, "Погода солнечная")])])
        def encode(chunks):
            return [[0.,1.] if "Погода" in chunk else [1.,0.] for chunk in chunks]
        detail = g.hierarchical_discovery_packets(
            built, max_concepts=1, max_packets=1, max_moments=2,
            max_bytes=14000, max_total_bytes=14000, encode=encode)
        self.assertEqual(detail["semantic_index"]["semantic_understanding"]["mode"], "HYBRID_DENSE")
        self.assertEqual(detail["concepts"][0]["event_ids"], ["a","b"])
        self.assertLessEqual(detail["detail_packet_bytes"], 14000)
        packet = detail["packets"][0]["payload"]
        for moment in packet["moments"]:
            self.assertEqual(moment["units"], built["evidence"][moment["id"]]["units"])
        self.assertEqual(g.collect_links(built, detail, {})["links"], [])

    def test_narrative_chain_enters_exact_bounded_production_packet(self):
        built = graph([block("a", [unit("u1", 10, 25, "He concealed the secret")]),
                       block("b", [unit("u2", 900, 915, "A clue appeared")]),
                       block("c", [unit("u3", 1800, 1815, "The truth was revealed")])])
        detail = g.hierarchical_discovery_packets(
            built, max_concepts=8, max_packets=2, max_moments=3,
            max_bytes=14000, max_total_bytes=28000,
            encode=lambda chunks: [[1., 0.] for _ in chunks])
        chains = [p for p in detail["packets"] if p["payload"]["concept"].get(
            "retrieval_origin") == "narrative_chain_v3"]
        self.assertTrue(chains)
        self.assertEqual([m["event_id"] for m in chains[0]["payload"]["moments"]], ["a","b","c"])
        self.assertEqual(detail["packet_capacity"][chains[0]["payload"]["request_id"]]["witness_duration_seconds"],45.)
        self.assertEqual(g.collect_links(built, detail, {})["links"], [])
        self.assertLessEqual(detail["detail_packet_bytes"],28000)

    def test_hierarchical_packets_keep_complete_dialogue_and_bound_coverage(self):
        result = g.hierarchical_discovery_packets(
            self.graph, max_concepts=4, max_packets=2, max_moments=2, max_bytes=14000)
        self.assertGreaterEqual(len(result["packets"]), 2)
        self.assertEqual(result["semantic_index"]["semantic_proof"], "NOT_PROVIDED")
        self.assertEqual(result["semantic_index"]["coverage"], "FULL_SOURCE_EVENT_INDEX")
        for packet in result["packets"]:
            self.assertTrue(packet["complete_dialogue_rows"])
            for moment in packet["payload"]["moments"]:
                for unit in moment.get("units") or []:
                    self.assertTrue(unit["complete"])
                    self.assertNotIn("...", unit["text"])


if __name__ == "__main__":
    unittest.main()
