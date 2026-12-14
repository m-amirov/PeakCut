import unittest
from studio import semantic_movie_understanding as s


class SemanticMovieTests(unittest.TestCase):
    def graph(self):
        a = {"id":"u1", "start":0., "end":15., "text":"I promise to recover the stolen car.", "complete":True}
        b = {"id":"u2", "start":900., "end":920., "text":"Он вернул машину, разоблачив обман.", "complete":True}
        return {"graph_digest":"fixture", "catalog":{"moments":[
            {"id":"m1", "event_id":"a"}, {"id":"m1-alt", "event_id":"a"},
            {"id":"m2", "event_id":"b"}, {"id":"m3", "event_id":"c"}]},
            "evidence":{"m1":{"units":[a]}, "m1-alt":{"units":[a]},
                        "m2":{"units":[b]},
                        "m3":{"units":[], "visual":{"description":"A chase", "verified_frame_ids":["f1"]}}}}

    def rows(self):
        return [{"event_id":v, "moment_ids":[v]} for v in ("a","b","c","missing")]

    def test_exact_unit_dedup_and_visual_provenance(self):
        profiles, docs = s.event_documents(self.graph(), self.rows())
        self.assertEqual(profiles["a"]["canonical_unit_count"], 1)
        self.assertIn("promise", profiles["a"]["cue_tags"])
        self.assertEqual(profiles["c"]["verified_visual_frame_count"], 1)
        self.assertEqual(profiles["missing"]["status"], "INDEX_ONLY")
        self.assertNotIn("missing", docs)

    def test_unverified_visual_description_is_not_indexed(self):
        graph=self.graph()
        graph["evidence"]["m3"]["visual"]["verified_frame_ids"]=[]
        profiles, docs=s.event_documents(graph,self.rows())
        self.assertNotIn("c",docs)
        self.assertEqual(profiles["c"]["verified_visual_frame_count"],0)

    def test_dense_cross_language_no_common_words(self):
        def encode(chunks):
            return [[1.,0.] if "car" in c or "машину" in c else [0.,1.] for c in chunks]
        profiles, neighbors, report=s.build_features(self.graph(),self.rows(),encode=encode)
        self.assertEqual(report["status"],"LOCAL_EMBEDDINGS")
        self.assertGreater(neighbors["a"]["b"],.95)
        self.assertNotIn("c",neighbors["a"])
        hint=s.pair_hint({"event_id":"a","semantic":profiles["a"]},
                         {"event_id":"b","semantic":profiles["b"]},neighbors)
        self.assertEqual(hint["semantic_status"],"UNCONFIRMED")
        self.assertGreater(hint["score"],.95)

    def test_structured_complementary_cues_need_anchor(self):
        a={"event_id":"a","semantic":{"cue_tags":["promise"],"characters":["alex"]}}
        b={"event_id":"b","semantic":{"cue_tags":["consequence"],"characters":["alex"]}}
        self.assertIn("setup_payoff",s.pair_hint(a,b,{})["relation_hints"])
        b["semantic"]["characters"]=["other"]
        self.assertEqual(s.pair_hint(a,b,{})["score"],0.)

    def test_optional_encoder_failure_is_explicit(self):
        def fail(_):
            raise RuntimeError("offline")
        _, neighbors, report=s.build_features(self.graph(),self.rows(),encode=fail)
        self.assertEqual(neighbors,{})
        self.assertEqual(report["mode"],"STRUCTURED_HINTS_ONLY")
        self.assertEqual(report["status"],"ENCODER_UNAVAILABLE")

    def test_invalid_vectors_rejected(self):
        _, report=s.dense_neighbors({"a":["x"]},encode=lambda _: [[float("nan")]])
        self.assertEqual(report["status"],"ENCODER_UNAVAILABLE")

    def test_neighbor_bound_and_no_self(self):
        docs={str(i):[str(i)] for i in range(20)}
        neighbors, report=s.dense_neighbors(docs,encode=lambda xs:[[1.,0.] for _ in xs])
        self.assertEqual(report["status"],"LOCAL_EMBEDDINGS")
        self.assertTrue(all(k not in v and len(v)<=s.MAX_NEIGHBORS for k,v in neighbors.items()))


if __name__ == "__main__":
    unittest.main()
