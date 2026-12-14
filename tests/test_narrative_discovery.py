import unittest
from studio import narrative_discovery as n

def row(id,start,tags=()):
    return {"event_id":id,"moment_ids":[id],"source_start":start,"source_end":start+15,
            "duration_max":15,"semantic":{"cue_tags":list(tags)}}

def edge(a,b,score=.8):
    return {"event_ids":[a,b],"semantic_retrieval_score":score,"retrieval_terms":[]}

class NarrativeDiscoveryTests(unittest.TestCase):
    def test_chain_has_three_exact_events_and_no_approval(self):
        index={"rows":[row("a",0,["deception"]),row("b",400),row("c",900,["revelation"])]}
        result=n.build_chains(index,[edge("a","b"),edge("b","c")])
        self.assertEqual(result[0]["event_ids"],["a","b","c"])
        self.assertEqual(result[0]["narrative_lens"],"revelation")
        self.assertEqual(result[0]["semantic_status"],"UNCONFIRMED")
    def test_weak_or_reversed_links_do_not_create_chain(self):
        index={"rows":[row("a",0),row("b",400),row("c",900)]}
        self.assertEqual(n.build_chains(index,[edge("a","b"),edge("b","c",.2)]),[])
        self.assertEqual(n.build_chains(index,[edge("b","a"),edge("b","c")]),[])
    def test_contiguous_chain_not_promoted(self):
        index={"rows":[row("a",0),row("b",15),row("c",30)]}
        self.assertEqual(n.build_chains(index,[edge("a","b"),edge("b","c")]),[])
    def test_distinct_lenses_and_bounded_selection(self):
        index={"rows":[row("a",0,["humor"]),row("b",400),row("c",900,["surprise"]),
                       row("d",1000,["escape"]),row("e",1500),row("f",2000,["pursuit"])]}
        result=n.build_chains(index,[edge("a","b"),edge("b","c"),edge("d","e"),edge("e","f")],limit=2)
        self.assertEqual(len(result),2)
        self.assertEqual({r["narrative_lens"] for r in result},{"comedy_reaction","action_consequence"})
    def test_capacity_is_not_source_span(self):
        index={"rows":[{**row("a",0),"duration_max":5},{**row("b",400),"duration_max":5},
                       {**row("c",900),"duration_max":5}]}
        self.assertEqual(n.build_chains(index,[edge("a","b"),edge("b","c")]),[])

if __name__=="__main__":
    unittest.main()
