import copy
import unittest

from studio import codex_production as c


class CodexProductionContractTests(unittest.TestCase):
    def setUp(self):
        self.m={"source_sha256":"a"*64,"duration":200.0,"audio_ordinal":1}
        self.words=[{"word_id":f"w{i}","w":"слово","s":t,"e":t+.2}
                    for i,t in enumerate((1.,4.,15.,29.,41.,44.,55.,69.))]
        def clip(cid,offset):
            return {"id":cid,"title":"Title","story":"Source story","duration_reason":"Natural payoff",
                    "story_type":"dialogue","beats":{role:{"source_frame":int((offset+t)*30),
                         "reason":"observed","word_ids":[f"w{i+(4 if offset else 0)}"]}
                         for i,(role,t) in enumerate(zip(c.BEATS,(1,4,15,29)))},
                    "shots":[{"start_frame":offset*30,"end_frame":offset*30+960,
                              "center_x":.5,"center_y":.5,"intent":"reaction","framing_evidence":"frame at start"}]}
        self.edl={"version":c.VERSION,"source_sha256":self.m["source_sha256"],
                  "manifest_digest":c.digest(self.m),"speech_digest":c.digest(self.words),
                  "audio_ordinal":1,"clips":[clip("c1",0),clip("c2",40)]}

    def check(self,edl=None):
        return c.validate_edl(self.m,edl or self.edl,self.words,expected_count=2)

    def test_story_edit_rejects_contiguous_or_near_contiguous_scene(self):
        clip=copy.deepcopy(self.edl["clips"][0])
        with self.assertRaisesRegex(ValueError,"single_episode"):
            c.validate_story_edit(clip)
        shot=clip["shots"][0]
        clip["shots"]=[{**shot,"end_frame":450},{**shot,"start_frame":451}]
        with self.assertRaisesRegex(ValueError,"single_episode"):
            c.validate_story_edit(clip)

    def test_story_edit_requires_substantial_separate_hook_and_payoff(self):
        clip=copy.deepcopy(self.edl["clips"][0]); shot=clip["shots"][0]
        clip["shots"]=[{**shot,"end_frame":450},{**shot,"start_frame":720,"end_frame":1230}]
        clip["beats"]["payoff"]["source_frame"]=900
        with self.assertRaisesRegex(ValueError,"evidence_required"):
            c.validate_story_edit(clip)
        clip["story_edit"]={"policy":c.STORY_EDIT_POLICY,"premise":"promise",
             "cross_episode_payoff":"consequence", "episodes":[
                {"start_frame":0,"end_frame":450,"episode":"promise at home",
                 "function":"hook","connection":"sets conflict","source_evidence":"observed promise"},
                {"start_frame":720,"end_frame":1230,"episode":"consequence at work",
                 "function":"payoff","connection":"reveals consequence","source_evidence":"observed result"}]}
        result=c.validate_story_edit(clip)
        self.assertEqual(result["substantial_episode_count"],2)
        self.assertEqual(result["retained_seconds"],32)
        self.assertEqual(result["omitted_source_seconds"],9)
        self.assertEqual(result["semantic_episode_distinctness"],"REVIEW_REQUIRED")
        clip["beats"]["payoff"]["source_frame"]=420
        with self.assertRaisesRegex(ValueError,"hook_payoff_same_episode"):
            c.validate_story_edit(clip)
        clip["shots"][1]["end_frame"]=750
        with self.assertRaisesRegex(ValueError,"token_insert"):
            c.validate_story_edit(clip)

    def test_exact_frame_count_and_distinct_clips(self):
        report=self.check()
        self.assertEqual(report["status"],"ADMISSIBLE")
        self.assertEqual([x["frames"] for x in report["clips"]],[960,960])
        self.assertEqual(report["editorial_status"],"NOT_RUN")
        mapped=c.map_words(self.edl["clips"][1],self.words)
        self.assertEqual(mapped[0]["word_id"],"w4")
        self.assertEqual((mapped[0]["s"],mapped[0]["source_s"]),(1.,41.))

    def test_reject_stale_source_or_speech(self):
        for key in ("source_sha256","manifest_digest","speech_digest","audio_ordinal"):
            edl=copy.deepcopy(self.edl);edl[key]="stale"
            with self.assertRaises(ValueError): self.check(edl)

    def test_reject_repeated_source_and_unbound_beat(self):
        edl=copy.deepcopy(self.edl)
        edl["clips"][1]["shots"]=copy.deepcopy(edl["clips"][0]["shots"])
        with self.assertRaisesRegex(ValueError,"cross_clip_source_overlap"): self.check(edl)
        edl=copy.deepcopy(self.edl)
        edl["clips"][0]["beats"]["payoff"]["word_ids"]=["w7"]
        with self.assertRaisesRegex(ValueError,"unbound_beat_words"): self.check(edl)

    def test_adjacent_camera_cuts_preserve_words(self):
        edl=copy.deepcopy(self.edl)
        shot=edl["clips"][0]["shots"][0]
        edl["clips"][0]["shots"]=[{**shot,"end_frame":33},{**shot,"start_frame":33}]
        self.check(edl)
        self.assertEqual(len(c.map_words(edl["clips"][0],self.words)),4)
        edl["clips"][0]["shots"][1]["start_frame"]=34
        with self.assertRaisesRegex(ValueError,"cut_splits_source_word"):self.check(edl)

    def test_reject_unverified_correction_and_invalid_crop(self):
        edl=copy.deepcopy(self.edl)
        edl["clips"][0]["caption_corrections"]=[{"word_id":"w0","source_text":"слово",
            "action":"replace","display_text":"другое","evidence":"guess"}]
        with self.assertRaisesRegex(ValueError,"caption_correction_unverified"):self.check(edl)
        edl=copy.deepcopy(self.edl);edl["clips"][0]["shots"][0]["center_x"]=float("nan")
        with self.assertRaisesRegex(ValueError,"invalid_crop_center"):self.check(edl)

    def test_review_never_publishes_and_missing_listening_is_blocked(self):
        review={"output_sha256":"h","full_timeline_reviewed":True,
                "dimensions":{k:{"status":"PASS","evidence":"fixture"} for k in c.DIMENSIONS},
                "defects":[]}
        review["dimensions"].pop("listening")
        missing=c.validate_review("h",32,"PASS",review)
        self.assertEqual(missing["status"],"BLOCKED")
        self.assertEqual(missing["dimensions"]["caption"],"NOT_RUN")
        self.assertEqual(missing["declared_dimensions"]["caption"],"PASS")
        self.assertEqual(missing["caption_semantic_review"],"NOT_RUN")
        review["dimensions"]["listening"]={"status":"PASS","evidence":"fixture"}
        r=c.validate_review("h",32,"PASS",review)
        self.assertEqual(r["status"],"REVIEW_ACCEPTED")
        self.assertFalse(r["published"]);self.assertEqual(r["rights_status"],"NOT_RUN")
        self.assertEqual(c.validate_review("h",32,"BLOCKED",review)["status"],"BLOCKED")
        with self.assertRaisesRegex(ValueError,"stale_output_review"):c.validate_review("stale",32,"PASS",review)


    def test_explicit_defects_override_contradictory_pass(self):
        review={"output_sha256":"h","full_timeline_reviewed":True,
                "dimensions":{k:{"status":"PASS","evidence":"fixture"} for k in c.DIMENSIONS},
                "defects":[{"kind":"framing","severity":"P1","start":1.0,"end":2.0,"evidence":"face clipped"},
                           {"kind":"audio","severity":"P1","start":2.0,"end":3.0,"evidence":"unintelligible"}]}
        result=c.validate_review("h",32,"PASS",review)
        self.assertEqual(result["status"],"BLOCKED")
        self.assertEqual(result["dimensions"]["visual"],"FAIL")
        self.assertEqual(result["dimensions"]["listening"],"FAIL")
        self.assertEqual(result["dimensions"]["caption"],"NOT_RUN")
        self.assertEqual(result["declared_dimensions"]["visual"],"PASS")


if __name__=="__main__":
    unittest.main()
