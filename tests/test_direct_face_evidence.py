import copy
import unittest

from studio import direct_face_evidence as f


class IndependentFaceTests(unittest.TestCase):
    def test_select_expression_compacts_dense_regular_samples(self):
        frames=set(range(0,660,6))|{659,52,179,311}
        expression=f.select_expression(sorted(frames),660)
        self.assertIn("not(mod(n,6))",expression)
        self.assertIn("eq(n,659)",expression)
        self.assertIn("eq(n,179)",expression)
        self.assertNotIn("eq(n,0)",expression)
        self.assertLess(len(expression),200)

    def fixture(self):
        shot={"start_frame":100,"end_frame":107,"center_x":.5,"center_y":.5}
        clip={"shots":[shot]};m={"source_sha256":"source","width":1920,"height":1080}
        preview={"key":"preview","pages":[{"samples":[{"shot":0,"source_frame":100}]}]}
        box={"x":.45,"y":.3,"w":.1,"h":.3}
        samples=[{"shot":0,"source_frame":100+i,**f.measure(shot,i,1920,1080,[box])}
                 for i in (0,6)]
        evidence={"version":f.VERSION,"preview_key":"preview","source_sha256":"source","samples":samples}
        review={"face_evidence_sha256":"hash","samples":[{"shot":0,"source_frame":100,
                    "composition":"CLEAR","evidence":"selected face","targets":[
                      {"subject":"speaker","kind":"face","face_id":0,"box":box}]}]}
        return m,clip,preview,review,evidence

    def test_measured_face_center_candidate_repairs_wrong_static_center(self):
        m,c,p,r,e=self.fixture()
        box={"x":.73,"y":.3,"w":.1,"h":.3}
        shot=c["shots"][0]
        measured=f.measure(shot,0,m["width"],m["height"],[box])
        self.assertFalse(measured["faces"][0]["contained"])
        candidate=measured["faces"][0]["center_candidate"]
        self.assertAlmostEqual(candidate["center_x"],.78)
        corrected={**shot,"center_x":candidate["center_x"],"center_y":candidate["center_y"]}
        self.assertTrue(f.measure(corrected,0,m["width"],m["height"],[box])["faces"][0]["contained"])
        wide={"x":.1,"y":.2,"w":.7,"h":.4}
        self.assertIsNone(f.center_candidate(shot,[wide],m["width"],m["height"]))

    def test_measured_trajectory_contains_every_sample(self):
        from studio import direct_reframe as r
        shot={"start_frame":100,"end_frame":161,"center_x":.5,"center_y":.5}
        samples=[{"source_frame":100+i,"faces":[{"id":0,"box":{
                  "x":.2+i*.006,"y":.3,"w":.1,"h":.3}}]} for i in range(0,61,6)]
        result=f.trajectory_candidate(shot,samples,1920,1080)
        self.assertEqual(result["status"],"TRAJECTORY_CANDIDATE_REVIEW_REQUIRED")
        self.assertLessEqual(len(result["crop_keyframes"]),r.MAX_KEYS)
        candidate={**shot,**{k:result[k] for k in ("center_x","center_y","crop_keyframes")}}
        for sample in samples:
            rect=r.visible_rect(candidate,sample["source_frame"]-100,1920,1080)
            self.assertTrue(r.check_box(sample["faces"][0]["box"],rect))

    def test_trajectory_rejects_fast_jump_missing_face_and_ambiguity(self):
        shot={"start_frame":100,"end_frame":107,"center_x":.5,"center_y":.5}
        rows=[{"source_frame":100,"faces":[{"id":0,"box":{"x":.1,"y":.3,"w":.1,"h":.3}}]},
              {"source_frame":106,"faces":[{"id":0,"box":{"x":.8,"y":.3,"w":.1,"h":.3}}]}]
        self.assertEqual(f.trajectory_candidate(shot,rows,1920,1080)["reason"],"motion_budget_exceeded")
        rows[1]["faces"].append({"id":1,"box":{"x":.12,"y":.3,"w":.1,"h":.3}})
        self.assertEqual(f.trajectory_candidate(shot,rows,1920,1080)["reason"],"ambiguous_faces_require_selection")
        self.assertEqual(f.trajectory_candidate(shot,rows,1920,1080,{100:[0],106:[1]})["status"],
                         "STATIC_CANDIDATE_REVIEW_REQUIRED")
        rows[1]["faces"]=[]
        self.assertEqual(f.trajectory_candidate(shot,rows,1920,1080)["reason"],"missing_face_detection")

    def test_detector_geometry_not_crop_center_guess(self):
        m,c,p,r,e=self.fixture()
        self.assertEqual(f.validate(m,c,p,r,e,"hash")["selected_face_boxes"],1)
        bad=copy.deepcopy(r);bad["samples"][0]["targets"][0]["box"]={"x":.49,"y":.4,"w":.02,"h":.03}
        with self.assertRaisesRegex(ValueError,"annotation_detector_mismatch"):
            f.validate(m,c,p,bad,e,"hash")

    def test_dense_clipped_face_requires_review_and_cannot_pass_as_face(self):
        m,c,p,r,e=self.fixture()
        box={"x":.7,"y":.3,"w":.1,"h":.3}
        e["samples"][1].update(f.measure(c["shots"][0],6,1920,1080,[box]))
        with self.assertRaisesRegex(ValueError,"dense_face_review_required"):
            f.validate(m,c,p,r,e,"hash")
        r["dense_face_reviews"]=[{"shot":0,"source_frame":106,"composition":"CLEAR",
             "evidence":"face","targets":[{"kind":"face","face_id":0,"subject":"speaker"}]}]
        with self.assertRaisesRegex(ValueError,"independent_face_clipped"):
            f.validate(m,c,p,r,e,"hash")

    def test_missing_detection_is_not_face_approval(self):
        m,c,p,r,e=self.fixture()
        e["samples"][0].update(f.measure(c["shots"][0],0,1920,1080,[]))
        with self.assertRaisesRegex(ValueError,"independent_face_id_required"):
            f.validate(m,c,p,r,e,"hash")
        with self.assertRaisesRegex(ValueError,"face_evidence_binding"):
            f.validate(m,c,p,r,e,"changed")


if __name__=="__main__":
    unittest.main()
