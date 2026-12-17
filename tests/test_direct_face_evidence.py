import copy
import unittest

from studio import direct_face_evidence as f


class IndependentFaceTests(unittest.TestCase):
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
