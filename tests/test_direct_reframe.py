import copy
import unittest
from studio import direct_reframe as r


class DirectReframeTests(unittest.TestCase):
    def shot(self):
        return {"start_frame":300,"end_frame":391,"center_x":.30,"center_y":.5,
                "crop_keyframes":[{"frame":0,"center_x":.30,"center_y":.5},
                                  {"frame":90,"center_x":.65,"center_y":.5}]}

    def test_interpolation_is_shot_local(self):
        shot=self.shot()
        self.assertAlmostEqual(r.center_at(shot,45)[0],.475)
        self.assertEqual(r.center_at(shot,90),(.65,.5))
        self.assertIn("floor(t*30+0.5)",r.crop_filter(shot))
        bad=copy.deepcopy(shot);bad["crop_keyframes"][-1]["frame"]=89
        with self.assertRaisesRegex(ValueError,"endpoints"):
            r.keyframes(bad)

    def test_approval_checks_every_sample_and_actual_crop(self):
        shot=self.shot()
        m={"width":1920,"height":1080}
        clip={"shots":[shot]}
        preview={"key":"key","pages":[{"samples":[{"shot":0,"source_frame":300},
                                                   {"shot":0,"source_frame":390}]}]}
        def sample(f,x):
            return {"shot":0,"source_frame":f,"composition":"CLEAR","evidence":"observed selected subject",
                    "targets":[{"subject":"face","box":{"x":x,"y":.3,"w":.10,"h":.25}}]}
        review={"version":r.VERSION,"preview_key":"key","preview_sha256":"sha",
                "all_pages_reviewed":True,"reviewer_mode":"self_review",
                "samples":[sample(300,.25),sample(390,.60)]}
        result=r.validate_review(m,clip,preview,review,"sha")
        self.assertEqual(result["status"],"SAMPLED_TARGETS_CONTAINED")
        self.assertEqual(result["continuous_motion_acceptance"],"NOT_RUN")
        with self.assertRaisesRegex(ValueError,"binding"):
            r.validate_review(m,clip,preview,review,"changed")
        bad=copy.deepcopy(review);bad["samples"].pop()
        with self.assertRaisesRegex(ValueError,"coverage"):
            r.validate_review(m,clip,preview,bad,"sha")
        bad=copy.deepcopy(review);bad["samples"][1]=sample(390,.25)
        with self.assertRaisesRegex(ValueError,"target_clipped"):
            r.validate_review(m,clip,preview,bad,"sha")
        static={**shot};static.pop("crop_keyframes")
        with self.assertRaisesRegex(ValueError,"target_clipped"):
            r.validate_review(m,{"shots":[static]},preview,review,"sha")

    def test_punch_zoom_uses_tighter_containment(self):
        shot=self.shot()
        box={"x":.157,"y":.3,"w":.1,"h":.2}
        self.assertTrue(r.check_box(box,r.visible_rect(shot,0,1920,1080)))
        shot.update(punch_zoom=1.08,punch_zoom_reason="Reaction emphasis")
        self.assertFalse(r.check_box(box,r.visible_rect(shot,0,1920,1080)))
        self.assertEqual(r.scale_geometry(shot),(1168,2074))
        shot.pop("punch_zoom_reason")
        with self.assertRaisesRegex(ValueError,"reason_required"):
            r.zoom_factor(shot)

    def test_wide_subject_cannot_fit(self):
        shot=self.shot()
        rect=r.visible_rect(shot,0,1920,1080)
        self.assertFalse(r.check_box({"x":.1,"y":.2,"w":.6,"h":.4},rect))


if __name__=="__main__":
    unittest.main()
