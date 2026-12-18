import unittest

from studio import direct_finishing as f


class DirectFinishingTests(unittest.TestCase):
    def test_default_and_off(self):
        self.assertTrue(any(x.startswith("eq=") for x in f.filters({})))
        self.assertTrue(any(x.startswith("unsharp=") for x in f.filters({})))
        self.assertEqual(f.filters({"visual_finish":{"preset":"off"}}),[])
        self.assertNotIn("hflip",f.filters({}))

    def test_mirror_requires_explicit_review(self):
        shot={"visual_finish":{"mirror":True}}
        with self.assertRaisesRegex(ValueError,"mirror_requires_editorial_review"):
            f.filters(shot)
        shot["visual_finish"].update(mirror_reason="Maintain look direction",
            mirror_review={"source_text_clear":True,"screen_direction_safe":True,
                "character_continuity_safe":True,"asymmetric_details_safe":True})
        self.assertEqual(f.filters(shot)[0],"hflip")
        self.assertEqual(f.report(shot)["stage"],"post_crop_pre_caption")
        shot["visual_finish"]["mirror_review"]["source_text_clear"]=False
        with self.assertRaises(ValueError):
            f.filters(shot)

    def test_reject_raw_filters_and_excess_intensity(self):
        for raw in ({"filter":"hflip"},{"intensity":100},{"sharpen":1},
                    {"mirror":"true"},{"preset":"invalid"},{"sharpen":float("nan")}):
            with self.subTest(raw=raw),self.assertRaises(ValueError):
                f.filters({"visual_finish":raw})


if __name__=="__main__":
    unittest.main()
