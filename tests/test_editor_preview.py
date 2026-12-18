import copy
import unittest

from studio import editor_preview as e


class EditorPreviewTests(unittest.TestCase):
    def fixture(self):
        manifest={"source_sha256":"source","duration":120.,"audio_ordinal":1}
        source={"id":"wide","start_frame":300,"end_frame":390,"intent":"inspect","view":"source"}
        crop={**source,"id":"crop","view":"compare","center_x":.7,"center_y":.5}
        plan={"version":e.VERSION,"source_sha256":"source","audio_ordinal":1,"shots":[source,crop]}
        return manifest,plan

    def test_alternatives_can_overlap_without_story_or_asr(self):
        m,p=self.fixture()
        result=e.validate_plan(m,p,6)
        self.assertEqual(result["status"],"DRAFT_PREVIEW_ONLY")
        self.assertEqual(result["total_frames"],180)
        self.assertEqual(result["production_admission"],"NOT_RUN")
        self.assertEqual(e.sample_frames(7,6),[0,6])

    def test_invalid_source_and_raw_filter_fields(self):
        m,p=self.fixture()
        bad=copy.deepcopy(p);bad["audio_ordinal"]=0
        with self.assertRaisesRegex(ValueError,"source_binding"):e.validate_plan(m,bad)
        bad=copy.deepcopy(p);bad["shots"][1]["filter"]="hflip"
        with self.assertRaisesRegex(ValueError,"shot_fields"):e.validate_plan(m,bad)
        bad=copy.deepcopy(p);bad["shots"][0]["center_x"]=.5
        with self.assertRaisesRegex(ValueError,"source_view_fields"):e.validate_plan(m,bad)

    def test_budget_and_invalid_trajectory(self):
        m,p=self.fixture()
        bad=copy.deepcopy(p);bad["shots"][0]["end_frame"]=1000
        with self.assertRaisesRegex(ValueError,"interval"):e.validate_plan(m,bad)
        bad=copy.deepcopy(p);bad["shots"][1]["crop_keyframes"]=[
            {"frame":0,"center_x":.7,"center_y":.5},{"frame":89,"center_x":1.1,"center_y":.5}]
        with self.assertRaises(ValueError):e.validate_plan(m,bad)
        bad=copy.deepcopy(p);bad["shots"]=[{**p["shots"][0],"id":f"s{i}",
            "start_frame":0,"end_frame":360} for i in range(6)]
        with self.assertRaisesRegex(ValueError,"budget"):e.validate_plan(m,bad,30)


if __name__=="__main__":
    unittest.main()
