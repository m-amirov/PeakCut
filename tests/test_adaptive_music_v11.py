import unittest
from studio import adaptive_music as m

class AdaptiveMusicV11Tests(unittest.TestCase):
    def analysis(self,peak=50,track=90):
        return {"duration":track,"structure":{"climax":{"peak_time":peak}}}
    def test_actual_payoff_and_intro_delay(self):
        plan={"segments":[{"visual_role":"payoff","timeline_in":22}]}
        a=m.alignment(self.analysis(),40,plan=plan,delay=8)
        self.assertEqual(a["target_montage_time"],22)
        self.assertEqual(a["music_start_offset"],36)
        self.assertEqual(a["alignment_error_seconds"],0)
        self.assertEqual(a["music_content_duration"],32)
    def test_payoff_before_music_start_is_not_aligned(self):
        a=m.alignment(self.analysis(),40,plan={"segments":[{"visual_role":"payoff","timeline_in":2}]},delay=8)
        self.assertTrue(a["target_before_music_start"])
        self.assertEqual(a["target_montage_time"],2)
        self.assertGreater(a["alignment_error_seconds"],0)

    def test_clamped_peak_reports_error(self):
        a=m.alignment(self.analysis(5),40)
        self.assertEqual(a["music_start_offset"],0)
        self.assertNotEqual(a["alignment_error_seconds"],0)
    def test_invalid_or_short_music(self):
        self.assertEqual(m.alignment(self.analysis(float("nan")),40)["status"],"NOT_AVAILABLE")
        self.assertEqual(m.alignment(self.analysis(5,10),40)["status"],"NOT_AVAILABLE")
    def test_replacement_marker_error_includes_delay(self):
        self.assertEqual(m.marker_alignment(20,15,10,3),60.)
        self.assertEqual(m.marker_alignment(20,13,10,3),0.)
        self.assertIsNone(m.marker_alignment(20,2,10,3))

if __name__=="__main__":
    unittest.main()
