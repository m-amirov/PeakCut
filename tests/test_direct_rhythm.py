import unittest

from studio import direct_rhythm as r


class DirectRhythmTests(unittest.TestCase):
    def test_silence_and_transients(self):
        import numpy as np
        samples=np.zeros(4*r.RATE,dtype=np.float32)
        self.assertEqual(r.onsets(samples),[])
        for sec in (1,2,3):
            samples[sec*r.RATE:sec*r.RATE+320]=np.sin(np.arange(320)*.37)
        points=r.onsets(samples)
        for sec in (1,2,3):
            self.assertTrue(any(abs(p["seconds"]-sec)<.05 for p in points))

    def test_offset_candidates_use_actual_markers_no_edl_change(self):
        cuts=[{"seconds":2.,"kind":"episode_join"},{"seconds":4.,"kind":"edit_join"}]
        result=r.compare_offsets(cuts,[{"seconds":3.},{"seconds":5.}],0.,20.,10.)
        self.assertEqual(result["baseline"]["weighted_matches"],0)
        self.assertAlmostEqual(result["candidates"][0]["offset"],1.,places=5)
        self.assertEqual(result["candidates"][0]["weighted_matches"],5)
        self.assertEqual(result["automatic_edl_changes"],0)
        self.assertEqual(result["beat_grid_status"],"NOT_PROVEN")


if __name__=="__main__":
    unittest.main()
