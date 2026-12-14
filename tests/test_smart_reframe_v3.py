import unittest
from studio import subject_framing_v3 as v3


class SceneEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.scenes = [{"id": "a", "start": 0., "end": .92},
                       {"id": "b", "start": .92, "end": 2.}]

    def test_known_cut_after_boundary_is_not_unknown(self):
        rows = [{"time": .833}, {"time": 1.0, "cut_score": .9}]
        result = v3.transition_evidence(rows, self.scenes)
        self.assertEqual(result["suspected_indices"], [])
        self.assertEqual(result["explained"][0]["to_scene"], "b")

    def test_unknown_cut_still_unresolved(self):
        rows = [{"time": 1.0}, {"time": 1.167, "cut_score": .9}]
        self.assertEqual(v3.transition_evidence(rows, self.scenes)["suspected_indices"], [1])

    def test_partition_gaps_and_overlap(self):
        self.assertTrue(v3.partition_covers(self.scenes, 0., 2.))
        self.assertFalse(v3.partition_covers([self.scenes[0], {"start": 1.1, "end": 2.}], 0., 2.))
        self.assertFalse(v3.partition_covers([self.scenes[0], {"start": .5, "end": 2.}], 0., 2.))

    def test_repeated_observations_do_not_prove_coverage(self):
        result = v3.track_coverage({"observed_points": [{"time": .5}]*8}, [i/6 for i in range(12)], 0., 2.)
        self.assertEqual(result["status"], "UNRESOLVED")
        self.assertEqual(result["observed_samples"], 1)

    def test_normal_coverage(self):
        times = [i/6 for i in range(12)]
        result = v3.track_coverage({"observed_points": [{"time": t} for t in times]}, times, 0., 2.)
        self.assertEqual(result["status"], "PASS")

    def test_mirror_and_clipped_subject(self):
        box = {"x": .68, "y": .2, "w": .1, "h": .25}
        a = v3.expected_output_box(box, (.70, .5), 1920, 1080)
        b = v3.expected_output_box(box, (.70, .5), 1920, 1080, mirror=True)
        self.assertAlmostEqual(b["x"], 1-a["x"]-a["w"])
        self.assertIsNone(v3.expected_output_box(box, (.2, .5), 1920, 1080))

    def test_decoded_detection_is_not_identity_proof(self):
        import numpy as np
        point = {"time": 1., "box": {"x": .45, "y": .2, "w": .1, "h": .25}}
        segment = {"timeline_in": 0., "timeline_out": 2., "source_in": 0.}
        crop = {"visual_subject_role": "speaking_subject", "center_x": .5, "center_y": .5,
                "subject_framing_v2": {"observed_points": [point]}}
        expected = v3.expected_output_box(point["box"], (.5,.5), 1920, 1080)
        kwargs = dict(mirror=False, interpolate=lambda rows,t,fallback: fallback,
                      iou=lambda a,b: 1. if a == b else 0.,
                      read_frames=lambda path,indices: {n: np.zeros((960,540,3), np.uint8) for n in indices})
        result = v3.verify_decoded_subjects("clip", [segment], [crop], 1920,1080,30,60,
                                            detect=lambda image: [expected], **kwargs)
        self.assertEqual(result["checked_frames"], 1)
        self.assertEqual(crop["decoded_subject_verification"]["status"], "SAMPLED_SPATIAL_MATCH")
        self.assertEqual(crop["decoded_subject_verification"]["identity_credit"], "NONE")
        v3.verify_decoded_subjects("clip", [segment], [crop], 1920,1080,30,60,
                                   detect=lambda image: [], **kwargs)
        self.assertEqual(crop["decoded_subject_verification"]["status"], "SAMPLED_NOT_CONFIRMED")


if __name__ == "__main__":
    unittest.main()
