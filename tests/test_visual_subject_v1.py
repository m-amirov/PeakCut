import unittest
import cv2
import numpy as np
from studio import visual_subject_v1 as vsi


class VisualSubjectTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(42)
        patch = rng.integers(40, 230, (70, 50), dtype=np.uint8)
        times = [round(i/6, 3) for i in range(7)]
        frames, points = {}, []
        for i,t in enumerate(times):
            image = np.zeros((240, 320), np.uint8)
            x, y = 55+5*i, 65
            image[y:y+70, x:x+50] = patch
            frames[t] = image
            points.append({"time": t, "box": {"x": x/320, "y": y/240, "w": 50/320, "h": 40/240}})
        return frames, points, times

    def test_motion_bridges_missing_face_samples(self):
        frames, points, times = self.fixture()
        report = vsi.recover_regions(frames, [points[0], points[-1]], times, 0., 1.)
        self.assertEqual(report["status"], "REGION_CONTINUITY_RECOVERED", report)
        self.assertEqual(len(report["recovered_points"]), 5)
        for row, expected in zip(report["recovered_points"], points[1:-1]):
            self.assertGreater(vsi._iou(row["box"], expected["box"]), .85)
        self.assertEqual(report["identity_credit"], "NONE")
        self.assertEqual(report["speaker_credit"], "NONE")

    def test_single_anchor_does_not_extrapolate(self):
        frames, points, times = self.fixture()
        self.assertEqual(vsi.recover_regions(frames, points[:1], times, 0., 1.)["recovered_points"], [])

    def test_missing_frame_does_not_bridge(self):
        frames, points, times = self.fixture()
        del frames[times[3]]
        self.assertEqual(vsi.recover_regions(frames, [points[0], points[-1]], times, 0., 1.)["recovered_points"], [])

    def test_different_endpoint_is_rejected(self):
        frames, points, times = self.fixture()
        points[-1]["box"]["x"] += .30
        self.assertEqual(vsi.recover_regions(frames, [points[0], points[-1]], times, 0., 1.)["recovered_points"], [])

    def test_cut_or_occlusion_is_rejected(self):
        frames, points, times = self.fixture()
        frames[times[3]][:] = 0
        self.assertEqual(vsi.recover_regions(frames, [points[0], points[-1]], times, 0., 1.)["recovered_points"], [])

    def test_no_features_no_proof(self):
        frames, points, times = self.fixture()
        frames = {t: np.zeros_like(im) for t,im in frames.items()}
        self.assertEqual(vsi.recover_regions(frames, [points[0], points[-1]], times, 0., 1.)["recovered_points"], [])

    def test_explicit_object_anchors_use_same_region_contract(self):
        frames, points, times = self.fixture()
        report = vsi.recover_regions(frames, [points[0], points[-1]], times, 0., 1., kind="object_anchor")
        self.assertEqual(report["status"], "REGION_CONTINUITY_RECOVERED")
        self.assertEqual(report["live_person_proof"], "NOT_MEASURED")

    def test_cancel_cannot_return_partial_success(self):
        frames, points, times = self.fixture()
        report = vsi.recover_regions(frames, [points[0], points[-1]], times, 0., 1., cancel=lambda: True)
        self.assertEqual(report["status"], "CANCELLED")
        self.assertFalse(report["recovered_points"])

    def test_sample_gray_is_bounded(self):
        image = np.zeros((1080,1920,3), np.uint8)
        self.assertEqual(max(vsi.sample_gray(image).shape), 480)


if __name__ == "__main__":
    unittest.main()
