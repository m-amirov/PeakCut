"""Approved clustered ink: pixel-level regression, independent of AI/media."""
import unittest
import numpy as np
from studio.chipped_ink import ChippedInk, COVERAGE, TEXTURE_FPS, STYLE


class ChippedInkTests(unittest.TestCase):
    def setUp(self):
        self.rgba = np.zeros((100, 160, 4), np.uint8)
        self.rgba[10:90, 15:145] = (255, 216, 77, 255)
        self.ink = ChippedInk(self.rgba.shape[:2])

    def test_approved_profile(self):
        self.assertEqual(STYLE, "chipped_ink_clustered_c")
        self.assertEqual(COVERAGE, .09)
        self.assertEqual(TEXTURE_FPS, 15)

    def test_alpha_and_exterior_unchanged(self):
        out = self.ink.apply(self.rgba, .2)
        np.testing.assert_array_equal(out[:, :, 3], self.rgba[:, :, 3])
        outside = self.rgba[:, :, 3] == 0
        np.testing.assert_array_equal(out[outside], self.rgba[outside])

    def test_time_seed_and_discrete_exposure(self):
        a = self.ink.apply(self.rgba, .2)
        np.testing.assert_array_equal(a, self.ink.apply(self.rgba, .23))
        np.testing.assert_array_equal(a, ChippedInk(self.rgba.shape[:2]).apply(self.rgba, .2))
        self.assertFalse(np.array_equal(a, self.ink.apply(self.rgba, .4)))

    def test_dark_core_and_coverage(self):
        out = self.ink.apply(self.rgba, .2)
        inside = self.rgba[:, :, 3] == 255
        ratio = (out[inside, :3].max(1) < 40).mean()
        self.assertGreater(ratio, .03)
        self.assertLess(ratio, .18)

    def test_region_matches_whole_phrase(self):
        full = self.ink.apply(self.rgba, .4)
        sub = self.rgba[8:92, 12:150]
        np.testing.assert_array_equal(full[8:92, 12:150], self.ink.apply_region(sub, .4, x=12, y=8))

    def test_native_fill_keeps_entrance_independent(self):
        alpha = self.rgba[:, :, 3]
        normal = self.ink.paint_glyph(alpha, (255, 216, 77), .2)
        fade = self.ink.paint_glyph(alpha, (255, 216, 77), .2, opacity=.5)
        np.testing.assert_array_equal(normal[:, :, :3], fade[:, :, :3])
        np.testing.assert_array_equal(normal[:, :, 3], alpha)
        np.testing.assert_array_equal(fade[:, :, 3], (alpha.astype(np.float32) * .5).astype(np.uint8))
        self.assertFalse(np.array_equal(normal[:, :, :3], self.ink.paint_glyph(alpha, (255, 216, 77), .4)[:, :, :3]))


if __name__ == "__main__":
    unittest.main()
