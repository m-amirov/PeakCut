"""Decode actual libass pixels with the shipped Black face, not just ASS tags."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import ImageFont

from studio import signature_captions_v21 as sig


class SignatureV21RenderTests(unittest.TestCase):
    def test_native_spacing_and_no_early_glyphs(self):
        font_path = Path(__file__).resolve().parents[1] / "studio" / "fonts" / "Montserrat-Black.ttf"
        self.assertTrue(font_path.is_file())
        font = ImageFont.truetype(str(font_path), 200)
        measure = lambda text, size: font.getlength(text) * size / 200
        words = [{"w": "Придётся", "s": .2, "e": .65},
                 {"w": "моё", "s": .8, "e": 1.4}]
        ass = sig.build_ass(words, 2, measure)
        with tempfile.TemporaryDirectory(prefix="peakcut-sig21-") as directory:
            root = Path(directory)
            (root / "fonts").mkdir()
            shutil.copyfile(font_path, root / "fonts" / font_path.name)
            (root / "captions.ass").write_text(ass, encoding="utf-8")
            result = subprocess.run(
                ["ffmpeg", "-v", "verbose", "-f", "lavfi", "-i", "color=black:s=1080x1920:r=30:d=1.5",
                "-vf", "ass=filename=captions.ass:fontsdir=fonts,select='eq(n,3)+eq(n,18)+eq(n,36)',format=gray",
                "-fps_mode", "passthrough", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
                cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60, check=True)
        self.assertIn("Montserrat-Black", result.stderr.decode("utf-8", errors="replace"))
        self.assertEqual(len(result.stdout), 3 * 1080 * 1920)
        blank, first, both = np.frombuffer(result.stdout, dtype=np.uint8).reshape((3, 1920, 1080)) > 190
        self.assertFalse(blank.any())
        self.assertGreater(int(first.sum()), 100)
        new_pixels = both & ~first
        self.assertGreater(int(new_pixels.sum()), 100)
        # Once the first word settles it must not shift on the second onset.
        self.assertLessEqual(int((first & ~both).sum()), int(first.sum() * .02))
        a = np.flatnonzero(first.any(axis=0))
        b = np.flatnonzero(new_pixels.any(axis=0))
        # A normal inter-word gap, not the erroneous manual-coordinate space.
        self.assertGreater(int(b.min() - a.max() - 1), 0)
        self.assertLessEqual(int(b.min() - a.max() - 1), 45)
        ys, xs = np.where(both)
        self.assertGreaterEqual(int(xs.min()), 108)
        self.assertLessEqual(int(xs.max()), 972)
        self.assertGreaterEqual(int(ys.min()), 960)
        self.assertLessEqual(int(ys.max()), 1229)


if __name__ == "__main__":
    unittest.main()
