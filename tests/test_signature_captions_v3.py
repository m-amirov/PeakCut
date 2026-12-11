"""Focused Signature V3 contract and real libass checks."""
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import ImageFont

from studio import cinematic
from studio import signature_captions_v3 as sig


ROOT = Path(__file__).resolve().parents[1]


def measure(text, size):
    font = ImageFont.truetype(str(ROOT / "studio" / "fonts" / "Montserrat-Black.ttf"), 200)
    return font.getlength(text) * size / 200


def foreground(ass):
    return [row for row in ass.splitlines() if row.startswith("Dialogue: 1,")]


def visible_word(row):
    match = re.search(r"\{\\alpha&H00&[^}]*\}([^{}]+)", row)
    return match.group(1) if match else ""


class SignatureV3Tests(unittest.TestCase):
    def test_contract_uses_bundled_cyrillic_accent_font_and_palette(self):
        self.assertEqual(sig.VERSION, "peakcut-signature-v3")
        self.assertEqual(sig.FONT, "Montserrat Black")
        self.assertEqual(sig.COLORS, {
            "white": "#FFFFFF",
            "signature_yellow": "#FFDA53",
            "strong_yellow": "#FFD500",
        })
        self.assertTrue((ROOT / "studio" / "fonts" / "Montserrat-Black.ttf").is_file())
        self.assertTrue((ROOT / "studio" / "fonts" / "OFL-montserrat.txt").is_file())

    def test_semantic_layout_has_one_to_three_lines_and_variable_sizes(self):
        words = sig._words([
            {"w": "Но", "s": .10, "e": .25},
            {"w": "ты", "s": .26, "e": .40},
            {"w": "постарайся", "s": .41, "e": .78},
            {"w": "всё", "s": .79, "e": .95},
            {"w": "таки", "s": .96, "e": 1.10},
            {"w": "мне", "s": 1.11, "e": 1.28},
            {"w": "ответить", "s": 1.29, "e": 1.62},
        ], 2)
        layout = sig.layout_group(words, measure)
        self.assertGreaterEqual(len(layout["lines"]), 1)
        self.assertLessEqual(len(layout["lines"]), 3)
        self.assertGreater(len({line["size"] for line in layout["lines"]}), 1)
        self.assertTrue(any(line["accent_words"] for line in layout["lines"]))
        self.assertTrue(any(line["color"] in {"#FFDA53", "#FFD500"} for line in layout["lines"]))

    def test_ass_is_uppercase_white_yellow_and_progressively_masked(self):
        rows = [
            {"w": "Не", "s": .10, "e": .38},
            {"w": "может", "s": .40, "e": .72},
            {"w": "быть?", "s": .74, "e": 1.10},
        ]
        original = [dict(row) for row in rows]
        ass = sig.build_ass(rows, 2, measure)
        events = foreground(ass)
        self.assertEqual(rows, original)
        self.assertEqual([visible_word(row) for row in events], ["НЕ", "МОЖЕТ", "БЫТЬ?"])
        self.assertIn("#FFDA53", sig.COLORS.values())
        self.assertIn("\\c&H0000D5FF&", ass)
        self.assertIn("\\c&H0053DAFF&", sig.build_ass([
            {"w": "всё", "s": 1.20, "e": 1.35},
            {"w": "таки", "s": 1.36, "e": 1.55},
        ], 2, measure))
        self.assertTrue(all("\\alpha&HFF&" in row and "\\h" in row for row in events))
        self.assertTrue(all("\\pos(" in row or "\\move(" in row for row in events))

    def test_positions_support_left_right_and_multiple_vertical_regions(self):
        centered_face = [{"x": .36, "y": .30, "w": .28, "h": .38}]
        position = sig.choose_position([centered_face, centered_face], sig.DEFAULT_POSITION)
        self.assertNotEqual(position, sig.DEFAULT_POSITION)
        self.assertIn(position["x"], {400, 540, 680})
        self.assertIn(position["y"], {560, 820, 1094, 1320, 1510})
        self.assertEqual(sig.choose_position([], position), position)

    def test_display_cleanup_keeps_mixed_language_numbers_and_source_timestamps(self):
        options = cinematic.normalize_options(cinematic.story_product_options({}))
        source = [{"w": "BLOODY", "s": .10, "e": .25},
                  {"w": "КЕННИ", "s": .26, "e": .40},
                  {"w": "9", "s": .41, "e": .55},
                  {"w": "<unk>", "s": .56, "e": .70}]
        original = [dict(row) for row in source]
        display = cinematic._clean_caption_display_words(source, options)
        self.assertEqual([row["w"] for row in display], ["BLOODY", "КЕННИ", "9"])
        self.assertEqual(source, original)
        self.assertEqual([(row["s"], row["e"]) for row in display], [(.10, .25), (.26, .40), (.41, .55)])

    def test_actual_libass_render_loads_montserrat_without_substitution_and_draws_russian(self):
        font_path = ROOT / "studio" / "fonts" / "Montserrat-Black.ttf"
        ass = sig.build_ass([
            {"w": "Придётся", "s": .20, "e": .65},
            {"w": "уйти", "s": .80, "e": 1.40},
        ], 2, measure)
        with tempfile.TemporaryDirectory(prefix="peakcut-sigv3-") as directory:
            root = Path(directory)
            (root / "fonts").mkdir()
            shutil.copyfile(font_path, root / "fonts" / font_path.name)
            (root / "captions.ass").write_text(ass, encoding="utf-8")
            result = subprocess.run(
                ["ffmpeg", "-v", "verbose", "-f", "lavfi", "-i", "color=black:s=1080x1920:r=30:d=1.5",
                 "-vf", "ass=filename=captions.ass:fontsdir=fonts,select='eq(n,3)+eq(n,18)+eq(n,36)',format=gray",
                 "-fps_mode", "passthrough", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
                cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60, check=True)
        stderr = result.stderr.decode("utf-8", errors="replace")
        self.assertIn("fontselect: (Montserrat Black, 700, 0) -> Montserrat-Black", stderr)
        self.assertNotIn("Glyph 0x", stderr)
        frames = np.frombuffer(result.stdout, dtype=np.uint8).reshape((3, 1920, 1080))
        self.assertGreater(int((frames > 190).sum()), 200)
        self.assertGreater(int((frames[2] > 190).sum()), int((frames[0] > 190).sum()))

    def test_decoded_three_line_composition_stays_inside_frame_bounds(self):
        ass = sig.build_ass([
            {"w": "НЕОЖИДАННО", "s": .10, "e": .50},
            {"w": "ОЧЕНЬ", "s": .51, "e": .82},
            {"w": "ДЛИННОЕ", "s": .83, "e": 1.14},
            {"w": "РУССКОЕ", "s": 1.15, "e": 1.47},
            {"w": "СЛОВО?", "s": 1.48, "e": 1.80},
        ], 2, measure)
        with tempfile.TemporaryDirectory(prefix="peakcut-sigv3-bounds-") as directory:
            root = Path(directory)
            (root / "fonts").mkdir()
            shutil.copyfile(ROOT / "studio" / "fonts" / "Montserrat-Black.ttf", root / "fonts" / "Montserrat-Black.ttf")
            (root / "captions.ass").write_text(ass, encoding="utf-8")
            result = subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=1080x1920:r=30:d=2",
                 "-vf", "ass=filename=captions.ass:fontsdir=fonts,select='eq(n,50)',format=gray",
                 "-fps_mode", "passthrough", "-threads", "1", "-frames:v", "1",
                 "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
                cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60, check=True)
        frame = np.frombuffer(result.stdout, dtype=np.uint8).reshape((1920, 1080))
        ys, xs = np.where(frame > 190)
        self.assertGreater(len(xs), 300)
        self.assertGreaterEqual(int(xs.min()), 0)
        self.assertLessEqual(int(xs.max()), 1079)
        self.assertGreaterEqual(int(ys.min()), 0)
        self.assertLessEqual(int(ys.max()), 1919)


if __name__ == "__main__":
    unittest.main()
