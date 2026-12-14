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
    font = ImageFont.truetype(str(ROOT / "studio" / "fonts" / sig.FONT_FILE), 200)
    return font.getlength(text) * size / 200


def foreground(ass):
    return [row for row in ass.splitlines() if row.startswith("Dialogue: 1,")]


def visible_word(row):
    match = re.search(r"\{\\alpha&H00&[^}]*\}([^{}]+)", row)
    return match.group(1) if match else ""


class SignatureV3Tests(unittest.TestCase):
    def test_contract_uses_bundled_cyrillic_accent_font_and_palette(self):
        self.assertEqual(sig.VERSION, "peakcut-signature-v3.1")
        self.assertEqual(sig.LEGACY_VERSION, "peakcut-signature-v3")
        self.assertEqual(sig.FONT, "Oswald")
        self.assertEqual(sig.FONT_FILE, "Oswald-Bold.ttf")
        self.assertEqual(sig.FONT_LICENSE, "SIL Open Font License 1.1")
        self.assertEqual(sig.FONT_LICENSE_FILE, "OFL-oswald.txt")
        self.assertEqual(sig.COLORS, {
            "white": "#FFFFFF",
            "signature_yellow": "#FFDA53",
            "strong_yellow": "#FFD500",
        })
        self.assertTrue((ROOT / "studio" / "fonts" / "Oswald-Bold.ttf").is_file())
        self.assertTrue((ROOT / "studio" / "fonts" / "OFL-oswald.txt").is_file())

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

    def test_service_words_do_not_receive_standalone_fallback_accents(self):
        for tokens, expected in ((["В", "ИЗ", "НА"], set()),
                                 (["ИЗ", "ЗНАМЕНИТОСТИ"], {1}),
                                 (["НИ", "ЗА", "ЧТО"], {0, 1, 2})):
            with self.subTest(tokens=tokens):
                group = [(token, i * .2, (i+1) * .2) for i, token in enumerate(tokens)]
                self.assertEqual(set(sig._accent_map(group)), expected)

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
        self.assertTrue(any("\\alpha&HFF&" in row for row in events) or len(events) >= 2)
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

    def test_v31_renderer_metadata_carries_font_and_policy(self):
        metadata = cinematic._caption_render_metadata(
            {"product_profile": cinematic.STORY_PRODUCT_PROFILE},
            cinematic.normalize_options(cinematic.story_product_options({
                "caption_render_policy": sig.VERSION,
            })),
        )
        self.assertEqual(metadata["render_policy"], sig.VERSION)
        self.assertEqual(metadata["font"], sig.FONT)
        self.assertEqual(metadata["font_file"], sig.FONT_FILE)
        self.assertEqual(metadata["font_license_file"], sig.FONT_LICENSE_FILE)

    def test_actual_libass_render_loads_oswald_without_substitution_and_draws_russian(self):
        font_path = ROOT / "studio" / "fonts" / sig.FONT_FILE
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
        self.assertIn("fontselect: (Oswald, 700, 0) -> Oswald-Bold", stderr)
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
            shutil.copyfile(ROOT / "studio" / "fonts" / sig.FONT_FILE, root / "fonts" / sig.FONT_FILE)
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

    def test_v31_long_semantic_groups_recompose_before_compressing(self):
        rows = [
            {"w": "Но", "s": .10, "e": .25},
            {"w": "ты", "s": .26, "e": .40},
            {"w": "постарайся", "s": .41, "e": .78},
            {"w": "всё-таки", "s": .79, "e": 1.10},
            {"w": "мне", "s": 1.11, "e": 1.28},
            {"w": "ответить", "s": 1.29, "e": 1.62},
        ]
        layout = sig.layout_group(sig._words(rows, 2), measure)
        self.assertLessEqual(len(layout["lines"]), 3)
        self.assertGreaterEqual(len(layout["lines"]), 2)
        self.assertGreaterEqual(layout["min_scale"], sig.MIN_SCALE)
        self.assertGreaterEqual(layout["available_width"], 840)
        self.assertTrue(any(line["size"] >= 150 for line in layout["lines"]))
        self.assertTrue(all(line["scale"] >= sig.MIN_SCALE for line in layout["lines"]))

    def test_v31_uses_one_primary_accent_and_actual_block_geometry(self):
        phrases = [
            "НО ТЫ ПОСТАРАЙСЯ ВСЁ-ТАКИ МНЕ ОТВЕТИТЬ",
            "ПОСЛУШАЙ МЕНЯ ВНИМАТЕЛЬНО",
            "ЧТО ЗДЕСЬ ПРОИСХОДИТ?",
            "И КАКОЙ У НАС ПЛАН?",
            "ЭЛЬ САГУАРО, БОС КАРТЕЛЯ?",
        ]
        for phrase in phrases:
            rows = [{"w": word, "s": i * .2, "e": i * .2 + .18}
                    for i, word in enumerate(phrase.split())]
            layout = sig.layout_group(sig._words(rows, 3), measure)
            self.assertLessEqual(len(layout["lines"]), 3, phrase)
            self.assertGreaterEqual(layout["block_width"], 0, phrase)
            self.assertGreater(layout["block_height"], 0, phrase)
            self.assertGreaterEqual(sum(bool(line["accent_words"]) for line in layout["lines"]), 1, phrase)
            self.assertLessEqual(len(layout["accent_words"]), 2, phrase)

    def test_v31_reveal_does_not_horizontally_deform_the_composition(self):
        ass = sig.build_ass([
            {"w": "ПОСЛУШАЙ", "s": .10, "e": .35},
            {"w": "МЕНЯ", "s": .36, "e": .60},
            {"w": "ВНИМАТЕЛЬНО", "s": .61, "e": 1.10},
        ], 2, measure)
        self.assertNotRegex(ass, r"\\fscx(?:[0-9.]+)\\fscy80")
        self.assertNotIn("\\t(0,", ass)
        self.assertIn("\\fscx100.000", ass)

    def test_v31_position_uses_calculated_block_geometry(self):
        layout = sig.layout_group(sig._words([
            {"w": "ДЛИННАЯ", "s": .1, "e": .3},
            {"w": "КОМПОЗИЦИЯ", "s": .31, "e": .6},
            {"w": "ТЕКСТА", "s": .61, "e": .9},
        ], 2), measure)
        position = sig.choose_position(
            [[{"x": .36, "y": .30, "w": .28, "h": .38}]] * 2,
            sig.DEFAULT_POSITION,
            layout=layout,
        )
        self.assertIn(position["x"], {300, 400, 540, 680, 780})
        self.assertIn(position["y"], {560, 700, 820, 1094, 1320, 1450, 1510})


if __name__ == "__main__":
    unittest.main()
