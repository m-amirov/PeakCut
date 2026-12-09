import re
import unittest
from copy import deepcopy

from studio import signature_captions_v21 as sig


def measure(text, size):
    return len(text) * size * 0.62


def foreground(ass):
    return [row for row in ass.splitlines() if row.startswith("Dialogue: 1,")]


def visible_word(row):
    return re.search(r"\{\\alpha&H00&[^}]*\}([^{}]+)", row).group(1)


class SignatureV21Tests(unittest.TestCase):
    def test_native_line_and_per_word_mask(self):
        words = [{"w": "Придётся", "s": .101, "e": .5}, {"w": "уйти", "s": .6, "e": 1.1}]
        original = deepcopy(words)
        ass = sig.build_ass(words, 2, measure)
        rows = foreground(ass)
        self.assertEqual(words, original)
        self.assertIn("Montserrat Black", ass)
        self.assertEqual([visible_word(row) for row in rows], ["ПРИДЁТСЯ", "УЙТИ"])
        self.assertEqual([row.split(",")[1] for row in rows], ["0:00:00.11", "0:00:00.60"])
        self.assertTrue(all("\\move(540," in row and "\\h" in row for row in rows))
        self.assertTrue(all("\\alpha&HFF&" in row for row in rows))

    def test_animation_has_bounded_horizontal_scale_and_vertical_peak(self):
        row = foreground(sig.build_ass([{"w": "ответ", "s": .1, "e": .6}], 2, measure))[0]
        self.assertIn("\\move(540,1106.0,540,1094.0,0,200)", row)
        self.assertIn("\\fscx80.000\\fscy80", row)
        self.assertIn("\\t(0,115,\\fscx100.000\\fscy108)", row)
        self.assertIn("\\t(115,200,\\fscy100)", row)

    def test_short_word_and_simultaneous_onsets(self):
        words = [{"w": "да", "s": .1, "e": .14}] + [
            {"w": "слово", "s": .5, "e": .8} for _ in range(6)]
        rows = foreground(sig.build_ass(words, 2, measure))
        self.assertEqual(len(rows), len(words))
        self.assertIn("\\pos(540,", rows[0])
        self.assertNotIn("\\move(", rows[0])
        self.assertEqual([visible_word(row) for row in rows], [word["w"].upper() for word in words])

    def test_two_lines_and_same_line_center(self):
        words = [{"w": word, "s": .1 + i * .3, "e": .35 + i * .3}
                 for i, word in enumerate(["совершенно", "неожиданный", "результат"])]
        rows = foreground(sig.build_ass(words, 2, measure))
        y = [float(re.search(r"\\move\(540,[^,]+,540,([^,]+),", row).group(1)) for row in rows]
        self.assertLessEqual(len(set(y)), 2)
        self.assertEqual(len(rows), 3)

    def test_profanity_and_no_override_injection(self):
        rows = foreground(sig.build_ass([{"w": "{\\pos(0,0)}блядь", "s": .1, "e": 1}], 2, measure))
        self.assertIn("БЛЯДЬ", visible_word(rows[0]))
        self.assertNotIn("\\pos(0,0)", rows[0])

    def test_no_events_after_duration(self):
        rows = foreground(sig.build_ass([{"w": "нет", "s": 1.1, "e": 3}], 2, measure))
        self.assertEqual(rows[0].split(",")[2], "0:00:02.00")


if __name__ == "__main__":
    unittest.main()
