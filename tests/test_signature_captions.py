import re
import unittest
from copy import deepcopy

from studio import signature_captions as sig


def measure(text, size):
    return len(text) * size * 0.65


def foreground(ass):
    return [line for line in ass.splitlines() if line.startswith("Dialogue: 1,")]


class SignatureTests(unittest.TestCase):
    def test_progressive_reveal_and_immutable_words(self):
        words = [{"w": "Я", "s": 0.101, "e": 0.3}, {"w": "знал", "s": 0.4, "e": 0.6},
                 {"w": "ответ.", "s": 0.901, "e": 1.2}]
        original = deepcopy(words)
        rows = foreground(sig.build_ass(words, 2, measure))
        self.assertEqual(words, original)
        self.assertEqual([row.split(",")[1] for row in rows], ["0:00:00.11", "0:00:00.40", "0:00:00.91"])
        self.assertEqual([row.rsplit("}", 1)[1] for row in rows], ["Я", "ЗНАЛ", "ОТВЕТ."])
        self.assertEqual(len({row.split(",")[2] for row in rows}), 1)

    def test_pause_splits_groups(self):
        rows = foreground(sig.build_ass([{"w": "слово", "s": 0, "e": 0.2},
                                          {"w": "другое", "s": 1, "e": 1.2}], 2, measure))
        self.assertEqual(rows[0].split(",")[2], "0:00:00.36")
        self.assertEqual(rows[1].split(",")[1], "0:00:01.00")

    def test_no_ass_injection_and_no_profanity_censorship(self):
        rows = foreground(sig.build_ass([{"w": "{\\pos(0,0)}блядь", "s": 0, "e": 1}], 2, measure))
        self.assertIn("БЛЯДЬ", rows[0])
        self.assertNotIn("\\pos(0,0)", rows[0])
        self.assertEqual(rows[0].count("{"), 1)

    def test_two_lines_and_width(self):
        words = [{"w": w, "s": i * 0.25, "e": i * 0.25 + 0.2}
                 for i, w in enumerate(["совершенно", "неожиданный", "результат"])]
        rows = foreground(sig.build_ass(words, 2, measure))
        positions = [tuple(map(float, re.search(r"\\pos\(([^,]+),([^\)]+)\)", row).groups())) for row in rows]
        self.assertEqual(len(rows), len(words))
        self.assertLessEqual(len({y for x, y in positions}), 2)
        self.assertTrue(all(108 <= x <= 972 and 1000 <= y <= 1180 for x, y in positions))

    def test_explicit_accents_only(self):
        rows = foreground(sig.build_ass([{"w": "Нет", "s": 0, "e": .3},
                                         {"w": "да", "s": .4, "e": .7},
                                         {"w": "слово", "s": .8, "e": 1}], 2, measure))
        self.assertIn("\\c&H8888FF&", rows[0])
        self.assertIn("\\c&HFFFFFF&", rows[1])
        self.assertIn("\\c&HFFFFFF&", rows[2])

    def test_invalid_times_and_duration_cap(self):
        rows = foreground(sig.build_ass([{"w": "nan", "s": float("nan"), "e": 1},
                                         {"w": "after", "s": 3, "e": 4},
                                         {"w": "конец", "s": 1.5, "e": 4}], 2, measure))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].split(",")[2], "0:00:02.00")


if __name__ == "__main__":
    unittest.main()
