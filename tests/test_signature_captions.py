"""Retired Signature V1/V2 import paths must never render old styles."""
import unittest
from copy import deepcopy
from studio import signature_captions as old, signature_captions_v2 as v2, signature_captions_v21 as current


def measure(text, size):
    return len(text) * size * .65


class SignatureMigrationTests(unittest.TestCase):
    def test_old_imports_generate_exact_current_ass(self):
        words = [{"w": "Нет", "s": .101, "e": .3}, {"w": "ответ.", "s": .4, "e": .8}]
        original = deepcopy(words)
        expected = current.build_ass(words, 2, measure)
        for module in (old, v2):
            self.assertEqual(module.build_ass(words, 2, measure), expected)
        self.assertIn("Montserrat Black", expected)
        self.assertEqual(words, original)

    def test_shared_parser_retains_profanity_and_rejects_ass_injection(self):
        words = old._words([{"w": "{\\pos(0,0)}блядь", "s": .1, "e": .4},
                            {"w": "nan", "s": float("nan"), "e": 1},
                            {"w": "after", "s": 3, "e": 4}], 2)
        self.assertEqual(len(words), 1)
        self.assertIn("БЛЯДЬ", words[0][0])
        self.assertNotIn("\\", words[0][0])
        self.assertNotIn("{", words[0][0])


if __name__ == "__main__":
    unittest.main()
