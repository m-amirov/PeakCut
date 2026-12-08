import unittest

from studio import caption_display as captions


class CaptionDisplayTests(unittest.TestCase):
    def clean(self, *values, language="ru"):
        rows = [{"w": word, "s": i, "e": i + .5, "word_id": str(i)}
                for i, word in enumerate(values)]
        before = [dict(row) for row in rows]
        result = captions.clean_words(rows, language=language)
        self.assertEqual(rows, before)
        for row in result:
            source = rows[int(row["word_id"])]
            self.assertEqual((row["s"], row["e"]), (source["s"], source["e"]))
        return [row["w"] for row in result]

    def test_substitute_and_omit(self):
        self.assertEqual(self.clean("Блядь,", "что", "заебал!", "пиздец", "похуй"),
                         ["что", "достал!", "кошмар", "всё равно"])
        self.assertEqual(self.clean("Он", "ебанутый?", "ОХУЕЛ"), ["Он", "чокнутый?", "ОБАЛДЕЛ"])

    def test_markers_and_fillers(self):
        self.assertEqual(self.clean("<unk>", "Uh", "Ууу!", "[noise]", "Привет!"), ["Привет!"])
        self.assertEqual(self.clean("uh", language="en"), ["uh"])

    def test_do_not_censor_substrings(self):
        words = ["страхуй", "хлеб", "бляшка", "потреблять", "Хабаровск", "ошибка"]
        self.assertEqual(self.clean(*words), words)

    def test_removed_terminal_token_preserves_punctuation(self):
        self.assertEqual(self.clean("Понятно", "блять!"), ["Понятно!"])

    def test_contextual_replacements_cover_common_asr_variants(self):
        self.assertEqual(self.clean("Мне", "похуй"), ["Мне", "всё равно"])
        self.assertEqual(self.clean("Блядь,", "что", "происходит?"), ["что", "происходит?"])
        self.assertEqual(self.clean("ебонатов"), ["идиотов"])

    def test_story_policy_preserves_profanity_but_removes_technical_markers(self):
        rows = [{"w": value, "s": index, "e": index + .5}
                for index, value in enumerate(("Блядь,", "<unk>", "пиздец!", "[noise]", "Ууу!", "Привет!"))]
        result = captions.clean_words(rows, language="ru", preserve_profanity=True)
        self.assertEqual([row["w"] for row in result], ["Блядь,", "пиздец!", "Привет!"])
        self.assertNotEqual(captions.cache_version(), captions.cache_version(preserve_profanity=True))


if __name__ == "__main__":
    unittest.main()
