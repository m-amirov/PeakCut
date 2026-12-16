import unittest

from studio import caption_display as captions
from studio import cinematic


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

    def test_confirmed_display_correction_preserves_source_and_timestamps(self):
        rows = [{"w": "Мы", "s": 1.0, "e": 1.5, "word_id": "w1", "source_text": "Мы"},
                {"w": "шляпа.", "s": 1.5, "e": 2.0, "word_id": "w2", "source_text": "шляпа."}]
        before = [dict(row) for row in rows]
        result = captions.apply_confirmed_corrections(rows, [
            {"word_id": "w1", "source_text": "Мы", "action": "remove",
             "provenance": {"reason": "confirmed display-only correction"}},
            {"word_id": "w2", "source_text": "шляпа.", "action": "replace",
             "display_text": "шляпу.", "provenance": {"reason": "grammar"}},
        ])
        self.assertEqual(rows, before)
        self.assertEqual([row["w"] for row in result], ["шляпу."])
        self.assertEqual(result[0]["source_text"], "шляпа.")
        self.assertEqual((result[0]["s"], result[0]["e"]), (1.5, 2.0))
        self.assertIn("display_correction", result[0])

    def test_v2_speech_review_windows_cover_fluent_unverified_text(self):
        words = [
            {"w": "Это", "s": .1, "e": .4, "word_id": "w1", "source_segment": "a",
             "source_s": 10.1, "source_e": 10.4},
            {"w": "присыпка", "s": .4, "e": .9, "word_id": "w2", "source_segment": "a",
             "confidence": .2},
            {"w": "с", "s": .9, "e": 1.1, "word_id": "w3", "source_segment": "a"},
            {"w": "дизайнерскими.", "s": 1.1, "e": 2.0, "word_id": "w4", "source_segment": "a"},
            {"w": "Привет!", "s": 2.1, "e": 2.5, "word_id": "w5", "source_segment": "b"},
        ]
        before = [dict(row) for row in words]
        result = captions.review_suspect_words(words, language="ru")
        self.assertEqual(result["status"], "NO_MECHANICAL_FLAGS")
        self.assertEqual(result["semantic_acceptance"], "NOT_RUN")
        self.assertEqual(result["listening_acceptance"], "NOT_RUN")
        windows = result["audio_review_windows"]
        self.assertEqual([word for window in windows for word in window["word_ids"]],
                         ["w1", "w2", "w3", "w4", "w5"])
        self.assertEqual(windows[0]["priority"], "HIGH")
        self.assertIn("low_reported_confidence", windows[0]["reasons"])
        self.assertEqual(windows[0]["source_words"][0]["source_s"], 10.1)
        self.assertEqual(windows[1]["status"], "NOT_RUN")
        self.assertEqual(words, before)

    def test_story_options_preserve_display_correction_manifest(self):
        marker = [{"word_id": "w1", "source_text": "Мы", "action": "remove"}]
        options = cinematic.normalize_options({
            "product_profile": cinematic.STORY_PRODUCT_PROFILE,
            "duration_mode": "adaptive",
            "caption_display_policy": "story_preserve_profanity",
            "caption_display_corrections": marker,
        })
        self.assertEqual(options["caption_display_corrections"], marker)


if __name__ == "__main__":
    unittest.main()
