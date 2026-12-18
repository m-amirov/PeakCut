import tempfile
import unittest
from pathlib import Path
from studio import independent_asr as a


class IndependentAsrTests(unittest.TestCase):
    def test_local_model_required_before_optional_import(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,"local_ct2_model_incomplete"):
                a.load_model(d)
            for name in a.REQUIRED_MODEL_FILES:
                (Path(d)/name).write_bytes(b"fixture")
            root, manifest = a.model_manifest(d)
            self.assertEqual(root,Path(d).resolve())
            self.assertEqual(set(manifest),set(a.REQUIRED_MODEL_FILES))
            self.assertTrue(all(isinstance(value,str) and len(value)==64 for value in manifest.values()))

    def test_word_character_metrics_and_weighted_denominator(self):
        one=a.score("Ещё два слова!", "еще слово")
        self.assertEqual(one["word_errors"],2)
        two=a.score("да", "да")
        total=a.aggregate([one,two])
        self.assertEqual(total["reference_words"],4)
        self.assertEqual(total["wer"],.5)
        self.assertIsNone(a.aggregate([a.score("", "лишнее")])["wer"])

    def test_recognition_uses_source_time_and_no_prompt(self):
        from types import SimpleNamespace
        class Model:
            def transcribe(self,path,**options):
                self.options=options
                word=SimpleNamespace(word=" да",start=.1,end=.4,probability=.9)
                return iter([SimpleNamespace(words=[word])]),None
        m=Model()
        self.assertEqual(a.recognize(m,"fixture.wav","ru",10,11)[0]["s"],10.1)
        self.assertFalse(m.options["condition_on_previous_text"])
        self.assertFalse(m.options["vad_filter"])
        self.assertNotIn("initial_prompt",m.options)


if __name__=="__main__":
    unittest.main()
