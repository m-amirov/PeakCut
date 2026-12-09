import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import publishing_intelligence as pub


OPTIONS = {"product_profile": "cinematic-story-v3", "batch_id": "batch-test", "batch_index": 1}
JOB = {"id": "cin-test", "source_sha256": "a" * 64}


def phrase(text, start=1, end=3, complete=True):
    return {"text": text, "start": start, "end": end, "complete": complete,
            "source_segments": ["shot-a"], "source_s": 101, "source_e": 103}


def plan(*phrases, offset=0):
    return {"total_duration": 40, "segments": [{"source_in": 100 + offset, "source_out": 140 + offset}],
            "retained_dialogue_timeline": {"phrases": list(phrases)}}


class PublicationTests(unittest.TestCase):
    def test_only_early_complete_source_bound_quotes(self):
        p = plan(phrase("Почему ты сюда пришёл?"), phrase("Он раскрыл тайну!", 30, 32),
                 phrase("Вот это <unk> было.", 4, 5), phrase("Как это возможно?", 5, 6, False),
                 {**phrase("Кто же это сделал?", 6, 7), "source_segments": []})
        result = pub.draft(p, OPTIONS, JOB, asset_sha256="b" * 64, duration=40)
        self.assertEqual(result["title"], "«Почему ты сюда пришёл?»")
        self.assertEqual(len(result["title_candidates"]), 1)
        self.assertEqual(result["title_candidates"][0]["output_start"], 1)
        self.assertEqual(result["pinned_comment"], "Как бы вы ответили на этот вопрос?")
        self.assertNotIn("тайну", str(result))
        self.assertFalse(result["publication_allowed"])

    def test_source_interval_proof_and_ordinary_russian_words(self):
        p = plan(phrase("Что я тебе сказал?"), {**phrase("Кто же это сделал?", 4, 5), "source_s": 500, "source_e": 501})
        result = pub.draft(p, OPTIONS, JOB, asset_sha256="b" * 64, duration=40)
        self.assertEqual(result["title"], "«Что я тебе сказал?»")
        self.assertEqual(len(result["title_candidates"]), 1)

    def test_missing_evidence_and_unconfirmed_film(self):
        p = plan(phrase("Почему ты блядь молчишь?"))
        p["source_name"] = "private-filename.mp4"
        result = pub.draft(p, OPTIONS, JOB, asset_sha256="b" * 64, duration=40,
                           license_data={"status": "confirmed"})
        self.assertEqual(result["title"], "Кинофрагмент")
        self.assertNotIn("private-filename", str(result))
        self.assertEqual(result["licensing"]["status"], "REVIEW_REQUIRED")
        self.assertEqual(result["title_candidates"][0]["origin"], "neutral_fallback_needs_editor")

    def test_manual_metadata_and_batch_identity(self):
        opts = {**OPTIONS, "publication_metadata": {"title": "Выбор героя", "film_title": "Название"}}
        a = pub.draft(plan(), opts, JOB, asset_sha256="b" * 64, duration=40)
        b = pub.draft(plan(offset=80), opts, JOB, asset_sha256="c" * 64, duration=40)
        self.assertEqual(a["title"], "Выбор героя")
        self.assertNotEqual(a["story_key"], b["story_key"])
        self.assertEqual(a["batch_index"], 1)
        self.assertIsNone(a["feedback"]["platform_video_id"])

    def test_unsafe_and_overlong_titles_not_copied(self):
        p = plan(phrase("Почему ты пришёл?"))
        for title in ("a" * 101, "https://bad.example", "Что <unk> произошло?"):
            result = pub.draft(p, {**OPTIONS, "publication_metadata": {"title": title}}, JOB,
                               asset_sha256="b" * 64, duration=40)
            self.assertEqual(result["title"], "«Почему ты пришёл?»")

    def test_prepare_no_render_and_optional_cover_failure(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "result.mp4").write_bytes(b"immutable asset")
            (root / pub.COVER).write_bytes(b"old cover")
            with patch.object(pub, "select_cover", side_effect=RuntimeError("failure")):
                result = pub.prepare(root, plan(), OPTIONS, JOB, {"technical_status": "PASS"})
            self.assertEqual((root / "result.mp4").read_bytes(), b"immutable asset")
            self.assertFalse((root / pub.COVER).exists())
            self.assertEqual(result["asset"], "result.mp4")
            self.assertEqual(result["asset_sha256"], pub._sha256(root / "result.mp4"))
            self.assertTrue((root / pub.TEXT).is_file())
            self.assertTrue((root / pub.PACKAGE).is_file())

    def test_gate_required(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                pub.prepare(d, plan(), OPTIONS, JOB, {"technical_status": "FAIL"})
            self.assertFalse((Path(d) / pub.PACKAGE).exists())


if __name__ == "__main__":
    unittest.main()
