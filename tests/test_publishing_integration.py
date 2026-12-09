"""Check package generation at the production boundary without rendering."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import cinematic, publishing_intelligence as pub


class PublishingIntegrationTests(unittest.TestCase):
    def test_story_options_keep_explicit_metadata(self):
        opts = cinematic.normalize_options(cinematic.story_product_options(
            {"publication_metadata": {"film_title": "Название", "enabled": True}}))
        self.assertEqual(opts["publication_metadata"]["film_title"], "Название")
        self.assertTrue(opts["publication_metadata"]["enabled"])

    def test_prepares_final_result_and_failure_is_nonblocking(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            job = {"id": "cin-test", "dir": d}
            opts = cinematic.normalize_options(cinematic.story_product_options({}))
            (root / "result.mp4").write_bytes(b"immutable final")
            (root / pub.PACKAGE).write_text("stale", encoding="utf-8")
            gate = {"technical_status": "PASS"}
            with patch.object(pub, "prepare", return_value={"status": "PROPOSED_NOT_PUBLISHED"}) as prepare:
                cinematic._prepare_story_publication(job, {}, opts, gate)
                prepare.assert_called_once()
                self.assertEqual(prepare.call_args.args[0], root)
                self.assertEqual(prepare.call_args.args[4], gate)
                self.assertFalse((root / pub.PACKAGE).exists())
                self.assertEqual(job["publication_status"], "PROPOSED_NOT_PUBLISHED")
            with patch.object(pub, "prepare", side_effect=RuntimeError("test")):
                cinematic._prepare_story_publication(job, {}, opts, gate)
            self.assertEqual(job["publication_status"], "NOT_AVAILABLE")
            self.assertEqual((root / "result.mp4").read_bytes(), b"immutable final")

    def test_explicit_disable_does_not_prepare(self):
        with tempfile.TemporaryDirectory() as d:
            job = {"id": "cin-test", "dir": d}
            opts = cinematic.normalize_options(cinematic.story_product_options(
                {"publication_metadata": {"enabled": False}}))
            with patch.object(pub, "prepare") as prepare:
                cinematic._prepare_story_publication(job, {}, opts, {"technical_status": "PASS"})
                prepare.assert_not_called()
            self.assertEqual(job["publication_status"], "DISABLED")


if __name__ == "__main__":
    unittest.main()
