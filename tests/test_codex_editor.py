import unittest
import tempfile
import threading
from pathlib import Path

from studio import codex_editor as c


class CodexEditorAdapterTests(unittest.TestCase):
    def test_options_are_bounded_and_music_mode_is_explicit(self):
        value = c._validate_options({"count": "3", "min_duration": "35", "max_duration": "55",
                                     "music_source": "original_audio", "language": "ru", "audio_ordinal": "1"})
        self.assertEqual(value["count"], 3)
        self.assertEqual(value["min_duration"], 35)
        self.assertEqual(value["music_source"], "original_audio")

    def test_invalid_duration_and_count_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "between"):
            c._validate_options({"count": 0, "music_source": "original_audio"})
        with self.assertRaisesRegex(ValueError, "range"):
            c._validate_options({"count": 1, "min_duration": 59, "max_duration": 30,
                                 "music_source": "original_audio"})

    def test_stage_mapping_is_command_evidence_not_fake_time(self):
        self.assertEqual(c._stage_from_text("python -m tools.codex_production face-evidence"), "framing")
        self.assertEqual(c._stage_from_text("python -m tools.codex_production music-rhythm"), "music")
        self.assertEqual(c._stage_from_text("python -m tools.codex_production render"), "render")

    def test_public_job_hides_paths_and_approval_payload(self):
        row = {"id": "cde-test1234", "dir": "C:\\private", "workspace": "C:\\private\\production",
               "source_path": "C:\\private\\source.mp4", "pending_approval_request": {"command": "secret"},
               "pending_approval": {"id": 4}, "status": "waiting_approval"}
        public = c._public(row)
        self.assertNotIn("dir", public)
        self.assertNotIn("workspace", public)
        self.assertNotIn("source_path", public)
        self.assertNotIn("pending_approval_request", public)
        self.assertEqual(public["pending_approval"], {"summary": "Command/file approval"})

    def test_zero_approval_id_is_preserved_without_blocking_reader(self):
        with tempfile.TemporaryDirectory() as root:
            job = {"id": "cde-approval", "dir": root, "status": "running",
                   "stage_times": {}, "progress": 18}
            proc = {"approval_wait": threading.Event()}
            handled = c._approval_event(job, proc, {
                "id": 0,
                "method": "item/commandExecution/requestApproval",
                "params": {"reason": "Command/file approval"},
            })
            self.assertTrue(handled)
            self.assertEqual(job["pending_approval"]["id"], 0)
            self.assertEqual(job["status"], "waiting_approval")
            self.assertFalse(proc["approval_wait"].is_set())
            self.assertTrue(Path(root, "job.json").exists())


if __name__ == "__main__":
    unittest.main()
