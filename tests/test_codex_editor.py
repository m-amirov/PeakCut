import json
import subprocess
import time
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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

    def test_cinematic_source_uses_explicit_read_only_codex_cache_root(self):
        source = Path(tempfile.mkdtemp()) / "source.mkv"
        source.write_bytes(b"source")
        cache_root = source.parent / "original-caches"
        with patch.object(c.cinematic, "_source_records", return_value=[{
            "path": source,
            "job": {"id": "cin-1", "source": {"name": "film"},
                    "codex_cache_root": str(cache_root)},
        }]):
            found = c._source_row("u_local", "cinematic:cin-1")
        self.assertEqual(found[1]["artifact_root"], str(cache_root))

    def test_save_retries_transient_windows_sharing_violation(self):
        with tempfile.TemporaryDirectory() as root:
            job = {"dir": root, "id": "cde-save-retry"}
            writes = []

            def flaky_write(path, value):
                writes.append(path)
                if len(writes) < 3:
                    raise PermissionError("sharing violation")

            with patch.object(c, "_write", side_effect=flaky_write), \
                 patch.object(c, "JOB_SAVE_RETRY_DELAY_SECONDS", 0):
                c._save(job)
            self.assertEqual(len(writes), 3)

    def test_stage_mapping_uses_command_items_not_free_form_output(self):
        self.assertEqual(c._stage_from_command("python -m tools.codex_production face-evidence"), "framing")
        self.assertEqual(c._stage_from_command(
            '"C:\\tools\\pwsh.exe" -Command "& python -m tools.codex_production face-evidence --clip clip-02"'),
            "framing")
        self.assertEqual(c._stage_from_command("python -m tools.codex_production music-rhythm"), "music")
        self.assertEqual(c._stage_from_command("python -m tools.codex_production render"), "render")
        self.assertIsNone(c._stage_from_command("assistant output mentions render and ffmpeg"))

    def test_event_progress_does_not_follow_output_keywords(self):
        with tempfile.TemporaryDirectory() as root:
            job = {"id": "cde-progress", "dir": root, "status": "running", "stage_times": {}, "progress": 0}
            proc = {}
            c._handle_event(job, proc, {"method": "item/started", "params": {
                "item": {"command": "python -m tools.codex_production face-evidence",
                          "output": "render ffmpeg revision"}}})
            self.assertEqual(job["stage_key"], "framing")
            self.assertEqual(job["progress_source"], "app_server_stage_milestone")
            previous = job["progress"]
            c._handle_event(job, proc, {"method": "item/started", "params": {
                "item": {"name": "assistant message", "output": "render ffmpeg"}}})
            self.assertEqual(job["progress"], previous)

    def test_late_verification_is_visible_as_review_after_a_later_stage(self):
        with tempfile.TemporaryDirectory() as root:
            job = {"id": "cde-late-review", "dir": root, "status": "running",
                   "stage_key": "music", "stage": "Music", "stage_times": {}, "progress": 70}
            c._handle_event(job, {}, {"method": "item/started", "params": {
                "item": {"command": "pwsh -Command python -m tools.codex_production framing-preview"}}})
            self.assertEqual(job["stage_key"], "review")
            self.assertEqual(job["progress_source"], "app_server_late_verification")
            self.assertGreaterEqual(job["progress"], c._STAGE_PROGRESS["review"])

    def test_stage_times_accumulate_separate_resume_runs(self):
        with tempfile.TemporaryDirectory() as root, patch.object(c, "_now", side_effect=[100.0, 103.0, 110.0]):
            job = {"id": "cde-stage-time", "dir": root, "status": "running",
                   "stage_times": {}, "progress": 0}
            c._set_stage(job, "source")
            c._set_stage(job, "analysis")
            c._set_stage(job, "edl")
            self.assertEqual(job["stage_times"]["source"]["seconds"], 3.0)
            self.assertEqual(job["stage_times"]["analysis"]["seconds"], 7.0)

    def test_turn_completion_is_required_and_status_is_recorded(self):
        job = {"id": "cde-turn", "dir": tempfile.mkdtemp(), "status": "running", "stage_times": {}, "progress": 0}
        proc = {}
        c._handle_event(job, proc, {"method": "turn/completed", "params": {"status": "completed"}})
        self.assertTrue(proc["turn_completed"])
        self.assertTrue(proc["turn_succeeded"])
        proc = {}
        c._handle_event(job, proc, {"method": "turn/completed", "params": {"status": "failed"}})
        self.assertTrue(proc["turn_completed"])
        self.assertFalse(proc["turn_succeeded"])

    def test_nested_token_usage_is_aggregated_for_the_ui(self):
        job = {"id": "cde-tokens", "dir": tempfile.mkdtemp(), "status": "running", "stage_times": {}, "progress": 0}
        c._handle_event(job, {}, {"method": "thread/tokenUsage/updated", "params": {
            "tokenUsage": {"total": {"totalTokens": 451630, "inputTokens": 449036,
                                       "outputTokens": 2594, "cachedInputTokens": 397328,
                                       "reasoningOutputTokens": 760}, "modelContextWindow": 258400},
        }})
        self.assertEqual(job["token_usage"]["total_tokens"], 451630)
        self.assertEqual(job["token_usage"]["input_tokens"], 449036)
        self.assertEqual(job["token_usage"]["output_tokens"], 2594)
        self.assertEqual(job["token_usage"]["model_context_window"], 258400)

    def test_cumulative_token_usage_is_not_overwritten_by_last_turn_usage(self):
        job = {"id": "cde-cumulative-tokens", "dir": tempfile.mkdtemp(), "status": "running",
               "stage_times": {}, "progress": 0}
        c._handle_event(job, {}, {"method": "thread/tokenUsage/updated", "params": {
            "tokenUsage": {
                "total": {"totalTokens": 7769350, "inputTokens": 7736021, "outputTokens": 33329},
                "last": {"totalTokens": 95549, "inputTokens": 94708, "outputTokens": 841},
                "modelContextWindow": 258400,
            },
        }})
        self.assertEqual(job["token_usage"]["total_tokens"], 7769350)
        self.assertEqual(job["token_usage"]["last_total_tokens"], 95549)
        self.assertEqual(job["token_usage"]["last_output_tokens"], 841)

    def test_stdout_reader_can_be_polled_while_pipe_has_no_event(self):
        class BlockingStdout:
            def __init__(self):
                self.started = threading.Event()
                self.release = threading.Event()

            def readline(self):
                self.started.set()
                self.release.wait(2)
                return b""

        class Process:
            pass

        stdout = BlockingStdout()
        events = __import__("queue").Queue()
        thread = threading.Thread(target=c._stdout_reader, args=(SimpleNamespace(stdout=stdout), events), daemon=True)
        thread.start()
        self.assertTrue(stdout.started.wait(1))
        with self.assertRaises(__import__("queue").Empty):
            events.get(timeout=0.05)
        stdout.release.set()
        thread.join(1)
        self.assertIs(c._EVENT_EOF, events.get(timeout=1))

    def test_app_server_exit_without_successful_turn_is_error(self):
        class Stdout:
            def __init__(self):
                self.closed = False
                self.lines = [json.dumps({"id": 2, "result": {"thread": {"id": "thread-1"}}}).encode() + b"\n"]

            def readline(self):
                if self.lines:
                    return self.lines.pop(0)
                self.closed = True
                return b""

        class Process:
            def __init__(self):
                self.stdout = Stdout()
                self.stderr = []
                self.turn_started = False

                def write(value):
                    if b'"method": "turn/start"' in value:
                        self.turn_started = True

                self.stdin = SimpleNamespace(write=write, flush=lambda: None)

            def poll(self):
                return 1 if self.stdout.closed and self.turn_started else None

            def terminate(self):
                self.stdout.closed = True

            def kill(self):
                self.stdout.closed = True

            def wait(self, timeout=None):
                return 1

        job = {"id": "cde-exit", "user": "local", "dir": tempfile.mkdtemp(), "workspace": tempfile.mkdtemp(),
               "status": "running", "stage_times": {}, "progress": 0, "source": {"sha256": "x"},
               "options": {"count": 1, "min_duration": 30, "max_duration": 60}, "source_path": "missing.mp4"}
        with patch.object(c, "_codex_executable", return_value="codex"), patch.object(c.subprocess, "Popen", return_value=Process()):
            with self.assertRaisesRegex(RuntimeError, "without a successful turn/completed"):
                c._run_codex_turn(job, "test")

    def test_active_cancel_finishes_when_app_server_is_silent(self):
        class Stdout:
            def __init__(self):
                self.lines = [json.dumps({"id": 2, "result": {"thread": {"id": "thread-1"}}}).encode() + b"\n"]
                self.release = threading.Event()

            def readline(self):
                if self.lines:
                    return self.lines.pop(0)
                self.release.wait(2)
                return b""

        class Process:
            def __init__(self):
                self.stdout = Stdout()
                self.stderr = []
                self.turn_started = threading.Event()
                self.stdin = SimpleNamespace(write=self.write, flush=lambda: None)

            def write(self, value):
                if b'"method": "turn/start"' in value:
                    self.turn_started.set()

            def poll(self):
                return None

            def terminate(self):
                self.stdout.release.set()

            def kill(self):
                self.stdout.release.set()

            def wait(self, timeout=None):
                return 0

        process = Process()
        job = {"id": "cde-silent-cancel", "user": "local", "dir": tempfile.mkdtemp(), "workspace": tempfile.mkdtemp(),
               "status": "running", "stage_times": {}, "progress": 0, "source": {"sha256": "x"},
               "options": {"count": 1, "min_duration": 30, "max_duration": 60}, "source_path": "missing.mp4"}
        result = []
        with patch.object(c, "_codex_executable", return_value="codex"), patch.object(c.subprocess, "Popen", return_value=process), \
             patch.object(c, "CANCEL_GRACE_SECONDS", 0.05), patch.object(c, "EVENT_POLL_SECONDS", 0.01):
            thread = threading.Thread(target=lambda: result.append(self._run_turn_error(c._run_codex_turn, job, "test")), daemon=True)
            thread.start()
            self.assertTrue(process.turn_started.wait(1))
            job["cancel_requested"] = True
            thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertIsInstance(result[0], InterruptedError)

    def test_active_cancel_maps_interrupted_turn_to_cancelled(self):
        class Stdout:
            def __init__(self):
                self.lines = [
                    json.dumps({"id": 2, "result": {"thread": {"id": "thread-1"}}}).encode() + b"\n",
                    json.dumps({"method": "turn/completed", "params": {"status": "interrupted"}}).encode() + b"\n",
                ]

            def readline(self):
                if self.lines:
                    return self.lines.pop(0)
                return b""

        class Process:
            def __init__(self, job):
                self.stdout = Stdout()
                self.stderr = []
                self.job = job
                self.stdin = SimpleNamespace(write=self.write, flush=lambda: None)

            def write(self, value):
                if b'"method": "turn/start"' in value:
                    self.job["cancel_requested"] = True

            def poll(self):
                return None

            def terminate(self):
                return None

            def kill(self):
                return None

            def wait(self, timeout=None):
                return 0

        job = {"id": "cde-interrupted-cancel", "user": "local", "dir": tempfile.mkdtemp(),
               "workspace": tempfile.mkdtemp(), "status": "running", "stage_times": {}, "progress": 0,
               "source": {"sha256": "x"}, "options": {"count": 1, "min_duration": 30, "max_duration": 60},
               "source_path": "missing.mp4"}
        process = Process(job)
        with patch.object(c, "_codex_executable", return_value="codex"), \
             patch.object(c.subprocess, "Popen", return_value=process), \
             patch.object(c, "EVENT_POLL_SECONDS", 0.01):
            with self.assertRaises(InterruptedError):
                c._run_codex_turn(job, "test")

    @staticmethod
    def _run_turn_error(function, *args):
        try:
            function(*args)
        except Exception as exc:  # noqa: BLE001 - test captures the persisted control outcome
            return exc
        return None

    def test_cancel_queued_job_never_starts_codex(self):
        with tempfile.TemporaryDirectory() as root:
            job = {"id": "cde-queued", "user": "local", "dir": root, "status": "queued", "stage": "Queued",
                   "stage_key": "queued", "progress": 0, "stage_times": {}, "cancel_requested": False}
            with patch.object(c, "_load_job", return_value=job), patch.object(c, "_save") as save:
                result = c.cancel_job("local", "cde-queued")
            self.assertEqual(result["status"], "cancelled")
            self.assertEqual(result["stage"], "Cancelled before execution")
            save.assert_called()

    def test_restart_marks_active_jobs_interrupted_and_resumable(self):
        with tempfile.TemporaryDirectory() as root:
            user = Path(root) / "u_local" / c.JOB_ROOT_NAME / "cde-restart"
            user.mkdir(parents=True)
            (user / "job.json").write_text(json.dumps({"id": "cde-restart", "status": "cancelling"}), encoding="utf-8")
            with patch.object(c.config, "USERS_DIR", Path(root)), patch.object(c, "_jobs", {}):
                c._load_all()
                row = c._jobs[("u_local", "cde-restart")]
            self.assertEqual(row["status"], "interrupted")
            self.assertEqual(row["recovered_from_status"], "cancelling")
            self.assertFalse(row["cancel_requested"])

    def test_resume_restarts_progress_from_zero_and_marks_cache_reuse(self):
        job = {"id": "cde-resume", "status": "error", "progress": 90,
               "dir": tempfile.mkdtemp(), "resume_count": 0}
        with patch.object(c, "_load_job", return_value=job), patch.object(c, "_save"), \
             patch.object(c._queue, "put"):
            result = c.resume_job("local", "cde-resume")
        self.assertEqual(result["progress"], 0.0)
        self.assertEqual(result["progress_source"], "resume_restart")
        self.assertTrue(result["cache_reused"])

    def test_targeted_repair_restarts_progress_without_a_fake_milestone(self):
        job = {"id": "cde-repair-progress", "status": "partial", "progress": 90,
               "dir": tempfile.mkdtemp(), "repair_count": 0}
        with patch.object(c, "_load_job", return_value=job), patch.object(c, "_save"), \
             patch.object(c._queue, "put"):
            result = c.repair_job("local", "cde-repair-progress", "check one confirmed crop defect")
        self.assertEqual(result["progress"], 0.0)
        self.assertEqual(result["progress_source"], "repair_restart")

    def test_postflight_uses_latest_revision_and_all_acceptance_statuses(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            workspace = root / "production"
            source = root / "source.mp4"
            source.write_bytes(b"source")
            for clip, revision, technical, artistic in (("clip-01", "r0", "PASS", "PASS"),
                                                         ("clip-01", "r1", "FAIL", "PASS"),
                                                         ("clip-02", "r0", "PASS", "NOT_RUN")):
                folder = workspace / "renders" / clip / revision
                folder.mkdir(parents=True)
                result = folder / "result.mp4"
                result.write_bytes(b"result")
                (folder / "technical.json").write_text(json.dumps({"output_sha256": "ok",
                    "technical_status": technical, "artistic_status": artistic}), encoding="utf-8")
            job = {"id": "cde-post", "dir": str(root), "workspace": str(workspace), "source_path": str(source),
                   "source": {"sha256": "ok"}, "options": {"count": 2, "min_duration": 30, "max_duration": 60},
                   "warnings": []}
            with patch.object(c, "_sha256", return_value="ok"), patch.object(c.media, "probe", return_value={"duration": 30.0, "width": 1080}), \
                 patch.object(c.subprocess, "run", return_value=SimpleNamespace(returncode=0)):
                ok = c._postflight(job)
            self.assertFalse(ok)
            self.assertEqual([(x["clip"], x["revision"]) for x in job["outputs"]], [("clip-01", "r1"), ("clip-02", "r0")])
            self.assertEqual(job["verification"]["current_revisions"], {"clip-01": "r1", "clip-02": "r0"})
            self.assertEqual(job["technical_acceptance"], "BLOCKED")
            self.assertEqual(job["artistic_acceptance"], "BLOCKED")
            self.assertEqual(job["listening_acceptance"], "NOT_RUN")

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
