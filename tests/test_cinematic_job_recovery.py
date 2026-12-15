"""Persistence, restart and cancellation contracts for cinematic jobs."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from studio import ai_budget, cinematic, config


class CinematicJobRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="peakcut-job-recovery-")
        self.root = Path(self.tmp.name)
        self.old_users = config.USERS_DIR
        self.old_jobs = cinematic._jobs
        config.USERS_DIR = self.root / "users"
        config.USERS_DIR.mkdir(parents=True)
        cinematic._jobs = {}

    def tearDown(self):
        cinematic._jobs = self.old_jobs
        config.USERS_DIR = self.old_users
        self.tmp.cleanup()

    def _write_job(self, jid, status, *, cancel_requested=False, temporary=False):
        folder = config.USERS_DIR / "u_local" / "cinematic" / jid
        folder.mkdir(parents=True)
        payload = {"id": jid, "user": "u_local", "dir": str(folder), "status": status,
                   "stage": "Building music-aligned edit plan", "progress": 0.48,
                   "cancel_requested": cancel_requested, "options": {"duration": 30},
                   "source": {"name": jid, "duration": 30}, "created": 1}
        path = folder / "job.json"
        if temporary:
            path.write_text("{broken", encoding="utf-8")
            path.with_suffix(path.suffix + ".tmp").write_text(json.dumps(payload), encoding="utf-8")
        else:
            cinematic._json_write(path, payload)
        return folder, payload

    def test_failure_stage_specific_kind_wins_over_generic_status(self):
        for kind, prefix in (
            ("WHOLE_ARC_RESPONSE_VALIDATION", "Whole Arc Review blocked"),
            ("STORY_LINK_RESPONSE_VALIDATION", "Story First Discovery blocked"),
            ("STORY_FIRST_PRECONDITION_SPEECH_INDEX", "Story First speech index blocked"),
            ("STORY_FIRST_GRAPH_UNAVAILABLE", "Story First graph blocked"),
            ("BATCH_DISCOVERY_PENDING", "Batch Discovery pending"),
            ("FINAL_DIRECTOR_REQUIRED", "AI Director blocked"),
        ):
            with self.subTest(kind=kind):
                self.assertTrue(cinematic._ai_failure_stage(kind, "RESPONSE_VALIDATION_FAILED").startswith(prefix))

    def test_public_job_keeps_review_separate_from_done(self):
        folder, payload = self._write_job("cin-review", "done")
        cinematic._json_write(folder / "quality-gate.json", {
            "technical_status": "PASS", "artistic_acceptance": "NOT_RUN",
            "listening_acceptance": "NOT_RUN", "editorial_quality": {"status": "REVIEW_REQUIRED"},
        })
        result = cinematic.public_job(payload)
        self.assertEqual(result["status"], "done")
        self.assertEqual(result["quality_summary"]["technical_status"], "PASS")
        self.assertEqual(result["quality_summary"]["artistic_acceptance"], "NOT_RUN")
        self.assertEqual(result["quality_summary"]["rights_status"], "NOT_CONFIRMED")
        self.assertEqual(result["editorial_quality"]["status"], "REVIEW_REQUIRED")

    def test_running_jobs_become_interrupted_and_queued_jobs_remain_visible(self):
        running_dir, _ = self._write_job("cin-running", "running")
        queued_dir, _ = self._write_job("cin-queued", "queued")
        cinematic._load_all()
        self.assertEqual(cinematic._jobs["cin-running"]["status"], "interrupted")
        self.assertEqual(cinematic._jobs["cin-running"]["resource_status"], "INTERRUPTED")
        self.assertTrue(cinematic._jobs["cin-running"]["recovery_required"])
        self.assertEqual(cinematic._jobs["cin-queued"]["status"], "queued")
        persisted = json.loads((running_dir / "job.json").read_text(encoding="utf-8"))
        self.assertEqual(persisted["status"], "interrupted")
        self.assertEqual(json.loads((queued_dir / "job.json").read_text(encoding="utf-8"))["status"], "queued")

    def test_cancelled_queued_job_is_terminal_and_worker_will_skip_it(self):
        folder, payload = self._write_job("cin-cancel", "queued")
        payload["user"] = "u_local"
        payload["dir"] = str(folder)
        cinematic._jobs[payload["id"]] = payload
        result = cinematic.cancel_job("u_local", "cin-cancel")
        self.assertEqual(result["status"], "cancelled")
        self.assertFalse(cinematic.any_running())
        self.assertEqual(cinematic._jobs["cin-cancel"]["resource_status"], "CANCELLED")
        cinematic._queue.put("cin-cancel")
        self.assertEqual(cinematic._queue.get_nowait(), "cin-cancel")
        cinematic._queue.task_done()

    def test_atomic_job_write_recovers_valid_temporary_record(self):
        self._write_job("cin-temp", "running", temporary=True)
        cinematic._load_all()
        self.assertEqual(cinematic._jobs["cin-temp"]["status"], "interrupted")

    def test_active_job_duration_is_not_reported_as_zero_insufficient_material(self):
        folder, payload = self._write_job("cin-active", "running")
        payload["user"] = "u_local"
        payload["dir"] = str(folder)
        cinematic._jobs[payload["id"]] = payload
        public = cinematic.public_job(payload)
        self.assertEqual(public["duration_summary"]["reason_key"], "planning")
        self.assertIsNone(public["duration_summary"]["available"])

    def test_public_job_does_not_embed_internal_director_cache(self):
        folder, payload = self._write_job("cin-public", "running")
        payload.update({"user": "u_local", "dir": str(folder),
                        "effective_options": {"duration": 30, "_cached_global_discovery": {"blob": "x" * 200000}}})
        cinematic._jobs[payload["id"]] = payload
        encoded = json.dumps(cinematic.public_job(payload), ensure_ascii=False)
        self.assertLess(len(encoded), 50000)
        self.assertNotIn("cached_global_discovery", encoded)

    def test_paid_discovery_preview_is_no_call_and_bound_to_one_job(self):
        folder, payload = self._write_job("cin-paid-preview", "error")
        source = folder / "source.mkv"
        source.write_bytes(b"source-bound-test")
        source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
        ledger_path = folder / "ai-budget-ledger.json"
        ai_budget.BudgetLedger(ledger_path, 1.0, 4096).ensure()
        payload.update({
            "user": "u_local", "dir": str(folder), "source_path": str(source),
            "source_store_path": str(source), "source_sha256": source_sha,
            "ai_budget_ledger_path": str(ledger_path),
            "effective_options": {"product_profile": cinematic.STORY_PRODUCT_PROFILE,
                                  "story_arc_mode": "story_first", "director_budget_usd": 1.0,
                                  "discovery_model": "google/gemini-3.1-flash-lite"},
        })
        cinematic._jobs[payload["id"]] = payload
        preview = cinematic._paid_discovery_retry_preview(payload)
        self.assertEqual(preview["status"], "AVAILABLE")
        self.assertEqual(preview["scope"], "single_job")
        self.assertTrue(preview["request_digest"])
        self.assertEqual(json.loads(ledger_path.read_text(encoding="utf-8"))["attempts"], [])
        self.assertEqual(cinematic._paid_discovery_retry_preview(payload)["request_digest"], preview["request_digest"])

    def test_paid_discovery_preview_blocks_related_running_sibling(self):
        folder, payload = self._write_job("cin-paid-parent", "error")
        source = folder / "source.mkv"
        source.write_bytes(b"source-bound-test")
        source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
        ledger_path = folder / "ai-budget-ledger.json"
        ai_budget.BudgetLedger(ledger_path, 1.0, 4096).ensure()
        payload.update({"user": "u_local", "dir": str(folder), "source_path": str(source),
                        "source_store_path": str(source), "source_sha256": source_sha,
                        "ai_budget_ledger_path": str(ledger_path),
                        "effective_options": {"product_profile": cinematic.STORY_PRODUCT_PROFILE,
                                              "story_arc_mode": "story_first", "batch_id": "batch-test",
                                              "batch_total": 3, "director_budget_usd": 1.0,
                                              "discovery_model": "google/gemini-3.1-flash-lite"}})
        sibling = dict(payload, id="cin-paid-sibling", status="running",
                       effective_options=dict(payload["effective_options"]))
        cinematic._jobs[payload["id"]] = payload
        cinematic._jobs[sibling["id"]] = sibling
        preview = cinematic._paid_discovery_retry_preview(payload)
        self.assertEqual(preview["status"], "BLOCKED")
        self.assertEqual(preview["reason"], "related_active_job")

    def test_paid_discovery_confirmation_rejects_stale_digest_without_queueing(self):
        folder, payload = self._write_job("cin-paid-stale", "error")
        source = folder / "source.mkv"
        source.write_bytes(b"source-bound-test")
        source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
        ledger_path = folder / "ai-budget-ledger.json"
        ai_budget.BudgetLedger(ledger_path, 1.0, 4096).ensure()
        payload.update({
            "user": "u_local", "dir": str(folder), "source_path": str(source),
            "source_store_path": str(source), "source_sha256": source_sha,
            "ai_budget_ledger_path": str(ledger_path),
            "effective_options": {"product_profile": cinematic.STORY_PRODUCT_PROFILE,
                                  "story_arc_mode": "story_first", "director_budget_usd": 1.0,
                                  "discovery_model": "google/gemini-3.1-flash-lite"},
        })
        cinematic._jobs[payload["id"]] = payload
        preview = cinematic._paid_discovery_retry_preview(payload)
        with self.assertRaises(ValueError):
            cinematic.authorize_paid_discovery_retry("u_local", payload["id"], {
                "confirm": True,
                "request_digest": "stale-digest",
                "estimated_max_cost_usd": preview["estimated_max_cost_usd"],
            })
        self.assertNotIn("paid_retry_child_id", payload)
        self.assertEqual(json.loads(ledger_path.read_text(encoding="utf-8"))["attempts"], [])

    def test_startup_keeps_heavy_records_lazy_and_hydrates_for_mutation(self):
        folder, payload = self._write_job("cin-lazy", "done")
        payload.update({
            "user": "u_local", "dir": str(folder),
            "effective_options": {"duration": 30, "_cached_global_discovery": {"blob": "x" * 200000}},
            "cached_director_notes": {"response": "x" * 200000},
            "_cached_discovery_notes": {"blob": "x" * 200000},
        })
        cinematic._json_write(folder / "job.json", payload)
        cinematic._load_all()
        loaded = cinematic._jobs["cin-lazy"]
        self.assertNotIn("cached_director_notes", loaded)
        self.assertNotIn("_cached_discovery_notes", loaded)
        self.assertNotIn("_cached_global_discovery", loaded["effective_options"])
        hydrated = cinematic.get_job("u_local", "cin-lazy")
        self.assertIn("cached_director_notes", hydrated)
        self.assertIn("_cached_discovery_notes", hydrated)
        self.assertIn("_cached_global_discovery", hydrated["effective_options"])


if __name__ == "__main__":
    unittest.main()
