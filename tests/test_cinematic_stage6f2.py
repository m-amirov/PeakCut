"""Stage 6F.2 automatic Narrative Director and accounting regressions."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from studio import cinematic
from studio import cinematic_stage6d as stage6d


class NarrativeProfileTests(unittest.TestCase):
    def test_narrative_defaults_to_semantic_profile_without_lowering_strict_mode(self):
        legacy = cinematic.normalize_options({"edit_mode": "narrative_character_edit"})
        narrative = cinematic.normalize_options({"edit_mode": "narrative_character_edit",
                                                  "planning_mode": "semantic_director"})
        strict = cinematic.normalize_options({"edit_mode": "character_edit"})
        self.assertEqual(legacy["planning_mode"], "stage6c5")
        self.assertEqual(narrative["planning_mode"], "semantic_director")
        self.assertEqual(narrative["narrative_context_policy"], "allow_dialogue_context")
        self.assertEqual(narrative["effects_intensity_percent"], 25)
        self.assertEqual(strict["planning_mode"], "stage6c5")

    def test_context_variant_is_geometry_eligible_without_target_credit(self):
        blocks = [{"id": "block-1", "source_event_id": "event-1", "source_intervals": [{"source_id": "shot-context", "start": 0, "end": 2}],
                   "dialogue_units": [], "block_type": "visual"}]
        scenes = [{"id": "shot-context", "start": 0, "end": 2, "duration": 2}]
        approved = [{"id": "shot-context", "source_in": 0, "source_out": 2,
                     "anchor_class": "context_face",
                     "identity_evidence": {"status": "not_applicable", "identity_credited": False},
                     "crop_evidence": {"status": "confirmed"},
                     "dialogue_boundary_evidence": {"status": "confirmed"}}]
        variants = stage6d.block_capacity_variants(blocks, scenes, approved)
        variant = variants[0]["variants"][-1]
        self.assertTrue(variant["eligible"])
        self.assertFalse(variant["identity_credited"])
        self.assertEqual(variant["anchor_classes"], ["context_face"])

    def test_accounting_has_explicit_remainder_and_sums_to_timeline(self):
        plan = {"segments": [
            {"timeline_in": 0, "timeline_out": 4},
            {"timeline_in": 4, "timeline_out": 7},
            {"timeline_in": 7, "timeline_out": 8},
            {"timeline_in": 8, "timeline_out": 10},
        ]}
        rows = [
            {"mode": "crop_dynamic", "anchor_class": "target_character", "target_time_coverage": 0.5},
            {"mode": "crop_dynamic", "anchor_class": "context_face", "target_time_coverage": 1, "identity_credited": False},
            {"mode": "crop_dynamic", "anchor_class": "unknown", "target_time_coverage": 0, "identity_credited": False},
        ]
        report = cinematic.character_coverage_report(plan, rows)
        self.assertEqual(report["accounting_status"], "PASS")
        self.assertAlmostEqual(report["accounting_sum_seconds"], report["total_edit_seconds"])
        self.assertGreater(report["remaining_frame_seconds"], 0)
        self.assertEqual(report["remaining_frame_classification"], "unproven_or_unclassified_time")
        self.assertEqual(report["context_frames_identity_credit"], 0.0)

    def test_stale_narrative_response_is_blocked_without_template_fallback(self):
        blocks = [{"id": "block-1"}]
        stale = {"status": "available", "theme": "old", "semantic_provenance": {"input_fingerprint": "old"},
                 "director_sequence": {"status": "PASS", "block_ids": ["block-1"], "rows": []}}
        current = {"input_fingerprint": "current"}
        result = cinematic._semantic_notes_for_current_inputs(
            stale, blocks, current, {"candidates": []},
            {"edit_mode": "narrative_character_edit"})
        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(result["director_response_status"], "STALE_INVALIDATED")
        self.assertNotIn("theme", result)
        self.assertEqual(result["paid_ai_calls"], 0)

    def test_cached_response_loader_and_budget_report_are_zero_call(self):
        with tempfile.TemporaryDirectory(prefix="stage6f2-cache-") as tmp:
            root = Path(tmp)
            fixture = root / "director.json"
            fixture.write_text(json.dumps({"status": "available", "theme": "source-backed theme",
                                           "sequence": [{"block_id": "block-1", "transition_reason": "source-backed transition"}]}), encoding="utf-8")
            old = os.environ.get("PEAKCUT_CINEMATIC_DIRECTOR_RESPONSE_FILE")
            os.environ["PEAKCUT_CINEMATIC_DIRECTOR_RESPONSE_FILE"] = str(fixture)
            try:
                response, source = cinematic._cached_narrative_director_response({"dir": str(root)})
                report = cinematic._director_budget_report({"dir": str(root)}, cinematic.normalize_options({"edit_mode": "narrative_character_edit"}), status="CACHED_RESPONSE_REUSED", source=source)
            finally:
                if old is None:
                    os.environ.pop("PEAKCUT_CINEMATIC_DIRECTOR_RESPONSE_FILE", None)
                else:
                    os.environ["PEAKCUT_CINEMATIC_DIRECTOR_RESPONSE_FILE"] = old
            self.assertEqual(source, "PEAKCUT_CINEMATIC_DIRECTOR_RESPONSE_FILE")
            self.assertEqual(response["director_response_mode"], "cached_or_test")
            self.assertEqual(response["new_paid_ai_calls_usd"], 0.0)
            self.assertEqual(report["new_paid_ai_calls_usd"], 0.0)
            self.assertEqual(report["permission"], "NOT_GRANTED")

    def test_missing_narrative_response_finishes_as_explicit_error(self):
        with tempfile.TemporaryDirectory(prefix="stage6f2-blocked-") as tmp:
            root = Path(tmp)
            job = {"id": "cin-stage6f2-blocked", "user": "u_local", "dir": str(root),
                   "source_path": str(root / "missing.mp4"), "status": "queued", "repeat": False,
                   "options": {"edit_mode": "narrative_character_edit"}}
            cinematic._run_job(job)
            self.assertEqual(job["status"], "error")
            self.assertEqual(job["stage"], "Director response required")
            self.assertEqual(job["repeat"], False)
            report = json.loads((root / "director-budget-report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "BLOCKED_PENDING_PERMISSION")
            self.assertEqual(report["new_paid_ai_calls"], 0)


if __name__ == "__main__":
    unittest.main()
