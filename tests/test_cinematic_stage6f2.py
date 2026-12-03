"""Stage 6F.2 automatic Narrative Director and accounting regressions."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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

    def test_source_bound_cache_loader_reuses_response_without_result_mp4(self):
        with tempfile.TemporaryDirectory(prefix="stage6f2-source-cache-") as tmp:
            root = Path(tmp)
            source = root / "source.mkv"
            source.write_bytes(b"source")
            cached_dir = root / "cached"
            cached_dir.mkdir()
            response = {"status": "available", "sequence": [{"block_id": "block-1"}],
                        "semantic_provenance": {"source_sha256": "sha-source"}}
            (cached_dir / "ai-scene-selection.json").write_text(json.dumps(response), encoding="utf-8")
            current = {"id": "new", "user": "u_local", "dir": str(root / "new"),
                       "source_path": str(source), "source_sha256": "sha-source"}
            cached = {"id": "cached", "user": "u_local", "dir": str(cached_dir),
                      "source_path": str(source), "source_sha256": "sha-source"}
            blocked_dir = root / "blocked"
            blocked_dir.mkdir()
            (blocked_dir / "ai-scene-selection.json").write_text(json.dumps(
                {"status": "BLOCKED", "director_response_status": "STALE_INVALIDATED",
                 "director_sequence": [{"block_id": "stale"}],
                 "semantic_provenance": {"source_sha256": "sha-source"}}), encoding="utf-8")
            os.utime(blocked_dir / "ai-scene-selection.json", (9999999999, 9999999999))
            blocked = {"id": "blocked", "user": "u_local", "dir": str(blocked_dir),
                       "source_path": str(source), "source_sha256": "sha-source"}
            with patch.object(cinematic, "_all_jobs", return_value=[current, cached, blocked]):
                loaded, source_name = cinematic._cached_narrative_director_response(current)
            self.assertEqual(source_name, "cached_job:cached:ai-scene-selection.json")
            self.assertEqual(loaded["sequence"][0]["block_id"], "block-1")
            self.assertEqual(loaded["director_response_mode"], "cached_source_bound")

    def test_source_bound_event_cache_accepts_current_semantic_schema(self):
        current = cinematic.SEMANTIC_VERSION
        self.assertTrue(cinematic._cached_event_analysis_is_current(
            {"version": current, "events": [{"id": "event-1"}]}))
        self.assertFalse(cinematic._cached_event_analysis_is_current(
            {"version": "cinematic-semantic-4", "events": [{"id": "event-1"}]}))

    def test_director_package_selects_deterministic_source_bound_subset(self):
        with tempfile.TemporaryDirectory(prefix="stage6f2-package-") as tmp:
            root = Path(tmp)
            candidates = []
            for index in range(40):
                candidates.append({"candidate_id": f"narrative-{1000 + index}", "text": "source text"})
            for candidate_id in ("narrative-0011", "narrative-0023"):
                candidates.append({"candidate_id": candidate_id, "text": "source text", "complete_utterance": True,
                                   "source_timestamps": [{"start": 1, "end": 2}],
                                   "visual_candidates": [{"source_id": "shot-1", "source_in": 1, "source_out": 2,
                                                           "duration_seconds": 1, "identity_evidence": {"status": "confirmed"},
                                                           "strict_vertical_crop_evidence": {"status": "confirmed"}}]})
            package = cinematic._build_narrative_director_input_package(
                {"dir": str(root), "source_sha256": "sha-source",
                 "source": {"name": "source.mkv", "duration": 120}},
                cinematic.normalize_options({"edit_mode": "narrative_character_edit",
                                              "planning_mode": "semantic_director",
                                              "edit_focus_text": "Гай (Guy), главный герой"}),
                {"candidates": candidates, "provenance": {"source": "local-index"}},
                [{"id": "shot-1", "start": 1, "end": 2}],
                [{"id": "event-1", "start": 1, "end": 2, "description": "source event"}])
            included = {row["candidate_id"] for row in package["candidates"]}
            self.assertEqual(package["selection"]["full_candidate_count"], len(candidates))
            self.assertEqual(package["selection"]["submitted_candidate_count"], len(included))
            self.assertNotIn("forced_candidate_ids", package["selection"])
            self.assertTrue(package["director_requirements"]["do_not_invent_dialogue_or_events"])
            self.assertEqual(package["director_requirements"]["target_policy"],
                             "experimental_60_percent_target_up_to_40_percent_confirmed_context")
            self.assertEqual(package["budget_plan"]["proposal_max_usd"], 0.10)

    def test_narrative_solver_caps_context_without_identity_credit(self):
        rows = [
            {"block_id": "target", "variants": [{
                "block_id": "target", "variant_id": "target-v1", "eligible": True,
                "duration_frames": 540, "duration": 18, "identity_credited": True,
                "variant_kind": "visual_interlude", "source_intervals": [{"source_id": "s1", "source_in": 0, "source_out": 18, "anchor_class": "target_character", "identity_evidence": {"status": "confirmed", "identity_credited": True}}],
            }]},
            {"block_id": "context", "variants": [{
                "block_id": "context", "variant_id": "context-v1", "eligible": True,
                "duration_frames": 360, "duration": 12, "identity_credited": False,
                "anchor_classes": ["context_face"], "variant_kind": "visual_interlude",
                "source_intervals": [{"source_id": "s2", "source_in": 20, "source_out": 32, "anchor_class": "context_face", "identity_evidence": {"status": "not_applicable", "identity_credited": False}}],
            }]},
        ]
        result = stage6d.solve_semantic_timeline(
            rows, {"block_ids": ["target", "context"], "rows": [
                {"block_id": "target", "transition_reason": "target"},
                {"block_id": "context", "transition_reason": "context"},
            ]}, 900, max_context_frames=360)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["total_frames"], 900)
        self.assertEqual(result["target_identity_frames"], 540)
        self.assertEqual(result["context_frames"], 360)



class IntervalContextAccountingRegression(unittest.TestCase):
    @staticmethod
    def interval(name, start, end, anchor):
        return {"source_id": name, "source_in": start, "source_out": end,
                "anchor_class": anchor,
                "identity_evidence": {"status": "confirmed", "identity_credited": anchor == "target_character"},
                "crop_evidence": {"status": "confirmed"}}

    def variant(self, block, intervals, frames, unit=None):
        classes = sorted({str(row.get("anchor_class") or "unknown") for row in intervals})
        return {"block_id": block, "variant_id": block + ":v1", "source_intervals": intervals,
                "duration_frames": frames, "duration": frames / 30,
                "eligible": True, "anchor_classes": classes,
                "identity_credited": classes == ["target_character"],
                "required_dialogue_unit_ids": [unit] if unit else [],
                "variant_kind": "dialogue_block" if unit else "visual_interlude"}

    def solve(self, variants, frames, limit, required=True):
        return stage6d.solve_semantic_timeline(
            [{"block_id": v["block_id"], "variants": [v]} for v in variants],
            {"block_ids": [v["block_id"] for v in variants],
             "rows": [{"block_id": v["block_id"], "required": required,
                       "required_dialogue_unit_ids": v["required_dialogue_unit_ids"],
                       "transition_reason": "source-backed"} for v in variants]},
            frames, fps=30, max_context_frames=limit)

    def test_two_atomic_mixed_dialogues_keep_both_under_context_limit(self):
        # Three and seven source shots, with fractional frame boundaries.
        a = self.variant("a", [self.interval("a1", 10, 13.06, "target_character"),
                                self.interval("a2", 13.06, 15.06, "context_face"),
                                self.interval("a3", 15.06, 15.72, "target_character")], 172, "ua")
        spans = [(0.58, "context_face"), (4, "target_character"), (2, "context_face"),
                 (1, "context_face"), (1.5, "context_face"), (2, "target_character"), (0.16, "context_face")]
        cursor, rows = 30.0, []
        for i, (duration, anchor) in enumerate(spans):
            rows.append(self.interval("b" + str(i), cursor, round(cursor + duration, 3), anchor))
            cursor = round(cursor + duration, 3)
        b = self.variant("b", rows, 337, "ub")
        visuals = self.variant("visual", [self.interval("v", 60, 73.033, "target_character")], 391)
        result = self.solve([a, b, visuals], 900, 360)
        self.assertEqual(result["status"], "PASS", result)
        self.assertEqual(result["required_dialogue_unit_ids"], ["ua", "ub"])
        self.assertEqual(result["target_identity_frames"], 683)
        self.assertEqual(result["context_frames"], 217)
        self.assertEqual(result["unknown_frames"], 0)
        self.assertEqual(result["remainder_frames"], 0)
        self.assertEqual(len(result["source_intervals"]), 11)
        blocked = self.solve([a, b, visuals], 900, 216)
        self.assertEqual(blocked["status"], "BLOCKED")

    def test_unknown_and_missing_frames_cannot_receive_identity_credit(self):
        for anchor in ("unknown", "unclassified", "", None):
            with self.subTest(anchor=anchor):
                interval = self.interval("u", 0, 2, anchor)
                variant = self.variant("u", [interval], 60)
                variant["identity_credited"] = True  # stale/misleading aggregate
                result = self.solve([variant], 60, 24)
                self.assertEqual(result["status"], "BLOCKED")
        row = self.interval("missing", 0, 2, "target_character")
        del row["anchor_class"]
        v = self.variant("missing", [row], 60)
        v["identity_credited"] = True
        self.assertEqual(self.solve([v], 60, 24)["status"], "BLOCKED")
        v = self.variant("short", [self.interval("s", 0, 1, "target_character")], 60)
        self.assertEqual(self.solve([v], 60, 24)["status"], "BLOCKED")
        v = self.variant("long", [self.interval("s", 0, 2, "target_character")], 30)
        self.assertEqual(self.solve([v], 30, 12)["status"], "BLOCKED")

    def test_unverified_target_not_credited(self):
        row = self.interval("u", 0, 2, "target_character")
        row["identity_evidence"] = {"status": "not_confirmed"}
        self.assertEqual(self.solve([self.variant("u", [row], 60)], 60, 24)["status"], "BLOCKED")

    def test_cumulative_rounding_does_not_create_or_lose_frames(self):
        rows = [self.interval("a", 0, .051, "target_character"),
                self.interval("b", .051, .102, "context_face"),
                self.interval("c", .102, .153, "target_character")]
        v = self.variant("rounding", rows, 5, "u")
        counts = stage6d._variant_frame_accounting(v, 30)
        self.assertEqual(sum(counts.values()), 5)
        self.assertEqual(counts, {"target": 4, "context": 1, "unknown": 0, "remainder": 0})
        self.assertEqual(self.solve([v], 5, 1)["status"], "PASS")

    def test_context_limit_still_blocks_over_budget(self):
        v = self.variant("mixed", [self.interval("a", 0, 5, "target_character"),
                                   self.interval("b", 5, 10, "context_face")], 300, "u")
        self.assertEqual(self.solve([v], 300, 120)["status"], "BLOCKED")
        self.assertEqual(self.solve([v], 300, 150)["status"], "PASS")

    def test_legacy_unconstrained_behavior_remains_available(self):
        v = self.variant("mixed", [self.interval("a", 0, 5, "target_character"),
                                   self.interval("b", 5, 10, "context_face")], 300, "u")
        result = self.solve([v], 300, None)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["context_frames"], 300)


if __name__ == "__main__":
    unittest.main()
