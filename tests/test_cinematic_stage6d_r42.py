"""Persisted r42 solver regression and independent reachability check."""
from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path
import unittest

from studio import cinematic_stage6d as stage6d


FIXTURE = Path(__file__).parent / "fixtures" / "stage6d_r42_solver.json.gz.b64"


def _fixture():
    return json.loads(gzip.decompress(base64.b64decode(FIXTURE.read_text(encoding="ascii"))).decode("utf-8"))


def _bounds(row):
    return float(row.get("source_in") or 0), float(row.get("source_out") or 0)


def _footprint(variant):
    return tuple(sorted((str(row.get("parent_shot_id") or row.get("source_id") or ""),
                         round(_bounds(row)[0], 3), round(_bounds(row)[1], 3))
                        for row in variant.get("source_intervals") or []))


def _overlap(left, right):
    return any(min(a[2], b[2]) - max(a[1], b[1]) > 0.001 for a in left for b in right)


def _independent_exact_reference(input_data, target_frames):
    """Exact frame/interval DP for the bounded reference material.

    This deliberately does not call production helpers.  It enumerates every
    non-overlapping subset of visual variants in a block and retains every
    distinct (frames, source footprint) state; the fixture keeps this domain
    small enough for exhaustive verification.
    """
    by_block = {str(row.get("block_id")): row for row in input_data.get("capacity_variants") or []}
    states = {(0, ()): ()}
    for block_id in input_data.get("sequence", {}).get("block_ids") or []:
        row = by_block.get(str(block_id), {})
        variants = [variant for variant in row.get("variants") or []
                    if variant.get("eligible", True) and int(variant.get("duration_frames") or 0) > 0]
        visual = bool(variants) and all(
            str(variant.get("variant_kind") or "") in {"visual_interlude", "visual_block"} and
            not variant.get("required_dialogue_unit_ids") for variant in variants)
        options = {(0, ()): ()}
        if visual:
            for variant in variants:
                duration = int(variant["duration_frames"])
                footprint = _footprint(variant)
                for (frames, used), selected in list(options.items()):
                    if frames + duration > target_frames or _overlap(footprint, used):
                        continue
                    key = (frames + duration, tuple(sorted(set(used + footprint))))
                    options.setdefault(key, selected + (str(variant.get("variant_id")),))
        else:
            for variant in variants:
                options[(int(variant["duration_frames"]), _footprint(variant))] = (
                    str(variant.get("variant_id")),)
        required = bool(row.get("required_dialogue_unit_ids"))
        if not required:
            options[(0, ())] = ()
        next_states = {}
        for (frames, used), selected in states.items():
            for (duration, footprint), additions in options.items():
                if frames + duration > target_frames or _overlap(footprint, used):
                    continue
                key = (frames + duration, tuple(sorted(set(used + footprint))))
                next_states.setdefault(key, selected + additions)
        states = next_states
    exact = next((selected for (frames, _used), selected in states.items() if frames == target_frames), None)
    if exact is not None:
        return {"status": "FEASIBLE", "frames": target_frames, "selected_variant_ids": list(exact),
                "states": len(states)}
    return {"status": "INFEASIBLE", "frames": max((frames for frames, _used in states), default=0),
            "selected_variant_ids": [], "states": len(states)}


class R42SolverRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _fixture()

    def test_persisted_r42_reproduces_290_without_media_or_ai(self):
        failed = self.data["persisted_failed_solver_input"]
        result = stage6d.solve_semantic_timeline(
            failed["capacity_variants"], failed["sequence"], self.data["target_frames"], beam_width=256)
        self.assertEqual(result["total_frames"], failed["expected_total_frames"])
        self.assertEqual(result["reachability_status"], "INSUFFICIENT_VERIFIED_MATERIAL")
        self.assertEqual(result["status"], "BLOCKED")

    def test_bounded_solver_does_not_claim_saved_290_is_infeasible(self):
        failed = self.data["persisted_failed_solver_input"]
        result = stage6d.solve_semantic_timeline(
            failed["capacity_variants"], failed["sequence"], self.data["target_frames"], beam_width=8)
        self.assertEqual(result["total_frames"], failed["expected_total_frames"])
        self.assertEqual(result["reachability_status"], "INSUFFICIENT_VERIFIED_MATERIAL")
        self.assertNotEqual(result["reachability_status"], "INFEASIBLE")

    def test_fixed_production_solver_and_independent_reference_both_reach_900(self):
        fixed = self.data["fixed_solver_input"]
        production = stage6d.solve_semantic_timeline(
            fixed["capacity_variants"], fixed["sequence"], self.data["target_frames"], beam_width=8)
        self.assertEqual(production["reachability_status"], "FEASIBLE")
        self.assertEqual(production["total_frames"], self.data["target_frames"])

        # The reference domain is a source-backed witness subset retained from
        # the same r42 candidate material.  Exhaustive search over it proves
        # feasibility without relying on the production beam or score.
        witness_ids = {
            "b0081:variant-001", "b0090:variant-001", "b0104:variant-001",
            "b0204:variant-001", "b0205:variant-001", "b0341:variant-001",
            "b0341:variant-046", "b0441:variant-001", "b0546:variant-001",
            "b0331:variant-001", "b0331:variant-061", "b0502:variant-001",
            "b0304:variant-001", "b0206:variant-001", "b0206:variant-056",
            "b0179:variant-001", "b0179:variant-031", "b0495:variant-024",
        }
        reference = {"sequence": fixed["sequence"], "capacity_variants": []}
        for row in fixed["capacity_variants"]:
            variants = [variant for variant in row.get("variants") or []
                        if variant.get("variant_id") in witness_ids]
            if variants:
                reference["capacity_variants"].append({**row, "variants": variants})
        checked = _independent_exact_reference(reference, self.data["target_frames"])
        self.assertEqual(checked["status"], "FEASIBLE")
        self.assertEqual(checked["frames"], self.data["target_frames"])

    def test_fixture_capacity_reconciliation_is_explicit(self):
        reconciliation = self.data["capacity_reconciliation"]
        self.assertEqual(reconciliation["global_candidate_shot_count"], 89)
        self.assertEqual(reconciliation["reused_cached_record_count"], 255)
        self.assertEqual(reconciliation["strict_candidate_count"], 300)
        self.assertEqual(reconciliation["strict_accepted_count"], 71)
        self.assertEqual(reconciliation["variant_counts"]["before_pruning"], 1924)
        self.assertEqual(reconciliation["variant_counts"]["after_pruning"], 1924)


if __name__ == "__main__":
    unittest.main()
