"""Compare the Stage 6F.1 external plan with the current production indexes.

This is an evidence report, not a planner bypass.  It reads only persisted
source/index/Director/solver artifacts and never contacts a provider.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "data/users/u_local/cinematic/cin-external-director-final-poc-r2-stage6f1-r2-30s"
BLOCKED = ROOT / "data/users/u_local/cinematic/cin-2e3a5d324be24c"
CACHED = ROOT / "data/users/u_local/cinematic/cin-e6fdf72aa9f848"
FIXTURE = ROOT / "tests/fixtures/stage6f4_external_plan_manifest.json"
REPORT = BLOCKED / "production-parity-report.json"


def read(path: Path, default=None):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def number(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def overlap(left, right, other_left, other_right, tolerance=0.001):
    return min(number(right), number(other_right)) - max(number(left), number(other_left)) > tolerance


def covers(left, right, other_left, other_right, tolerance=0.02):
    return number(left) <= number(other_left) + tolerance and number(right) >= number(other_right) - tolerance


def interval(row):
    return number(row.get("source_in", row.get("start"))), number(row.get("source_out", row.get("end")))


def source_ids(row):
    values = [row.get("source_id"), row.get("id")]
    values.extend(row.get("source_shot_ids") or [])
    return {str(value) for value in values if value}


def timestamps(candidate):
    rows = candidate.get("source_timestamps") or []
    intervals = [(number(row.get("start")), number(row.get("end")))
                 for row in rows if isinstance(row, dict) and number(row.get("end")) > number(row.get("start"))]
    if not intervals:
        left, right = interval(candidate)
        return (left, right) if right > left else None
    return min(row[0] for row in intervals), max(row[1] for row in intervals)


def matching_candidates(candidates, source_id, left, right):
    base = str(source_id).split("::sub-", 1)[0]
    result = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        for visual in candidate.get("visual_candidates") or []:
            if not isinstance(visual, dict):
                continue
            visual_id = str(visual.get("source_id") or "")
            vleft, vright = interval(visual)
            if (visual_id == str(source_id) or visual_id == base or
                    (vleft < vright and overlap(left, right, vleft, vright))):
                result.append((candidate, visual))
                break
    return result


def matching_audit(preflight, source_id, left, right):
    rows = []
    for row in (preflight.get("interval_audit") or []) + (preflight.get("rejected") or []):
        if not isinstance(row, dict):
            continue
        row_id = str(row.get("source_id") or "")
        row_left, row_right = interval(row)
        exact_id = row_id == str(source_id) or row_id == str(source_id).split("::sub-", 1)[0]
        exact_range = abs(row_left - left) <= 0.02 and abs(row_right - right) <= 0.02
        if (exact_id or exact_range) and exact_range:
            rows.append(row)
    return rows


def matching_block(blocks, source_id, left, right):
    base = str(source_id).split("::sub-", 1)[0]
    result = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        for source in block.get("source_intervals") or []:
            if not isinstance(source, dict):
                continue
            sid = str(source.get("source_id") or "")
            sleft, sright = interval(source)
            if (sid in {str(source_id), base} or (sleft < sright and overlap(left, right, sleft, sright))) \
                    and overlap(left, right, sleft, sright):
                result.append(block)
                break
    return result


def _external_sequence_rows(external_segments, segment_index):
    """Return the source/timeline sequence owning one external row."""
    if not isinstance(external_segments, list) or not (0 <= int(segment_index) < len(external_segments)):
        return []
    current = external_segments[int(segment_index)]
    current_candidate = str(current.get("candidate_id") or "")
    current_base = str(current.get("source_id") or "").split("::sub-", 1)[0]
    current_block = str(current.get("semantic_block_id") or "")
    scoped = []
    for ordinal, row in enumerate(external_segments):
        if not isinstance(row, dict):
            continue
        row_candidate = str(row.get("candidate_id") or "")
        row_base = str(row.get("source_id") or "").split("::sub-", 1)[0]
        row_block = str(row.get("semantic_block_id") or "")
        if ((current_candidate and row_candidate == current_candidate) or
                (current_base and row_base == current_base) or
                (current_block and row_block == current_block)):
            scoped.append((ordinal, row))
    if not scoped:
        scoped = [(int(segment_index), current)]
    return [row for _ordinal, row in sorted(
        scoped, key=lambda item: (number(item[1].get("source_in")),
                                  number(item[1].get("timeline_in")), item[0]))]


def _sequence_integrity(rows, tolerance=0.02):
    """Require ordered, gap-free, non-overlapping source and timeline rows."""
    if not rows:
        return {"status": "FAIL", "reason": "empty_source_sequence"}
    source_gaps, source_overlaps, timeline_gaps, timeline_overlaps = [], [], [], []
    for previous, current in zip(rows, rows[1:]):
        source_delta = number(current.get("source_in")) - number(previous.get("source_out"))
        if source_delta > tolerance:
            source_gaps.append(round(source_delta, 6))
        elif source_delta < -tolerance:
            source_overlaps.append(round(-source_delta, 6))
        if previous.get("timeline_out") is not None and current.get("timeline_in") is not None:
            timeline_delta = number(current.get("timeline_in")) - number(previous.get("timeline_out"))
            if timeline_delta > tolerance:
                timeline_gaps.append(round(timeline_delta, 6))
            elif timeline_delta < -tolerance:
                timeline_overlaps.append(round(-timeline_delta, 6))
    if source_gaps:
        return {"status": "FAIL", "reason": "source_sequence_gap", "gaps_seconds": source_gaps}
    if source_overlaps:
        return {"status": "FAIL", "reason": "source_sequence_overlap_or_repeat", "overlaps_seconds": source_overlaps}
    if timeline_gaps:
        return {"status": "FAIL", "reason": "timeline_sequence_gap", "gaps_seconds": timeline_gaps}
    if timeline_overlaps:
        return {"status": "FAIL", "reason": "timeline_sequence_overlap_or_repeat", "overlaps_seconds": timeline_overlaps}
    return {"status": "PASS", "reason": "ordered_gap_free_source_and_timeline_sequence",
            "source_ids": [str(row.get("source_id") or "") for row in rows]}


def _sequence_covers(rows, left, right):
    ranges = sorted((number(row.get("source_in")), number(row.get("source_out")))
                    for row in rows if number(row.get("source_out")) > number(row.get("source_in")))
    cursor = number(left)
    for row_left, row_right in ranges:
        if row_right <= cursor + 0.001:
            continue
        if row_left > cursor + 0.02:
            return False
        cursor = max(cursor, row_right)
        if cursor >= number(right) - 0.02:
            return True
    return cursor >= number(right) - 0.02


def speech_status(candidates, blocks, source_id, left, right, *, external_segments=None, segment_index=None):
    sequence_rows = _external_sequence_rows(external_segments, segment_index) if segment_index is not None else []
    sequence_integrity = _sequence_integrity(sequence_rows) if sequence_rows else None
    if sequence_integrity and sequence_integrity.get("status") != "PASS":
        return {"status": "FAIL", "reason": sequence_integrity.get("reason"),
                "sequence_integrity": sequence_integrity}
    matches = matching_candidates(candidates, source_id, left, right)
    units = []
    for block in matching_block(blocks, source_id, left, right):
        units.extend(unit for unit in block.get("dialogue_units") or [] if isinstance(unit, dict))
    for candidate, _visual in matches:
        # A visual-only interval is deliberately not a speech assertion.  Its
        # VAD state is independently reported in the candidate contract and
        # must not be rejected as an incomplete utterance.
        if candidate.get("candidate_kind") == "visual_interval_without_detected_speech":
            continue
        boundary = timestamps(candidate)
        if boundary and overlap(left, right, boundary[0], boundary[1]):
            if candidate.get("complete_utterance") is False:
                return {"status": "FAIL", "reason": "candidate_incomplete_utterance",
                        "candidate_ids": [str(candidate.get("candidate_id"))]}
            if candidate.get("complete_utterance") is True and not covers(left, right, boundary[0], boundary[1]):
                if not sequence_rows or not _sequence_covers(sequence_rows, boundary[0], boundary[1]):
                    return {"status": "FAIL", "reason": "interval_truncates_complete_utterance",
                            "candidate_ids": [str(candidate.get("candidate_id"))], "utterance_interval": boundary}
    for unit in units:
        uleft, uright = number(unit.get("start")), number(unit.get("end"))
        if not overlap(left, right, uleft, uright):
            continue
        if unit.get("complete") is False or str(unit.get("boundary_proof") or "").startswith("unproven"):
            return {"status": "FAIL", "reason": "incomplete_or_unproven_dialogue_unit",
                    "dialogue_unit_id": unit.get("id"), "utterance_interval": [uleft, uright]}
        if not covers(left, right, uleft, uright):
            if not sequence_rows or not _sequence_covers(sequence_rows, uleft, uright):
                return {"status": "FAIL", "reason": "interval_truncates_complete_dialogue_unit",
                        "dialogue_unit_id": unit.get("id"), "utterance_interval": [uleft, uright],
                        "sequence_integrity": sequence_integrity}
            return {"status": "PASS", "reason": "complete_dialogue_unit_is_contained_in_contiguous_source_sequence",
                    "dialogue_unit_id": unit.get("id"), "utterance_interval": [uleft, uright],
                    "sequence_integrity": sequence_integrity}
        return {"status": "PASS", "reason": "complete_dialogue_unit_is_contained",
                "dialogue_unit_id": unit.get("id"), "sequence_integrity": sequence_integrity}
    return {"status": "NOT_APPLICABLE", "reason": "no_current_dialogue_unit_overlaps_interval",
            "sequence_integrity": sequence_integrity}


def solver_status(capacity, source_id, left, right):
    matches = []
    for row in capacity.get("variants") or []:
        if not isinstance(row, dict):
            continue
        for variant in row.get("variants") or []:
            if not isinstance(variant, dict):
                continue
            intervals = variant.get("source_intervals") or []
            if isinstance(intervals, dict):
                intervals = [intervals]
            for source in intervals:
                if not isinstance(source, dict):
                    continue
                sid = str(source.get("source_id") or "")
                sleft, sright = interval(source)
                if (sid in {str(source_id), str(source_id).split("::sub-", 1)[0]} or
                        (sleft < sright and overlap(left, right, sleft, sright))) and covers(sleft, sright, left, right):
                    matches.append({"block_id": row.get("block_id"), "variant_id": variant.get("variant_id"),
                                    "eligible": variant.get("eligible"), "duration_frames": variant.get("duration_frames")})
    eligible = [row for row in matches if row.get("eligible") is True]
    if eligible:
        return {"status": "PASS", "variants": eligible}
    if matches:
        return {"status": "FAIL", "reason": "matching_variant_not_eligible", "variants": matches}
    return {"status": "NOT_AVAILABLE", "reason": "no_exact_solver_variant"}


def replacement(preflight, left, right, anchor_class):
    midpoint = (left + right) / 2
    accepted = []
    for row in preflight.get("interval_audit") or []:
        if not isinstance(row, dict) or row.get("status") not in {"checked_accepted", "reused_cached"}:
            continue
        rleft, rright = interval(row)
        if rright <= rleft:
            continue
        if anchor_class == "context_face" and row.get("anchor_class") not in {"context_face", None, ""}:
            continue
        accepted.append((abs((rleft + rright) / 2 - midpoint), row))
    if not accepted:
        return None
    row = min(accepted, key=lambda value: value[0])[1]
    return {"source_id": row.get("source_id"), "source_in": row.get("source_in"),
            "source_out": row.get("source_out"), "anchor_class": row.get("anchor_class"),
            "basis": "nearest_currently_accepted_interval; requires fresh plan review"}


def main() -> int:
    plan = read(EXTERNAL / "edit-plan.json", {})
    blocked_job = read(BLOCKED / "job.json", {})
    source_provenance = read(EXTERNAL / "source-provenance.json", {})
    current_scenes = (read(BLOCKED / "scene-analysis.json", {}) or {}).get("scenes") or []
    candidates = (read(BLOCKED / "stage6e-narrative-candidates.json", {}) or {}).get("candidates") or []
    blocks = (read(BLOCKED / "semantic-blocks.json", {}) or {}).get("blocks") or []
    preflight = read(BLOCKED / "strict-vertical-preflight.json", {}) or {}
    capacity = read(BLOCKED / "semantic-block-capacity.json", {}) or {}
    director_package = read(BLOCKED / "director-input-package.json", {}) or {}
    director = read(CACHED / "ai-scene-selection.json", {}) or read(BLOCKED / "director-report.json", {}) or {}
    sequence = director.get("director_sequence") if isinstance(director.get("director_sequence"), dict) else {}
    approved_block_ids = {str(row.get("block_id")) for row in sequence.get("rows") or [] if isinstance(row, dict)}
    block_by_id = {str(row.get("id")): row for row in blocks if isinstance(row, dict) and row.get("id")}
    current_scene_ids = {str(row.get("id")) for row in current_scenes if isinstance(row, dict) and row.get("id")}
    external_segments = plan.get("segments") or []
    expected_scope = str((director_package.get("director_scope") or {}).get("fingerprint") or "")
    cached_scope = str(director.get("director_scope_fingerprint") or director.get("package_scope_fingerprint") or "")
    if expected_scope and cached_scope == expected_scope:
        director_scope_compatibility = {"status": "PASS", "reason": "cached Director response proves current package scope",
                                        "expected_scope": expected_scope, "supplied_scope": cached_scope}
    elif not expected_scope:
        director_scope_compatibility = {"status": "BLOCKED", "reason": "current Director Input Package has no scope fingerprint",
                                        "expected_scope": "", "supplied_scope": cached_scope}
    elif not cached_scope:
        director_scope_compatibility = {"status": "BLOCKED", "reason": "cached Director response scope is unproven",
                                        "expected_scope": expected_scope, "supplied_scope": ""}
    else:
        director_scope_compatibility = {"status": "BLOCKED", "reason": "cached Director response scope differs from current package",
                                        "expected_scope": expected_scope, "supplied_scope": cached_scope}
    rows = []
    for index, segment in enumerate(external_segments):
        source_id = str(segment.get("source_id") or "")
        base_id = source_id.split("::sub-", 1)[0]
        left, right = number(segment.get("source_in")), number(segment.get("source_out"))
        index_rows = [row for row in current_scenes if isinstance(row, dict) and
                      overlap(left, right, number(row.get("start")), number(row.get("end")))]
        covered = sorted((max(left, number(row.get("start"))), min(right, number(row.get("end"))))
                         for row in index_rows)
        index_result = {"status": "PASS" if index_rows and sum(max(0.0, end - start) for start, end in covered) >= right - left - 0.02 else "FAIL",
                        "source_id": source_id, "parent_source_id": base_id,
                        "current_scene_ids": [str(row.get("id")) for row in index_rows],
                        "reason": "current scene index covers source interval by timestamps" if index_rows else "no_current_scene_overlaps_source_interval"}
        candidate_matches = matching_candidates(candidates, source_id, left, right)
        candidate_ids = sorted({str(candidate.get("candidate_id")) for candidate, _ in candidate_matches})
        candidate_result = {"status": "PASS" if candidate_ids else "FAIL",
                            "candidate_ids": candidate_ids,
                            "candidate_kinds": sorted({str(candidate.get("candidate_kind") or "speech_candidate")
                                                       for candidate, _ in candidate_matches}),
                            "visual_matches": [{"candidate_id": str(candidate.get("candidate_id")),
                                                "source_id": visual.get("source_id"),
                                                "parent_source_id": str(visual.get("source_id") or "").split("::sub-", 1)[0],
                                                "source_in": visual.get("source_in"),
                                                "source_out": visual.get("source_out"),
                                                "kind": visual.get("kind"),
                                                "identity_status": visual.get("identity_status"),
                                                "vertical_crop_status": visual.get("vertical_crop_status"),
                                                "parent_shot_id": visual.get("parent_shot_id")}
                                               for candidate, visual in candidate_matches],
                            "reason": "current narrative candidate overlaps source interval" if candidate_ids else "no_current_narrative_candidate"}
        block_matches = matching_block(blocks, source_id, left, right)
        approved_blocks = [block for block in block_matches if str(block.get("id")) in approved_block_ids]
        director_result = {"status": "PASS" if approved_blocks and director_scope_compatibility.get("status") == "PASS" else "BLOCKED",
                           "approved_block_ids": [str(block.get("id")) for block in approved_blocks],
                           "cached_response_scope": director_scope_compatibility,
                           "reason": ("cached Director selected overlapping current block and scope is current"
                                      if approved_blocks and director_scope_compatibility.get("status") == "PASS"
                                      else director_scope_compatibility.get("reason") if director_scope_compatibility.get("status") != "PASS"
                                      else "interval_outside_cached_director_scope")}
        external_class = str(segment.get("anchor_class") or segment.get("external_anchor_class") or
                             (segment.get("crop") or {}).get("anchor_class") or "unknown")
        exact_audit = matching_audit(preflight, source_id, left, right)
        exact_accepted = [row for row in exact_audit if row.get("status") in {"checked_accepted", "reused_cached"}]
        exact_rejected = [row for row in exact_audit if row.get("status") == "rejected"]
        crop_result = {"status": "PASS" if exact_accepted else ("FAIL" if exact_rejected else "NOT_AVAILABLE"),
                       "external_anchor_class": external_class,
                       "current_rows": [{"source_id": row.get("source_id"), "status": row.get("status"),
                                         "reason": row.get("reason"), "anchor_class": row.get("anchor_class")}
                                        for row in exact_audit],
                       "reason": "exact current preflight evidence" if exact_accepted else
                                 (str(exact_rejected[0].get("reason") or "current crop rejected") if exact_rejected else
                                  "no exact current preflight evidence; parent/sub-interval proof was not promoted")}
        visual_evidence = candidate_result["visual_matches"]
        current_class = next((str(row.get("anchor_class")) for row in exact_audit if row.get("anchor_class")), "")
        if not current_class:
            context_visual = any(str(row.get("kind") or "") == "visual_context" or
                                 str(row.get("identity_status") or "").lower() in {"context", "not_applicable"}
                                 or str((row.get("identity_evidence") or {}).get("classification") or "") == "context_face"
                                 for _candidate, visual in candidate_matches
                                 for row in [{**visual, "identity_evidence": visual.get("identity_evidence") or {}}])
            target_visual = any(str(row.get("identity_status") or "").lower() == "confirmed" and
                                str(row.get("vertical_crop_status") or "").lower() == "confirmed"
                                for row in visual_evidence)
            # A current exact target proof wins only when it is present for
            # this interval.  A neighbouring/context candidate must not
            # downgrade an independently proven target interval.
            if target_visual:
                current_class = "target_character"
            elif context_visual:
                current_class = "context_face"
        if not current_class and external_class == "context_face":
            current_class = "not_rechecked_under_context_policy"
        elif not current_class:
            current_class = "target_character" if exact_accepted else "unclassified"
        classification_status = ("PASS" if current_class == external_class else
                                 ("NOT_AVAILABLE" if current_class == "not_rechecked_under_context_policy" else "MISMATCH"))
        classification = {"status": classification_status,
                          "external": external_class, "current": current_class,
                          "unknown_or_remainder_credited": False}
        speech = speech_status(candidates, blocks, source_id, left, right,
                               external_segments=external_segments, segment_index=index)
        solver = solver_status(capacity, source_id, left, right)
        reasons = []
        if index_result["status"] != "PASS":
            reasons.append("current_index_missing")
        if candidate_result["status"] != "PASS":
            reasons.append("narrative_candidate_missing_data_transfer")
        if director_result["status"] != "PASS":
            reasons.append("director_response_scope_not_proven")
        if classification["status"] == "MISMATCH":
            reasons.append("target_context_classification_mismatch")
        if crop_result["status"] == "FAIL":
            reasons.append("real_crop_or_identity_quality_violation")
        elif crop_result["status"] != "PASS":
            reasons.append("crop_proof_not_transferred_or_not_exact")
        if speech["status"] == "FAIL":
            reasons.append("real_speech_boundary_violation")
        if solver["status"] != "PASS":
            reasons.append("solver_variant_missing_or_ineligible")
        row = {"ordinal": index, "source_id": source_id, "source_in": left, "source_out": right,
               "timeline_in": segment.get("timeline_in"), "timeline_out": segment.get("timeline_out"),
               "external_anchor_class": external_class, "current_index": index_result,
               "narrative_candidate": candidate_result, "cached_director": director_result,
               "classification": classification, "crop_preflight": crop_result,
               "speech_completion": speech, "solver_variant": solver,
               "exclusion_reasons": reasons,
               "failure_kind": "real_quality_violation" if any(value.startswith("real_") for value in reasons) else
                               ("data_transfer_or_scope_mismatch" if reasons else "none")}
        if reasons:
            row["suggested_local_replacement"] = replacement(preflight, left, right, external_class)
        rows.append(row)
    first = next((row for row in rows if row.get("exclusion_reasons")), None)
    source_path = Path(str(source_provenance.get("source_path") or ""))
    plan_gate = read(BLOCKED / "plan-only-gate.json", {}) or {}
    plan_intervals = [row for row in plan_gate.get("source_intervals") or [] if isinstance(row, dict)]
    plan_blocks = {}
    for row in plan_intervals:
        block_id = str(row.get("semantic_block_id") or row.get("source_id") or "")
        if block_id:
            plan_blocks.setdefault(block_id, row)
    valid_speech_blocks = sum(1 for row in plan_blocks.values() if row.get("required_dialogue_unit_ids"))
    valid_visual_blocks = sum(1 for row in plan_blocks.values() if not row.get("required_dialogue_unit_ids"))
    target_intervals = sum(1 for row in plan_intervals if row.get("anchor_class") == "target_character")
    context_intervals = sum(1 for row in plan_intervals if row.get("anchor_class") == "context_face")
    unknown_intervals = sum(1 for row in plan_intervals
                            if row.get("anchor_class") not in {"target_character", "context_face"})
    solver_pass = sum(1 for row in rows if row.get("solver_variant", {}).get("status") == "PASS")
    solver_unavailable = sum(1 for row in rows if row.get("solver_variant", {}).get("status") == "NOT_AVAILABLE")
    restored_intervals = [
        {"source_id": row.get("source_id"), "source_in": row.get("source_in"),
         "source_out": row.get("source_out"),
         "candidate_kinds": row.get("narrative_candidate", {}).get("candidate_kinds", []),
         "classification": row.get("classification", {}),
         "solver_status": row.get("solver_variant", {}).get("status")}
        for row in rows if row.get("failure_kind") == "data_transfer_or_scope_mismatch"
    ]
    plan_only_accounting = {
        "status": plan_gate.get("status", "NOT_AVAILABLE"),
        "target_frames": plan_gate.get("target_frames"),
        "current_total_frames": plan_gate.get("total_frames"),
        "current_reachable_duration_seconds": round(number(plan_gate.get("total_frames")) / 30.0, 3),
        "valid_speech_blocks": valid_speech_blocks,
        "valid_visual_blocks": valid_visual_blocks,
        "accepted_source_intervals": len(plan_intervals),
        "restored_intervals": restored_intervals,
        "accounting": {"target": target_intervals, "context": context_intervals,
                       "unknown": unknown_intervals,
                       "remainder": max(0, len(plan_intervals) - target_intervals - context_intervals - unknown_intervals)},
        "solver": {"status": "BLOCKED" if plan_gate.get("status") != "PASS" else "PASS",
                   "external_interval_pass": solver_pass,
                   "external_interval_not_available": solver_unavailable,
                   "external_interval_count": len(rows)},
        "note": "Current frames are the persisted plan-only result, not a proven upper bound while Director scope is blocked.",
    }
    report = {
        "version": "stage6f4-production-parity-1",
        "status": "BLOCKED" if any(row.get("exclusion_reasons") for row in rows) else "PASS",
        "paid_ai_calls": 0,
        "new_paid_ai_calls_usd": 0.0,
        "external_job": str(EXTERNAL.relative_to(ROOT)).replace("\\", "/"),
        "blocked_ui_job": str(BLOCKED.relative_to(ROOT)).replace("\\", "/"),
        "cached_director_job": str(CACHED.relative_to(ROOT)).replace("\\", "/"),
        "director_input_package": str((BLOCKED / "director-input-package.json").relative_to(ROOT)).replace("\\", "/"),
        "director_scope_compatibility": director_scope_compatibility,
        "fixture": str(FIXTURE.relative_to(ROOT)).replace("\\", "/"),
        "fixture_sha256": sha256(FIXTURE) if FIXTURE.is_file() else None,
        "source_sha256": source_provenance.get("source_sha256") or blocked_job.get("source_sha256"),
        "source_path": source_provenance.get("source_path"),
        "source_path_exists": source_path.is_file(),
        "external_plan_sha256": sha256(EXTERNAL / "edit-plan.json") if (EXTERNAL / "edit-plan.json").is_file() else None,
        "external_segment_count": len(external_segments),
        "external_target_frames": int(round(number(plan.get("total_duration") or 30) * 30)),
        "blocked_ui_total_frames": (read(BLOCKED / "plan-only-gate.json", {}) or {}).get("total_frames"),
        "blocked_432_is_not_proven_upper_bound": True,
        "plan_only_accounting": plan_only_accounting,
        "current_provenance": (director.get("semantic_provenance") or {}),
        "external_evidence": {name: sha256(EXTERNAL / name) for name in (
            "render-contract.json", "anchors-30s.json", "source-provenance.json", "quality-gate.json")
            if (EXTERNAL / name).is_file()},
        "first_divergence": {"ordinal": first.get("ordinal"), "source_id": first.get("source_id"),
                             "stage": next((key for key, value in (
                                 ("current_index", first.get("current_index")),
                                 ("narrative_candidate", first.get("narrative_candidate")),
                                 ("cached_director", first.get("cached_director")),
                                 ("crop_preflight", first.get("crop_preflight")),
                                 ("speech_completion", first.get("speech_completion")),
                                 ("solver_variant", first.get("solver_variant")))
                                if isinstance(value, dict) and value.get("status") in {"FAIL", "NOT_AVAILABLE", "MISMATCH"}),
                                             "none")}
                        if first else {"stage": "none"},
        "intervals": rows,
        "method": {"exact_interval_tolerance_seconds": 0.02,
                    "short_subinterval_does_not_promote_parent": True,
                    "context_does_not_earn_target_credit": True,
                    "unknown_and_remainder_do_not_earn_credit": True,
                    "report_is_diagnostic_and_does_not_override_production_gates": True},
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(REPORT), "status": report["status"],
                      "segments": len(rows), "first_divergence": report["first_divergence"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
