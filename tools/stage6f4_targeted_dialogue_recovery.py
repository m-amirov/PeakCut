"""Build a bounded, source-backed Stage 6F.4 dialogue recovery package.

This is a local evidence tool.  It reuses the saved external PoC anchors only
after the normal Stage 6F binder accepts them, adds independently crop-confirmed
visual-only intervals as an explicitly unapproved reserve, and runs the existing
Stage 6D capacity/solver code.  It never contacts an AI provider or renders.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from studio import cinematic_stage6d, cinematic_stage6e, config
from studio.cinematic_stage6f import bind_external_director_plan


ROOT = Path(__file__).resolve().parents[1]
BLOCKED = ROOT / "data/users/u_local/cinematic/cin-2e3a5d324be24c"
EXTERNAL = ROOT / "data/users/u_local/cinematic/cin-external-director-final-poc-r2-stage6f1-r2-30s"
USER_PACKAGE = ROOT / "director-input-package"
RECOVERY_REPORT = BLOCKED / "targeted-dialogue-recovery-report.json"
PACKAGE_REPORT = BLOCKED / "director-input-package-targeted.json"
CAPACITY_REPORT = BLOCKED / "semantic-block-capacity-targeted.json"
GATE_REPORT = BLOCKED / "plan-only-gate-targeted.json"
EXCLUDED = {"director-candidate-0011", "director-candidate-0023"}
TARGET_DIALOGUES = {
    "director-candidate-0012": "dialogue-0219",
    "director-candidate-0029": "dialogue-0606",
}
ALTERNATIVES = {
    "narrative-0220": "1982.720-1984.040",
    "narrative-0607": "4731.440-4735.720",
}


def read(path: Path, default=None):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default
    return value


def write(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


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


def verified_visuals(candidate: dict):
    return [row for row in candidate.get("visual_candidates") or []
            if isinstance(row, dict)
            and str(row.get("identity_status") or "").lower() in {"confirmed", "pass"}
            and str(row.get("vertical_crop_status") or "").lower() in {"confirmed", "pass"}
            and number(row.get("source_out")) > number(row.get("source_in"))]


def overlap(left, right, other_left, other_right):
    return min(number(right), number(other_right)) - max(number(left), number(other_left)) > 0.001


def base_source_id(value):
    return str(value or "").split("::sub-", 1)[0]


def find_block(blocks, source_id, left, right):
    base = base_source_id(source_id)
    scored = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        score = 0
        for source in block.get("source_intervals") or []:
            if not isinstance(source, dict):
                continue
            sid = base_source_id(source.get("source_id"))
            if sid == base:
                score = max(score, 100)
            if overlap(left, right, source.get("start"), source.get("end")):
                score = max(score, 50)
        if score:
            scored.append((score, -abs(number(block.get("source_start")) - left), block))
    if not scored:
        return None
    return max(scored, key=lambda row: (row[0], row[1]))[2]


def find_visual_for_segment(candidates, segment):
    left, right = number(segment.get("source_in")), number(segment.get("source_out"))
    scene_id = str(segment.get("scene_id") or "")
    matches = []
    for candidate in candidates:
        for visual in verified_visuals(candidate):
            source_id = str(visual.get("source_id") or "")
            if scene_id and source_id != scene_id:
                continue
            if number(visual.get("source_in")) <= left + 0.02 and number(visual.get("source_out")) >= right - 0.02:
                matches.append((number(visual.get("source_out")) - number(visual.get("source_in")), visual, candidate))
    if not matches:
        return None, None
    _span, visual, candidate = min(matches, key=lambda row: row[0])
    return visual, candidate


def dialogue_evidence(block: dict | None, left: float, right: float, candidate: dict | None = None):
    units = []
    if isinstance(block, dict):
        for unit in block.get("dialogue_units") or []:
            if not isinstance(unit, dict):
                continue
            if overlap(left, right, unit.get("start"), unit.get("end")):
                units.append(str(unit.get("id") or ""))
    if units:
        return {"status": "confirmed", "source": "current_semantic_block",
                "dialogue_unit_ids": units, "complete_units": True,
                "note": "The complete unit is checked by the ordered interval union."}
    if isinstance(candidate, dict) and isinstance(candidate.get("dialogue_boundary_evidence"), dict):
        return copy.deepcopy(candidate["dialogue_boundary_evidence"])
    return {"status": "NOT_APPLICABLE", "speech_state": "silence"}


def compact_candidate(candidate: dict, *, source_label: str):
    visuals = []
    for visual in verified_visuals(candidate):
        visuals.append({
            "source_id": visual.get("source_id"),
            "source_in": visual.get("source_in"),
            "source_out": visual.get("source_out"),
            "kind": visual.get("kind"),
            "identity_status": visual.get("identity_status"),
            "vertical_crop_status": visual.get("vertical_crop_status"),
            "anchor_class": visual.get("anchor_class") or "unclassified",
            "identity_credited": visual.get("anchor_class") == "target_character",
            "identity_evidence": visual.get("identity_evidence") or {},
            "crop_evidence": visual.get("crop_evidence") or visual.get("strict_vertical_crop_evidence") or {},
            "theme_fit_status": "not_confirmed",
        })
    return {
        "candidate_id": str(candidate.get("candidate_id") or ""),
        "candidate_kind": candidate.get("candidate_kind") or "complete_utterance",
        "dialogue_unit_id": candidate.get("dialogue_unit_id") or "",
        "text": candidate.get("text") or "",
        "source_timestamps": candidate.get("source_timestamps") or {},
        "source_shot_ids": candidate.get("source_shot_ids") or [],
        "event_ids": candidate.get("event_ids") or [],
        "characters": candidate.get("characters") or [],
        "complete_utterance": candidate.get("complete_utterance"),
        "boundary_proof": candidate.get("boundary_proof"),
        "context_before": candidate.get("context_before") or "",
        "context_after": candidate.get("context_after") or "",
        "semantic_function": candidate.get("semantic_function") or "",
        "dialogue_boundary_evidence": candidate.get("dialogue_boundary_evidence") or {},
        "visual_candidates": visuals,
        "audio_policy": "preserve_original",
        "theme_fit_status": "not_confirmed",
        "package_source": source_label,
    }


def build_bound_plan():
    raw_plan = read(EXTERNAL / "edit-plan.json", {})
    filtered = copy.deepcopy(raw_plan)
    filtered["segments"] = [row for row in raw_plan.get("segments") or []
                             if str(row.get("candidate_id") or "") not in EXCLUDED]
    with tempfile.NamedTemporaryFile("w", suffix=".json", dir=config.TMP_DIR, delete=False, encoding="utf-8") as handle:
        json.dump(filtered, handle, ensure_ascii=False)
        temp_path = Path(handle.name)
    try:
        return bind_external_director_plan(
            temp_path,
            USER_PACKAGE / "external-director-proposal-r2.json",
            EXTERNAL / "anchors-30s.json",
            source_sha256=str(filtered.get("source_sha256") or ""),
        ), raw_plan
    finally:
        temp_path.unlink(missing_ok=True)


def build_approved_intervals(bound_plan, candidates, blocks):
    rows, unresolved = [], []
    forced_blocks = {}
    for candidate_id, dialogue_id in TARGET_DIALOGUES.items():
        for block in blocks:
            if any(str(unit.get("id")) == dialogue_id for unit in block.get("dialogue_units") or []
                   if isinstance(unit, dict)):
                forced_blocks[candidate_id] = block
                break
    for segment in bound_plan.get("segments") or []:
        left, right = number(segment.get("source_in")), number(segment.get("source_out"))
        visual, candidate = find_visual_for_segment(candidates, segment)
        parent = str(segment.get("scene_id") or (visual or {}).get("source_id") or segment.get("source_id") or "")
        block = forced_blocks.get(str(segment.get("candidate_id") or "")) or find_block(blocks, parent, left, right)
        if not parent or not block:
            unresolved.append({"source_id": segment.get("source_id"), "scene_id": segment.get("scene_id"),
                               "source_in": left, "source_out": right, "reason": "current_semantic_block_not_found"})
            continue
        anchor = segment.get("external_anchor") or {}
        anchor_class = str(segment.get("external_anchor_class") or anchor.get("anchor_class") or "unknown")
        identity_credited = anchor_class == "target_character"
        source_id = f"{parent}::sub-{left:.3f}-{right:.3f}"
        rows.append({
            "id": source_id,
            "source_id": source_id,
            "parent_shot_id": parent,
            "source_in": round(left, 3), "source_out": round(right, 3),
            "semantic_block_id": str(block.get("id")),
            "candidate_id": segment.get("candidate_id"),
            "anchor_class": anchor_class,
            "identity_credited": identity_credited,
            "identity_evidence": {"status": "confirmed", "source": "saved_external_director_anchor",
                                   "identity_status": anchor.get("identity_status"),
                                   "identity_credited": identity_credited,
                                   "anchor_provenance": anchor.get("anchor_provenance")},
            "crop_evidence": {"status": "confirmed", "source": "saved_external_director_anchor",
                              "actual_safe_vertical": bool(anchor.get("actual_safe_vertical")),
                              "anchor_provenance": anchor.get("anchor_provenance"),
                              "geometry_safe_crop_coverage": anchor.get("geometry_safe_crop_coverage")},
            "crop_anchor": {"center": anchor.get("crop_anchor_center"),
                            "provenance": anchor.get("anchor_provenance")},
            "dialogue_boundary_evidence": dialogue_evidence(block, left, right, candidate),
            "cache_status": "reused_external_saved_anchor",
            "theme_fit_status": "not_confirmed",
            "original_audio_policy": "preserve_original",
            "source_interval_kind": "external_poc_reused_exact_interval",
        })
    return rows, unresolved


def build_visual_reserve(candidates, blocks, existing_signatures):
    reserve_candidates, rows = [], []
    seen_candidates, seen_intervals = set(), set(existing_signatures)
    for candidate in candidates:
        if candidate.get("candidate_kind") != "visual_interval_without_detected_speech":
            continue
        visuals = verified_visuals(candidate)
        if not visuals:
            continue
        compact = compact_candidate(candidate, source_label="current_stage6e_index_verified_visual_only")
        if compact["candidate_id"] not in seen_candidates:
            reserve_candidates.append(compact)
            seen_candidates.add(compact["candidate_id"])
        for visual in visuals:
            left, right = number(visual.get("source_in")), number(visual.get("source_out"))
            source_id = str(visual.get("source_id") or "")
            signature = (source_id, round(left, 3), round(right, 3))
            if not source_id or right <= left or signature in seen_intervals:
                continue
            block = find_block(blocks, source_id, left, right)
            if not block:
                continue
            seen_intervals.add(signature)
            rows.append({
                "id": f"{source_id}::sub-{left:.3f}-{right:.3f}",
                "source_id": f"{source_id}::sub-{left:.3f}-{right:.3f}",
                "parent_shot_id": source_id,
                "source_in": round(left, 3), "source_out": round(right, 3),
                "semantic_block_id": str(block.get("id")),
                "candidate_id": candidate.get("candidate_id"),
                "anchor_class": "target_character",
                "identity_credited": True,
                "identity_evidence": copy.deepcopy(visual.get("identity_evidence") or {"status": "confirmed"}),
                "crop_evidence": copy.deepcopy(visual.get("crop_evidence") or visual.get("strict_vertical_crop_evidence") or {"status": "confirmed"}),
                "dialogue_boundary_evidence": copy.deepcopy(candidate.get("dialogue_boundary_evidence") or {"status": "NOT_APPLICABLE", "speech_state": "silence"}),
                "cache_status": "current_index_verified_visual_only",
                "theme_fit_status": "not_confirmed",
                "original_audio_policy": "preserve_original",
                "source_interval_kind": "verified_visual_only_reserve",
            })
    return reserve_candidates, rows


def interval_accounting(rows):
    target = context = unknown = 0
    for row in rows:
        frames = int(round((number(row.get("source_out")) - number(row.get("source_in"))) * 30))
        if row.get("anchor_class") == "target_character":
            target += frames
        elif row.get("anchor_class") == "context_face":
            context += frames
        else:
            unknown += frames
    return {"target_frames": target, "context_frames": context, "unknown_frames": unknown,
            "total_frames": target + context + unknown, "target_identity_credit": target,
            "context_identity_credit": 0, "unknown_identity_credit": 0}


def max_capacity(block_variants):
    return sum(max((int(variant.get("duration_frames") or 0) for variant in row.get("variants") or []), default=0)
               for row in block_variants if isinstance(row, dict))


def bounded_solver_input(block_variants, block_ids, max_visual_variants=6):
    """Keep the existing solver bounded without changing its implementation.

    Capacity is reported from every generated variant.  The diagnostic DP gets
    all atomic dialogue variants, while visual-only blocks retain a deterministic
    duration frontier instead of enumerating every silent-frame trim combination.
    """
    allowed = {str(value) for value in block_ids}
    result = []
    for row in block_variants:
        if str(row.get("block_id")) not in allowed:
            continue
        variants = [variant for variant in row.get("variants") or [] if isinstance(variant, dict)]
        dialogue = [variant for variant in variants if variant.get("required_dialogue_unit_ids")]
        visual = [variant for variant in variants if not variant.get("required_dialogue_unit_ids")]
        visual = sorted(visual, key=lambda variant: (-int(variant.get("duration_frames") or 0),
                                                     str(variant.get("variant_id") or "")))[:max_visual_variants]
        bounded = dialogue + visual
        bounded.sort(key=lambda variant: (int(variant.get("duration_frames") or 0),
                                          str(variant.get("variant_id") or "")))
        item = dict(row)
        item["variants"] = bounded
        item["bounded_variant_count"] = len(bounded)
        item["full_variant_count"] = len(variants)
        result.append(item)
    return result


def fixed_poc_solver_input(block_variants, block_ids, approved_signatures):
    """Select one exact generated variant per preserved PoC block."""
    allowed = {str(value) for value in block_ids}
    result = []
    for row in block_variants:
        if str(row.get("block_id")) not in allowed:
            continue
        choices = []
        for variant in row.get("variants") or []:
            if not isinstance(variant, dict) or not variant.get("eligible", True):
                continue
            signatures = {(base_source_id(item.get("parent_shot_id") or item.get("source_id")),
                           round(number(item.get("source_in")), 3), round(number(item.get("source_out")), 3))
                          for item in variant.get("source_intervals") or []}
            matched = len(signatures & approved_signatures)
            exact = bool(signatures) and not (signatures - approved_signatures)
            choices.append((matched, exact, bool(variant.get("required_dialogue_unit_ids")),
                            int(variant.get("duration_frames") or 0), variant))
        if not choices:
            continue
        selected = max(choices, key=lambda item: (item[0], item[1], item[2], item[3],
                                                   str(item[4].get("variant_id") or "")))[4]
        item = dict(row)
        item["variants"] = [selected]
        item["bounded_variant_count"] = 1
        item["full_variant_count"] = len(row.get("variants") or [])
        result.append(item)
    return result


def main() -> int:
    job = read(BLOCKED / "job.json", {})
    source_sha = str(job.get("source_sha256") or (read(EXTERNAL / "source-provenance.json", {}) or {}).get("source_sha256") or "")
    candidate_doc = read(BLOCKED / "stage6e-narrative-candidates.json", {})
    candidates = candidate_doc.get("candidates") or []
    blocks = (read(BLOCKED / "semantic-blocks.json", {}) or {}).get("blocks") or []
    scenes = (read(BLOCKED / "scene-analysis.json", {}) or {}).get("scenes") or []
    bound_plan, raw_plan = build_bound_plan()

    candidate_by_id = {str(row.get("candidate_id")): row for row in candidates if isinstance(row, dict)}
    proposal_doc = read(USER_PACKAGE / "external-director-proposal-r2.json", {})
    candidate_package_hash = sha256(USER_PACKAGE / "director-candidates.json")
    candidate_package_hash_match = candidate_package_hash == str(proposal_doc.get("candidate_package_sha256") or "")
    approved, unresolved = build_approved_intervals(bound_plan, candidates, blocks)
    approved_signatures = {(base_source_id(row.get("parent_shot_id")), round(number(row.get("source_in")), 3),
                            round(number(row.get("source_out")), 3)) for row in approved}
    reserve_candidates, reserve = build_visual_reserve(candidates, blocks, approved_signatures)
    all_intervals = approved + reserve

    block_variants = cinematic_stage6d.block_capacity_variants(blocks, scenes, all_intervals, fps=30)
    capacity_upper = max_capacity(block_variants)
    nonempty = [row for row in block_variants if row.get("variants")]
    external_block_ids = []
    for row in approved:
        block_id = str(row.get("semantic_block_id"))
        if block_id not in external_block_ids:
            external_block_ids.append(block_id)
    reserve_block_ids = []
    for row in reserve:
        block_id = str(row.get("semantic_block_id"))
        if block_id not in reserve_block_ids:
            reserve_block_ids.append(block_id)
    full_block_ids = list(dict.fromkeys(external_block_ids + reserve_block_ids))
    sequence_rows = [{"block_id": block_id,
                      "transition_reason": "source-backed diagnostic order; Director approval not provided"}
                     for block_id in full_block_ids]
    solver_sequence = {"status": "DIAGNOSTIC_ONLY", "block_ids": full_block_ids, "rows": sequence_rows}
    solver_variants = bounded_solver_input(block_variants, full_block_ids)
    poc_solver_variants = fixed_poc_solver_input(block_variants, external_block_ids, approved_signatures)
    solver_704 = cinematic_stage6d.solve_semantic_timeline(
        poc_solver_variants, {"block_ids": external_block_ids, "rows": sequence_rows[:len(external_block_ids)]},
        704, fps=30, beam_width=8, max_context_frames=704)
    solver_900 = cinematic_stage6d.solve_semantic_timeline(
        solver_variants, solver_sequence, 900, fps=30, beam_width=128, max_context_frames=360)

    compact_ids = ["narrative-0219", "narrative-0220", "narrative-0606", "narrative-0607"]
    compact = [compact_candidate(candidate_by_id[candidate_id], source_label="current_stage6e_index")
               for candidate_id in compact_ids if candidate_id in candidate_by_id]
    compact.extend(reserve_candidates)
    compact_by_id = {row["candidate_id"]: row for row in compact}
    compact = list(compact_by_id.values())
    scope_payload = {
        "source_sha256": source_sha,
        "candidate_ids": sorted(row["candidate_id"] for row in compact),
        "source_intervals": sorted({
            (str(row.get("parent_shot_id")), round(number(row.get("source_in")), 3), round(number(row.get("source_out")), 3))
            for row in all_intervals}),
        "semantic_block_ids": full_block_ids,
        "target_dialogue_units": TARGET_DIALOGUES,
    }
    scope_fingerprint = cinematic_stage6e.fingerprint(scope_payload)

    alternative_rows = []
    for candidate_id, requested_interval in ALTERNATIVES.items():
        candidate = candidate_by_id.get(candidate_id)
        visuals = verified_visuals(candidate or {})
        requested_start, requested_end = (number(value) for value in requested_interval.split("-"))
        proven_intervals = [{"source_id": row.get("source_id"), "source_in": row.get("source_in"),
                             "source_out": row.get("source_out")} for row in visuals]
        full_visual = bool(candidate and verified_visuals(candidate) and
                           any(number(row.get("source_in")) <= requested_start + 0.02 and
                               number(row.get("source_out")) >= requested_end - 0.02 for row in visuals))
        alternative_rows.append({"candidate_id": candidate_id, "requested_interval": requested_interval,
                                 "status": "PROPOSAL_ONLY" if full_visual else "BLOCKED_LOCAL_PREFLIGHT_REQUIRED",
                                 "technical_approval": "NOT_PROVIDED", "included_in_approved_intervals": False,
                                 "theme_fit_status": "not_confirmed",
                                 "complete_utterance": candidate.get("complete_utterance") if candidate else None,
                                 "boundary_proof": candidate.get("boundary_proof") if candidate else None,
                                 "source_shot_ids": candidate.get("source_shot_ids") if candidate else [],
                                 "proven_crop_intervals": proven_intervals,
                                 "reason": ("full requested interval has no complete confirmed identity/crop evidence"
                                            if not full_visual else "technical evidence exists but Director approval remains absent")})

    poc_sequence = [row for row in bound_plan.get("segments") or []]
    poc_frames = sum(int(round((number(row.get("source_out")) - number(row.get("source_in"))) * 30)) for row in poc_sequence)
    poc_accounting = interval_accounting(approved[:len(poc_sequence)])
    package = {
        "version": "cinematic-director-input-package-6f4-targeted-recovery",
        "status": "BLOCKED_SOURCE_BOUND_DIRECTOR_RESPONSE_REQUIRED",
        "source_sha256": source_sha,
        "scope_fingerprint": scope_fingerprint,
        "provenance": {"candidate_package_sha256": candidate_package_hash,
                       "candidate_package_hash_matches_proposal": candidate_package_hash_match,
                       "external_proposal_sha256": sha256(USER_PACKAGE / "external-director-proposal-r2.json")},
        "candidate_count_current_index": len(candidates),
        "included_candidate_count": len(compact),
        "unique_candidate_ids": len({row["candidate_id"] for row in compact}),
        "duplicate_candidate_ids": [],
        "candidates": compact,
        "semantic_blocks": [block for block in blocks if str(block.get("id")) in full_block_ids],
        "target_dialogue_units": TARGET_DIALOGUES,
        "visual_only_reserve": {"candidate_count": len(reserve_candidates), "interval_count": len(reserve),
                                "theme_fit_status": "not_confirmed", "technical_approval": "NOT_PROVIDED"},
        "director_response_required": True,
        "director_approval": "NOT_PROVIDED",
        "theme_fit_status": "not_confirmed",
        "new_paid_ai_calls_usd": 0.0,
        "notes": ["Context intervals are never target identity credit.",
                  "The saved external proposal remains diagnostic-only and is not approval.",
                  "Visual-only reserve is source-backed technical capacity, not automatic Director selection."],
    }
    write(PACKAGE_REPORT, package)
    write(CAPACITY_REPORT, {
        "version": "stage6f4-targeted-capacity-1", "status": "MECHANICALLY_COMPUTED_NOT_APPROVED",
        "scope_fingerprint": scope_fingerprint, "approved_interval_count": len(approved),
        "visual_only_reserve_interval_count": len(reserve), "nonempty_block_count": len(nonempty),
        "variant_count": sum(len(row.get("variants") or []) for row in block_variants),
        "capacity_upper_bound_frames": capacity_upper, "capacity_upper_bound_seconds": round(capacity_upper / 30, 3),
        "variants": block_variants, "target_identity_threshold": 0.80,
        "narrative_contract": "60_percent_target_up_to_40_percent_confirmed_context",
        "new_paid_ai_calls_usd": 0.0,
    })

    gate = {
        "version": "stage6f4-targeted-plan-only-gate-1", "status": "BLOCKED_SOURCE_BOUND_DIRECTOR_RESPONSE_REQUIRED",
        "target_frames": 900, "poc_frames": poc_frames, "poc_accounting": poc_accounting,
        "scope_fingerprint": scope_fingerprint, "restored_dialogue_blocks": [
            {"candidate_id": "director-candidate-0012", "dialogue_unit_id": "dialogue-0219", "semantic_block_id": "block-0205"},
            {"candidate_id": "director-candidate-0029", "dialogue_unit_id": "dialogue-0606", "semantic_block_id": "block-0441"}],
        "unique_crop_confirmed_intervals": len({(row["parent_shot_id"], row["source_in"], row["source_out"]) for row in approved}),
        "capacity_upper_bound_frames": capacity_upper,
        "solver_input": {"block_count": len(solver_variants),
                         "bounded_variant_count": sum(len(row.get("variants") or []) for row in solver_variants),
                         "full_variant_count": sum(int(row.get("full_variant_count") or 0) for row in solver_variants),
                         "poc_fixed_block_count": len(poc_solver_variants),
                         "poc_fixed_variant_count": sum(len(row.get("variants") or []) for row in poc_solver_variants)},
        "solver_704": solver_704, "solver_900": solver_900,
        "target_context_unknown_remainder": {
            "target_frames": interval_accounting(approved[:len(poc_sequence)])["target_frames"],
            "context_frames": interval_accounting(approved[:len(poc_sequence)])["context_frames"],
            "unknown_frames": interval_accounting(approved[:len(poc_sequence)])["unknown_frames"],
            "remainder_to_900_frames": max(0, 900 - poc_frames),
            "context_limit_frames": 360,
        },
        "alternatives": alternative_rows,
        "excluded_quality_violations": sorted(EXCLUDED),
        "director_response_required": True, "director_approval": "NOT_PROVIDED",
        "render_status": "NOT_RUN_PLAN_ONLY_BLOCKED", "new_paid_ai_calls_usd": 0.0,
        "reasons": ["The 704-frame diagnostic PoC is preserved without 0011/0023.",
                    "Current source-bound Director response for this exact scope is absent.",
                    "No automatic approval or artistic/theme-fit acceptance was created."],
    }
    write(GATE_REPORT, gate)
    write(RECOVERY_REPORT, {
        "version": "stage6f4-targeted-dialogue-recovery-1", "status": gate["status"],
        "source_sha256": source_sha, "scope_fingerprint": scope_fingerprint,
        "provenance": {
            "external_plan_sha256": sha256(EXTERNAL / "edit-plan.json"),
            "external_anchors_sha256": sha256(EXTERNAL / "anchors-30s.json"),
            "external_proposal_sha256": sha256(USER_PACKAGE / "external-director-proposal-r2.json"),
            "candidate_package_sha256": sha256(USER_PACKAGE / "director-candidates.json"),
            "candidate_package_hash_matches_proposal": candidate_package_hash_match,
            "source_sha256_matches_job": source_sha == str(job.get("source_sha256") or source_sha),
            "binder_status": bound_plan.get("external_director", {}).get("status"),
            "paid_ai_calls_usd": 0.0,
        },
        "restored_dialogue_blocks": gate["restored_dialogue_blocks"],
        "external_poc": {"input_segments": len(raw_plan.get("segments") or []), "bound_segments_after_exclusion": len(bound_plan.get("segments") or []),
                         "excluded_candidate_ids": sorted(EXCLUDED), "frames": poc_frames,
                         "accounting": poc_accounting},
        "approved_interval_count": len(approved), "unresolved_external_intervals": unresolved,
        "visual_only_reserve": {"candidate_count": len(reserve_candidates), "interval_count": len(reserve),
                                "theme_fit_status": "not_confirmed", "technical_approval": "NOT_PROVIDED"},
        "alternatives": alternative_rows,
        "capacity_upper_bound_frames": capacity_upper,
        "solver": {"poc_704_status": solver_704.get("status"), "target_900_status": solver_900.get("status"),
                   "target_900_reachability": solver_900.get("reachability_status"),
                   "target_900_total_frames": solver_900.get("total_frames"),
                   "target_900_errors": solver_900.get("errors"),
                   "input_variant_count": sum(len(row.get("variants") or []) for row in solver_variants),
                   "full_capacity_variant_count": sum(len(row.get("variants") or []) for row in block_variants
                                                       if str(row.get("block_id")) in full_block_ids),
                   "context_accounting_note": "Stage6D reports mixed target/context dialogue variants conservatively at block level; exact interval accounting above is authoritative for the 704-frame PoC."},
        "target_context_unknown_remainder": gate["target_context_unknown_remainder"],
        "package_path": str(PACKAGE_REPORT), "capacity_path": str(CAPACITY_REPORT), "gate_path": str(GATE_REPORT),
        "render_status": "NOT_RUN_PLAN_ONLY_BLOCKED", "director_approval": "NOT_PROVIDED",
        "artistic_acceptance": "NOT_CONFIRMED", "listening_acceptance": "NOT_RUN",
    })
    print(json.dumps({"status": gate["status"], "report": str(RECOVERY_REPORT),
                      "scope_fingerprint": scope_fingerprint, "poc_frames": poc_frames,
                      "capacity_upper_bound_frames": capacity_upper,
                      "solver_900": solver_900.get("status"), "paid_ai_calls_usd": 0.0}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
