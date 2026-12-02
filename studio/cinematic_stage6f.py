"""Deterministic integration contracts for the external Narrative Director PoC.

The external package is evidence, not an artistic approval.  This module only
binds its saved source intervals and crop trajectories to a normal render plan.
It deliberately keeps target identity and contextual interlocutor frames as
separate categories.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any


TARGET_ANCHOR = "target_character"
CONTEXT_ANCHOR = "context_face"
ALLOWED_ANCHORS = {TARGET_ANCHOR, CONTEXT_ANCHOR}
NARRATIVE_CONTRACT_VERSION = "narrative-character-edit-6f1-proposed"


def _read(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path.name}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_id(row: dict) -> str:
    return str(row.get("source_id") or row.get("candidate_id") or "")


def _within(value: float, start: float, end: float, tolerance: float = 0.02) -> bool:
    return start - tolerance <= value <= end + tolerance


def bind_external_director_plan(plan_path: Path, proposal_path: Path, anchors_path: Path,
                                *, source_sha256: str | None = None) -> dict:
    """Load and validate a source-backed proposal without changing its files."""
    plan = copy.deepcopy(_read(plan_path))
    proposal = _read(proposal_path)
    anchors_doc = _read(anchors_path)
    if proposal.get("status") != "PROPOSED_DIAGNOSTIC_ONLY_NOT_PRODUCTION_APPROVED":
        raise ValueError("External Director proposal is not the expected diagnostic-only package.")
    if float(proposal.get("new_paid_ai_calls_usd") or 0) != 0.0:
        raise ValueError("External Director package has a non-zero paid-AI ledger.")
    if source_sha256 and proposal.get("source_sha256") and proposal["source_sha256"] != source_sha256:
        raise ValueError("External Director proposal source hash does not match the render source.")
    anchor_rows = anchors_doc.get("segments") or anchors_doc.get("crops") or []
    anchor_by_id = {_source_id(row): row for row in anchor_rows if isinstance(row, dict) and _source_id(row)}
    if not anchor_by_id:
        raise ValueError("Saved external crop diagnostics contain no source anchors.")
    selected = {_source_id(row) for row in (proposal.get("selection") or []) if isinstance(row, dict)}
    selected.update(str(row.get("candidate_id") or "") for row in (proposal.get("selection") or []) if isinstance(row, dict))
    bound_rows = []
    for segment in plan.get("segments") or []:
        sid = _source_id(segment)
        candidate = str(segment.get("candidate_id") or sid.split("::", 1)[0])
        anchor = anchor_by_id.get(sid) or anchor_by_id.get(candidate)
        if not anchor:
            raise ValueError(f"No saved crop anchor for external segment {sid}.")
        if sid not in selected and candidate not in selected:
            raise ValueError(f"External segment {sid} is not in the saved proposal selection.")
        anchor_class = str(anchor.get("anchor_class") or (segment.get("crop") or {}).get("anchor_class") or "")
        if anchor_class not in ALLOWED_ANCHORS:
            raise ValueError(f"Unsupported external anchor class for {sid}: {anchor_class}")
        source_in = float(segment.get("source_in") or 0)
        source_out = float(segment.get("source_out") or 0)
        anchor_in = float(anchor.get("source_in") or source_in)
        anchor_out = float(anchor.get("source_out") or source_out)
        if not (_within(source_in, anchor_in, anchor_out) and _within(source_out, anchor_in, anchor_out)):
            raise ValueError(f"External crop anchor does not cover segment {sid}.")
        if not bool(anchor.get("actual_safe_vertical")):
            raise ValueError(f"External crop anchor is not strict vertical-safe for {sid}.")
        crop = dict(segment.get("crop") or {})
        crop.update({"mode": "crop_dynamic", "anchor_class": anchor_class,
                     "saved_anchor_provenance": anchor.get("anchor_provenance", ""),
                     "zoom_safe": False})
        segment["crop"] = crop
        segment["external_anchor_class"] = anchor_class
        segment["external_anchor"] = {
            "source_id": sid, "candidate_id": candidate, "anchor_class": anchor_class,
            "identity_status": anchor.get("identity_status", "NOT_CONFIRMED"),
            "target_identity_detection_coverage": anchor.get("target_identity_detection_coverage", 0),
            "geometry_safe_crop_coverage": anchor.get("geometry_safe_crop_coverage", 0),
            "actual_safe_vertical": True, "trajectory": anchor.get("trajectory") or [],
            "crop_anchor_center": anchor.get("crop_anchor_center") or [0.5, 0.5],
            "anchor_provenance": anchor.get("anchor_provenance", ""),
        }
        bound_rows.append({"source_id": sid, "candidate_id": candidate, "anchor_class": anchor_class,
                           "target_identity_detection_coverage": anchor.get("target_identity_detection_coverage", 0),
                           "geometry_safe_crop_coverage": anchor.get("geometry_safe_crop_coverage", 0),
                           "trajectory_points": len(anchor.get("trajectory") or []),
                           "identity_credited": anchor_class == TARGET_ANCHOR})
    if not selected:
        raise ValueError("External Director proposal contains no selected source IDs.")
    plan["edit_mode"] = "narrative_character_edit"
    plan["target_identity_threshold"] = 0.80
    plan["narrative_context_policy"] = "allow_dialogue_context"
    plan["narrative_edit_contract"] = {
        "version": NARRATIVE_CONTRACT_VERSION,
        "status": "PROPOSED_NOT_USER_APPROVED",
        "target_identity_threshold": 0.80,
        "target_identity_credit": "target_character_only",
        "context_policy": "confirmed_dialogue_context_only",
        "context_identity_credit": 0.0,
        "unknown_policy": "measure_separately_and_block_production_acceptance",
        "geometry_policy": "100_percent_strict_vertical_crop_without_letterbox_blur_or_adaptive_foreground",
        "irrelevant_material_policy": "reject_unbound_or_unconfirmed_external_segments",
        "approval_boundary": "director_and_user_approval_not_provided",
    }
    plan["external_crop_anchors"] = bound_rows
    plan["external_director"] = {
        "status": "SOURCE_BACKED_EXTERNAL_PROPOSAL_BOUND_NOT_APPROVED",
        "proposal_sha256": _sha256(proposal_path), "proposal_status": proposal.get("status"),
        "paid_ai_calls_usd": 0.0, "context_policy": "allow_dialogue_context",
        "target_identity_threshold": 0.80,
        "narrative_edit_contract": NARRATIVE_CONTRACT_VERSION,
        "artistic_acceptance": "NOT_CONFIRMED", "listening_acceptance": "NOT_RUN",
        "rights_acceptance": "NOT_PROVIDED", "publication_acceptance": "NOT_RUN",
    }
    return plan


def context_policy_report(plan: dict) -> dict:
    rows = plan.get("external_crop_anchors") or []
    target = sum(1 for row in rows if row.get("anchor_class") == TARGET_ANCHOR)
    context = sum(1 for row in rows if row.get("anchor_class") == CONTEXT_ANCHOR)
    unknown = sum(1 for row in rows if row.get("anchor_class") == "unknown")
    return {"policy": plan.get("narrative_context_policy") or "strict_target_only",
            "contract": plan.get("narrative_edit_contract") or {"status": "NOT_DECLARED"},
            "target_segments": target, "context_segments": context, "unknown_segments": unknown,
            "context_identity_credit": 0.0,
            "unknown_identity_credit": 0.0,
            "production_status": "BLOCKED_UNKNOWN_COVERAGE" if unknown else "MECHANICALLY_BOUND_NOT_APPROVED",
            "note": "Context interlocutor frames may preserve dialogue continuity but never count as target identity; unknown coverage is not eligible for production acceptance."}
