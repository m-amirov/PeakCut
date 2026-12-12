"""Structured editorial feedback with independent evidence classes.

Feedback is calibration evidence, not an automatic acceptance gate.  Human
comments, AI review, local hypotheses, technical measurements and retention
analytics are stored and aggregated separately so one anecdote cannot retune
global ranking weights.
"""
from __future__ import annotations

import hashlib
import json
import math


VERSION = "editorial-feedback-v1"
KINDS = ("human_feedback", "ai_review", "local_heuristic", "technical_quality", "measured_retention")
ROLES = ("observation", "partial_reference", "calibration", "measurement", "acceptance")


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def validate_record(record, *, source_sha256=None):
    if not isinstance(record, dict) or record.get("version") != VERSION:
        return False, "record_version_invalid"
    if not isinstance(record.get("candidate_id"), str) or not record["candidate_id"]:
        return False, "candidate_id_invalid"
    if record.get("kind") not in KINDS:
        return False, "feedback_kind_invalid"
    if record.get("role") not in ROLES:
        return False, "feedback_role_invalid"
    if source_sha256 is not None and record.get("source_sha256") != source_sha256:
        return False, "source_sha256_mismatch"
    if not isinstance(record.get("notes", ""), str):
        return False, "notes_invalid"
    score = record.get("score")
    if score is not None and (_number(score) is None or not 0 <= float(score) <= 100):
        return False, "score_invalid"
    if record.get("asset_sha256") is not None and not isinstance(record.get("asset_sha256"), str):
        return False, "asset_sha256_invalid"
    return True, "PASS"


def record(*, candidate_id, source_sha256, kind, role, notes="", score=None,
           asset_sha256=None, dimensions=None, evidence=None, recorded_at=None):
    row = {"version": VERSION, "candidate_id": str(candidate_id),
           "source_sha256": str(source_sha256), "kind": kind, "role": role,
           "notes": str(notes), "score": score, "asset_sha256": asset_sha256,
           "dimensions": dict(dimensions or {}), "evidence": dict(evidence or {}),
           "recorded_at": recorded_at}
    ok, reason = validate_record(row, source_sha256=source_sha256)
    if not ok:
        raise ValueError(reason)
    row["record_id"] = "feedback-" + _digest({key: value for key, value in row.items()
                                                if key != "record_id"})[:24]
    return row


def summarize(records, *, source_sha256=None):
    accepted, errors = [], []
    for row in records or []:
        ok, reason = validate_record(row, source_sha256=source_sha256)
        if ok:
            accepted.append(row)
        else:
            errors.append(reason)
    by_kind = {kind: [] for kind in KINDS}
    for row in accepted:
        by_kind[row["kind"]].append(row)
    return {"version": VERSION, "status": "MEASURED", "records": accepted,
            "record_count": len(accepted), "errors": errors,
            "by_kind": {kind: {"count": len(rows),
                                "candidate_ids": sorted({row["candidate_id"] for row in rows}),
                                "scores": [row["score"] for row in rows if row.get("score") is not None]}
                         for kind, rows in by_kind.items()},
            "global_weight_update": "NOT_APPLIED",
            "artistic_acceptance": "PENDING_USER_REVIEW"}


def partial_reference_alignment(records, candidate_id, *, strategy=None):
    """Return calibration signals without producing a numeric ranking bonus."""
    rows = [row for row in records or [] if isinstance(row, dict) and
            row.get("candidate_id") == candidate_id and row.get("role") == "partial_reference"]
    if not rows:
        return {"status": "NOT_AVAILABLE", "candidate_id": candidate_id,
                "numeric_bonus": 0.0, "weight_update": "NOT_APPLIED"}
    signals = []
    for row in rows:
        signals.extend(str(value) for value in (row.get("evidence") or {}).get("strategy_signals") or [])
    return {"status": "PARTIAL_REFERENCE", "candidate_id": candidate_id,
            "signals": sorted(set(signals)), "strategy": strategy,
            "numeric_bonus": 0.0, "weight_update": "NOT_APPLIED",
            "use": "calibrate_hypotheses_and_holdout_design_only"}
