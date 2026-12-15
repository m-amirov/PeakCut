"""Opt-in offline Agentic Editor handoff.

The agent reviews immutable source candidates; the existing Story First
planner remains responsible for boundary, duration and render admission.
No provider, shell or network calls are made here. Caller owns the native
renderer and supplies actual output-bound review evidence.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

from . import story_arc_whole_selection as whole

VERSION = "agentic-editor-v1"
FLAG = "PEAKCUT_AGENTIC_EDITOR"
REVIEW_DIMENSIONS = ("technical", "visual", "editorial", "caption", "listening")
REPAIRABLE = {"framing", "caption", "audio", "edit_boundary"}
MAX_REPAIRS = 2


def enabled():
    return os.environ.get(FLAG, "").strip() == "1"


def _require_enabled():
    if not enabled():
        raise RuntimeError("agentic_editor_disabled")


def build_packet(graph, variants, *, excluded_intervals=(), feasible=None):
    """Reuse the source-bound Story First contract and export an offline prompt."""
    _require_enabled()
    contract = whole.build_contract(graph, variants,
                                    excluded_intervals=excluded_intervals,
                                    feasible=feasible)
    if not contract:
        return {"version": VERSION, "status": "BLOCKED",
                "reason": "no_admissible_story_variants"}
    prompt = whole.prompt(contract)
    prompt += (
        "\nEditorial preference: choose the shortest naturally complete arc, not "
        "the longest allowed clip. Reject padding and generic scene extracts. "
        "Prioritize a distinctive hook, contextual comedy or tension, escalation "
        "and a meaningful payoff. The source IDs and response schema are fixed."
    )
    return {"version": VERSION, "status": "READY_FOR_OFFLINE_AGENT",
            "contract": contract, "prompt": prompt,
            "schema": contract["schema"], "new_paid_ai_calls": 0}


def select(graph, packet, answer, *, count=3, excluded_intervals=()):
    """Validate an agent answer; return source intervals, never render approval."""
    _require_enabled()
    if type(count) is not int or not 1 <= count <= 6:
        raise ValueError("invalid_clip_count")
    if (not isinstance(packet, dict) or packet.get("version") != VERSION or
            packet.get("status") != "READY_FOR_OFFLINE_AGENT"):
        return {"status": "BLOCKED", "reason": "agent_packet_unavailable",
                "selected": []}
    result = whole.validate(graph, packet.get("contract"), answer,
                            excluded_intervals=excluded_intervals, limit=count)
    selected = result.get("selected") or []
    if result.get("status") != "PASS" or len(selected) != count:
        return {"status": "BLOCKED", "reason": "insufficient_valid_distinct_arcs",
                "selected": selected, "validation": result, "render_verified": False}
    return {"status": "READY_FOR_NATIVE_PLANNING", "selected": selected,
            "validation": result, "render_verified": False,
            "new_paid_ai_calls": 0}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def validate_output_review(path, duration, review):
    """Check that the reviewer evaluated this exact output, not just its plan.

    An output hash and explicit evidence are necessary, not proof that the
    external reviewer is correct. Missing listening/rights never becomes PASS.
    """
    if not _number(duration) or not 30 <= duration <= 60:
        raise ValueError("invalid_output_duration")
    digest = file_sha256(path)
    if not isinstance(review, dict) or review.get("output_sha256") != digest:
        return {"status": "BLOCKED", "reason": "output_review_binding_mismatch",
                "output_sha256": digest, "defects": []}
    dimensions = review.get("dimensions")
    if not isinstance(dimensions, dict):
        dimensions = {}
    statuses = {}
    for name in REVIEW_DIMENSIONS:
        evidence = dimensions.get(name)
        status = evidence.get("status") if isinstance(evidence, dict) else None
        note = evidence.get("evidence") if isinstance(evidence, dict) else None
        statuses[name] = (status if status in ("PASS", "FAIL") and
                          isinstance(note, str) and note.strip() else "NOT_RUN")
    defects = review.get("defects")
    if not isinstance(defects, list):
        return {"status": "BLOCKED", "reason": "defect_list_missing",
                "output_sha256": digest, "dimensions": statuses, "defects": []}
    for defect in defects:
        if not isinstance(defect, dict):
            return {"status": "BLOCKED", "reason": "invalid_defect", "defects": []}
        a, b = defect.get("start"), defect.get("end")
        if (defect.get("kind") not in REPAIRABLE or defect.get("severity") not in ("P0", "P1") or
                not _number(a) or not _number(b) or not 0 <= a < b <= duration or
                not isinstance(defect.get("evidence"), str) or not defect["evidence"].strip()):
            return {"status": "BLOCKED", "reason": "invalid_defect", "defects": []}
    # A sampled frame does not establish full timeline coverage. The reviewer
    # must explicitly attest that all required intervals were inspected.
    coverage = review.get("full_timeline_reviewed") is True
    content_ok = (coverage and not defects and
                  all(statuses[k] == "PASS" for k in ("technical", "visual", "editorial", "caption")))
    return {"status": "REVIEW_ACCEPTED" if content_ok else "BLOCKED",
            "reason": "" if content_ok else "output_defects_or_review_incomplete",
            "output_sha256": digest, "dimensions": statuses,
            "defects": defects, "full_timeline_reviewed": coverage,
            "listening_status": statuses["listening"], "rights_status": "NOT_RUN",
            "publication_status": "NOT_RUN", "release_approved": False}


def review_and_repair(output, duration, *, review_output, repair_intervals,
                      max_repairs=MAX_REPAIRS, cancelled=None):
    """Bounded loop over native output; repairs must produce a distinct file.

    Callbacks run locally and receive only the current output/defect intervals.
    No full-film reanalysis or provider fallback is implemented or authorized.
    A caller must enforce that repairs preserve source and audio contracts.
    """
    _require_enabled()
    if type(max_repairs) is not int or not 0 <= max_repairs <= MAX_REPAIRS:
        raise ValueError("invalid_repair_limit")
    current = Path(output)
    seen, attempts = set(), []
    for attempt in range(max_repairs + 1):
        if cancelled and cancelled():
            return {"status": "CANCELLED", "attempts": attempts}
        if not current.is_file():
            return {"status": "BLOCKED", "reason": "output_missing", "attempts": attempts}
        digest = file_sha256(current)
        if digest in seen:
            return {"status": "BLOCKED", "reason": "repair_no_progress", "attempts": attempts}
        seen.add(digest)
        review = review_output(current)
        validated = validate_output_review(current, duration, review)
        if validated.get("output_sha256") != digest:
            return {"status": "BLOCKED", "reason": "output_changed_during_review",
                    "attempts": attempts}
        attempts.append({"attempt": attempt, "output": str(current), "review": validated})
        if validated["status"] == "REVIEW_ACCEPTED":
            return {**validated, "attempts": attempts, "output": str(current)}
        defects = validated.get("defects") or []
        if not defects or attempt == max_repairs:
            return {**validated, "attempts": attempts, "output": str(current)}
        if cancelled and cancelled():
            return {"status": "CANCELLED", "attempts": attempts}
        previous = current
        candidate = repair_intervals(current, defects)
        if candidate is None:
            return {"status": "BLOCKED", "reason": "repair_unavailable", "attempts": attempts}
        current = Path(candidate)
        if current.resolve() == previous.resolve():
            return {"status": "BLOCKED", "reason": "repair_must_preserve_previous_output",
                    "attempts": attempts}
    raise AssertionError("bounded loop exhausted")
