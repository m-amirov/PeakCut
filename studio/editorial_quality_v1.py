"""Independent, evidence-bound editorial diagnostics for Cinematic Story.

This is not a viewer score, a technical delivery gate or an automatic trim.
A source/decoded cut discrepancy requires source review before changing a plan.
"""
from __future__ import annotations

import math
import re
import subprocess

VERSION = "editorial-quality-intelligence-v1"
TAIL_SECONDS = 3.0
SHORT_TAIL_SECONDS = 0.75
CUT_MATCH_TOLERANCE = 0.12
FACE_ROLES = {"speaking_subject", "listener_reaction"}
PAYOFF_ROLES = {"payoff", "climax", "resolution"}


def _dict(value):
    return value if isinstance(value, dict) else {}


def _rows(value):
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError, OverflowError):
        return None


def _interval(row, left="timeline_in", right="timeline_out"):
    a, b = _number(row.get(left)), _number(row.get(right))
    return (a, b) if a is not None and b is not None and 0 <= a < b else None


def decoded_tail_cuts(path, duration, *, ffmpeg="ffmpeg"):
    """Bounded final-frame scene-change probe; no claim of semantic discontinuity."""
    duration = _number(duration)
    if duration is None or duration <= 0:
        return {"status": "NOT_MEASURED", "reason": "duration_unavailable", "cuts": []}
    start = max(0., duration - TAIL_SECONDS)
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "info",
           "-ss", str(start), "-threads", "1", "-i", str(path),
           "-map", "0:v:0", "-an", "-sn", "-dn", "-t", str(duration-start),
           "-filter_threads", "1",
           "-vf", "scale=180:-2,select='gt(scene,0.28)',showinfo", "-f", "null", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=15)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "NOT_MEASURED", "reason": type(exc).__name__, "cuts": []}
    if proc.returncode:
        return {"status": "NOT_MEASURED", "reason": "ffmpeg_failed", "cuts": []}
    cuts = []
    for value in re.findall(r"\bpts_time:([0-9.eE+-]+)", proc.stderr):
        t = _number(value)
        if t is not None and 0 < t < duration-start:
            cuts.append(round(start+t, 3))
    return {"status": "MEASURED", "method": "decoded_scene_change_proxy",
            "scan_start": start, "threshold": 0.28, "cuts": sorted(set(cuts))}


def report(plan, render_contract=None, captions=None, *, tail=None):
    plan, contract, captions = map(_dict, (plan, render_contract, captions))
    if plan.get("edit_mode") != "cinematic_story":
        return {"version": VERSION, "status": "NOT_APPLICABLE"}
    segments = _rows(plan.get("segments"))
    intervals = [(row, span) for row in segments if (span := _interval(row))]
    duration = _number(plan.get("total_duration"))
    tail = _dict(tail)
    findings = []

    def add(code, priority, evidence, *, interval=None, recommendation):
        findings.append({"code": code, "priority": priority, "evidence": evidence,
                         "timeline_interval": list(interval) if interval else None,
                         "recommendation": recommendation})

    boundaries = [span[0] for _, span in intervals if span[0] > 0]
    if duration and tail.get("status") == "MEASURED":
        for cut in tail.get("cuts") or []:
            t = _number(cut)
            if t is None or not 0 < duration-t <= SHORT_TAIL_SECONDS:
                continue
            matched = (any(abs(t-b) <= CUT_MATCH_TOLERANCE for b in boundaries)
                       if intervals and len(intervals) == len(segments) else None)
            add("short_decoded_tail_cut", "P0",
                {"cut_time": t, "tail_seconds": round(duration-t, 3),
                 "matches_planned_cut": matched, "evidence_type": "decoded_scene_change_proxy"},
                interval=(t, duration),
                recommendation="Review source shot boundary, payoff and retained dialogue before trimming; do not remove an intentional final reaction.")
    if intervals and duration:
        last, span = intervals[-1]
        if span[1]-span[0] <= SHORT_TAIL_SECONDS:
            add("short_planned_final_segment", "P0", {"source_id": last.get("source_id"),
                "visual_role": last.get("visual_role")}, interval=span,
                recommendation="Verify that the brief ending is intentional and source-bound.")
    for row in _rows(contract.get("crop_diagnostics")):
        span = _interval(row)
        if row.get("visual_subject_role") not in FACE_ROLES:
            continue
        decision = _dict(row.get("subject_framing_v2"))
        audit = _dict(decision.get("applied_path_audit"))
        clipped = _number(audit.get("clipped_samples"))
        count = _number(audit.get("sample_count"))
        if clipped is not None and clipped > 0 and count is not None and count >= clipped:
            add("subject_clipped_samples", "P0", {"source_id": row.get("source_id"),
                "clipped_samples": clipped, "sample_count": count,
                "min_visible_fraction": _number(audit.get("min_visible_fraction"))},
                interval=span, recommendation="Re-evaluate source-bound subject trajectory or supported alternate shot.")
        elif decision.get("status") != "SAMPLED_PATH_PROVEN" or not count or audit.get("status") in {None, "NOT_MEASURED"}:
            add("subject_focus_unproven", "P0", {"source_id": row.get("source_id"),
                "status": decision.get("status"), "reason": decision.get("reason")},
                interval=span, recommendation="Inspect source faces and intended subject; do not substitute a random face.")

    if intervals:
        first, span = intervals[0]
        if first.get("visual_role") != "hook":
            add("hook_not_explicitly_identified", "P1", {"visual_role": first.get("visual_role")},
                interval=(span[0], min(span[1], span[0]+3)),
                recommendation="Review first three seconds for standalone hook; absence of a role is not proof of a weak opening.")
    payoff = [(row, span) for row, span in intervals if row.get("visual_role") in PAYOFF_ROLES]
    if intervals and not payoff:
        add("payoff_not_explicitly_identified", "P1", {},
            recommendation="Review source-bound setup, payoff and resolution; do not invent a climax.")
    for row, span in intervals:
        if span[1]-span[0] >= 5 and row.get("visual_subject_role") not in FACE_ROLES:
            add("long_non_face_plan_review", "P1", {"source_id": row.get("source_id"),
                "visual_subject_role": row.get("visual_subject_role")},
                interval=span, recommendation="Review pacing and visual intent; meaningful objects/actions may be retained.")
    words = _rows(captions.get("words"))
    if duration:
        for word in words:
            span = _interval(word, "s", "e")
            if span and span[1] > duration + 0.067:
                add("caption_word_beyond_output", "P1", {"word": str(word.get("w") or "")[:80]},
                    interval=span, recommendation="Verify source remapping and caption render duration.")
    alignment = _dict(plan.get("music_climax_alignment"))
    if alignment.get("status") == "MEASURED_HEURISTIC":
        error = _number(alignment.get("alignment_error_seconds"))
        target = _number(alignment.get("target_montage_time"))
        role = alignment.get("target_role")
        if role not in PAYOFF_ROLES or not any(
                row.get("visual_role") == role and target is not None and abs(span[0]-target) <= 0.12
                for row, span in payoff):
            add("music_payoff_target_unproven", "P2", {"target_role": role, "target_time": target},
                recommendation="Review narrative payoff before relying on alignment accuracy.")
        if error is not None and abs(error) > 0.25:
            add("music_peak_alignment_offset", "P2", {"error_seconds": error},
                recommendation="Review audible fit; preserve track speed, pitch and source dialogue.")
    coverage_complete = bool(intervals) and len(intervals) == len(segments) and tail.get("status") == "MEASURED"
    status = ("REVIEW_REQUIRED" if findings else "NO_FLAGS_IN_AVAILABLE_EVIDENCE" if coverage_complete
              else "INSUFFICIENT_EVIDENCE")
    return {"version": VERSION, "status": status,
            "findings": findings, "evidence_coverage": {"plan_segments": len(intervals),
                "crop_rows": len(_rows(contract.get("crop_diagnostics"))), "caption_words": len(words),
                "decoded_tail": tail.get("status", "NOT_MEASURED")},
            "decoded_tail": tail, "technical_gate_unchanged": True, "auto_repair": "NOT_APPLIED",
            "artistic_acceptance": "NOT_RUN", "listening_acceptance": "NOT_RUN",
            "retention_prediction": "NOT_AVAILABLE",
            "note": "Role labels and sampled evidence are review signals, not viewer response or human acceptance."}
