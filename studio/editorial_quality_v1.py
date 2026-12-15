"""Independent, evidence-bound editorial diagnostics for Cinematic Story.

This is not a viewer score, a technical delivery gate or an automatic trim.
A source/decoded cut discrepancy requires source review before changing a plan.
"""
from __future__ import annotations

import math
import re
import subprocess
import time
import copy

VERSION = "editorial-quality-intelligence-v1"
TAIL_SECONDS = 3.0
SHORT_TAIL_SECONDS = 0.75
CUT_MATCH_TOLERANCE = 0.12
FACE_ROLES = {"speaking_subject", "listener_reaction"}
PAYOFF_ROLES = {"payoff", "climax", "resolution"}
MAX_CORRECTION_CYCLES = 2
CORRECTION_WALL_SECONDS = 5.0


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


def _scene_id(value):
    match = re.search(r"(?:^|::)(scene-\d+)(?:::|$)", str(value or ""))
    return match.group(1) if match else ""


def _source_interval(row):
    row = _dict(row)
    start = _number(row.get("source_in", row.get("source_s", row.get("start"))))
    end = _number(row.get("source_out", row.get("source_e", row.get("end"))))
    return (start, end) if start is not None and end is not None and end > start else None


def _source_overlap(left, right, row, threshold=0.02):
    span = _source_interval(row)
    if not span:
        return False
    return min(right, span[1]) - max(left, span[0]) > threshold


def _source_words(rows):
    out = []
    for row in _rows(rows):
        source_start = _number(row.get("source_s"))
        source_end = _number(row.get("source_e"))
        if source_start is not None and source_end is not None and source_end > source_start:
            out.append({"source_s": source_start, "source_e": source_end, "w": row.get("w")})
    return out


def _endpoint_dialogue_evidence(plan, candidate, captions=None):
    """Return source-bound speech evidence that forbids an automatic trim."""
    candidate_source = _source_interval(candidate)
    if not candidate_source:
        return {"status": "NOT_MEASURED", "reason": "candidate_source_interval_missing"}
    left, right = candidate_source
    required = list(candidate.get("required_dialogue_unit_ids") or [])
    if required:
        return {"status": "PROVEN_DIALOGUE", "reason": "required_dialogue_unit_ids", "unit_ids": required}
    if candidate.get("dialogue_active") is True:
        return {"status": "PROVEN_DIALOGUE", "reason": "dialogue_active"}
    if str(candidate.get("visual_subject_role") or "") in FACE_ROLES:
        return {"status": "PRESERVE_REACTION", "reason": "intentional_face_role",
                "visual_subject_role": candidate.get("visual_subject_role")}
    retained = _dict(plan.get("retained_dialogue_timeline"))
    word_rows = _source_words(retained.get("words"))
    caption_data = _dict(captions)
    word_rows.extend(_source_words(caption_data.get("source_words")))
    for row in word_rows:
        if _source_overlap(left, right, row):
            return {"status": "PROVEN_DIALOGUE", "reason": "source_word_overlap", "word": row.get("w")}
    for key in ("audio_windows", "windows", "immutable_speech_intervals"):
        if any(_source_overlap(left, right, row) for row in _rows(retained.get(key))):
            return {"status": "PROVEN_DIALOGUE", "reason": f"{key}_overlap"}
    semantic = _dict(plan.get("semantic_timeline"))
    for row in _rows(semantic.get("source_intervals")):
        if not _source_overlap(left, right, row):
            continue
        if row.get("required_dialogue_unit_ids") or row.get("source_interval_kind") == "complete_dialogue_unit":
            return {"status": "PROVEN_DIALOGUE", "reason": "semantic_dialogue_interval",
                    "source_id": row.get("source_id")}
    return {"status": "NO_DIALOGUE_OVERLAP"}


def _terminal_gap_evidence(plan, captions=None):
    segments = _rows(plan.get("segments"))
    if len(segments) < 2:
        return None
    last = segments[-1]
    last_span = _interval(last)
    if not last_span or last_span[1] - last_span[0] > SHORT_TAIL_SECONDS:
        return None
    previous = segments[-2]
    previous_source = _source_interval(previous)
    candidate_source = _source_interval(last)
    if not previous_source or not candidate_source:
        return {"status": "REVIEW_REQUIRED", "reason": "source_interval_missing", "segment": last}
    candidate_id = str(last.get("source_id") or "")
    candidate_scene = _scene_id(candidate_id)
    previous_scene = _scene_id(previous.get("source_id"))
    if not candidate_scene or not previous_scene or candidate_scene == previous_scene:
        return {"status": "REVIEW_REQUIRED", "reason": "distinct_source_scene_not_proven",
                "candidate_scene": candidate_scene, "previous_scene": previous_scene}
    if not ("story-vad-gap" in candidate_id or "story-vad-gap" in str(last.get("event_id") or "")):
        return {"status": "REVIEW_REQUIRED", "reason": "not_an_explicit_vad_gap", "source_id": candidate_id}
    if str(last.get("visual_subject_role") or "") in FACE_ROLES:
        return {"status": "REVIEW_REQUIRED", "reason": "intentional_reaction_role",
                "visual_subject_role": last.get("visual_subject_role"), "source_id": candidate_id}
    dialogue = _endpoint_dialogue_evidence(plan, last, captions)
    if dialogue.get("status") != "NO_DIALOGUE_OVERLAP":
        return {"status": "REVIEW_REQUIRED", "reason": "endpoint_dialogue_or_reaction_evidence",
                "dialogue": dialogue, "source_id": candidate_id}
    boundaries = _rows(plan.get("source_scene_boundaries"))
    starts = {str(row.get("id") or ""): _number(row.get("start")) for row in boundaries}
    candidate_start = starts.get(candidate_scene)
    previous_start = starts.get(previous_scene)
    if candidate_start is None or previous_start is None or candidate_start <= previous_start:
        return {"status": "REVIEW_REQUIRED", "reason": "scene_boundary_evidence_missing",
                "candidate_scene": candidate_scene, "previous_scene": previous_scene}
    if candidate_source[0] < candidate_start - CUT_MATCH_TOLERANCE:
        return {"status": "REVIEW_REQUIRED", "reason": "candidate_before_scene_boundary",
                "source_interval": list(candidate_source), "scene_start": candidate_start}
    source_gap = max(0.0, candidate_source[0] - previous_source[1])
    if source_gap < 0.05:
        return {"status": "REVIEW_REQUIRED", "reason": "source_gap_not_proven", "source_gap": source_gap}
    return {"status": "SAFE_TO_REMOVE", "source_id": candidate_id,
            "candidate_scene": candidate_scene, "previous_scene": previous_scene,
            "source_interval": list(candidate_source), "timeline_interval": list(last_span),
            "source_gap_after_previous": round(source_gap, 3), "dialogue": dialogue,
            "boundary_evidence": {"candidate_scene_start": candidate_start,
                                  "previous_scene_start": previous_start}}


def _clip_timeline_rows(payload, duration):
    payload = copy.deepcopy(payload) if isinstance(payload, dict) else {}
    for key in ("words", "source_words", "phrases", "audio_windows", "windows",
                "immutable_speech_intervals"):
        rows = payload.get(key)
        if not isinstance(rows, list):
            continue
        kept = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            row = dict(row)
            left_key, right_key = ("s", "e") if "s" in row or "e" in row else ("start", "end")
            left = _number(row.get(left_key))
            right = _number(row.get(right_key))
            if left is None or right is None:
                kept.append(row)
                continue
            if left >= duration - 0.001:
                continue
            row[right_key] = round(min(duration, right), 3)
            if row[right_key] > left + 0.001:
                kept.append(row)
        payload[key] = kept
    ducking = _dict(payload.get("ducking"))
    if ducking:
        ducking["windows"] = _clip_timeline_rows({"windows": ducking.get("windows")}, duration).get("windows", [])
        payload["ducking"] = ducking
    if _number(payload.get("music_start_after_intro")) is not None:
        payload["music_start_after_intro"] = round(min(duration, float(payload["music_start_after_intro"])), 3)
    return payload


def _remove_terminal_segment(plan, evidence):
    updated = copy.deepcopy(plan)
    segments = _rows(updated.get("segments"))
    removed = segments.pop()
    updated["segments"] = segments
    duration = round(float(segments[-1].get("timeline_out") or 0.0), 3)
    old_duration = _number(plan.get("total_duration")) or 0.0
    updated["total_duration"] = duration
    updated["requested_duration"] = duration
    reason = str(updated.get("duration_selection_reason") or "").strip()
    suffix = "Source-bound editorial correction removed an unverified terminal VAD gap."
    updated["duration_selection_reason"] = f"{reason} {suffix}".strip()
    diag = _dict(updated.get("timeline_diagnostics"))
    removed_source = _source_interval(removed)
    removed_source_duration = (removed_source[1] - removed_source[0]) if removed_source else 0.0
    for key in ("selected_shots", "selected_shot_count"):
        if _number(diag.get(key)) is not None:
            diag[key] = max(0, int(diag[key]) - 1)
    for key in ("selected_source_duration", "estimated_selection_capacity", "planned_duration"):
        if _number(diag.get(key)) is not None:
            diag[key] = round(max(0.0, float(diag[key]) - (removed_source_duration if key == "selected_source_duration" else old_duration - duration)), 3)
    updated["timeline_diagnostics"] = diag
    semantic = _dict(updated.get("semantic_timeline"))
    candidate_id = str(removed.get("source_id") or "")
    candidate_block = str(removed.get("semantic_block_id") or "")
    candidate_variant = ""
    selected_variants = list(semantic.get("selected_variant_ids") or [])
    if selected_variants:
        candidate_variant = str(selected_variants[-1])
        semantic["selected_variant_ids"] = [value for value in selected_variants if str(value) != candidate_variant]
    semantic["selected_block_ids"] = [value for value in (semantic.get("selected_block_ids") or [])
                                       if str(value) != candidate_block]
    semantic["source_intervals"] = [row for row in _rows(semantic.get("source_intervals"))
                                     if str(row.get("source_id") or "") != candidate_id and
                                     str(row.get("semantic_block_id") or "") != candidate_block]
    removed_frames = max(0, int(round((old_duration - duration) * float(semantic.get("fps") or 30))))
    if _number(semantic.get("total_frames")) is not None:
        semantic["total_frames"] = max(0, int(semantic["total_frames"]) - removed_frames)
    if _number(semantic.get("total_seconds")) is not None:
        semantic["total_seconds"] = duration
    for key in ("context_frames", "max_reachable_frames"):
        if _number(semantic.get(key)) is not None:
            semantic[key] = max(0, int(semantic[key]) - removed_frames)
    reconciliation = _dict(semantic.get("render_frame_reconciliation"))
    if reconciliation:
        reconciliation["status"] = "EDITORIAL_CORRECTION_APPLIED"
        reconciliation["duration"] = duration
        reconciliation["solver_frames"] = semantic.get("total_frames")
        reconciliation["source_bound_frames"] = semantic.get("total_frames")
        reconciliation["source_bound_total_seconds"] = duration
        raw_output = list(reconciliation.get("raw_output") or [])
        if raw_output:
            raw_output.pop()
            reconciliation["raw_output"] = raw_output
        semantic["render_frame_reconciliation"] = reconciliation
    updated["semantic_timeline"] = semantic
    for key in ("approved_director_shot_ids", "narrative_context_shot_ids"):
        if isinstance(updated.get(key), list):
            updated[key] = [value for value in updated[key] if str(value) != candidate_id]
    remaining_events = {str(row.get("event_id") or "") for row in segments}
    if isinstance(updated.get("selected_event_ids"), list):
        removed_event = str(removed.get("event_id") or "")
        if removed_event and removed_event not in remaining_events:
            updated["selected_event_ids"] = [value for value in updated["selected_event_ids"]
                                              if str(value) != removed_event]
    sequence = _dict(updated.get("director_sequence"))
    if sequence:
        sequence["block_ids"] = [value for value in (sequence.get("block_ids") or [])
                                  if str(value) != candidate_block]
        sequence["rows"] = [row for row in _rows(sequence.get("rows"))
                             if str(row.get("block_id") or "") != candidate_block]
        reasons = list(sequence.get("transition_reasons") or [])
        if reasons:
            sequence["transition_reasons"] = reasons[:-1]
        updated["director_sequence"] = sequence
    retained = _clip_timeline_rows(updated.get("retained_dialogue_timeline"), duration)
    updated["retained_dialogue_timeline"] = retained
    captions = _dict(updated.get("captions"))
    if captions.get("word_count") is not None:
        captions["word_count"] = len(_rows(retained.get("words")))
    updated["captions"] = captions
    correction = {"version": VERSION, "status": "APPLIED", "correction_type": "REMOVE_TERMINAL_VAD_GAP",
                  "finding_code": "short_planned_final_segment", "source_bound_evidence": evidence,
                  "before": {"duration": old_duration, "segment_count": len(segments) + 1,
                             "removed_segment": removed},
                  "after": {"duration": duration, "segment_count": len(segments),
                            "last_segment": segments[-1] if segments else None},
                  "dialogue_impact": {"removed_source_dialogue_words": 0,
                                      "retained_word_count": len(_rows(retained.get("words")))},
                  "music_rebind_required": True, "recheck_status": "PENDING",
                  "technical_gate_unchanged": True}
    updated["editorial_correction"] = correction
    return updated, correction


def apply_bounded_corrections(plan, *, captions=None, cancel=None,
                              max_cycles=MAX_CORRECTION_CYCLES,
                              wall_budget_seconds=CORRECTION_WALL_SECONDS):
    """Apply only a proven source-bound terminal correction, fail-closed.

    The function never invents a replacement shot.  It returns the original
    plan unchanged when the endpoint is a reaction, contains dialogue, lacks
    scene-boundary evidence, exceeds the bounded cycle/time budget, or is
    cancelled.
    """
    original = copy.deepcopy(plan)
    if _dict(plan).get("edit_mode") != "cinematic_story":
        return original, {"version": VERSION, "status": "NOT_APPLICABLE", "cycles": 0,
                          "technical_gate_unchanged": True}
    started = time.monotonic()
    cycles = 0
    current = copy.deepcopy(plan)
    unresolved = []
    while cycles < max(0, int(max_cycles)):
        if cancel and cancel():
            return original, {"version": VERSION, "status": "CANCELLED", "cycles": cycles,
                              "applied_corrections": [], "unresolved_findings": unresolved,
                              "technical_gate_unchanged": True}
        if time.monotonic() - started > max(0.0, float(wall_budget_seconds)):
            unresolved.append({"code": "correction_wall_budget_exceeded"})
            break
        evidence = _terminal_gap_evidence(current, captions)
        if not evidence:
            break
        if evidence.get("status") != "SAFE_TO_REMOVE":
            unresolved.append({"code": "short_planned_final_segment", "evidence": evidence})
            break
        candidate = _rows(current.get("segments"))[-1]
        before_words = _source_words(_dict(current.get("retained_dialogue_timeline")).get("words"))
        candidate_source = _source_interval(candidate)
        if any(_source_overlap(candidate_source[0], candidate_source[1], row) for row in before_words):
            unresolved.append({"code": "dialogue_would_be_removed", "evidence": evidence})
            break
        proposed, correction = _remove_terminal_segment(current, evidence)
        duration = _number(proposed.get("total_duration")) or 0.0
        if not 30.0 <= duration <= 60.0:
            unresolved.append({"code": "corrected_duration_out_of_range", "duration": duration})
            break
        cycles += 1
        current = proposed
        # A second cycle is allowed only if a second independently proven
        # terminal candidate remains; no repeated deletion of one segment.
    correction = _dict(current.get("editorial_correction"))
    if cycles:
        report = {"version": VERSION, "status": "CORRECTED_RECHECK_PENDING", "cycles": cycles,
                  "max_cycles": int(max_cycles), "wall_budget_seconds": float(wall_budget_seconds),
                  "applied_corrections": [correction], "unresolved_findings": unresolved,
                  "technical_gate_unchanged": True, "recheck_status": "PENDING"}
        return current, report
    status = "REVIEW_REQUIRED" if unresolved else "NO_FLAGS_IN_AVAILABLE_EVIDENCE"
    return original, {"version": VERSION, "status": status, "cycles": 0,
                      "max_cycles": int(max_cycles), "wall_budget_seconds": float(wall_budget_seconds),
                      "applied_corrections": [], "unresolved_findings": unresolved,
                      "technical_gate_unchanged": True}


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
        region = _dict(row.get("visual_subject_v1"))
        region_audit = _dict(region.get("applied_region_audit"))
        if region.get("recovered_points") and (region_audit.get("status") != "SAMPLED_FACE_CONTAINED" or
                not region_audit.get("sample_count")):
            add("recovered_subject_region_unproven", "P0", {"source_id": row.get("source_id"),
                "region_audit": region_audit, "identity_credit": "NONE"},
                interval=span, recommendation="Review motion-supported regions against the actual crop; do not treat them as face detections.")
        if region.get("recovered_points"):
            decoded_region = _dict(region.get("decoded_region_verification"))
            if decoded_region.get("status") != "SAMPLED_REGION_MATCH":
                add("decoded_recovered_region_unconfirmed", "P0", {"source_id": row.get("source_id"),
                    "decoded_region_verification": decoded_region, "identity_credit": "NONE"},
                    interval=span, recommendation="Compare the recovered region with the decoded output; no identity or publication credit is inferred.")
        decoded_subject = _dict(row.get("decoded_subject_verification"))
        if decoded_subject.get("status") == "SAMPLED_NOT_CONFIRMED":
            add("decoded_subject_unconfirmed", "P0", {"source_id": row.get("source_id"),
                "samples": decoded_subject.get("samples"), "identity_credit": "NONE"},
                interval=span, recommendation="Inspect decoded output against the source; a missed detection is not proof of wrong identity.")
        elif decoded_subject.get("status") == "NOT_MEASURED" and decision.get("status") == "SAMPLED_PATH_PROVEN":
            add("decoded_subject_not_measured", "P1", {"source_id": row.get("source_id"),
                "reason": decoded_subject.get("reason")},
                interval=span, recommendation="Inspect the unverified decoded interval; source geometry alone is not decoded subject proof.")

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
    correction = _dict(plan.get("editorial_correction"))
    status = ("REVIEW_REQUIRED" if findings else "CORRECTED_RECHECK_PASSED"
              if correction.get("status") == "APPLIED" and coverage_complete else
              "NO_FLAGS_IN_AVAILABLE_EVIDENCE" if coverage_complete else "INSUFFICIENT_EVIDENCE")
    return {"version": VERSION, "status": status,
            "findings": findings, "evidence_coverage": {"plan_segments": len(intervals),
                "crop_rows": len(_rows(contract.get("crop_diagnostics"))), "caption_words": len(words),
                "decoded_tail": tail.get("status", "NOT_MEASURED")},
            "decoded_tail": tail, "technical_gate_unchanged": True,
            "auto_repair": "APPLIED_SOURCE_BOUND" if correction.get("status") == "APPLIED" else "NOT_APPLIED",
            "source_bound_correction": correction or None,
            "artistic_acceptance": "NOT_RUN", "listening_acceptance": "NOT_RUN",
            "retention_prediction": "NOT_AVAILABLE",
            "note": "Role labels and sampled evidence are review signals, not viewer response or human acceptance."}
