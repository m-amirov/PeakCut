"""Pure semantic-edit contracts for Stage 6D.

The module deliberately has no model, FFmpeg, or filesystem calls.  It turns
word timestamps and the existing scene/event index into auditable editorial
units, then validates the Director's ordered sequence independently of the
Director's own scores.
"""
from __future__ import annotations

import math
import re


SEMANTIC_VERSION = "cinematic-semantic-5"
_PUNCTUATION = ".?!。！？…"
_WORD_RE = re.compile(r"\S+")


def _normalise_words(rows):
    out = []
    for index, row in enumerate(rows or [], 1):
        if not isinstance(row, dict):
            continue
        try:
            start = float(row.get("s", row.get("start", row.get("start_time"))))
            end = float(row.get("e", row.get("end", row.get("end_time", start))))
        except (TypeError, ValueError):
            continue
        text = str(row.get("w", row.get("text", row.get("word", row.get("content", "")))) or "").strip()
        if not text or not math.isfinite(start) or not math.isfinite(end) or end <= start:
            continue
        out.append({"w": text, "s": round(start, 3), "e": round(end, 3),
                    "word_id": str(row.get("word_id") or row.get("id") or f"word-{index:06d}"),
                    "source_segment": row.get("source_segment"),
                    "source_s": row.get("source_s", start), "source_e": row.get("source_e", end),
                    "context_end_proven": bool(row.get("context_end_proven")),
                    "context_end": row.get("context_end")})
    return sorted(out, key=lambda row: (row["s"], row["e"]))


def _ends_sentence(text):
    return str(text or "").rstrip().endswith(tuple(_PUNCTUATION))


def build_dialogue_units(words, scenes=None, gap=0.55, punctuation_pause=0.18,
                         max_words=24, max_duration=8.0, vad_windows=None,
                         context_complete=False):
    """Build complete utterance candidates without trusting punctuation alone.

    A punctuation mark is only a candidate boundary.  A pause, or the end of
    the supplied ASR context together with a non-empty utterance, supplies the
    boundary proof.  This keeps a phrase intact when it crosses sequential
    source shots.
    """
    normalized = _normalise_words(words)
    if not normalized:
        return []
    context_complete = bool(context_complete or any(row.get("context_end_proven") for row in normalized))
    groups, current = [], []
    for word in normalized:
        if current:
            previous = current[-1]
            pause = float(word["s"]) - float(previous["e"])
            split = False
            if pause > float(gap):
                split = True
            elif _ends_sentence(previous["w"]) and pause >= float(punctuation_pause):
                split = True
            if split:
                groups.append((current, None))
                current = []
        current.append(word)
    if current:
        groups.append((current, None))

    units = []
    cursor = 0
    for index, (group, group_forced_reason) in enumerate(groups, 1):
        before = normalized[max(0, normalized.index(group[0]) - 3):normalized.index(group[0])]
        after_start = normalized.index(group[-1]) + 1
        after = normalized[after_start:after_start + 3]
        next_pause = (float(after[0]["s"]) - float(group[-1]["e"])) if after else None
        punctuated = _ends_sentence(group[-1]["w"])
        context_end_proven = bool(group[-1].get("context_end_proven"))
        if group_forced_reason:
            proof = group_forced_reason
        elif next_pause is not None and next_pause > float(gap):
            proof = "pause_after"
        elif punctuated and next_pause is not None and next_pause >= float(punctuation_pause):
            proof = "punctuation_plus_pause"
        elif not after and context_complete and context_end_proven:
            proof = "vad_pause_after" if vad_windows else "terminal_punctuation_with_context_end"
        else:
            proof = "unproven_context_boundary"
        start, end = float(group[0]["s"]), float(group[-1]["e"])
        unit = {"id": f"dialogue-{index:04d}", "start": round(start, 3), "end": round(end, 3),
                "text": " ".join(row["w"] for row in group).strip(),
                "words": [dict(row) for row in group], "complete": proof in {
                    "pause_after", "punctuation_plus_pause", "vad_pause_after", "terminal_punctuation_with_context_end"},
                "boundary_proof": proof, "context_before": " ".join(row["w"] for row in before),
                "context_after": " ".join(row["w"] for row in after)}
        shot_ids = []
        for scene in scenes or []:
            try:
                scene_start, scene_end = float(scene.get("start")), float(scene.get("end"))
            except (TypeError, ValueError):
                continue
            if scene_end > start + 0.001 and scene_start < end - 0.001:
                shot_id = str(scene.get("id") or "")
                if shot_id:
                    shot_ids.append(shot_id)
        unit["source_shot_ids"] = shot_ids
        unit["source_interval"] = {"start": round(start, 3), "end": round(end, 3)}
        if vad_windows and not after and context_complete and punctuated:
            active_end = max((float(row.get("end") or 0) for row in vad_windows), default=0.0)
            context_end = max((float(row.get("context_end") or 0) for row in group if row.get("context_end") is not None), default=0.0)
            if active_end < start or (context_end and active_end <= context_end - float(punctuation_pause)):
                unit["boundary_proof"] = "vad_pause_after"
                unit["complete"] = True
        units.append(unit)
    return units


def _overlap(a_start, a_end, b_start, b_end):
    return min(float(a_end), float(b_end)) - max(float(a_start), float(b_start)) > 0.001


def build_semantic_blocks(events, scenes, words=None):
    """Create source-backed editorial blocks from events and full utterances."""
    scene_by_id = {str(row.get("id")): row for row in scenes or [] if isinstance(row, dict)}
    units = build_dialogue_units(words or [], scenes or [])
    blocks = []
    for index, event in enumerate(events or [], 1):
        event_id = str(event.get("id") or f"event-{index:04d}")
        try:
            event_start, event_end = float(event.get("start") or 0), float(event.get("end") or 0)
        except (TypeError, ValueError):
            continue
        event_shots = [scene_by_id[str(shot_id)] for shot_id in event.get("shot_ids") or []
                       if str(shot_id) in scene_by_id]
        source_intervals = [{"source_id": str(scene.get("id")), "start": round(float(scene.get("start") or 0), 3),
                             "end": round(float(scene.get("end") or 0), 3)} for scene in event_shots]
        event_units = [unit for unit in units if _overlap(unit["start"], unit["end"], event_start, event_end)]
        block_type = "speech" if event_units else ("reaction" if event.get("dialogue") else
                                                    "action" if event.get("face_shot_count") or event.get("motion_intensity")
                                                    else "visual_interlude")
        block_id = f"block-{index:04d}"
        boundaries = [round(event_start, 3), round(event_end, 3)]
        for unit in event_units:
            if event_start <= unit["start"] <= event_end:
                boundaries.append(unit["start"])
            if event_start <= unit["end"] <= event_end:
                boundaries.append(unit["end"])
        blocks.append({"id": block_id, "source_event_id": event_id,
                       "source_intervals": source_intervals, "source_start": round(event_start, 3),
                       "source_end": round(event_end, 3), "duration": round(max(0.0, event_end - event_start), 3),
                       "block_type": block_type, "content": str(event.get("dialogue") or "").strip()[:600],
                       "characters": event.get("characters") or event.get("target_characters") or [],
                       "character_role": str(event.get("focus_mode") or "target_character")[:120],
                       "dialogue_units": [dict(unit) for unit in event_units],
                       "dialogue_unit_ids": [unit["id"] for unit in event_units],
                       "required_dialogue_unit_ids": [unit["id"] for unit in event_units if unit.get("complete")],
                       "full_original_dialogue": [unit["text"] for unit in event_units],
                       "dialogue_context": [{"before": unit.get("context_before", ""), "after": unit.get("context_after", "")}
                                            for unit in event_units],
                       "action_or_emotion": str(event.get("action_or_emotion") or event.get("dialogue") or
                                                 event.get("focus_mode") or "visual event")[:240],
                       "theme_tags": [tag for tag in (str(event.get("dominant_visual_group") or ""), block_type) if tag],
                       "allowed_edit_boundaries": sorted(set(boundaries)),
                       "vertical_crop_suitability": "confirmed_target" if any(
                           (scene.get("target_subject_evidence") or {}).get("status") == "confirmed" for scene in event_shots) else "candidate",
                       "dramaturgical_function": "unassigned_until_director",
                       "transition_to_next": {"reason": "", "continuity": ""},
                       "source_connected": bool(source_intervals) and all(
                           str(interval.get("source_id")) in scene_by_id and
                           float(interval.get("end") or 0) > float(interval.get("start") or 0)
                           for interval in source_intervals)})
    # A speech unit can straddle the event boundary created by shot grouping.
    # Keep one editorial owner, but retain every source event/interval needed
    # to render and audit the complete utterance. Continuation blocks no longer
    # duplicate the same unit, which prevents captions/audio from being split
    # or counted twice.
    by_unit = {}
    for block in blocks:
        block["source_event_ids"] = [str(block.get("source_event_id"))]
        for unit in block.get("dialogue_units") or []:
            by_unit.setdefault(str(unit.get("id")), []).append(block)
    for unit_id, owners in by_unit.items():
        if len(owners) < 2:
            continue
        owner = min(owners, key=lambda block: float(block.get("source_start") or 0))
        for continuation in sorted(owners, key=lambda block: float(block.get("source_start") or 0)):
            event_id = str(continuation.get("source_event_id"))
            if event_id not in owner["source_event_ids"]:
                owner["source_event_ids"].append(event_id)
            for interval in continuation.get("source_intervals") or []:
                if interval not in owner["source_intervals"]:
                    owner["source_intervals"].append(dict(interval))
            if continuation is owner:
                continue
            continuation["dialogue_units"] = [unit for unit in continuation.get("dialogue_units") or []
                                               if str(unit.get("id")) != unit_id]
            continuation["dialogue_unit_ids"] = [value for value in continuation.get("dialogue_unit_ids") or []
                                                  if str(value) != unit_id]
            continuation["required_dialogue_unit_ids"] = [value for value in continuation.get("required_dialogue_unit_ids") or []
                                                           if str(value) != unit_id]
            continuation["full_original_dialogue"] = [text for index, text in enumerate(continuation.get("full_original_dialogue") or [])
                                                      if index < len(continuation.get("dialogue_units") or [])]
            continuation["dialogue_context"] = continuation.get("dialogue_context") or []
        owner["source_event_ids"] = list(dict.fromkeys(owner["source_event_ids"]))
        owner["source_intervals"] = sorted(owner["source_intervals"], key=lambda row: float(row.get("start") or 0))
        owner["source_start"] = round(min(float(row.get("start") or owner["source_start"]) for row in owner["source_intervals"]), 3)
        owner["source_end"] = round(max(float(row.get("end") or owner["source_end"]) for row in owner["source_intervals"]), 3)
        owner["duration"] = round(max(0.0, owner["source_end"] - owner["source_start"]), 3)
        owner["allowed_edit_boundaries"] = sorted(set(owner.get("allowed_edit_boundaries") or []) |
                                                   {float(row.get("start") or 0) for row in owner["source_intervals"]} |
                                                   {float(row.get("end") or 0) for row in owner["source_intervals"]})
    return blocks


def _interval_seconds(row):
    return max(0.0, float(row.get("source_out", row.get("end", 0)) or 0) -
               float(row.get("source_in", row.get("start", 0)) or 0))


def _interval_bounds(row):
    try:
        left = float(row.get("source_in", row.get("start", 0)) or 0)
        right = float(row.get("source_out", row.get("end", left)) or left)
    except (TypeError, ValueError):
        return None
    return left, right if right > left else left


def _source_intervals_overlap(left, right, tolerance=0.001):
    """Return whether two source ranges reuse any actual source time."""
    left_bounds = _interval_bounds(left)
    right_bounds = _interval_bounds(right)
    if not left_bounds or not right_bounds:
        return False
    return min(left_bounds[1], right_bounds[1]) - max(left_bounds[0], right_bounds[0]) > float(tolerance)


def _interval_sets_overlap(left_rows, right_rows):
    return any(_source_intervals_overlap(left, right)
               for left in left_rows or [] for right in right_rows or [])


def _interval_union_seconds(rows):
    ranges = sorted((_interval_bounds(row) for row in rows or []), key=lambda value: (value[0], value[1]) if value else (0, 0))
    merged = []
    for bounds in ranges:
        if not bounds or bounds[1] <= bounds[0]:
            continue
        if merged and bounds[0] <= merged[-1][1] + 0.001:
            merged[-1] = (merged[-1][0], max(merged[-1][1], bounds[1]))
        else:
            merged.append(bounds)
    return sum(right - left for left, right in merged)


def _interval_signature(rows):
    return tuple(sorted((str(row.get("parent_shot_id") or _base_source_id(row.get("source_id"))),
                         round(float((_interval_bounds(row) or (0, 0))[0]), 3),
                         round(float((_interval_bounds(row) or (0, 0))[1]), 3))
                        for row in rows or []))


def _compact_interval(row):
    """Keep solver footprint state independent from large evidence payloads."""
    bounds = _interval_bounds(row)
    if not bounds:
        return {"source_id": str(row.get("source_id") or ""), "source_in": 0.0, "source_out": 0.0}
    return {"source_id": str(row.get("source_id") or ""),
            "parent_shot_id": str(row.get("parent_shot_id") or _base_source_id(row.get("source_id"))),
            "source_in": round(bounds[0], 3), "source_out": round(bounds[1], 3)}


def _interval_evidence_status(row, key):
    evidence = row.get(key) or {}
    if not isinstance(evidence, dict):
        return "not_checked"
    status = str(evidence.get("status") or "").lower()
    if status in {"confirmed", "pass", "accepted", "checked_accepted"}:
        return "confirmed"
    if status in {"rejected", "fail", "blocked"}:
        return "rejected"
    return "not_checked"


def _speech_active_evidence(evidence):
    """Use speech-specific states when an opt-in Stage 6E audit provides them.

    Legacy evidence contains only energy ``active_intervals`` and deliberately
    keeps its existing behavior.  Stage 6E adds ``activity_states`` so music,
    noise and effects do not become speech merely because their RMS is high.
    """
    if not isinstance(evidence, dict):
        return []
    states = evidence.get("activity_states")
    if isinstance(states, list):
        return [row for row in states if isinstance(row, dict) and row.get("state") == "speech_active"]
    return list(evidence.get("active_intervals") or [])


def _uncertain_speech_evidence(evidence):
    if not isinstance(evidence, dict) or not isinstance(evidence.get("activity_states"), list):
        return []
    return [row for row in evidence["activity_states"]
            if isinstance(row, dict) and row.get("state") == "uncertain"]


def block_capacity_variants(blocks, scenes, approved_intervals=None, fps=30):
    """Build whole, source-backed semantic variants for the timeline solver."""
    approved = [row for row in (approved_intervals or []) if isinstance(row, dict)]
    by_source = {str(row.get("id")): row for row in scenes or [] if isinstance(row, dict)}
    out = []
    for block in blocks or []:
        block_id = str(block.get("id") or "")
        source_ids = {str(row.get("source_id")) for row in block.get("source_intervals") or []}
        rows = []
        for item in approved:
            source_id = _base_source_id(item.get("id") or item.get("source_id"))
            item_block_id = str(item.get("semantic_block_id") or item.get("_semantic_block_id") or "")
            if source_id not in source_ids and item_block_id != block_id:
                continue
            source_row = by_source.get(source_id, {})
            left = float(item.get("source_in", item.get("start", source_row.get("start", 0))) or 0)
            right = float(item.get("source_out", item.get("end", source_row.get("end", left))) or left)
            left = max(left, float(source_row.get("start", left) or left))
            right = min(right, float(source_row.get("end", right) or right))
            if right <= left:
                continue
            source_id = str(item.get("id") or item.get("source_id"))
            evidence = item.get("dialogue_boundary_evidence") or item.get("speech_exclusion_evidence") or {}
            base_row = {"source_id": source_id,
                         "parent_shot_id": source_id, "source_in": round(left, 3), "source_out": round(right, 3),
                         "identity_evidence": item.get("identity_evidence") or item.get("target_subject_evidence") or {},
                         "crop_evidence": item.get("crop_evidence") or {"status": "not_checked"},
                         "dialogue_boundary_evidence": evidence or {"status": "not_checked"},
                         "anchor_class": str(item.get("anchor_class") or "target_character"),
                         "crop_anchor": item.get("crop_anchor") or {},
                         "cache_status": item.get("cache_status") or "fresh_checked",
                         "reframe_center_x": item.get("reframe_center_x"),
                         "reframe_center_y": item.get("reframe_center_y"), "face_box": item.get("face_box"),
                         "target_subject_evidence": item.get("target_subject_evidence") or {}}
            rows.append(base_row)
            # A full approved shot may contain speech while its persisted VAD
            # evidence proves one or more silent sub-intervals.  Preserve the
            # full row for complete dialogue variants, but expose those safe
            # intervals as separate visual candidates instead of discarding
            # the entire shot or treating active speech as visual capacity.
            safe_intervals = evidence.get("safe_intervals") if isinstance(evidence, dict) else None
            if isinstance(safe_intervals, list):
                parent_id = _base_source_id(source_id)
                for safe in safe_intervals:
                    try:
                        safe_start = max(left, float(safe.get("start")))
                        safe_end = min(right, float(safe.get("end")))
                    except (AttributeError, TypeError, ValueError):
                        continue
                    if safe_end - safe_start <= 0.02:
                        continue
                    derived = dict(base_row)
                    derived["source_id"] = f"{parent_id}::sub-{safe_start:.3f}-{safe_end:.3f}"
                    derived["parent_shot_id"] = parent_id
                    derived["source_in"] = round(safe_start, 3)
                    derived["source_out"] = round(safe_end, 3)
                    derived["source_interval_kind"] = "vad_safe_visual_subinterval"
                    rows.append(derived)
        rows.sort(key=lambda row: (row["source_in"], row["source_out"], row["source_id"]))
        merged = []
        for row in rows:
            if (merged and row["parent_shot_id"] == merged[-1]["parent_shot_id"] and
                    row["source_in"] <= merged[-1]["source_out"] + 0.001 and
                    row.get("source_interval_kind") != "vad_safe_visual_subinterval" and
                    merged[-1].get("source_interval_kind") != "vad_safe_visual_subinterval"):
                merged[-1]["source_out"] = round(max(merged[-1]["source_out"], row["source_out"]), 3)
                for key in ("identity_evidence", "crop_evidence", "dialogue_boundary_evidence"):
                    if _interval_evidence_status(row, key) == "confirmed":
                        merged[-1][key] = row.get(key) or merged[-1].get(key) or {}
            else:
                merged.append(dict(row))
        rows = merged
        units = {str(unit.get("id")): unit for unit in block.get("dialogue_units") or []}
        required = [str(unit.get("id")) for unit in block.get("dialogue_units") or [] if unit.get("complete")]
        variants = []
        for left in range(len(rows)):
            for right in range(left + 1, len(rows) + 1):
                group = rows[left:right]
                if right - left > 1 and any(
                        group[index]["source_in"] > group[index - 1]["source_out"] + 0.08 or
                        _source_intervals_overlap(group[index], group[previous])
                        for index in range(1, len(group))
                        for previous in range(index)):
                    break
                overlaps_dialogue = any(
                    row["source_out"] > float(unit.get("start") or 0) and
                    row["source_in"] < float(unit.get("end") or 0)
                    for row in group for unit in (block.get("dialogue_units") or []))
                vad_active = []
                uncertain_active = []
                for row in group:
                    evidence = row.get("dialogue_boundary_evidence") or {}
                    vad_active.extend(_speech_active_evidence(evidence))
                    uncertain_active.extend(_uncertain_speech_evidence(evidence))
                overlaps_vad_activity = any(
                    row["source_out"] > float(active.get("start") or 0) and
                    row["source_in"] < float(active.get("end") or 0)
                    for row in group for active in vad_active)
                overlaps_uncertain_activity = any(
                    row["source_out"] > float(active.get("start") or 0) and
                    row["source_in"] < float(active.get("end") or 0)
                    for row in group for active in uncertain_active)
                overlaps_dialogue = overlaps_dialogue or overlaps_vad_activity
                overlaps_unproven_dialogue = any(
                    not unit.get("complete") and
                    row["source_out"] > float(unit.get("start") or 0) and
                    row["source_in"] < float(unit.get("end") or 0)
                    for row in group for unit in (block.get("dialogue_units") or []))
                covered_dialogue_ids = []
                partial_complete_dialogue = False
                for unit_id in required:
                    unit = units.get(unit_id) or {}
                    ranges = [(row["source_in"], row["source_out"]) for row in group
                              if row["source_out"] > float(unit.get("start") or 0) and
                              row["source_in"] < float(unit.get("end") or 0)]
                    covered = _union_covers(ranges, float(unit.get("start") or 0), float(unit.get("end") or 0))
                    unit_overlaps = bool(ranges)
                    if covered:
                        covered_dialogue_ids.append(unit_id)
                    elif unit_overlaps:
                        partial_complete_dialogue = True
                visual_only = bool(not overlaps_dialogue and not overlaps_vad_activity and not overlaps_uncertain_activity)
                if overlaps_unproven_dialogue or partial_complete_dialogue or overlaps_uncertain_activity or (overlaps_vad_activity and not covered_dialogue_ids) or (
                        not visual_only and not covered_dialogue_ids):
                    continue
                variant_required = covered_dialogue_ids
                duration = round(_interval_union_seconds(group), 3)
                identity_ok = all(
                    _interval_evidence_status(row, "identity_evidence") == "confirmed" or
                    (str(row.get("anchor_class") or "") == "context_face" and
                     (row.get("identity_evidence") or {}).get("identity_credited") is False)
                    for row in group)
                crop_ok = all(_interval_evidence_status(row, "crop_evidence") == "confirmed" for row in group)
                boundary_ok = all(_interval_evidence_status(row, "dialogue_boundary_evidence") != "rejected" for row in group)
                variant = {
                    "variant_id": f"{block_id}:variant-{len(variants) + 1:03d}", "block_id": block_id,
                    "source_intervals": [dict(row) for row in group], "duration": duration,
                    "duration_frames": int(round(duration * float(fps))), "required_dialogue_unit_ids": variant_required,
                    "variant_kind": ("visual_interlude" if visual_only or not variant_required
                                     else "dialogue_block"),
                    "complete_dialogue_atomic": bool(variant_required or not (block.get("dialogue_units") or [])),
                    "dialogue_continuity": {"status": "PASS" if variant_required else "NOT_APPLICABLE",
                                            "unit_ids": variant_required,
                                            "reason": ("source interval is outside every dialogue unit" if visual_only else
                                                       "selected complete source-backed utterance(s); other block utterances may remain unselected")},
                    "dialogue_exclusion_evidence": {"status": "PASS" if not overlaps_dialogue else "NOT_APPLICABLE",
                                                     "reason": "no dialogue unit overlaps this visual interlude" if visual_only else "selected dialogue unit remains atomic"},
                    "crop_evidence": {"status": "PASS" if crop_ok else "NOT_CHECKED"},
                    "identity_evidence": {"status": "PASS" if identity_ok else "NOT_CHECKED"},
                    "anchor_classes": sorted(set(str(row.get("anchor_class") or "target_character") for row in group)),
                    "identity_credited": not any(str(row.get("anchor_class") or "") == "context_face" for row in group),
                    "dialogue_boundary_evidence": {"status": "PASS" if boundary_ok else "BLOCKED"},
                    "allowed_edit_boundaries": sorted(set(
                        [float(value) for value in (block.get("allowed_edit_boundaries") or [])] +
                        [row["source_in"] for row in group] + [row["source_out"] for row in group])),
                    "allowed_transitions": ["hard_cut", "natural_pause"],
                    "semantic_relevance": str(block.get("action_or_emotion") or block.get("block_type") or "source-backed semantic block"),
                    "dramaturgical_function": ("source-backed visual interlude outside dialogue" if visual_only else
                                                str(block.get("dramaturgical_function") or "source-backed semantic block")),
                    "full_dialogue_text": [str(unit.get("text") or "") for unit in (block.get("dialogue_units") or []) if str(unit.get("id")) in variant_required],
                    "eligible": bool(identity_ok and crop_ok and boundary_ok and (bool(variant_required) or visual_only)),
                }
                variants.append(variant)
                if visual_only and variant["eligible"] and variant["duration_frames"] > 1:
                    # A silent visual interval may end on any frame inside its
                    # independently VAD-verified source range.  This is a
                    # bounded duration alternative, never a speech trim or a
                    # frozen-frame filler.
                    final_row = group[-1]
                    boundary_evidence = final_row.get("dialogue_boundary_evidence") or {}
                    safe_ranges = boundary_evidence.get("safe_intervals") if isinstance(boundary_evidence, dict) else None
                    if not safe_ranges and isinstance(boundary_evidence, dict) and not (boundary_evidence.get("active_intervals") or []):
                        safe_ranges = [{"start": final_row["source_in"], "end": final_row["source_out"]}]
                    safe_end = max((min(float(row.get("end") or 0), final_row["source_out"])
                                    for row in (safe_ranges or [])
                                    if float(row.get("end") or 0) > final_row["source_in"]), default=0.0)
                    final_full_frames = int(round(_interval_seconds(final_row) * float(fps)))
                    max_final_frames = min(final_full_frames, int(math.floor((safe_end - final_row["source_in"]) * float(fps) + 1e-6)))
                    for final_frames in range(1, max_final_frames + 1):
                        trim_frames = final_full_frames - final_frames
                        if trim_frames <= 0:
                            continue
                        trimmed = dict(variant)
                        trimmed["variant_id"] = f"{block_id}:variant-{len(variants) + 1:03d}"
                        trimmed_intervals = [dict(item) for item in variant["source_intervals"]]
                        final_interval = trimmed_intervals[-1]
                        final_interval["source_out"] = round(
                            float(final_interval["source_in"]) + final_frames / float(fps), 3)
                        if final_interval["source_out"] <= float(final_interval["source_in"]):
                            continue
                        trimmed["source_intervals"] = trimmed_intervals
                        trimmed["duration_frames"] = variant["duration_frames"] - trim_frames
                        trimmed["duration"] = round(trimmed["duration_frames"] / float(fps), 3)
                        trimmed["allowed_edit_boundaries"] = sorted(set(
                            list(variant["allowed_edit_boundaries"]) + [final_interval["source_out"]]))
                        trimmed["duration_variation"] = {
                            "status": "PASS", "type": "visual_vad_silent_frame_trim",
                            "trim_frames": trim_frames, "source_vad_proof": "dialogue_exclusion_evidence",
                        }
                        variants.append(trimmed)
        variants_before_pruning = len(variants)
        unique_variants = {}
        for variant in variants:
            key = (int(variant.get("duration_frames") or 0), _interval_signature(variant.get("source_intervals") or []))
            previous = unique_variants.get(key)
            if previous is None or str(variant.get("variant_id") or "") < str(previous.get("variant_id") or ""):
                unique_variants[key] = variant
        variants = sorted(unique_variants.values(), key=lambda row: (row["duration_frames"], row["variant_id"]))
        out.append({"block_id": block_id, "block_type": block.get("block_type"),
                    "required_dialogue_unit_ids": required, "variants": variants,
                    "capacity_seconds": round(max((float(row.get("duration") or 0) for row in variants), default=0.0), 3),
                    "checked_interval_count": len(rows),
                    "unverified_interval_count": sum(1 for row in rows if _interval_evidence_status(row, "crop_evidence") != "confirmed"),
                    "variants_before_pruning": variants_before_pruning,
                    "variants_after_pruning": len(variants),
                    "pruning": {"method": "exact_duration_and_source_interval_deduplication",
                                "preserves_every_unique_duration_and_source_footprint": True}})
    return out


def _variant_frame_accounting(variant, fps):
    """Partition planned frames by interval, not by the enclosing dialogue.

    This is planning evidence, not measured identity coverage of rendered
    pixels. Quantize cumulative duration within the atomic variant so the
    category counts sum exactly to its declared output frame count. Never
    infer a target from the presence of a face or from a mixed block flag.
    """
    total = int(variant.get("duration_frames") or round(float(variant.get("duration") or 0) * float(fps)))
    counts = {"target": 0, "context": 0, "unknown": 0, "remainder": 0}
    intervals = variant.get("source_intervals") or []
    if total <= 0 or not intervals:
        counts["remainder"] = max(0, total)
        return counts
    spans = []
    previous = 0
    for row in intervals:
        if not isinstance(row, dict):
            return {"target": 0, "context": 0, "unknown": 0, "remainder": total}
        bounds = _interval_bounds(row)
        if not bounds or not all(math.isfinite(x) for x in bounds) or bounds[1] <= bounds[0]:
            return {"target": 0, "context": 0, "unknown": 0, "remainder": total}
        spans.append(bounds[1] - bounds[0])
        boundary = int(round(round(math.fsum(spans), 9) * float(fps)))
        if boundary > total:
            return {"target": 0, "context": 0, "unknown": 0, "remainder": total}
        frames = boundary - previous
        previous = boundary
        anchor = row.get("anchor_class")
        evidence = row.get("identity_evidence") or {}
        if not isinstance(evidence, dict):
            evidence = {}
        if (anchor == "target_character" and evidence.get("identity_credited") is not False and
                _interval_evidence_status(row, "identity_evidence") == "confirmed"):
            category = "target"
        elif (anchor == "context_face" and
              evidence.get("identity_credited") is False):
            category = "context"
        else:
            category = "unknown"
        counts[category] += frames
    counts["remainder"] = total - previous
    return counts


def solve_semantic_timeline(block_variants, director_sequence, target_frames, fps=30, beam_width=8,
                            max_context_frames=None):
    """Choose whole verified block variants with deterministic frame DP.

    ``max_context_frames`` is opt-in for the experimental Narrative profile;
    the established Stage 6D callers retain the original unconstrained
    behaviour. Context variants never receive target identity credit.
    """
    target_frames = max(1, int(target_frames))
    context_limit = (max(0, int(max_context_frames)) if max_context_frames is not None else None)

    # Keep the unconstrained legacy solver's selection behavior unchanged.
    # Narrative mode must enforce the context limit using interval-level counts.
    accounting_cache = {}

    def accounting(variant):
        key = id(variant)
        if key not in accounting_cache:
            accounting_cache[key] = _variant_frame_accounting(variant, fps)
        return accounting_cache[key]

    def context_frames(variants):
        if context_limit is not None:
            return sum(accounting(variant)["context"] for variant in variants)
        return sum(int(variant.get("duration_frames") or round(float(variant.get("duration") or 0) * float(fps)))
                   for variant in variants
                   if variant.get("identity_credited") is False or "context_face" in (variant.get("anchor_classes") or []))
    rows_by_block = {}
    for row in block_variants or []:
        if not isinstance(row, dict) or not row.get("block_id"):
            continue
        block_id = str(row.get("block_id"))
        if "variants" in row:
            rows_by_block[block_id] = dict(row)
        elif row.get("variant_id"):
            grouped = rows_by_block.setdefault(block_id, {"block_id": block_id, "variants": [],
                                                          "required_dialogue_unit_ids": []})
            grouped["variants"].append(dict(row))
            grouped["required_dialogue_unit_ids"] = list(dict.fromkeys(
                grouped["required_dialogue_unit_ids"] + [str(value) for value in row.get("required_dialogue_unit_ids") or []]))
    sequence_ids = [str(value) for value in (director_sequence or {}).get("block_ids") or []]
    if not sequence_ids:
        sequence_ids = [str(row.get("block_id")) for row in block_variants or [] if row.get("block_id")]
    sequence_ids = list(dict.fromkeys(sequence_ids))
    reasons = {str(row.get("block_id")): str(row.get("transition_reason") or "")
               for row in (director_sequence or {}).get("rows") or [] if isinstance(row, dict)}
    # Most source intervals belong to one event and therefore cannot overlap
    # intervals from another Director block.  In that common case the future
    # reachability state needs only the frame count.  Keep a compact footprint
    # only for exceptional cross-block overlaps; collapsing every state by
    # duration would lose valid continuations, while retaining every full
    # interval footprint makes the bounded search explode.
    cross_block_conflicts = {}
    variants_by_key = {}
    for block_id in sequence_ids:
        row = rows_by_block.get(block_id) or {}
        for variant_index, variant in enumerate(row.get("variants") or []):
            if not isinstance(variant, dict) or not variant.get("eligible", True):
                continue
            intervals = [_compact_interval(interval) for interval in variant.get("source_intervals") or []]
            variants_by_key[(block_id, variant_index)] = (block_id, intervals)
    variant_items = list(variants_by_key.items())
    for index, (left_key, (left_block, left_intervals)) in enumerate(variant_items):
        for right_key, (right_block, right_intervals) in variant_items[index + 1:]:
            if left_block == right_block:
                continue
            for left_index, left_interval in enumerate(left_intervals):
                if any(_source_intervals_overlap(left_interval, right_interval)
                       for right_interval in right_intervals):
                    cross_block_conflicts.setdefault((left_key, left_index), []).append(left_interval)
            for right_index, right_interval in enumerate(right_intervals):
                if any(_source_intervals_overlap(right_interval, left_interval)
                       for left_interval in left_intervals):
                    cross_block_conflicts.setdefault((right_key, right_index), []).append(right_interval)
    states = {0: {"frames": 0, "context_frames": 0, "variants": [], "used": [], "score": 0.0}}
    missing_required = []
    search_limit_reached = False
    source_overlap_error = False
    max_reachable_frames = 0
    capacity_upper_bound_frames = 0
    for block_id in sequence_ids:
        row = rows_by_block.get(block_id) or {}
        sequence_row = next((item for item in (director_sequence or {}).get("rows") or []
                             if isinstance(item, dict) and str(item.get("block_id")) == block_id), {})
        required = [str(value) for value in sequence_row.get("required_dialogue_unit_ids") or []]
        mandatory_block = bool(required or sequence_row.get("required"))
        variants = [variant for variant in row.get("variants") or []
                    if isinstance(variant, dict) and variant.get("eligible", True) and
                    (not mandatory_block or set(required).issubset(
                        {str(value) for value in variant.get("required_dialogue_unit_ids") or []}))]
        candidates = []
        for variant_index, variant in sorted(enumerate(variants), key=lambda item: str(item[1].get("variant_id") or "")):
            duration = int(variant.get("duration_frames") or round(float(variant.get("duration") or 0) * float(fps)))
            if context_limit is not None:
                partition = accounting(variant)
                # Unknown or unallocated frames cannot satisfy either category.
                if partition["unknown"] or partition["remainder"]:
                    continue
            intervals = [_compact_interval(interval) for interval in variant.get("source_intervals") or []]
            if any(_source_intervals_overlap(left, right)
                   for index, left in enumerate(intervals)
                   for right in intervals[index + 1:]):
                continue
            if duration > 0:
                conflict_intervals = [interval for index, interval in enumerate(intervals)
                                      if cross_block_conflicts.get(((block_id, variant_index), index))]
                candidates.append((duration, intervals, conflict_intervals, variant))
        repeatable_visuals = bool(candidates) and all(
            str(variant.get("variant_kind") or "") in {"visual_interlude", "visual_block"} and
            not variant.get("required_dialogue_unit_ids") for _duration, _keys, _conflict_keys, variant in candidates)
        block_options = [{"frames": 0, "variants": [], "used": [], "conflict_used": [], "score": 0.0}]
        if repeatable_visuals:
            for duration, keys, conflict_keys, variant in candidates:
                for option in list(block_options):
                    if _interval_sets_overlap(keys, option["used"]):
                        continue
                    used = list(option["used"]) + keys
                    conflict_used = list(option["conflict_used"]) + conflict_keys
                    block_options.append({"frames": option["frames"] + duration,
                                          "context_frames": option.get("context_frames", 0) + context_frames([variant]),
                                          "variants": option["variants"] + [variant],
                                          "used": used,
                                          "conflict_used": conflict_used,
                                          "score": option["score"] + float(variant.get("semantic_score") or 0.0) + duration / target_frames})
            by_frames = {}
            for option in block_options:
                if option["frames"] > target_frames:
                    continue
                key = (option["frames"], option.get("context_frames", 0), _interval_signature(option.get("conflict_used") or []))
                previous = by_frames.get(key)
                if previous is None or option["score"] > previous["score"]:
                    by_frames[key] = option
            block_options = sorted(by_frames.values(), key=lambda item: (-item["score"], item["frames"],
                                                                           [str(x.get("variant_id")) for x in item["variants"]]))
        else:
            block_options = [{"frames": duration, "context_frames": context_frames([variant]), "variants": [variant], "used": keys,
                              "conflict_used": conflict_keys,
                              "score": float(variant.get("semantic_score") or 0.0) + duration / target_frames}
                             for duration, keys, conflict_keys, variant in candidates]
            if not mandatory_block:
                block_options.insert(0, {"frames": 0, "context_frames": 0, "variants": [], "used": [], "conflict_used": [], "score": 0.0})
        if mandatory_block and not block_options:
            missing_required.append(block_id)
        capacity_upper_bound_frames += max((int(option.get("frames") or 0) for option in block_options), default=0)
        next_states = {}
        for state in states.values():
            for option in block_options:
                new_frames = state["frames"] + option["frames"]
                new_context_frames = state.get("context_frames", 0) + option.get("context_frames", 0)
                if (new_frames > target_frames or
                        (context_limit is not None and new_context_frames > context_limit) or
                        _interval_sets_overlap(option.get("conflict_used") or [], state["used"])):
                    continue
                # Non-conflicting intervals cannot overlap a later block by
                # construction.  Keeping only cross-block conflict intervals
                # makes the duration DP exact for the ordinary case while
                # preserving the full interval-overlap guard where it matters.
                used = list(state["used"]) + list(option.get("conflict_used") or [])
                candidate = {"frames": new_frames, "context_frames": new_context_frames,
                             "variants": state["variants"] + option["variants"],
                             "used": used,
                             "score": state["score"] + option["score"]}
                key = (new_frames, new_context_frames, _interval_signature(used))
                previous = next_states.get(key)
                if previous is None or candidate["score"] > previous["score"]:
                    next_states[key] = candidate
        ordered = sorted(next_states.values(), key=lambda item: (-item["score"], item["frames"],
                                                                  [str(x.get("variant_id")) for x in item["variants"]]))
        max_reachable_frames = max(max_reachable_frames, max((state["frames"] for state in ordered), default=0))
        exact = [state for state in ordered if state["frames"] == target_frames]
        states = {(_state["frames"], _state.get("context_frames", 0), _interval_signature(_state["used"])): _state
                  for _state in exact}
        remaining = max(0, max(1, int(beam_width)) - len(states))
        if len(ordered) > len(states) + remaining:
            search_limit_reached = True
        for state in ordered:
            key = (state["frames"], state.get("context_frames", 0), _interval_signature(state["used"]))
            if key in states:
                continue
            if remaining <= 0:
                break
            states[key] = state
            remaining -= 1
    best = next((state for state in states.values() if state["frames"] == target_frames), None)
    if best is None:
        best = max(states.values(), key=lambda item: (item["frames"], item["score"])) if states else None
    if best is None:
        return {"version": "stage6d-semantic-timeline-1", "status": "BLOCKED", "target_frames": target_frames,
                "total_frames": 0, "errors": ["no_verified_block_variant"], "selected_block_ids": [],
                "source_intervals": [], "full_dialogue_text": [], "required_dialogue_unit_ids": [],
                "reachability_status": "INSUFFICIENT_VERIFIED_MATERIAL", "max_reachable_frames": 0,
                "variant_counts": {"before_pruning": 0, "after_pruning": 0},
                "context_limit_frames": context_limit}
    selected_variants = best["variants"]
    intervals, seen = [], set()
    selected_blocks, dialogue_text, required_units, transition_reasons = [], [], [], []
    for variant in selected_variants:
        block_id = str(variant.get("block_id") or "")
        selected_blocks.append(block_id)
        required_units.extend(str(value) for value in variant.get("required_dialogue_unit_ids") or [])
        dialogue_text.extend(str(value) for value in variant.get("full_dialogue_text") or [] if str(value).strip())
        transition_reasons.append(reasons.get(block_id, ""))
        for interval in variant.get("source_intervals") or []:
            key = (str(interval.get("parent_shot_id") or _base_source_id(interval.get("source_id"))),
                   round(float(interval.get("source_in") or 0), 3), round(float(interval.get("source_out") or 0), 3))
            if key in seen:
                continue
            if _interval_sets_overlap(intervals, [interval]):
                source_overlap_error = True
                continue
            seen.add(key)
            item = dict(interval)
            item.update({"semantic_block_id": block_id, "variant_id": variant.get("variant_id"),
                         "transition_reason": transition_reasons[-1],
                         "required_dialogue_unit_ids": [str(value) for value in variant.get("required_dialogue_unit_ids") or []]})
            intervals.append(item)
    errors = ["missing_required_block_variant:" + block_id for block_id in missing_required]
    if source_overlap_error:
        errors.append("source_interval_overlap")
    if best["frames"] != target_frames:
        if capacity_upper_bound_frames < target_frames:
            errors.append("insufficient_verified_material")
        else:
            errors.append("search_limit_reached" if search_limit_reached else "target_frame_count_unreachable")
    if ((director_sequence or {}).get("rows") or (director_sequence or {}).get("transition_reasons")) and any(not value for value in transition_reasons[1:]):
        errors.append("transition_reasoning_missing")
    reachability_status = ("FEASIBLE" if best["frames"] == target_frames and not source_overlap_error else
                           "INSUFFICIENT_VERIFIED_MATERIAL" if missing_required or capacity_upper_bound_frames < target_frames else
                           "SEARCH_LIMIT_REACHED" if search_limit_reached else "INFEASIBLE")
    variant_counts = {"before_pruning": sum(int(row.get("variants_before_pruning") or 0)
                                             for row in block_variants or [] if isinstance(row, dict)),
                      "after_pruning": sum(int(row.get("variants_after_pruning") or len(row.get("variants") or []))
                                            for row in block_variants or [] if isinstance(row, dict))}
    selected_context_frames = int(best.get("context_frames", 0))
    selected_target_frames = int(best["frames"] - selected_context_frames)
    accounting_report = {}
    if context_limit is not None:
        totals = {key: sum(accounting(variant)[key] for variant in selected_variants)
                  for key in ("target", "context", "unknown", "remainder")}
        selected_target_frames = totals["target"]
        if (totals["context"] != selected_context_frames or sum(totals.values()) != best["frames"] or
                totals["unknown"] or totals["remainder"] or totals["context"] > context_limit):
            errors.append("context_accounting_inconsistent")
        accounting_report = {"frame_accounting_method": "interval_cumulative_quantization_v1",
                             "unknown_frames": totals["unknown"], "remainder_frames": totals["remainder"],
                             "unfilled_target_frames": max(0, target_frames - int(best["frames"]))}
    return {"version": "stage6d-semantic-timeline-1", "status": "PASS" if not errors else "BLOCKED",
            "target_frames": target_frames, "fps": fps, "total_frames": int(best["frames"]),
            "target_identity_frames": selected_target_frames,
            "context_frames": selected_context_frames, **accounting_report,
            "context_limit_frames": context_limit,
            "max_reachable_frames": int(max(max_reachable_frames, best["frames"])),
            "total_seconds": round(best["frames"] / float(fps), 3), "selected_block_ids": selected_blocks,
            "selected_variant_ids": [str(row.get("variant_id")) for row in selected_variants],
            "source_intervals": intervals, "required_dialogue_unit_ids": list(dict.fromkeys(required_units)),
            "full_dialogue_text": dialogue_text, "transition_reasons": transition_reasons,
            "errors": errors, "reachability_status": reachability_status,
            "search_limit_reached": bool(search_limit_reached),
            "capacity_upper_bound_frames": int(capacity_upper_bound_frames),
            "variant_counts": variant_counts,
            "method": "bounded deterministic semantic block DP; interval-overlap aware states with source-footprint identity"}


def director_sequence(notes, blocks):
    """Validate and normalize a Director V3 sequence by source-backed block ID."""
    known = {str(block.get("id")): block for block in blocks or []}
    by_event = {str(block.get("source_event_id")): block for block in blocks or []}
    raw = notes.get("sequence") if isinstance(notes, dict) else None
    if not isinstance(raw, list):
        raw = notes.get("director_sequence") if isinstance(notes, dict) else None
    rows, seen = [], set()
    for item in raw or []:
        if isinstance(item, dict):
            block_id = str(item.get("block_id") or item.get("semantic_block_id") or "")
            if not block_id:
                block_id = str(item.get("source_event_id") or item.get("event_id") or "")
            reason = str(item.get("reason") or "")[:300]
            transition_reason = str(item.get("transition_reason") or item.get("transition") or "")[:300]
            phase = str(item.get("phase") or "")[:40]
        else:
            block_id, reason, transition_reason, phase = str(item), "", "", ""
        block_id = str(by_event.get(block_id, {}).get("id") or block_id)
        if block_id not in known or block_id in seen:
            continue
        seen.add(block_id)
        rows.append({"block_id": block_id, "reason": reason, "transition_reason": transition_reason, "phase": phase,
                     "required_dialogue_unit_ids": [str(x) for x in item.get("required_dialogue_unit_ids", [])]
                     if isinstance(item, dict) and isinstance(item.get("required_dialogue_unit_ids"), list) else [],
                     "allowed_visual_interludes": [str(x) for x in item.get("allowed_visual_interludes", [])]
                     if isinstance(item, dict) and isinstance(item.get("allowed_visual_interludes"), list) else []})
    if not rows:
        return {"status": "NOT_AVAILABLE", "block_ids": [], "rows": [], "transition_reasons": [],
                "errors": ["director_sequence_missing"]}
    reasons = [row["transition_reason"] for row in rows]
    errors = []
    if len(rows) > 1:
        errors.extend("transition_reasoning_missing" for reason in reasons if not reason)
    return {"status": "PASS" if not errors else "FAIL", "block_ids": [row["block_id"] for row in rows],
            "rows": rows, "transition_reasons": reasons, "errors": errors}


def _selected_block_ids(plan):
    out = []
    for segment in plan.get("segments") or []:
        block_id = str(segment.get("semantic_block_id") or "")
        if block_id and block_id not in out:
            out.append(block_id)
    return out


def _base_source_id(value):
    return str(value or "").split("::sub-", 1)[0]


def _segment_belongs_to_block(segment, block):
    source_id = _base_source_id(segment.get("source_id"))
    event_id = str(segment.get("event_id") or "")
    block_event_ids = {str(value) for value in (block.get("source_event_ids") or [block.get("source_event_id")]) if value}
    if event_id and event_id not in block_event_ids:
        return False
    intervals = block.get("source_intervals") or []
    for interval in intervals:
        if _base_source_id(interval.get("source_id")) != source_id:
            continue
        try:
            left = float(segment.get("source_in") or 0)
            right = float(segment.get("source_out") or 0)
            i_left = float(interval.get("start") or 0)
            i_right = float(interval.get("end") or 0)
        except (TypeError, ValueError):
            return False
        return left >= i_left - 0.06 and right <= i_right + 0.06 and right > left
    return False


def _union_covers(ranges, start, end, tolerance=0.05):
    covered = float(start)
    for left, right in sorted((float(a), float(b)) for a, b in ranges if float(b) > float(a)):
        if left > covered + tolerance:
            break
        covered = max(covered, right)
    return covered >= float(end) - tolerance


def _word_key(word):
    return (str(word.get("word_id") or ""), str(word.get("w") or "").strip().lower(),
            round(float(word.get("source_s", word.get("s", 0)) or 0), 3),
            round(float(word.get("source_e", word.get("e", 0)) or 0), 3))


def semantic_quality_report(plan):
    """Independently verify source-backed semantic ordering and boundaries."""
    blocks = plan.get("semantic_blocks") or []
    if not blocks:
        return {"status": "NOT_APPLICABLE", "checks": {}, "errors": []}
    known = {str(block.get("id")): block for block in blocks}
    sequence = plan.get("director_sequence") or {}
    selected = _selected_block_ids(plan)
    sequence_ids = [str(x) for x in sequence.get("block_ids") or [] if str(x) in known]
    segment_block_ids = [str(row.get("semantic_block_id") or "") for row in plan.get("segments") or []
                         if str(row.get("semantic_block_id") or "")]
    collapsed_segment_block_ids = []
    for block_id in segment_block_ids:
        if not collapsed_segment_block_ids or collapsed_segment_block_ids[-1] != block_id:
            collapsed_segment_block_ids.append(block_id)
    sequence_subset = [block_id for block_id in sequence_ids if block_id in selected]
    selected_sequence_order = [block_id for block_id in selected if block_id in sequence_ids]
    required_sequence = [str(row.get("block_id")) for row in sequence.get("rows") or []
                         if isinstance(row, dict) and (row.get("required_dialogue_unit_ids") or row.get("required"))]
    actual_rank = [sequence_ids.index(block_id) for block_id in collapsed_segment_block_ids if block_id in sequence_ids]
    block_membership = all(_segment_belongs_to_block(segment, known.get(str(segment.get("semantic_block_id") or ""), {}))
                           for segment in plan.get("segments") or [])
    sequence_rows = sequence.get("rows") or []
    transition_values = [str(value or "") for value in sequence.get("transition_reasons") or []]
    if not transition_values and sequence_rows:
        transition_values = [str(row.get("transition_reason") or "") for row in sequence_rows]
    checks = {
        "semantic_blocks_present": bool(blocks),
        "source_intervals_connected": all(bool(block.get("source_connected")) and isinstance(block.get("source_intervals"), list)
                                           and all(float(row.get("end") or 0) > float(row.get("start") or 0)
                                                   for row in block.get("source_intervals") or []) for block in blocks),
        "director_order_applied": bool(sequence_ids) and selected == sequence_subset and
                                  selected_sequence_order == selected and
                                  collapsed_segment_block_ids == list(dict.fromkeys(collapsed_segment_block_ids)) and
                                  all(left <= right for left, right in zip(actual_rank, actual_rank[1:])) and
                                  all(block_id in selected for block_id in required_sequence),
        "transition_reasoning": len(collapsed_segment_block_ids) <= 1 or
                               len(transition_values) >= len(segment_block_ids) - 1 and
                               all(value.strip() for value in transition_values[:len(collapsed_segment_block_ids) - 1]),
        "no_irrelevant_scenes": bool(segment_block_ids) and block_membership,
        "dialogue_boundary_integrity": True,
        "caption_coverage": True,
    }
    units = {str(unit.get("id")): unit for unit in plan.get("semantic_dialogue_units") or []}
    selected_segments = plan.get("segments") or []
    for block_id in selected:
        block = known[block_id]
        for unit_id in block.get("required_dialogue_unit_ids") or []:
            unit = units.get(str(unit_id))
            if not unit:
                checks["dialogue_boundary_integrity"] = False
                continue
            start, end = float(unit.get("start") or 0), float(unit.get("end") or 0)
            ranges = [(float(row.get("source_in") or 0), float(row.get("source_out") or 0))
                      for row in selected_segments if str(row.get("semantic_block_id") or "") == block_id]
            if not _union_covers(ranges, start, end):
                checks["dialogue_boundary_integrity"] = False
    selected_ranges = [(float(row.get("source_in") or 0), float(row.get("source_out") or 0))
                       for row in selected_segments]
    for unit in units.values():
        if not selected_ranges:
            continue
        start, end = float(unit.get("start") or 0), float(unit.get("end") or 0)
        overlap = any(min(right, end) - max(left, start) > 0.05 for left, right in selected_ranges)
        if overlap and (not unit.get("complete") or not _union_covers(selected_ranges, start, end)):
            checks["dialogue_boundary_integrity"] = False
            break
    timeline = plan.get("retained_dialogue_timeline") or {}
    if timeline and any(block.get("required_dialogue_unit_ids") for block in known.values() if block.get("id") in selected):
        retained = {_word_key(word) for word in timeline.get("words") or []}
        for block_id in selected:
            for unit_id in known[block_id].get("required_dialogue_unit_ids") or []:
                unit = units.get(str(unit_id))
                if unit and any(_word_key(word) not in retained for word in unit.get("words") or []):
                    checks["caption_coverage"] = False
    # A complete unit must be represented by complete source words even when
    # it was not marked required by the Director. Exact timestamp/word keys
    # avoid accepting a coincidental substring from another caption.
    if timeline:
        retained = {_word_key(word) for word in timeline.get("words") or []}
        for unit in units.values():
            if unit.get("complete") and any(_word_key(word) not in retained for word in unit.get("words") or []):
                if any(min(float(row.get("source_out") or 0), float(unit.get("end") or 0)) -
                       max(float(row.get("source_in") or 0), float(unit.get("start") or 0)) > 0.05
                       for row in selected_segments):
                    checks["caption_coverage"] = False
                    break
    errors = [name for name, value in checks.items() if not value]
    return {"status": "PASS" if not errors else "FAIL", "checks": checks, "errors": errors,
            "selected_block_ids": selected, "director_block_ids": sequence_ids,
            "transition_reasons": sequence.get("transition_reasons") or []}


def capacity_audit(*, scenes, blocks, notes=None, strict_vertical=None, plan=None,
                   semantic_timeline=None, requested_duration=0.0, references=None):
    """Produce a mechanical capacity ladder with explicit losses.

    Every stage is a set of source-backed intervals.  The report intentionally
    does not turn AI scores into proof of identity, crop safety or artistic fit.
    """
    notes = notes if isinstance(notes, dict) else {}
    scenes = [row for row in scenes or [] if isinstance(row, dict)]
    blocks = [row for row in blocks or [] if isinstance(row, dict)]
    strict_vertical = strict_vertical if isinstance(strict_vertical, dict) else {}
    confirmed_ids = {str(row.get("id")) for row in scenes
                     if (row.get("target_subject_evidence") or {}).get("status") == "confirmed"}
    confirmed_ids.update(str(value) for value in notes.get("global_candidate_shot_ids") or [])
    strict_ids = {str(value) for value in strict_vertical.get("accepted_shot_ids") or []}
    by_id = {str(row.get("id")): row for row in scenes}
    incomplete = []
    for block in blocks:
        for unit in block.get("dialogue_units") or []:
            if not unit.get("complete"):
                incomplete.append(unit)

    def seconds(rows):
        return round(sum(max(0.0, float(row.get("end") or row.get("source_out") or 0) -
                          float(row.get("start") or row.get("source_in") or 0)) for row in rows), 3)

    def unique_intervals(rows):
        result = {}
        for row in rows or []:
            bounds = _interval_bounds(row)
            if not bounds:
                continue
            parent = str(row.get("parent_shot_id") or _base_source_id(row.get("id") or row.get("source_id")))
            key = (parent, round(bounds[0], 3), round(bounds[1], 3))
            result.setdefault(key, {"parent_shot_id": parent, "source_in": bounds[0], "source_out": bounds[1]})
        return list(result.values())

    def unique_interval_seconds(rows):
        return round(_interval_union_seconds(unique_intervals(rows)), 3)

    global_rows = [by_id[shot_id] for shot_id in sorted(confirmed_ids) if shot_id in by_id]
    crop_rows = []
    for shot_id in strict_ids:
        if "::sub-" in shot_id:
            base, value = shot_id.split("::sub-", 1)
            try:
                left, right = value.split("-", 1)
                crop_rows.append({"id": shot_id, "start": float(left), "end": float(right), "base_id": base})
            except ValueError:
                continue
        elif shot_id in by_id:
            row = by_id[shot_id]
            crop_rows.append({"id": shot_id, "start": row.get("start"), "end": row.get("end")})
    proven_rows, visual_rows = [], []
    for row in crop_rows:
        left, right = float(row.get("start") or 0), float(row.get("end") or 0)
        overlaps_incomplete = any(min(right, float(unit.get("end") or 0)) -
                                  max(left, float(unit.get("start") or 0)) > 0.02 for unit in incomplete)
        if not overlaps_incomplete:
            proven_rows.append(row)
        if row.get("id", "").find("::sub-") >= 0:
            visual_rows.append(row)
    strict_base_ids = {_base_source_id(value) for value in strict_ids}
    global_unrepresented = [row for row in global_rows if str(row.get("id")) not in strict_base_ids]
    rejected_rows = [row for row in strict_vertical.get("rejected") or [] if isinstance(row, dict)]
    rejection_groups = {}
    for row in rejected_rows:
        source_id = _base_source_id(row.get("source_id"))
        source = by_id.get(source_id) or {}
        reason = str(row.get("reason") or "unspecified strict preflight rejection")
        group = rejection_groups.setdefault(reason, {"reason": reason, "count": 0, "seconds": 0.0, "source_ids": []})
        group["count"] += 1
        group["seconds"] += max(0.0, float(source.get("end") or 0) - float(source.get("start") or 0))
        if source_id and source_id not in group["source_ids"]:
            group["source_ids"].append(source_id)
    interval_audit = [row for row in strict_vertical.get("interval_audit") or [] if isinstance(row, dict)]
    interval_status_counts = {"checked_accepted": 0, "reused_cached": 0, "rejected": 0, "not_checked": 0}
    for row in interval_audit:
        status = str(row.get("status") or "not_checked")
        if status not in interval_status_counts:
            status = "not_checked"
        interval_status_counts[status] += 1
    incomplete_details = [{"id": str(unit.get("id")), "text": unit.get("text"),
                           "start": unit.get("start"), "end": unit.get("end"),
                           "boundary_proof": unit.get("boundary_proof"),
                           "source_shot_ids": unit.get("source_shot_ids") or []}
                          for unit in incomplete]
    sequence = notes.get("director_sequence") if isinstance(notes.get("director_sequence"), dict) else {}
    sequence_ids = [str(value) for value in sequence.get("block_ids") or []]
    thematic_blocks = [block for block in blocks if str(block.get("id")) in set(sequence_ids)]
    plan_capacity = None
    plan_capacity_source = "not_measured"
    if isinstance(plan, dict):
        plan_capacity = (plan.get("timeline_diagnostics") or {}).get("estimated_selection_capacity")
        if plan_capacity is None:
            plan_capacity = plan.get("total_duration")
        if plan_capacity is not None:
            plan_capacity_source = "persisted_plan"
    if plan_capacity is None and isinstance(semantic_timeline, dict):
        total_frames = semantic_timeline.get("total_frames")
        solver_fps = float(semantic_timeline.get("fps") or 30.0)
        if total_frames is not None:
            plan_capacity = round(float(total_frames) / solver_fps, 3)
            plan_capacity_source = "current_semantic_solver_run"
    measured_segments = ((plan or {}).get("segments") if isinstance(plan, dict) else None)
    if measured_segments is None and isinstance(semantic_timeline, dict):
        measured_segments = semantic_timeline.get("source_intervals") or []
    stages = [
        {"name": "global_confirmed_source_shots", "count": len(global_rows), "seconds": seconds(global_rows),
         "reason": "YuNet/SFace or reused source-backed target evidence plus Global Discovery IDs"},
        {"name": "strict_vertical_crop_intervals", "count": len(crop_rows), "seconds": seconds(crop_rows),
         "reason": "strict preflight accepted 9:16 target trajectory"},
        {"name": "dialogue_boundary_proven_intervals", "count": len(proven_rows), "seconds": seconds(proven_rows),
         "reason": "no overlap with unproven source speech; complete utterances remain atomic"},
        {"name": "vad_verified_speech_free_visual_intervals", "count": len(visual_rows), "seconds": seconds(visual_rows),
         "reason": "independent source-audio VAD complement; ASR absence alone is not accepted"},
        {"name": "thematic_semantic_blocks", "count": len(thematic_blocks),
         "seconds": round(sum(float(block.get("duration") or 0) for block in thematic_blocks), 3),
         "reason": "Director-ordered source-backed blocks"},
        {"name": "real_montage_capacity", "count": len(measured_segments or []),
         "seconds": round(float(plan_capacity), 3) if plan_capacity is not None else 0.0,
         "reason": "final planner capacity after identity, crop, speech and block constraints"},
    ]
    losses = []
    for previous, current in zip(stages, stages[1:]):
        loss = max(0.0, float(previous["seconds"]) - float(current["seconds"]))
        losses.append({"from": previous["name"], "to": current["name"], "lost_seconds": round(loss, 3),
                       "reason": current["reason"] if loss > 0 else "no measured loss at this boundary"})
    variant_counts = {}
    if isinstance(semantic_timeline, dict):
        variant_counts = semantic_timeline.get("variant_counts") or {}
    if not variant_counts and isinstance(plan, dict):
        variant_rows = plan.get("semantic_block_capacity_variants") or []
        variant_counts = {"before_pruning": sum(int(row.get("variants_before_pruning") or 0)
                                                 for row in variant_rows if isinstance(row, dict)),
                          "after_pruning": sum(int(row.get("variants_after_pruning") or len(row.get("variants") or []))
                                                for row in variant_rows if isinstance(row, dict))}
    verified_unique = unique_intervals(crop_rows)
    max_reachable_frames = int((semantic_timeline or {}).get("max_reachable_frames") or 0) if isinstance(semantic_timeline, dict) else 0
    capacity_upper_bound_frames = int((semantic_timeline or {}).get("capacity_upper_bound_frames") or 0) \
        if isinstance(semantic_timeline, dict) else 0
    reachability_status = str((semantic_timeline or {}).get("reachability_status") or "INSUFFICIENT_VERIFIED_MATERIAL") \
        if isinstance(semantic_timeline, dict) else "INSUFFICIENT_VERIFIED_MATERIAL"
    candidate_provenance = strict_vertical.get("candidate_pool_provenance") or {}
    reconciliation = {
        "unique_parent_shots": len({str(row.get("parent_shot_id") or _base_source_id(row.get("id"))) for row in verified_unique}),
        "unique_source_intervals": len(verified_unique),
        "confirmed_duration_without_double_count_seconds": unique_interval_seconds(crop_rows),
        "variants_before_pruning": int(variant_counts.get("before_pruning") or 0),
        "variants_after_pruning": int(variant_counts.get("after_pruning") or 0),
        "max_reachable_frames": max_reachable_frames,
        "max_reachable_seconds": round(max_reachable_frames / 30.0, 3),
        "capacity_upper_bound_frames": capacity_upper_bound_frames,
        "capacity_upper_bound_seconds": round(capacity_upper_bound_frames / 30.0, 3),
        "target_frames": int(round(float(requested_duration or 0) * 30)),
        "exact_target_reachable": reachability_status == "FEASIBLE",
        "reachability_status": reachability_status,
        "global_candidate_shot_count": int(candidate_provenance.get("global_candidate_count") or
                                             len(notes.get("global_candidate_shot_ids") or [])),
        "reused_cached_record_count": int(interval_status_counts.get("reused_cached") or 0),
        "unit_explanation": "global_candidate_shot_count counts unique parent-shot candidates; reused_cached_record_count counts interval-audit cache records, including derived/sub intervals and repeated audit entries, not distinct shots",
    }
    return {"version": "stage6d-capacity-audit-1", "requested_duration_seconds": round(float(requested_duration or 0), 3),
            "references": list(references or []), "stages": stages, "losses": losses,
            "incomplete_dialogue_unit_ids": [str(unit.get("id")) for unit in incomplete],
            "incomplete_dialogue_units": incomplete_details,
            "strict_vertical_rejections": list(rejection_groups.values()),
            "interval_diagnostics": {
                "global_confirmed_not_in_strict_ids": [str(row.get("id")) for row in global_unrepresented],
                "global_confirmed_not_in_strict_count": len(global_unrepresented),
                "global_confirmed_not_in_strict_seconds": seconds(global_unrepresented),
                "strict_rejected_count": len(rejected_rows),
                "strict_rejected_seconds": round(sum(float(row.get("seconds") or 0) for row in rejection_groups.values()), 3),
                "safe_visual_interval_count": len(visual_rows),
                "safe_visual_interval_seconds": seconds(visual_rows),
            },
            "interval_audit": interval_audit,
            "interval_status_counts": interval_status_counts,
            "reconciliation": reconciliation,
            "final_montage_capacity": {"seconds": round(float(plan_capacity), 3) if plan_capacity is not None else None,
                                        "frames": int((semantic_timeline or {}).get("total_frames") or 0)
                                        if isinstance(semantic_timeline, dict) else None,
                                        "provenance": plan_capacity_source},
            "status": "PASS" if plan_capacity is not None and float(plan_capacity) >= float(requested_duration or 0) - 0.067 else "BLOCKED",
            "method": "source-backed interval ladder; diagnostic only until independent visual/listening/user review"}
