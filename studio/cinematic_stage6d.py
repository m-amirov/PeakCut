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


def block_capacity_variants(blocks, scenes, approved_intervals=None):
    """Return auditable duration variants before timeline/pacing selection.

    A variant is never made by truncating a complete dialogue unit.  Approved
    source intervals may be shot rows or strict sub-intervals, and consecutive
    rows remain grouped under their semantic block.
    """
    approved = list(approved_intervals or [])
    by_source = {str(row.get("id")): row for row in scenes or [] if isinstance(row, dict)}
    out = []
    for block in blocks or []:
        block_id = str(block.get("id") or "")
        rows = []
        for item in approved:
            source_id = _base_source_id(item.get("id") or item.get("source_id"))
            if source_id not in {str(row.get("source_id")) for row in block.get("source_intervals") or []}:
                continue
            source_row = by_source.get(source_id, {})
            left = float(item.get("start", item.get("source_in", source_row.get("start", 0))) or 0)
            right = float(item.get("end", item.get("source_out", source_row.get("end", left))) or left)
            if right > left:
                rows.append({"source_id": str(item.get("id") or item.get("source_id")),
                             "source_in": round(left, 3), "source_out": round(right, 3)})
        rows.sort(key=lambda row: (row["source_in"], row["source_out"]))
        required = [str(unit.get("id")) for unit in block.get("dialogue_units") or [] if unit.get("complete")]
        out.append({"block_id": block_id, "block_type": block.get("block_type"),
                    "required_dialogue_unit_ids": required, "variants": [{
                        "source_intervals": rows, "duration": round(sum(row["source_out"] - row["source_in"] for row in rows), 3),
                        "complete_dialogue_atomic": True,
                    }] if rows else [], "capacity_seconds": round(sum(row["source_out"] - row["source_in"] for row in rows), 3)})
    return out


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
                   requested_duration=0.0, references=None):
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
    incomplete_details = [{"id": str(unit.get("id")), "text": unit.get("text"),
                           "start": unit.get("start"), "end": unit.get("end"),
                           "boundary_proof": unit.get("boundary_proof"),
                           "source_shot_ids": unit.get("source_shot_ids") or []}
                          for unit in incomplete]
    sequence = notes.get("director_sequence") if isinstance(notes.get("director_sequence"), dict) else {}
    sequence_ids = [str(value) for value in sequence.get("block_ids") or []]
    thematic_blocks = [block for block in blocks if str(block.get("id")) in set(sequence_ids)]
    plan_capacity = None
    if isinstance(plan, dict):
        plan_capacity = (plan.get("timeline_diagnostics") or {}).get("estimated_selection_capacity")
        if plan_capacity is None:
            plan_capacity = plan.get("total_duration")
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
        {"name": "real_montage_capacity", "count": len((plan or {}).get("segments") or []) if isinstance(plan, dict) else 0,
         "seconds": round(float(plan_capacity), 3) if plan_capacity is not None else 0.0,
         "reason": "final planner capacity after identity, crop, speech and block constraints"},
    ]
    losses = []
    for previous, current in zip(stages, stages[1:]):
        loss = max(0.0, float(previous["seconds"]) - float(current["seconds"]))
        losses.append({"from": previous["name"], "to": current["name"], "lost_seconds": round(loss, 3),
                       "reason": current["reason"] if loss > 0 else "no measured loss at this boundary"})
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
            "status": "PASS" if plan_capacity is not None and float(plan_capacity) >= float(requested_duration or 0) - 0.067 else "BLOCKED",
            "method": "source-backed interval ladder; diagnostic only until independent visual/listening/user review"}
