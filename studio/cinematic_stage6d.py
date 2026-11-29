"""Pure semantic-edit contracts for Stage 6D.

The module deliberately has no model, FFmpeg, or filesystem calls.  It turns
word timestamps and the existing scene/event index into auditable editorial
units, then validates the Director's ordered sequence independently of the
Director's own scores.
"""
from __future__ import annotations

import math
import re


SEMANTIC_VERSION = "cinematic-semantic-4"
_PUNCTUATION = ".?!。！？…"
_WORD_RE = re.compile(r"\S+")


def _normalise_words(rows):
    out = []
    for row in rows or []:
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
                    "source_segment": row.get("source_segment"),
                    "source_s": row.get("source_s", start), "source_e": row.get("source_e", end)})
    return sorted(out, key=lambda row: (row["s"], row["e"]))


def _ends_sentence(text):
    return str(text or "").rstrip().endswith(tuple(_PUNCTUATION))


def build_dialogue_units(words, scenes=None, gap=0.55, punctuation_pause=0.18,
                         max_words=24, max_duration=8.0):
    """Build complete utterance candidates without trusting punctuation alone.

    A punctuation mark is only a candidate boundary.  A pause, or the end of
    the supplied ASR context together with a non-empty utterance, supplies the
    boundary proof.  This keeps a phrase intact when it crosses sequential
    source shots.
    """
    normalized = _normalise_words(words)
    if not normalized:
        return []
    groups, current = [], []
    for word in normalized:
        if current:
            previous = current[-1]
            pause = float(word["s"]) - float(previous["e"])
            split = (pause > float(gap) or
                     (_ends_sentence(previous["w"]) and pause >= float(punctuation_pause)) or
                     len(current) >= int(max_words) or
                     float(word["e"]) - float(current[0]["s"]) > float(max_duration))
            if split:
                groups.append(current)
                current = []
        current.append(word)
    if current:
        groups.append(current)

    units = []
    for index, group in enumerate(groups, 1):
        before = normalized[max(0, normalized.index(group[0]) - 3):normalized.index(group[0])]
        after_start = normalized.index(group[-1]) + 1
        after = normalized[after_start:after_start + 3]
        next_pause = (float(after[0]["s"]) - float(group[-1]["e"])) if after else None
        punctuated = _ends_sentence(group[-1]["w"])
        if next_pause is not None and next_pause > float(gap):
            proof = "pause_after"
        elif punctuated and next_pause is not None and next_pause >= float(punctuation_pause):
            proof = "punctuation_plus_pause"
        elif after and not punctuated:
            proof = "contextual_pause"
        elif not after and punctuated and len(group) >= 1:
            proof = "terminal_punctuation_with_context_end"
        else:
            proof = "unproven_context_boundary"
        start, end = float(group[0]["s"]), float(group[-1]["e"])
        unit = {"id": f"dialogue-{index:04d}", "start": round(start, 3), "end": round(end, 3),
                "text": " ".join(row["w"] for row in group).strip(),
                "words": [dict(row) for row in group], "complete": proof != "unproven_context_boundary",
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
                       "source_connected": True})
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


def semantic_quality_report(plan):
    """Independently verify source-backed semantic ordering and boundaries."""
    blocks = plan.get("semantic_blocks") or []
    if not blocks:
        return {"status": "NOT_APPLICABLE", "checks": {}, "errors": []}
    known = {str(block.get("id")): block for block in blocks}
    sequence = plan.get("director_sequence") or {}
    selected = _selected_block_ids(plan)
    sequence_ids = [str(x) for x in sequence.get("block_ids") or [] if str(x) in known]
    sequence_subset = [block_id for block_id in sequence_ids if block_id in selected]
    checks = {
        "semantic_blocks_present": bool(blocks),
        "source_intervals_connected": all(bool(block.get("source_connected")) and isinstance(block.get("source_intervals"), list)
                                           for block in blocks),
        "director_order_applied": bool(sequence_ids) and selected == sequence_subset,
        "transition_reasoning": len(selected) <= 1 or all(str(reason).strip() for reason in
                                                          (sequence.get("transition_reasons") or [])[:max(0, len(sequence_ids) - 1)]),
        "no_irrelevant_scenes": bool(selected) and all(block_id in known for block_id in selected),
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
            ranges = sorted((float(row.get("source_in") or 0), float(row.get("source_out") or 0))
                            for row in selected_segments if str(row.get("semantic_block_id") or "") == block_id)
            covered = start
            for left, right in ranges:
                if left <= covered + 0.05:
                    covered = max(covered, right)
            if covered < end - 0.05:
                checks["dialogue_boundary_integrity"] = False
    # Incidental speech is still part of the selected source audio.  A shot
    # must not enter the final timeline merely because its incomplete words
    # were not attached to a Director-required unit.
    selected_ranges = [(float(row.get("source_in") or 0), float(row.get("source_out") or 0))
                       for row in selected_segments]
    for unit in units.values():
        if unit.get("complete") or not selected_ranges:
            continue
        start, end = float(unit.get("start") or 0), float(unit.get("end") or 0)
        if any(min(right, end) - max(left, start) > 0.05 for left, right in selected_ranges):
            checks["dialogue_boundary_integrity"] = False
            break
    timeline = plan.get("retained_dialogue_timeline") or {}
    if timeline and any(block.get("required_dialogue_unit_ids") for block in known.values() if block.get("id") in selected):
        retained_text = " ".join(str(row.get("w") or "") for row in timeline.get("words") or [])
        for block_id in selected:
            for unit_id in known[block_id].get("required_dialogue_unit_ids") or []:
                unit = units.get(str(unit_id))
                if unit and any(word.get("w") and str(word["w"]) not in retained_text for word in unit.get("words") or []):
                    checks["caption_coverage"] = False
    errors = [name for name, value in checks.items() if not value]
    return {"status": "PASS" if not errors else "FAIL", "checks": checks, "errors": errors,
            "selected_block_ids": selected, "director_block_ids": sequence_ids,
            "transition_reasons": sequence.get("transition_reasons") or []}
