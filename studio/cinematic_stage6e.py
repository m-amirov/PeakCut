"""Opt-in narrative-first candidate retrieval for Stage 6E.

This module only assembles source-backed candidates from the existing local
scene/event index and ASR words.  It does not call an AI service and it does
not replace the Stage 6D timeline solver.  Editorial/thematic relations stay
explicitly unconfirmed until a human or an independently accepted review
proves them.
"""
from __future__ import annotations

import hashlib
import json

from . import cinematic_stage6d


PROVENANCE_VERSION = "stage6e3-narrative-provenance-1"
DIRECTOR_VERSION = "narrative-director-v4-local-1"


def fingerprint(value) -> str:
    """Return a deterministic digest for source-backed editorial evidence."""
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def semantic_provenance(*, source_sha256: str, asr_reference: dict | None,
                        vad_reference: dict | None, scenes: list[dict] | None,
                        events: list[dict] | None) -> dict:
    """Bind semantic artifacts to the exact source evidence used to build them."""
    asr = asr_reference if isinstance(asr_reference, dict) else {}
    vad = vad_reference if isinstance(vad_reference, dict) else {}
    scene_index = {
        "version": str(asr.get("scene_index_version") or "cinematic-scenes-6c"),
        "fingerprint": fingerprint({"scenes": scenes or [], "events": events or []}),
        "scene_count": len(scenes or []),
        "event_count": len(events or []),
    }
    result = {
        "version": PROVENANCE_VERSION,
        "source_sha256": str(source_sha256 or "").lower(),
        "asr": {
            "version": str(asr.get("version") or ""),
            "cache_key": str((asr.get("metadata") or {}).get("cache_key") or asr.get("cache_key") or ""),
            "algorithm_version": str((asr.get("metadata") or {}).get("algorithm_version") or ""),
            "word_count": int(asr.get("word_count") or 0),
            "word_fingerprint": str(asr.get("word_fingerprint") or ""),
        },
        "vad": {
            "status": str(vad.get("status") or "NOT_AVAILABLE"),
            "version": str(vad.get("version") or ""),
            "cache_key": str((vad.get("metadata") or {}).get("cache_key") or vad.get("cache_key") or ""),
            "canonical_index_key": str((vad.get("metadata") or {}).get("canonical_index_key") or ""),
            "map_sha256": str(vad.get("map_sha256") or ""),
        },
        "scene_index": scene_index,
    }
    result["input_fingerprint"] = fingerprint(result)
    return result


def provenance_matches(left: dict | None, right: dict | None) -> bool:
    """Only exact evidence bindings may reuse semantic Director decisions."""
    if not isinstance(left, dict) or not isinstance(right, dict):
        return False
    return str(left.get("input_fingerprint") or "") == str(right.get("input_fingerprint") or "") and bool(
        left.get("input_fingerprint"))


def _overlap(left_start: float, left_end: float, right_start: float, right_end: float) -> bool:
    return min(float(left_end), float(right_end)) - max(float(left_start), float(right_start)) > 0.001


def _scene_event_map(events: list[dict] | None) -> dict[str, dict]:
    result = {}
    for event in events or []:
        if not isinstance(event, dict):
            continue
        for scene_id in event.get("shot_ids") or []:
            result[str(scene_id)] = event
    return result


def _approved_visual_intervals(scene: dict, approved_intervals: list[dict]) -> list[dict]:
    """Return only the exact crop-approved intervals intersecting ``scene``.

    A parent shot is never promoted to a confirmed crop merely because a
    shorter ``::sub-`` interval was checked successfully.
    """
    scene_id = str(scene.get("id") or "")
    try:
        scene_start = float(scene.get("start") or 0)
        scene_end = float(scene.get("end") or scene_start)
    except (TypeError, ValueError):
        return []
    result = []
    for row in approved_intervals:
        row_id = str(row.get("id") or row.get("source_id") or "")
        try:
            left = float(row.get("source_in", row.get("start", 0)) or 0)
            right = float(row.get("source_out", row.get("end", left)) or left)
        except (TypeError, ValueError):
            continue
        base_id = row_id.split("::sub-", 1)[0]
        if base_id != scene_id or not _overlap(left, right, scene_start, scene_end):
            continue
        exact_left = max(scene_start, left)
        exact_right = min(scene_end, right)
        if exact_right <= exact_left:
            continue
        identity = row.get("identity_evidence") or row.get("target_subject_evidence") or {}
        crop = row.get("crop_evidence") or {}
        result.append({
            "source_id": row_id or scene_id,
            "source_in": round(exact_left, 3),
            "source_out": round(exact_right, 3),
            "identity_status": "confirmed" if identity.get("status") == "confirmed" else "not_confirmed",
            "vertical_crop_status": "confirmed" if crop.get("status") in {"confirmed", "PASS", "pass"} else "not_confirmed",
            "identity_evidence": identity,
            "crop_evidence": crop,
            "exact_parent_interval": exact_left <= scene_start + 0.001 and exact_right >= scene_end - 0.001,
        })
    return sorted(result, key=lambda item: (item["source_in"], item["source_out"], item["source_id"]))


def _interval_status(scene: dict, approved_intervals: list[dict]) -> tuple[str, str]:
    evidence = _approved_visual_intervals(scene, approved_intervals)
    identity = scene.get("target_subject_evidence") or {}
    identity_status = "confirmed" if identity.get("status") == "confirmed" else "not_confirmed"
    # Only a full parent interval can confirm the parent shot itself.
    exact = [row for row in evidence if row.get("exact_parent_interval")]
    if exact:
        return exact[0]["identity_status"], exact[0]["vertical_crop_status"]
    return identity_status, "not_confirmed"


def _scene_candidate(scene: dict, event: dict | None, unit: dict, approved_intervals: list[dict],
                     interval: dict | None = None) -> dict:
    start = float((interval or {}).get("source_in", scene.get("start") or 0))
    end = float((interval or {}).get("source_out", scene.get("end") or start))
    unit_start, unit_end = float(unit["start"]), float(unit["end"])
    if interval:
        identity, crop = interval["identity_status"], interval["vertical_crop_status"]
        source_id = str(interval.get("source_id") or scene.get("id") or "")
        crop_evidence = interval.get("crop_evidence") or {}
        identity_evidence = interval.get("identity_evidence") or {}
    else:
        identity, crop = _interval_status(scene, approved_intervals)
        source_id = str(scene.get("id") or "")
        crop_evidence = {}
        identity_evidence = scene.get("target_subject_evidence") or {}
    speech_overlap = _overlap(start, end, unit_start, unit_end)
    event_group = str((event or {}).get("dominant_visual_group") or scene.get("visual_group_id") or "")
    return {
        "source_id": source_id,
        "source_in": round(start, 3), "source_out": round(end, 3),
        "duration_seconds": round(max(0.0, end - start), 3),
        "kind": "speech_source" if speech_overlap else "visual_context",
        "speech_overlap_seconds": round(max(0.0, min(end, unit_end) - max(start, unit_start)), 3),
        "identity_status": identity, "vertical_crop_status": crop,
        "identity_evidence": identity_evidence,
        "strict_vertical_crop_evidence": crop_evidence,
        "event_id": str((event or {}).get("id") or scene.get("event_id") or ""),
        "visual_group": event_group,
        "original_audio_policy": "preserve_original",
        "theme_fit_status": "not_confirmed",
    }


def _unit_event_ids(unit: dict, scene_by_id: dict[str, dict], event_by_scene: dict[str, dict]) -> list[str]:
    return sorted({str(event_by_scene.get(str(scene_id), {}).get("id") or "")
                   for scene_id in unit.get("source_shot_ids") or []
                   if event_by_scene.get(str(scene_id))})


def _event_characters(events: list[dict], event_ids: list[str]) -> list[str]:
    values = []
    for event in events or []:
        if str(event.get("id") or "") not in {str(value) for value in event_ids}:
            continue
        for key in ("characters", "target_characters", "character_names"):
            raw = event.get(key) or []
            raw = raw if isinstance(raw, list) else [raw]
            for value in raw:
                text = str(value or "").strip()
                if text and text not in values:
                    values.append(text)
    return values


def narrative_first_candidates(words: list[dict], scenes: list[dict], events: list[dict], *,
                               approved_intervals: list[dict] | None = None,
                               context_seconds: float = 8.0,
                               max_candidates: int | None = None) -> dict:
    """Find complete utterances from the whole supplied ASR index first.

    Visual context is added only from the utterance's source event or from a
    bounded temporal window with a shared visual group.  This prevents the
    routine from joining arbitrary conversations merely because the character
    is the same.
    """
    scene_rows = [row for row in scenes or [] if isinstance(row, dict)]
    scene_by_id = {str(row.get("id")): row for row in scene_rows if row.get("id")}
    event_by_scene = _scene_event_map(events)
    approved = [row for row in (approved_intervals or []) if isinstance(row, dict)]
    units = [unit for unit in cinematic_stage6d.build_dialogue_units(
        words or [], scene_rows, context_complete=True) if unit.get("complete")]
    candidates = []
    for unit in units:
        unit_event_ids = _unit_event_ids(unit, scene_by_id, event_by_scene)
        unit_events = [event for event in events or [] if str(event.get("id") or "") in unit_event_ids]
        unit_groups = {str(event.get("dominant_visual_group") or "") for event in unit_events}
        unit_groups.discard("")
        left = max(0.0, float(unit["start"]) - max(0.0, float(context_seconds)))
        right = float(unit["end"]) + max(0.0, float(context_seconds))
        visual = []
        for scene in scene_rows:
            scene_start, scene_end = float(scene.get("start") or 0), float(scene.get("end") or 0)
            scene_event = event_by_scene.get(str(scene.get("id")))
            same_event = bool(scene_event and str(scene_event.get("id")) in unit_event_ids)
            shared_group = bool(scene_event and str(scene_event.get("dominant_visual_group") or "") in unit_groups)
            in_context = scene_end > left and scene_start < right
            if same_event or (in_context and shared_group):
                interval_evidence = _approved_visual_intervals(scene, approved)
                if interval_evidence:
                    visual.extend(_scene_candidate(scene, scene_event, unit, approved, interval)
                                  for interval in interval_evidence)
                else:
                    visual.append(_scene_candidate(scene, scene_event, unit, approved))
        visual.sort(key=lambda row: (row["source_in"], row["source_out"], row["source_id"]))
        semantic_function = "dialogue" if str(unit.get("text") or "").strip() else "visual_context"
        for event in unit_events:
            semantic_function = str(event.get("action_or_emotion") or event.get("semantic_function") or
                                    event.get("focus_mode") or semantic_function).strip()[:240]
            if semantic_function:
                break
        candidates.append({
            "candidate_id": f"narrative-{len(candidates) + 1:04d}",
            "dialogue_unit_id": str(unit.get("id") or ""),
            "source_timestamps": {"start": float(unit["start"]), "end": float(unit["end"])},
            "real_duration_seconds": round(max(0.0, float(unit["end"]) - float(unit["start"])), 3),
            "complete_utterance": True,
            "boundary_proof": str(unit.get("boundary_proof") or ""),
            "dialogue_boundary_evidence": {
                "status": "PASS" if unit.get("complete") else "BLOCKED",
                "proof": str(unit.get("boundary_proof") or "unproven_context_boundary"),
                "source_start": float(unit["start"]), "source_end": float(unit["end"]),
                "context_before": str(unit.get("context_before") or ""),
                "context_after": str(unit.get("context_after") or ""),
            },
            "text": str(unit.get("text") or ""),
            "context_before": str(unit.get("context_before") or ""),
            "context_after": str(unit.get("context_after") or ""),
            "source_shot_ids": [str(value) for value in unit.get("source_shot_ids") or []],
            "event_ids": unit_event_ids,
            "characters": _event_characters(unit_events, unit_event_ids),
            "semantic_function": semantic_function,
            "visual_candidates": visual,
            "visual_intervals": [{"source_id": row["source_id"], "start": row["source_in"],
                                  "end": row["source_out"], "duration_seconds": row["duration_seconds"],
                                  "identity_status": row["identity_status"],
                                  "vertical_crop_status": row["vertical_crop_status"]}
                                 for row in visual],
            "strict_vertical_crop_evidence": {
                "status": "confirmed" if any(row.get("vertical_crop_status") == "confirmed" for row in visual)
                else "not_confirmed",
                "intervals": [{"source_id": row["source_id"], "source_in": row["source_in"],
                               "source_out": row["source_out"], "status": row["vertical_crop_status"]}
                              for row in visual],
                "exact_interval_only": True,
            },
            "adaptive_context": {"requested_seconds": float(context_seconds), "start": round(left, 3),
                                  "end": round(right, 3), "source": "local_asr_and_saved_scene_index"},
            "relation_status": "source_backed_temporal_or_visual",
            "theme_fit_status": "not_confirmed",
            "director_approval": "NOT_PROVIDED",
            "audio_policy": "preserve_original",
        })
    if max_candidates is not None:
        candidates = candidates[:max(0, int(max_candidates))]

    sequences = []
    for candidate in candidates:
        if not sequences:
            sequences.append([candidate])
            continue
        previous = sequences[-1][-1]
        gap = float(candidate["source_timestamps"]["start"]) - float(previous["source_timestamps"]["end"])
        shared_event = bool(set(previous["event_ids"]) & set(candidate["event_ids"]))
        shared_group = bool({row.get("visual_group") for row in previous["visual_candidates"]} &
                            {row.get("visual_group") for row in candidate["visual_candidates"]} - {""})
        if gap <= 1.5 and (shared_event or shared_group):
            sequences[-1].append(candidate)
        else:
            sequences.append([candidate])
    return {
        "status": "available" if candidates else "NOT_AVAILABLE",
        "method": "narrative_first_local_asr_saved_index",
        "candidate_count": len(candidates),
        "complete_utterance_count": len(candidates),
        "context_seconds": float(context_seconds),
        "candidates": candidates,
        "possible_sequences": [
            {"candidate_ids": [row["candidate_id"] for row in sequence],
             "dialogue_unit_ids": [row["dialogue_unit_id"] for row in sequence],
             "relation_status": "source_backed_temporal_or_visual",
             "theme_fit_status": "not_confirmed",
             "director_approval": "NOT_PROVIDED"}
            for sequence in sequences if sequence
        ],
    }


def narrative_director_v4(candidates: list[dict], blocks: list[dict], *,
                          target_character: str = "", target_duration: float = 30.0,
                          approved_intervals: list[dict] | None = None) -> dict:
    """Build a bounded source-backed Director V4 decision without an AI call.

    The local director uses only complete utterances and exact crop/identity
    evidence already present in the candidate pool. It chooses the theme first,
    then orders connected source events; it never invents dialogue or approves
    an interval that the evidence did not check.
    """
    candidates = [row for row in candidates or [] if isinstance(row, dict) and row.get("complete_utterance")]
    blocks = [row for row in blocks or [] if isinstance(row, dict) and row.get("id")]
    block_by_event = {}
    for block in blocks:
        for event_id in block.get("source_event_ids") or [block.get("source_event_id")]:
            if event_id:
                block_by_event[str(event_id)] = block
    proven = None if approved_intervals is None else [
        row for row in approved_intervals
        if isinstance(row, dict) and row.get("identity_status") == "confirmed"
        and row.get("vertical_crop_status") == "confirmed"]

    def base_id(value):
        return str(value or "").split("::sub-", 1)[0]

    def covers(left, right, ranges):
        cursor = float(left)
        for start, end in sorted(ranges):
            if end <= cursor:
                continue
            if start > cursor + 0.02:
                return False
            cursor = max(cursor, end)
            if cursor >= float(right) - 0.02:
                return True
        return cursor >= float(right) - 0.02

    def block_dialogue_is_proven(block):
        if proven is None:
            return True
        for unit in block.get("dialogue_units") or []:
            if not unit.get("complete"):
                continue
            source_ids = {base_id(value) for value in (unit.get("source_shot_ids") or [])}
            ranges = []
            for row in proven:
                if base_id(row.get("source_id")) not in source_ids:
                    continue
                try:
                    start, end = float(row.get("source_in")), float(row.get("source_out"))
                    unit_start, unit_end = float(unit.get("start")), float(unit.get("end"))
                except (TypeError, ValueError):
                    continue
                if end > unit_start and start < unit_end:
                    ranges.append((max(start, unit_start), min(end, unit_end)))
            if not covers(unit.get("start"), unit.get("end"), ranges):
                return False
        return True
    scored = []
    seen_blocks = set()
    for candidate in candidates:
        visual = candidate.get("visual_candidates") or []
        confirmed_visual = [row for row in visual if row.get("identity_status") == "confirmed" and
                            row.get("vertical_crop_status") == "confirmed"]
        if not confirmed_visual:
            continue
        for event_id in candidate.get("event_ids") or []:
            block = block_by_event.get(str(event_id))
            if not block or str(block.get("id")) in seen_blocks:
                continue
            if not block_dialogue_is_proven(block):
                continue
            seen_blocks.add(str(block.get("id")))
            scored.append((float(candidate.get("source_timestamps", {}).get("start") or 0), block,
                           candidate, confirmed_visual))
    scored.sort(key=lambda row: (row[0], str(row[1].get("id"))))
    if not scored:
        return {
            "status": "BLOCKED", "director_version": DIRECTOR_VERSION,
            "theme_status": "NOT_AVAILABLE", "theme": "", "concept": "",
            "sequence": {"status": "NOT_AVAILABLE", "block_ids": [], "rows": [],
                         "transition_reasons": [], "errors": ["no_complete_candidate_with_exact_crop_evidence"]},
            "candidate_ids": [], "paid_ai_calls": 0,
        }
    character = str(target_character or "the central character").strip() or "the central character"
    theme = f"{character}: choices become action and consequence"
    phases = ("opening_hook", "build_up", "climax", "resolution")
    rows = []
    for index, (_start, block, candidate, _visual) in enumerate(scored):
        phase = phases[min(len(phases) - 1, int(index * len(phases) / max(1, len(scored))))]
        units = [unit for unit in block.get("dialogue_units") or [] if unit.get("complete")]
        previous = rows[-1] if rows else None
        function = str(candidate.get("semantic_function") or block.get("action_or_emotion") or "visual continuity")
        transition = (f"Continue the source-backed character arc from {previous['phase']} into {function}."
                      if previous else "Open on the first source-backed character situation before the arc develops.")
        rows.append({"block_id": str(block["id"]), "phase": phase,
                     "reason": f"Source-backed {function} with exact identity/crop evidence.",
                     "transition_reason": transition,
                     "required_dialogue_unit_ids": [str(unit.get("id")) for unit in units],
                     "allowed_visual_interludes": [str(block["id"])]})
    block_ids = [row["block_id"] for row in rows]
    return {
        "status": "available", "director_version": DIRECTOR_VERSION,
        "theme_status": "source_backed_local_inference", "theme": theme,
        "concept": f"A coherent {character} arc built from source-backed choices, action and consequence.",
        "emotional_direction": "observation to decision to consequence",
        "opening_hook": "Establish the character in a source-backed situation.",
        "build_up": "Follow connected actions and complete utterances.",
        "climax": "Use the strongest source-backed change in action or emotion.",
        "resolution": "End at a source-backed consequence or visual completion.",
        "sequence": {"status": "PASS", "block_ids": block_ids, "rows": rows,
                     "transition_reasons": [row["transition_reason"] for row in rows], "errors": []},
        "director_sequence": {"status": "PASS", "block_ids": block_ids, "rows": rows,
                              "transition_reasons": [row["transition_reason"] for row in rows], "errors": []},
        "candidate_ids": [str(candidate.get("candidate_id")) for _start, _block, candidate, _visual in scored],
        "target_duration": float(target_duration), "paid_ai_calls": 0,
        "artistic_acceptance": "NOT_CONFIRMED",
    }


def speech_activity_candidate_pool(words: list[dict], scenes: list[dict], events: list[dict],
                                   activity_map: dict, *, approved_intervals: list[dict] | None = None,
                                   context_seconds: float = 8.0) -> dict:
    """Classify the narrative pool after an independent source VAD pass.

    This is an audit/reporting layer only. It does not choose a Director
    sequence and it does not change the Stage 6D semantic solver contract.
    """
    base = narrative_first_candidates(words, scenes, events,
                                      approved_intervals=approved_intervals,
                                      context_seconds=context_seconds)
    rows = [row for row in (activity_map or {}).get("intervals") or [] if isinstance(row, dict)]

    def overlaps(row, left, right):
        return _overlap(float(row.get("start") or 0), float(row.get("end") or 0), left, right)

    completed, conflicting, unconfirmed = [], [], []
    for candidate in base.get("candidates") or []:
        left = float((candidate.get("source_timestamps") or {}).get("start") or 0)
        right = float((candidate.get("source_timestamps") or {}).get("end") or left)
        evidence = [row for row in rows if overlaps(row, left, right)]
        conflicts_here = [row for row in evidence if row.get("conflicts")]
        unresolved = [row for row in evidence if row.get("state") in {"uncertain", "not_checked"}]
        item = {**candidate, "speech_activity": {
            "states": sorted({str(row.get("state")) for row in evidence}),
            "conflict_count": sum(len(row.get("conflicts") or []) for row in evidence),
            "interval_count": len(evidence),
            "audio_policy": "preserve_original",
        }}
        if conflicts_here:
            conflicting.append(item)
        elif unresolved or not evidence:
            unconfirmed.append(item)
        elif any(row.get("state") == "speech_active" for row in evidence):
            completed.append(item)
        else:
            unconfirmed.append(item)

    visual = []
    visual_candidates = []
    scene_rows = [row for row in scenes or [] if isinstance(row, dict)]
    approved = approved_intervals or []
    event_by_scene = _scene_event_map(events)
    for ordinal, row in enumerate(rows):
        if row.get("state") not in {"non_speech_audio", "silence"}:
            continue
        left, right = float(row.get("start") or 0), float(row.get("end") or 0)
        if right <= left:
            continue
        matching = [scene for scene in scene_rows if overlaps(scene, left, right)]
        interval_visual_candidates = []
        for scene in matching:
            scene_id = str(scene.get("id") or "")
            scene_start = max(left, float(scene.get("start") or 0))
            scene_end = min(right, float(scene.get("end") or scene_start))
            evidence = _approved_visual_intervals(scene, approved)
            exact = []
            for item in evidence:
                item_start = max(scene_start, float(item.get("source_in") or 0))
                item_end = min(scene_end, float(item.get("source_out") or item_start))
                if item_end <= item_start:
                    continue
                exact.append({**item, "source_in": round(item_start, 3), "source_out": round(item_end, 3),
                              "duration_seconds": round(item_end - item_start, 3),
                              "kind": "visual_without_detected_speech", "speech_overlap_seconds": 0.0,
                              "event_id": str((event_by_scene.get(scene_id) or {}).get("id") or ""),
                              "visual_group": str((event_by_scene.get(scene_id) or {}).get("dominant_visual_group") or
                                                   scene.get("visual_group_id") or ""),
                              "strict_vertical_crop_evidence": item.get("crop_evidence") or {},
                              "original_audio_policy": "preserve_original", "theme_fit_status": "not_confirmed"})
            if exact:
                interval_visual_candidates.extend(exact)
            else:
                identity, crop = _interval_status(scene, approved)
                interval_visual_candidates.append({"source_id": scene_id,
                                                   "source_in": round(scene_start, 3),
                                                   "source_out": round(scene_end, 3),
                                                   "duration_seconds": round(max(0.0, scene_end - scene_start), 3),
                                                   "kind": "visual_without_detected_speech",
                                                   "speech_overlap_seconds": 0.0,
                                                   "identity_status": identity,
                                                   "vertical_crop_status": crop,
                                                   "identity_evidence": scene.get("target_subject_evidence") or {},
                                                   "strict_vertical_crop_evidence": {},
                                                   "event_id": str((event_by_scene.get(scene_id) or {}).get("id") or ""),
                                                   "visual_group": str((event_by_scene.get(scene_id) or {}).get("dominant_visual_group") or
                                                                        scene.get("visual_group_id") or ""),
                                                   "original_audio_policy": "preserve_original",
                                                   "theme_fit_status": "not_confirmed"})
        visual.append({
            "source_start": round(left, 3), "source_end": round(right, 3),
            "state": row.get("state"), "reason": row.get("reason"),
            "visual_candidates": interval_visual_candidates,
            "boundary_confidence": row.get("boundary_confidence") or {},
            "original_audio_policy": "preserve_original",
        })
        if interval_visual_candidates:
            event_ids = sorted({str(item.get("event_id")) for item in interval_visual_candidates if item.get("event_id")})
            shot_ids = list(dict.fromkeys(str(item.get("source_id") or "") for item in interval_visual_candidates
                                         if item.get("source_id")))
            event_rows = [event for event in events or [] if str(event.get("id") or "") in set(event_ids)]
            semantic_function = next((str(event.get("action_or_emotion") or event.get("semantic_function") or
                                             event.get("focus_mode") or "").strip()[:240]
                                      for event in event_rows if str(event.get("action_or_emotion") or
                                                                       event.get("semantic_function") or
                                                                       event.get("focus_mode") or "").strip()),
                                     "visual continuity")
            visual_candidates.append({
                "candidate_id": f"visual-interval-{ordinal + 1:05d}",
                "candidate_kind": "visual_interval_without_detected_speech",
                "dialogue_unit_id": "",
                "source_timestamps": {"start": round(left, 3), "end": round(right, 3)},
                "real_duration_seconds": round(right - left, 3),
                "complete_utterance": False,
                "boundary_proof": "neural_vad_interval_without_detected_speech",
                "dialogue_boundary_evidence": {"status": "NOT_APPLICABLE", "speech_state": row.get("state"),
                                                 "source_start": round(left, 3), "source_end": round(right, 3)},
                "text": "",
                "context_before": "", "context_after": "",
                "source_shot_ids": shot_ids, "event_ids": event_ids,
                "characters": _event_characters(events, event_ids),
                "semantic_function": semantic_function,
                "visual_candidates": interval_visual_candidates,
                "visual_intervals": [{"source_id": item.get("source_id"), "start": item.get("source_in"),
                                      "end": item.get("source_out"), "duration_seconds": item.get("duration_seconds"),
                                      "identity_status": item.get("identity_status"),
                                      "vertical_crop_status": item.get("vertical_crop_status")}
                                     for item in interval_visual_candidates],
                "strict_vertical_crop_evidence": {
                    "status": "confirmed" if any(item.get("vertical_crop_status") == "confirmed"
                                                  for item in interval_visual_candidates) else "not_confirmed",
                    "intervals": [{"source_id": item.get("source_id"), "source_in": item.get("source_in"),
                                   "source_out": item.get("source_out"), "status": item.get("vertical_crop_status")}
                                  for item in interval_visual_candidates],
                    "exact_interval_only": True,
                },
                "speech_activity": {"state": row.get("state"), "reason": row.get("reason"),
                                    "boundary_confidence": row.get("boundary_confidence") or {},
                                    "audio_policy": "preserve_original"},
                "adaptive_context": {"requested_seconds": 0.0, "start": round(left, 3), "end": round(right, 3),
                                      "source": "neural_speech_activity_map"},
                "relation_status": "source_backed_visual_interval_without_detected_speech",
                "theme_fit_status": "not_confirmed", "director_approval": "NOT_PROVIDED",
                "audio_policy": "preserve_original",
            })

    all_candidates = list(base.get("candidates") or []) + visual_candidates
    return {
        **base,
        "candidates": all_candidates,
        "candidate_count": len(all_candidates),
        "complete_utterance_count": len(base.get("candidates") or []),
        "visual_interval_candidate_count": len(visual_candidates),
        "method": "narrative_first_local_asr_plus_silero_vad_activity_map",
        "candidate_pool": {
            "completed_speech_candidates": completed,
            "visual_intervals_without_detected_speech": visual,
            "conflicting_intervals": [row for row in rows if row.get("conflicts")],
            "unconfirmed_intervals": [row for row in rows if row.get("state") in {"uncertain", "not_checked"}],
            "counts": {
                "completed_speech_candidates": len(completed),
                "visual_intervals_without_detected_speech": len(visual),
                "conflicting_intervals": sum(1 for row in rows if row.get("conflicts")),
                "unconfirmed_intervals": sum(1 for row in rows if row.get("state") in {"uncertain", "not_checked"}),
            },
        },
    }
