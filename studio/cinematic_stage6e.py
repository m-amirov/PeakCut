"""Opt-in narrative-first candidate retrieval for Stage 6E.

This module only assembles source-backed candidates from the existing local
scene/event index and ASR words.  It does not call an AI service and it does
not replace the Stage 6D timeline solver.  Editorial/thematic relations stay
explicitly unconfirmed until a human or an independently accepted review
proves them.
"""
from __future__ import annotations

from . import cinematic_stage6d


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


def _interval_status(scene: dict, approved_intervals: list[dict]) -> tuple[str, str]:
    scene_id = str(scene.get("id") or "")
    for row in approved_intervals:
        row_id = str(row.get("id") or row.get("source_id") or "")
        try:
            left = float(row.get("source_in", row.get("start", 0)) or 0)
            right = float(row.get("source_out", row.get("end", left)) or left)
            start = float(scene.get("start") or 0)
            end = float(scene.get("end") or start)
        except (TypeError, ValueError):
            continue
        if row_id == scene_id or _overlap(left, right, start, end):
            identity = row.get("identity_evidence") or row.get("target_subject_evidence") or {}
            crop = row.get("crop_evidence") or {}
            return ("confirmed" if identity.get("status") == "confirmed" else "not_confirmed",
                    "confirmed" if crop.get("status") in {"confirmed", "PASS", "pass"} else "not_confirmed")
    identity = scene.get("target_subject_evidence") or {}
    return ("confirmed" if identity.get("status") == "confirmed" else "not_confirmed", "not_confirmed")


def _scene_candidate(scene: dict, event: dict | None, unit: dict, approved_intervals: list[dict]) -> dict:
    start = float(scene.get("start") or 0)
    end = float(scene.get("end") or start)
    unit_start, unit_end = float(unit["start"]), float(unit["end"])
    identity, crop = _interval_status(scene, approved_intervals)
    speech_overlap = _overlap(start, end, unit_start, unit_end)
    event_group = str((event or {}).get("dominant_visual_group") or scene.get("visual_group_id") or "")
    return {
        "source_id": str(scene.get("id") or ""),
        "source_in": round(start, 3), "source_out": round(end, 3),
        "kind": "speech_source" if speech_overlap else "visual_context",
        "speech_overlap_seconds": round(max(0.0, min(end, unit_end) - max(start, unit_start)), 3),
        "identity_status": identity, "vertical_crop_status": crop,
        "event_id": str((event or {}).get("id") or scene.get("event_id") or ""),
        "visual_group": event_group,
        "original_audio_policy": "preserve_original",
        "theme_fit_status": "not_confirmed",
    }


def _unit_event_ids(unit: dict, scene_by_id: dict[str, dict], event_by_scene: dict[str, dict]) -> list[str]:
    return sorted({str(event_by_scene.get(str(scene_id), {}).get("id") or "")
                   for scene_id in unit.get("source_shot_ids") or []
                   if event_by_scene.get(str(scene_id))})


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
                visual.append(_scene_candidate(scene, scene_event, unit, approved))
        visual.sort(key=lambda row: (row["source_in"], row["source_out"], row["source_id"]))
        candidates.append({
            "candidate_id": f"narrative-{len(candidates) + 1:04d}",
            "dialogue_unit_id": str(unit.get("id") or ""),
            "source_timestamps": {"start": float(unit["start"]), "end": float(unit["end"])},
            "complete_utterance": True,
            "boundary_proof": str(unit.get("boundary_proof") or ""),
            "text": str(unit.get("text") or ""),
            "context_before": str(unit.get("context_before") or ""),
            "context_after": str(unit.get("context_after") or ""),
            "source_shot_ids": [str(value) for value in unit.get("source_shot_ids") or []],
            "event_ids": unit_event_ids,
            "visual_candidates": visual,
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
    scene_rows = [row for row in scenes or [] if isinstance(row, dict)]
    approved = approved_intervals or []
    for row in rows:
        if row.get("state") not in {"non_speech_audio", "silence"}:
            continue
        left, right = float(row.get("start") or 0), float(row.get("end") or 0)
        if right <= left:
            continue
        matching = [scene for scene in scene_rows if overlaps(scene, left, right)]
        visual_candidates = []
        for scene in matching:
            identity, crop = _interval_status(scene, approved)
            visual_candidates.append({"source_id": str(scene.get("id") or ""),
                                      "identity_status": identity, "vertical_crop_status": crop})
        visual.append({
            "source_start": round(left, 3), "source_end": round(right, 3),
            "state": row.get("state"), "reason": row.get("reason"),
            "visual_candidates": visual_candidates,
            "boundary_confidence": row.get("boundary_confidence") or {},
            "original_audio_policy": "preserve_original",
        })

    return {
        **base,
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
