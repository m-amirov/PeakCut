"""Small, deterministic contracts used by the Stage 6C cinematic director.

The module intentionally contains no FFmpeg, model, or network calls.  Keeping
these decisions pure makes the director, mixer, captions, and regression tests
share one interpretation of the same retained dialogue and subject tracks.
"""
from __future__ import annotations

import math
import re


_PUNCTUATION = ".?!。！？…"
_HALLUCINATION = re.compile(r"^(?:\[.*\]|<.*>|\(.*\)|music|applause|laughs|silence)$", re.I)


def select_audio_stream(streams, requested_index=-1, language=""):
    """Return the ordinal audio stream for an explicit or language request."""
    rows = [x for x in (streams or []) if isinstance(x, dict)]
    if not rows:
        return None
    try:
        requested = int(requested_index)
    except (TypeError, ValueError):
        requested = -1
    if requested >= 0:
        for row in rows:
            if int(row.get("audio_ordinal", -1)) == requested:
                return dict(row)
    wanted = str(language or "").strip().lower().split("-")[0]
    if wanted:
        for row in rows:
            got = str(row.get("language") or "").lower().split("-")[0]
            if got == wanted:
                return dict(row)
    return dict(rows[0])


def _word(row):
    if not isinstance(row, dict):
        return None
    try:
        start = float(row.get("s", row.get("start", row.get("start_time"))))
        end = float(row.get("e", row.get("end", row.get("end_time", start))))
    except (TypeError, ValueError):
        return None
    text = str(row.get("w", row.get("text", row.get("word", row.get("content", "")))) or "").strip()
    if not text or not math.isfinite(start) or not math.isfinite(end) or end <= start:
        return None
    if _HALLUCINATION.fullmatch(text) or len(text) > 120:
        return None
    return {"w": text, "s": round(start, 3), "e": round(end, 3),
            "confidence": float(row.get("confidence") or row.get("score") or 0) or None}


def normalize_words(rows):
    out = [_word(row) for row in (rows or [])]
    return sorted([row for row in out if row], key=lambda x: (x["s"], x["e"]))


def merge_dialogue_phrases(rows, gap=0.45, max_words=16, max_duration=6.5):
    """Group ASR words at natural pauses/punctuation, never inventing text."""
    words = normalize_words(rows)
    phrases = []
    current = []
    for word in words:
        split = bool(current) and (
            word["s"] - current[-1]["e"] > float(gap)
            or len(current) >= int(max_words)
            or word["e"] - current[0]["s"] > float(max_duration)
            or str(current[-1]["w"]).rstrip().endswith(tuple(_PUNCTUATION))
        )
        if split:
            phrases.append(current)
            current = []
        current.append(word)
    if current:
        phrases.append(current)
    result = []
    for group in phrases:
        if not group:
            continue
        result.append({"start": round(group[0]["s"], 3), "end": round(group[-1]["e"], 3),
                       "text": " ".join(x["w"] for x in group).strip(),
                       "words": group, "confidence": round(sum((x["confidence"] or 0) for x in group) / len(group), 4)
                       if any(x["confidence"] is not None for x in group) else None})
    return result


def merge_windows(windows, duration, padding=0.08, gap=0.35):
    """Merge padded speech windows without extending past the timeline."""
    out = []
    for start, end in sorted(windows or []):
        start = max(0.0, float(start) - float(padding))
        end = min(float(duration), float(end) + float(padding))
        if end <= start:
            continue
        if out and start <= out[-1][1] + float(gap):
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((round(start, 3), round(end, 3)))
    return out


def ducking_profile(phrases, duration, music_drop_db=15.0, attack_ms=35, release_ms=450):
    """Return the auditable ASR/VAD-informed music envelope contract."""
    windows = merge_windows([(x.get("start"), x.get("end")) for x in (phrases or [])], duration)
    return {"windows": [{"start": start, "end": end} for start, end in windows],
            "music_drop_db": max(12.0, min(18.0, float(music_drop_db))),
            "attack_ms": max(20, min(50, int(attack_ms))),
            "release_ms": max(300, min(600, int(release_ms))),
            "source": "retained_dialogue_phrases_and_vad_windows"}


def _iou(a, b):
    ax, ay, aw, ah = (float(a.get(k) or 0) for k in ("x", "y", "w", "h"))
    bx, by, bw, bh = (float(b.get(k) or 0) for k in ("x", "y", "w", "h"))
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, right - left) * max(0.0, bottom - top)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _appearance_similarity(a, b):
    av, bv = a.get("appearance"), b.get("appearance")
    if not isinstance(av, (list, tuple)) or not isinstance(bv, (list, tuple)) or len(av) != len(bv) or not av:
        return 0.0
    dot = sum(float(x) * float(y) for x, y in zip(av, bv))
    an = math.sqrt(sum(float(x) * float(x) for x in av))
    bn = math.sqrt(sum(float(x) * float(x) for x in bv))
    return dot / (an * bn) if an and bn else 0.0


def assign_subject_tracks(frames, iou_weight=0.55, appearance_weight=0.45):
    """Assign stable local subject IDs to ordered face/body observations.

    This is temporal association, not a claim that a face detector knows a
    character's name.  Identity acceptance still requires the director's
    target confirmation plus this continuity evidence.
    """
    active = []
    tracks = []
    for frame in sorted(frames or [], key=lambda x: float(x.get("time") or 0)):
        detections = frame.get("detections") or []
        used = set()
        for detection in detections:
            best = None
            for track in active:
                if track["last_time"] < float(frame.get("time") or 0) - 1.25:
                    continue
                score = (float(iou_weight) * _iou(track["last_box"], detection)
                         + float(appearance_weight) * max(0.0, _appearance_similarity(track["last_detection"], detection)))
                if best is None or score > best[0]:
                    best = (score, track)
            if best is None or best[0] < 0.22 or best[1]["id"] in used:
                track = {"id": f"subject-{len(tracks) + 1:03d}", "observations": [], "last_time": 0.0,
                         "last_box": detection, "last_detection": detection}
                tracks.append(track)
                active.append(track)
            else:
                track = best[1]
            used.add(track["id"])
            observation = {"time": round(float(frame.get("time") or 0), 3), "box": dict(detection),
                           "confidence": float(detection.get("confidence") or 0)}
            track["observations"].append(observation)
            track["last_time"] = observation["time"]
            track["last_box"] = detection
            track["last_detection"] = detection
    result = []
    for track in tracks:
        observations = track["observations"]
        if not observations:
            continue
        confidence = sum(x["confidence"] for x in observations) / len(observations)
        result.append({"id": track["id"], "observations": observations,
                       "observation_count": len(observations), "confidence": round(confidence, 4),
                       "coverage": round(len(observations) / max(1, len(frames)), 4)})
    return result


def director_shot_order(approved_shots, requested_ids, scene_order=None, max_scene_fraction=0.45):
    """Apply the Director's approved shot IDs while limiting scene overuse."""
    rows = [x for x in (approved_shots or []) if isinstance(x, dict) and x.get("id")]
    by_id = {str(x["id"]): x for x in rows}
    requested = [str(x) for x in (requested_ids or []) if str(x) in by_id]
    ordered = [str(x) for x in (scene_order or []) if str(x) in by_id and str(x) not in requested]
    ordered = requested + ordered + [str(x["id"]) for x in rows if str(x["id"]) not in requested and str(x["id"]) not in ordered]
    chosen, scene_counts = [], {}
    for shot_id in ordered:
        row = by_id[shot_id]
        scene = str(row.get("event_id") or row.get("episode_id") or "")
        if scene and chosen and scene_counts.get(scene, 0) / len(chosen) >= float(max_scene_fraction):
            continue
        chosen.append(row)
        if scene:
            scene_counts[scene] = scene_counts.get(scene, 0) + 1
    return chosen
