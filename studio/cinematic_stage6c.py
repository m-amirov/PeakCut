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
                           "confidence": float(detection.get("confidence") or 0),
                           "appearance": list(detection.get("appearance") or []),
                           "color_cues": dict(detection.get("color_cues") or {})}
            if frame.get("shot_id"):
                observation["shot_id"] = str(frame["shot_id"])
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
                       "coverage": round(len(observations) / max(1, len(frames)), 4),
                       "shot_ids": sorted({str(x["shot_id"]) for x in observations if x.get("shot_id")})})
    return result


def _mean_appearance(observations):
    vectors = [list(x.get("appearance") or []) for x in observations or []]
    vectors = [v for v in vectors if v]
    if not vectors:
        return []
    size = len(vectors[0])
    if any(len(v) != size for v in vectors):
        return []
    mean = [sum(float(v[index]) for v in vectors) / len(vectors) for index in range(size)]
    norm = math.sqrt(sum(value * value for value in mean))
    return [round(value / norm, 6) for value in mean] if norm else []


def _mean_color_cues(observations):
    rows = [x.get("color_cues") for x in observations or [] if isinstance(x.get("color_cues"), dict)]
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row})
    return {key: round(sum(float(row.get(key) or 0) for row in rows) / len(rows), 4) for key in keys}


def _description_cues_match(description, cues):
    cues = cues or {}
    description = str(description or "").lower()
    if any(token in description for token in ("blue", "син", "голуб")) and float(cues.get("blue_fraction") or 0) < 0.12:
        return False
    if any(token in description for token in ("beige", "tan", "беж")) and float(cues.get("beige_fraction") or 0) < 0.08:
        return False
    return True


def build_target_subject_reference(events, approved_shot_ids=None, preferred_subject_id="", description=""):
    """Build a cross-event visual reference from bounded temporal tracks.

    The Director's ``subject-XXX`` is only a local hint: Stage 6C assigned
    those IDs independently inside each event.  This function deliberately
    requires appearance agreement across approved events before choosing a
    target.  It never promotes the most stable arbitrary face to a named
    character without that evidence.
    """
    approved = {str(x) for x in (approved_shot_ids or [])}
    candidates = []
    for event in events or []:
        event_id = str(event.get("id") or "")
        for track in event.get("subject_tracks") or []:
            observations = list(track.get("observations") or [])
            if approved:
                observations = [x for x in observations if not x.get("shot_id") or str(x["shot_id"]) in approved]
            appearance = _mean_appearance(observations)
            if not observations or not appearance:
                continue
            color_cues = _mean_color_cues(observations)
            if not _description_cues_match(description, color_cues):
                continue
            area = sum(float(x.get("box", {}).get("w") or 0) * float(x.get("box", {}).get("h") or 0)
                       for x in observations) / len(observations)
            candidates.append({"event_id": event_id, "track_id": str(track.get("id") or ""),
                               "observations": observations, "appearance": appearance,
                               "color_cues": color_cues,
                               "observation_count": len(observations),
                               "confidence": round(sum(float(x.get("confidence") or 0) for x in observations) / len(observations), 4),
                               "mean_area": round(area, 6),
                               "shot_ids": sorted({str(x["shot_id"]) for x in observations if x.get("shot_id")})})
    if not candidates:
        return None
    # The stored 8x8 crop descriptor is intentionally conservative here.  A
    # lower threshold is useful for temporal association inside one event,
    # but it is not strong enough to promote a similarly lit face from a
    # different event to the named character.
    reference_similarity = 0.92
    groups = []
    for candidate in candidates:
        best = None
        for group in groups:
            similarity = _appearance_similarity({"appearance": group["appearance"]}, candidate)
            if similarity >= reference_similarity and (best is None or similarity > best[0]):
                best = (similarity, group)
        if best is None:
            groups.append({"appearance": list(candidate["appearance"]),
                           "color_cues": dict(candidate.get("color_cues") or {}),
                           "members": [candidate]})
        else:
            group = best[1]
            group["members"].append(candidate)
            all_vectors = [member["appearance"] for member in group["members"]]
            size = len(all_vectors[0])
            mean = [sum(float(vector[index]) for vector in all_vectors) / len(all_vectors) for index in range(size)]
            norm = math.sqrt(sum(value * value for value in mean)) or 1.0
            group["appearance"] = [round(value / norm, 6) for value in mean]
            rows = [member.get("color_cues") or {} for member in group["members"]]
            keys = sorted({key for row in rows for key in row})
            group["color_cues"] = {key: round(sum(float(row.get(key) or 0) for row in rows) / len(rows), 4)
                                    for key in keys}

    def group_key(group):
        members = group["members"]
        event_count = len({member["event_id"] for member in members})
        approved_shots = len({shot_id for member in members for shot_id in member["shot_ids"]})
        observations = sum(member["observation_count"] for member in members)
        confidence = sum(member["confidence"] for member in members) / len(members)
        area = sum(member["mean_area"] for member in members) / len(members)
        preferred = sum(1 for member in members if member["track_id"] == str(preferred_subject_id))
        return (event_count, approved_shots, observations, round(confidence, 4), round(area, 6), preferred)

    selected = max(groups, key=group_key)
    # A local event can contain several visually similar detector tracks.  A
    # target reference may retain only one track per event; otherwise one shot
    # becomes "ambiguous" merely because the detector duplicated the same
    # visual cluster, which would reintroduce the old arbitrary-face failure.
    members_by_event = {}
    for member in selected["members"]:
        event_id = member["event_id"]
        old = members_by_event.get(event_id)
        key = (1 if member["track_id"] == str(preferred_subject_id) else 0,
               member["observation_count"], member["confidence"], member["mean_area"])
        old_key = ((1 if old and old["track_id"] == str(preferred_subject_id) else 0,
                    old["observation_count"], old["confidence"], old["mean_area"]) if old else None)
        if old is None or key > old_key:
            members_by_event[event_id] = member
    members = list(members_by_event.values())
    return {"version": "cinematic-target-reference-1", "id": "target-reference-001",
            "description": str(description or "")[:160], "appearance": selected["appearance"],
            "color_cues": selected.get("color_cues") or {},
            "member_tracks": [{"event_id": member["event_id"], "track_id": member["track_id"]} for member in members],
            "source_shot_ids": sorted({shot_id for member in members for shot_id in member["shot_ids"]}),
            "event_count": len({member["event_id"] for member in members}),
            "observation_count": sum(member["observation_count"] for member in members),
            "confidence": round(sum(member["confidence"] for member in members) / len(members), 4),
            "reference_similarity_threshold": reference_similarity,
            "identity_scope": "cross_event" if len({member["event_id"] for member in members}) >= 2 else "event_local_only",
            "method": "cross_event_appearance_and_temporal_track"}


def target_shot_evidence(shot, event_id, reference):
    """Return shot-local identity evidence tied to a concrete target track."""
    if not isinstance(shot, dict) or not isinstance(reference, dict):
        return {"status": "unavailable", "reason": "target reference unavailable", "track_id": ""}
    member_rows = [(str(row.get("event_id")), str(row.get("track_id"))) for row in reference.get("member_tracks") or []]
    member_events = {row[0] for row in member_rows}
    # A reference built from one event cannot be used to expand the pool into
    # unrelated events.  This is deliberately fail-closed when the local
    # footage does not contain enough cross-event evidence.
    if str(event_id) not in member_events:
        return {"status": "not_present", "reason": "target reference has no evidence for this event", "track_id": "",
                "reference_id": reference.get("id", "")}
    members = set(member_rows)
    track_ids = [str(x) for x in (shot.get("subject_track_ids") or [])]
    matching = [track_id for track_id in track_ids if (str(event_id), track_id) in members]
    # Track IDs are only event-local.  Even a single matching ID must be
    # checked against the visual reference in this exact shot.
    detections = shot.get("subject_detections") or []
    candidates = ([detection for detection in detections
                   if not detection.get("track_id") or str(detection.get("track_id")) in matching]
                  if matching else list(detections))
    selected, reason = match_reference_detections(candidates, reference)
    if selected is not None:
        track_id = str(selected.get("track_id") or (matching[0] if len(matching) == 1 else "appearance-match"))
        qualifier = "track and appearance match" if matching else "appearance match with event-local track"
        return {"status": "confirmed", "reason": reason + "; " + qualifier,
                "track_id": track_id, "reference_id": reference.get("id", ""), "detection": selected}
    if len(matching) > 1:
        return {"status": "ambiguous", "reason": "more than one referenced target track is present and appearance match is not unique", "track_id": ""}
    return {"status": "not_present", "reason": "the referenced target track is absent from this shot", "track_id": "",
            "reference_id": reference.get("id", "")}


def match_reference_detections(detections, reference, minimum_similarity=0.82, margin=0.05):
    """Match one sampled frame to the target reference, or fail closed."""
    if not isinstance(reference, dict) or not reference.get("appearance"):
        return None, "target reference unavailable"
    def visual_cues_match(detection):
        cues = detection.get("color_cues") or {}
        reference_cues = reference.get("color_cues") or {}
        if not cues or not reference_cues:
            return True
        description = str(reference.get("description") or "").lower()
        return _description_cues_match(description, cues)

    scored = [(max(0.0, _appearance_similarity(reference, detection)), detection)
              for detection in (detections or []) if detection.get("appearance") and visual_cues_match(detection)]
    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored or scored[0][0] < float(minimum_similarity):
        return None, "target reference not detected"
    if len(scored) > 1 and scored[0][0] - scored[1][0] < float(margin):
        return None, "target reference is ambiguous"
    return dict(scored[0][1]), "target reference matched"


def smooth_subject_trajectory(points, window=3, max_step=0.12):
    """Smooth normalized crop centers while bounding frame-to-frame jumps."""
    rows = [dict(point) for point in (points or []) if isinstance(point, dict) and isinstance(point.get("box"), dict)]
    rows.sort(key=lambda x: float(x.get("time") or 0))
    if not rows:
        return []
    centers = [(float(row["box"].get("x") or 0) + float(row["box"].get("w") or 0) / 2,
                float(row["box"].get("y") or 0) + float(row["box"].get("h") or 0) / 2) for row in rows]
    smoothed = []
    half = max(0, int(window) // 2)
    previous = centers[0]
    for index, center in enumerate(centers):
        nearby = centers[max(0, index - half):min(len(centers), index + half + 1)]
        target = (sum(x for x, _ in nearby) / len(nearby), sum(y for _, y in nearby) / len(nearby))
        limited = (previous[0] + max(-float(max_step), min(float(max_step), target[0] - previous[0])),
                   previous[1] + max(-float(max_step), min(float(max_step), target[1] - previous[1])))
        row = dict(rows[index])
        box = dict(row["box"])
        box["x"] = round(max(0.0, min(1.0, limited[0] - float(box.get("w") or 0) / 2)), 6)
        box["y"] = round(max(0.0, min(1.0, limited[1] - float(box.get("h") or 0) / 2)), 6)
        row["box"] = box
        row["center_x"] = round(limited[0], 6)
        row["center_y"] = round(limited[1], 6)
        smoothed.append(row)
        previous = limited
    return smoothed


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
