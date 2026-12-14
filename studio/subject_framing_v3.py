"""Scene-aware evidence recovery on top of the existing subject-framing policy."""
from __future__ import annotations

import math
from statistics import median

VERSION = "subject-framing-v3"
CONTEXT_ROLES = {"narrative_context", "action_or_object"}


def partition_covers(scenes, start, end, tolerance=.002):
    if not scenes or end <= start:
        return False
    cursor = start
    for row in scenes:
        a, b = row["start"], row["end"]
        if not math.isfinite(a) or not math.isfinite(b) or b <= a or abs(a-cursor) > tolerance:
            return False
        cursor = b
    return abs(cursor-end) <= tolerance


def scene_index(scenes, timestamp):
    for index, row in enumerate(scenes):
        if row["start"] <= timestamp < row["end"] or (index == len(scenes)-1 and timestamp == row["end"]):
            return index
    return None


def transition_evidence(observations, scenes, threshold=.16):
    """A sample difference belongs to a pair, not just its right endpoint."""
    suspected, explained, unassigned = set(), [], []
    previous = None
    for row in observations:
        current = row["time"]
        left = row.get("previous_sample_time", previous)
        previous = current
        if left is None or row.get("cut_score", 0.) < threshold:
            continue
        a, b = scene_index(scenes, left), scene_index(scenes, current)
        evidence = {"previous_time": left, "time": current, "score": row["cut_score"]}
        if a is None or b is None:
            unassigned.append(evidence)
            if b is not None:
                suspected.add(b)
            elif a is not None:
                suspected.add(a)
        elif a == b:
            suspected.add(b)
        else:
            explained.append({**evidence, "from_scene": scenes[a]["id"], "to_scene": scenes[b]["id"]})
    return {"suspected_indices": sorted(suspected), "explained": explained, "unassigned": unassigned}


def track_coverage(decision, sample_times, start, end):
    """Do not let duplicated nearest observations hide gaps after ASD switching."""
    times = sorted(set(float(t) for t in sample_times if start <= t <= end))
    observed = sorted(set(float(p["time"]) for p in decision.get("observed_points") or []
                          if start <= float(p["time"]) <= end))
    if not times or not observed:
        return {"status": "UNRESOLVED", "coverage": 0., "max_gap_s": end-start}
    coverage = sum(any(abs(t-p) <= .0011 for p in observed) for t in times) / len(times)
    interval = median([b-a for a,b in zip(times,times[1:])]) if len(times)>1 else end-start
    gap = max([observed[0]-start, end-observed[-1], *[b-a for a,b in zip(observed, observed[1:])]])
    return {"status": "PASS" if coverage >= .70 and gap <= max(.45, min(.75, interval*3)) else "UNRESOLVED",
            "coverage": round(coverage, 4), "max_gap_s": round(gap, 4),
            "observed_samples": len(observed), "expected_samples": len(times)}


def expected_output_box(box, center, width, height, *, mirror=False):
    """Project a source observation through the applied 9:16 fill crop."""
    if width <= 0 or height <= 0:
        raise ValueError("invalid source geometry")
    vw, vh = min(1., 9/16*height/width), min(1., 16/9*width/height)
    left = max(0., min(1.-vw, center[0]-vw/2))
    top = max(0., min(1.-vh, center[1]-vh/2))
    x1, y1 = max(0., (box["x"]-left)/vw), max(0., (box["y"]-top)/vh)
    x2, y2 = min(1., (box["x"]+box["w"]-left)/vw), min(1., (box["y"]+box["h"]-top)/vh)
    if x2 <= x1 or y2 <= y1:
        return None
    fraction = (x2-x1)*(y2-y1)*vw*vh/(box["w"]*box["h"])
    if fraction < .95:
        return None
    return {"x": 1.-x2 if mirror else x1, "y": y1, "w": x2-x1, "h": y2-y1}


def _sample_candidates(segment, crop, width, height, fps, frame_count, interpolate, mirror):
    start, end = float(segment["timeline_in"]), float(segment["timeline_out"])
    source_start = float(segment["source_in"])
    speed = float(segment.get("playback_speed") or 1.)
    if speed <= 0 or end <= start:
        return []
    # Stay away from splice/transition frames; verify unblended subject samples.
    margin = max(2/fps, .30)
    decision = crop.get("subject_framing_v2") or {}
    result = {}
    for point in decision.get("observed_points") or []:
        if not isinstance(point.get("box"), dict):
            continue
        time = start+(float(point["time"])-source_start)/speed
        n = round(time*fps)
        if n < 0 or n >= frame_count or not start+margin <= n/fps <= end-margin:
            continue
        center = interpolate(crop.get("rendered_trajectory") or [],
                             source_start+(n/fps-start)*speed,
                             (float(crop["center_x"]), float(crop["center_y"])))
        expected = expected_output_box(point["box"], center, width, height, mirror=mirror)
        if expected is not None:
            result[n] = {"frame_index": n, "time": round(n/fps, 6),
                         "source_time": point["time"], "expected_box": expected}
    return [result[n] for n in sorted(result)]


def verify_decoded_subjects(path, segments, crops, width, height, fps, frame_count, *,
                            mirror, interpolate, iou, detect, read_frames, cancel=None, maximum=24):
    """Check spatial agreement with real decoded faces, never identity or speaker proof."""
    from . import decoded_frame_evidence as decoded

    candidates = []
    for index, (segment, crop) in enumerate(zip(segments, crops)):
        if crop.get("visual_subject_role") not in {"speaking_subject", "listener_reaction"}:
            crop["decoded_subject_verification"] = {"status": "NOT_APPLICABLE", "version": VERSION}
            continue
        crop["decoded_subject_verification"] = {"status": "NOT_MEASURED", "version": VERSION,
                                                "reason": "no_eligible_source_sample"}
        rows = _sample_candidates(segment, crop, width, height, fps, frame_count, interpolate, mirror)
        if rows:
            candidates.append((index, rows))
    if not candidates:
        return {"version": VERSION, "status": "NOT_MEASURED", "checked_frames": 0}
    maximum = max(1, min(int(maximum), decoded.MAX_FRAMES))
    if len(candidates) > maximum:
        selected = sorted({round(i*(len(candidates)-1)/max(1, maximum-1)) for i in range(maximum)})
    else:
        selected = list(range(len(candidates)))
    work = []
    for i, (index, rows) in enumerate(candidates):
        crops[index]["decoded_subject_verification"]["reason"] = "sample_budget" if i not in selected else "decode_pending"
        if i not in selected:
            continue
        work.append((index, rows[len(rows)//2]))
    # One sample per selected segment first, then a second distinct sample.
    for i in selected:
        index, rows = candidates[i]
        if len(work) >= maximum:
            break
        if len(rows) > 2:
            work.append((index, rows[len(rows)//4]))
    if cancel and cancel():
        return {"version": VERSION, "status": "CANCELLED", "checked_frames": 0}
    frames = read_frames(path, [row["frame_index"] for _, row in work])
    if cancel and cancel():
        return {"version": VERSION, "status": "CANCELLED", "checked_frames": 0}
    by_segment = {}
    for index, row in work:
        if cancel and cancel():
            return {"version": VERSION, "status": "CANCELLED", "checked_frames": 0}
        bgr = frames[row["frame_index"]][:, :, ::-1].copy()
        overlaps = sorted((iou(row["expected_box"], box) for box in detect(bgr)), reverse=True)
        best = overlaps[0] if overlaps else 0.
        ambiguous = len(overlaps) > 1 and overlaps[1] >= .25 and best-overlaps[1] < .10
        by_segment.setdefault(index, []).append({**row, "max_iou": round(best, 4),
            "status": "SPATIAL_MATCH" if best >= .25 and not ambiguous else "NOT_CONFIRMED"})
    for index, rows in by_segment.items():
        crops[index]["decoded_subject_verification"] = {"version": VERSION,
            "status": "SAMPLED_SPATIAL_MATCH" if all(row["status"] == "SPATIAL_MATCH" for row in rows) else "SAMPLED_NOT_CONFIRMED",
            "samples": rows, "identity_credit": "NONE", "evidence_scope": "decoded_face_location_only"}
    return {"version": VERSION, "status": "MEASURED", "checked_frames": len(work),
            "eligible_segments": len(candidates), "checked_segments": len(by_segment),
            "unconfirmed_segments": sum(crops[i]["decoded_subject_verification"]["status"] == "SAMPLED_NOT_CONFIRMED" for i in by_segment),
            "identity_credit": "NONE"}
