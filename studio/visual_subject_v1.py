"""Bounded source-shot region continuity; never creates face or speaker identity."""
from __future__ import annotations

import math

import numpy as np

VERSION = "visual-subject-intelligence-v1"
MAX_GRAY_BYTES = 48 * 1024 * 1024
MAX_GAP_SECONDS = 1.0
MAX_BRIDGES = 12


def _box(value):
    try:
        x, y, w, h = (float(value[k]) for k in ("x", "y", "w", "h"))
    except (TypeError, KeyError, ValueError):
        return None
    if not all(map(math.isfinite, (x, y, w, h))) or min(x, y) < 0 or min(w, h) <= 0 or x+w > 1.00001 or y+h > 1.00001:
        return None
    return {"x": x, "y": y, "w": w, "h": h}


def _iou(a, b):
    area = max(0., min(a["x"]+a["w"], b["x"]+b["w"])-max(a["x"], b["x"])) * max(0., min(a["y"]+a["h"], b["y"]+b["h"])-max(a["y"], b["y"]))
    return area / max(1e-12, a["w"]*a["h"]+b["w"]*b["h"]-area)


def sample_gray(image):
    import cv2
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = min(1., 480. / max(h, w))
    return cv2.resize(gray, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA) if scale < 1 else gray


def _step(before, after, box, kind):
    """Track coherent region translation with forward/backward feature checks.

    Upper-body support is an expanded seed region, NOT a person detection.
    Require sufficient support in the seed itself or a coherent torso region.
    """
    import cv2
    if before.shape != after.shape or before.ndim != 2 or before.dtype != np.uint8 or after.dtype != np.uint8:
        return None
    h, w = before.shape
    x, y, bw, bh = (box[k] for k in ("x", "y", "w", "h"))
    regions = [(x, y, x+bw, y+bh, "seed")]
    if kind == "person_anchor":
        regions.append((x-.22*bw, y+.85*bh, x+1.22*bw, y+2.2*bh, "upper_body_support"))
    choices = []
    for x1, y1, x2, y2, label in regions:
        mask = np.zeros_like(before)
        left, top = max(0, int(x1*w)), max(0, int(y1*h))
        right, bottom = min(w, math.ceil(x2*w)), min(h, math.ceil(y2*h))
        if right-left < 8 or bottom-top < 8:
            continue
        mask[top:bottom, left:right] = 255
        p = cv2.goodFeaturesToTrack(before, maxCorners=48, qualityLevel=.015, minDistance=4, mask=mask)
        if p is None or len(p) < 6:
            continue
        q, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, p, None, winSize=(21,21), maxLevel=2)
        if q is None or ok is None:
            continue
        back, back_ok, _ = cv2.calcOpticalFlowPyrLK(after, before, q, None, winSize=(21,21), maxLevel=2)
        if back is None or back_ok is None:
            continue
        pp, qq, bb = p.reshape(-1,2), q.reshape(-1,2), back.reshape(-1,2)
        valid = (ok.ravel() == 1) & (back_ok.ravel() == 1) & np.isfinite(qq).all(axis=1) & (np.linalg.norm(bb-pp, axis=1) <= 1.25)
        if int(valid.sum()) < 6 or float(valid.mean()) < .60:
            continue
        deltas = qq[valid]-pp[valid]
        motion = np.median(deltas, axis=0)
        inliers = np.linalg.norm(deltas-motion, axis=1) <= 2.0
        if int(inliers.sum()) < 6 or float(inliers.mean()) < .75:
            continue
        support = pp[valid][inliers]
        if np.ptp(support[:,0]) < (right-left)*.20 or np.ptp(support[:,1]) < (bottom-top)*.20:
            continue
        dx, dy = float(motion[0]/w), float(motion[1]/h)
        if abs(dx) > .10 or abs(dy) > .12:
            continue
        candidate = _box({"x": x+dx, "y": y+dy, "w": bw, "h": bh})
        if candidate:
            choices.append((candidate, label))
    if not choices:
        return None
    if len(choices) == 2 and _iou(choices[0][0], choices[1][0]) < .65:
        return None  # conflicting head and torso motion
    return choices[0]


def recover_regions(frames, observations, sample_times, start, end, *, kind="person_anchor", cancel=None):
    """Bridge only bounded gaps between two already-associated source observations.

    No extrapolation at shot edges, no crossing a cut, no arbitrary reference
    selection. Caller supplies a single authoritative scene and one bound track.
    Returned regions are motion evidence, not new detector observations.
    """
    report = {"version": VERSION, "status": "NOT_RECOVERED", "kind": kind,
              "identity_credit": "NONE", "speaker_credit": "NONE", "live_person_proof": "NOT_MEASURED",
              "recovered_points": [], "bridges": []}
    if kind not in {"person_anchor", "object_anchor"} or not math.isfinite(start) or not math.isfinite(end) or end <= start:
        return report
    times = sorted(set(float(t) for t in sample_times if start <= float(t) <= end))
    anchors = {}
    for row in observations or []:
        t, b = float(row["time"]), _box(row.get("box"))
        if t in times and b:
            anchors[t] = b
    positions = {t: i for i,t in enumerate(times)}
    ordered = sorted(anchors)
    for left, right in zip(ordered, ordered[1:]):
        if cancel and cancel():
            report.update(status="CANCELLED", recovered_points=[])
            return report
        interval = times[positions[left]:positions[right]+1]
        if len(interval) < 3 or right-left > MAX_GAP_SECONDS or len(report["bridges"]) >= MAX_BRIDGES:
            continue
        entry = {"start": left, "end": right, "status": "REJECTED", "reason": "missing_or_inconsistent_motion"}
        report["bridges"].append(entry)
        if any(t not in frames for t in interval) or any(b-a > .26 for a,b in zip(interval, interval[1:])):
            entry["reason"] = "missing_sample"
            continue
        def walk(seq, seed):
            rows = {seq[0]: (seed, "anchor")}
            for a, b in zip(seq, seq[1:]):
                result = _step(frames[a], frames[b], rows[a][0], kind)
                if result is None:
                    return {}
                rows[b] = result
            return rows
        forward = walk(interval, anchors[left])
        backward = walk(interval[::-1], anchors[right])
        if not forward or not backward or _iou(forward[right][0], anchors[right]) < .55 or _iou(backward[left][0], anchors[left]) < .55:
            continue
        recovered = []
        for t in interval[1:-1]:
            f, fs = forward[t]; b, bs = backward[t]
            if _iou(f,b) < .60:
                break
            # Protect the union of both motion hypotheses, not just their center.
            x, y = min(f["x"], b["x"]), min(f["y"], b["y"])
            union = _box({"x": x, "y": y, "w": max(f["x"]+f["w"], b["x"]+b["w"])-x,
                          "h": max(f["y"]+f["h"], b["y"]+b["h"])-y})
            if not union:
                break
            recovered.append({"time": t, "box": union, "confidence": 0., "region_evidence": "bidirectional_flow",
                              "support": sorted({fs,bs})})
        if len(recovered) != len(interval)-2:
            continue
        entry.update(status="RECOVERED", reason="bidirectional_anchor_agreement", recovered_samples=len(recovered))
        report["recovered_points"].extend(recovered)
    if report["recovered_points"]:
        report["status"] = "REGION_CONTINUITY_RECOVERED"
    return report
