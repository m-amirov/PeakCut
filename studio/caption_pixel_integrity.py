"""Signature V4 native overlay evidence; no brightness-only or missing-data PASS."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from . import decoded_frame_evidence as decoded

VERSION = "native-caption-pixel-integrity-v1"
MAX_GROUPS = 16


def sample_indices(windows, frame_count, fps):
    """Cover early groups and the rest of the clip at actual visible frame times."""
    if not windows or frame_count < 1 or fps <= 0:
        raise ValueError("caption windows or frame clock unavailable")
    count = len(windows)
    chosen = sorted(set(range(min(8, count))) | {
        round(i * (count - 1) / 7) for i in range(8)})
    if len(chosen) > MAX_GROUPS:
        raise ValueError("caption sample budget exceeded")
    rows = []
    for index in chosen:
        window = windows[index]
        start, end = float(window["start"]), float(window["end"])
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise ValueError("invalid caption group window")
        first = max(0, math.ceil(start * fps - 1e-8))
        last = min(frame_count - 1, math.ceil(end * fps - 1e-8) - 1)
        if last < first:
            raise ValueError("caption group has no output frame")
        rows.append({"group_index": index, "frame_index": last, "time": last / fps})
    return rows


def measure_frame(base, final, overlay):
    """Compare only expected visible ink against its actual caption-free background."""
    size = (decoded.WIDTH, decoded.HEIGHT)
    if base.shape != (size[1], size[0], 3) or final.shape != base.shape:
        raise ValueError("unexpected decoded geometry")
    rgba = overlay.convert("RGBA").resize(size, Image.Resampling.BOX)
    values = np.asarray(rgba, dtype=np.float32)
    alpha = values[:, :, 3] / 255.0
    before, after = base.astype(np.float32), final.astype(np.float32)
    predicted = before * (1.0 - alpha[:, :, None]) + values[:, :, :3] * alpha[:, :, None]
    contrast = np.max(np.abs(predicted - before), axis=2)
    mask = (alpha >= .35) & (contrast >= 24.)
    count = int(mask.sum())
    if count < 32:
        return {"status": "NOT_MEASURED", "reason": "insufficient_expected_visible_ink", "expected_pixels": count}
    expected_error = np.max(np.abs(after - predicted), axis=2)[mask]
    baseline_error = contrast[mask]
    improvement = 1.0 - float(expected_error.mean() / baseline_error.mean())
    matched = float(np.mean(expected_error <= baseline_error * .60))
    # A different background frame (or an unrelated overlay) must not pass.
    outside = np.asarray(rgba.getchannel("A").filter(ImageFilter.MaxFilter(5))) == 0
    outside_error = float(np.mean(np.max(np.abs(after-before), axis=2)[outside])) if outside.any() else math.inf
    passed = improvement >= .50 and matched >= .70 and outside_error <= 12.
    return {"status": "PASS" if passed else "FAIL", "expected_pixels": count,
            "improvement": round(improvement, 6), "matched_fraction": round(matched, 6),
            "outside_mean_abs_difference": round(outside_error, 6)}


def compare(base_path, final_path, timeline_path, renderer, frame_count, fps):
    """Paired decoded-frame evidence from the exact production RGBA renderer."""
    try:
        timeline_sha = hashlib.sha256(Path(timeline_path).read_bytes()).hexdigest()
        rows = sample_indices(renderer.windows, frame_count, fps)
        indices = [row["frame_index"] for row in rows]
        base = decoded.read_frames(base_path, indices)
        final = decoded.read_frames(final_path, indices)
        for row in rows:
            n = row["frame_index"]
            row.update(measure_frame(base[n], final[n], renderer.frame_image(row["time"])))
        passed = sum(row["status"] == "PASS" for row in rows)
        return {"version": VERSION, "status": "PASS" if passed == len(rows) else "FAIL",
                "checked_frames": len(rows), "detected_frames": passed, "changed_frames": passed,
                "frames": rows, "timeline_sha256": timeline_sha,
                "video_stream_sha256": decoded.video_stream_sha256(final_path),
                "method": "exact_cfr_frame_native_rgba_paired_composite",
                "note": "Sampled glyph evidence; not transcript fidelity or artistic acceptance."}
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        return {"version": VERSION, "status": "NOT_AVAILABLE", "checked_frames": 0,
                "reason": str(exc)[:180]}
    except Exception as exc:
        return {"version": VERSION, "status": "NOT_AVAILABLE", "checked_frames": 0,
                "reason": type(exc).__name__}


def verify_report(report, timeline_path, final_path):
    """A saved proof is usable only for exactly the caption timeline and video."""
    if not isinstance(report, dict) or report.get("version") != VERSION or report.get("status") != "PASS":
        return {"version": VERSION, "status": "NOT_AVAILABLE", "reason": "native_paired_evidence_required"}
    rows = report.get("frames") or []
    if (not rows or len(rows) > MAX_GROUPS or len(rows) != report.get("checked_frames") or
            len(rows) != report.get("detected_frames") or
            any(not isinstance(row, dict) or row.get("status") != "PASS" for row in rows)):
        return {"version": VERSION, "status": "FAIL", "reason": "incomplete_native_paired_evidence"}
    try:
        if hashlib.sha256(Path(timeline_path).read_bytes()).hexdigest() != report.get("timeline_sha256"):
            return {"version": VERSION, "status": "FAIL", "reason": "caption_timeline_changed"}
        if decoded.video_stream_sha256(final_path) != report.get("video_stream_sha256"):
            return {"version": VERSION, "status": "FAIL", "reason": "video_stream_changed"}
    except Exception as exc:
        return {"version": VERSION, "status": "NOT_AVAILABLE", "reason": type(exc).__name__}
    return {**report, "verification": "timeline_and_video_stream_bound"}
