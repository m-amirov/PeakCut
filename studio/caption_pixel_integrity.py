"""Signature V4 native overlay evidence; no brightness-only or missing-data PASS."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from . import decoded_frame_evidence as decoded
from . import signature_captions_v4 as signature

VERSION = "native-caption-pixel-integrity-v1"
MAX_GROUPS = 16
MAX_SAMPLES = decoded.MAX_FRAMES


def _chosen_groups(count: int) -> list[int]:
    return sorted(set(range(min(8, count))) | {
        round(i * (count - 1) / 7) for i in range(8)})


def _frame_bounds(window, frame_count, fps):
    start, end = float(window["start"]), float(window["end"])
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        raise ValueError("invalid caption group window")
    first = max(0, math.ceil(start * fps - 1e-8))
    last = min(frame_count - 1, math.ceil(end * fps - 1e-8) - 1)
    if last < first:
        raise ValueError("caption group has no output frame")
    return first, last


def sample_indices(windows, frame_count, fps, *, include_entrance=False):
    """Cover early/late groups and bounded word-entrance frames on the CFR clock."""
    if not windows or frame_count < 1 or fps <= 0:
        raise ValueError("caption windows or frame clock unavailable")
    chosen = _chosen_groups(len(windows))
    if len(chosen) > MAX_GROUPS:
        raise ValueError("caption sample budget exceeded")
    rows = []
    for index in chosen:
        window = windows[index]
        first, last = _frame_bounds(window, frame_count, fps)
        rows.append({"group_index": index, "frame_index": last, "time": last / fps,
                     "phase": "steady_state"})
    if include_entrance:
        # Keep the terminal sample for every selected group. Add entrances for
        # the early and late groups while staying within the shared 24-frame
        # decode budget. A word start is preferred when the native renderer
        # supplied one; otherwise use the group start.
        edge_groups = sorted(set(chosen[:4] + chosen[-4:]))
        for index in edge_groups:
            window = windows[index]
            first, last = _frame_bounds(window, frame_count, fps)
            word_start = float(window.get("first_word_start", window["start"]))
            delta = min(.08, max(1.0 / fps, (float(window["end"]) - word_start) * .25))
            entrance_time = min(float(window["end"]) - 1.0 / fps, word_start + delta)
            entrance = max(first, min(last, math.ceil(entrance_time * fps - 1e-8)))
            if entrance != last:
                rows.append({"group_index": index, "frame_index": entrance,
                             "time": entrance / fps, "phase": "word_entrance"})
    if len(rows) > MAX_SAMPLES:
        raise ValueError("caption sample budget exceeded")
    return rows


def _renderer_contract(renderer, frame_count, fps):
    positions = getattr(renderer, "positions", {}) or {}
    windows = getattr(renderer, "windows", []) or []
    groups = getattr(renderer, "groups", []) or []
    return {
        "renderer_version": signature.VERSION,
        "layout_version": getattr(signature, "LAYOUT_VERSION", signature.VERSION),
        "integrity_version": VERSION,
        "renderer_class": f"{renderer.__class__.__module__}.{renderer.__class__.__qualname__}",
        "texture_seed": int(getattr(renderer, "seed", signature.TEXTURE_SEED)),
        "texture_style": signature.TEXTURE_STYLE,
        "texture_profile": getattr(renderer, "texture_profile", signature.DEFAULT_TEXTURE_PROFILE),
        "texture_coverage": getattr(renderer, "texture_coverage", signature.TEXTURE_COVERAGE),
        "texture_update_rate": getattr(renderer, "texture_fps", signature.TEXTURE_UPDATE_RATE),
        "entrance_ms": signature.ENTRANCE_MS,
        "duration": round(float(getattr(renderer, "duration", 0.0)), 9),
        "frame_clock": {"frame_count": int(frame_count), "fps": round(float(fps), 9)},
        "positions": {str(index): dict(value) for index, value in sorted(positions.items())
                      if isinstance(value, dict)},
        "windows": [{"index": int(row.get("index", index)),
                     "start": round(float(row["start"]), 9),
                     "end": round(float(row["end"]), 9)}
                    for index, row in enumerate(windows)],
        "native_glyph_mask": "SignatureV4Renderer.frame_image/visible_word_specs",
        "group_count": len(groups),
    }


def _contract_sha(contract):
    return hashlib.sha256(json.dumps(contract, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _word_rows(renderer, group_index):
    groups = getattr(renderer, "groups", []) or []
    if 0 <= group_index < len(groups):
        return [{"text": str(word[0]), "start": round(float(word[1]), 9),
                 "end": round(float(word[2]), 9)} for word in groups[group_index]]
    return []


def _word_integrity(word_results):
    """Treat an entrance word with no measurable ink as unmeasured, not missing."""
    measured = [item for item in word_results if item.get("status") == "PASS"]
    failed = [item for item in word_results if item.get("status") == "FAIL"]
    return "FAIL" if failed else "PASS" if measured else "NOT_MEASURED"


def measure_frame(base, final, overlay, *, outside_overlay=None, check_outside=True,
                  minimum_expected_pixels=8):
    """Compare expected native ink against its paired caption-free background."""
    size = (decoded.WIDTH, decoded.HEIGHT)
    if base.shape != (size[1], size[0], 3) or final.shape != base.shape:
        raise ValueError("unexpected decoded geometry")
    rgba = overlay.convert("RGBA").resize(size, Image.Resampling.BOX)
    values = np.asarray(rgba, dtype=np.float32)
    alpha = values[:, :, 3] / 255.0
    before, after = base.astype(np.float32), final.astype(np.float32)
    predicted = before * (1.0 - alpha[:, :, None]) + values[:, :, :3] * alpha[:, :, None]
    contrast = np.max(np.abs(predicted - before), axis=2)
    # Include partially revealed entrance glyphs. Native alpha is evidence;
    # requiring full opacity would hide a missing word during entrance.
    mask = (alpha >= .08) & (contrast >= 8.)
    count = int(mask.sum())
    alpha_values = alpha[mask]
    base_result = {
        "expected_pixels": count,
        "expected_alpha_min": round(float(alpha_values.min()), 6) if count else 0.0,
        "expected_alpha_max": round(float(alpha_values.max()), 6) if count else 0.0,
        "expected_alpha_mean": round(float(alpha_values.mean()), 6) if count else 0.0,
        "expected_visible_fraction": round(float(count / alpha.size), 8),
    }
    if count < minimum_expected_pixels:
        return {"status": "NOT_MEASURED", "reason": "insufficient_expected_visible_ink", **base_result}
    expected_error = np.max(np.abs(after - predicted), axis=2)[mask]
    baseline_error = contrast[mask]
    improvement = 1.0 - float(expected_error.mean() / max(baseline_error.mean(), 1e-6))
    matched = float(np.mean(expected_error <= np.maximum(baseline_error * .60, 6.0)))
    result = {"status": "PASS" if improvement >= .50 and matched >= .70 else "FAIL",
              "improvement": round(improvement, 6),
              "matched_fraction": round(matched, 6), **base_result}
    if check_outside:
        reference = outside_overlay or overlay
        outside = np.asarray(reference.convert("RGBA").resize(size, Image.Resampling.BOX)
                             .getchannel("A").filter(ImageFilter.MaxFilter(5))) == 0
        outside_error = (float(np.mean(np.max(np.abs(after - before), axis=2)[outside]))
                         if outside.any() else math.inf)
        result["outside_mean_abs_difference"] = round(outside_error, 6)
        if outside_error > 12:
            result["status"] = "FAIL"
    return result


def compare(base_path, final_path, timeline_path, renderer, frame_count, fps):
    """Paired decoded-frame evidence from the exact production RGBA renderer."""
    try:
        timeline_sha = hashlib.sha256(Path(timeline_path).read_bytes()).hexdigest()
        windows = []
        for index, window in enumerate(renderer.windows):
            words = _word_rows(renderer, index)
            windows.append({**window, "first_word_start": min((row["start"] for row in words),
                                                               default=float(window["start"]))})
        rows = sample_indices(windows, frame_count, fps, include_entrance=True)
        indices = [row["frame_index"] for row in rows]
        base = decoded.read_frames(base_path, indices)
        final = decoded.read_frames(final_path, indices)
        contract = _renderer_contract(renderer, frame_count, fps)
        for row in rows:
            n = row["frame_index"]
            timestamp = row["time"]
            overlay = renderer.frame_image(timestamp)
            frame_result = measure_frame(base[n], final[n], overlay)
            words = _word_rows(renderer, row["group_index"])
            active = [word for word in words if timestamp >= word["start"]]
            word_results = []
            for spec in (renderer.visible_word_specs(timestamp)
                         if hasattr(renderer, "visible_word_specs") else []):
                word_overlay = renderer.frame_image(timestamp, active_specs=[spec])
                word_result = measure_frame(base[n], final[n], word_overlay,
                                            outside_overlay=overlay, check_outside=False)
                word_results.append({"text": str(spec.get("text") or ""),
                                     "word_index": int(spec.get("word_index") or 0),
                                     **word_result})
            placement = (renderer.group_position(row["group_index"])
                         if hasattr(renderer, "group_position") else dict(signature.DEFAULT_POSITION))
            unmeasured_words = sum(item.get("status") == "NOT_MEASURED"
                                   for item in word_results)
            word_integrity = _word_integrity(word_results)
            row.update({**frame_result, "frame_index": n,
                        "decoded_timestamp": round(timestamp, 9),
                        "raw_words": words, "active_word_count": len(active),
                        "expected_visibility": {"phase": row.get("phase"),
                                                 "word_count": len(active),
                                                 "native_alpha_values": "recorded_per_frame"},
                        "caption_placement": placement, "word_results": word_results,
                        "word_integrity": "PASS" if not words else word_integrity,
                        "unmeasured_word_count": unmeasured_words})
            if row["status"] == "PASS" and row["word_integrity"] != "PASS":
                row["status"] = "FAIL"
        passed = sum(row["status"] == "PASS" for row in rows)
        return {"version": VERSION, "status": "PASS" if rows and passed == len(rows) else "FAIL",
                "checked_frames": len(rows), "detected_frames": passed, "changed_frames": passed,
                "checked_groups": len({row["group_index"] for row in rows}),
                "frames": rows, "timeline_sha256": timeline_sha,
                "video_stream_sha256": decoded.video_stream_sha256(final_path),
                "frame_clock": {"frame_count": int(frame_count), "fps": round(float(fps), 9)},
                "renderer_contract": contract, "renderer_contract_sha256": _contract_sha(contract),
                "method": "exact_cfr_frame_native_rgba_paired_composite",
                "note": "Sampled glyph evidence; not transcript fidelity or artistic acceptance."}
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        return {"version": VERSION, "status": "NOT_AVAILABLE", "checked_frames": 0,
                "reason": str(exc)[:180]}
    except Exception as exc:
        return {"version": VERSION, "status": "NOT_AVAILABLE", "checked_frames": 0,
                "reason": type(exc).__name__}


def verify_report(report, timeline_path, final_path):
    """A saved proof is usable only for exactly its timeline, clock and video."""
    if not isinstance(report, dict) or report.get("version") != VERSION or report.get("status") != "PASS":
        return {"version": VERSION, "status": "NOT_AVAILABLE", "reason": "native_paired_evidence_required"}
    rows = report.get("frames") or []
    groups = {row.get("group_index") for row in rows if isinstance(row, dict)}
    clock = report.get("frame_clock") or {}
    contract = report.get("renderer_contract") or {}
    if (not rows or len(rows) > MAX_SAMPLES or len(rows) != report.get("checked_frames") or
            len(rows) != report.get("detected_frames") or len(groups) > MAX_GROUPS or
            not isinstance(clock.get("frame_count"), int) or clock["frame_count"] < 1 or
            float(clock.get("fps") or 0) <= 0 or
            not isinstance(contract, dict) or contract.get("renderer_version") != signature.VERSION or
            report.get("renderer_contract_sha256") != _contract_sha(contract) or
            any(not isinstance(row, dict) or row.get("status") != "PASS" or
                type(row.get("frame_index")) is not int or
                not (0 <= row["frame_index"] < clock["frame_count"]) or
                abs(float(row.get("decoded_timestamp")) - row["frame_index"] / float(clock["fps"])) > 1e-6 or
                row.get("word_integrity") != "PASS" for row in rows)):
        return {"version": VERSION, "status": "FAIL", "reason": "incomplete_native_paired_evidence"}
    try:
        if hashlib.sha256(Path(timeline_path).read_bytes()).hexdigest() != report.get("timeline_sha256"):
            return {"version": VERSION, "status": "FAIL", "reason": "caption_timeline_changed"}
        if decoded.video_stream_sha256(final_path) != report.get("video_stream_sha256"):
            return {"version": VERSION, "status": "FAIL", "reason": "video_stream_changed"}
        actual_clock = decoded.frame_clock(final_path)
        if (actual_clock["frame_count"] != clock["frame_count"] or
                abs(actual_clock["fps"] - float(clock["fps"])) > .001 or
                actual_clock["width"] != 1080 or actual_clock["height"] != 1920):
            return {"version": VERSION, "status": "FAIL", "reason": "video_frame_clock_changed"}
    except Exception as exc:
        return {"version": VERSION, "status": "NOT_AVAILABLE", "reason": type(exc).__name__}
    return {**report, "verification": "timeline_clock_renderer_and_video_bound"}
