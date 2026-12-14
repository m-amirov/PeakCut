"""Small, dependency-free mechanical contracts for cinematic edits."""
import math
from pathlib import Path


def stream_duration(stream):
    if not stream:
        return None
    duration = None
    try:
        duration = float(stream.get("duration"))
    except (ValueError, TypeError):
        try:
            numerator, denominator = stream["time_base"].split("/")
            duration = float(stream["duration_ts"]) * float(numerator) / float(denominator)
        except (KeyError, ValueError, TypeError, ZeroDivisionError):
            duration = None
    if duration is None or not (math.isfinite(duration) and duration > 0):
        tags = stream.get("tags") if isinstance(stream, dict) else {}
        tagged = (tags or {}).get("DURATION") or (tags or {}).get("duration")
        if tagged:
            try:
                parts = str(tagged).split(":")
                if len(parts) == 3:
                    duration = float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
                else:
                    duration = float(tagged)
            except (TypeError, ValueError):
                duration = None
    return duration if duration is not None and math.isfinite(duration) and duration > 0 else None


def duration_matches(actual, target, tolerance):
    return actual is not None and math.isfinite(actual) and abs(actual - target) <= tolerance


def ass_dialogue_count(path):
    if not path or not Path(path).is_file():
        return 0
    return sum(1 for line in Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines()
               if line.lstrip().startswith("Dialogue:") and line.split(",", 9)[-1].strip())


def merge_speech_windows(windows, limit, gap=0.35, padding=0.08):
    """Keep natural intra-phrase gaps, but do not extend beyond the shot."""
    out = []
    for start, end in sorted(windows):
        start, end = max(0.0, start - padding), min(limit, end + padding)
        if end <= start:
            continue
        if out and start <= out[-1][1] + gap:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def _crop_axis_margin(position, size, visible_span):
    """Keep a small margin when the crop can afford it.

    A portrait crop may be narrower than a close-up face.  Requiring the old
    fixed margin in that case rejected an otherwise source-safe detection and
    sent Story rendering back to a stale scene anchor.  At the frame edge the
    available margin is naturally zero; the subject itself still has to fit.
    """
    try:
        position, size, visible_span = float(position), float(size), float(visible_span)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in (position, size, visible_span)) or size <= 0:
        return None
    room = max(0.0, (visible_span - size) / 2.0 - 0.002)
    edge_room = min(max(0.0, position), max(0.0, 1.0 - position - size))
    return max(0.0, min(max(0.012, size * 0.22), room, edge_room))


def _crop_geometry(width, height, output_width, output_height):
    aspect = output_width / output_height
    return (min(1.0, aspect * height / width),
            min(1.0, width / (aspect * height)))


def safe_face_center(boxes, width, height, output_width=1080, output_height=1920):
    """Conservative static crop for every sampled face box, not identity tracking.

    Return normalized source coordinates, or None when containment is not
    established. No movement or extra zoom may be added after this check.
    """
    if not boxes or width <= 0 or height <= 0:
        return None
    visible_w, visible_h = _crop_geometry(width, height, output_width, output_height)
    rects = []
    for box in boxes:
        try:
            x, y, w, h = (float(box[k]) for k in ("x", "y", "w", "h"))
        except (KeyError, TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in (x, y, w, h)) or min(x, y) < 0 or min(w, h) <= 0 or x+w > 1.001 or y+h > 1.001:
            return None
        # Headroom is reduced only when the portrait window or frame edge
        # leaves no room for the historical fixed reserve.
        mx = _crop_axis_margin(x, w, visible_w)
        my = _crop_axis_margin(y, h, visible_h)
        if mx is None or my is None:
            return None
        rects.append((max(0.0, x-mx), max(0.0, y-my), min(1.0, x+w+mx), min(1.0, y+h+my)))
    left, top = min(r[0] for r in rects), min(r[1] for r in rects)
    right, bottom = max(r[2] for r in rects), max(r[3] for r in rects)
    def origin(lo, hi, span):
        # Reserve a little extra space against scaling/chroma rounding.
        lower, upper = max(0.0, hi - span), min(lo, 1.0 - span)
        if lower > upper + 1e-9:
            return None
        return max(lower, min(upper, (lo+hi-span)/2))
    x, y = origin(left, right, visible_w), origin(top, bottom, visible_h)
    if x is None or y is None:
        return None
    return (x + visible_w/2, y + visible_h/2)


def static_crop_safe(points, center_x, center_y, source_width, source_height,
                     output_width=1080, output_height=1920):
    """Prove that one fixed crop contains every measured subject box.

    A centre inside the source bounds is not composition evidence: a subject
    can move across a portrait window while the centre remains valid.  This
    check mirrors the margins used by ``safe_face_center`` and the clamped
    FFmpeg crop origin, so static fallback is allowed only when all sampled
    boxes remain visible.
    """
    rows = [point for point in (points or [])
            if isinstance(point, dict) and isinstance(point.get("box"), dict)]
    if not rows or source_width <= 0 or source_height <= 0:
        return False
    try:
        center_x, center_y = float(center_x), float(center_y)
    except (TypeError, ValueError):
        return False
    if not all(math.isfinite(value) for value in (center_x, center_y)):
        return False
    visible_w, visible_h = _crop_geometry(source_width, source_height, output_width, output_height)
    left = max(0.0, min(1.0 - visible_w, center_x - visible_w / 2.0))
    top = max(0.0, min(1.0 - visible_h, center_y - visible_h / 2.0))
    right, bottom = left + visible_w, top + visible_h
    for point in rows:
        box = point["box"]
        try:
            x, y, w, h = (float(box[key]) for key in ("x", "y", "w", "h"))
        except (KeyError, TypeError, ValueError):
            return False
        if (not all(math.isfinite(value) for value in (x, y, w, h)) or
                w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > 1.001 or y + h > 1.001):
            return False
        margin_x = _crop_axis_margin(x, w, visible_w)
        margin_y = _crop_axis_margin(y, h, visible_h)
        if (margin_x is None or margin_y is None or x - margin_x < left - 1e-6 or
                y - margin_y < top - 1e-6 or x + w + margin_x > right + 1e-6 or
                y + h + margin_y > bottom + 1e-6):
            return False
    return True


def fit_crop_trajectory(points, source_width, source_height, output_width=1080, output_height=1920):
    """Shift tracked crop centres into the per-frame safe interval.

    Detection boxes remain source evidence; only the crop centre is adjusted.
    Returning ``None`` means at least one box cannot fit the requested output
    geometry, so callers retain their existing fail-closed fallback.
    """
    if source_width <= 0 or source_height <= 0:
        return None
    visible_w, visible_h = _crop_geometry(source_width, source_height, output_width, output_height)
    fitted = []
    for point in points or []:
        if not isinstance(point, dict) or not isinstance(point.get("box"), dict):
            return None
        box = point["box"]
        try:
            x, y, w, h = (float(box[key]) for key in ("x", "y", "w", "h"))
        except (KeyError, TypeError, ValueError):
            return None
        if (not all(math.isfinite(value) for value in (x, y, w, h)) or
                min(x, y, w, h) < 0 or x + w > 1.001 or y + h > 1.001):
            return None
        mx = _crop_axis_margin(x, w, visible_w)
        my = _crop_axis_margin(y, h, visible_h)
        if mx is None or my is None:
            return None
        low_x = max(visible_w / 2, x + w + mx - visible_w / 2)
        high_x = min(1.0 - visible_w / 2, x - mx + visible_w / 2)
        low_y = max(visible_h / 2, y + h + my - visible_h / 2)
        high_y = min(1.0 - visible_h / 2, y - my + visible_h / 2)
        if low_x > high_x + 1e-9 or low_y > high_y + 1e-9:
            return None
        row = dict(point)
        row["center_x"] = max(low_x, min(high_x, float(point.get("center_x") or x + w / 2)))
        row["center_y"] = max(low_y, min(high_y, float(point.get("center_y") or y + h / 2)))
        fitted.append(row)
    return fitted if fitted and trajectory_crop_safe(fitted, source_width, source_height, output_width, output_height) else None


def merge_tracking_boxes(observations, time_precision=3):
    """Build a conservative composition track from simultaneous detections.

    This is deliberately identity-agnostic: when two or more tracks are
    visible at the same sampled instant, their union is the subject box for
    that instant.  The caller may promote it to a crop only after the normal
    containment checks pass; otherwise the existing safe fallback remains.
    """
    grouped = {}
    for row in observations or []:
        if not isinstance(row, dict) or not isinstance(row.get("box"), dict):
            continue
        try:
            time_value = round(float(row["time"]), time_precision)
            x = float(row["box"]["x"])
            y = float(row["box"]["y"])
            width = float(row["box"]["w"])
            height = float(row["box"]["h"])
            confidence = float(row.get("confidence") or 0.0)
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(value) for value in (time_value, x, y, width, height, confidence)):
            continue
        if min(x, y, width, height) < 0 or x + width > 1.001 or y + height > 1.001:
            continue
        grouped.setdefault(time_value, []).append((x, y, width, height, confidence))
    merged = []
    for time_value in sorted(grouped):
        rows = grouped[time_value]
        left = min(row[0] for row in rows)
        top = min(row[1] for row in rows)
        right = max(row[0] + row[2] for row in rows)
        bottom = max(row[1] + row[3] for row in rows)
        merged.append({"time": time_value,
                       "box": {"x": round(left, 6), "y": round(top, 6),
                               "w": round(right - left, 6), "h": round(bottom - top, 6)},
                       "center_x": round((left + right) / 2, 6),
                       "center_y": round((top + bottom) / 2, 6),
                       "confidence": round(min(row[4] for row in rows), 6),
                       "track_count": len(rows)})
    return merged


def crop_filter(center_x, center_y, width=1080, height=1920):
    """FFmpeg normalized source centre -> clamped crop origin."""
    return (f"crop={width}:{height}:x='clip(in_w*{center_x:.8f}-out_w/2,0,in_w-out_w)'"
            f":y='clip(in_h*{center_y:.8f}-out_h/2,0,in_h-out_h)'")


def trajectory_crop_safe(points, source_width, source_height, output_width=1080, output_height=1920):
    """Check each tracked box against its own moving crop window."""
    rows = [point for point in (points or []) if isinstance(point, dict) and isinstance(point.get("box"), dict)]
    if not rows or source_width <= 0 or source_height <= 0:
        return False
    visible_w, visible_h = _crop_geometry(source_width, source_height, output_width, output_height)
    for point in rows:
        box = point["box"]
        try:
            x, y, w, h = (float(box[key]) for key in ("x", "y", "w", "h"))
            cx = float(point.get("center_x"))
            cy = float(point.get("center_y"))
        except (KeyError, TypeError, ValueError):
            return False
        if not all(math.isfinite(value) for value in (x, y, w, h, cx, cy)) or min(x, y, w, h) < 0:
            return False
        if x + w > 1.001 or y + h > 1.001:
            return False
        crop_cx = max(visible_w / 2, min(1.0 - visible_w / 2, cx))
        crop_cy = max(visible_h / 2, min(1.0 - visible_h / 2, cy))
        left, top = crop_cx - visible_w / 2, crop_cy - visible_h / 2
        right, bottom = left + visible_w, top + visible_h
        mx = _crop_axis_margin(x, w, visible_w)
        my = _crop_axis_margin(y, h, visible_h)
        if mx is None or my is None:
            return False
        if x - mx < left - 1e-6 or y - my < top - 1e-6 or x + w + mx > right + 1e-6 or y + h + my > bottom + 1e-6:
            return False
    return True


def crop_filter_trajectory(points, source_in=0.0, playback_speed=1.0, width=1080, height=1920):
    """Create a bounded FFmpeg crop window that follows a smoothed trajectory.

    ``points`` use source timestamps and normalized source coordinates.  The
    video chain has already applied playback speed, so the expression maps
    output time back to source time before interpolating between points.
    """
    # Render trajectories can be assembled from adjacent source scenes.  Their
    # endpoint and the next scene's boundary anchor may share a timestamp.  A
    # zero-length interpolation branch is not a real source interval; keep a
    # single boundary row, preferring the explicit hard-cut marker.
    deduped = {}
    for point in (points or []):
        if not isinstance(point, dict) or point.get("center_x") is None:
            continue
        try:
            timestamp = float(point.get("time"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(timestamp):
            continue
        key = round(timestamp, 6)
        previous = deduped.get(key)
        if previous is None or bool(point.get("cut_before")) or not bool(previous.get("cut_before")):
            deduped[key] = {**point, "time": timestamp}
    rows = sorted(deduped.values(), key=lambda point: float(point.get("time") or 0))
    if not rows:
        return crop_filter(0.5, 0.5, width, height)
    speed = max(0.01, float(playback_speed or 1.0))
    source_origin = float(source_in or 0.0)
    def expression(key):
        value = max(0.0, min(1.0, float(rows[-1].get(key) or 0.5)))
        intervals = []
        for index in range(len(rows) - 1):
            left, right = rows[index], rows[index + 1]
            t0 = max(0.0, (float(left.get("time") or source_origin) - source_origin) / speed)
            t1 = max(t0 + 0.001, (float(right.get("time") or source_origin) - source_origin) / speed)
            v0 = max(0.0, min(1.0, float(left.get(key) or 0.5)))
            v1 = max(0.0, min(1.0, float(right.get(key) or 0.5)))
            # A source shot boundary is a real editorial cut.  Do not pan
            # through the empty space between two independently analysed
            # shots; hold the previous crop until the boundary, then let the
            # next branch start at the new crop centre.
            if right.get("cut_before"):
                lerp = f"{v0:.8f}"
            else:
                lerp = f"({v0:.8f}+({v1:.8f}-{v0:.8f})*(t-{t0:.6f})/{t1-t0:.6f})"
            # Keep each interval as a flat branch. A deeply nested if() chain
            # is rejected by FFmpeg's expression parser for long trajectories.
            intervals.append(f"if(gte(t,{t0:.6f})*lt(t,{t1:.6f}),{lerp},0)")
        first = max(0.0, min(1.0, float(rows[0].get(key) or 0.5)))
        first_time = max(0.0, (float(rows[0].get("time") or source_origin) - source_origin) / speed)
        last_time = max(0.0, (float(rows[-1].get("time") or source_origin) - source_origin) / speed)
        intervals.append(f"if(gte(t,{last_time:.6f}),{value:.8f},0)")
        return f"if(lt(t,{first_time:.6f}),{first:.8f},{'+'.join(intervals)})"
    return (f"crop={width}:{height}:x='clip(in_w*{expression('center_x')}-out_w/2,0,in_w-out_w)'"
            f":y='clip(in_h*{expression('center_y')}-out_h/2,0,in_h-out_h)'")


# All branches entering concat/acrossfade use identical PCM geometry and a
# sample-count clock. In particular, a 22050 Hz source and a 44100 Hz silent
# segment must not keep incompatible timestamps through FFmpeg negotiation.
AUDIO_RATE = 48000


def canonical_audio():
    return "aresample=48000,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,asetpts=N/SR/TB"


def fit_audio_segment(duration):
    samples = max(1, round(float(duration) * AUDIO_RATE))
    # Silence is intentional outside retained speech; fit individual segments
    # before concat, not the finished mix. Never mask a truncated music track.
    return f"apad=whole_len={samples},atrim=end_sample={samples},asetpts=N/SR/TB"


def normalized_audio():
    # loudnorm's dynamic mode works at 192 kHz. Explicitly establish its
    # input sample rate and clock after concat/amix/acrossfade: implicit
    # negotiation can otherwise consume samples at the wrong rate.  The
    # limiter is part of the production graph, not a separate quality gate:
    # Keep the limiter's automatic makeup gain disabled.  With the default
    # level=true FFmpeg can restore peaks to 0 dBFS after limiting, so a
    # nominal -1 dB limit does not survive into the decoded AAC file.
    return ("aresample=192000,aformat=sample_fmts=dbl:sample_rates=192000:channel_layouts=stereo,"
            "asettb=1/192000,asetpts=N,loudnorm=I=-14:TP=-1.0:print_format=none,"
            "alimiter=level=false:limit=-1dB,"
            + canonical_audio() + ",asettb=1/48000,asetpts=N")


def speech_audio():
    """Normalize an auditable dialogue stem before it enters the final mix."""
    return ("aresample=192000,aformat=sample_fmts=dbl:sample_rates=192000:channel_layouts=stereo,"
            "asettb=1/192000,asetpts=N,loudnorm=I=-17:TP=-1.5:print_format=none,"
            "alimiter=limit=-1dB," + canonical_audio())
