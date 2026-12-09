"""Local, experimental visual direction for new adaptive Cinematic Stories.

Profile values are editorial hypotheses, not measurements of reference videos.
Do not modify the source timeline, crop trajectory, audio or caption policy.
"""
from __future__ import annotations

import math

from . import visual_finishing

VERSION = "reference-visual-v1"
LEGACY = "legacy"
REFERENCE_STATUS = "REFERENCE_SAMPLE_OBSERVED_PARAMETERS_UNCALIBRATED"
NARRATIVE_FOCUS_VERSION = "narrative-focus-v1"

# Maximum grade deltas and punch-in amplitude at 100% intensity.
# These intentionally preserve highlight/shadow detail better than strong LUTs.
_STYLES = {
    "neutral": (0.055, -0.025, 0.000, 0.040),
    "meme_comedy": (0.075, 0.035, 0.004, 0.085),
    "clever_reveal": (0.090, -0.025, -0.004, 0.070),
    "emotional_drama": (0.035, -0.055, 0.004, 0.035),
    "aura_phonk": (0.115, 0.065, -0.012, 0.080),
    "action_hype": (0.095, 0.035, -0.005, 0.065),
    "dark_cinematic": (0.100, -0.100, -0.018, 0.045),
    "film_look": (0.045, -0.020, 0.000, 0.030),
}


def _number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _level(options):
    v = _number(options.get("effects_intensity_percent"))
    return min(1.0, max(0.0, (v or 0.0) / 100.0))


def narrative_focus(segment):
    """Map existing semantic evidence to a bounded framing intent."""
    role = str(segment.get("visual_subject_role") or "").strip().lower()
    visual_role = str(segment.get("visual_role") or segment.get("phase") or "").strip().lower()
    if role == "action_or_object":
        return "payoff" if visual_role in {"climax", "payoff", "resolution"} else "reveal"
    if role == "listener_reaction":
        return "reaction"
    if role == "speaking_subject":
        return "dialogue"
    if visual_role in {"climax", "payoff", "resolution"}:
        return "payoff"
    if visual_role in {"build", "escalation"}:
        return "dialogue"
    return "setup"


def framing_policy(segment):
    """Describe shot scale and whether camera motion has an editorial cue."""
    focus = narrative_focus(segment)
    return {
        "version": NARRATIVE_FOCUS_VERSION,
        "focus": focus,
        "scale": {"setup": "context", "dialogue": "natural", "reaction": "close",
                   "reveal": "emphasis", "payoff": "expressive_safe"}[focus],
        "camera_motion": ("allowed_only_with_measured_containment"
                          if focus in {"reaction", "reveal", "payoff"}
                          else "off_without_measured_necessity"),
    }


def profile_for_plan(plan, options):
    if (options.get("visual_editing_policy") not in {VERSION, visual_finishing.POLICY}
            or options.get("product_profile") != "cinematic-story-v3"
            or options.get("edit_mode") != "cinematic_story"
            or options.get("duration_mode") != "adaptive"
            or plan.get("product_profile") != "cinematic-story-v3"
            or plan.get("active_speaker_vertical_required")):
        return None
    preset = options.get("visual_preset")
    source = "conservative_default"
    name = "neutral"
    if preset == "off":
        source = "user_preset_off"
    elif preset in {"emotional", "phonk_aura", "dark_cinematic", "film_look"}:
        name = {"emotional": "emotional_drama", "phonk_aura": "aura_phonk",
                "dark_cinematic": "dark_cinematic", "film_look": "film_look"}[preset]
        source = "explicit_visual_preset"
    else:
        editorial = plan.get("editing_profile") or {}
        if isinstance(editorial, dict) and editorial.get("version") == "profile-aware-editing-v1":
            candidate = {"reaction_dialogue": "meme_comedy",
                         "reveal_dialogue": "clever_reveal",
                         "reversal_dialogue": "clever_reveal",
                         "emotional": "emotional_drama", "aura": "aura_phonk"}.get(editorial.get("name"))
            if candidate:
                name, source = candidate, "existing_editorial_profile_proxy"
    return {"version": options["visual_editing_policy"], "name": name, "origin": source,
            "reference_evidence": (visual_finishing.EVIDENCE if options["visual_editing_policy"] == visual_finishing.POLICY
                                   else REFERENCE_STATUS), "artistic_acceptance": "NOT_RUN",
            "intensity_percent": round(_level(options) * 100),
            "enabled": preset != "off" and _level(options) > 0,
            "new_paid_ai_calls": 0}


def segment_grade(profile, options, segment):
    if not (profile["enabled"] and options.get("color_grading")
            and options.get("effect_color_grading")):
        return 1.0, 1.0, 0.0
    contrast, saturation, brightness, _ = _STYLES[profile["name"]]
    # Keep speaking faces and narrative context more natural.
    role = segment.get("visual_subject_role")
    weight = 0.65 if role in {"speaking_subject", "narrative_context"} else 1.0
    if narrative_focus(segment) == "setup":
        weight *= 0.85
    level = _level(options) * weight
    return 1 + contrast * level, 1 + saturation * level, brightness * level


def zoom_reserve(segment, trajectory, render_trajectory, width, height, amplitude):
    """Check all measured subject boxes against all rendered crop centres.

    The envelope is deliberately stricter than checking each point alone:
    intermediate crop interpolation and reduced trajectories cannot introduce
    a centre outside the checked range. This remains sampled evidence, not
    proof of continuous identity or containment in unobserved frames.
    """
    width, height, amplitude = map(_number, (width, height, amplitude))
    start, end = map(_number, (segment.get("source_in"), segment.get("source_out")))
    if (width is None or height is None or min(width, height) <= 0
            or amplitude is None or not 0 < amplitude <= 0.09
            or start is None or end is None or end <= start
            or not isinstance(trajectory, list) or len(trajectory) < 3
            or not render_trajectory):
        return False
    vw = min(1.0, (1080 / 1920) * height / width)
    vh = min(1.0, width / ((1080 / 1920) * height))
    times, boxes, centres = [], [], []
    for point in trajectory:
        if not isinstance(point, dict) or not isinstance(point.get("box"), dict):
            return False
        t = _number(point.get("time"))
        box = tuple(_number(point["box"].get(k)) for k in ("x", "y", "w", "h"))
        if t is None or any(v is None for v in box):
            return False
        x, y, w, h = box
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > 1 or y + h > 1:
            return False
        times.append(t)
        boxes.append((x, y, x + w, y + h))
    times.sort()
    if (times[0] > start + 0.25 or times[-1] < end - 0.25
            or times[0] < start - 0.25 or times[-1] > end + 0.25
            or any(b - a > 0.5 for a, b in zip(times, times[1:]))):
        return False
    for point in render_trajectory:
        if not isinstance(point, dict):
            return False
        cx, cy = map(_number, (point.get("center_x"), point.get("center_y")))
        if cx is None or cy is None or not (0 <= cx <= 1 and 0 <= cy <= 1):
            return False
        centres.append((max(vw / 2, min(1 - vw / 2, cx)),
                        max(vh / 2, min(1 - vh / 2, cy))))
    half_w, half_h = vw / (2 * (1 + amplitude)), vh / (2 * (1 + amplitude))
    # Extra margin for chroma rounding and the subject's immediate surroundings.
    mx, my = 0.012 * vw + 0.002, 0.012 * vh + 0.002
    left = max(cx for cx, _ in centres) - half_w + mx
    right = min(cx for cx, _ in centres) + half_w - mx
    top = max(cy for _, cy in centres) - half_h + my
    bottom = min(cy for _, cy in centres) + half_h - my
    return all(x >= left and y >= top and r <= right and b <= bottom for x, y, r, b in boxes)


def _aligned_marker(plan, segment, music_available):
    if not music_available or plan.get("beat_sync") is not True:
        return False
    if plan.get("sync_mode") not in {"beats", "accents-fallback"}:
        return False
    confidence = _number(plan.get("rhythm_confidence"))
    start = _number(segment.get("timeline_in"))
    marker = _number(segment.get("music_beat_reference"))
    offset = _number(plan.get("music_offset"))
    error = _number(segment.get("sync_error_frames"))
    if any(v is None for v in (confidence, start, marker, offset, error)):
        return False
    return (confidence >= 0.50 and start >= 0.5 and marker >= offset
            and segment.get("sync_point_type") == "hard_cut"
            and abs(error) <= 1 and abs(marker - offset - start) <= 1 / 30 + 0.001)


def segment_effects(profile, plan, segment, options, *, trajectory, render_trajectory,
                    width, height, fps, base_crop_safe, music_available):
    """Return post-crop filters and honest per-segment decisions."""
    focus_policy = framing_policy(segment)
    row = {"profile": profile["name"], "role": segment.get("visual_subject_role"),
           "narrative_focus": focus_policy["focus"], "framing_policy": focus_policy,
           "reference_evidence": REFERENCE_STATUS, "planned_filters": [],
           "micro_zoom": "SKIPPED_DISABLED", "music_accents": "SKIPPED_DISABLED"}
    if not profile["enabled"]:
        return "null", row
    level = _level(options)
    role = segment.get("visual_subject_role")
    start, end = map(_number, (segment.get("timeline_in"), segment.get("timeline_out")))
    duration = end - start if start is not None and end is not None else 0
    frames = max(1, round(duration * fps))
    stored_frames = _number(segment.get("output_duration_frames"))
    if stored_frames is not None and stored_frames >= 1:
        frames = int(stored_frames)
    filters = []
    if (options.get("effect_micro_zoom") and options.get("dynamic_zoom") and
            focus_policy["focus"] in {"reaction", "reveal", "payoff"}):
        amplitude = _STYLES[profile["name"]][3] * level
        if profile["name"] == "neutral" and role != "listener_reaction":
            amplitude *= 0.5
        if role not in {"speaking_subject", "listener_reaction"} or duration < 0.8:
            row["micro_zoom"] = "SKIPPED_NO_EDITORIAL_CUE"
        elif not base_crop_safe or not zoom_reserve(segment, trajectory, render_trajectory,
                                                   width, height, amplitude):
            row["micro_zoom"] = "SKIPPED_NO_SAMPLED_COMPOSITION_RESERVE"
        else:
            # One output frame per input frame, same FPS and timeline clock.
            if profile["version"] == visual_finishing.POLICY:
                curve = f"(1-cos(PI*min(on/{max(1, round((frames-1)*.65))},1)))/2"
            else:
                curve = f"sin(PI*min(on/{max(1, frames-1)},1))"
            filters.append(
                f"zoompan=z='1+{amplitude:.4f}*{curve}'"
                f":x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s=1080x1920:fps={fps},"
                f"settb=1/{fps},setpts=N")
            row["micro_zoom"] = "PLANNED_SAMPLED_RESERVE"
            row["planned_filters"].append("smooth_punch_in")
            row["zoom_max"] = round(1 + amplitude, 4)
    elif options.get("effect_micro_zoom") and options.get("dynamic_zoom"):
        row["micro_zoom"] = "SKIPPED_NARRATIVE_FOCUS_NO_CAMERA_MOTION"
    if options.get("effect_music_accents") and profile["version"] != visual_finishing.POLICY:
        if (profile["name"] in {"aura_phonk", "action_hype"} and role == "action_or_object"
                and not segment.get("required_dialogue_unit_ids")
                and duration >= 0.6 and _aligned_marker(plan, segment, music_available)):
            strength = 0.018 * level
            filters.append(f"eq=brightness='{strength:.4f}*max(0,1-t/0.18)':eval=frame")
            row["music_accents"] = "PLANNED_CUT_MARKER_ACCENT"
            row["planned_filters"].append("subtle_music_marker_lift")
            row["music_marker_evidence"] = "existing_planner_marker_not_independent_audio_verification"
        else:
            row["music_accents"] = "SKIPPED_NO_ELIGIBLE_ALIGNED_MARKER"
    return ",".join(filters) or "null", row


def drop_inline_effects(filter_graph, replacements, effects_rows, light_video, reason="SKIPPED_INLINE_GRAPH_BUDGET"):
    """Drop optional effects only, before a Windows inline graph crop fallback."""
    for segment_index, optional_graph in replacements:
        suffix = f",{light_video},setsar=1[v{segment_index}]"
        original = f",{optional_graph}{suffix}"
        if filter_graph.count(original) != 1:
            continue
        filter_graph = filter_graph.replace(original, suffix, 1)
        row = effects_rows[segment_index]
        visual = row["visual_editing"]
        visual["planned_filters"] = []
        visual.pop("zoom_max", None)
        visual.pop("music_marker_evidence", None)
        for key in ("micro_zoom", "music_accents"):
            if str(visual.get(key, "")).startswith("PLANNED_"):
                visual[key] = row[key] = reason
        finishing = visual.get("finishing")
        if isinstance(finishing, dict):
            finishing["planned_filters"] = []
            finishing.pop("grade", None)
            finishing["fallback_reason"] = reason
            for key in ("semantic_impact", "music_accents"):
                if str(finishing.get(key, "")).startswith("PLANNED_"):
                    finishing[key] = reason
    return filter_graph
