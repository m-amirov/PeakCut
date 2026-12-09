"""Reference-informed finishing, using cached shot features, not a copied LUT.

All controls are bounded editorial hypotheses. No source frames, dialogue,
caption clock or selected intervals are changed. No additional decode or AI.
"""
from __future__ import annotations

import math

POLICY = "reference-visual-v1.1"
EVIDENCE = "FOUR_REFERENCE_MP4S_OBSERVED_SOURCE_MATCHED_CALIBRATION_NOT_RUN"
CLIMAX_MONTAGE_VERSION = "climax-montage-v1"
PEAK_ROLES = {"climax", "payoff", "resolution"}
# Cool shadow / warm highlight bias; deliberately not fitted to output luma.
_PALETTE = {
    "neutral": (0.012, 0.015), "meme_comedy": (0.008, 0.010),
    "clever_reveal": (0.022, 0.018), "emotional_drama": (0.008, 0.022),
    "aura_phonk": (0.028, 0.012), "action_hype": (0.024, 0.012),
    "dark_cinematic": (0.022, 0.012), "film_look": (0.010, 0.018),
}


def number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError, OverflowError):
        return None


def scene_features(shot):
    """Only reuse the source-bound scene analyzer's numeric features."""
    result = {}
    for key in ("brightness", "sharpness", "motion_intensity"):
        v = number(shot.get(key))
        if v is not None and 0 <= v <= (130050 if key == "sharpness" else 1):
            result[key] = v
    return {"origin": "cached_scene_proxy", **result} if result else {}


def _features(segment):
    raw = segment.get("visual_source_features")
    if not isinstance(raw, dict) or raw.get("origin") != "cached_scene_proxy":
        return {}
    return scene_features(raw)


def _level(options):
    return min(1.0, max(0.0, (number(options.get("effects_intensity_percent")) or 0) / 100))


def _eligible_impact(plan, seg):
    """Only an existing, late, non-dialogue semantic cut; never invent montage."""
    if seg.get("visual_role") not in PEAK_ROLES or seg.get("visual_subject_role") != "action_or_object":
        return False
    evidence = seg.get("visual_subject_evidence")
    if not isinstance(evidence, dict) or evidence.get("dialogue_active") is not False:
        return False
    if seg.get("required_dialogue_unit_ids"):
        return False
    transition = seg.get("transition") or {}
    if not isinstance(transition, dict) or number(transition.get("duration")) != 0:
        return False
    start, end, a, b, total = map(number, (seg.get("timeline_in"), seg.get("timeline_out"),
                                         seg.get("source_in"), seg.get("source_out"), plan.get("total_duration")))
    if any(v is None for v in (start, end, a, b, total)):
        return False
    if not (total >= 1 and total * .55 <= start < end <= total + .04 and end - start >= .8 and 0 <= a < b):
        return False
    units = plan.get("semantic_dialogue_units")
    if not isinstance(units, list):
        return False
    for unit in units:
        if not isinstance(unit, dict):
            return False
        x, y = number(unit.get("start")), number(unit.get("end"))
        if x is None or y is None or x < 0 or y <= x or (x < b and y > a):
            return False
    return True


def choose_impact(plan, profile, options):
    """At most one accent per clip; emotional and neutral edits do not force one."""
    if (not profile.get("enabled") or _level(options) < .20
            or not options.get("effect_transitions")
            or profile.get("name") not in {"clever_reveal", "aura_phonk", "action_hype", "meme_comedy"}):
        return None
    candidates = [(i, s) for i, s in enumerate(plan.get("segments") or [])
                  if isinstance(s, dict) and _eligible_impact(plan, s)]
    return max(candidates, key=lambda x: ({"payoff": 3, "climax": 2, "resolution": 1}[x[1]["visual_role"]],
                                           number(x[1]["timeline_in"]), x[0]))[0] if candidates else None


def choose_climax_montage(plan, options):
    """Select an existing, source-bound ending sequence; never invent shots.

    The feature is opt-in.  A selected sequence is only a plan annotation: the
    renderer keeps the existing intervals and cuts, so no frame, dialogue unit
    or audio clock is duplicated or shortened.
    """
    if not bool(options.get("climax_montage_enabled")):
        return {"version": CLIMAX_MONTAGE_VERSION, "status": "DISABLED",
                "segment_indices": [], "music_sync": "NOT_PROVEN"}
    segments = plan.get("segments") or []
    total = number(plan.get("total_duration"))
    if total is None or total < 1:
        return {"version": CLIMAX_MONTAGE_VERSION, "status": "NO_ELIGIBLE_SOURCE_SEQUENCE",
                "segment_indices": [], "music_sync": "NOT_PROVEN"}
    candidates = []
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict) or segment.get("visual_role") not in PEAK_ROLES:
            continue
        evidence = segment.get("visual_subject_evidence")
        if (segment.get("visual_subject_role") not in {"action_or_object", "listener_reaction"} or
                not isinstance(evidence, dict) or evidence.get("dialogue_active") is not False or
                segment.get("required_dialogue_unit_ids")):
            continue
        start, end, source_start, source_end = map(number, (segment.get("timeline_in"),
                                                             segment.get("timeline_out"),
                                                             segment.get("source_in"),
                                                             segment.get("source_out")))
        if (None in (start, end, source_start, source_end) or start < total * .60 or
                end <= start or end - start < .25 or source_end <= source_start):
            continue
        candidates.append((index, segment, start, end))
    # Only use a short late run from one existing scene/event.  This prevents
    # unrelated late shots from being presented as a climax montage.
    groups = []
    for item in candidates:
        index, segment, start, end = item
        # Source scene is the stable relation for dialogue gaps and object
        # inserts; event IDs may legitimately differ between adjacent shots.
        related = str(segment.get("source_id") or segment.get("event_id") or "").split("::", 1)[0]
        if groups and groups[-1]["related"] == related and index == groups[-1]["last_index"] + 1 and start <= groups[-1]["end"] + .08:
            groups[-1]["items"].append(item)
            groups[-1]["last_index"] = index
            groups[-1]["end"] = end
        else:
            groups.append({"related": related, "items": [item], "last_index": index, "end": end})
    eligible = []
    for group in groups:
        items = group["items"]
        duration = group["end"] - items[0][2]
        source_ids = [str(item[1].get("source_id") or "") for item in items]
        if (len(items) >= 2 and 2.0 <= duration <= 5.0 and len(source_ids) == len(set(source_ids))):
            eligible.append((items, duration))
    if not eligible:
        return {"version": CLIMAX_MONTAGE_VERSION, "status": "NO_ELIGIBLE_SOURCE_SEQUENCE",
                "segment_indices": [], "music_sync": "NOT_PROVEN",
                "reason": "late related non-dialogue source intervals did not form a unique 2-5 second run"}
    items, duration = max(eligible, key=lambda pair: (pair[0][-1][2], pair[1]))
    return {"version": CLIMAX_MONTAGE_VERSION, "status": "ELIGIBLE_EXISTING_SEQUENCE",
            "segment_indices": [item[0] for item in items],
            "source_ids": [str(item[1].get("source_id") or "") for item in items],
            "timeline_in": round(items[0][2], 6), "timeline_out": round(items[-1][3], 6),
            "duration": round(duration, 6), "music_sync": "NOT_PROVEN",
            "effect_contract": "reuse_v1.1_effects_only", "source_contract": "existing_unique_source_intervals"}


def finishing(profile, options, segment, grade, *, index, impact_index, music_aligned=False):
    """Return an optional post-crop graph fragment and trace, before captions.

    The bloom uses a downscaled highlight-only luma mask, not a blurred frame
    overlay. The fragment may contain internal FFmpeg labels unique per shot.
    """
    row = {"evidence": EVIDENCE, "planned_filters": [], "source_features": _features(segment),
           "semantic_impact": "SKIPPED_NO_ELIGIBLE_CUE", "music_accents": "SKIPPED_NO_ELIGIBLE_ALIGNED_MARKER"}
    if not profile.get("enabled"):
        return "null", row
    level = _level(options)
    role = segment.get("visual_subject_role")
    face = role in {"speaking_subject", "listener_reaction"}
    weight = .65 if face else .85 if role == "narrative_context" else 1.0
    l = level * weight
    features = row["source_features"]
    brightness = features.get("brightness")
    sharpness = features.get("sharpness")
    motion = features.get("motion_intensity")
    filters = []
    if options.get("color_grading") and options.get("effect_color_grading"):
        contrast, saturation, lift = grade
        # Contrast in FFmpeg is centered around mid-grey: positive contrast
        # clips near-black detail even when mean exposure looks acceptable.
        # The four reference stress tests exposed this on darker portrait crops.
        gamma = 1.0
        if brightness is None:
            contrast = min(1.0, contrast)
            lift = max(0, lift * .5)
        elif brightness < .38:
            contrast = min(1.0, contrast)
            lift = max(0, lift, .008 * l)
            gamma = 1 + .10 * l * min(1, (.38 - brightness) / .28)
        elif brightness > .62:
            contrast = min(1.0, contrast)
            lift = min(0, lift)
            gamma = 1 - .06 * l * min(1, (brightness - .62) / .25)
        else:
            contrast = min(1.035, contrast)
            lift = max(lift, .45 * max(0, contrast - 1))
        filters.append(f"eq=contrast={contrast:.4f}:saturation={saturation:.4f}:brightness={lift:.4f}:gamma={gamma:.4f}:gamma_weight=0.75")
        row["planned_filters"].append("exposure_guarded_grade")
        row["grade"] = [round(v, 4) for v in (contrast, saturation, lift, gamma)]
        if brightness is not None and .38 <= brightness <= .70:
            cool, warm = _PALETTE.get(profile["name"], _PALETTE["neutral"])
            filters.append(f"colorbalance=rs={-cool*l:.4f}:bs={cool*l:.4f}:rh={warm*l:.4f}:bh={-warm*l*.6:.4f}:pl=1,format=yuv420p")
            row["planned_filters"].append("cool_shadows_warm_highlights")
        # Avoid sharpening very dark, already sharp or unmeasured footage.
        if sharpness is not None and brightness is not None and .30 <= brightness <= .75 and 25 <= sharpness <= 450:
            strength = .32 * l * max(.15, 1 - sharpness / 500)
            if strength >= .01:
                filters.append(f"unsharp=lx=5:ly=5:la={strength:.4f}:ca=0")
                row["planned_filters"].append("bounded_luma_detail")
    if impact_index is not None and index == impact_index and options.get("effect_transitions"):
        # A single slow decay; no white frame, repeated strobe or duration change.
        strength = .035 * level
        if brightness is not None and .12 <= brightness <= .65:
            # Keep highlight bloom weak and local: only above code value 196.
            k = .50 * level
            label = f"ve11_{index}"
            filters.append(f"format=yuv420p,split=2[{label}a][{label}b];[{label}b]scale=270:480:flags=area,"
                           f"lutyuv=y='max(0,val-196)*{k:.4f}':u=128:v=128,gblur=sigma=3:steps=1:planes=1,"
                           f"scale=1080:1920:flags=bilinear[{label}h];[{label}a][{label}h]"
                           "blend=c0_expr='A+(max(0,235-A))*B/235':c1_expr=A:c2_expr=A:shortest=1")
            row["planned_filters"].append("highlight_luma_bloom")
            if level >= .5 and motion is not None and motion >= .10:
                filters.append("tmix=frames=2:weights='7 1':enable='lt(t,0.18)'")
                row["planned_filters"].append("two_frame_motion_blend")
            filters.append(f"eq=brightness='{strength:.4f}*max(0,1-t/0.45)':eval=frame")
            row["planned_filters"].append("single_semantic_light_lift")
            row["semantic_impact"] = "PLANNED_EXISTING_SEMANTIC_CUT"
            if music_aligned and options.get("effect_music_accents"):
                row["music_accents"] = "PLANNED_CUT_MARKER_ACCENT"
        else:
            row["semantic_impact"] = "SKIPPED_EXPOSURE_UNKNOWN_OR_EXTREME"
    if filters:
        # Framesync and timeline-enabled tmix can change the negotiated clock.
        # Reassert the Story clock; no frame duplication or dropping.
        filters.append("settb=1/30,setpts=N")
    return ",".join(filters) or "null", row
