"""V2 editorial preference over existing optional, measured silent variants.

No new source intervals, speech trimming, hard gates or solver states. Scores
are preferences, not evidence of comedy, a reaction, or viewer satisfaction.
"""
from __future__ import annotations

import math
from bisect import bisect_right

from . import editing_profile

VERSION = "narrative-pacing-v2"
# Output seconds, not source seconds. Conservative editorial ranges.
_RANGES = {
    "neutral": (0.35, 0.65),
    "reaction_dialogue": (0.60, 1.10),
    "reveal_dialogue": (0.45, 0.85),
    "reversal_dialogue": (0.45, 0.75),
    "debate_dialogue": (0.40, 0.70),
    "emotional": (0.65, 1.20),
    "aura": (0.25, 0.55),
}


def _bounds(row, left, right):
    try:
        a, b = float(row[left]), float(row[right])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    return (a, b) if math.isfinite(a) and math.isfinite(b) and 0 <= a < b else None


def build_context(blocks, options, assess_dialogue, speed=1.0):
    if (options.get("profile_editing_policy") != editing_profile.PACING_POLICY or
            options.get("product_profile") != "cinematic-story-v3" or
            options.get("edit_mode") != "cinematic_story" or
            options.get("duration_mode") != "adaptive"):
        return {}
    units = {}
    for block in blocks:
        for unit in block.get("dialogue_units") or []:
            bounds = _bounds(unit, "start", "end")
            uid = str(unit.get("id") or "")
            if uid and bounds and unit.get("complete") is True and str(unit.get("text") or "").strip():
                units.setdefault(uid, {**unit, "start": bounds[0], "end": bounds[1]})
    ordered = sorted(units.values(), key=lambda unit: (unit["start"], unit["end"], str(unit["id"])))
    if not ordered:
        return {}
    name, origin, patterns = editing_profile.classify(ordered, options, assess_dialogue)
    # Precompute once per candidate conversation, not once per variant.
    by_end = sorted(ordered, key=lambda unit: unit["end"])
    ends = [unit["end"] for unit in by_end]
    by_start = sorted(ordered, key=lambda unit: unit["start"])
    starts = [unit["start"] for unit in by_start]
    cues = {str(unit["id"]): set(assess_dialogue([unit["text"]]).get("cues") or [])
            for unit in ordered}
    gaps = {}
    for block in blocks:
        if block.get("block_type") != "visual_interlude" or block.get("dialogue_units"):
            continue
        if not block.get("safe_interlude_evidence"):
            continue
        bounds = _bounds(block, "source_start", "source_end")
        if not bounds:
            continue
        left, right = bounds
        i = bisect_right(ends, left + 0.001) - 1
        if i < 0:
            continue
        prior = by_end[i]
        j = bisect_right(starts, left + 0.001)
        following = by_start[j] if j < len(by_start) else None
        # A long unrelated gap is never a reaction. Only the verified prefix
        # immediately after a complete utterance earns a pacing preference.
        adjacent = -0.001 <= left - prior["end"] <= 0.15
        local_name = name
        if name in {"reaction_dialogue", "reveal_dialogue", "reversal_dialogue", "debate_dialogue"}:
            prior_cues = cues.get(str(prior["id"]), set())
            next_cues = cues.get(str(following["id"]), set()) if following else set()
            if not (prior_cues & {"turn", "reveal", "reaction", "dilemma"} or "reaction" in next_cues):
                local_name = "neutral"
        gaps[str(block.get("id"))] = {
            "profile": local_name, "profile_origin": origin,
            "anchor_unit_id": str(prior["id"]), "anchor_end": prior["end"],
            "following_unit_id": str(following["id"]) if following else None,
            "adjacent": adjacent, "block_start": left, "block_end": right,
        }
    return {"version": VERSION, "profile": name, "profile_origin": origin,
            "patterns": sorted(patterns), "speed": max(0.01, float(speed)), "gaps": gaps}


def preference(variant, block, context, speech_free_proven):
    """Replace only the optional VAD-gap score with a bounded rhythm score."""
    if (not context or not variant.get("eligible") or variant.get("required_dialogue_unit_ids") or
            variant.get("variant_kind") != "visual_interlude"):
        return None
    gap = context["gaps"].get(str(block.get("id")))
    if not gap:
        return None
    ranges = []
    for row in variant.get("source_intervals") or []:
        bounds = _bounds(row, "source_in", "source_out")
        if (not bounds or bounds[0] < gap["block_start"] - 0.001 or bounds[1] > gap["block_end"] + 0.001 or
                not speech_free_proven(row.get("dialogue_boundary_evidence"), *bounds)):
            return None
        ranges.append(bounds)
    if not ranges:
        return None
    ranges.sort()
    duration = sum(b - a for a, b in ranges) / context["speed"]
    contiguous = all(-0.001 <= b[0] - a[1] <= 0.001 for a, b in zip(ranges, ranges[1:]))
    attached = gap["adjacent"] and contiguous and abs(ranges[0][0] - gap["block_start"]) <= 0.001
    low, high = _RANGES[gap["profile"]]
    if attached:
        # A useful pause beats an arbitrarily tiny or excessive hold. Small
        # visual quality preference remains, never a face/identity requirement.
        visual = min(3.0, max(0.0, float((variant.get("story_visual_quality") or {}).get("score") or 0)))
        if duration < low:
            score = 1.05 * duration / low
        elif duration <= high:
            score = 1.15
        else:
            score = 1.15 - 2.0 * (duration - high)
        score += visual * 0.10
    else:
        score = -0.5 - duration
    return {**gap, "version": VERSION, "output_seconds": round(duration, 3),
            "preferred_output_seconds": [low, high], "attached_verified_prefix": attached,
            "score": round(max(-2.5, min(1.5, score)), 6),
            "evidence": "existing_explicit_vad_safe_interval", "artistic_acceptance": "NOT_RUN"}


def report(plan):
    """Report only selected variants plus actual rendered duration per block."""
    timeline = plan.get("semantic_timeline") or {}
    ids = {str(row.get("variant_id")) for row in timeline.get("source_intervals") or [] if row.get("variant_id")}
    rows = []
    actual = {}
    for segment in plan.get("segments") or []:
        bounds = _bounds(segment, "timeline_in", "timeline_out")
        if bounds:
            bid = str(segment.get("semantic_block_id") or "")
            actual[bid] = actual.get(bid, 0.0) + bounds[1] - bounds[0]
    count = 0
    for block in plan.get("semantic_block_capacity_variants") or []:
        for variant in block.get("variants") or []:
            preference = variant.get("narrative_pacing")
            if not isinstance(preference, dict):
                continue
            count += 1
            if str(variant.get("variant_id")) in ids:
                bid = str(variant.get("block_id") or block.get("block_id"))
                rows.append({**preference, "variant_id": variant["variant_id"], "block_id": bid,
                             "actual_output_seconds_for_block": round(actual.get(bid, 0.0), 3)})
    return {"version": VERSION, "status": "RANKED_VERIFIED_PAUSES" if count else "NO_ELIGIBLE_PACING_VARIANTS",
            "scored_variant_count": count, "selected_pause_variants": rows,
            "scope": "local_story_solver_optional_vad_interludes",
            "artistic_acceptance": "NOT_RUN"}
