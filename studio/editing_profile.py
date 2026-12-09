"""Conservative, source-bound finishing policy for new Cinematic Stories.

Profiles change caption grouping and music fades, not source selection, speed,
manual gain, chosen track, or crop. Lexical evidence is explicitly a proxy.
"""
from __future__ import annotations

import math

VERSION = "profile-aware-editing-v1"
AUTO_POLICY = "auto_v1"
LEGACY_POLICY = "legacy"

# (Russian words per group, character budget, music fade-in/out seconds).
# These are small editorial defaults, not measured retention targets.
_PROFILES = {
    "neutral": (5, 28, 0.35, 0.50),
    "reaction_dialogue": (3, 24, 0.20, 0.35),
    "reveal_dialogue": (3, 24, 0.30, 0.50),
    "reversal_dialogue": (4, 26, 0.25, 0.40),
    "debate_dialogue": (4, 28, 0.35, 0.50),
    "emotional": (5, 28, 0.55, 0.80),
    "aura": (3, 24, 0.15, 0.30),
}


def selected_dialogue(plan: dict) -> list[dict]:
    """Use only complete canonical units required by the final segments."""
    required = {str(value) for segment in plan.get("segments") or []
                if isinstance(segment, dict)
                for value in segment.get("required_dialogue_unit_ids") or [] if value}
    by_id = {}
    for unit in plan.get("semantic_dialogue_units") or []:
        if not isinstance(unit, dict) or unit.get("complete") is not True:
            continue
        unit_id = str(unit.get("id") or "")
        if not unit_id or unit_id not in required or unit_id in by_id:
            continue
        text = unit.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        try:
            start, end = float(unit["start"]), float(unit["end"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            continue
        by_id[unit_id] = {"id": unit_id, "text": text, "start": start, "end": end}
    return sorted(by_id.values(), key=lambda row: (row["start"], row["end"], row["id"]))


def build_profile(plan: dict, options: dict, assess_dialogue) -> dict | None:
    """Freeze a profile after the actual story has been chosen by the solver."""
    if (options.get("profile_editing_policy") != AUTO_POLICY or
            options.get("product_profile") != "cinematic-story-v3" or
            options.get("edit_mode") != "cinematic_story" or
            options.get("duration_mode") != "adaptive" or
            plan.get("active_speaker_vertical_required")):
        return None
    units = selected_dialogue(plan)
    evidence = assess_dialogue([unit["text"] for unit in units]) if units else {}
    patterns = set(evidence.get("patterns") or []) if evidence.get("status") == "lexical_proxy" else set()
    name, origin = "neutral", "insufficient_semantic_evidence"
    # Explicit stylistic intent is not a classification of the film's genre.
    if options.get("visual_preset") in {"emotional", "phonk_aura"}:
        name = "emotional" if options["visual_preset"] == "emotional" else "aura"
        origin = "user_visual_preset"
    elif len(units) >= 2:
        for cue_set, candidate in (({"turn_reaction", "reveal_reaction"}, "reaction_dialogue"),
                                   ({"dilemma_resolution"}, "debate_dialogue"),
                                   ({"expectation_turn"}, "reversal_dialogue"),
                                   ({"question_reveal"}, "reveal_dialogue")):
            if cue_set & patterns:
                name, origin = candidate, "weak_local_dialogue_proxy"
                break
    words, chars, fade_in, fade_out = _PROFILES[name]
    return {"version": VERSION, "name": name, "origin": origin,
            "source_unit_ids": [unit["id"] for unit in units],
            "observed_patterns": sorted(patterns),
            "caption_grouping": {"ru_group_words": words, "ru_group_chars": chars},
            "music_fades_seconds": {"in": fade_in, "out": fade_out},
            "highlight_policy": "spoken_word_only_no_arbitrary_keywords",
            "timeline_policy": "preserve_selected_source_intervals_and_speed",
            "artistic_acceptance": "NOT_RUN"}


def _profile_values(plan: dict):
    profile = plan.get("editing_profile")
    if not isinstance(profile, dict) or profile.get("version") != VERSION:
        return None
    return _PROFILES.get(profile.get("name")) if isinstance(profile.get("name"), str) else None


def caption_grouping(plan: dict) -> dict:
    values = _profile_values(plan)
    return {"ru_group_words": values[0], "ru_group_chars": values[1]} if values else {}


def caption_highlights(words: list[dict], plan: dict) -> list[str]:
    # Active-word colouring remains controlled by the user's existing style.
    # Don't permanently highlight the first three arbitrary long words.
    return [] if _profile_values(plan) else [x["w"] for x in words if len(str(x["w"])) >= 6][:3]


def music_fades(plan: dict) -> tuple[float, float]:
    values = _profile_values(plan)
    return (values[2], values[3]) if values else (0.35, 0.50)
