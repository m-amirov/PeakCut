"""Always-on, bounded local finishing for cinematic renders.

The profile is repeatable for the same source-bound timeline. It does not
change source selection, timestamps, composition, or publication eligibility.
"""
from __future__ import annotations

import hashlib
import json

MIN_PLAYBACK_SPEED = 1.10
MAX_PLAYBACK_SPEED = 1.30


def choose_story_speed(semantic_blocks: list[dict] | None, *, batch_index: int = 0) -> float:
    """Choose a deterministic, speech-friendly Story playback speed.

    The choice is made before the semantic solver runs. Dialogue-heavy stories
    stay near the lower bound; a mostly visual source pause may use a little
    more acceleration. The source interval identity and batch ordinal make the
    result reproducible without adding a UI option or an AI call.
    """
    rows = [row for row in semantic_blocks or [] if isinstance(row, dict)]
    dialogue_seconds = 0.0
    fingerprint = []
    for block in rows:
        block_id = str(block.get("id") or "")
        fingerprint.append([block_id, block.get("source_start"), block.get("source_end")])
        for unit in block.get("dialogue_units") or []:
            if not isinstance(unit, dict) or not unit.get("complete"):
                continue
            try:
                dialogue_seconds += max(0.0, float(unit.get("end")) - float(unit.get("start")))
            except (TypeError, ValueError):
                continue
    key = json.dumps([fingerprint, int(batch_index or 0)], separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    # ``semantic_blocks`` covers the whole source, while the selected Story
    # is a much smaller complete conversation. A whole-film ratio therefore
    # over-accelerates dialogue-heavy stories and makes exact source-bound
    # planning impossible. Keep confirmed-dialogue Stories at the natural
    # lower bound; only a visual Story without complete speech uses the faster
    # band. This also leaves a small source-bound reserve for frame rounding
    # and VAD-proven pauses instead of turning a valid conversation into a
    # shorter-than-requested plan.
    choices = (1.10,) if dialogue_seconds > 0 else (1.18, 1.20, 1.24)
    return round(max(MIN_PLAYBACK_SPEED, min(MAX_PLAYBACK_SPEED, choices[digest[0] % len(choices)])), 2)


def profile_for_plan(plan: dict, *, force_mirror: bool = False) -> dict:
    segments = [
        [row.get("source_id"), row.get("source_in"), row.get("source_out"),
         row.get("timeline_in"), row.get("timeline_out")]
        for row in plan.get("segments", [])
    ]
    key = json.dumps(segments, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    # Each preset applies a small coherent grade; no noise or crop changes.
    grades = (
        (1.025, 0.980, 1.015),
        (0.980, 1.035, 0.985),
        (1.035, 1.020, 0.990),
        (0.975, 0.965, 1.020),
    )
    contrast, saturation, gamma = grades[digest[0] % len(grades)]
    speeds = sorted({round(float(row.get("playback_speed") or 1.0), 2)
                     for row in plan.get("segments", [])
                     if isinstance(row, dict)})
    planned_speeds = [speed for speed in speeds if MIN_PLAYBACK_SPEED <= speed <= MAX_PLAYBACK_SPEED]
    return {
        "version": "light-uniquization-v1",
        "mirror": bool(force_mirror or digest[1] % 2),
        "contrast": contrast,
        "saturation": saturation,
        "gamma": gamma,
        # Attenuation only: preserve existing peak headroom and avoid clipping.
        "audio_gain_db": -1.0 - (digest[2] % 6) / 10.0,
        "playback_speed": planned_speeds[0] if len(planned_speeds) == 1 else planned_speeds,
        "playback_speed_status": "AUTO_PLANNED" if planned_speeds else "NOT_APPLICABLE",
    }


def video_filter(profile: dict) -> str:
    chain = (
        f"eq=contrast={profile['contrast']:.3f}:"
        f"saturation={profile['saturation']:.3f}:gamma={profile['gamma']:.3f}"
    )
    if profile["mirror"]:
        chain += ",hflip"
    return chain


def audio_filter(profile: dict) -> str:
    return f"volume={profile['audio_gain_db']:.2f}dB"
