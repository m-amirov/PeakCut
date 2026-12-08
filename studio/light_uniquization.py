"""Always-on, bounded local finishing for cinematic renders.

The profile is repeatable for the same source-bound timeline. It does not
change source selection, timestamps, composition, or publication eligibility.
"""
from __future__ import annotations

import hashlib
import json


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
    return {
        "version": "light-uniquization-v1",
        "mirror": bool(force_mirror or digest[1] % 2),
        "contrast": contrast,
        "saturation": saturation,
        "gamma": gamma,
        # Attenuation only: preserve existing peak headroom and avoid clipping.
        "audio_gain_db": -1.0 - (digest[2] % 6) / 10.0,
        "global_speed_status": "NOT_IMPLEMENTED",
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
