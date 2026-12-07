"""Stage 6F finishing, export metadata and publication-package contracts.

This module contains only deterministic, local finishing decisions.  It does
not select footage, call an AI provider, or turn visual/audio diagnostics into
artistic, rights, owner, or publication acceptance.
"""
from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any


VISUAL_PRESETS = {
    "off": {"color_grading": False, "micro_zoom": False, "vignette": False,
            "film_grain": False, "music_accents": False, "transitions": False},
    "natural_cinematic": {"color_grading": True, "micro_zoom": True, "vignette": True,
                           "film_grain": False, "music_accents": True, "transitions": True},
    "dark_cinematic": {"color_grading": True, "micro_zoom": True, "vignette": True,
                        "film_grain": True, "music_accents": True, "transitions": True},
    "emotional": {"color_grading": True, "micro_zoom": True, "vignette": True,
                   "film_grain": False, "music_accents": True, "transitions": True},
    "phonk_aura": {"color_grading": True, "micro_zoom": True, "vignette": True,
                    "film_grain": True, "music_accents": True, "transitions": False},
    "film_look": {"color_grading": True, "micro_zoom": False, "vignette": True,
                  "film_grain": True, "music_accents": False, "transitions": True},
}
EFFECT_KEYS = {
    "color_grading": "effect_color_grading",
    "micro_zoom": "effect_micro_zoom",
    "vignette": "effect_vignette",
    "film_grain": "effect_film_grain",
    "music_accents": "effect_music_accents",
    "transitions": "effect_transitions",
}
_LANGUAGE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z]{2,4})?$")
_ISO_639_2 = {"ar": "ara", "ara": "ara", "en": "eng", "eng": "eng", "ru": "rus", "rus": "rus"}


def _text(value: Any, maximum: int = 240) -> str:
    return str(value or "").strip()[:maximum]


def normalize_visual_options(raw: dict | None) -> dict:
    """Return a bounded visual preset contract while keeping old flags usable."""
    raw = raw if isinstance(raw, dict) else {}
    preset = _text(raw.get("visual_preset") or "natural_cinematic", 40).lower().replace(" ", "_")
    if preset not in VISUAL_PRESETS:
        raise ValueError("Choose a supported visual preset.")
    value = raw.get("effects_intensity_percent", raw.get("effects_intensity_percentile", 25))
    # Existing saved jobs use light/medium/strong.  Preserve their planner
    # profile and expose a numeric Stage 6F intensity alongside it.
    if isinstance(value, str) and value.lower() in {"light", "medium", "strong"}:
        value = {"light": 15, "medium": 50, "strong": 85}[value.lower()]
    try:
        intensity = max(0, min(100, int(float(value))))
    except (TypeError, ValueError):
        raise ValueError("Effects intensity must be between 0 and 100 percent.")
    defaults = VISUAL_PRESETS[preset]
    toggles = {}
    for name, key in EFFECT_KEYS.items():
        if key in raw:
            toggles[name] = bool(raw[key])
        else:
            toggles[name] = bool(defaults[name])
    return {"visual_preset": preset, "effects_intensity_percent": intensity,
            **{EFFECT_KEYS[name]: value for name, value in toggles.items()},
            "effect_toggles": toggles}


def visual_grade(options: dict) -> tuple[float, float, float]:
    """Small, bounded grade values; never applies a preset to subtitles."""
    preset = str(options.get("visual_preset") or "natural_cinematic")
    level = max(0.0, min(1.0, float(options.get("effects_intensity_percent") or 0) / 100.0))
    if not options.get("effect_color_grading") or preset == "off":
        return 1.0, 1.0, 0.0
    base = {
        "natural_cinematic": (0.06, -0.035, -0.004),
        "dark_cinematic": (0.10, -0.10, -0.018),
        "emotional": (0.04, -0.045, 0.006),
        "phonk_aura": (0.08, 0.06, -0.002),
        "film_look": (0.045, -0.02, 0.0),
    }.get(preset, (0.0, 0.0, 0.0))
    return 1.0 + base[0] * level, 1.0 + base[1] * level, base[2] * level


def effect_filter(options: dict, *, crop_verified: bool) -> tuple[str, dict]:
    """Build deterministic post-crop filters and their auditable report row."""
    intensity = max(0.0, min(1.0, float(options.get("effects_intensity_percent") or 0) / 100.0))
    filters = []
    applied = []
    if options.get("effect_vignette") and intensity > 0:
        filters.append(f"vignette=angle=PI/5*{intensity:.4f}:eval=init")
        applied.append("soft_vignette")
    if options.get("effect_film_grain") and intensity > 0:
        # Pattern noise is frame-stable; temporal random noise is deliberately
        # excluded because it can look like an encoding defect.
        filters.append(f"noise=alls={2.0 * intensity:.3f}:allf=p")
        applied.append("delicate_film_grain")
    row = {"requested": {name: bool(options.get(key)) for name, key in EFFECT_KEYS.items()},
           "intensity_percent": int(options.get("effects_intensity_percent") or 0),
           "crop_verified": bool(crop_verified), "applied": applied}
    if options.get("effect_color_grading") and intensity > 0:
        applied.append("bounded_color_grade")
    if options.get("effect_micro_zoom"):
        if crop_verified:
            row["micro_zoom"] = "NOT_APPLIED_NO_EXECUTED_ZOOM_FILTER"
        else:
            row["micro_zoom"] = "BLOCKED_NO_COMPOSITION_RESERVE"
    if options.get("effect_music_accents"):
        row["music_accents"] = "NOT_PROVEN_BEAT_SYNC_ONLY"
    if options.get("effect_transitions"):
        row["transitions"] = "NOT_APPLIED_NO_CONFIRMED_TRANSITION"
    return (",".join(filters) if filters else "null"), row


def normalize_export_metadata(raw: dict | None) -> dict:
    raw = raw if isinstance(raw, dict) else {}
    language = _text(raw.get("language"), 16).lower()
    if language and not _LANGUAGE.fullmatch(language):
        raise ValueError("Export language must be a BCP-47-like language tag.")
    creation_time = _text(raw.get("creation_time"), 40)
    if creation_time:
        try:
            datetime.fromisoformat(creation_time.replace("Z", "+00:00"))
        except ValueError:
            raise ValueError("Creation time must be an ISO-8601 timestamp.")
    return {
        "title": _text(raw.get("title"), 240),
        "description": _text(raw.get("description"), 2000),
        "author": _text(raw.get("author"), 240),
        "channel": _text(raw.get("channel"), 240),
        "comment": _text(raw.get("comment"), 1000),
        "language": language,
        "creation_time": creation_time,
        "copyright": _text(raw.get("copyright"), 500),
        "attribution": _text(raw.get("attribution"), 1000),
    }


def normalize_mp4_language(language: str) -> str:
    """Return the ISO 639-2 code expected by MP4 stream language tags."""
    value = _text(language, 16).lower()
    if not value:
        return ""
    base = value.split("-", 1)[0]
    return _ISO_639_2.get(value) or _ISO_639_2.get(base) or (base if len(base) == 3 else "")


def production_export_metadata(raw: dict | None, plan: dict) -> dict:
    """Fill empty export fields with truthful, non-authorial production text."""
    metadata = normalize_export_metadata(raw)
    if ((plan or {}).get("edit_mode") == "cinematic_story" or
            (plan or {}).get("product_profile") == "cinematic-story-v3"):
        metadata["title"] = metadata.get("title") or "PeakCut — Cinematic Story"
        metadata["description"] = metadata.get("description") or (
            "Source-backed vertical cinematic story edit; selected Russian dialogue and music are preserved."
        )
        metadata["comment"] = metadata.get("comment") or (
            "PeakCut local Cinematic Story render. Artistic, listening, rights, owner and publication acceptance remain separate gates."
        )
        return metadata
    target = _text((plan or {}).get("target_character"), 120) or "Character"
    metadata["title"] = metadata.get("title") or f"PeakCut — Narrative Character Edit: {target}"
    metadata["description"] = metadata.get("description") or (
        f"Source-backed vertical narrative edit centered on {target}; selected source audio is preserved."
    )
    metadata["comment"] = metadata.get("comment") or (
        "PeakCut local render. Artistic, listening, rights, owner and publication acceptance remain separate gates."
    )
    return metadata


def ffmpeg_metadata_args(metadata: dict, *, audio_language: str = "") -> list[str]:
    """Explicitly clear inherited metadata/chapters/data before adding fields."""
    metadata = normalize_export_metadata(metadata)
    args = ["-map_metadata", "-1", "-map_chapters", "-1", "-sn", "-dn"]
    fields = (("title", metadata.get("title")), ("description", metadata.get("description")),
              ("author", metadata.get("author") or metadata.get("channel")),
              ("artist", metadata.get("channel")),
              ("comment", metadata.get("comment")), ("creation_time", metadata.get("creation_time")),
              ("copyright", metadata.get("copyright")))
    for key, value in fields:
        if value:
            args += ["-metadata", f"{key}={value}"]
    language = normalize_mp4_language(metadata.get("language") or audio_language)
    if language:
        args += ["-metadata:s:v:0", f"language={language}", "-metadata:s:a:0", f"language={language}"]
    return args


def source_provenance(*, source: dict, source_sha256: str, music: dict | None,
                      license_data: dict | None, external_director: dict | None = None) -> dict:
    source = source if isinstance(source, dict) else {}
    music = music if isinstance(music, dict) else {}
    license_data = license_data if isinstance(license_data, dict) else {}
    return {
        "version": "cinematic-source-provenance-6f1",
        "source": {"name": _text(source.get("name"), 240), "sha256": _text(source_sha256, 64),
                    "duration": source.get("duration"), "width": source.get("width"),
                    "height": source.get("height"), "audio_streams": source.get("audio_streams") or []},
        "music": {"track_id": _text(music.get("track_id"), 80), "sha256": _text(music.get("sha256"), 64),
                  "title": _text(music.get("title"), 240), "artist": _text(music.get("artist"), 240)},
        "license": {"status": _text(license_data.get("status"), 80) or "NOT_PROVIDED",
                    "attribution": _text(license_data.get("attribution"), 1000),
                    "license_url": _text(license_data.get("license_url"), 500)},
        "external_director": external_director or {"status": "NOT_USED"},
        "personal_metadata_policy": "source metadata, chapters, attachments, data streams and device identifiers are not copied",
    }


def publication_package(*, metadata: dict, plan: dict, license_data: dict | None,
                        output_name: str = "result.mp4") -> dict:
    metadata = normalize_export_metadata(metadata)
    license_data = license_data if isinstance(license_data, dict) else {}
    target = _text(plan.get("target_character"), 160) or "Cinematic story"
    title = metadata.get("title") or f"PeakCut Cinematic Edit — {target}"
    description = metadata.get("description") or (str(plan.get("semantic_concept") or
                                                         "Source-backed cinematic edit; artistic and listening review required.")[:500])
    rights_status = "PASS" if license_data.get("status") == "confirmed" else "BLOCKED"
    return {
        "version": "publication-package-6f1",
        "status": "PROPOSED_NOT_PUBLISHED",
        "title": title, "description": description,
        "hashtags": ["#PeakCut", "#CinematicEdit", "#VerticalVideo"],
        "proposed_thumbnail": {"path": "contact-sheet.jpg", "status": "PROPOSED_NOT_REVIEWED"},
        "film_title": _text(plan.get("film_title"), 240),
        "music": {"title": _text(plan.get("music_title"), 240), "artist": _text(plan.get("music_artist"), 240)},
        "attribution": metadata.get("attribution") or _text(license_data.get("attribution"), 1000),
        "licensing": {"status": rights_status, "reason": "User confirmation is required; no rights are inferred."},
        "language": metadata.get("language") or "NOT_PROVIDED",
        "platform_variants": {"youtube": {"title": title, "description": description},
                              "instagram": {"caption": f"{description}\n\n#PeakCut #CinematicEdit"},
                              "tiktok": {"caption": f"{title} #PeakCut #VerticalVideo"}},
        "asset": output_name,
        "publication_allowed": False,
        "new_paid_ai_calls_usd": 0.0,
    }


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
