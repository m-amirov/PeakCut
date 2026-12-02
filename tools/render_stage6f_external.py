"""Render the saved external Narrative Director sequence through production Stage 6F.

This is a local, zero-AI acceptance harness.  It writes only a new sibling
directory and never overwrites the successful diagnostic PoC.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from studio import cinematic
from studio.cinematic_stage6f import bind_external_director_plan, context_policy_report


ROOT = Path(__file__).resolve().parents[1]
POC = ROOT / "data/users/u_local/cinematic/cin-external-director-final-poc-r2"
OUT = ROOT / "data/users/u_local/cinematic/cin-external-director-final-poc-r2-stage6f"
SOURCE = ROOT / "data/users/u_local/cinematic/cin-eb7789638f9243/source.mkv"
MUSIC = ROOT / "data/music/tracks/trk-dc74e59b09b64b.mp3"
PROPOSAL = ROOT / "director-input-package/external-director-proposal-r2.json"
EXPECTED_SOURCE_SHA256 = "5dea0802699c25765d84b7825e1b8193ae7819da7ad61bfa7b428b727ee6d49c"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")


def prepare_plan(source_sha: str) -> dict:
    plan = bind_external_director_plan(POC / "edit-plan.json", PROPOSAL, POC / "crop-diagnostics.json",
                                       source_sha256=source_sha)
    library = json.loads((ROOT / "data/music/library.json").read_text(encoding="utf-8"))
    track = next(row for row in library if row.get("id") == "trk-dc74e59b09b64b")
    plan.update({"source_sha256": source_sha, "license": track.get("license") or {},
                 "music_title": track.get("title") or "", "music_artist": track.get("artist") or "",
                 "film_title": "External Director Cinematic Edit", "track_id": track.get("id") or ""})
    return plan


def options(preset: str) -> dict:
    return cinematic.normalize_options({
        "music_source": "library", "music_track_id": "trk-dc74e59b09b64b", "duration": 30,
        "edit_mode": "narrative_character_edit", "narrative_context_policy": "allow_dialogue_context",
        "target_character": "Guy", "planning_mode": "stage6c5", "audio_mode": "dialogue_music",
        "caption_mode": "all_dialogue", "caption_language": "ru", "audio_language": "ru",
        "caption_style": "cinematic", "smart_reframe": True, "dynamic_zoom": True,
        "color_grading": True, "beat_sync": True, "smooth_transitions": True,
        "effects_intensity": "medium", "visual_preset": preset, "effects_intensity_percent": 25,
        "effect_color_grading": preset != "off", "effect_micro_zoom": preset != "off",
        "effect_vignette": preset != "off", "effect_film_grain": False,
        "effect_music_accents": preset != "off", "effect_transitions": preset != "off",
        "audio_ducking": True, "ducking_depth_db": 6, "ducking_attack_ms": 80,
        "ducking_release_ms": 350, "music_volume_db": -6,
        "export_metadata": {"title": "Cinematic Dialogue — Guy", "description": "Source-backed cinematic dialogue edit.",
                             "author": "", "channel": "", "comment": "Stage 6F local technical render; acceptance not confirmed.",
                             "language": "ru", "copyright": "", "attribution": "by SolarFLEX via Pixabay"},
    })


def render_variant(plan: dict, preset: str, source_sha: str) -> Path:
    variant = OUT / ("natural-cinematic-25" if preset != "off" else "neutral")
    variant.mkdir(parents=True, exist_ok=True)
    for name in ("captions-timeline.json", "captions.ass", "captions.srt"):
        shutil.copy2(POC / name, variant / name)
    variant_plan = json.loads(json.dumps(plan))
    variant_plan["source_sha256"] = source_sha
    write_json(variant / "edit-plan.json", variant_plan)
    result = variant / "result.mp4"
    metrics = cinematic.render_plan(SOURCE, MUSIC, variant_plan, options(preset), result,
                                    captions_ass=variant / "captions.ass")
    gate = cinematic.quality_gate(variant_plan, result, variant / "captions-timeline.json", variant / "captions.ass")
    write_json(variant / "quality-gate.json", gate)
    write_json(variant / "render-result.json", metrics)
    write_json(variant / "external-context-policy.json", context_policy_report(variant_plan))
    probe = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(result)],
                           capture_output=True, text=True, check=True)
    (variant / "ffprobe.json").write_text(probe.stdout, encoding="utf-8")
    decode = subprocess.run(["ffmpeg", "-v", "error", "-i", str(result), "-f", "null", "-"],
                            capture_output=True, text=True)
    write_json(variant / "full-decode.json", {"status": "PASS" if decode.returncode == 0 else "FAIL",
                                                "stderr": decode.stderr[-500:]})
    write_json(variant / "artifact-hash.json", {"sha256": sha256(result), "bytes": result.stat().st_size,
                                                 "artifact": result.name})
    return result


def main() -> None:
    if not SOURCE.is_file() or not MUSIC.is_file():
        raise SystemExit("Required source or confirmed local music is missing.")
    source_sha = sha256(SOURCE)
    if source_sha != EXPECTED_SOURCE_SHA256:
        raise SystemExit(f"Source SHA-256 mismatch: {source_sha}")
    OUT.mkdir(parents=True, exist_ok=True)
    plan = prepare_plan(source_sha)
    write_json(OUT / "bound-edit-plan.json", plan)
    write_json(OUT / "zero-paid-ai-ledger.json", {"new_paid_ai_calls_usd": 0.0, "status": "NOT_CALLED"})
    write_json(OUT / "thirty-second-production-plan.json", {
        "version": "cinematic-30s-plan-6f1", "status": "BLOCKED_NOT_RENDERED",
        "requested_duration": 30.0, "saved_external_sequence_duration": plan.get("total_duration"),
        "reason": "The source-backed external proposal contains 23.47 seconds; no additional 6.53 seconds has an independently bound narrative and identity-safe production sequence.",
        "identity_threshold": 0.80, "target_character": "Guy",
        "metric_conflict": "Adding 6.53 seconds of Guy frames alone does not prove 80% target identity coverage.",
        "next_gate": "External Director or user-approved source-backed extension, then visual/listening review.",
        "paid_ai_calls_usd": 0.0,
    })
    natural = render_variant(plan, "natural_cinematic", source_sha)
    neutral = render_variant(plan, "off", source_sha)
    write_json(OUT / "comparison-manifest.json", {
        "version": "cinematic-comparison-6f1", "successful_poc_preserved": str(POC / "result.mp4"),
        "natural": str(natural), "neutral": str(neutral),
        "contact_sheets": {"natural": str(natural.parent / "contact-sheet.jpg"), "neutral": str(neutral.parent / "contact-sheet.jpg")},
        "artistic_acceptance": "NOT_CONFIRMED", "listening_acceptance": "NOT_RUN",
        "rights_acceptance": "SEPARATE_LICENSE_GATE", "publication_acceptance": "NOT_RUN",
    })
    print(json.dumps({"natural": str(natural), "neutral": str(neutral)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
