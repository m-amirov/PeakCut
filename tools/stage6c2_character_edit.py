"""Stage 6C.2 acceptance run: full-timeline Guy retrieval and real render.

The runner is deliberately sibling-only.  It reuses the immutable Stage 6C.1
source and saved Director reference decisions, but writes every new analysis,
report and media artifact to a new directory.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import cinematic, cinematic_stage6c  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "data" / "users" / "u_local" / "cinematic" / "cin-eb7789638f9243-stage6c1-guy-r11"
OUT = OLD.with_name(OLD.name + "-stage6c2-global-r11")
BASELINE = ROOT / "data" / "users" / "u_local" / "cinematic" / "cin-eb7789638f9243"
TRACK_ID = "trk-dc74e59b09b64b"


def write(path: Path, value):
    cinematic._json_write(path, value)


def _episode_seconds(plan: dict) -> dict:
    result = {}
    for segment in plan.get("segments") or []:
        event_id = str(segment.get("event_id") or "unknown")
        length = max(0.0, float(segment.get("timeline_out") or 0) - float(segment.get("timeline_in") or 0))
        result[event_id] = round(result.get(event_id, 0.0) + length, 3)
    return result


def _write_blocked(reason, scenes, events, reference, discovery, options, old_ai):
    write(OUT / "target-material-blocker.json", {
        "version": "cinematic-character-material-blocker-2",
        "target_character": options.get("target_character"),
        "requested_duration_seconds": float(options.get("duration") or 0),
        "confirmed_target_duration_seconds": discovery.get("confirmed_material_seconds", 0),
        "confirmed_target_event_count": discovery.get("confirmed_event_count", 0),
        "target_reference": reference,
        "global_discovery": discovery,
        "reason": str(reason),
        "policy": "Do not expand into an unconfirmed face, clothing cue or repeated event to manufacture duration.",
        "real_acceptance_render": "BLOCKED_INSUFFICIENT_CONFIRMED_TARGET_MATERIAL",
        "music_track_id": TRACK_ID, "audio_mode": options.get("audio_mode"), "paid_ai_calls": 0,
    })
    write(OUT / "selection-audit.json", {
        "version": "cinematic-character-selection-audit-2",
        "global_discovery": discovery,
        "candidate_reasons": discovery.get("candidate_reasons", []),
        "approved_shot_audit": [],
        "irrelevant_shot_policy": "Every new event requires multi-view identity evidence; clothing and colour are auxiliary only.",
    })
    write(OUT / "director-shot-report.json", {"version": "cinematic-director-6c2-shot-report", "status": "BLOCKED",
                                               "target_character": options.get("target_character"), "shots": [],
                                               "global_discovery": discovery})
    write(OUT / "quality-gate.json", {"technical_status": "BLOCKED",
                                       "checks": {"global_discovery": discovery.get("status") == "ready",
                                                   "confirmed_target_material": False, "real_acceptance_render": False},
                                       "technical_errors": ["insufficient_confirmed_target_material"],
                                       "errors": ["insufficient_confirmed_target_material"],
                                       "artistic_acceptance": "NOT_RUN", "listening_acceptance": "BLOCKED_HUMAN_LISTENING_REQUIRED",
                                       "music_acceptance": "LICENSE_CONFIRMED_BUT_REAL_RENDER_BLOCKED",
                                       "note": "No MP4 was emitted from unconfirmed material."})


def main():
    if OUT.exists():
        # A prior blocked run is an incomplete task-owned artifact.  It is safe
        # to rebuild it; a rendered result remains immutable for auditability.
        if not (OUT / "result.mp4").exists():
            shutil.rmtree(OUT)
        else:
            raise SystemExit(f"Refusing to overwrite existing Stage 6C.2 artifact: {OUT}")
    source = BASELINE / "source.mkv"
    if not OLD.is_dir() or not source.is_file():
        raise SystemExit(f"Saved Stage 6C.1 frames or source are unavailable: frames={OLD}, source={source}")
    OUT.mkdir(parents=True)
    shutil.copytree(OLD / "frames", OUT / "frames")
    for name in ("dialogue-search.json", "words.json", "transcript.json"):
        cached = OLD / name
        if cached.is_file():
            shutil.copy2(cached, OUT / name)

    old_scene_data = cinematic._json_read(OLD / "scene-analysis.json", {})
    scenes = [dict(row) for row in old_scene_data.get("scenes") or []]
    if not scenes:
        raise RuntimeError("Saved Stage 6C.1 scene analysis is empty")
    dialogue = cinematic._read_existing_dialogue({"dir": str(OUT)})
    events = cinematic.analyze_events(scenes, OUT, dialogue=dialogue)
    write(OUT / "scene-analysis.json", {"version": "cinematic-scenes-6c2", "source": source.name, "scenes": scenes})
    write(OUT / "event-analysis.json", {"version": "cinematic-events-6c2", "events": events})

    old_ai = cinematic._json_read(OLD / "ai-scene-selection.json", {})
    approved_ids = [str(value) for value in (old_ai.get("approved_shot_ids") or [])]
    reference = cinematic_stage6c.build_target_subject_reference(
        events, approved_ids, old_ai.get("target_subject_id", ""), old_ai.get("target_character", "Гай (Guy), главный герой"),
        confirmed_by="director", allow_global=True)
    if not reference:
        raise RuntimeError("Stage 6C.1 approved reference frames could not be reconstructed")

    source_info = cinematic.validate_video(source)
    discovery = cinematic.global_character_discovery(events, scenes, reference, source_info["duration"], output_dir=OUT)
    # Persist the discovery-enriched event metrics as a reusable local index;
    # the initial write above intentionally captures the pre-retrieval analysis.
    write(OUT / "event-analysis.json", {"version": "cinematic-events-6c2-global", "events": events})
    library = next((row for row in cinematic._library() if row.get("id") == TRACK_ID), None)
    if not library or not library.get("license", {}).get("confirmed_by_user"):
        raise RuntimeError("The requested confirmed music track is unavailable")
    music_path = cinematic._track_path(library)
    music = {**library, "track_id": TRACK_ID, "path": str(music_path), "analysis": library.get("analysis") or {}}
    write(OUT / "music-analysis.json", {"track_id": TRACK_ID, "title": library.get("title"), "source": "local_library",
                                         "sha256": library.get("sha256"), "analysis": library.get("analysis"),
                                         "license": library.get("license")})
    write(OUT / "license.json", {"track_id": TRACK_ID, "license": library.get("license"),
                                  "attribution": library.get("license", {}).get("attribution", "")})

    options = cinematic.normalize_options({
        "music_source": "library", "music_track_id": TRACK_ID, "audio_mode": "dialogue_music",
        "keep_original_dialogue": False, "duration": 30, "edit_mode": "character_edit", "edit_focus": "character",
        "edit_focus_text": "Гай (Guy), главный герой", "target_character": "Гай (Guy), главный герой",
        "ai_scene_selector": True, "beat_sync": True, "smart_reframe": True, "dynamic_zoom": False,
        "smooth_transitions": False, "caption_mode": "all_dialogue", "caption_language": "ru",
        "speech_volume_db": 6.0, "music_volume_db": -14.0, "ducking_depth_db": 15.0,
        "ducking_attack_ms": 35, "ducking_release_ms": 450,
    })
    ai_notes = dict(old_ai)
    ai_notes.update({
        "status": "available", "model": "saved-stage6c1-director-plus-local-global-retrieval", "calls": 0,
        "tokens": 0, "estimated_cost_usd": 0.0, "paid_ai_calls": 0,
        "cost_note": "No new paid AI call was used in this acceptance run.",
        "stage6c2_source": "saved Stage 6C.1 semantic anchors plus fresh full-timeline local discovery",
        "target_subject_reference": reference, "identity_track_evidence": True,
        "global_discovery": discovery, "global_candidate_shot_ids": discovery.get("candidate_shot_ids", []),
        "global_candidate_event_ids": discovery.get("confirmed_event_ids", []),
        "scene_order": list(dict.fromkeys((old_ai.get("scene_order") or []) + discovery.get("confirmed_event_ids", []))),
    })
    write(OUT / "ai-scene-selection.json", ai_notes)

    try:
        plan = cinematic.make_plan(source, source_info, scenes, options, music, library.get("analysis"),
                                   "Stage 6C.2: full-timeline multi-view discovery", [], ai_notes=ai_notes, events=events)
    except cinematic.InsufficientSuitableFootage as exc:
        _write_blocked(exc, scenes, events, reference, discovery, options, old_ai)
        print(json.dumps({"artifact": str(OUT), "status": "BLOCKED_INSUFFICIENT_CONFIRMED_TARGET_MATERIAL",
                          "searched_events": discovery.get("indexed_event_count"),
                          "searched_scenes": discovery.get("indexed_scene_count"),
                          "confirmed_seconds": discovery.get("confirmed_material_seconds"),
                          "confirmed_events": discovery.get("confirmed_event_count")}, ensure_ascii=False, indent=2))
        return

    captions = cinematic.prepare_captions({"dir": str(OUT)}, source, plan, options, existing_words=dialogue)
    plan["captions"] = captions
    capacity = plan.get("character_capacity") if isinstance(plan.get("character_capacity"), dict) else {}
    capacity.update({
        "global_confirmed_material_seconds": discovery.get("confirmed_material_seconds", 0),
        "global_diversified_pool_seconds": discovery.get("diversified_pool_seconds", 0),
        "global_confirmed_event_count": discovery.get("confirmed_event_count", 0),
        "global_confirmed_candidate_count": discovery.get("confirmed_candidate_count", 0),
        "global_target_reserve_seconds": [60, 90],
        "global_target_reserve_status": "PASS" if float(discovery.get("diversified_pool_seconds") or 0) >= 60 else "BLOCKED_SOURCE_OR_IDENTITY_CAPACITY",
        "capacity_note": "Global discovery capacity is measured before final Director selection; selected_pool fields describe the actual 10-18 shot montage pool.",
        "selected_pool_capacity_seconds": capacity.get("pacing_capacity_seconds", 0),
        "selected_pool_target_reserve_status": capacity.get("target_reserve_status"),
    })
    plan["character_capacity"] = capacity
    write(OUT / "edit-plan.json", plan)
    render = cinematic.render_plan(source, music_path, plan, options, OUT / "result.mp4", captions_ass=OUT / "captions.ass")
    write(OUT / "render-metrics.json", render)

    crop_rows = render.get("crop_diagnostics") or []
    selected_ids = {str(segment.get("source_id")) for segment in plan.get("segments") or []}
    selected_audit = [row for row in discovery.get("candidate_reasons", []) if str(row.get("shot_id")) in selected_ids]
    episode_duration = _episode_seconds(plan)
    director_rows = []
    for index, (segment, crop) in enumerate(zip(plan.get("segments") or [], crop_rows), 1):
        duration = round(float(segment.get("timeline_out") or 0) - float(segment.get("timeline_in") or 0), 3)
        director_rows.append({"order": index, "timeline_in": segment.get("timeline_in"), "timeline_out": segment.get("timeline_out"),
                              "duration": duration, "source_id": segment.get("source_id"), "event_id": segment.get("event_id"),
                              "director_approved": str(segment.get("source_id")) in set(approved_ids),
                              "target_subject": (segment.get("crop") or {}).get("target_subject") or {},
                              "crop": crop, "sync_point": segment.get("sync_point"), "sync_error_frames": segment.get("sync_error_frames")})
    write(OUT / "director-shot-report.json", {"version": "cinematic-director-6c2-shot-report", "status": "RENDERED",
                                               "target_character": options["target_character"],
                                               "director_order": ai_notes.get("scene_order") or [],
                                               "approved_shot_ids": approved_ids, "global_candidate_shot_ids": discovery.get("candidate_shot_ids", []),
                                               "episode_duration_seconds": episode_duration, "selected_shot_count": len(director_rows),
                                               "shots": director_rows})
    fallbacks = [{"source_id": row.get("source_id"), "mode": row.get("mode"), "reason": row.get("reason"),
                  "target_time_coverage": row.get("target_time_coverage")} for row in crop_rows
                 if row.get("mode") not in {"crop_dynamic", "crop_static"}]
    write(OUT / "selection-audit.json", {"version": "cinematic-character-selection-audit-2",
                                         "global_discovery": discovery, "candidate_reasons": discovery.get("candidate_reasons", []),
                                         "selected_shot_audit": selected_audit, "fallback_audit": fallbacks,
                                         "irrelevant_shot_policy": "Unconfirmed target shots are excluded; no clothing or colour-only expansion is allowed."})

    coverage = cinematic.character_coverage_report(plan, crop_rows)
    coverage["target_character"] = options["target_character"]
    coverage["fallback_rows"] = len(fallbacks)
    write(OUT / "character-coverage.json", coverage)
    write(OUT / "crop-trajectory.json", {"version": "cinematic-crop-trajectory-6c2", "segments": crop_rows,
                                          "mode_seconds": coverage["composition_modes_seconds"],
                                          "vertical_composition_share": coverage["vertical_composition_share"]})

    audio_metrics = cinematic._json_read(OUT / "audio-metrics.json", {})
    balance = audio_metrics.get("speech_music_balance") or {}
    write(OUT / "speech-music-balance.json", {"version": "cinematic-speech-music-balance-6c2", "audio_mode": options["audio_mode"],
                                               "music_track_id": TRACK_ID, "music_sha256": library.get("sha256"),
                                               "speech_music_balance": balance, "final_mix": audio_metrics.get("final_mix"),
                                               "final_mix_windows": audio_metrics.get("final_mix_windows"),
                                               "speech_component_windows": audio_metrics.get("speech_component_windows"),
                                               "music_component_windows": audio_metrics.get("music_component_windows"),
                                               "gain_settings": audio_metrics.get("gain_settings"),
                                               "human_listening_acceptance": "BLOCKED_HUMAN_LISTENING_REQUIRED",
                                               "note": "Decoded speech/music balance, loudness and true peak are mechanical evidence; intelligibility and artistic acceptance remain separate gates."})
    write(OUT / "captions-timeline-report.json", {"version": "cinematic-captions-timeline-report-6c2",
                                                   "timeline": cinematic._json_read(OUT / "captions-timeline.json", {}),
                                                   "caption_frame_comparison": cinematic._json_read(OUT / "caption-pixel-comparison.json", {}),
                                                   "audio_link": "captions use the retained dialogue windows used by the speech stem"})

    decoded = subprocess.run(["ffmpeg", "-v", "error", "-i", str(OUT / "result.mp4"), "-f", "null", "-"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    probe = cinematic._probe(OUT / "result.mp4")
    gate = cinematic.quality_gate(plan, OUT / "result.mp4", OUT / "captions-timeline.json", OUT / "captions.ass")
    gate["checks"]["global_discovery"] = discovery.get("status") == "ready"
    gate["checks"]["global_candidate_pool"] = len(discovery.get("candidate_shot_ids") or []) >= 10
    gate["checks"]["episode_diversity"] = len([key for key, value in episode_duration.items() if value > 0]) >= 4
    gate["checks"]["selected_shot_guidance"] = 10 <= len(plan.get("segments") or []) <= 18
    gate["checks"]["full_decode"] = decoded.returncode == 0
    gate["technical_errors"] = [key for key, value in gate["checks"].items() if not value]
    gate["errors"] = gate["technical_errors"]
    gate["technical_status"] = "PASS" if not gate["technical_errors"] else "FAIL"
    gate["artistic_acceptance"] = "NOT_RUN_INDEPENDENT_REVIEW"
    gate["listening_acceptance"] = "BLOCKED_HUMAN_LISTENING_REQUIRED"
    write(OUT / "quality-gate.json", gate)
    write(OUT / "artifact-hash.json", {"file": "result.mp4", "sha256": cinematic._sha256(OUT / "result.mp4"),
                                        "bytes": (OUT / "result.mp4").stat().st_size})
    write(OUT / "final-decode.json", {"status": "PASS" if decoded.returncode == 0 else "FAIL", "probe": probe,
                                      "stderr": decoded.stderr[-1000:]})
    write(OUT / "stage6c-comparison.json", {"baseline_job": BASELINE.name, "stage6c1_job": OLD.name,
                                             "stage6c2_job": OUT.name, "stage6c2": {"duration_seconds": plan.get("total_duration"),
                                             "selected_shots": len(plan.get("segments") or []), "episode_duration_seconds": episode_duration,
                                             "target_presence_share": coverage["target_presence_share"],
                                             "vertical_composition_share": coverage["vertical_composition_share"],
                                             "speech_music_balance_db": balance.get("active_speech_minus_music_db"),
                                             "loudness": (audio_metrics.get("final_mix") or {}).get("loudness"),
                                             "quality_gate": gate["technical_status"]},
                                             "global_discovery": {"searched_events": discovery.get("indexed_event_count"),
                                                                    "searched_scenes": discovery.get("indexed_scene_count"),
                                                                    "confirmed_frames": discovery.get("confirmed_candidate_count"),
                                                                    "rejected_frames": discovery.get("rejected_candidate_count")}})
    print(json.dumps({"artifact": str(OUT), "result": str(OUT / "result.mp4"),
                      "result_sha256": cinematic._sha256(OUT / "result.mp4"), "status": gate["technical_status"],
                      "searched_events": discovery.get("indexed_event_count"), "searched_scenes": discovery.get("indexed_scene_count"),
                      "confirmed_frames": discovery.get("confirmed_candidate_count"), "rejected_frames": discovery.get("rejected_candidate_count"),
                      "confirmed_seconds": discovery.get("confirmed_material_seconds"), "confirmed_events": discovery.get("confirmed_event_count"),
                      "selected_shots": len(plan.get("segments") or []), "episode_duration": episode_duration,
                      "coverage": coverage, "balance": balance, "loudness": (audio_metrics.get("final_mix") or {}).get("loudness"),
                      "quality_gate_errors": gate["technical_errors"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
