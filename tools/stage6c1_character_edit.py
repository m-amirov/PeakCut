"""Build the bounded Stage 6C.1 Guy edit from saved local analyses only.

This script deliberately writes a sibling artifact directory.  It never
reuses the previous result.mp4 path and never invokes an AI provider.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import cinematic


ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "data" / "users" / "u_local" / "cinematic" / "cin-eb7789638f9243"
OUT = OLD.with_name(OLD.name + "-stage6c1-guy-r11")
TRACK_ID = "trk-dc74e59b09b64b"


def write(path: Path, value):
    cinematic._json_write(path, value)


def main():
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite existing Stage 6C.1 artifact: {OUT}")
    OUT.mkdir(parents=True)
    (OUT / "frames").mkdir()
    shutil.copytree(OLD / "frames", OUT / "frames", dirs_exist_ok=True)
    for name in ("dialogue-search.json", "words.json", "transcript.json"):
        source = OLD / name
        if source.is_file():
            shutil.copy2(source, OUT / name)

    source = OLD / "source.mkv"
    scenes_data = cinematic._json_read(OLD / "scene-analysis.json", {})
    scenes = [dict(row) for row in scenes_data.get("scenes") or []]
    if not scenes:
        raise RuntimeError("Saved scene-analysis.json has no scenes")
    dialogue = cinematic._read_existing_dialogue({"dir": str(OUT)})
    events = cinematic.analyze_events(scenes, OUT, dialogue=dialogue)
    write(OUT / "scene-analysis.json", {"version": "cinematic-scenes-1-stage6c1", "source": source.name, "scenes": scenes})
    write(OUT / "event-analysis.json", {"version": "cinematic-events-1-stage6c1", "events": events})

    old_ai = cinematic._json_read(OLD / "ai-scene-selection.json", {})
    approved_ids = [str(x) for x in (old_ai.get("approved_shot_ids") or [])]
    target_reference = cinematic_stage6c1_reference(events, approved_ids, old_ai)
    if not target_reference:
        raise RuntimeError(f"Guy target reference is unavailable: {target_reference}")
    approved_audit = []
    confirmed_seconds = 0.0
    for event in events:
        for shot_id in event.get("shot_ids") or []:
            shot = next((row for row in scenes if str(row.get("id")) == str(shot_id)), None)
            if not shot:
                continue
            evidence = cinematic.cinematic_stage6c.target_shot_evidence(shot, event.get("id"), target_reference)
            shot["target_subject_evidence"] = evidence
            if str(shot_id) in approved_ids:
                approved_audit.append({"shot_id": str(shot_id), "event_id": event.get("id"),
                                       "status": evidence.get("status"), "reason": evidence.get("reason", "")})
                if evidence.get("status") == "confirmed":
                    confirmed_seconds += float(shot.get("duration") or 0)
    write(OUT / "event-analysis.json", {"version": "cinematic-events-1-stage6c1", "events": events})
    ai_notes = dict(old_ai)
    ai_notes.update({"target_subject_reference": target_reference,
                     "identity_track_evidence": True,
                     "stage6c1_source": "saved Stage 6C Director decisions plus fresh local temporal association",
                     "paid_ai_calls": 0})
    write(OUT / "ai-scene-selection.json", ai_notes)

    library = next((row for row in cinematic._library() if row.get("id") == TRACK_ID), None)
    if not library or not library.get("license", {}).get("confirmed_by_user"):
        raise RuntimeError("The requested music track is not confirmed in the PeakCut library")
    music_path = cinematic._track_path(library)
    music = {**library, "path": str(music_path), "analysis": library.get("analysis") or {}}
    write(OUT / "music-analysis.json", {"track_id": TRACK_ID, "title": library.get("title"),
                                         "source": "local_library", "sha256": library.get("sha256"),
                                         "analysis": library.get("analysis"), "license": library.get("license")})
    write(OUT / "license.json", {"track_id": TRACK_ID, "license": library.get("license"),
                                  "attribution": library.get("license", {}).get("attribution", "")})

    options = cinematic.normalize_options({
        **cinematic._json_read(OLD / "job.json", {}).get("options", {}),
        "music_source": "library", "music_track_id": TRACK_ID,
        "audio_mode": "dialogue_music", "keep_original_dialogue": False,
        "duration": 30, "edit_mode": "character_edit", "edit_focus": "character",
        "edit_focus_text": "Гай (Guy), главный герой", "target_character": "Гай (Guy), главный герой",
        "ai_scene_selector": True, "beat_sync": True, "smart_reframe": True,
        "dynamic_zoom": False, "smooth_transitions": False,
        "caption_mode": "all_dialogue", "caption_language": "ru",
        "speech_volume_db": 0.0, "music_volume_db": -15.0,
        "ducking_depth_db": 15.0, "ducking_attack_ms": 35, "ducking_release_ms": 450,
    })
    source_info = cinematic.validate_video(source)
    try:
        plan = cinematic.make_plan(source, source_info, scenes, options, music, library.get("analysis"),
                                   "Stage 6C.1: saved Director order with confirmed Pixabay music", [],
                                   ai_notes=ai_notes, events=events)
    except cinematic.InsufficientSuitableFootage as exc:
        synthetic = run_synthetic_mixer(OUT / "synthetic-mixer")
        blocker = {"version": "cinematic-character-material-blocker-1",
                   "target_character": "Гай (Guy), главный герой",
                   "requested_duration_seconds": 30.0,
                   "confirmed_target_duration_seconds": round(confirmed_seconds, 3),
                   "confirmed_target_share_upper_bound": round(confirmed_seconds / 30.0, 4),
                   "target_reference": target_reference,
                   "approved_shot_audit": approved_audit,
                   "reason": str(exc),
                   "policy": "Do not expand into unconfirmed secondary characters or repeat one event to manufacture duration.",
                   "real_acceptance_render": "BLOCKED_INSUFFICIENT_CONFIRMED_TARGET_MATERIAL",
                   "music_track_id": TRACK_ID,
                   "audio_mode": options.get("audio_mode"),
                   "paid_ai_calls": 0}
        write(OUT / "target-material-blocker.json", blocker)
        write(OUT / "director-shot-report.json", {"version": "cinematic-director-6c1-shot-report",
                                                   "status": "BLOCKED", "target_character": "Гай (Guy), главный герой",
                                                   "director_order": ai_notes.get("scene_order") or [],
                                                   "approved_shot_ids": approved_ids, "shots": [],
                                                   "approved_shot_audit": approved_audit})
        write(OUT / "director-report.json", {"version": "cinematic-director-6c1-shot-report", "status": "BLOCKED",
                                               "source": "saved Stage 6C Director report",
                                               "target_subject_reference": target_reference,
                                               "approved_shot_audit": approved_audit,
                                               "reason": str(exc)})
        write(OUT / "selection-audit.json", {"version": "cinematic-character-selection-audit-1",
                                             "approved_shot_audit": approved_audit,
                                             "fallback_audit": [],
                                             "irrelevant_shot_policy": "Unconfirmed target shots are excluded; no secondary-person expansion is allowed.",
                                             "fallback_policy": "No render is emitted when confirmed target material cannot meet the requested duration."})
        write(OUT / "character-coverage.json", {"version": "cinematic-character-coverage-6c1", "target_character": "Гай (Guy), главный герой",
                                                  "measurement": "approved-shot identity evidence only; no rendered timeline exists",
                                                  "total_edit_seconds": 0.0, "target_presence_seconds": round(confirmed_seconds, 3),
                                                  "target_presence_share": 0.0, "target_presence_target": 0.8,
                                                  "target_presence_status": "BLOCKED_INSUFFICIENT_MATERIAL",
                                                  "vertical_composition_seconds": 0.0, "vertical_composition_share": 0.0,
                                                  "vertical_composition_target": 0.7, "vertical_composition_status": "NOT_RUN",
                                                  "composition_modes_seconds": {}, "sampled_shot_count": 0,
                                                  "fallback_rows": 0})
        write(OUT / "crop-trajectory.json", {"version": "cinematic-crop-trajectory-6c1", "status": "NOT_RUN",
                                               "segments": [], "reason": "No compliant 30 s timeline was produced."})
        write(OUT / "speech-music-balance.json", {"version": "cinematic-speech-music-balance-6c1", "status": "NOT_RUN_REAL_RENDER",
                                                    "audio_mode": options.get("audio_mode"), "music_track_id": TRACK_ID,
                                                    "music_sha256": library.get("sha256"), "gain_settings": {
                                                        "speech_volume_db": options.get("speech_volume_db"),
                                                        "music_volume_db": options.get("music_volume_db"),
                                                        "ducking_attack_ms": options.get("ducking_attack_ms"),
                                                        "ducking_release_ms": options.get("ducking_release_ms")},
                                                    "human_listening_acceptance": "BLOCKED_HUMAN_LISTENING_REQUIRED",
                                                    "reason": "No real 30 s mix exists because the character material gate failed."})
        write(OUT / "captions-timeline-report.json", {"version": "cinematic-captions-timeline-report-6c1",
                                                        "status": "NOT_RUN", "reason": "No final montage timeline exists."})
        gate = {"technical_status": "BLOCKED", "checks": {"confirmed_target_material": False,
                                                               "real_acceptance_render": False,
                                                               "synthetic_mixer": synthetic.get("status") == "PASS"},
                "technical_errors": ["insufficient_confirmed_target_material"],
                "errors": ["insufficient_confirmed_target_material"],
                "artistic_acceptance": "NOT_RUN", "listening_acceptance": "BLOCKED_HUMAN_LISTENING_REQUIRED",
                "music_acceptance": "LICENSE_CONFIRMED_BUT_REAL_RENDER_BLOCKED",
                "synthetic_mixer": synthetic, "note": "No fake PASS: the 30 s Character Edit was not rendered from unconfirmed secondary characters."}
        write(OUT / "quality-gate.json", gate)
        old_plan = cinematic._json_read(OLD / "edit-plan.json", {})
        old_crop = cinematic._json_read(OLD / "crop-diagnostics.json", {})
        old_modes = {}
        for row in old_crop.get("segments") or []:
            mode = str(row.get("mode") or "unknown")
            old_modes[mode] = old_modes.get(mode, 0) + 1
        write(OUT / "stage6c-comparison.json", {"baseline_job": OLD.name, "stage6c1_job": OUT.name,
                                                 "stage6c": {"duration_seconds": old_plan.get("total_duration"),
                                                             "selected_shots": len(old_plan.get("segments") or []),
                                                             "crop_mode_counts": old_modes,
                                                             "identity_evidence": "any-track-in-any-event (insufficient)",
                                                             "music_acceptance": "BLOCKED_NOT_VERIFIED"},
                                                 "stage6c1": {"duration_seconds": None, "selected_shots": 0,
                                                               "target_presence_share": 0.0,
                                                               "confirmed_target_duration_seconds": round(confirmed_seconds, 3),
                                                               "technical_status": "BLOCKED_INSUFFICIENT_CONFIRMED_TARGET_MATERIAL"}})
        print(json.dumps({"artifact": str(OUT), "status": "BLOCKED_INSUFFICIENT_CONFIRMED_TARGET_MATERIAL",
                          "confirmed_target_duration_seconds": round(confirmed_seconds, 3),
                          "target_reference_events": target_reference.get("event_count"),
                          "music_track_id": TRACK_ID, "synthetic_mixer": synthetic}, ensure_ascii=False, indent=2))
        return
    if plan.get("target_identity_status") != "confirmed":
        raise RuntimeError(f"Plan did not retain confirmed Guy identity: {plan.get('target_identity_status')}")
    captions = cinematic.prepare_captions({"dir": str(OUT)}, source, plan, options,
                                          existing_words=dialogue)
    plan["captions"] = captions
    write(OUT / "edit-plan.json", plan)
    render = cinematic.render_plan(source, music_path, plan, options, OUT / "result.mp4",
                                   captions_ass=OUT / "captions.ass")
    write(OUT / "render-metrics.json", render)

    crop_rows = (render.get("crop_diagnostics") or [])
    director_rows = []
    episode_duration = {}
    for index, (segment, crop) in enumerate(zip(plan.get("segments") or [], crop_rows), 1):
        duration = round(float(segment.get("timeline_out") or 0) - float(segment.get("timeline_in") or 0), 3)
        event_id = str(segment.get("event_id") or "")
        episode_duration[event_id] = round(episode_duration.get(event_id, 0.0) + duration, 3)
        director_rows.append({"order": index, "timeline_in": segment.get("timeline_in"), "timeline_out": segment.get("timeline_out"),
                              "duration": duration, "source_id": segment.get("source_id"), "event_id": event_id,
                              "director_approved": str(segment.get("source_id")) in approved_ids,
                              "director_phase": (segment.get("ai_recommendation") or {}).get("phase", ""),
                              "target_subject": (segment.get("crop") or {}).get("target_subject") or {},
                              "crop": crop, "sync_point": segment.get("sync_point"),
                              "sync_error_frames": segment.get("sync_error_frames")})
    write(OUT / "director-shot-report.json", {"version": "cinematic-director-6c1-shot-report",
                                               "target_character": "Гай (Guy), главный герой",
                                               "director_order": ai_notes.get("scene_order") or [],
                                               "approved_shot_ids": approved_ids,
                                               "episode_duration_seconds": episode_duration,
                                               "shots": director_rows,
                                               "selected_shot_count": len(director_rows)})
    write(OUT / "director-report.json", {"version": "cinematic-director-6c1-shot-report", "source": "saved Stage 6C Director report",
                                          "target_subject_reference": target_reference, "shots": director_rows,
                                          "episode_duration_seconds": episode_duration})

    scene_by_id = {str(row.get("id")): row for row in scenes}
    selected_audit = []
    for shot_id in approved_ids:
        row = scene_by_id.get(shot_id, {})
        evidence = row.get("target_subject_evidence") or {"status": "not_selected"}
        selected_audit.append({"shot_id": shot_id, "event_id": row.get("event_id", ""),
                               "status": evidence.get("status"), "reason": evidence.get("reason", "")})
    fallbacks = [{"source_id": row.get("source_id"), "mode": row.get("mode"), "reason": row.get("reason"),
                  "target_time_coverage": row.get("target_time_coverage"), "source_letterbox_detected": row.get("source_letterbox_detected")}
                 for row in crop_rows if row.get("mode") not in {"crop_dynamic", "crop_static"}]
    write(OUT / "selection-audit.json", {"version": "cinematic-character-selection-audit-1",
                                         "approved_shot_audit": selected_audit,
                                         "fallback_audit": fallbacks,
                                         "irrelevant_shot_policy": "Unconfirmed target shots are excluded; no secondary-person expansion is allowed.",
                                         "fallback_policy": "Letterbox/adaptive foreground is used only when target crop containment is not proven."})

    total = sum(float(row.get("duration") or 0) for row in director_rows)
    target_seconds = sum(float(row.get("duration") or 0) * float(row.get("crop", {}).get("target_time_coverage") or 0)
                         for row in director_rows)
    mode_seconds = {}
    for row in director_rows:
        mode = str(row.get("crop", {}).get("mode") or "unknown")
        mode_seconds[mode] = round(mode_seconds.get(mode, 0.0) + float(row.get("duration") or 0), 3)
    vertical_seconds = mode_seconds.get("crop_dynamic", 0.0) + mode_seconds.get("crop_static", 0.0)
    coverage = {"version": "cinematic-character-coverage-6c1", "target_character": "Гай (Guy), главный герой",
                "measurement": "frequent decoded source sampling tied to target appearance reference; not a human identity judgement",
                "total_edit_seconds": round(total, 3), "target_presence_seconds": round(target_seconds, 3),
                "target_presence_share": round(target_seconds / max(total, 0.001), 4), "target_presence_target": 0.80,
                "target_presence_status": "PASS" if target_seconds / max(total, 0.001) >= 0.80 else "BLOCKED",
                "vertical_composition_seconds": round(vertical_seconds, 3),
                "vertical_composition_share": round(vertical_seconds / max(total, 0.001), 4),
                "vertical_composition_target": 0.70,
                "vertical_composition_status": "PASS" if vertical_seconds / max(total, 0.001) >= 0.70 else "BLOCKED",
                "composition_modes_seconds": mode_seconds, "sampled_shot_count": len(director_rows),
                "fallback_rows": len(fallbacks)}
    write(OUT / "character-coverage.json", coverage)
    write(OUT / "crop-trajectory.json", {"version": "cinematic-crop-trajectory-6c1", "segments": crop_rows,
                                          "mode_seconds": mode_seconds, "vertical_composition_share": coverage["vertical_composition_share"]})

    audio_metrics = cinematic._json_read(OUT / "audio-metrics.json", {})
    music_verification = render.get("music_verification") or {}
    balance = audio_metrics.get("speech_music_balance") or {}
    final_windows = audio_metrics.get("final_mix_windows") or {}
    speech_report = {"version": "cinematic-speech-music-balance-6c1", "audio_mode": options.get("audio_mode"),
                     "music_track_id": TRACK_ID, "music_sha256": library.get("sha256"),
                     "license_status": library.get("license", {}).get("status"),
                     "music_render_verification": music_verification,
                     "speech_component_windows": audio_metrics.get("speech_component_windows"),
                     "music_component_windows": audio_metrics.get("music_component_windows"),
                     "speech_music_balance": balance, "final_mix_windows": final_windows,
                     "final_mix_true_peak": (audio_metrics.get("final_mix") or {}).get("true_peak"),
                     "gain_settings": audio_metrics.get("gain_settings"),
                     "speech_signal_status": "MEASURED" if final_windows.get("speech_window_rms_dbfs") is not None else "NOT_AVAILABLE",
                     "human_listening_acceptance": "BLOCKED_HUMAN_LISTENING_REQUIRED",
                     "note": "Decoded RMS, component comparison and true peak prove the mechanical mix only; they do not prove human speech intelligibility."}
    write(OUT / "speech-music-balance.json", speech_report)
    write(OUT / "captions-timeline-report.json", {"version": "cinematic-captions-timeline-report-6c1",
                                                   "timeline": cinematic._json_read(OUT / "captions-timeline.json", {}),
                                                   "caption_frame_comparison": cinematic._json_read(OUT / "caption-pixel-comparison.json", {}),
                                                   "audio_link": "captions use the same retained_dialogue_timeline windows used by the speech stem"})

    synthetic = run_synthetic_mixer(OUT / "synthetic-mixer")
    gate = cinematic.quality_gate(plan, OUT / "result.mp4", OUT / "captions-timeline.json", OUT / "captions.ass")
    gate["music_acceptance"] = "LICENSE_CONFIRMED_RENDERED_TRACK_HUMAN_LISTENING_REQUIRED"
    gate["listening_acceptance"] = "BLOCKED_HUMAN_LISTENING_REQUIRED"
    gate["synthetic_mixer"] = synthetic
    gate["checks"]["confirmed_music_rendered"] = music_verification.get("status") == "present"
    gate["checks"]["speech_music_target"] = bool(balance.get("within_default_target"))
    gate["checks"]["character_presence_target"] = coverage["target_presence_status"] == "PASS"
    gate["checks"]["vertical_composition_target"] = coverage["vertical_composition_status"] == "PASS"
    gate["technical_errors"] = [key for key, value in gate["checks"].items() if not value]
    gate["errors"] = gate["technical_errors"]
    gate["technical_status"] = "PASS" if not gate["technical_errors"] else "FAIL"
    write(OUT / "quality-gate.json", gate)
    write(OUT / "artifact-hash.json", {"file": "result.mp4", "sha256": cinematic._sha256(OUT / "result.mp4"),
                                        "bytes": (OUT / "result.mp4").stat().st_size})

    old_plan = cinematic._json_read(OLD / "edit-plan.json", {})
    old_crop = cinematic._json_read(OLD / "crop-diagnostics.json", {})
    old_rows = old_crop.get("segments") or []
    old_modes = {}
    for row in old_rows:
        mode = str(row.get("mode") or "unknown")
        old_modes[mode] = old_modes.get(mode, 0) + 1
    write(OUT / "stage6c-comparison.json", {"baseline_job": OLD.name, "stage6c1_job": OUT.name,
                                             "stage6c": {"duration_seconds": old_plan.get("total_duration"),
                                                         "selected_shots": len(old_plan.get("segments") or []),
                                                         "crop_mode_counts": old_modes,
                                                         "identity_evidence": "any-track-in-any-event (insufficient)",
                                                         "music_acceptance": "BLOCKED_NOT_VERIFIED"},
                                             "stage6c1": {"duration_seconds": plan.get("total_duration"),
                                                           "selected_shots": len(plan.get("segments") or []),
                                                           "crop_mode_seconds": mode_seconds,
                                                           "target_presence_share": coverage["target_presence_share"],
                                                           "vertical_composition_share": coverage["vertical_composition_share"],
                                                           "speech_music_balance_db": balance.get("active_speech_minus_music_db"),
                                                           "music_verification": music_verification,
                                                           "technical_status": gate["technical_status"]}})
    print(json.dumps({"artifact": str(OUT), "result_sha256": cinematic._sha256(OUT / "result.mp4"),
                      "target_reference_events": target_reference.get("event_count"),
                      "selected_shots": len(plan.get("segments") or []), "coverage": coverage,
                      "balance": balance, "music_verification": music_verification,
                      "technical_status": gate["technical_status"]}, ensure_ascii=False, indent=2))


def cinematic_stage6c1_reference(events, approved_ids, ai_notes):
    return cinematic.cinematic_stage6c.build_target_subject_reference(
        events, approved_ids, ai_notes.get("target_subject_id", ""), ai_notes.get("target_character", "Гай"))


def run_synthetic_mixer(root: Path):
    root.mkdir(parents=True)
    source = root / "speech-signal.mp4"
    music = root / "music-signal.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "4", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-shortest", str(source)], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000",
                    "-t", "5", "-ac", "2", str(music)], check=True)
    plan = {"planner_version": cinematic.PLANNER_VERSION, "source_duration": 4, "total_duration": 4,
            "segments": [{"source_id": "s0", "event_id": "e1", "source_in": 0, "source_out": 2, "timeline_in": 0, "timeline_out": 2,
                          "playback_speed": 1.0, "music_phase": "hook", "transition": {"duration": 0}, "crop": {"mode": "letterbox_safe"}},
                         {"source_id": "s1", "event_id": "e2", "source_in": 2, "source_out": 4, "timeline_in": 2, "timeline_out": 4,
                          "playback_speed": 1.0, "music_phase": "climax", "transition": {"duration": 0}, "crop": {"mode": "letterbox_safe"}}],
            "retained_dialogue_timeline": {"selection": "all_retained_dialogue", "all_source_audio": False,
                                            "words": [{"w": "speech", "s": .5, "e": 1.5, "source_segment": "s0", "source_s": .5, "source_e": 1.5}],
                                            "windows": [{"start": .5, "end": 1.5, "source_segment": "s0", "source_s": .5, "source_e": 1.5}],
                                            "phrases": [{"start": .5, "end": 1.5, "words": [{"w": "speech"}]}]}}
    options = cinematic.normalize_options({"duration": 15, "music_source": "library", "audio_mode": "dialogue_music",
                                           "caption_mode": "off", "smart_reframe": False, "audio_ducking": True,
                                           "music_volume_db": -15.0})
    output = root / "result.mp4"
    cinematic.render_plan(source, music, plan, options, output)
    metrics = cinematic._json_read(root / "audio-metrics.json", {})
    balance = metrics.get("speech_music_balance") or {}
    result = {"status": "PASS" if balance.get("within_default_target") and
              (metrics.get("final_mix", {}).get("true_peak", {}).get("status") == "MEASURED") else "FAIL",
              "audio_metrics": metrics, "result_sha256": cinematic._sha256(output), "duration": cinematic._probe(output).get("duration")}
    write(root / "report.json", result)
    return result


if __name__ == "__main__":
    main()
