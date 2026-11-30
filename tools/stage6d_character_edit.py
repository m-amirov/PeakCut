"""Run the bounded Stage 6D Guy Character Edit through the production job path.

This is an evidence runner, not a second renderer: it prepares a new job from
the preserved Stage 6C.5 source-backed caches and calls ``cinematic._run_job``.
The old job directory and MP4 are never used as output targets.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio import cinematic  # noqa: E402
from studio import cinematic_stage6c  # noqa: E402
from studio import cinematic_stage6d  # noqa: E402


BASE = ROOT / "data/users/u_local/cinematic/cin-stage6c5-balanced-dialogue-r4"
SOURCE_JOB = ROOT / "data/users/u_local/cinematic/cin-eb7789638f9243"
OUTPUT = Path(os.getenv("PEAKCUT_STAGE6D_OUTPUT", str(ROOT / "data/users/u_local/cinematic/cin-stage6d-semantic-guy-r26"))).resolve()
CACHE_JOB = Path(os.getenv("PEAKCUT_STAGE6D_CACHE_JOB", str(ROOT / "data/users/u_local/cinematic/cin-stage6d-semantic-guy-r25"))).resolve()
DIRECTOR_CACHE = Path(os.getenv("PEAKCUT_STAGE6D_DIRECTOR_CACHE", str(CACHE_JOB / "ai-scene-selection.json"))).resolve()
ASR_CACHE = Path(os.getenv("PEAKCUT_STAGE6D_ASR_CACHE", str(CACHE_JOB / "caption-asr-cache.json"))).resolve()
STRICT_CACHE_JOB = ROOT / "data/users/u_local/cinematic/cin-stage6d-semantic-guy-r15"
TRACK_ID = "trk-dc74e59b09b64b"


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def copy_tree_with_hardlinks(source: Path, destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    for item in source.rglob("*"):
        relative = item.relative_to(source)
        target = destination / relative
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(item, target)
            except OSError:
                shutil.copy2(item, target)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def selected_dialogue(plan: dict) -> list[dict]:
    timeline = plan.get("retained_dialogue_timeline") or {}
    phrases = timeline.get("phrases") or []
    rows = []
    for index, phrase in enumerate(phrases, 1):
        if not isinstance(phrase, dict):
            continue
        rows.append({"index": index, "timeline_start": phrase.get("start"), "timeline_end": phrase.get("end"),
                     "source_start": phrase.get("source_start"), "source_end": phrase.get("source_end"),
                     "text": str(phrase.get("text") or phrase.get("caption") or "").strip(),
                     "source_words": phrase.get("source_words") or []})
    if not rows:
        rows = [{"index": index, "timeline_start": row.get("start"), "timeline_end": row.get("end"),
                 "source_start": row.get("source_start"), "source_end": row.get("source_end"),
                 "text": str(row.get("text") or row.get("w") or "").strip(), "source_words": []}
                for index, row in enumerate(timeline.get("words") or [], 1)]
    return [row for row in rows if row["text"]]


def extend_director_for_capacity(notes: dict, events: list[dict], scenes: list[dict], duration: float = 30.0,
                                 preserved_plan: dict | None = None,
                                 preserved_vertical_ids: list[str] | None = None) -> dict:
    """Append only Global-Discovery-confirmed source blocks when the AI order
    cannot physically fill the requested duration.

    This is explicitly reported as a local capacity extension; it is not
    presented as an AI-authored artistic decision.
    """
    blocks = cinematic_stage6d.build_semantic_blocks(events, scenes, [])
    base = cinematic._director_block_sequence(notes, blocks)
    if base.get("status") != "PASS":
        return notes
    by_event = {str(block.get("source_event_id")): block for block in blocks}
    sequence_event_ids = set()
    for block_id in base.get("block_ids") or []:
        block = next((row for row in blocks if str(row.get("id")) == str(block_id)), None)
        sequence_event_ids.update(str(value) for value in (block or {}).get("source_event_ids") or [])
    reference = notes.get("target_subject_reference") if isinstance(notes.get("target_subject_reference"), dict) else {}
    confirmed_events = set(str(value) for value in (notes.get("global_candidate_event_ids") or []))
    event_by_id = {str(event.get("id")): event for event in events}
    confirmed = []
    preserved_by_event = {}
    for segment in (preserved_plan or {}).get("segments") or []:
        event_id = str(segment.get("event_id") or "")
        if not event_id and segment.get("source_id"):
            event_id = next((str(event.get("id")) for event in events
                             if str(segment.get("source_id")) in {str(shot_id) for shot_id in (event.get("shot_ids") or [])}), "")
        if event_id and event_id not in sequence_event_ids:
            preserved_by_event.setdefault(event_id, {"seconds": 0.0, "shot_ids": []})
            preserved_by_event[event_id]["seconds"] += max(0.0, float(segment.get("source_out") or 0) - float(segment.get("source_in") or 0))
            if segment.get("source_id"):
                preserved_by_event[event_id]["shot_ids"].append(str(segment["source_id"]))
    for shot_id in preserved_vertical_ids or []:
        scene = next((row for row in scenes if str(row.get("id")) == str(shot_id)), None)
        event_id = next((str(event.get("id")) for event in events
                         if str(shot_id) in {str(value) for value in (event.get("shot_ids") or [])}), "")
        if not scene or not event_id or event_id in sequence_event_ids:
            continue
        evidence = cinematic_stage6c.target_shot_evidence(scene, event_id, reference)
        if evidence.get("status") != "confirmed":
            continue
        row = preserved_by_event.setdefault(event_id, {"seconds": 0.0, "shot_ids": []})
        if str(shot_id) not in row["shot_ids"]:
            row["shot_ids"].append(str(shot_id))
            row["seconds"] += float(scene.get("duration") or 0)
    for event_id in confirmed_events:
        if event_id in sequence_event_ids or event_id not in event_by_id:
            continue
        event = event_by_id[event_id]
        shot_ids = []
        seconds = 0.0
        for shot_id in event.get("shot_ids") or []:
            scene = next((row for row in scenes if str(row.get("id")) == str(shot_id)), None)
            if not scene:
                continue
            evidence = cinematic_stage6c.target_shot_evidence(scene, event_id, reference)
            if evidence.get("status") == "confirmed":
                shot_ids.append(str(shot_id))
                seconds += float(scene.get("duration") or 0)
        if seconds > 0:
            confirmed.append((seconds, float(event.get("local_discovery_score") or 0), float(event.get("start") or 0), event_id, shot_ids))
    base_seconds = 0.0
    for event_id in sequence_event_ids:
        event = event_by_id.get(event_id)
        for shot_id in (event or {}).get("shot_ids") or []:
            scene = next((row for row in scenes if str(row.get("id")) == str(shot_id)), None)
            if scene and cinematic_stage6c.target_shot_evidence(scene, event_id, reference).get("status") == "confirmed":
                base_seconds += float(scene.get("duration") or 0)
    confirmed.sort(key=lambda row: (-row[0], -row[1], row[2]))
    preserved = []
    for event_id, data in preserved_by_event.items():
        if event_id in event_by_id and by_event.get(event_id):
            preserved.append((data["seconds"], 2.0, float(event_by_id[event_id].get("start") or 0), event_id,
                              list(dict.fromkeys(data["shot_ids"]))))
    confirmed = preserved + confirmed
    added, added_seconds = [], 0.0
    for seconds, _score, _start, event_id, shot_ids in confirmed:
        block = by_event.get(event_id)
        if not block:
            continue
        reused = event_id in preserved_by_event
        added.append({"block_id": block["id"],
                      "reason": (f"Preserved Stage 6C.5 crop-approved source interval: {seconds:.1f}s retained for continuity."
                                  if reused else f"Source-backed local capacity extension: Global Discovery confirms {seconds:.1f}s of target material."),
                      "transition_reason": ("The prior technical gate approved this source-backed continuation; the new semantic review must still confirm its editorial fit."
                                            if reused else "The AI-authored sequence was short of the requested duration; this source-backed extension is appended for mechanical capacity and requires independent artistic review."),
                      "phase": "capacity_extension", "required_dialogue_unit_ids": [],
                      "allowed_visual_interludes": shot_ids})
        added_seconds += seconds
        # The renderer's pacing profile caps a long source shot, so reserve
        # roughly twice the requested source seconds before asking the core
        # planner for its bounded 30-second timeline.
        if ((not reused and len(added) >= 8) or
                (not reused and base_seconds + added_seconds >= duration * 2.0 - 0.05)):
            break
    if not added:
        return notes
    rows = list(base.get("rows") or [])
    rows.extend(added)
    notes = dict(notes)
    notes["director_sequence"] = {"status": "LOCAL_CAPACITY_EXTENSION", "block_ids": [row["block_id"] for row in rows],
                                   "rows": rows, "transition_reasons": [row.get("transition_reason", "") for row in rows],
                                   "errors": [], "source": "ai_director_plus_global_capacity_extension"}
    notes["stage6d_local_extension"] = {"status": "APPLIED", "base_confirmed_seconds": round(base_seconds, 3),
                                         "added_confirmed_seconds": round(added_seconds, 3),
                                         "added_block_ids": [row["block_id"] for row in added],
                                         "artistic_acceptance": "NOT_CONFIRMED"}
    return notes


def make_comparison(new_plan: dict, new_gate: dict, new_ai: dict) -> dict:
    old_plan = read_json(BASE / "edit-plan.json", {})
    old_gate = read_json(BASE / "quality-gate.json", {})
    old_audio = read_json(BASE / "audio-metrics.json", {})
    new_audio = read_json(OUTPUT / "audio-metrics.json", {})
    return {
        "version": "stage6c5-vs-stage6d-1",
        "old_artifact": str(BASE / "result.mp4"),
        "new_artifact": str(OUTPUT / "result.mp4"),
        "old": {"planner": old_plan.get("planner_version"), "segments": len(old_plan.get("segments") or []),
                "selected_event_ids": old_plan.get("selected_event_ids") or [],
                "technical_status": old_gate.get("technical_status"), "artistic_acceptance": "NOT_CONFIRMED",
                "listening_acceptance": "NOT_CONFIRMED", "audio_gain_settings": old_audio.get("gain_settings")},
        "new": {"planner": new_plan.get("planner_version"), "segments": len(new_plan.get("segments") or []),
                "selected_event_ids": new_plan.get("selected_event_ids") or [],
                "director_sequence": new_plan.get("director_sequence"), "technical_status": new_gate.get("technical_status"),
                "artistic_acceptance": "NOT_CONFIRMED", "listening_acceptance": "NOT_CONFIRMED",
                "audio_gain_settings": new_audio.get("gain_settings"), "director_status": new_ai.get("status"),
                "director_calls": new_ai.get("calls"), "estimated_cost_usd": new_ai.get("estimated_cost_usd")},
        "interpretation": "Mechanical comparison only; it does not establish artistic, listening, owner, rights or publication acceptance.",
    }


def write_final_reports(job: dict):
    plan = read_json(OUTPUT / "edit-plan.json", {})
    gate = read_json(OUTPUT / "quality-gate.json", {})
    ai = read_json(OUTPUT / "ai-scene-selection.json", {})
    block_artifact = read_json(OUTPUT / "semantic-blocks.json", {})
    semantic = gate.get("semantic_review") or cinematic_stage6d.semantic_quality_report(plan)
    scenes = read_json(OUTPUT / "scene-analysis.json", {}).get("scenes") or []
    events = read_json(OUTPUT / "event-analysis.json", {}).get("events") or []
    block_rows = plan.get("semantic_blocks") or block_artifact.get("blocks") or []
    preflight = read_json(OUTPUT / "capacity-audit-preflight.json", {})
    current_capacity = read_json(OUTPUT / "capacity-audit.json", {})
    current_capacity_is_failed_run = (not plan and isinstance(current_capacity, dict) and
                                      (current_capacity.get("provenance") or {}).get("scope") == "current_failed_planner_run")
    if current_capacity_is_failed_run:
        capacity = current_capacity
    elif not plan and isinstance(preflight, dict) and preflight.get("stages"):
        # When the planner fails closed before persisting edit-plan.json, keep
        # the measured preflight ladder instead of manufacturing a zero-capacity
        # report from the absence of a plan.
        strict_source_plan = read_json(STRICT_CACHE_JOB / "edit-plan.json", {})
        strict_source_preflight = (strict_source_plan.get("timeline_diagnostics") or {}).get("strict_vertical_preflight") or {}
        capacity = cinematic_stage6d.capacity_audit(
            scenes=scenes, blocks=block_rows, notes=ai, plan=None,
            strict_vertical=strict_source_preflight,
            requested_duration=30.0,
            references=list(preflight.get("references") or []))
        capacity["status"] = "BLOCKED"
        capacity["provenance"] = {"scope": "current_run_preflight_only",
                                   "final_montage_capacity": "NOT_MEASURED",
                                   "error_file_is_context_only": True}
        capacity["references"] = list(dict.fromkeys(list(capacity.get("references") or []) + [str(OUTPUT / "error.json")]))
    else:
        capacity = plan.get("capacity_audit") if isinstance(plan.get("capacity_audit"), dict) else cinematic_stage6d.capacity_audit(
            scenes=scenes, blocks=block_rows, notes=ai, plan=plan,
            requested_duration=float(plan.get("requested_duration") or 30),
            references=[str(OUTPUT / "edit-plan.json"), str(BASE / "edit-plan.json"),
                        str(STRICT_CACHE_JOB / "edit-plan.json"), str(CACHE_JOB / "error.json")])
    write_json(OUTPUT / "capacity-audit.json", capacity)
    write_json(OUTPUT / "semantic-blocks-report.json", {
        "version": "stage6d-semantic-blocks-report-1", "blocks": block_artifact.get("blocks") or plan.get("semantic_blocks") or [],
        "dialogue_units": block_artifact.get("dialogue_units") or plan.get("semantic_dialogue_units") or [],
        "source": str(SOURCE_JOB / "event-analysis.json"), "review_status": semantic.get("status"),
    })
    write_json(OUTPUT / "director-sequence-report.json", {
        "version": "stage6d-director-sequence-report-1", "status": ai.get("status"),
        "model": ai.get("director_model"), "calls": ai.get("calls"), "estimated_cost_usd": ai.get("estimated_cost_usd"),
        "theme": ai.get("theme"), "concept": ai.get("concept"), "emotional_direction": ai.get("emotional_direction"),
        "hook": ai.get("opening_hook"), "build_up": ai.get("build_up"), "climax": ai.get("climax"), "outro": ai.get("resolution"),
        "candidate_event_ids": ai.get("director_candidate_event_ids") or [],
        "sequence": plan.get("director_sequence") or ai.get("director_sequence"),
        "raw_ai_sequence": ai.get("director_sequence"),
        "local_capacity_extension": ai.get("stage6d_local_extension") or {"status": "NOT_APPLIED"},
        "applied_segment_sequence": [{"timeline_in": row.get("timeline_in"), "timeline_out": row.get("timeline_out"),
                                      "source_id": row.get("source_id"), "semantic_block_id": row.get("semantic_block_id"),
                                      "transition_reason": row.get("transition_reason")}
                                     for row in plan.get("segments") or []],
        "semantic_review": semantic,
    })
    dialogue = selected_dialogue(plan)
    (OUTPUT / "selected-dialogue.txt").write_text("\n".join(row["text"] for row in dialogue) + "\n", encoding="utf-8")
    write_json(OUTPUT / "selected-dialogue.json", {"version": "stage6d-selected-dialogue-1", "phrases": dialogue})
    write_json(OUTPUT / "dialogue-boundary-report.json", {
        "version": "stage6d-dialogue-boundary-report-1", "status": semantic.get("status"),
        "checks": semantic.get("checks") or {}, "errors": semantic.get("errors") or [],
        "required_units": [{"id": unit.get("id"), "text": unit.get("text"), "start": unit.get("start"), "end": unit.get("end"),
                            "source_shot_ids": unit.get("source_shot_ids"), "boundary_proof": unit.get("boundary_proof"),
                            "complete": unit.get("complete")}
                           for unit in plan.get("semantic_dialogue_units") or [] if unit.get("complete")],
        "caption_source": str(OUTPUT / "captions-timeline.json"),
        "note": "Boundary integrity is source/timeline evidence; it does not prove human listening intelligibility.",
    })
    write_json(OUTPUT / "stage6c5-vs-stage6d.json", make_comparison(plan, gate, ai))
    acceptance = read_json(OUTPUT / "acceptance-status.json", {})
    acceptance.update({"stage": "6D", "technical_status": gate.get("technical_status"),
                       "artistic_acceptance": "NOT_CONFIRMED", "listening_acceptance": "NOT_CONFIRMED",
                       "owner_acceptance": "NOT_CONFIRMED", "publication_status": "NOT_PUBLISHED",
                       "semantic_review": semantic.get("status"), "source_mp4_preserved": (BASE / "result.mp4").is_file()})
    write_json(OUTPUT / "acceptance-status.json", acceptance)
    prior_estimates = []
    for path in (ROOT / "data/users/u_local/cinematic/cin-stage6d-semantic-guy-r6/ai-scene-selection.json",
                 ROOT / "data/users/u_local/cinematic/cin-stage6d-semantic-guy-r8/ai-scene-selection.json"):
        cached = read_json(path, {})
        if cached.get("estimated_cost_usd") is not None:
            prior_estimates.append({"artifact": str(path), "estimated_cost_usd": cached.get("estimated_cost_usd"),
                                    "status": cached.get("status"), "director_calls": cached.get("calls")})
    ledger_path = Path(str(job.get("ai_budget_ledger_path") or (OUTPUT / "ai-budget-ledger.json")))
    ledger = read_json(ledger_path, {})
    write_json(OUTPUT / "stage6d-ai-budget.json", {
        "budget_usd": 0.0, "additional_paid_calls": 0,
        "historical_cached_attempt_estimates": prior_estimates,
        "ledger_path": str(ledger_path), "ledger": ledger,
        "status": "PASS_ZERO_CALLS" if not any(row.get("status") == "success" for row in ledger.get("attempts", []) if row.get("purpose", "").startswith("Cinematic")) else "FAIL",
        "note": "Stage 6D.1 permits no new paid AI calls. Cached answers remain provenance, not new spend."
    })
    artifacts = {}
    for path in sorted(OUTPUT.iterdir()):
        if path.is_file() and path.name not in {"artifact-hash.json", "job.json"}:
            artifacts[path.name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    write_json(OUTPUT / "artifact-hash.json", {"version": "stage6d-artifact-hash-1", "artifacts": artifacts})


def main() -> int:
    if not (BASE / "result.mp4").is_file() or not (SOURCE_JOB / "source.mkv").is_file():
        raise SystemExit("Required preserved Stage 6C.5/source artifacts are missing.")
    if OUTPUT.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    copy_tree_with_hardlinks(SOURCE_JOB / "frames", OUTPUT / "frames")
    for name in ("dialogue-search.json", "source-reference.json", "scene-analysis.json", "event-analysis.json"):
        source = CACHE_JOB / name if (CACHE_JOB / name).is_file() else SOURCE_JOB / name
        source = source if source.is_file() else BASE / name
        if source.is_file():
            shutil.copy2(source, OUTPUT / name)
    if ASR_CACHE.is_file():
        shutil.copy2(ASR_CACHE, OUTPUT / "caption-asr-cache.json")

    old_ai = read_json(DIRECTOR_CACHE, {}) if DIRECTOR_CACHE and DIRECTOR_CACHE.is_file() else read_json(BASE / "ai-scene-selection.json", {})
    if DIRECTOR_CACHE and DIRECTOR_CACHE.is_file():
        cached_scenes = read_json(CACHE_JOB / "scene-analysis.json", {}).get("scenes") or []
        cached_events = read_json(CACHE_JOB / "event-analysis.json", {}).get("events") or []
        dialogue = cinematic._read_existing_dialogue({"dir": str(CACHE_JOB)})
        old_plan = read_json(BASE / "edit-plan.json", {})
        strict_plan = read_json(STRICT_CACHE_JOB / "edit-plan.json", {})
        old_preflight = (strict_plan.get("timeline_diagnostics") or {}).get("strict_vertical_preflight") or {}
        cached_run_preflight = read_json(CACHE_JOB / "strict-vertical-preflight.json", {})
        if cached_run_preflight.get("accepted_shot_ids"):
            old_preflight = cached_run_preflight
        vertical_reserve_ids = list(dict.fromkeys(
            (old_preflight.get("accepted_shot_ids") or []) + (strict_plan.get("approved_director_shot_ids") or [])))
        old_ai = extend_director_for_capacity(
            old_ai, cached_events, cached_scenes, 30.0, preserved_plan=old_plan,
            preserved_vertical_ids=vertical_reserve_ids)
    old_selected = read_json(BASE / "selected-music.json", {})
    music, reason, warnings = cinematic.choose_music({"music_source": "library", "music_track_id": TRACK_ID,
                                                       "music_start_offset": 0.0, "target_platform": "local"}, 30,
                                                      record_usage=False)
    music["license"] = old_selected.get("license") or music.get("license") or {"status": "unknown"}
    music["path"] = str(cinematic.music_path(TRACK_ID))
    source_info = cinematic.validate_video(SOURCE_JOB / "source.mkv")
    source_reference = read_json(BASE / "source-reference.json", {})
    source_path = (SOURCE_JOB / "source.mkv").resolve()
    source_stat = source_path.stat()
    source_mtime_ns = source_stat.st_mtime_ns
    source_reference_verified = bool(
        str(Path(str(source_reference.get("source") or "")).resolve()) == str(source_path) and
        int(source_reference.get("source_size") or -1) == int(source_stat.st_size) and
        int(source_reference.get("source_mtime_ns") or -1) == int(source_mtime_ns)
    )
    cached_scene_by_id = {str(row.get("id")): row for row in cached_scenes if isinstance(row, dict)}
    cached_segments = []
    seen_cached_segments = set()
    for segment in list(strict_plan.get("segments") or []) + list(old_preflight.get("interval_audit") or []):
        if not isinstance(segment, dict) or segment.get("status") not in {"checked_accepted", "reused_cached"}:
            continue
        source_id = str(segment.get("source_id") or segment.get("id") or "")
        if not source_id or source_id in seen_cached_segments:
            continue
        parent_id = str(segment.get("parent_shot_id") or source_id).split("::sub-", 1)[0]
        source_in = segment.get("source_in")
        source_out = segment.get("source_out")
        if source_in is None or source_out is None:
            suffix = source_id.split("::sub-", 1)[1] if "::sub-" in source_id else ""
            if suffix and "-" in suffix:
                left, right = suffix.split("-", 1)
                try:
                    source_in, source_out = float(left), float(right)
                except ValueError:
                    source_in = source_out = None
            if source_in is None or source_out is None:
                parent = cached_scene_by_id.get(parent_id) or {}
                source_in = parent.get("start", 0.0)
                source_out = parent.get("end", source_in)
        cached_segments.append({"source_id": source_id, "parent_shot_id": parent_id,
                                "source_in": float(source_in or 0), "source_out": float(source_out or 0)})
        seen_cached_segments.add(source_id)
    old_reference = old_ai.get("target_subject_reference") if isinstance(old_ai.get("target_subject_reference"), dict) else None
    cached_global = old_ai.get("global_discovery") if isinstance(old_ai.get("global_discovery"), dict) else None
    options = {
        "music_source": "library", "music_track_id": TRACK_ID, "music_start_offset": 0.0,
        "atmosphere": "natural_film", "duration": 30, "effects_intensity": "medium", "beat_sync": False,
        "dynamic_zoom": False, "color_grading": True, "smart_reframe": True, "smooth_transitions": False,
        "speed_ramp": False, "keep_original_dialogue": True, "audio_ducking": True,
        "target_platform": "local", "ai_scene_selector": True, "semantic_director_v3": True,
        "semantic_director_only": True, "edit_focus": "character", "edit_focus_text": "Гай (Guy), главный герой",
        "target_character": "Гай (Guy), главный герой", "ai_model": "google/gemini-2.5-flash-lite",
        "discovery_model": "google/gemini-2.5-flash-lite", "director_model": "google/gemini-2.5-flash",
        "ai_budget_usd": 0.0, "ai_output_token_limit": 2048,
        "ai_request_estimated_cost_usd": None, "ai_image_billing_available": False,
        "edit_mode": "character_edit", "caption_mode": "all_dialogue", "caption_style": "movie_original",
        "caption_language": "ru", "caption_size": 96, "caption_position": "bottom", "caption_color": "FFF8EE",
        "caption_highlight_color": "FFD27A", "audio_mode": "dialogue_music", "audio_language": "ru",
        "audio_track_index": 0, "speech_volume_db": 0.0, "music_volume_db": -6.0,
        "ducking_depth_db": 6.0, "ducking_attack_ms": 80, "ducking_release_ms": 350,
        "target_reference_shot_ids": (old_reference or {}).get("source_shot_ids", [])[:24],
        "transition_style": "auto",
    }
    normalized = cinematic.normalize_options(options)
    job = {"id": OUTPUT.name, "user": "u_local", "dir": str(OUTPUT), "source_path": str(SOURCE_JOB / "source.mkv"),
           "source": source_info, "options": normalized, "effective_options": normalized, "selected_music": music,
           "status": "queued", "stage": "Queued", "progress": 0.0, "repeat": False, "selection_reason": reason,
           "warnings": warnings, "_cached_target_subject_reference": old_reference or {},
           "ai_budget_ledger_path": str(ROOT / "data/users/u_local/cinematic/ai-budget-ledger.json"),
           "_cached_global_discovery": cached_global or {}, "_cached_discovery_notes": old_ai,
           "reuse_cached_event_analysis": (CACHE_JOB / "event-analysis.json").is_file(),
           "reuse_cached_director_notes": bool(DIRECTOR_CACHE and DIRECTOR_CACHE.is_file()),
           "_dialogue_context_seconds": 8.0,
           "cached_director_notes": old_ai if DIRECTOR_CACHE and DIRECTOR_CACHE.is_file() else {},
           "_allow_local_semantic_capacity_extension": bool(DIRECTOR_CACHE and DIRECTOR_CACHE.is_file()),
           "_cached_strict_vertical_plan": {"segments": cached_segments,
                                             "accepted_shot_ids": old_preflight.get("accepted_shot_ids") or [],
                                             "candidate_shot_ids": list(dict.fromkeys(
                                                 (strict_plan.get("approved_director_shot_ids") or []) +
                                                 (old_ai.get("global_candidate_shot_ids") or []))),
                                             "rejected": old_preflight.get("rejected") or [],
                                             "source_reference_verified": source_reference_verified,
                                             "source_reference": str(BASE / "source-reference.json"),
                                             "technical_status": read_json(BASE / "quality-gate.json", {}).get("technical_status")}
           if DIRECTOR_CACHE and DIRECTOR_CACHE.is_file() else {}}
    write_json(OUTPUT / "job.json", {key: value for key, value in job.items() if key != "user"})
    cinematic.ai_budget.BudgetLedger(Path(job["ai_budget_ledger_path"]), 0.0, 2048).ensure()
    cached_scenes = read_json(CACHE_JOB / "scene-analysis.json", {}).get("scenes") or []
    cached_events = read_json(CACHE_JOB / "event-analysis.json", {}).get("events") or []
    cached_dialogue = cinematic._read_existing_dialogue({"dir": str(CACHE_JOB)})
    preflight_blocks = cinematic_stage6d.build_semantic_blocks(cached_events, cached_scenes, cached_dialogue)
    write_json(OUTPUT / "capacity-audit-preflight.json", cinematic_stage6d.capacity_audit(
        scenes=cached_scenes, blocks=preflight_blocks, notes=old_ai,
        strict_vertical=job.get("_cached_strict_vertical_plan") or {}, requested_duration=30.0,
        references=[str(BASE), str(STRICT_CACHE_JOB), str(CACHE_JOB)]))
    cinematic._run_job(job)
    write_final_reports(job)
    print(json.dumps({"output": str(OUTPUT), "status": job.get("status"), "stage": job.get("stage"),
                      "error": job.get("error", ""), "result": str(OUTPUT / "result.mp4") if (OUTPUT / "result.mp4").is_file() else None},
                     ensure_ascii=False, indent=2))
    return 0 if job.get("status") == "done" else 2


if __name__ == "__main__":
    raise SystemExit(main())
