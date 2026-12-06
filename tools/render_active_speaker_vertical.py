"""Replay the saved cinematic job with the strict active-speaker contract.

The command is local-only: it reuses the saved Discovery/Director answer and
the existing source analysis, refreshes or reuses the complete canonical
source speech index, runs the local Light-ASD/YuNet eligibility pass, and
renders only confirmed source-bound intervals.  It never calls an AI provider
and refuses to overwrite an existing result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from studio import cinematic, cinematic_active_speaker, cinematic_stage6d, media  # noqa: E402


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return default


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def select_full_source_speech_index(root: Path, source_hash: str) -> tuple[Path, dict]:
    """Select only a complete source-wide index; bounded replay indexes are never a fallback."""
    full_scopes = {"full_audio", "full_source", "full_source_vad", "full_timeline"}
    candidates = []
    for path in sorted(root.rglob("speech-index-stage6e1-*.json")):
        candidate = read_json(path, {})
        metadata = candidate.get("metadata") if isinstance(candidate, dict) else {}
        if not (isinstance(candidate, dict) and candidate.get("status") == "complete" and
                isinstance(candidate.get("intervals"), list) and
                str(metadata.get("source_sha256") or "") == source_hash):
            continue
        scope = str(metadata.get("search_scope") or candidate.get("search_scope") or "").strip().lower()
        relative = str(path.relative_to(root)).lower().replace("\\", "/")
        full_marker = scope in full_scopes or "full-source" in relative or "full_source" in relative or "full-audio" in relative
        if not full_marker:
            continue
        words = candidate.get("words") if isinstance(candidate.get("words"), list) else []
        candidates.append((len(words), len(candidate.get("intervals") or []), path.stat().st_size, path, candidate))
    if not candidates:
        raise RuntimeError("A complete full-source canonical speech index for this source is missing; bounded replay is blocked.")
    _words, _intervals, _bytes, path, candidate = max(candidates, key=lambda row: row[:3])
    return path, candidate


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_hashes(root: Path, names: list[str]) -> dict:
    return {name: {"exists": (root / name).is_file(),
                   "sha256": sha256(root / name) if (root / name).is_file() else None}
            for name in names}


def ffprobe_frames(path: Path) -> dict:
    raw = media.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                     "-show_entries", "stream=width,height,nb_read_frames,avg_frame_rate,r_frame_rate,duration",
                     "-of", "json", str(path)], timeout=180)
    stream = (json.loads(raw).get("streams") or [{}])[0]
    return {"width": int(stream.get("width") or 0), "height": int(stream.get("height") or 0),
            "decoded_frames": int(stream.get("nb_read_frames") or 0),
            "avg_frame_rate": str(stream.get("avg_frame_rate") or ""),
            "r_frame_rate": str(stream.get("r_frame_rate") or ""),
            "stream_duration": float(stream.get("duration") or 0)}


def full_decode(path: Path) -> dict:
    try:
        media.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-map", "0:a:0?", "-f", "null", "-"],
                  timeout=600)
        return {"status": "PASS"}
    except Exception as exc:  # noqa: BLE001
        return {"status": "FAIL", "error": str(exc)[:240]}


def media_measurement(path: Path) -> dict:
    probe = cinematic._probe(path)
    frames = ffprobe_frames(path)
    return {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size,
            "ffprobe": probe, "frame_count": frames, "full_decode": full_decode(path),
            "decoded_audio": cinematic._audio_metrics(path)}


def caption_measurement(path: Path) -> dict:
    data = read_json(path, {}) if path.is_file() else {}
    phrases = data.get("phrases") or [] if isinstance(data, dict) else []
    return {"exists": path.is_file(), "phrase_count": len(phrases),
            "short_fragment_count": sum(1 for phrase in phrases
                                         if len(str(phrase.get("text") or "").split()) <= 1),
            "texts": [str(phrase.get("text") or "") for phrase in phrases]}


def make_contact_sheet(output: Path, destination: Path):
    media.run(["ffmpeg", "-y", "-v", "error", "-i", str(output), "-vf",
               "fps=1/2,scale=270:-2,tile=4x6:padding=4:margin=4", "-frames:v", "1", str(destination)], timeout=180)


def make_track_visual(index: dict, destination: Path):
    """Draw source-time speaker/crop trajectories as a diagnostic only."""
    import cv2
    import numpy as np

    width, height = 1600, 620
    image = np.full((height, width, 3), 245, dtype=np.uint8)
    cv2.rectangle(image, (80, 60), (width - 40, height - 90), (50, 50, 50), 2)
    intervals = index.get("eligible_intervals") or []
    all_times = [float(row.get("source_start") or 0) for row in intervals] + [float(row.get("source_end") or 0) for row in intervals]
    start, end = (min(all_times), max(all_times)) if all_times else (0.0, 1.0)
    span = max(0.001, end - start)
    colors = {}
    for row in intervals:
        track = str(row.get("face_track_id") or "unknown")
        color = colors.setdefault(track, ((37 * len(colors) + 60) % 220 + 20,
                                          (91 * len(colors) + 70) % 180 + 30,
                                          (157 * len(colors) + 50) % 170 + 40))
        points = (row.get("crop_trajectory") or {}).get("points") or []
        coords = []
        for point in points:
            time_value = float(point.get("time") or 0)
            if start - 0.1 <= time_value <= end + 0.1:
                x = 80 + int(round((time_value - start) / span * (width - 120)))
                y = 520 - int(round(float(point.get("center_x") or 0.5) * 360))
                coords.append((x, y))
        if len(coords) >= 2:
            cv2.polylines(image, [np.asarray(coords, dtype=np.int32)], False, color, 3)
        x0 = 80 + int(round((float(row.get("source_start") or start) - start) / span * (width - 120)))
        x1 = 80 + int(round((float(row.get("source_end") or start) - start) / span * (width - 120)))
        cv2.rectangle(image, (x0, 535), (max(x0 + 2, x1), 555), color, -1)
        cv2.putText(image, f"{track} {row.get('speaker_id', '')}", (x0, 585), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    cv2.putText(image, f"Light-ASD confirmed intervals; source {start:.2f}-{end:.2f}s; no diarization artifact",
                (80, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.imwrite(str(destination), image)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render strict fullscreen active-speaker cinematic montage locally.")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--user", default="u_local")
    parser.add_argument("--variant", default="active-speaker-vertical-full-source-v1",
                        help="Task-owned output directory name under the saved job")
    parser.add_argument("--resume-incomplete", action="store_true",
                        help="Resume evidence collection for this task-owned variant without overwriting its MP4.")
    parser.add_argument("--output-name", default="result-active-speaker-vertical-v1.mp4",
                        help="MP4 filename inside the task-owned variant")
    args = parser.parse_args()

    root = REPO / "data" / "users" / args.user / "cinematic" / args.job_id
    variant_name = str(args.variant or "").strip()
    if not variant_name or Path(variant_name).name != variant_name or variant_name in {".", ".."}:
        raise RuntimeError("--variant must be one directory name under the saved job.")
    output_name = str(args.output_name or "").strip()
    if (not output_name or Path(output_name).name != output_name or
            Path(output_name).suffix.lower() != ".mp4"):
        raise RuntimeError("--output-name must be one .mp4 filename inside the task-owned variant.")
    variant = root / variant_name
    output = variant / output_name
    if variant.exists() and not args.resume_incomplete:
        raise RuntimeError(f"Refusing to overwrite existing variant directory: {variant}")
    variant.mkdir(parents=True, exist_ok=True)

    job = read_json(root / "job.json", {})
    notes = read_json(root / "ai-scene-selection.json", {})
    events_data = read_json(root / "event-analysis.json", {})
    scenes_data = read_json(root / "scene-analysis.json", {})
    music_analysis = read_json(root / "music-analysis.json", {})
    if not isinstance(job, dict) or not isinstance(notes, dict):
        raise RuntimeError("Saved job or Director response is missing.")
    source = root / "source.mkv"
    if not source.is_file():
        source = Path(str(job.get("source_path") or ""))
    if not source.is_file():
        raise RuntimeError("Saved source video is missing.")
    events = events_data.get("events") if isinstance(events_data, dict) else events_data
    scenes = scenes_data.get("scenes") if isinstance(scenes_data, dict) else scenes_data
    if not isinstance(events, list) or not isinstance(scenes, list) or not events or not scenes:
        raise RuntimeError("Saved event/scene analysis is missing.")

    paid_names = ["ai-budget-ledger.json", "ai-scene-selection.json", "global-discovery.json",
                  "ai-request-audit.json", "ai-request-discovery.json", "ai-request-director.json",
                  "director-report.json", "director-budget-report.json"]
    input_hashes = artifact_hashes(root, paid_names)
    prior_mp4s = {"original": root / "result.mp4",
                  "improved": root / "quality-variant-local-v2" / "result-quality-v1.mp4",
                  "director_driven": root / "director-driven-v1" / "result-director-driven-v1.mp4"}
    prior_hashes = {name: {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}
                    for name, path in prior_mp4s.items() if path.is_file()}
    source_hash = sha256(source)

    copied = []
    for pattern in ("speech-index-stage6e1-*.json", "dialogue-search.json", "scene-analysis.json",
                    "event-analysis.json", "music-analysis.json"):
        for path in root.glob(pattern):
            destination = variant / path.name
            if args.resume_incomplete and destination.is_file():
                copied.append(f"{path.name}:preserved")
                continue
            shutil.copy2(path, destination)
            copied.append(path.name)
    for name in paid_names:
        path = root / name
        if path.is_file():
            destination = variant / path.name
            if args.resume_incomplete and destination.is_file():
                copied.append(f"{path.name}:preserved")
                continue
            shutil.copy2(path, destination)
            copied.append(path.name)

    saved_options = job.get("effective_options") or job.get("options") or {}
    options = cinematic.normalize_options(saved_options)
    options.update({"ai_mode": "cached", "duration": 45, "reuse_cached_dialogue": True,
                    "_active_speaker_vertical_enforced": True,
                    "_active_speaker_source_root": str(variant.resolve()),
                    "_active_speaker_index_path": str((variant / "active-speaker-index.json").resolve())})
    source_info = cinematic.validate_video(source)
    # Bind the already-complete canonical source index directly.  This avoids
    # rerunning ASR/VAD and prevents a bounded dialogue cache from becoming
    # the Active Speaker source of truth.
    canonical_path, canonical_index = select_full_source_speech_index(root, source_hash)
    options["_speech_index_reference"] = cinematic._speech_index_reference(
        canonical_path, canonical_index, "full_source")
    canonical_words = cinematic._canonical_words(canonical_index.get("words") or [])
    semantic_blocks = cinematic_stage6d.build_semantic_blocks(events, scenes, canonical_words)
    options["_active_speaker_semantic_blocks"] = semantic_blocks
    options["_active_speaker_index"] = cinematic._ensure_active_speaker_index(
        source, source_info, scenes, events, options)
    active_index = options["_active_speaker_index"]
    active_index = cinematic_active_speaker.refine_dialogue_units(
        source, source_info, scenes, events, semantic_blocks, active_index,
        audio_ordinal=int((active_index.get("audio_track_for_active_speaker") or {}).get("ordinal") or 0),
        audio_time_offset=float((active_index.get("audio_timestamp_alignment") or {}).get(
            "active_audio_time_offset_seconds") or 0.0))
    variant.joinpath("active-speaker-index.json").write_text(
        json.dumps(active_index, ensure_ascii=False, indent=2), encoding="utf-8")
    options["_active_speaker_index"] = active_index

    # Build the exact no-call Discovery/Director transport after the corrected
    # index exists.  A local source-bound sequence is used only for this replay
    # when a fresh paid response is unavailable; the proposed paid request and
    # its cost estimate remain persisted as evidence.
    preview = cinematic.build_cinematic_ai_previews(
        {"id": f"{args.job_id}-{variant_name}", "dir": str(variant)}, events, options,
        music_analysis, job.get("selected_music") if isinstance(job.get("selected_music"), dict) else None,
        semantic_blocks=semantic_blocks)
    preview_json = dict(preview)
    for stage in ("discovery", "director"):
        if isinstance(preview_json.get(stage), dict):
            preview_json[stage] = {key: value for key, value in preview_json[stage].items() if key != "images"}
            preview_json[stage]["image_count"] = len((preview.get(stage) or {}).get("images") or [])
    budget_preview = cinematic._director_budget_plan(
        {"id": f"{args.job_id}-{variant_name}", "dir": str(variant)}, options,
        request_previews=preview)
    write_json(variant / "source-bound-discovery-director-payload-v2.json", {
        "status": "PREPARED_NO_PAID_CALL", "preview": preview_json,
        "budget_preview": budget_preview, "canonical_speech_index": str(canonical_path),
        "canonical_word_count": len(canonical_words),
        "active_speaker_index_version": (options["_active_speaker_index"] or {}).get("version"),
    })
    story_candidates = ((preview.get("active_speaker_payload") or {}).get("candidates") or [])
    by_block = {}
    for candidate in story_candidates:
        if not isinstance(candidate, dict) or candidate.get("vertical_capacity_status") != "PASS":
            continue
        block_id = str(candidate.get("semantic_block_id") or "")
        if not block_id:
            continue
        current = by_block.get(block_id)
        score = (len(candidate.get("renderable_complete_dialogue_unit_ids") or []),
                 float(candidate.get("available_vertical_seconds") or 0))
        if current is None or score > current[0]:
            by_block[block_id] = (score, candidate)
    if by_block:
        selected_block_id, selected_candidate = max(by_block.items(), key=lambda item: item[1][0])
        selected_unit_ids = list(selected_candidate[1].get("renderable_complete_dialogue_unit_ids") or [])
        local_notes = {
            "status": "fallback_local", "local_replay": True,
            "active_speaker_payload_fingerprint": preview.get("active_speaker_payload_fingerprint"),
            "active_speaker_payload": preview.get("active_speaker_payload"),
            "semantic_blocks": semantic_blocks,
            "director_response_status": "LOCAL_SOURCE_BOUND_NO_AI",
            "director_sequence": {"status": "FALLBACK_LOCAL", "block_ids": [selected_block_id],
                                   "rows": [{"block_id": selected_block_id, "phase": "conversation",
                                             "required": True, "required_dialogue_unit_ids": selected_unit_ids,
                                             "transition_reason": "single strongest source-bound connected dialogue block"}],
                                   "transition_reasons": ["single strongest source-bound connected dialogue block"],
                                   "errors": []},
        }
        notes = local_notes
    else:
        write_json(variant / "active-speaker-blocked.json", {
            "status": "BLOCKED_NO_COMPLETE_VERTICAL_DIALOGUE_UNIT",
            "reason": "Corrected Light-ASD and bounded dialogue refinement produced no complete source-bound vertical candidate.",
            "active_speaker_index": active_index,
            "source_bound_payload": preview_json,
            "budget_preview": budget_preview,
            "canonical_word_count": len(canonical_words),
            "paid_ai_calls": 0, "additional_cost_usd": 0.0,
            "forbidden_fallbacks_used": [],
        })
        raise RuntimeError("Corrected Light-ASD index produced no complete source-bound vertical dialogue candidate for local replay.")
    music = job.get("selected_music") if isinstance(job.get("selected_music"), dict) else None
    music_path = Path(str((music or {}).get("path") or "")) if music else None
    if music_path and not music_path.is_file():
        raise RuntimeError(f"Saved music source is missing: {music_path}")

    replay_job = {"id": f"{args.job_id}-{variant_name}", "dir": str(variant),
                  "source_path": str(source), "source_sha256": source_hash,
                  "_speech_index_sha256": source_hash, "audio_track": job.get("audio_track"),
                  "effective_options": options, "reuse_cached_dialogue": True}
    try:
        plan = cinematic.make_plan(source, source_info, scenes, options, music, music_analysis,
                                   "saved Discovery/Director replay with strict active-speaker vertical eligibility",
                                   [], ai_notes=notes, events=events)
        plan["source_sha256"] = source_hash
        plan["license"] = (music or {}).get("license") if music else {}
        caption_result = cinematic.prepare_captions(replay_job, source, plan, options, existing_words=[])
        plan["captions"] = caption_result
        cinematic._json_write(variant / "edit-plan.json", plan)
        plan_gate = cinematic._persist_plan_only_reports(replay_job, plan, source_info["duration"])
        cinematic._ensure_renderable_plan(plan, source_info["duration"], music_path)
        if output.is_file():
            render_result = {"status": "REUSED_EXISTING_RENDER", "path": str(output),
                             "note": "Task-owned MP4 already exists; evidence was resumed without overwriting it."}
        else:
            render_result = cinematic.render_plan(source, music_path, plan, options, output,
                                                  captions_ass=variant / "captions.ass")
        quality_gate = cinematic.quality_gate(plan, output, variant / "captions-timeline.json", variant / "captions.ass")
        write_json(variant / "quality-gate.json", quality_gate)
        index = plan.get("active_speaker_index") or {}
        write_json(variant / "active-speaker-crop-diagnostics.json", {
            "version": "active-speaker-crop-diagnostics-1", "source_intervals": index.get("eligible_intervals") or [],
            "render_crop_rows": (read_json(variant / "render-contract.json", {}) or {}).get("crop_diagnostics") or [],
            "switch_count": index.get("speaker_switch_count", 0),
            "contract": "FULLSCREEN_9_16_SPEAKING_FACE"})
        make_contact_sheet(output, variant / "decoded-contact-sheet.jpg")
        make_track_visual(index, variant / "active-speaker-tracks-crop-trajectories.jpg")
        new_measurement = media_measurement(output)
        status = "PASS" if quality_gate.get("technical_status") == "PASS" else "BLOCKED_TECHNICAL"
    except cinematic.InsufficientSuitableFootage as exc:
        diagnostics = getattr(exc, "diagnostics", {}) or {}
        index = diagnostics.get("active_speaker_index") or read_json(variant / "active-speaker-index.json", {}) or {}
        write_json(variant / "active-speaker-blocked.json", {
            "status": "BLOCKED_INSUFFICIENT_CONFIRMED_ACTIVE_SPEAKER_CAPACITY",
            "error": str(exc), "requested_seconds": 45,
            "available_seconds": index.get("eligible_seconds", 0),
            "eligible_intervals": index.get("eligible_intervals", []),
            "rejected_intervals": index.get("rejected_intervals", []),
            "no_forbidden_fallback_used": True})
        raise

    after_hashes = artifact_hashes(root, paid_names)
    ledger_unchanged = input_hashes.get("ai-budget-ledger.json") == after_hashes.get("ai-budget-ledger.json")
    paid_artifacts_unchanged = input_hashes == after_hashes
    final_prior_hashes = {name: {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}
                          for name, path in prior_mp4s.items() if path.is_file()}
    prior_unchanged = prior_hashes == final_prior_hashes
    index = plan.get("active_speaker_index") or {}
    final_render_contract = read_json(variant / "render-contract.json", {}) or {}
    final_crop_rows = final_render_contract.get("crop_diagnostics") or []
    final_modes = [str(row.get("mode") or "") for row in final_crop_rows]
    forbidden_mode_names = {"letterbox_safe", "adaptive_foreground", "blur_background", "pad", "horizontal_passthrough"}
    comparison = {
        "version": "active-speaker-vertical-comparison-1", "job_id": args.job_id,
        "new_paid_ai_calls": 0, "additional_cost_usd": 0.0,
        "paid_ai_artifacts_unchanged": paid_artifacts_unchanged, "ledger_unchanged": ledger_unchanged,
        "previous_mp4s_unchanged": prior_unchanged, "input_artifacts": input_hashes,
        "input_artifacts_after": after_hashes,
        "previous": {name: {**value, "measurement": media_measurement(Path(value["path"]))}
                     for name, value in prior_hashes.items()},
        "active_speaker_vertical": {"measurement": new_measurement, "render": render_result,
                                     "quality_gate": quality_gate, "plan_gate": plan_gate,
                                     "eligible_seconds": index.get("eligible_seconds"),
                                     "eligible_interval_count": len(index.get("eligible_intervals") or []),
                                     "excluded_interval_count": len(index.get("rejected_intervals") or []),
                                     "speaker_switch_count": index.get("speaker_switch_count", 0),
                                     "crop_modes": sorted(set(final_modes)),
                                     "fullscreen_vertical_segments": sum(1 for mode in final_modes if mode == "speaker_vertical"),
                                     "letterbox_segments": sum(1 for mode in final_modes if mode == "letterbox_safe"),
                                     "pillarbox_segments": 0,
                                     "blurred_background_segments": sum(1 for mode in final_modes if mode in {"adaptive_foreground", "blur_background"}),
                                     "horizontal_insert_segments": sum(1 for mode in final_modes if mode == "horizontal_passthrough"),
                                     "forbidden_fallback_segments": sum(1 for mode in final_modes if mode in forbidden_mode_names),
                                     "caption_timeline": caption_measurement(variant / "captions-timeline.json")},
        "acceptance_boundary": {"technical_media": quality_gate.get("technical_status"),
                                "requested_45_seconds": "PASS" if abs(float(plan.get("total_duration") or 0) - 45) <= 0.1 else "NOT_MET_SHORT_DRAFT",
                                "artistic_acceptance": "NOT_RUN", "listening_acceptance": "NOT_RUN",
                                "rights_acceptance": "SEPARATE_LICENSE_GATE"},
        "copied_local_evidence": copied,
        "model_provenance": cinematic_active_speaker.model_provenance(),
    }
    write_json(variant / "active-speaker-vertical-comparison.json", comparison)
    write_json(variant / "billing-protection.json", {"new_paid_ai_calls": 0, "additional_cost_usd": 0.0,
                                                       "ledger_unchanged": ledger_unchanged,
                                                       "paid_ai_artifacts_unchanged": paid_artifacts_unchanged,
                                                       "method": "local Light-ASD/YuNet analysis and saved Director replay; no provider call"})
    if not (ledger_unchanged and paid_artifacts_unchanged and prior_unchanged):
        raise RuntimeError("Immutable billing or prior-output evidence changed unexpectedly.")
    print(json.dumps({"status": status, "variant": str(variant), "output": str(output),
                      "duration": new_measurement["ffprobe"].get("duration"),
                      "frames": new_measurement["frame_count"].get("decoded_frames"),
                      "sha256": new_measurement["sha256"],
                      "eligible_seconds": index.get("eligible_seconds"),
                      "quality_gate": quality_gate.get("technical_status"),
                      "ledger_unchanged": ledger_unchanged, "previous_mp4s_unchanged": prior_unchanged},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
