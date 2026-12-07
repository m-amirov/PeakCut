"""Replay a saved Discovery/Director answer through the local cinematic pipeline.

This command never calls an AI provider. It creates a separate variant folder,
reuses source-bound analysis and speech-index artifacts, renders one automatic
plan, and records immutable-input, billing, media and audio evidence.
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

from studio import cinematic, cinematic_stage6d, media  # noqa: E402


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return default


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
    decode = full_decode(path)
    audio = cinematic._audio_metrics(path)
    return {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size,
            "ffprobe": probe, "frame_count": frames, "full_decode": decode,
            "decoded_audio": audio}


def caption_measurement(path: Path) -> dict:
    data = read_json(path, {}) if path.is_file() else {}
    phrases = data.get("phrases") or [] if isinstance(data, dict) else []
    return {"exists": path.is_file(), "phrase_count": len(phrases),
            "short_fragment_count": sum(1 for phrase in phrases
                                         if len(str(phrase.get("text") or "").split()) <= 1),
            "texts": [str(phrase.get("text") or "") for phrase in phrases]}


def main() -> int:
    parser = argparse.ArgumentParser(description="Render a saved Director response without paid AI calls.")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--user", default="u_local")
    parser.add_argument("--variant", default="director-driven-v1")
    parser.add_argument("--output-name", default="result-director-driven-v1.mp4")
    parser.add_argument("--story-local", action="store_true",
                        help="Use the local source-bound Cinematic Story conversation planner without Director AI.")
    parser.add_argument("--story-caption-recheck", type=Path,
                        help="Apply a bounded, local source-bound ASR recheck to Story captions only.")
    parser.add_argument("--resume-incomplete", action="store_true",
                        help="Reuse a prior task-owned variant only when its output MP4 does not exist.")
    args = parser.parse_args()

    root = REPO / "data" / "users" / args.user / "cinematic" / args.job_id
    variant = root / args.variant
    output = variant / args.output_name
    if variant.exists():
        if not args.resume_incomplete or output.exists():
            if not args.resume_incomplete:
                raise RuntimeError(f"Refusing to overwrite existing variant directory: {variant}")
    else:
        variant.mkdir(parents=True)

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
    events = events if isinstance(events, list) else []
    scenes = scenes if isinstance(scenes, list) else []
    if not events or not scenes:
        raise RuntimeError("Saved event/scene analysis is missing.")

    ai_artifacts = ["ai-budget-ledger.json", "ai-scene-selection.json", "global-discovery.json",
                    "ai-request-audit.json", "ai-request-discovery.json", "ai-request-director.json",
                    "director-report.json", "director-budget-report.json"]
    prior_mp4s = {
        "original": root / "result.mp4",
        "improved": root / "quality-variant-local-v2" / "result-quality-v1.mp4",
    }
    input_hashes = artifact_hashes(root, ai_artifacts)
    prior_hashes = {name: {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}
                    for name, path in prior_mp4s.items() if path.is_file()}
    source_hash = sha256(source)

    canonical_path = None
    canonical_data = {}
    if args.story_local:
        canonical_candidates = [path for path in root.rglob("speech-index-stage6e1-*.json")
                                if len((read_json(path, {}) or {}).get("words") or []) > 1000]
        canonical_path = max(
            canonical_candidates,
            key=lambda path: (
                len((read_json(path, {}) or {}).get("words") or []),
                "active-speaker-vertical-full-source-v2" in str(path),
                "full-audio-previous" not in path.name,
            ),
            default=None,
        )
        if canonical_path is None or not canonical_path.is_file():
            raise RuntimeError("Canonical full-source speech index is missing.")

    # The speech index is source-bound local evidence. Copying it into the
    # variant lets the caption code use its normal cache contract without
    # writing any file under the production job root.
    copied_speech_index = []
    caption_recheck_data = None
    copied_caption_recheck = None
    if args.story_caption_recheck:
        recheck_path = args.story_caption_recheck.resolve()
        caption_recheck_data = read_json(recheck_path, None)
        if not isinstance(caption_recheck_data, dict):
            raise RuntimeError("Story caption recheck evidence is missing or invalid.")
        if str(caption_recheck_data.get("source_sha256") or "") != source_hash:
            raise RuntimeError("Story caption recheck source hash does not match the saved source.")
        if canonical_path is not None and str(caption_recheck_data.get("canonical_index_sha256") or "") != sha256(canonical_path):
            raise RuntimeError("Story caption recheck canonical-index hash does not match the selected full-source index.")
        copied_caption_recheck = variant / "story-caption-recheck.json"
        shutil.copy2(recheck_path, copied_caption_recheck)
    index_paths = [canonical_path] if canonical_path is not None else list(root.glob("speech-index-stage6e1-*.json"))
    for index_path in index_paths:
        destination = variant / index_path.name
        shutil.copy2(index_path, destination)
        copied_speech_index.append(destination.name)

    saved_options = job.get("effective_options") or job.get("options") or {}
    options = cinematic.normalize_options(saved_options)
    options["ai_mode"] = "disabled" if args.story_local else "cached"
    options["duration"] = 45
    options["reuse_cached_dialogue"] = True
    source_info = cinematic.validate_video(source)
    if caption_recheck_data is not None:
        options["_story_caption_recheck"] = caption_recheck_data
    music = job.get("selected_music") if isinstance(job.get("selected_music"), dict) else None
    music_path = Path(str((music or {}).get("path") or "")) if music else None
    if music_path and not music_path.is_file():
        raise RuntimeError(f"Saved music source is missing: {music_path}")

    if args.story_local:
        canonical_data = read_json(canonical_path, {})
        canonical_words = canonical_data.get("words") if isinstance(canonical_data, dict) else []
        if not isinstance(canonical_words, list) or not canonical_words:
            raise RuntimeError("Canonical speech index has no words.")
        story_blocks = cinematic_stage6d.build_semantic_blocks(events, scenes, canonical_words)
        options["_cinematic_story_semantic_blocks"] = story_blocks
        options["_cinematic_story_local_selection"] = True
        options["ai_scene_selector"] = False
        options["_speech_index_reference"] = cinematic._speech_index_reference(
            canonical_path, canonical_data, canonical_data.get("search_scope") or "full_source")
        asd_path = root / "active-speaker-semantic-story-v3" / "active-speaker-index.json"
        asd = read_json(asd_path, {})
        if isinstance(asd, dict):
            options["_active_speaker_index"] = asd
        notes = {"status": "not_requested", "semantic_blocks": story_blocks,
                 "concept": "Local source-bound Cinematic Story conversation; Director was not required."}
        cinematic._json_write(variant / "story-input-evidence.json", {
            "version": "cinematic-story-production-input-1",
            "canonical_speech_index": {"path": str(canonical_path), "sha256": sha256(canonical_path),
                                        "word_count": len(canonical_words),
                                        "metadata": canonical_data.get("metadata") or {},
                                        "stats": canonical_data.get("stats") or {}},
            "active_speaker_index": {"path": str(asd_path), "sha256": sha256(asd_path) if asd_path.is_file() else None,
                                     "loaded": isinstance(asd, dict)},
            "caption_source_bound_recheck": ({"path": str(copied_caption_recheck),
                                               "sha256": sha256(copied_caption_recheck),
                                               "model": caption_recheck_data.get("model"),
                                               "replacement_count": len(caption_recheck_data.get("replacements") or [])}
                                              if copied_caption_recheck and caption_recheck_data else None),
            "paid_ai_calls": 0, "director_required": False,
        })

    plan = cinematic.make_plan(
        source, source_info, scenes, options, music, music_analysis,
        ("local source-bound Cinematic Story conversation replay through existing Timeline Solver"
         if args.story_local else "saved Discovery/Director replay through Director-driven Timeline Solver"),
        [], ai_notes=notes, events=events)
    plan["source_sha256"] = source_hash
    plan["license"] = (music or {}).get("license") if music else {}
    semantic_report = cinematic_stage6d.semantic_quality_report(plan)
    if semantic_report.get("status") != "PASS":
        raise RuntimeError(f"Director sequence validation failed: {semantic_report.get('errors')}")

    replay_job = {"id": f"{args.job_id}-{args.variant}", "dir": str(variant),
                  "source_path": str(source), "source_sha256": source_hash,
                  "_speech_index_sha256": source_hash,
                  "audio_track": job.get("audio_track"),
                  "effective_options": options, "reuse_cached_dialogue": True}
    caption_result = cinematic.prepare_captions(replay_job, source, plan, options, existing_words=[])
    plan["captions"] = caption_result
    cinematic._json_write(variant / "edit-plan.json", plan)
    plan_gate = cinematic._persist_plan_only_reports(replay_job, plan, source_info["duration"])
    if output.is_file() and args.resume_incomplete:
        render_result = {"status": "REUSED_EXISTING_RENDER", "path": str(output),
                         "note": "The prior render completed; only evidence collection was resumed."}
    else:
        render_result = cinematic.render_plan(source, music_path, plan, options, output,
                                              captions_ass=variant / "captions.ass")
    quality_gate = cinematic.quality_gate(plan, output, variant / "captions-timeline.json", variant / "captions.ass")
    cinematic._json_write(variant / "quality-gate.json", quality_gate)
    technical_warning = None
    if quality_gate.get("technical_status") != "PASS":
        technical_warning = {"status": "BLOCKED", "errors": quality_gate.get("technical_errors") or []}

    new_measurement = media_measurement(output)
    after_hashes = artifact_hashes(root, ai_artifacts)
    ledger_unchanged = input_hashes.get("ai-budget-ledger.json") == after_hashes.get("ai-budget-ledger.json")
    paid_artifacts_unchanged = input_hashes == after_hashes
    final_prior_hashes = {name: {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}
                          for name, path in prior_mp4s.items() if path.is_file()}
    prior_unchanged = prior_hashes == final_prior_hashes
    comparison = {
        "version": "cinematic-story-production-comparison-1" if args.story_local else "director-driven-comparison-1", "job_id": args.job_id,
        "new_paid_ai_calls": 0, "paid_ai_artifacts_unchanged": paid_artifacts_unchanged,
        "ledger_unchanged": ledger_unchanged, "previous_mp4s_unchanged": prior_unchanged,
        "input_artifacts": input_hashes, "input_artifacts_after": after_hashes,
        "previous": {name: {**value, "caption_timeline": caption_measurement(
            (root / "captions-timeline.json") if name == "original" else
            root / "quality-variant-local-v2" / "captions-timeline.json")}
                      for name, value in prior_hashes.items()},
        "director_driven": {**new_measurement,
                            "caption_timeline": caption_measurement(variant / "captions-timeline.json"),
                            "plan_gate": plan_gate, "render": render_result,
                            "semantic_review": semantic_report,
                            "director_sequence_original": plan.get("director_sequence_original"),
                            "director_sequence_effective": plan.get("director_sequence"),
                            "director_intent": (plan.get("timeline_diagnostics") or {}).get("director_intent"),
                            "warnings": plan.get("warnings") or []},
        "acceptance_boundary": {"technical_media": quality_gate.get("technical_status"),
                                "artistic_acceptance": "NOT_RUN",
                                "listening_acceptance": "NOT_RUN",
                                "rights_acceptance": "SEPARATE_LICENSE_GATE"},
        "technical_warning": technical_warning,
        "copied_local_evidence": copied_speech_index + ([copied_caption_recheck.name] if copied_caption_recheck else []),
    }
    cinematic._json_write(variant / ("cinematic-story-production-comparison.json" if args.story_local else "director-driven-comparison.json"), comparison)
    cinematic._json_write(variant / "billing-protection.json", {
        "new_paid_ai_calls": 0, "ledger_unchanged": ledger_unchanged,
        "paid_ai_artifacts_unchanged": paid_artifacts_unchanged,
        "method": ("no AI/provider function invoked; local source-bound Cinematic Story replay"
                   if args.story_local else "no AI/provider function invoked; saved Discovery/Director response replay only"),
    })
    if not (ledger_unchanged and paid_artifacts_unchanged and prior_unchanged):
        raise RuntimeError("Immutable billing or prior-output evidence changed unexpectedly.")
    print(json.dumps({"status": "PASS" if not technical_warning else "BLOCKED_TECHNICAL",
                      "variant": str(variant), "output": str(output),
                      "duration": new_measurement["ffprobe"]["duration"],
                      "frames": new_measurement["frame_count"]["decoded_frames"],
                      "sha256": new_measurement["sha256"],
                      "semantic_quality": semantic_report["status"],
                      "technical_errors": (quality_gate.get("technical_errors") or []),
                      "ledger_unchanged": ledger_unchanged, "previous_mp4s_unchanged": prior_unchanged},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
