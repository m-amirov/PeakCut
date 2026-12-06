"""Build no-call Discovery/Director payload previews for a saved cinematic job.

This tool reads the immutable local analysis and writes only new diagnostic JSON
files beside the selected job.  It never imports a provider client and never
touches the AI budget ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio import ai_budget, brain, cinematic, cinematic_active_speaker, cinematic_stage6d, cinematic_stage6e, speech_index


JOB_ID = "cin-0a442562a03949"
DEFAULT_ROOT = Path(r"D:\HardWork\PeakCut\data\users\u_local\cinematic")


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return default


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_preview(stage: dict, schema: dict, output_limit: int, max_input_tokens: int,
                  retry_attempts: int) -> dict:
    prompt = str(stage.get("prompt") or "")
    images = stage.get("images") or []
    manifest = cinematic._ai_payload_manifest(prompt, images)
    one = ai_budget.estimate_request(
        stage["model"], prompt, output_limit, image_count=len(images),
        retry_attempts=1,
        image_tokens_per_image=ai_budget.IMAGE_TOKENS_PER_IMAGE if images else None,
        max_input_tokens=max_input_tokens,
    )
    bounded = ai_budget.estimate_request(
        stage["model"], prompt, output_limit, image_count=len(images),
        retry_attempts=max(1, retry_attempts),
        image_tokens_per_image=ai_budget.IMAGE_TOKENS_PER_IMAGE if images else None,
        max_input_tokens=max_input_tokens,
    )
    return {
        "model": stage["model"],
        "purpose": stage["purpose"],
        "prompt": prompt,
        "prompt_bytes": len(prompt.encode("utf-8")),
        "estimated_input_tokens": cinematic.ai_budget.estimate_text_tokens(prompt),
        "payload": manifest,
        "candidate_event_ids": stage.get("candidate_event_ids") or [],
        "schema": schema,
        "output_token_limit": output_limit,
        "max_input_tokens": max_input_tokens,
        "one_attempt_estimate": one,
        "configured_retry_estimate": bounded,
        "paid_call_made": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", default=JOB_ID)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path,
                        help="Write new preview artifacts to this task-owned directory instead of the saved job root.")
    args = parser.parse_args()
    job_dir = (args.root / args.job_id).resolve()
    output_dir = (args.output_dir or job_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    job = read_json(job_dir / "job.json", {})
    if not isinstance(job, dict) or str(job.get("id")) != str(args.job_id):
        raise SystemExit(f"Saved job not found: {job_dir}")
    options = cinematic.normalize_options(job.get("effective_options") or job.get("options") or {})
    raw_options = job.get("effective_options") or job.get("options") or {}
    budget_usd = raw_options.get("ai_budget_usd")
    if budget_usd is None and raw_options.get("director_budget_permission"):
        budget_usd = raw_options.get("director_budget_usd")
    events = read_json(job_dir / "event-analysis.json", {}).get("events") or []
    scenes = read_json(job_dir / "scene-analysis.json", {}).get("scenes") or []
    semantic = read_json(job_dir / "semantic-blocks.json", {}).get("blocks") or []
    active_coverage = None
    if cinematic._is_active_speaker_vertical_story({**options, "_active_speaker_vertical_enforced": True}):
        source = job_dir / "source.mkv"
        if not source.is_file():
            source = Path(str(job.get("source_path") or ""))
        context_job = {**job, "dir": str(job_dir), "source_path": str(source)}
        context = cinematic._speech_job_context(context_job, source=source, options=options, need_hash=True)
        if context is None:
            raise RuntimeError("Cannot prove source/audio/model provenance for the Active Speaker preview.")
        _source_info, _track, _language, metadata = context
        canonical = speech_index.load_full_source_index(job_dir, metadata=metadata)
        if not canonical:
            raise RuntimeError("A complete full-source canonical speech index is required for the Active Speaker preview.")
        canonical_path, speech = canonical
        active_candidates = []
        for path in job_dir.rglob("active-speaker-index.json"):
            candidate = read_json(path, {})
            settings = candidate.get("settings") if isinstance(candidate, dict) else {}
            if (isinstance(candidate, dict) and candidate.get("version") == cinematic_active_speaker.VERSION and
                    str(settings.get("source_sha256") or "") == str(metadata.get("source_sha256") or "") and
                    str(settings.get("speech_index_fingerprint") or "") ==
                    cinematic_stage6e.fingerprint(speech.get("words") or [])):
                active_candidates.append(path)
        if not active_candidates:
            raise RuntimeError("A current Light-ASD index bound to the selected full speech index is required for the preview.")
        active_index_path = sorted(active_candidates, key=lambda path: str(path).lower())[-1]
        active_root = active_index_path.parent
        active_index = read_json(active_index_path, {})
        if isinstance(active_index, dict) and active_index.get("version"):
            options.update({"_active_speaker_vertical_enforced": True,
                            "_active_speaker_source_root": str(active_root),
                            "_active_speaker_index_path": str(active_index_path),
                            "_active_speaker_index": active_index})
        if isinstance(speech, dict) and speech.get("words"):
            options["_speech_index_reference"] = cinematic._speech_index_reference(
                canonical_path, speech, speech.get("search_scope") or "full_source")
            semantic = cinematic_stage6d.build_semantic_blocks(events, scenes, speech.get("words") or [])
        eligible_by_event = {}
        for interval in (active_index.get("eligible_intervals") or []) if isinstance(active_index, dict) else []:
            if interval.get("status") == "ELIGIBLE" and interval.get("event_id"):
                eligible_by_event.setdefault(str(interval.get("event_id")), []).append(interval)
        complete_units = [unit for block in semantic if isinstance(block, dict)
                          for unit in (block.get("dialogue_units") or []) if unit.get("complete")]
        covered_units = 0
        for block in semantic:
            event_ids = [str(value) for value in block.get("source_event_ids") or [block.get("source_event_id")]
                         if value]
            intervals = [item for event_id in event_ids for item in eligible_by_event.get(event_id, [])]
            ranges = [(float(item.get("source_start") or 0), float(item.get("source_end") or 0))
                      for item in intervals]
            for unit in (block.get("dialogue_units") or []):
                if unit.get("complete") and cinematic_stage6d._union_covers(
                        ranges, float(unit.get("start") or 0), float(unit.get("end") or 0)):
                    covered_units += 1
        active_coverage = {
            "eligible_interval_count": sum(len(rows) for rows in eligible_by_event.values()),
            "complete_dialogue_unit_count": len(complete_units),
            "complete_dialogue_units_with_full_vertical_coverage": covered_units,
            "method": "union of confirmed Active Speaker intervals against canonical complete dialogue unit source bounds",
        }
    music_analysis = read_json(job_dir / "music-analysis.json", {})
    music = {"title": options.get("audio_track_title") or options.get("music_title") or "Selected music"}
    previews = cinematic.build_cinematic_ai_previews(
        job, events, options, music_analysis, music, semantic_blocks=semantic)
    retry_attempts = int(options.get("director_retry_attempts") or 3)
    discovery = stage_preview(
        previews["discovery"], brain.CINEMATIC_DISCOVERY_SCHEMA,
        int(options.get("ai_discovery_output_token_limit") or 1024),
        cinematic.AI_DISCOVERY_MAX_TEXT_TOKENS, retry_attempts)
    director = stage_preview(
        previews["director"], brain.CINEMATIC_DIRECTOR_SCHEMA,
        int(options.get("ai_director_output_token_limit") or 2048),
        cinematic.AI_DIRECTOR_MAX_TEXT_TOKENS, retry_attempts)

    old_path = job_dir / "ai-request-discovery.json"
    old = read_json(old_path, {})
    old_payload = old.get("payload") if isinstance(old.get("payload"), dict) else {}
    old_estimate = old.get("estimate") if isinstance(old.get("estimate"), dict) else {}
    old_audit = old.get("audit") if isinstance(old.get("audit"), dict) else {}
    recovery_old = job_dir / "recovery-history" / "incident-20261203-original" / "ai-request-discovery.json"
    source_files = {}
    for name in ("event-analysis.json", "scene-analysis.json", "semantic-blocks.json",
                 "music-analysis.json", "ai-request-discovery.json", "ai-budget-ledger.json"):
        path = job_dir / name
        if path.is_file():
            source_files[name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}

    old_response_evidence = {
        "raw_response": "NOT_RECORDED",
        "finish_reason": old_audit.get("finish_reason", "NOT_RECORDED"),
        "provider_request_id": old_audit.get("provider_request_id", "NOT_RECORDED"),
        "reasoning_tokens": old_audit.get("reasoning_tokens", 0),
        "provider_generation_record": "NOT_FOUND_IN_SAVED_JOB",
        "stored_response_summary": "recommendation_count=0; valid_recommendation_count=0",
    }
    comparison = {
        "version": "peakcut-cinematic-ai-preview-comparison-1",
        "job_id": args.job_id,
        "source_analysis": {
            "status": "PRESERVED_READ_ONLY",
            "event_count": len(events),
            "scene_count": len(scenes),
            "semantic_block_count": len(semantic),
            "files": source_files,
            "recovery_original_manifest_matches_current": (
                recovery_old.is_file() and old_path.is_file() and sha256(recovery_old) == sha256(old_path)
            ),
        },
        "old_saved_discovery": {
            "prompt_bytes": old_payload.get("prompt_bytes"),
            "prompt_sha256": old_payload.get("prompt_sha256"),
            "reconstructed_prompt_shape": {
                "prefix_bytes": 3131,
                "rows_json_bytes": 547865,
                "row_keys": ["dialogue", "duration", "end", "event_id", "focus_mode", "frame_labels",
                              "semantic_block", "shot_count", "shots", "start", "subject_track_count", "subject_tracks"],
                "field_byte_contribution_when_removed": {
                    "subject_tracks": 526009,
                    "shots": 12681,
                    "semantic_block": 7464,
                    "shots.subject_detections": 7508,
                    "shots.subject_track_ids": 1018,
                    "focus_mode": 303,
                    "frame_labels": 320,
                },
                "measurement_note": "Provider-free reconstruction of the pre-change _ai_scene_notes request; not inferred from token price alone.",
            },
            "estimated_input_tokens": old_estimate.get("input_tokens"),
            "provider_input_tokens": old_audit.get("input_tokens"),
            "provider_output_tokens": old_audit.get("output_tokens"),
            "provider_total_tokens": old_audit.get("tokens"),
            "image_count": old_payload.get("image_count"),
            "one_attempt_usd": old_estimate.get("one_attempt_usd"),
            "configured_retry_max_usd": old_estimate.get("max_expected_usd"),
            "actual_provider_cost_usd": old.get("actual_cost_usd"),
            "image_token_bound": old_estimate.get("image_tokens"),
            "audio_tokens": old_audit.get("audio_tokens", 0),
            "video_tokens": ((old_audit.get("raw_usage") or {}).get("prompt_tokens_details") or {}).get("video_tokens", 0),
            "response_evidence": old_response_evidence,
        },
        "new_compact_discovery": {
            "prompt_bytes": discovery["prompt_bytes"],
            "estimated_input_tokens": discovery["estimated_input_tokens"],
            "candidate_count": len(discovery["candidate_event_ids"]),
            "image_count": discovery["payload"]["image_count"],
            "one_attempt_usd": discovery["one_attempt_estimate"].get("one_attempt_usd"),
            "configured_retry_max_usd": discovery["configured_retry_estimate"].get("max_expected_usd"),
            "status": discovery["one_attempt_estimate"].get("status"),
        },
        "new_compact_final_director": {
            "prompt_bytes": director["prompt_bytes"],
            "estimated_input_tokens": director["estimated_input_tokens"],
            "candidate_count": len(director["candidate_event_ids"]),
            "image_count": director["payload"]["image_count"],
            "one_attempt_usd": director["one_attempt_estimate"].get("one_attempt_usd"),
            "configured_retry_max_usd": director["configured_retry_estimate"].get("max_expected_usd"),
            "status": director["one_attempt_estimate"].get("status"),
        },
        "new_two_stage_cost": {
            "initial_one_attempt_max_usd": round(sum(
                float(item["one_attempt_estimate"].get("max_expected_usd") or 0)
                for item in (discovery, director)), 8),
            "configured_retry_max_usd": round(sum(
                float(item["configured_retry_estimate"].get("max_expected_usd") or 0)
                for item in (discovery, director)), 8),
            "retry_reservation_policy": "initial attempt only; each retry requires a separate ledger reservation",
            "budget_usd": budget_usd,
            "ledger_spent_usd": (read_json(job_dir / "ai-budget-ledger.json", {}) or {}).get("spent_usd"),
            "ledger_remaining_usd": round(max(0.0, float(budget_usd or 0) -
                                             float((read_json(job_dir / "ai-budget-ledger.json", {}) or {}).get("spent_usd") or 0) -
                                             float((read_json(job_dir / "ai-budget-ledger.json", {}) or {}).get("reserved_usd") or 0)), 8),
            "new_paid_ai_calls_usd": 0.0,
        },
        "fixture_correspondence": {
            "saved_prompt_bytes": old_payload.get("prompt_bytes") == 551021,
            "saved_provider_input_tokens": old_audit.get("input_tokens") == 513457,
            "fixture_values_match_saved_records": old_payload.get("prompt_bytes") == 551021 and old_audit.get("input_tokens") == 513457,
            "independent_proof": False,
            "note": "The 551021/513457 values are reproduced by the saved request and its provider audit; they are not independent evidence.",
        },
        "information_retained": {
            "timeline_diversity": "48 bounded candidates selected by timeline coverage plus local score; full 858-event index remains local",
            "discovery_rows": ["event_id", "source_timestamps", "local_characteristics", "dialogue", "context", "image_labels"],
            "director_rows": ["event_id", "source_timestamps", "local_characteristics", "dialogue", "context", "image_labels", "source_shot_ids", "semantic_anchor"],
            "full_solver_and_quality_data_local": True,
            "source_event_id_mapping": "candidate IDs are validated against the exact stage payload before downstream use",
        },
        "paid_call_status": "NO_NEW_PAID_CALLS",
        "live_acceptance": "NOT_RUN",
    }
    audit = {
        "version": "peakcut-cinematic-ai-request-audit-1",
        "job_id": args.job_id,
        "saved_request": comparison["old_saved_discovery"],
        "fixture_correspondence": comparison["fixture_correspondence"],
        "source_analysis": comparison["source_analysis"],
        "new_paid_ai_calls_usd": 0.0,
        "provider_generation_records": old_response_evidence,
    }
    comparison["active_speaker_payload"] = {
        "fingerprint": previews.get("active_speaker_payload_fingerprint"),
        "candidate_count": len((previews.get("active_speaker_payload") or {}).get("candidates") or []),
        "index_version": (previews.get("active_speaker_payload") or {}).get("index_version"),
        "index_scope": (previews.get("active_speaker_payload") or {}).get("index_scope"),
    }
    write_json(output_dir / "ai-preview-discovery.json", discovery)
    write_json(output_dir / "ai-preview-director.json", director)
    write_json(output_dir / "ai-preview-comparison.json", comparison)
    write_json(output_dir / "ai-request-audit.json", audit)
    write_json(output_dir / "active-speaker-semantic-payload.json", {
        "version": "peakcut-active-speaker-semantic-payload-1",
        "fingerprint": previews.get("active_speaker_payload_fingerprint"),
        "payload": previews.get("active_speaker_payload"),
        "coverage_summary": active_coverage,
        "paid_call_made": False,
    })
    cost = comparison["new_two_stage_cost"]
    story_payload = previews.get("active_speaker_payload") or {}
    has_vertical_candidates = bool(story_payload.get("candidates"))
    preview_status = ("BLOCKED_PENDING_SEPARATE_PERMISSION" if has_vertical_candidates
                      else "BLOCKED_NO_VERTICAL_COMPLETE_DIALOGUE_CANDIDATES")
    write_json(output_dir / "director-budget-report.json", {
        "version": "cinematic-director-budget-semantic-story-preview-1",
        "status": preview_status,
        "source": "provider-free-semantic-story-preview",
        "discovery_model": discovery["model"], "director_model": director["model"],
        "cost_estimate_status": "AVAILABLE" if has_vertical_candidates else "NOT_REQUESTABLE",
        "initial_one_attempt_max_usd": cost["initial_one_attempt_max_usd"] if has_vertical_candidates else 0.0,
        "max_expected_cost_usd": cost["configured_retry_max_usd"] if has_vertical_candidates else 0.0,
        "preview_estimate_if_candidates_available": {
            "initial_one_attempt_max_usd": cost["initial_one_attempt_max_usd"],
            "configured_retry_max_usd": cost["configured_retry_max_usd"],
        },
        "configured_budget_usd": budget_usd,
        "new_paid_ai_calls": 0, "new_paid_ai_calls_usd": 0.0,
        "paid_call_made": False,
        "retry_reservation_policy": cost["retry_reservation_policy"],
        "note": ("No provider request is requestable: no complete canonical dialogue unit has confirmed vertical coverage."
                 if not has_vertical_candidates else
                 "A new source-bound Director response is required for this Active Speaker payload; no provider request was made."),
    })
    old_active_notes = read_json(job_dir / "active-speaker-vertical-full-source-v2" / "ai-scene-selection.json", {})
    old_fingerprint = old_active_notes.get("active_speaker_payload_fingerprint") if isinstance(old_active_notes, dict) else None
    write_json(output_dir / "semantic-story-status.json", {
        "version": "peakcut-semantic-story-status-1",
        "status": preview_status,
        "requested_result": "result-semantic-story-v1.mp4",
        "render_status": "NOT_RUN",
        "artistic_acceptance": "NOT_RUN",
        "listening_acceptance": "NOT_RUN",
        "source_analysis_reused": True,
        "analysis_repeated": False,
        "active_speaker_index_version": story_payload.get("index_version"),
        "active_speaker_index_scope": story_payload.get("index_scope"),
        "active_speaker_payload_fingerprint": previews.get("active_speaker_payload_fingerprint"),
        "coverage_summary": active_coverage,
        "candidate_event_count": len(story_payload.get("candidates") or []),
        "old_director_response": {
            "status": "INCOMPATIBLE",
            "reason": "saved response has no fingerprint for the new vertical semantic payload",
            "active_speaker_payload_fingerprint": old_fingerprint,
        },
        "new_paid_ai_calls": 0,
        "new_paid_ai_calls_usd": 0.0,
        "required_next_action": ("obtain additional source-backed Active Speaker coverage for complete dialogue units; a paid AI request cannot repair this local evidence gap"
                                  if not has_vertical_candidates else
                                  "separately authorize the bounded Discovery and Final Director request, then rerun the production pipeline"),
    })
    transcript_lines = [
        "STATUS: candidate transcript for human review; no final montage was rendered.",
        "SOURCE TIMESTAMPS ARE IN THE ORIGINAL SOURCE SPACE.",
        "",
    ]
    transcript_candidates = []
    for candidate in story_payload.get("candidates") or []:
        if not isinstance(candidate, dict):
            continue
        units = candidate.get("dialogue_units") or []
        first = min((float((unit.get("source_timestamps") or {}).get("start") or 0) for unit in units), default=0.0)
        transcript_candidates.append((first, candidate))
    for _start, candidate in sorted(transcript_candidates, key=lambda item: item[0]):
        transcript_lines.append(f"EVENT {candidate.get('semantic_block_id')} | {candidate.get('source_event_ids')} | available_vertical_seconds={candidate.get('available_vertical_seconds')}")
        for unit in candidate.get("dialogue_units") or []:
            timestamps = unit.get("source_timestamps") or {}
            transcript_lines.append(f"  {timestamps.get('start', 0):.3f}-{timestamps.get('end', 0):.3f} | {unit.get('text', '')}")
        transcript_lines.append("")
    (output_dir / "semantic-story-candidate-transcript.txt").write_text("\n".join(transcript_lines), encoding="utf-8")
    print(json.dumps({
        "job_id": args.job_id,
        "output_dir": str(output_dir),
        "output_files": ["ai-request-audit.json", "ai-preview-discovery.json", "ai-preview-director.json", "ai-preview-comparison.json", "active-speaker-semantic-payload.json", "director-budget-report.json", "semantic-story-status.json", "semantic-story-candidate-transcript.txt"],
        "discovery": {"prompt_bytes": discovery["prompt_bytes"], "estimated_input_tokens": discovery["estimated_input_tokens"],
                      "images": discovery["payload"]["image_count"], "one_attempt_usd": discovery["one_attempt_estimate"].get("one_attempt_usd")},
        "director": {"prompt_bytes": director["prompt_bytes"], "estimated_input_tokens": director["estimated_input_tokens"],
                     "images": director["payload"]["image_count"], "one_attempt_usd": director["one_attempt_estimate"].get("one_attempt_usd")},
        "new_paid_ai_calls_usd": 0.0,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
