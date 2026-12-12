"""Render prepared Editorial Intelligence V1.1 candidates through the native pipeline.

This is a bounded production-validation replay.  It rebinds the prepared
source-bound complete units to the existing Cinematic Story planner and then
uses the existing caption, Signature and render/quality-gate path.  It never
calls ASR or an AI provider and never overwrites the production job output.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from studio import cinematic, cinematic_stage6d, media  # noqa: E402


PLAN_NAMES = {
    "editorial-c01-fake-family-confession": "editorial-v11-c01-fake-family-confession",
    "editorial-c02-spider-bite": "editorial-v11-c02-spider-bite-natural",
    "editorial-c03-border-secondary-line": "editorial-v11-c03-border-secondary-line",
}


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
    return {
        name: {
            "exists": (root / name).is_file(),
            "sha256": sha256(root / name) if (root / name).is_file() else None,
        }
        for name in names
    }


def full_decode(path: Path) -> dict:
    try:
        media.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0?",
                "-f",
                "null",
                "-",
            ],
            timeout=900,
        )
        return {"status": "PASS"}
    except Exception as exc:  # noqa: BLE001
        return {"status": "FAIL", "error": str(exc)[:400]}


def ffprobe_frames(path: Path) -> dict:
    raw = media.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=width,height,nb_read_frames,avg_frame_rate,r_frame_rate,duration",
            "-of",
            "json",
            str(path),
        ],
        timeout=180,
    )
    stream = (json.loads(raw).get("streams") or [{}])[0]
    return {
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "decoded_frames": int(stream.get("nb_read_frames") or 0),
        "avg_frame_rate": str(stream.get("avg_frame_rate") or ""),
        "r_frame_rate": str(stream.get("r_frame_rate") or ""),
        "stream_duration": float(stream.get("duration") or 0),
    }


def media_measurement(path: Path) -> dict:
    return {
        "path": str(path),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
        "ffprobe": cinematic._probe(path),
        "frame_count": ffprobe_frames(path),
        "full_decode": full_decode(path),
        "decoded_audio": cinematic._audio_metrics(path),
    }


def candidate_rows(candidate: dict, events: list[dict], blocks: list[dict]) -> list[dict]:
    by_event = {str(row.get("id")): row for row in events if isinstance(row, dict)}
    by_unit = {
        str(unit.get("id")): unit
        for block in blocks
        if isinstance(block, dict)
        for unit in block.get("dialogue_units") or []
        if isinstance(unit, dict) and unit.get("id")
    }
    block_by_unit = {
        str(unit.get("id")): str(block.get("id"))
        for block in blocks
        if isinstance(block, dict)
        for unit in block.get("dialogue_units") or []
        if isinstance(unit, dict) and unit.get("id")
    }
    selected = candidate.get("selected_source_intervals") or []
    rows = []
    for event_id in dict.fromkeys(str(row.get("event_id")) for row in selected):
        event = by_event.get(event_id)
        if not event:
            raise RuntimeError(f"missing_event:{event_id}")
        unit_ids = [
            str(row.get("unit_id"))
            for row in selected
            if str(row.get("event_id")) == event_id
        ]
        if any(unit_id not in by_unit for unit_id in unit_ids):
            raise RuntimeError(f"missing_canonical_unit:{event_id}")
        marked = copy.deepcopy(event)
        marked["_story_block_id"] = block_by_unit[unit_ids[0]]
        marked["_story_unit_ids"] = unit_ids
        marked["_story_units"] = [copy.deepcopy(by_unit[unit_id]) for unit_id in unit_ids]
        rows.append(marked)
    return rows


def make_notes(candidate: dict, events: list[dict], blocks: list[dict]) -> dict:
    selected = candidate.get("selected_source_intervals") or []
    rows = candidate_rows(candidate, events, blocks)
    report = {
        "status": "PASS",
        "method": "editorial_intelligence_v1_source_bound_replay",
        "story_first": True,
        "selected_source_intervals": copy.deepcopy(selected),
        "source_span_seconds": candidate.get("source_envelope_seconds"),
        "speech_seconds": candidate.get("natural_selected_duration_seconds"),
        "planned_output_duration_seconds": candidate.get("planned_output_duration_seconds"),
        "complete_unit_count": len(candidate.get("dialogue_units") or []),
    }
    if candidate.get("version") == "editorial-intelligence-v2":
        report.update({
            "editorial_intelligence": copy.deepcopy(candidate.get("editorial_v2") or {}),
            "editorial_strategy": candidate.get("editorial_strategy"),
            "structure": copy.deepcopy(candidate.get("structure") or {}),
            "hook_evidence": copy.deepcopy(candidate.get("hook_evidence") or {}),
            "payoff_evidence": copy.deepcopy(candidate.get("payoff_evidence") or {}),
            "source_gap_diagnostics": copy.deepcopy(candidate.get("source_gap_diagnostics") or {}),
            "visual_narrative": copy.deepcopy(candidate.get("visual_narrative") or {}),
            "pacing_policy": copy.deepcopy(candidate.get("pacing_policy") or {}),
        })
    return {
        "status": "available",
        "plan_source": "LOCAL_PLAN",
        "semantic_blocks": copy.deepcopy(blocks),
        "story_arc_selected_events": rows,
        "story_arc_selected_report": report,
    }


def validate_selected_units(candidate: dict) -> dict:
    intervals = candidate.get("selected_source_intervals") or []
    units = candidate.get("dialogue_units") or []
    sum_seconds = round(sum(float(row["end"]) - float(row["start"]) for row in intervals), 6)
    return {
        "status": "PASS" if len(intervals) == len(units) and all(row.get("source_interval_kind") == "complete_canonical_dialogue_unit" for row in intervals) else "FAIL",
        "unit_count": len(units),
        "interval_count": len(intervals),
        "sum_selected_source_intervals_seconds": sum_seconds,
        "published_natural_duration_seconds": candidate.get("natural_selected_duration_seconds"),
        "published_planned_duration_seconds": candidate.get("planned_output_duration_seconds"),
        "source_gap_seconds": candidate.get("source_gap_seconds"),
        "source_envelope_seconds": candidate.get("source_envelope_seconds"),
        "source_sha256": candidate.get("source_sha256"),
        "unit_ids": [str(unit.get("unit_id")) for unit in units],
    }


def render_candidate(root: Path, job: dict, candidate: dict, events: list[dict], scenes: list[dict], blocks: list[dict], canonical_path: Path, canonical: dict, music_analysis: dict, *, plan_names=None, caption_corrections=None) -> dict:
    candidate_id = str(candidate.get("candidate_id") or "")
    names = plan_names or PLAN_NAMES
    variant = root / names[candidate_id]
    output = variant / "result.mp4"
    if variant.exists() and output.exists():
        raise RuntimeError(f"refusing_to_overwrite_existing_render:{variant}")
    variant.mkdir(parents=True, exist_ok=True)

    source = root / "source.mkv"
    source_hash = sha256(source)
    protected_names = [
        "ai-budget-ledger.json",
        "ai-scene-selection.json",
        "global-discovery.json",
        "ai-request-audit.json",
        "ai-request-discovery.json",
        "ai-request-director.json",
        "director-report.json",
        "director-budget-report.json",
        "story-first-whole-arc-review-result.json",
    ]
    protected_before = artifact_hashes(root, protected_names)
    previous_mp4_hash = sha256(root / "result.mp4") if (root / "result.mp4").is_file() else None

    shutil.copy2(canonical_path, variant / canonical_path.name)
    options = cinematic.normalize_options(job.get("effective_options") or job.get("options") or {})
    options.update(
        {
            "ai_mode": "disabled",
            "ai_scene_selector": False,
            "duration_mode": "adaptive",
            "duration_min_seconds": 30,
            "duration_max_seconds": 60,
            "product_profile": "cinematic-story-v3",
            "edit_mode": "cinematic_story",
            "story_arc_mode": "story_first",
            "story_arc_require_candidate": True,
            "reuse_cached_dialogue": True,
            "_cinematic_story_local_selection": True,
            "_story_playback_speed_override": 1.0,
            "_cinematic_story_semantic_blocks": copy.deepcopy(blocks),
            "_cinematic_story_canonical_words": canonical.get("words") or [],
            "_speech_index_reference": cinematic._speech_index_reference(
                canonical_path, canonical, canonical.get("search_scope") or "full_source"
            ),
            "caption_display_corrections": copy.deepcopy(caption_corrections or []),
        }
    )
    if candidate_id in {
        "editorial-c02-spider-bite",
        "editorial-v2-c02-a-spider-compact",
        "editorial-v2-c02-b-spider-extended",
    }:
        # The prepared concept is a natural-speed dialogue montage.  Its
        # source soundtrack is retained, with a small local music attenuation
        # using the existing mix control because the source track otherwise
        # misses the native 6 dB speech/music floor by a measured fraction.
        options["music_volume_db"] = -4.0
    if candidate_id == "editorial-v2-c02-b-spider-extended":
        # The complete-unit natural duration is 52.132 s.  One smooth
        # transition frame would make the native solver fail closed on the
        # frame-rounded capacity by 1 frame, so this comedy variant uses
        # explicit hard cuts rather than trimming speech or padding time.
        options["smooth_transitions"] = False
        options["transition_style"] = "hard_cut"
        options["beat_sync"] = False
        # Extended resolution uses steadier reaction framing; Smart Reframe
        # remains enabled, while dynamic zoom is intentionally disabled.
        options["dynamic_zoom"] = False
        # Keep speech dominant while making the extended V2 mix a distinct
        # render from the retained V1.1 artifact.
        options["music_volume_db"] = -4.5
    if candidate_id == "editorial-v2-c04-money-renegotiation":
        # Preserve the natural complete-unit duration when music alignment
        # would otherwise consume the final frame of this compact story.
        options["smooth_transitions"] = False
        options["transition_style"] = "hard_cut"
        options["beat_sync"] = False
    active_path = root / "active-speaker-semantic-story-v3" / "active-speaker-index.json"
    active_index = read_json(active_path, {})
    if isinstance(active_index, dict):
        options["_active_speaker_index"] = active_index
    notes = make_notes(candidate, events, blocks)
    source_info = cinematic.validate_video(source)
    music = job.get("selected_music") if isinstance(job.get("selected_music"), dict) else None
    music_path = Path(str((music or {}).get("path") or "")) if music else None
    if music_path and not music_path.is_file():
        raise RuntimeError(f"saved_music_missing:{music_path}")

    plan = cinematic.make_plan(
        source,
        source_info,
        copy.deepcopy(scenes),
        options,
        music,
        music_analysis,
        "Editorial Intelligence V1.1 source-bound candidate replay through existing Timeline Solver",
        [],
        ai_notes=notes,
        events=copy.deepcopy(events),
    )
    plan["source_sha256"] = source_hash
    plan["license"] = (music or {}).get("license") if music else {}
    plan["editorial_candidate_id"] = candidate_id
    plan["editorial_candidate_title"] = candidate.get("title")
    semantic_report = cinematic_stage6d.semantic_quality_report(plan)
    if semantic_report.get("status") != "PASS":
        raise RuntimeError(f"semantic_quality_gate:{semantic_report.get('errors')}")

    replay_job = {
        "id": f"{job.get('id')}-{candidate_id}",
        "dir": str(variant),
        "source_path": str(source),
        "source_sha256": source_hash,
        "_speech_index_sha256": source_hash,
        "audio_track": job.get("audio_track"),
        "effective_options": options,
        "reuse_cached_dialogue": True,
    }
    caption_result = cinematic.prepare_captions(replay_job, source, plan, options, existing_words=[])
    plan["captions"] = caption_result
    cinematic._json_write(variant / "editorial-candidate.json", candidate)
    cinematic._json_write(variant / "source-bound-validation.json", validate_selected_units(candidate))
    cinematic._json_write(variant / "edit-plan.json", plan)
    plan_gate = cinematic._persist_plan_only_reports(replay_job, plan, source_info["duration"])
    render_result = cinematic.render_plan(source, music_path, plan, options, output, captions_ass=variant / "captions.ass")
    quality_gate = cinematic.quality_gate(plan, output, variant / "captions-timeline.json", variant / "captions.ass")
    cinematic._json_write(variant / "quality-gate.json", quality_gate)
    measurement = media_measurement(output)
    protected_after = artifact_hashes(root, protected_names)
    previous_mp4_after = sha256(root / "result.mp4") if (root / "result.mp4").is_file() else None
    immutable = {
        "source_sha256_before": source_hash,
        "source_sha256_after": sha256(source),
        "previous_production_mp4_unchanged": previous_mp4_hash == previous_mp4_after,
        "previous_production_mp4_sha256": previous_mp4_after,
        "protected_artifacts_unchanged": protected_before == protected_after,
        "protected_before": protected_before,
        "protected_after": protected_after,
    }
    report = {
        "version": "editorial-intelligence-v11-production-validation-1",
        "candidate_id": candidate_id,
        "title": candidate.get("title"),
        "variant": str(variant),
        "output": str(output),
        "candidate": validate_selected_units(candidate),
        "replay_options": {
            "playback_speed_override": options.get("_story_playback_speed_override"),
            "effective_music_volume_db": options.get("music_volume_db"),
            "asr_rerun": False,
            "paid_ai_calls": 0,
        },
        "semantic_review": semantic_report,
        "render": render_result,
        "quality_gate": quality_gate,
        "measurement": measurement,
        "plan_gate": plan_gate,
        "immutable_input_evidence": immutable,
        "acceptance_boundary": {
            "technical_media": quality_gate.get("technical_status"),
            "artistic_acceptance": "PENDING_USER_REVIEW",
            "listening_acceptance": "NOT_RUN",
            "rights_acceptance": "SEPARATE_LICENSE_GATE",
        },
    }
    cinematic._json_write(variant / "production-validation.json", report)
    if not immutable["previous_production_mp4_unchanged"] or not immutable["protected_artifacts_unchanged"]:
        raise RuntimeError("immutable_production_artifact_changed")
    print(
        json.dumps(
            {
                "status": "PASS" if quality_gate.get("technical_status") == "PASS" else "BLOCKED_TECHNICAL",
                "candidate_id": candidate_id,
                "output": str(output),
                "duration": measurement["ffprobe"].get("duration"),
                "frames": measurement["frame_count"].get("decoded_frames"),
                "sha256": measurement["sha256"],
                "semantic_quality": semantic_report.get("status"),
                "technical_errors": quality_gate.get("technical_errors") or [],
            },
            ensure_ascii=False,
        )
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Render prepared Editorial Intelligence V1.1 candidates locally.")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--user", default="u_local")
    parser.add_argument("--candidate-id", action="append", choices=sorted(PLAN_NAMES))
    args = parser.parse_args()
    root = REPO / "data" / "users" / args.user / "cinematic" / args.job_id
    job = read_json(root / "job.json", {})
    plans_data = read_json(root / "editorial-preview-plans.json", {})
    semantic_cache = read_json(root / "semantic-blocks-source.json", {})
    events_data = read_json(root / "event-analysis.json", {})
    scenes_data = read_json(root / "scene-analysis.json", {})
    music_analysis = read_json(root / "music-analysis.json", {})
    if not isinstance(job, dict) or not isinstance(plans_data, dict) or not isinstance(semantic_cache, dict):
        raise RuntimeError("editorial_saved_inputs_missing")
    plans = plans_data.get("plans") or []
    wanted = set(args.candidate_id or PLAN_NAMES)
    selected_plans = [row for row in plans if str(row.get("candidate_id")) in wanted]
    if {str(row.get("candidate_id")) for row in selected_plans} != wanted:
        raise RuntimeError("requested_editorial_candidate_missing")
    events = events_data.get("events") if isinstance(events_data, dict) else events_data
    scenes = scenes_data.get("scenes") if isinstance(scenes_data, dict) else scenes_data
    blocks = semantic_cache.get("blocks") or []
    events = events if isinstance(events, list) else []
    scenes = scenes if isinstance(scenes, list) else []
    if not events or not scenes or not blocks:
        raise RuntimeError("cached_source_semantics_missing")
    canonical_candidates = list(root.glob("speech-index-stage6e1-*.json"))
    canonical_path = max(
        canonical_candidates,
        key=lambda path: len((read_json(path, {}) or {}).get("words") or []),
        default=None,
    )
    if canonical_path is None:
        raise RuntimeError("canonical_full_source_speech_index_missing")
    canonical = read_json(canonical_path, {})
    if not isinstance(canonical, dict) or not canonical.get("words"):
        raise RuntimeError("canonical_full_source_speech_index_invalid")
    for candidate in selected_plans:
        render_candidate(root, job, candidate, events, scenes, blocks, canonical_path, canonical, music_analysis)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
