"""Build the Stage 6E.2 Silero neural speech activity map for a saved job.

The command is local-only: it performs no AI calls, no rendering, and no
network operation.  It reuses the Stage 6E.1 canonical ASR index and writes a
checkpoint/cache beside the job.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio import cinematic, config, fetch_model, speech_index, speech_vad, transcribe  # noqa: E402


DEFAULT_JOB = ROOT / "data/users/u_local/cinematic/cin-stage6d-semantic-guy-r46-audit"
DEFAULT_MODEL = config.MODELS_DIR / speech_vad.MODEL_FILENAME
DEFAULT_REPORT = ROOT / "docs/stage6e2_neural_speech_vad_r46.json"
DEFAULT_REPORT_MD = ROOT / "docs/stage6e2_neural_speech_vad_r46.md"
DEFAULT_ASR_REPORT = ROOT / "docs/stage6e1_canonical_speech_index_r46.json"
DEFAULT_AUDIT = ROOT / "docs/stage6e0_speech_detection_narrative_audit.json"


def load_json(path: Path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return default


def _cancel_file(path: Path | None):
    return bool(path and Path(path).is_file())


def _union_seconds(ranges: list[tuple[float, float]]) -> float:
    merged = []
    for left, right in sorted((float(a), float(b)) for a, b in ranges if float(b) > float(a)):
        if merged and left <= merged[-1][1] + 0.001:
            merged[-1] = (merged[-1][0], max(merged[-1][1], right))
        else:
            merged.append((left, right))
    return round(sum(right - left for left, right in merged), 3)


def _representative_rows(report: dict, limit: int) -> list[dict]:
    rows = [row for row in report.get("selected_problem_intervals") or [] if isinstance(row, dict)]
    return rows[:max(0, int(limit))]


def _recovery(audit: dict, activity_map: dict) -> dict:
    previous = [row for row in audit.get("intervals") or []
                if isinstance(row, dict) and int((row.get("asr") or {}).get("word_count") or 0) == 0]
    recovered_speech, recovered_visual, remaining = [], [], []
    previous_ranges, speech_ranges, visual_ranges = [], [], []
    map_rows = activity_map.get("intervals") or []
    for row in previous:
        left, right = float(row.get("source_in") or 0), float(row.get("source_out") or 0)
        previous_ranges.append((left, right))
        hits = [item for item in map_rows if min(right, float(item.get("end") or 0)) - max(left, float(item.get("start") or 0)) > 0.001]
        states = sorted({str(item.get("state")) for item in hits})
        item = {"source_id": row.get("source_id"), "source_start": left, "source_end": right,
                "previous_status": row.get("human_speech_status"), "states": states,
                "speech_seconds": round(sum(max(0.0, min(right, float(x.get("end") or 0)) - max(left, float(x.get("start") or 0)))
                                          for x in hits if x.get("state") == "speech_active"), 3)}
        if "speech_active" in states:
            recovered_speech.append(item)
            speech_ranges.extend((max(left, float(hit.get("start") or 0)), min(right, float(hit.get("end") or 0)))
                                  for hit in hits if hit.get("state") == "speech_active")
        elif states and set(states).issubset({"non_speech_audio", "silence"}):
            recovered_visual.append(item)
            visual_ranges.append((left, right))
        else:
            remaining.append(item)
    return {
        "previously_unverified_count": len(previous),
        "previously_unverified_duration_seconds": _union_seconds(previous_ranges),
        "speech_recovered_count": len(recovered_speech),
        "speech_recovered_duration_seconds": _union_seconds(speech_ranges),
        "visual_non_speech_recovered_count": len(recovered_visual),
        "visual_non_speech_recovered_duration_seconds": _union_seconds(visual_ranges),
        "still_unconfirmed_count": len(remaining),
        "speech_recovered": recovered_speech,
        "visual_non_speech_recovered": recovered_visual,
        "still_unconfirmed": remaining,
    }


def _write_report_md(report: dict, path: Path) -> None:
    stats = report.get("stats") or {}
    model = report.get("model") or {}
    recovery = report.get("recovery") or {}
    lines = [
        "# PeakCut Stage 6E.2 — Neural Speech VAD (r46)", "",
        f"Status: **{report.get('status')}**. Paid AI calls: **0**.",
        f"Source: `{report.get('source', {}).get('path')}`, SHA-256 `{report.get('source', {}).get('sha256')}`.",
        f"Track: ordinal **{report.get('audio_track', {}).get('audio_ordinal')}**, stream **{report.get('audio_track', {}).get('index')}**, `{report.get('audio_track', {}).get('language')}` / `{report.get('audio_track', {}).get('title')}`.",
        f"Model: `{model.get('model_id')}`, sherpa-onnx `{model.get('runtime_version')}`, SHA-256 `{model.get('sha256')}`, size **{model.get('size_bytes')} bytes**, license **{model.get('license')}**.",
        f"Cache: `{report.get('map_path')}`, key `{report.get('metadata', {}).get('cache_key')}`.",
        f"Activity-map SHA-256: `{report.get('map_sha256')}`, size **{report.get('map_size_bytes')} bytes**.", "",
        "## Coverage and durations", "",
        f"Processed: **{report.get('coverage', {}).get('checked_seconds', 0):.3f} s**; processing time: **{report.get('performance', {}).get('processing_seconds')} s**; peak RAM: **{report.get('performance', {}).get('peak_rss_bytes')} bytes**.",
        f"Speech-active union: **{stats.get('union_speech_duration', 0):.3f} s**; non-speech audio: **{stats.get('union_non_speech_audio_duration', 0):.3f} s**; silence: **{stats.get('silence_duration', 0):.3f} s**; uncertain: **{stats.get('uncertain_duration', 0):.3f} s**; not checked: **{stats.get('unprocessed_duration', 0):.3f} s**.",
        f"Conflicts: **{stats.get('conflict_count', 0)}**. ASR windows: **{report.get('asr', {}).get('window_count', 0)}**, unverified: **{report.get('asr', {}).get('unverified_window_count', 0)}**.", "",
        "## Stage 6E.1 recovery audit", "",
        f"Previously unverified intervals: **{recovery.get('previously_unverified_count', 0)}** / **{recovery.get('previously_unverified_duration_seconds', 0):.3f} s**.",
        f"VAD speech recovered: **{recovery.get('speech_recovered_count', 0)}** / **{recovery.get('speech_recovered_duration_seconds', 0):.3f} s**; visual non-speech recovered: **{recovery.get('visual_non_speech_recovered_count', 0)}** / **{recovery.get('visual_non_speech_recovered_duration_seconds', 0):.3f} s**; still unconfirmed: **{recovery.get('still_unconfirmed_count', 0)}**.", "",
        "## Representative inference", "",
        "| ID | Source interval | VAD segments | Status |", "|---|---:|---:|---|",
    ]
    for row in report.get("representative_checks") or []:
        lines.append(f"| {row.get('id')} | {row.get('source_start'):.3f}–{row.get('source_end'):.3f} | {row.get('speech_segment_count')} | {row.get('status')} |")
    lines += ["", "Human listening/transcription verification: **NOT_RUN**.",
              "Automated VAD evidence is not artistic acceptance and does not prove absolute absence of speech on VAD-negative intervals."]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, default=DEFAULT_JOB)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--asr-report", type=Path, default=DEFAULT_ASR_REPORT)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--representative-limit", type=int, default=10)
    parser.add_argument("--threshold", type=float, default=speech_vad.DEFAULT_CONFIG["threshold"])
    parser.add_argument("--min-speech-duration", type=float, default=speech_vad.DEFAULT_CONFIG["min_speech_duration"])
    parser.add_argument("--min-silence-duration", type=float, default=speech_vad.DEFAULT_CONFIG["min_silence_duration"])
    parser.add_argument("--padding", type=float, default=speech_vad.DEFAULT_CONFIG["padding_seconds"])
    parser.add_argument("--cancel-file", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--report-md", type=Path, default=DEFAULT_REPORT_MD)
    args = parser.parse_args()
    job = args.job.resolve()
    saved_job = load_json(job / "job.json", {})
    source = Path(str(saved_job.get("source_path") or (load_json(job / "source-reference.json", {}) or {}).get("source") or "")).resolve()
    if not source.is_file():
        raise SystemExit(f"Source is missing: {source}")
    if not fetch_model.ready("ru"):
        raise SystemExit("The existing Russian Stage 6E.1 ASR model is not installed; no download was attempted.")
    options = saved_job.get("effective_options") or saved_job.get("options") or {"audio_track_index": 0, "audio_language": "ru"}
    source_info = cinematic._probe(source)
    track = cinematic._selected_audio_stream(source_info, options)
    if not track:
        raise SystemExit("The selected source audio track is unavailable.")
    language = str(options.get("audio_language") or options.get("caption_language") or "ru").lower()
    if _cancel_file(args.cancel_file):
        return 2
    last_hash_percent = [-1]

    def hash_progress(value):
        percent = int(value * 100)
        if percent != last_hash_percent[0]:
            last_hash_percent[0] = percent
            print(f"SOURCE_HASH_PROGRESS {value:.3f}", flush=True)

    source_digest = speech_index.source_sha256(source, cancel=lambda: _cancel_file(args.cancel_file), progress=hash_progress)
    asr_metadata = speech_index.cache_metadata(source_digest, track, language, transcribe.model_provenance(language))
    found_index = speech_index.load_matching_index(job, asr_metadata)
    if not found_index:
        raise SystemExit("The matching Stage 6E.1 canonical speech index was not found; no ASR index was fabricated.")
    index_path, canonical_index = found_index
    vad_config = speech_vad._normalise_config({"threshold": args.threshold,
                                                "min_speech_duration": args.min_speech_duration,
                                                "min_silence_duration": args.min_silence_duration,
                                                "padding_seconds": args.padding})
    model = speech_vad.model_provenance(args.model, vad_config)
    metadata = {"source_sha256": source_digest, "audio_track_id": speech_index.audio_track_id(track),
                "canonical_index_key": asr_metadata.get("cache_key", ""), "model": model,
                "config": vad_config, "algorithm_version": speech_vad.ALGORITHM_VERSION}
    metadata["cache_key"] = speech_vad.cache_key(source_digest, track, asr_metadata.get("cache_key", ""), model, vad_config)
    output = speech_vad.map_path(job, metadata["cache_key"])
    started = time.perf_counter()
    existing = speech_vad.load_matching_map(job, metadata)
    representative = []
    cache_reused = False
    if existing and existing[1].get("status") == "complete":
        output, activity_map = existing
        cache_reused = True
        print(f"VAD_MAP_CACHE_REUSED {output}", flush=True)
        prior_report = load_json(args.report, {})
        representative = list(prior_report.get("representative_checks") or []) if isinstance(prior_report, dict) else []
        if not representative:
            stage6e1_report = load_json(args.asr_report, {})
            for row in _representative_rows(stage6e1_report, args.representative_limit):
                left, right = float(row.get("source_start") or row.get("start") or 0), float(row.get("source_end") or row.get("end") or 0)
                result = speech_vad.infer_source(source, int(track.get("audio_ordinal") or 0), source_info["duration"], args.model,
                                                  vad_config, source_start=max(0.0, left - 1.0), source_end=min(source_info["duration"], right + 1.0),
                                                  cancel=lambda: _cancel_file(args.cancel_file))
                representative.append({"id": row.get("id"), "source_start": left, "source_end": right,
                                       "status": result.get("status"), "speech_segment_count": len(result.get("segments") or []),
                                       "checked_seconds": result.get("checked_seconds"), "processing_seconds": result.get("processing_seconds")})
    else:
        stage6e1_report = load_json(args.asr_report, {})
        for row in _representative_rows(stage6e1_report, args.representative_limit):
            left, right = float(row.get("source_start") or row.get("start") or 0), float(row.get("source_end") or row.get("end") or 0)
            result = speech_vad.infer_source(source, int(track.get("audio_ordinal") or 0), source_info["duration"], args.model,
                                              vad_config, source_start=max(0.0, left - 1.0), source_end=min(source_info["duration"], right + 1.0),
                                              cancel=lambda: _cancel_file(args.cancel_file),
                                              progress=lambda fraction, state, current, limit: print(
                                                  f"REPRESENTATIVE_PROGRESS {fraction:.3f} {state} {current:.3f}/{limit:.3f}", flush=True))
            representative.append({"id": row.get("id"), "source_start": left, "source_end": right,
                                   "status": result.get("status"), "speech_segment_count": len(result.get("segments") or []),
                                   "checked_seconds": result.get("checked_seconds"), "processing_seconds": result.get("processing_seconds")})
            if result.get("status") != "complete":
                activity_map = speech_vad.build_activity_map(source_digest, track, canonical_index, source_info["duration"], result,
                                                             model, vad_config, asr_metadata.get("cache_key", ""))
                speech_vad.atomic_write(output, activity_map)
                raise SystemExit("Representative VAD verification was cancelled; partial map was preserved.")
        inference = speech_vad.infer_source(source, int(track.get("audio_ordinal") or 0), source_info["duration"], args.model,
                                             vad_config, cancel=lambda: _cancel_file(args.cancel_file),
                                             progress=lambda fraction, state, current, limit: print(
                                                 f"VAD_PROGRESS {fraction:.3f} {state} {current:.3f}/{limit:.3f}", flush=True))
        activity_map = speech_vad.build_activity_map(source_digest, track, canonical_index, source_info["duration"], inference,
                                                     model, vad_config, asr_metadata.get("cache_key", ""))
        activity_map["metadata"] = {**metadata}
        speech_vad.atomic_write(output, activity_map)
        print(f"VAD_MAP_WRITTEN {output}", flush=True)
    audit = load_json(args.audit, {})
    stats = activity_map.get("stats") or {}
    report = {
        "version": "stage6e2-neural-speech-vad-r46-1", "status": activity_map.get("status"),
        "paid_ai_calls": 0, "human_listening_verification": "NOT_RUN",
        "source": {"path": str(source.relative_to(ROOT)).replace("\\", "/"), "sha256": source_digest,
                    "duration_seconds": source_info["duration"]},
        "audio_track": track, "model": model, "config": vad_config,
        "canonical_index": {"path": str(index_path.relative_to(ROOT)).replace("\\", "/"),
                             "key": asr_metadata.get("cache_key"), "version": canonical_index.get("version")},
        "metadata": {**metadata}, "map_path": str(output.relative_to(ROOT)).replace("\\", "/"),
        "map_sha256": speech_vad.sha256(output) if output.is_file() else None,
        "map_size_bytes": output.stat().st_size if output.is_file() else None,
        "cache_reused": cache_reused,
        "coverage": activity_map.get("coverage") or {}, "stats": stats,
        "asr": {"window_count": len(activity_map.get("asr_evidence", {}).get("windows") or []),
                 "unverified_window_count": activity_map.get("asr_evidence", {}).get("unverified_window_count", 0),
                 "word_count": activity_map.get("asr_evidence", {}).get("word_count", 0)},
        "performance": {"processing_seconds": activity_map.get("neural_vad_evidence", {}).get("inference", {}).get("processing_seconds"),
                        "peak_rss_bytes": activity_map.get("neural_vad_evidence", {}).get("inference", {}).get("peak_rss_bytes"),
                        "wall_seconds": round(time.perf_counter() - started, 3)},
        "representative_checks": representative,
        "recovery": _recovery(audit, activity_map),
        "limitations": activity_map.get("limitations") or [],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    _write_report_md(report, args.report_md)
    print(f"REPORT {args.report}", flush=True)
    print(f"VAD_SUMMARY speech={stats.get('union_speech_duration', 0):.3f} non_speech={stats.get('union_non_speech_audio_duration', 0):.3f} silence={stats.get('silence_duration', 0):.3f} uncertain={stats.get('uncertain_duration', 0):.3f} not_checked={stats.get('unprocessed_duration', 0):.3f} conflicts={stats.get('conflict_count', 0)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
