"""Build and audit the Stage 6E.1 canonical source-time speech index.

This tool uses only the already-installed local sherpa-onnx Parakeet model.
It never calls a paid AI service and never rewrites the legacy ASR cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio import cinematic, cinematic_stage6d, config, fetch_model, media, speech_index, transcribe  # noqa: E402


DEFAULT_JOB = ROOT / "data/users/u_local/cinematic/cin-stage6d-semantic-guy-r46-audit"
AUDIT = ROOT / "docs/stage6e0_speech_detection_narrative_audit.json"


def load_json(path: Path, default):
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


def old_corrupted_words(job: Path, source: Path) -> list[dict]:
    """Reproduce the pre-6E.1 reader for an evidence-only before snapshot."""
    rows = []
    for name in ("dialogue-search.json", "words.json", "transcript.json", "captions.json"):
        data = load_json(job / name, None)
        selected = data.get("words") if isinstance(data, dict) else data
        if isinstance(data, dict) and not isinstance(selected, list):
            selected = data.get("segments")
        if isinstance(selected, list):
            rows.extend(selected)
    cache = load_json(job / "caption-asr-cache.json", None)
    if isinstance(cache, dict) and isinstance(cache.get("entries"), dict):
        stat = source.stat()
        meta = cache.get("_meta") if isinstance(cache.get("_meta"), dict) else {}
        if int(meta.get("source_size") or -1) == int(stat.st_size) and int(meta.get("source_mtime_ns") or -1) == int(stat.st_mtime_ns):
            for entry in cache["entries"].values():
                if isinstance(entry, list):
                    rows.extend(entry)
    dedup = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            start = float(row.get("start", row.get("start_time", row.get("s"))))
            end = float(row.get("end", row.get("end_time", row.get("e", start))))
        except (TypeError, ValueError):
            continue
        text = str(row.get("text", row.get("word", row.get("content", row.get("w", "")))) or "").strip()
        if text and end >= start:
            dedup[(text.lower(), round(start, 3), round(end, 3))] = {"w": text, "s": round(start, 3), "e": round(end, 3)}
    return sorted(dedup.values(), key=lambda row: (row["s"], row["e"]))


def duplicate_score(text: str) -> int:
    words = [speech_index.normalised_text(row) for row in re.findall(r"\S+", text or "")]
    return sum(left and left == right for left, right in zip(words, words[1:]))


def select_problem_intervals(audit: dict, limit: int) -> list[dict]:
    preview = ((audit.get("narrative") or {}).get("utterance_preview") or [])
    candidates = [row for row in preview if isinstance(row, dict) and float(row.get("end") or 0) > float(row.get("start") or 0)]
    candidates.sort(key=lambda row: (-duplicate_score(str(row.get("text") or "")), float(row.get("start") or 0)))
    selected = []
    for row in candidates:
        start, end = float(row["start"]), float(row["end"])
        if any(abs(start - float(old["start"])) < 2.0 for old in selected):
            continue
        selected.append({"id": row.get("id") or f"dialogue-{len(selected) + 1:04d}", "start": round(start, 3),
                         "end": round(end, 3), "old_preview": str(row.get("text") or ""),
                         "duplicate_score": duplicate_score(str(row.get("text") or ""))})
        if len(selected) >= limit:
            break
    return sorted(selected, key=lambda row: row["start"])


def words_in(words: list[dict], start: float, end: float) -> list[dict]:
    return [row for row in words if float(row.get("e") or 0) > start and float(row.get("s") or 0) < end]


def text_of(words: list[dict]) -> str:
    return " ".join(str(row.get("w") or "") for row in words).strip()


def extract_fragment(source: Path, track: dict, start: float, end: float, destination: Path) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    media.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{max(0.1, end - start):.3f}",
               "-i", str(source), "-map", f"0:a:{int(track.get('audio_ordinal') or 0)}", "-vn", "-ac", "1", "-ar", "16000",
               "-c:a", "pcm_s16le", str(destination)], timeout=300)
    return {"path": str(destination.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(destination),
            "duration_seconds": round(end - start, 3)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, default=DEFAULT_JOB)
    parser.add_argument("--full", action="store_true", help="index the complete source instead of the ten audit intervals")
    parser.add_argument("--problem-limit", type=int, default=10)
    parser.add_argument("--window-seconds", type=float, default=24.0)
    parser.add_argument("--stride-seconds", type=float, default=16.0)
    parser.add_argument("--padding", type=float, default=8.0)
    parser.add_argument("--cancel-file", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/stage6e1_canonical_speech_index_r46.json")
    parser.add_argument("--report-md", type=Path, default=ROOT / "docs/stage6e1_canonical_speech_index_r46.md")
    args = parser.parse_args()
    job = args.job.resolve()
    saved_job = load_json(job / "job.json", {})
    source = Path(str(saved_job.get("source_path") or (load_json(job / "source-reference.json", {}) or {}).get("source") or "")).resolve()
    if not source.is_file():
        raise SystemExit(f"Source is missing: {source}")
    if not fetch_model.ready("ru"):
        raise SystemExit("The existing Russian Parakeet TDT v3 model is not installed; no download was attempted.")
    options = saved_job.get("effective_options") or saved_job.get("options") or {"audio_track_index": 0, "audio_language": "ru"}
    source_info = cinematic._probe(source)
    track = cinematic._selected_audio_stream(source_info, options)
    if not track:
        raise SystemExit("The selected MKV audio track is unavailable.")
    language = str(options.get("audio_language") or options.get("caption_language") or "ru").lower()
    last_hash_percent = [-1]

    def hash_progress(value):
        percent = int(value * 100)
        if percent != last_hash_percent[0]:
            last_hash_percent[0] = percent
            print(f"SOURCE_HASH_PROGRESS {value:.3f}", flush=True)

    source_digest = speech_index.source_sha256(source, progress=hash_progress)
    metadata = speech_index.cache_metadata(source_digest, track, language, transcribe.model_provenance(language))
    output = speech_index.index_path(job, metadata["cache_key"])
    existing = None
    if output.is_file():
        existing = load_json(output, None)
        if not isinstance(existing, dict) or existing.get("metadata") != metadata:
            existing = None
    if existing is None:
        migrated = speech_index.load_compatible_index(job, metadata)
        if migrated:
            _old_path, existing = migrated
    if args.full and isinstance(existing, dict):
        # A bounded audit run may have added padded problem-window hypotheses
        # before the full pass.  They are useful evidence, but must not alter
        # the deterministic whole-source index or its repeatability.
        full_ranges = speech_index.window_ranges(None, source_info["duration"], args.window_seconds,
                                                  args.stride_seconds, args.padding)
        full_ids = {f"asr:{start:.3f}:{end:.3f}" for start, end in full_ranges}
        existing = {**existing, "hypotheses": [row for row in existing.get("hypotheses") or []
                                                if str(row.get("window_id")) in full_ids]}
    audit = load_json(AUDIT, {})
    previous_report = load_json(args.report, {})
    if args.full:
        selected = [{"id": row.get("id", f"dialogue-{index + 1:04d}"), "start": row.get("source_start"),
                     "end": row.get("source_end"), "old_preview": row.get("previous_preview", ""),
                     "duplicate_score": 0}
                    for index, row in enumerate(previous_report.get("selected_problem_intervals") or [])
                    if row.get("source_start") is not None and row.get("source_end") is not None]
        if not selected:
            selected = select_problem_intervals(audit, max(1, args.problem_limit))
    else:
        selected = select_problem_intervals(audit, max(1, args.problem_limit))
    legacy_words = old_corrupted_words(job, source)

    def cancelled():
        return bool(args.cancel_file and args.cancel_file.is_file())

    def decode(start, end):
        wav = config.TMP_DIR / f"stage6e1-{uuid.uuid4().hex}.wav"
        try:
            media.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{max(0.1, end - start):.3f}",
                       "-i", str(source), "-map", f"0:a:{int(track['audio_ordinal'])}", "-vn", "-ac", "1", "-ar", "16000",
                       "-c:a", "pcm_s16le", str(wav)], timeout=300)
            return media.load_audio(wav)
        finally:
            wav.unlink(missing_ok=True)

    def progress(done, total, start, end, state):
        print(f"ASR_INDEX_PROGRESS {done}/{total} {start:.3f}-{end:.3f} {state}", flush=True)

    build_intervals = None if args.full else selected
    result = speech_index.build_from_audio(metadata, source.name, source_info["duration"], build_intervals, decode,
                                           lambda audio, lang: transcribe.transcribe(audio, lang=lang), language,
                                           existing_index=existing,
                                           window_seconds=args.window_seconds, stride_seconds=args.stride_seconds,
                                           padding=args.padding, cancel=cancelled, progress=progress, output_path=output)
    scenes_data = load_json(job / "scene-analysis.json", {})
    scenes = scenes_data.get("scenes") if isinstance(scenes_data, dict) else []
    units = cinematic_stage6d.build_dialogue_units(result.get("words") or [], scenes or [], context_complete=False)
    previous_candidates = int(((audit.get("narrative") or {}).get("complete_utterance_count") or 136))
    evidence_dir = job / "stage6e1-evidence"
    evidence_rows = []
    for index, row in enumerate(selected, 1):
        start, end = float(row["start"]), float(row["end"])
        new_rows = words_in(result.get("words") or [], start, end)
        old_rows = words_in(legacy_words, start, end)
        matching_units = [unit for unit in units if float(unit.get("end") or 0) > start and float(unit.get("start") or 0) < end]
        interval_rows = [item for item in result.get("intervals") or []
                         if float(item.get("source_end") or 0) > start and float(item.get("source_start") or 0) < end]
        interval_conflicts = [conflict for item in interval_rows for conflict in item.get("conflicts") or []
                              if float(conflict.get("source_e") or 0) > start
                              and float(conflict.get("source_s") or 0) < end]
        interval_hypothesis_ids = {str(item.get("window_id")) for item in result.get("hypotheses") or []
                                   if float(item.get("source_end") or 0) > start
                                   and float(item.get("source_start") or 0) < end
                                   and item.get("window_id")}
        fragment = extract_fragment(source, track, max(0.0, start - 1.0), min(float(source_info["duration"]), end + 1.0),
                                    evidence_dir / f"interval-{index:02d}-{start:.3f}-{end:.3f}.wav")
        evidence_rows.append({"id": row["id"], "source_start": start, "source_end": end,
                              "audio_fragment": fragment, "previous_text": text_of(old_rows),
                              "previous_preview": row.get("old_preview", ""), "canonical_text": text_of(new_rows),
                              "canonical_words": new_rows,
                              "conflicting_hypothesis_count": len(interval_conflicts),
                              "hypothesis_count": len(interval_hypothesis_ids),
                              "boundary_check": [{"complete": bool(unit.get("complete")),
                                                  "boundary_proof": unit.get("boundary_proof"),
                                                  "text": unit.get("text", "")} for unit in matching_units],
                              "human_transcription_verification": "NOT_RUN"})
    report = {"version": "stage6e1-canonical-speech-index-r46-1", "status": result.get("status"),
              "paid_ai_calls": 0, "human_transcription_verification": "NOT_RUN",
              "source": {"path": str(source.relative_to(ROOT)).replace("\\", "/"), "sha256": source_digest,
                         "duration_seconds": source_info["duration"]},
              "audio_track": track, "language": language, "model": transcribe.model_provenance(language),
              "metadata": metadata, "index_path": str(output.relative_to(ROOT)).replace("\\", "/"),
              "build": result.get("build", {}), "stats": result.get("stats", {}),
              "previous_complete_utterance_candidates": previous_candidates,
              "canonical_complete_utterance_candidates": sum(bool(unit.get("complete")) for unit in units),
              "canonical_incomplete_utterance_candidates": sum(not unit.get("complete") for unit in units),
              "selected_problem_intervals": evidence_rows,
              "limitations": ["Human listening/transcription verification was not run.",
                              "ASR word-count reduction is not an accuracy proof.",
                              "The canonical index contains source timestamps only; no timeline timestamps are stored."]}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# PeakCut Stage 6E.1 — Canonical Speech Index (r46)", "", f"Status: **{report['status']}**. Paid AI calls: **0**.", "",
             f"Source: `{report['source']['path']}`, SHA-256 `{source_digest}`.",
             f"Selected MKV track: ordinal **{track.get('audio_ordinal')}**, stream **{track.get('index')}**, language `{track.get('language')}`, title `{track.get('title')}`.",
             f"Canonical cache key: `{metadata['cache_key']}`; model `{metadata['model'].get('model_id')}`; algorithm `{metadata['algorithm_version']}`.", "",
             f"Old saved complete candidates: **{previous_candidates}**; canonical complete candidates in this run: **{report['canonical_complete_utterance_candidates']}**.",
             f"Canonical stats: {report['stats']}.", "", "Human transcription/listening verification: **NOT_RUN**.", "",
             "## Representative intervals", "", "| Source interval | Previous text | Canonical text | Conflicts | Boundary | Audio |", "|---:|---|---|---:|---|---|"]
    for row in evidence_rows:
        boundary = "; ".join(f"{item['boundary_proof']} ({'complete' if item['complete'] else 'incomplete'})" for item in row["boundary_check"]) or "unverified_context_boundary"
        lines.append(f"| {row['source_start']:.3f}–{row['source_end']:.3f} | {row['previous_text']} | {row['canonical_text']} | {row['conflicting_hypothesis_count']} / {row['hypothesis_count']} | {boundary} | `{row['audio_fragment']['path']}` |")
    lines += ["", "The old cache and MP4 artifacts were preserved.  This report does not claim ASR accuracy from a smaller word count and does not claim human listening acceptance."]
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"CANONICAL_INDEX {output}", flush=True)
    print(f"REPORT {args.report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
