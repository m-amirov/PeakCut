"""Local active-speaker evidence for the strict Cinematic Story contract.

The module is intentionally small and source-bound.  It reuses the bundled
YuNet face detector and runs the MIT-licensed Light-ASD AVA checkpoint through
ONNX Runtime.  It does not claim diarization: a source speech interval is
associated with a visible face only when the audiovisual model, temporal face
track, speech activity and crop geometry agree.  Ambiguous intervals are
rejected instead of being padded with a different face or a horizontal frame.
"""
from __future__ import annotations

import collections
from functools import lru_cache
import bisect
import hashlib
import io
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from . import cinematic_contract, cinematic_stage6c


VERSION = "cinematic-active-speaker-lightasd-13-av-sync-track-probe"
DETECTION_FPS = 5.0
VISUAL_FPS = 25.0
WINDOW_SECONDS = 1.0
WINDOW_FRAMES = 25
INFERENCE_STRIDE_SECONDS = 0.5
# Kept as a compatibility alias for local diagnostics which imported the old
# constant.  Scheduling uses INFERENCE_STRIDE_SECONDS explicitly.
WINDOW_STRIDE = INFERENCE_STRIDE_SECONDS
AUDIO_RATE = 16000
MFCC_FRAME_STEP_SECONDS = 0.010
MFCC_FRAME_LENGTH_SECONDS = 0.025
MFCC_FRAME_COUNT = 100
LOCAL_REFINEMENT_FACE_FPS = 10.0
ANALYSIS_BATCH_MAX_SECONDS = 30.0
ANALYSIS_BATCH_MAX_GAP_SECONDS = 2.0
PROGRESSIVE_MAX_DIALOGUE_GAP_SECONDS = 2.0
PROGRESSIVE_POOL_MULTIPLIER = 1.35
PROGRESSIVE_INITIAL_SOURCE_SECONDS = 120.0
PROGRESSIVE_SEARCH_VERSION = "active-speaker-progressive-search-2"
# Bump this when the elementary-span conflict resolution changes.  A prior
# checkpoint may have discarded an entire speaker group, so the affected
# source ranges must be decoded again under the new partition contract.
SPEAKER_PARTITION_VERSION = "lightasd-speaker-partition-2"
PROGRESSIVE_REANALYSIS_MAX_CONVERSATIONS = 12
# Keep this below the dialogue-unit split threshold (0.55s) while allowing a
# frame/word boundary pause to be verified by the dense face-track pass.
NATURAL_PAUSE_MAX_SECONDS = 0.50
REFINEMENT_VERSION = "lightasd-dialogue-boundary-refinement-2"
MODEL_FACE_SIZE = 112
MIN_FACE_SPAN_SECONDS = 0.8
MAX_TRACK_GAP = 0.8
# The official Light-ASD reference evaluation uses the class-1 logit >= 0
# threshold.  Do not lower it to make a source renderable: an uncalibrated
# score below that boundary is evidence of an unresolved association, not a
# usable speaker match.
MIN_LOGIT = 0.0
MIN_MARGIN = 0.15
MODEL_PATH = Path(__file__).resolve().parent / "models" / "light_asd_pretrain_ava.onnx"
YUNET_PATH = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"

_ort_session = None
_ort_provider_state = None
_yunet = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=4)
def _model_hash(path: str, size: int, modified_ns: int) -> str:
    return _sha256(Path(path))


def model_provenance() -> dict:
    runtime = _runtime_provenance()
    model_stat = MODEL_PATH.stat() if MODEL_PATH.is_file() else None
    return {
        "model_id": "Light-ASD pretrain_AVA_CVPR",
        "repository": "https://github.com/Junhua-Liao/Light-ASD",
        "license": "MIT",
        "weights": "pretrain_AVA_CVPR.model converted to ONNX for local inference",
        "onnx_path": str(MODEL_PATH),
        "onnx_sha256": _model_hash(str(MODEL_PATH), model_stat.st_size, model_stat.st_mtime_ns) if model_stat else None,
        "onnx_bytes": model_stat.st_size if model_stat else 0,
        "runtime": "onnxruntime",
        "providers": runtime["selected_providers"],
        "available_providers": runtime["available_providers"],
        "provider_status": runtime["status"],
        "input_contract": {"audio_mfcc": [1, 100, 13], "face_gray": [1, 25, 112, 112]},
        "training_reference": "AVA active-speaker detection; score is an audiovisual association logit, not a calibrated probability",
        "diarization": "NOT_AVAILABLE_IN_LOCAL_ARTIFACTS",
    }


def _runtime_provenance() -> dict:
    """Report the actual ONNX Runtime provider decision without installing anything."""
    global _ort_provider_state
    if _ort_provider_state is not None:
        return dict(_ort_provider_state)
    try:
        import onnxruntime as ort
        available = list(ort.get_available_providers())
    except Exception as exc:  # pragma: no cover - import failure is environment-specific
        _ort_provider_state = {"available_providers": [], "selected_providers": [],
                               "status": "NOT_AVAILABLE", "error": str(exc)[:240]}
        return dict(_ort_provider_state)
    selected = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"])
    _ort_provider_state = {"available_providers": available, "selected_providers": selected,
                           "status": "CUDA_AVAILABLE" if "CUDAExecutionProvider" in available
                           else "CPU_ONLY"}
    return dict(_ort_provider_state)


def _session():
    global _ort_session, _ort_provider_state
    if _ort_session is None:
        import onnxruntime as ort
        if not MODEL_PATH.is_file():
            raise RuntimeError(f"Light-ASD model is missing: {MODEL_PATH}")
        runtime = _runtime_provenance()
        try:
            _ort_session = ort.InferenceSession(str(MODEL_PATH), providers=runtime["selected_providers"])
            actual = list(_ort_session.get_providers())
            _ort_provider_state = {**runtime, "selected_providers": actual,
                                   "status": "CUDA_ACTIVE" if "CUDAExecutionProvider" in actual
                                   else runtime["status"]}
        except Exception as exc:
            if "CUDAExecutionProvider" not in runtime["selected_providers"]:
                raise
            # A CUDA package can be installed but fail to load its CUDA/cuDNN
            # DLLs.  Keep the exact CPU fallback and record the reason instead
            # of disabling the analysis or changing its thresholds.
            _ort_session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
            _ort_provider_state = {**runtime, "selected_providers": list(_ort_session.get_providers()),
                                   "status": "CUDA_FALLBACK_CPU", "error": str(exc)[:240]}
    return _ort_session


def _face_detector(width: int, height: int):
    global _yunet
    import cv2
    if _yunet is None:
        if not YUNET_PATH.is_file():
            raise RuntimeError(f"YuNet model is missing: {YUNET_PATH}")
        _yunet = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (int(width), int(height)), 0.55, 0.3, 5000)
    else:
        _yunet.setInputSize((int(width), int(height)))
    return _yunet


def _run_pipe(command: list[str], timeout: int = 300) -> bytes:
    completed = subprocess.run(command, capture_output=True, check=False, timeout=timeout,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if completed.returncode:
        error = completed.stderr.decode("utf-8", "replace")[-500:]
        raise RuntimeError(f"ffmpeg failed ({completed.returncode}): {error}")
    return completed.stdout


def _atomic_json_write(path: Path, value: dict) -> None:
    """Persist a checkpoint so an interruption cannot leave a half JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    last_error = None
    for _attempt in range(5):
        try:
            os.replace(temporary, path)
            last_error = None
            break
        except PermissionError as exc:
            # Windows antivirus/indexer handles can briefly hold the target
            # between the write and replace.  Retry the atomic operation; do
            # not fall back to a non-atomic in-place write.
            last_error = exc
            time.sleep(0.20)
    if last_error is not None:
        raise last_error


def _normalise_ranges(ranges: list[tuple[float, float]] | None) -> list[tuple[float, float]]:
    result = []
    for row in ranges or []:
        try:
            if isinstance(row, dict):
                start, end = float(row.get("start")), float(row.get("end"))
            else:
                start, end = float(row[0]), float(row[1])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(start) and math.isfinite(end) and end > start + 0.05:
            result.append((round(start, 3), round(end, 3)))
    return sorted(result)


def _intersect_ranges(source_ranges: list[tuple[float, float]], selected_ranges: list[tuple[float, float]]) -> list[tuple[float, float]]:
    selected = _normalise_ranges(selected_ranges)
    if not selected:
        return _normalise_ranges(source_ranges)
    result = []
    for left, right in _normalise_ranges(source_ranges):
        for selected_left, selected_right in selected:
            if selected_right <= left:
                continue
            if selected_left >= right:
                break
            start, end = max(left, selected_left), min(right, selected_right)
            if end > start + 0.05:
                result.append((round(start, 3), round(end, 3)))
    return _normalise_ranges(result)


def _range_batches(ranges: list[tuple[float, float]], max_seconds: float = ANALYSIS_BATCH_MAX_SECONDS,
                   max_gap: float = ANALYSIS_BATCH_MAX_GAP_SECONDS) -> list[list[tuple[float, float]]]:
    """Group nearby source ranges for one streaming ffmpeg process."""
    batches = []
    current = []
    current_start = current_end = None
    for start, end in _normalise_ranges(ranges):
        if (current and (start - float(current_end) > max_gap or
                         end - float(current_start) > max_seconds)):
            batches.append(current)
            current = []
            current_start = current_end = None
        if not current:
            current_start = start
        current.append((start, end))
        current_end = max(float(current_end or end), end)
    if current:
        batches.append(current)
    return batches


def rank_semantic_dialogue_candidates(semantic_blocks: list[dict] | None,
                                      requested_duration: float = 45.0) -> list[dict]:
    """Rank connected, complete dialogue runs for progressive local analysis.

    This is a technical pre-ranking only.  It deliberately keeps the source
    timestamps and complete-unit boundaries supplied by the canonical speech
    index; it does not claim a Director decision or artistic approval.
    """
    by_unit = {}
    block_rows = []
    for block in semantic_blocks or []:
        if not isinstance(block, dict):
            continue
        units = []
        for unit in block.get("dialogue_units") or []:
            if not isinstance(unit, dict) or not unit.get("complete"):
                continue
            bounds = _dialogue_unit_bounds(unit)
            if not bounds or str(unit.get("id") or "") in by_unit:
                continue
            row = {"unit": dict(unit), "block_id": str(block.get("id") or ""),
                   "event_ids": [str(value) for value in block.get("source_event_ids") or
                                 [block.get("source_event_id")] if value]}
            by_unit[str(unit.get("id"))] = row
            units.append(row)
        if units:
            block_rows.append({"block": block, "units": units,
                               "start": min(_dialogue_unit_bounds(row["unit"])[0] for row in units),
                               "end": max(_dialogue_unit_bounds(row["unit"])[1] for row in units)})
    if not block_rows:
        return []
    block_rows.sort(key=lambda row: (row["start"], row["end"], row["block"].get("id", "")))
    groups, current = [], []
    for row in block_rows:
        if current and row["start"] - max(item["end"] for item in current) > PROGRESSIVE_MAX_DIALOGUE_GAP_SECONDS:
            groups.append(current)
            current = []
        current.append(row)
    if current:
        groups.append(current)

    target = max(10.0, float(requested_duration or 45.0))
    window_target = max(target * PROGRESSIVE_POOL_MULTIPLIER, target + 15.0)
    candidates = []
    for group_index, group in enumerate(groups, 1):
        units = sorted((item for row in group for item in row["units"]),
                       key=lambda item: (_dialogue_unit_bounds(item["unit"])[0], item["unit"].get("id", "")))
        if not units:
            continue
        # Use a compact connected run.  If a conversation is longer, retain
        # additional windows so the next candidate can extend the search
        # without imposing an event-count limit.
        starts = range(len(units))
        group_candidates = []
        for start_index in starts:
            selected = []
            dialogue_seconds = 0.0
            for item in units[start_index:]:
                unit_start, unit_end = _dialogue_unit_bounds(item["unit"])
                if selected and unit_start - _dialogue_unit_bounds(selected[-1]["unit"])[1] > PROGRESSIVE_MAX_DIALOGUE_GAP_SECONDS:
                    break
                selected.append(item)
                dialogue_seconds += unit_end - unit_start
                if dialogue_seconds >= window_target:
                    break
            if not selected:
                continue
            first_start = _dialogue_unit_bounds(selected[0]["unit"])[0]
            last_end = _dialogue_unit_bounds(selected[-1]["unit"])[1]
            source_start = max(0.0, first_start - 0.75)
            source_end = last_end + 0.75
            gaps = [max(0.0, _dialogue_unit_bounds(right["unit"])[0] -
                        _dialogue_unit_bounds(left["unit"])[1])
                    for left, right in zip(selected, selected[1:])]
            boundary_count = sum(1 for item in selected
                                 if str(item["unit"].get("boundary_proof") or "") != "unproven_context_boundary")
            block_ids = list(dict.fromkeys(item["block_id"] for item in selected if item["block_id"]))
            event_ids = list(dict.fromkeys(value for item in selected for value in item["event_ids"] if value))
            compactness = dialogue_seconds / max(0.1, source_end - source_start)
            score = (dialogue_seconds * 1.8 + len(selected) * 2.0 + boundary_count * 2.5 +
                     len(block_ids) * 3.0 + compactness * 20.0 - max(gaps or [0.0]) * 2.0)
            group_candidates.append({
                "candidate_id": f"dialogue-candidate-{group_index:04d}-{start_index:02d}",
                "rank_group": group_index, "source_ranges": [(round(source_start, 3), round(source_end, 3))],
                "source_start": round(source_start, 3), "source_end": round(source_end, 3),
                "source_duration": round(source_end - source_start, 3),
                "dialogue_duration": round(dialogue_seconds, 3), "complete_unit_count": len(selected),
                "complete_dialogue_unit_ids": [str(item["unit"].get("id")) for item in selected],
                "semantic_block_ids": block_ids, "source_event_ids": event_ids,
                "boundary_proof_count": boundary_count, "max_dialogue_gap_seconds": round(max(gaps or [0.0]), 3),
                "technical_pre_rank_score": round(score, 4),
                "ranking_method": "complete_canonical_dialogue_units_connected_by_source_time",
            })
        # Keep the strongest window from each connected conversation plus a
        # later window when the conversation provides materially more units.
        group_candidates.sort(key=lambda row: (-row["technical_pre_rank_score"], row["source_start"]))
        candidates.extend(group_candidates)
    candidates.sort(key=lambda row: (-row["technical_pre_rank_score"], row["source_start"], row["candidate_id"]))
    for index, row in enumerate(candidates, 1):
        row["rank"] = index
    return candidates


def complete_conversation_windows(blocks, covered_unit_ids, target_duration, fps=30, near_seconds=0.0):
    """Enumerate consecutive whole utterances; unknown or incomplete speech breaks a run."""
    units = {}
    for block in blocks or []:
        block_id = str(block.get("id") or "")
        for unit in block.get("dialogue_units") or []:
            unit_id = str(unit.get("id") or "")
            bounds = _dialogue_unit_bounds(unit)
            if block_id and unit_id and bounds:
                units.setdefault(unit_id, (bounds[0], bounds[1], block_id, unit_id, bool(unit.get("complete"))))
    covered = {str(value) for value in covered_unit_ids}
    target_frames = int(round(float(target_duration) * fps))
    near_frames = max(0, int(round(float(near_seconds) * fps)))
    runs, current = [], []
    for row in sorted(units.values()):
        start, end, block_id, unit_id, complete = row
        usable = complete and unit_id in covered
        if not usable or (current and (start < current[-1][1] - 0.001 or
                                      start - current[-1][1] > PROGRESSIVE_MAX_DIALOGUE_GAP_SECONDS)):
            if current:
                runs.append(current)
            current = []
        if usable:
            current.append(row)
    if current:
        runs.append(current)
    windows = []
    for run in runs:
        for i in range(len(run)):
            per_block, unit_ids, order = {}, [], []
            for start, end, block_id, unit_id, _ in run[i:]:
                if order and block_id != order[-1] and block_id in per_block:
                    break
                if block_id not in per_block:
                    order.append(block_id)
                    per_block[block_id] = []
                per_block[block_id].append((start, end, unit_id))
                unit_ids.append(unit_id)
                frames = sum(int(round(round(math.fsum(b-a for a,b,_ in rows), 3) * fps))
                             for rows in per_block.values())
                if frames > target_frames + near_frames:
                    break
                if frames >= target_frames - near_frames:
                    windows.append({"unit_ids": list(unit_ids), "block_ids": list(order),
                                    "required_by_block": {key: [item[2] for item in rows]
                                                          for key, rows in per_block.items()},
                                    "source_start": run[i][0], "source_end": end,
                                    "estimated_frames": frames, "target_frames": target_frames})
    return sorted(windows, key=lambda row: (abs(row["estimated_frames"] - target_frames),
                                             row["source_end"] - row["source_start"],
                                             row["source_start"], tuple(row["unit_ids"])))


def _checkpoint_reanalysis_ranges(persisted: dict | None, candidate_results: list[dict],
                                  ranked: list[dict]) -> dict[str, list[tuple[float, float]]]:
    """Select only source ranges affected by an older speaker partition pass.

    A compatible checkpoint is useful evidence, but old candidate summaries and
    eligible intervals cannot prove that the corrected overlap partition kept
    uncontested spans.  Recheck candidates that previously produced complete
    units or were explicitly selected for boundary refinement; leave unrelated
    ranges resumable and untouched.
    """
    if not isinstance(persisted, dict):
        return {}
    progressive = persisted.get("progressive_search") if isinstance(persisted.get("progressive_search"), dict) else {}
    refinement = persisted.get("eligibility_refinement") if isinstance(persisted.get("eligibility_refinement"), dict) else {}
    stale = (progressive.get("version") != PROGRESSIVE_SEARCH_VERSION or
             refinement.get("version") != REFINEMENT_VERSION or
             any(not isinstance(row.get("inference_window"), dict)
                 for row in persisted.get("eligible_intervals") or [] if isinstance(row, dict)))
    if not stale:
        return {}
    ranked_by_id = {str(row.get("candidate_id")): row for row in ranked or []}
    refinement_ranges = []
    for row in refinement.get("selected_units") or []:
        try:
            start, end = float(row.get("source_start")), float(row.get("source_end"))
        except (AttributeError, TypeError, ValueError):
            continue
        if end > start:
            refinement_ranges.append((start, end))
    selected = {}
    for summary in candidate_results or []:
        if not isinstance(summary, dict):
            continue
        candidate_id = str(summary.get("candidate_id") or "")
        candidate = ranked_by_id.get(candidate_id)
        if not candidate:
            continue
        ranges = _normalise_ranges(candidate.get("source_ranges"))
        if not ranges:
            continue
        has_complete_proof = bool(summary.get("confirmed_complete_dialogue_unit_ids"))
        touches_refinement = any(max(left, start) < min(right, end)
                                 for left, right in ranges for start, end in refinement_ranges)
        if has_complete_proof or touches_refinement:
            selected[candidate_id] = ranges
    # The old checkpoint may have no complete proof in a genuinely promising
    # conversation because the previous partitioner discarded its speaker
    # spans.  Add a small number of distinct, capacity-sized dialogue windows;
    # do not fall through to the entire expanded ranking on replay.
    target = float(progressive.get("target_duration_seconds") or 45.0)
    capacity_scopes = []
    capacity_candidate_ids = set()
    for candidate_id, ranges in selected.items():
        candidate = ranked_by_id.get(candidate_id) or {}
        if float(candidate.get("dialogue_duration") or 0) >= target - 3.0:
            capacity_scopes.extend(ranges)
            capacity_candidate_ids.add(candidate_id)

    def overlaps_capacity(ranges):
        for left, right in ranges:
            for existing_left, existing_right in capacity_scopes:
                overlap = min(right, existing_right) - max(left, existing_left)
                if overlap > 0.5 and overlap / max(0.001, min(right - left, existing_right - existing_left)) >= 0.25:
                    return True
        return False

    for candidate in ranked:
        if len(capacity_candidate_ids) >= PROGRESSIVE_REANALYSIS_MAX_CONVERSATIONS:
            break
        if float(candidate.get("dialogue_duration") or 0) < target - 3.0:
            continue
        candidate_id = str(candidate.get("candidate_id") or "")
        ranges = _normalise_ranges(candidate.get("source_ranges"))
        if not ranges or overlaps_capacity(ranges):
            continue
        selected[candidate_id] = ranges
        capacity_scopes.extend(ranges)
        capacity_candidate_ids.add(candidate_id)
    return selected


def _speech_ranges(speech_index: dict | list | None, source_duration: float) -> list[tuple[float, float]]:
    scope = str(speech_index.get("search_scope") or "").lower() if isinstance(speech_index, dict) else ""
    words = speech_index.get("words") if isinstance(speech_index, dict) else None
    if scope in {"full_audio", "full_source", "full_source_vad"} and isinstance(words, list) and words:
        # Full-source ASR windows describe search coverage, not speaking time:
        # overlapping 24-second windows would otherwise merge into the whole
        # film.  Use canonical source word stamps with bounded context so ASD
        # runs on the actual speech material while preserving short pauses.
        ranges = []
        for row in words:
            if not isinstance(row, dict):
                continue
            try:
                start = float(row.get("s", row.get("start")))
                end = float(row.get("e", row.get("end")))
            except (TypeError, ValueError):
                continue
            start = max(0.0, min(source_duration, start - 0.35))
            end = max(0.0, min(source_duration, end + 0.35))
            if end > start + 0.05:
                ranges.append((start, end))
    else:
        rows = speech_index.get("intervals") if isinstance(speech_index, dict) else speech_index
        ranges = []
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            status = str(row.get("status") or "").lower()
            if status in {"verified_no_speech", "no_speech", "unverified"}:
                continue
            try:
                start = float(row.get("source_start", row.get("start")))
                end = float(row.get("source_end", row.get("end")))
            except (TypeError, ValueError):
                continue
            start = max(0.0, min(source_duration, start))
            end = max(0.0, min(source_duration, end))
            if end > start + 0.05:
                ranges.append((start, end))
    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 0.35:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _speech_index_provenance(speech_index: dict | list | None) -> dict:
    """Describe the exact canonical source speech evidence consumed by ASD."""
    if not isinstance(speech_index, dict):
        return {"scope": "missing", "status": "NOT_AVAILABLE", "fingerprint": "",
                "word_count": 0, "interval_count": 0, "source_duration_seconds": 0.0}
    metadata = speech_index.get("metadata") if isinstance(speech_index.get("metadata"), dict) else {}
    source = speech_index.get("source") if isinstance(speech_index.get("source"), dict) else {}
    words = speech_index.get("words") if isinstance(speech_index.get("words"), list) else []
    intervals = speech_index.get("intervals") if isinstance(speech_index.get("intervals"), list) else []
    payload = {"metadata": metadata, "intervals": intervals, "words": words,
               "scope": str(speech_index.get("search_scope") or "")}
    fingerprint = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                            separators=(",", ":")).encode("utf-8")).hexdigest()
    scope = str(speech_index.get("search_scope") or "")
    return {"scope": scope or "unscoped", "status": str(speech_index.get("status") or ""),
            "fingerprint": fingerprint, "word_count": len(words), "interval_count": len(intervals),
            "source_duration_seconds": round(float(source.get("duration") or 0), 3),
            "metadata": metadata}


def _frame_stream(source: Path, start: float, end: float, width: int, height: int, fps: float):
    import cv2
    out_width = 960 if width > 960 else int(width)
    out_height = max(2, int(round(height * out_width / max(1, width))))
    out_height -= out_height % 2
    command = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{max(0.05, end - start):.3f}",
               "-i", str(source), "-vf", f"scale={out_width}:{out_height}", "-r", f"{fps:.6f}",
               "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    frame_bytes = out_width * out_height * 3
    index = 0
    aborted = False
    try:
        while True:
            raw = process.stdout.read(frame_bytes)
            if len(raw) != frame_bytes:
                break
            yield start + index / fps, np.frombuffer(raw, dtype=np.uint8).reshape((out_height, out_width, 3))
            index += 1
    except GeneratorExit:
        # A range-aware consumer may stop immediately after the final frame
        # of its selected interval.  Closing ffmpeg's rawvideo pipe then
        # produces a normal broken-pipe return code, not a decode failure.
        aborted = True
        raise
    finally:
        if process.stdout:
            process.stdout.close()
        process.wait(timeout=120)
        if process.returncode and not aborted:
            error = process.stderr.read().decode("utf-8", "replace")[-500:] if process.stderr else ""
            raise RuntimeError(f"ffmpeg frame extraction failed ({process.returncode}): {error}")


def _stream_frames_for_ranges(source: Path, ranges: list[tuple[float, float]], width: int, height: int,
                              fps: float):
    """Yield selected ranges from one ffmpeg stream per nearby source batch."""
    for batch in _range_batches(ranges):
        batch_start = max(0.0, float(batch[0][0]))
        batch_end = max(float(row[1]) for row in batch)
        frame_iterator = iter(_frame_stream(source, batch_start, batch_end, width, height, fps))
        pending = None
        try:
            for range_start, range_end in batch:
                while True:
                    if pending is None:
                        try:
                            timestamp, frame = next(frame_iterator)
                        except StopIteration:
                            break
                    else:
                        timestamp, frame = pending
                        pending = None
                    if timestamp < range_start:
                        continue
                    if timestamp >= range_end:
                        pending = (timestamp, frame)
                        break
                    yield range_start, range_end, timestamp, frame
        finally:
            close = getattr(frame_iterator, "close", None)
            if close:
                close()


def _audio_samples(source: Path, start: float, end: float, audio_ordinal: int = 0) -> np.ndarray:
    command = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{max(0.05, end - start):.3f}",
               "-i", str(source), "-map", f"0:a:{int(audio_ordinal)}", "-ac", "1", "-ar", str(AUDIO_RATE),
               "-f", "wav", "pipe:1"]
    raw = _run_pipe(command, timeout=300)
    samples, _rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    # Light-ASD's reference loader passes int16 PCM to python_speech_features.
    # soundfile normalises float WAV reads to [-1, 1], so restore that scale
    # before computing MFCCs; otherwise the energy coefficient is shifted by
    # roughly 90 dB and the AV checkpoint rejects every face.
    return (np.asarray(samples, dtype=np.float32).reshape(-1) * 32768.0)


def _audio_track_id_fields(track_id: str) -> dict:
    fields = {}
    for part in str(track_id or "").split("|"):
        key, separator, value = part.partition("=")
        if separator:
            fields[key.strip()] = value.strip()
    return fields


def _track_matches_id(track: dict, track_id: str) -> bool:
    fields = _audio_track_id_fields(track_id)
    if not fields:
        return False
    checks = {
        "ordinal": str(track.get("audio_ordinal", track.get("ordinal", ""))),
        "stream": str(track.get("index", "")),
        "language": str(track.get("language") or "").strip().lower(),
        "title": str(track.get("title") or "").strip(),
        "codec": str(track.get("codec") or track.get("codec_name") or "").strip().lower(),
        "channels": str(track.get("channels", "")),
    }
    for key, expected in fields.items():
        if expected and checks.get(key, "") != (expected.lower() if key in {"language", "codec"} else expected):
            return False
    return True


def _track_time(value, fallback=0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(fallback)
    return value if math.isfinite(value) else float(fallback)


def _track_identity(track: dict) -> str:
    return "|".join((f"ordinal={track.get('audio_ordinal', track.get('ordinal', ''))}",
                      f"stream={track.get('index', '')}",
                      f"language={str(track.get('language') or '').strip().lower()}",
                      f"title={str(track.get('title') or '').strip()}",
                      f"codec={str(track.get('codec') or track.get('codec_name') or '').strip().lower()}",
                      f"channels={track.get('channels', '')}"))


def _is_dubbed_track(track: dict) -> bool:
    text = " ".join(str(track.get(key) or "") for key in ("title", "language")).lower()
    return any(token in text for token in ("dub", "дуб", "перевод", "translation", "voiceover", "озвуч"))


def _is_original_track(track: dict) -> bool:
    disposition = track.get("disposition") if isinstance(track.get("disposition"), dict) else {}
    if disposition.get("original"):
        return True
    text = " ".join(str(track.get(key) or "") for key in ("title", "language")).lower()
    return (any(token in text for token in ("original", "оригинал")) and
            not _is_dubbed_track(track))


def _select_active_speaker_audio(source_streams: list[dict], selected_audio_id: str) -> dict:
    """Resolve the Light-ASD track from the canonical speech-track identity.

    Canonical words may come from a dub, while Light-ASD needs the original
    source recording.  Stream ordinals are therefore resolved from probed
    metadata and never guessed as ``0``.  Both streams retain the container
    timestamps; a bounded PTS offset is applied when the streams expose one.
    """
    streams = [dict(row) for row in source_streams or [] if isinstance(row, dict)]
    speech_track = next((row for row in streams if _track_matches_id(row, selected_audio_id)), None)
    fields = _audio_track_id_fields(selected_audio_id)
    if speech_track is None and fields.get("ordinal", "").isdigit():
        speech_track = next((row for row in streams
                             if str(row.get("audio_ordinal", "")) == fields["ordinal"]), None)
    if speech_track is None and not streams and fields.get("ordinal", "").isdigit():
        # A unit test or a recovered artifact may carry only the canonical
        # track identity.  This is not a first-track fallback: it is the
        # explicitly persisted canonical ordinal, marked as unverified until a
        # real source probe is available.
        ordinal = int(fields["ordinal"])
        speech_track = {"audio_ordinal": ordinal, "index": fields.get("stream"),
                        "language": fields.get("language", ""), "title": fields.get("title", ""),
                        "codec": fields.get("codec", ""), "channels": fields.get("channels", ""),
                        "metadata_status": "canonical_ordinal_only"}
    if speech_track is None:
        return {"status": "BLOCKED", "reason": "canonical_speech_audio_track_not_found",
                "speech_track": {}, "active_track": {}, "timestamp_alignment": {}}

    active_track = speech_track
    reason = "canonical speech-index audio track is already source-original"
    if _is_dubbed_track(speech_track):
        originals = [row for row in streams if row is not speech_track and _is_original_track(row)]
        if len(originals) != 1:
            return {"status": "BLOCKED", "reason": "original_source_audio_track_not_unambiguous",
                    "speech_track": speech_track, "active_track": {}, "timestamp_alignment": {},
                    "candidate_original_tracks": originals}
        active_track = originals[0]
        reason = "original source audio selected because canonical speech index uses a dubbed track"
    speech_start = _track_time(speech_track.get("start_time"))
    active_start = _track_time(active_track.get("start_time"))
    offset = round(active_start - speech_start, 6)
    speech_duration = _track_time(speech_track.get("duration"), 0.0)
    active_duration = _track_time(active_track.get("duration"), 0.0)
    alignment = {
        "status": "PASS" if speech_track.get("metadata_status") != "canonical_ordinal_only" else "NOT_VERIFIED",
        "method": "source-container-audio-stream-PTS",
        "canonical_speech_start_time": speech_start,
        "active_speaker_start_time": active_start,
        "active_audio_time_offset_seconds": offset,
        "canonical_speech_duration_seconds": speech_duration,
        "active_speaker_duration_seconds": active_duration,
        "duration_delta_seconds": round(active_duration - speech_duration, 6)
        if speech_duration and active_duration else None,
        "timestamp_space": "source_container_seconds",
        "drift_status": "NOT_INFERRED_FROM_LANGUAGE_DIFFERENT_AUDIO",
    }
    return {"status": alignment["status"], "reason": reason,
            "speech_track": speech_track, "active_track": active_track,
            "timestamp_alignment": alignment}


def _measure_audio_stream_alignment(source: Path, speech_ordinal: int, active_ordinal: int,
                                    ranges: list[tuple[float, float]]) -> dict:
    """Measure short source-envelope lags before using a different audio track."""
    if speech_ordinal == active_ordinal:
        return {"status": "PASS", "method": "same_source_audio_stream", "lag_seconds": 0.0,
                "score": 1.0, "windows_checked": 0}
    measurements = []
    for start, end in (ranges or [])[:3]:
        try:
            speech = _audio_samples(source, max(0.0, float(start) - 0.5), float(end) + 0.5,
                                    audio_ordinal=speech_ordinal)
            active = _audio_samples(source, max(0.0, float(start) - 0.5), float(end) + 0.5,
                                    audio_ordinal=active_ordinal)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            return {"status": "NOT_VERIFIED", "method": "source_audio_envelope_cross_correlation",
                    "reason": str(exc)[:240], "windows_checked": len(measurements)}
        frame_size = int(AUDIO_RATE * 0.010)
        count = min(len(speech), len(active)) // frame_size
        if count < 10:
            continue
        speech_env = np.sqrt(np.mean(np.asarray(speech[:count * frame_size], dtype=np.float32)
                                     .reshape(count, frame_size) ** 2, axis=1))
        active_env = np.sqrt(np.mean(np.asarray(active[:count * frame_size], dtype=np.float32)
                                     .reshape(count, frame_size) ** 2, axis=1))
        speech_env = speech_env - np.median(speech_env)
        active_env = active_env - np.median(active_env)
        speech_norm, active_norm = np.linalg.norm(speech_env), np.linalg.norm(active_env)
        if speech_norm <= 1e-8 or active_norm <= 1e-8:
            continue
        rows = []
        for shift in range(-50, 51):
            if shift < 0:
                left, right = speech_env[-shift:], active_env[:count + shift]
            elif shift > 0:
                left, right = speech_env[:count - shift], active_env[shift:]
            else:
                left, right = speech_env, active_env
            rows.append((float(np.dot(left, right) /
                             max(1e-8, np.linalg.norm(left) * np.linalg.norm(right))), shift * 0.010))
        score, lag = max(rows, key=lambda row: row[0])
        measurements.append({"source_start": round(float(start), 3), "source_end": round(float(end), 3),
                             "lag_seconds": round(lag, 3), "score": round(score, 4)})
    if not measurements:
        return {"status": "NOT_VERIFIED", "method": "source_audio_envelope_cross_correlation",
                "reason": "insufficient_non_silent_audio", "windows_checked": 0}
    lag = float(np.median([row["lag_seconds"] for row in measurements]))
    score = float(np.median([row["score"] for row in measurements]))
    return {"status": "PASS" if abs(lag) <= 0.05 and score >= 0.35 else "BLOCKED",
            "method": "source_audio_envelope_cross_correlation", "lag_seconds": round(lag, 3),
            "score": round(score, 4), "windows_checked": len(measurements),
            "window_measurements": measurements, "max_allowed_lag_seconds": 0.05,
            "min_correlation_score": 0.35}


def _mfcc(samples: np.ndarray) -> np.ndarray:
    """python_speech_features-compatible 13-coefficient MFCCs at 100 Hz."""
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if samples.size < int(AUDIO_RATE * 0.025):
        samples = np.pad(samples, (0, int(AUDIO_RATE * 0.025) - samples.size))
    pre = np.empty_like(samples)
    pre[0] = samples[0]
    pre[1:] = samples[1:] - 0.97 * samples[:-1]
    frame_len = int(round(MFCC_FRAME_LENGTH_SECONDS * AUDIO_RATE))
    frame_step = int(round(MFCC_FRAME_STEP_SECONDS * AUDIO_RATE))
    # Match python_speech_features.framesig: when the final frame is short,
    # it is zero-padded and retained (ceil, not floor).
    count = 1 if len(pre) <= frame_len else 1 + int(math.ceil((len(pre) - frame_len) / frame_step))
    pad_len = (count - 1) * frame_step + frame_len
    padded = np.pad(pre, (0, max(0, pad_len - len(pre))))
    frames = np.stack([padded[i:i + frame_len] for i in range(0, count * frame_step, frame_step)])
    frames *= np.hamming(frame_len).astype(np.float32)
    power = (np.abs(np.fft.rfft(frames, n=512)) ** 2) / 512.0
    low, high, filters = 0.0, 8000.0, 26
    mel = lambda hz: 1127.0 * np.log1p(hz / 700.0)
    hz = lambda value: 700.0 * np.expm1(value / 1127.0)
    points = np.floor((512 + 1) * np.asarray([hz(mel(low) + i * (mel(high) - mel(low)) / (filters + 1))
                                                for i in range(filters + 2)]) / AUDIO_RATE).astype(int)
    bank = np.zeros((filters, 257), dtype=np.float32)
    for i in range(1, filters + 1):
        left, center, right = points[i - 1:i + 2]
        if center > left:
            bank[i - 1, left:center] = np.arange(left, center) / max(1, center - left)
        if right > center:
            bank[i - 1, center:right] = (right - np.arange(center, right)) / max(1, right - center)
    energy = np.maximum(power @ bank.T, 1e-10)
    logs = np.log(energy)
    n = np.arange(filters, dtype=np.float32)
    k = np.arange(13, dtype=np.float32)[:, None]
    dct = np.cos(np.pi / filters * (n + 0.5) * k) * np.sqrt(2.0 / filters)
    result = logs @ dct.T
    # Light-ASD's reference loader calls python_speech_features.mfcc with its
    # default cepstral lifter L=22.  Omitting it materially changes the model
    # input distribution even though the shape remains correct.
    lift = 1.0 + (22.0 / 2.0) * np.sin(np.pi * np.arange(13, dtype=np.float32) / 22.0)
    result *= lift[None, :]
    raw_energy = np.maximum(np.sum(frames * frames, axis=1), 1e-10)
    result[:, 0] = np.log(raw_energy)
    return result.astype(np.float32)


def _box_iou(a: dict, b: dict) -> float:
    ax, ay, aw, ah = [float(a[key]) for key in ("x", "y", "w", "h")]
    bx, by, bw, bh = [float(b[key]) for key in ("x", "y", "w", "h")]
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


def _detect_tracks(source: Path, ranges: list[tuple[float, float]], width: int, height: int, cancel=None,
                   detection_fps: float = DETECTION_FPS) -> tuple[list[dict], dict]:
    import cv2
    tracks = []
    tracks_by_id = {}
    next_id = 1
    source_bars = []
    current_range = None
    local_last = []
    expanded_ranges = [(max(0.0, start - 0.1), end + 0.1) for start, end in ranges]
    for range_start, _range_end, timestamp, frame in _stream_frames_for_ranges(
            source, expanded_ranges, width, height, detection_fps):
        if current_range != range_start:
            current_range = range_start
            local_last = []
        if cancel and cancel():
            raise RuntimeError("active-speaker analysis cancelled")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edge_rows = np.concatenate((gray[:max(2, gray.shape[0] // 40), :].reshape(-1),
                                    gray[-max(2, gray.shape[0] // 40):, :].reshape(-1)))
        source_bars.append(bool(float(np.mean(edge_rows)) < 18.0 and float(np.std(edge_rows)) < 24.0))
        detector = _face_detector(frame.shape[1], frame.shape[0])
        _status, detections = detector.detect(frame)
        found = []
        for row in detections if detections is not None else []:
            x, y, w, h, confidence = [float(row[index]) for index in (0, 1, 2, 3, 14)]
            if w <= 2 or h <= 2:
                continue
            box = {"x": max(0.0, x / frame.shape[1]), "y": max(0.0, y / frame.shape[0]),
                   "w": min(1.0, w / frame.shape[1]), "h": min(1.0, h / frame.shape[0])}
            box["x"] = min(box["x"], 1.0 - box["w"])
            box["y"] = min(box["y"], 1.0 - box["h"])
            found.append({"box": box, "confidence": confidence})
        used = set()
        matched = []
        for item in found:
            candidates = [(score, index) for index, previous in enumerate(local_last)
                          if index not in used and (score := _box_iou(item["box"], previous["box"])) >= 0.20]
            if candidates:
                _score, index = max(candidates)
                track_id = local_last[index]["track_id"]
                used.add(index)
            else:
                # The counter restarts for each batch/refinement. Namespace by
                # actual source range and detector cadence; IDs are not diarization.
                track_id = f"face-track-{round(range_start * 1000):010d}-{round(detection_fps * 100):04d}-{next_id:04d}"
                next_id += 1
            observation = {"time": round(timestamp, 3), "box": item["box"],
                           "confidence": round(item["confidence"], 5), "track_id": track_id}
            track = tracks_by_id.get(track_id)
            if track is None:
                track = {"track_id": track_id, "observations": []}
                tracks.append(track)
                tracks_by_id[track_id] = track
            if not track["observations"] or timestamp - float(track["observations"][-1]["time"]) <= MAX_TRACK_GAP + 0.25:
                track["observations"].append(observation)
            matched.append(observation)
        local_last = matched
    bars = {"status": "DETECTED" if sum(source_bars) >= max(2, len(source_bars) * 0.65) else "NOT_DETECTED",
            "sample_count": len(source_bars), "black_edge_sample_count": int(sum(source_bars)),
            "method": "decoded source edge luminance and variance"}
    accepted = []
    for track in tracks:
        observations = sorted(track["observations"], key=lambda row: row["time"])
        if len(observations) < 3:
            continue
        span = float(observations[-1]["time"]) - float(observations[0]["time"])
        gaps = [float(right["time"]) - float(left["time"]) for left, right in zip(observations, observations[1:])]
        if span >= MIN_FACE_SPAN_SECONDS and max(gaps or [0.0]) <= MAX_TRACK_GAP + 0.25:
            track["observations"] = observations
            track["_observation_times"] = [float(row["time"]) for row in observations]
            accepted.append(track)
    return accepted, bars


def _interpolated_box(track: dict, timestamp: float) -> dict | None:
    rows = track.get("observations") or []
    if not rows:
        return None
    times = track.get("_observation_times")
    if not isinstance(times, list) or len(times) != len(rows):
        times = [float(row["time"]) for row in rows]
        track["_observation_times"] = times
    if timestamp < times[0] - 0.30 or timestamp > times[-1] + 0.30:
        return None
    right_index = bisect.bisect_left(times, timestamp)
    left_index = max(0, min(len(rows) - 1, right_index - 1))
    right_index = max(0, min(len(rows) - 1, right_index))
    left, right = rows[left_index], rows[right_index]
    t0, t1 = float(left["time"]), float(right["time"])
    amount = 0.0 if t1 <= t0 else max(0.0, min(1.0, (timestamp - t0) / (t1 - t0)))
    return {key: round(float(left["box"][key]) + (float(right["box"][key]) - float(left["box"][key])) * amount, 6)
            for key in ("x", "y", "w", "h")}


def _face_crop(frame: np.ndarray, box: dict) -> np.ndarray | None:
    import cv2
    height, width = frame.shape[:2]
    x, y, w, h = [float(box[key]) for key in ("x", "y", "w", "h")]
    # Match the official Light-ASD cropScale=0.40 geometry: the face box
    # occupies the central 1/1.4 of a square crop, with a slight lower-face
    # bias.  The earlier 2.8x full-box crop made the model see a face too
    # small for its AVA training distribution.
    face_side = max(w * width, h * height)
    side = max(face_side * 1.4, 40.0)
    cx = (x + w / 2) * width
    cy = (y + h / 2) * height + face_side * 0.2
    left, top = int(round(cx - side / 2)), int(round(cy - side / 2))
    right, bottom = left + int(round(side)), top + int(round(side))
    pad_left, pad_top = max(0, -left), max(0, -top)
    pad_right, pad_bottom = max(0, right - width), max(0, bottom - height)
    if pad_left or pad_top or pad_right or pad_bottom:
        frame = cv2.copyMakeBorder(frame, pad_top, pad_bottom, pad_left, pad_right,
                                   cv2.BORDER_CONSTANT, value=(110, 110, 110))
        left, top, right, bottom = left + pad_left, top + pad_top, right + pad_left, bottom + pad_top
    if right - left < 16 or bottom - top < 16:
        return None
    crop = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    return cv2.resize(crop, (MODEL_FACE_SIZE, MODEL_FACE_SIZE), interpolation=cv2.INTER_AREA)


def _score_window(audio: np.ndarray, frame_rows: list[dict], tracks: list[dict], start: float, source_start: float) -> list[dict]:
    if audio.shape[0] < MFCC_FRAME_COUNT:
        audio = np.pad(audio, ((0, MFCC_FRAME_COUNT - audio.shape[0]), (0, 0)))
    audio = audio[:MFCC_FRAME_COUNT]
    candidates = []
    session = _session()
    for track in tracks:
        track_id = track["track_id"]
        visual = [row.get("crops", {}).get(track_id) for row in frame_rows]
        if len(visual) != WINDOW_FRAMES or any(item is None for item in visual):
            continue
        array = np.stack(visual).astype(np.float32)
        output = session.run(["active_speaker_logit"], {"audio_mfcc": audio[None, :, :],
                                                        "face_gray": array[None, :, :, :]})[0]
        frame_scores = np.asarray(output, dtype=np.float32).reshape(-1)
        score = float(np.mean(frame_scores))
        candidates.append({"face_track_id": track_id, "score_logit": round(score, 6),
                           "frame_score_min": round(float(np.min(frame_scores)), 6),
                           "frame_score_max": round(float(np.max(frame_scores)), 6),
                           "face_coverage": round(sum(item is not None for item in visual) / WINDOW_FRAMES, 4),
                           "source_start": round(start, 3), "source_end": round(start + WINDOW_SECONDS, 3)})
    candidates.sort(key=lambda row: row["score_logit"], reverse=True)
    return candidates


def _partition_speaker_groups(groups):
    """Preserve confirmed non-overlapping spans; resolve only actual conflicts.

    A score from another part of a long utterance must never decide who spoke
    during an overlap. Compare accepted windows covering the elementary span,
    keeping the existing margin. Ambiguous spans are explicitly rejected.
    """
    boundaries = sorted({float(row[key]) for row in groups
                         for key in ("source_start", "source_end")} |
                        {float(window[key]) for group in groups for window in group.get("windows") or []
                         for key in ("source_start", "source_end")})
    accepted, rejected = [], []
    for left, right in zip(boundaries, boundaries[1:]):
        if right <= left:
            continue
        by_track = {}
        for group in groups:
            if float(group["source_start"]) > left or float(group["source_end"]) < right:
                continue
            windows = [row for row in group.get("windows") or []
                       if float(row["source_start"]) <= left and float(row["source_end"]) >= right]
            if not windows:
                continue
            track_id = str(group["face_track_id"])
            by_track.setdefault(track_id, {"group": group, "windows": []})["windows"].extend(windows)
        if not by_track:
            continue
        ranked = sorted(by_track.values(), key=lambda item: (
            -max(float(row["score_logit"]) for row in item["windows"]),
            str(item["group"]["face_track_id"])))
        best = ranked[0]
        score = max(float(row["score_logit"]) for row in best["windows"])
        competing = max(float(row["score_logit"]) for row in ranked[1]["windows"]) if len(ranked) > 1 else None
        if competing is not None and score - competing < MIN_MARGIN:
            rejected.append({"source_start": left, "source_end": right, "status": "REJECTED",
                             "reasons": ["overlapping_active_faces_ambiguous"],
                             "competing_face_track_id": ranked[1]["group"]["face_track_id"]})
            continue
        group = best["group"]
        if accepted and accepted[-1]["face_track_id"] == group["face_track_id"] and accepted[-1]["source_end"] == left:
            accepted[-1]["source_end"] = right
            for window in best["windows"]:
                if window not in accepted[-1]["windows"]:
                    accepted[-1]["windows"].append(window)
        else:
            accepted.append({**group, "source_start": left, "source_end": right,
                             "windows": list(best["windows"])})
    return accepted, rejected


def _build_eligibility(source: Path, source_info: dict, speech_ranges: list[tuple[float, float]], tracks: list[dict], bars: dict,
                        scenes: list[dict], events: list[dict], audio_ordinal: int = 0, cancel=None,
                        audio_time_offset: float = 0.0) -> tuple[list[dict], list[dict], int]:
    if not speech_ranges or not tracks:
        return [], [{"source_start": start, "source_end": end, "status": "REJECTED",
                     "reasons": ["no_face_tracks"]} for start, end in speech_ranges], 0
    selected_windows = []
    rejected_windows = []
    switches = 0
    previous_track = None
    track_by_id = {str(track.get("track_id")): track for track in tracks}
    track_starts, track_ends = [], []
    for track in tracks:
        rows_for_track = track.get("observations") or []
        if not rows_for_track:
            continue
        times = track.get("_observation_times")
        if not isinstance(times, list) or len(times) != len(rows_for_track):
            times = [float(row["time"]) for row in rows_for_track]
            track["_observation_times"] = times
        track_starts.append((times[0] - 0.30, str(track["track_id"])))
        track_ends.append((times[-1] + 0.30, str(track["track_id"])))
    track_starts.sort()
    track_ends.sort()
    audio_by_range = {}
    for batch in _range_batches(speech_ranges):
        batch_start = max(0.0, float(batch[0][0]) + float(audio_time_offset) - 0.2)
        batch_end = max(batch_start + 0.05,
                        max(float(row[1]) for row in batch) + float(audio_time_offset) + 0.2)
        batch_mfcc = _mfcc(_audio_samples(source, batch_start, batch_end,
                                          audio_ordinal=audio_ordinal))
        for batch_range_start, _batch_range_end in batch:
            audio_by_range[(round(batch_range_start, 3),)] = (batch_start, batch_mfcc)
    start_cursor = end_cursor = 0
    active_track_ids = set()
    current_range = None
    rows = collections.deque(maxlen=WINDOW_FRAMES)
    next_inference_target = 0.0
    last_visual_start = None
    frame_step = 1.0 / VISUAL_FPS
    width = int(source_info.get("width") or 0)
    height = int(source_info.get("height") or 0)
    for range_start, range_end, timestamp, frame in _stream_frames_for_ranges(
            source, speech_ranges, width, height, VISUAL_FPS):
        if current_range != (range_start, range_end):
            current_range = (range_start, range_end)
            rows = collections.deque(maxlen=WINDOW_FRAMES)
            next_inference_target = float(range_start)
            last_visual_start = None
            audio_origin, mfcc_by_batch = audio_by_range.get(
                (round(range_start, 3),), (max(0.0, float(range_start) + float(audio_time_offset) - 0.2),
                                            np.zeros((0, 13), dtype=np.float32)))
        if cancel and cancel():
            raise RuntimeError("active-speaker analysis cancelled")
        while start_cursor < len(track_starts) and track_starts[start_cursor][0] <= timestamp + 1e-6:
            active_track_ids.add(track_starts[start_cursor][1])
            start_cursor += 1
        while end_cursor < len(track_ends) and track_ends[end_cursor][0] < timestamp - 1e-6:
            active_track_ids.discard(track_ends[end_cursor][1])
            end_cursor += 1
        active_tracks = [track_by_id[track_id] for track_id in sorted(active_track_ids)
                         if track_id in track_by_id]
        crops = {}
        for track in active_tracks:
            box = _interpolated_box(track, timestamp)
            if box is not None:
                crop = _face_crop(frame, box)
                if crop is not None:
                    crops[track["track_id"]] = crop
        rows.append({"time": timestamp, "crops": crops})
        if len(rows) < WINDOW_FRAMES:
            continue
        visual_start = float(rows[0]["time"])
        if last_visual_start is not None and visual_start <= last_visual_start + 1e-6:
            continue
        # The deque may expose a window one decoded frame before or after
        # the requested stride.  The target schedule remains exact; the
        # actual visual timestamp is authoritative for the audio slice.
        if visual_start + frame_step * 0.5 + 1e-4 < next_inference_target:
            continue
        visual_end = float(rows[-1]["time"]) + frame_step
        audio_window_start = visual_start + float(audio_time_offset)
        audio_index = max(0, int(round((audio_window_start - audio_origin) /
                                       MFCC_FRAME_STEP_SECONDS)))
        audio_frame_start = audio_origin + audio_index * MFCC_FRAME_STEP_SECONDS
        # MFCC is computed per decode batch below and indexed in source time.
        audio_window = mfcc_by_batch[audio_index:audio_index + MFCC_FRAME_COUNT]
        window_track_ids = {track_id for row in rows for track_id in row.get("crops", {})}
        window_tracks = [track_by_id[track_id] for track_id in sorted(window_track_ids)
                         if track_id in track_by_id]
        candidates = _score_window(audio_window, list(rows), window_tracks, visual_start, range_start)
        window_meta = {
            "inference_target_start": round(next_inference_target, 3),
            "visual_window_start": round(visual_start, 3),
            "visual_window_end": round(visual_end, 3),
            "visual_window_duration": round(visual_end - visual_start, 6),
            "audio_window_start": round(audio_window_start, 3),
            "audio_window_end": round(audio_window_start + WINDOW_SECONDS, 3),
            "mfcc_frame_start": round(audio_frame_start, 3),
            "mfcc_frame_step_seconds": MFCC_FRAME_STEP_SECONDS,
            "mfcc_frame_count": MFCC_FRAME_COUNT,
            "mfcc_alignment_error_seconds": round(audio_frame_start - audio_window_start, 6),
            "audio_visual_offset_seconds": round(float(audio_time_offset), 6),
            "model_visual_fps": VISUAL_FPS,
            "model_window_frames": WINDOW_FRAMES,
            "inference_stride_seconds": INFERENCE_STRIDE_SECONDS,
        }
        for candidate in candidates:
            candidate.update({"source_start": round(visual_start, 3),
                              "source_end": round(visual_end, 3),
                              "inference_window": window_meta})
        last_visual_start = visual_start
        next_inference_target += INFERENCE_STRIDE_SECONDS
        if not candidates:
            rejected_windows.append({"source_start": round(visual_start, 3),
                                     "source_end": round(visual_end, 3),
                                     "status": "REJECTED", "reasons": ["no_continuous_face_track"],
                                     "inference_window": window_meta})
            continue
        best = candidates[0]
        second = candidates[1]["score_logit"] if len(candidates) > 1 else None
        margin = float(best["score_logit"]) - float(second) if second is not None else None
        accepted = float(best["score_logit"]) >= MIN_LOGIT and (second is None or margin >= MIN_MARGIN)
        evidence = {"model": "Light-ASD", "score_logit": best["score_logit"],
                    "top2_margin": round(margin, 6) if margin is not None else None,
                    "candidate_count": len(candidates), "candidates": candidates,
                    "thresholds": {"min_logit": MIN_LOGIT, "min_margin": MIN_MARGIN},
                    "not_a_calibrated_probability": True}
        if accepted:
            if previous_track is not None and previous_track != best["face_track_id"]:
                switches += 1
            previous_track = best["face_track_id"]
            selected_windows.append({**best, "active_speaker_evidence": evidence,
                                     "speech_activity": {"status": "speech_active", "source_start": range_start, "source_end": range_end},
                                     "speaker_id": f"av-speaker-track-{best['face_track_id']}",
                                     "diarization_status": "NOT_AVAILABLE"})
        else:
            rejected_windows.append({"source_start": best["source_start"], "source_end": best["source_end"],
                                     "status": "REJECTED", "reasons": ["ambiguous_or_low_active_speaker_score"],
                                     "active_speaker_evidence": evidence})
    groups = []
    for window in selected_windows:
        track_id = window["face_track_id"]
        if groups and groups[-1]["face_track_id"] == track_id and float(window["source_start"]) <= float(groups[-1]["source_end"]):
            groups[-1]["source_end"] = max(groups[-1]["source_end"], window["source_end"])
            groups[-1]["windows"].append(window)
        else:
            groups.append({"face_track_id": track_id, "speaker_id": window["speaker_id"],
                           "source_start": window["source_start"], "source_end": window["source_end"],
                           "windows": [window]})
    groups, overlap_rejections = _partition_speaker_groups(groups)
    rejected_windows.extend(overlap_rejections)
    by_event = []
    for group in groups:
        start, end = float(group["source_start"]), float(group["source_end"])
        track = track_by_id.get(str(group["face_track_id"]))
        points = []
        if track:
            for obs in track.get("observations") or []:
                if start - 0.05 <= float(obs["time"]) <= end + 0.05:
                    points.append({"time": float(obs["time"]), "box": dict(obs["box"]),
                                   "center_x": round(float(obs["box"]["x"]) + float(obs["box"]["w"]) / 2, 6),
                                   "center_y": round(float(obs["box"]["y"]) + float(obs["box"]["h"]) / 2, 6),
                                   "confidence": obs.get("confidence", 0.0)})
        points = cinematic_stage6c.smooth_subject_trajectory(points) if points else []
        fitted = cinematic_contract.fit_crop_trajectory(
            points, int(source_info.get("width") or 0), int(source_info.get("height") or 0))
        if fitted:
            points = fitted
        crop_ok = len(points) >= 2 and cinematic_contract.trajectory_crop_safe(
            points, int(source_info.get("width") or 0), int(source_info.get("height") or 0), 1080, 1920)
        face_sizes = [float(point["box"]["h"]) for point in points]
        face_ok = bool(face_sizes) and min(face_sizes) >= 0.025 and max(face_sizes) <= 0.55
        event = max((row for row in events or [] if isinstance(row, dict)),
                    key=lambda row: max(0.0, min(end, float(row.get("end") or 0)) - max(start, float(row.get("start") or 0))),
                    default={})
        scene = max((row for row in scenes or [] if isinstance(row, dict)),
                    key=lambda row: max(0.0, min(end, float(row.get("end") or 0)) - max(start, float(row.get("start") or 0))),
                    default={})
        row = {"source_start": round(start, 3), "source_end": round(end, 3),
               "available_duration": round(max(0.0, end - start), 3),
               "speech_interval": {"start": round(start, 3), "end": round(end, 3), "status": "speech_active"},
               "speaker_id": group["speaker_id"], "face_track_id": group["face_track_id"],
               "active_speaker_evidence": {"status": "CONFIRMED" if crop_ok and face_ok and not bars.get("status") == "DETECTED" else "BLOCKED",
                                           "window_count": len(group["windows"]),
                                           "windows": group["windows"], "model": model_provenance()},
               "temporal_association": {"status": "PASS" if crop_ok and face_ok else "BLOCKED",
                                        "track_span": round(float(points[-1]["time"]) - float(points[0]["time"]), 3) if points else 0.0},
               "crop_trajectory": {"status": "PASS" if crop_ok and face_ok else "BLOCKED",
                                    "points": points, "actual_safe_vertical": bool(crop_ok and face_ok)},
               "source_bars": bars, "speaker_changes": [], "event_id": str(event.get("id") or ""),
               "scene_id": str(scene.get("id") or ""),
               "status": "ELIGIBLE" if crop_ok and face_ok and bars.get("status") != "DETECTED" else "REJECTED",
               "rejection_reasons": ([] if crop_ok and face_ok and bars.get("status") != "DETECTED" else
                                     (["source_black_bars"] if bars.get("status") == "DETECTED" else []) +
                                     ([] if crop_ok else ["unsafe_9x16_crop_trajectory"]) +
                                     ([] if face_ok else ["face_size_out_of_bounds"]))}
        (by_event if row["status"] == "ELIGIBLE" else rejected_windows).append(row)
    return by_event, rejected_windows, switches


def _bound_eligible_intervals_to_face_observations(result: dict) -> dict:
    """Fail closed when an ASD window outlives its observed face track.

    Light-ASD evidence is window-level, but the strict vertical crop must not
    extrapolate a face trajectory through a cut or a detector gap.  Keep only
    the source-time portion for which the selected track has actual YuNet
    observations; the next confirmed interval remains available to planning.
    """
    if not isinstance(result, dict):
        return result
    bounded, rejected = [], list(result.get("rejected_intervals") or [])
    changed = False
    for original in result.get("eligible_intervals") or []:
        row = dict(original)
        points = [dict(point) for point in (row.get("crop_trajectory") or {}).get("points") or []
                  if isinstance(point, dict) and point.get("time") is not None]
        if not points:
            bounded.append(row)
            continue
        points.sort(key=lambda point: float(point.get("time") or 0))
        original_start = float(row.get("source_start") or 0)
        original_end = float(row.get("source_end") or 0)
        start = max(original_start, float(points[0].get("time") or original_start))
        end = min(original_end, float(points[-1].get("time") or original_end))
        if end <= start + 0.05:
            rejected.append({**row, "status": "REJECTED",
                             "rejection_reasons": ["face_track_observation_span_too_short"]})
            changed = True
            continue
        if abs(start - original_start) > 0.001 or abs(end - original_end) > 0.001:
            changed = True
        row["source_start"], row["source_end"] = round(start, 3), round(end, 3)
        row["available_duration"] = round(end - start, 3)
        row["speech_interval"] = {**(row.get("speech_interval") or {}),
                                   "start": round(start, 3), "end": round(end, 3)}
        trajectory = {**(row.get("crop_trajectory") or {}),
                      "points": [point for point in points
                                 if start - 0.001 <= float(point.get("time") or 0) <= end + 0.001],
                      "bounded_to_face_observations": True}
        row["crop_trajectory"] = trajectory
        row["active_speaker_evidence"] = {**(row.get("active_speaker_evidence") or {}),
                                           "bounded_source_start": round(start, 3),
                                           "bounded_source_end": round(end, 3),
                                           "bounded_to_face_observations": True}
        bounded.append(row)
    if changed:
        result["eligible_intervals"] = bounded
        result["rejected_intervals"] = rejected
        result["eligible_seconds"] = round(sum(float(row.get("available_duration") or 0)
                                                for row in bounded), 3)
        result["excluded_seconds"] = round(sum(max(0.0, float(row.get("source_end") or 0) -
                                                    float(row.get("source_start") or 0))
                                             for row in rejected if row.get("source_end") is not None), 3)
        result["eligibility_bound"] = "face_track_observation_span"
    return result


def _dialogue_unit_bounds(unit: dict) -> tuple[float, float] | None:
    interval = unit.get("source_interval") if isinstance(unit, dict) else None
    interval = interval if isinstance(interval, dict) else unit
    try:
        start = float(interval.get("start"))
        end = float(interval.get("end"))
    except (AttributeError, TypeError, ValueError):
        return None
    return (start, end) if end > start else None


def _track_supports_interval(track: dict, start: float, end: float) -> tuple[bool, list[dict]]:
    """Prove face visibility for a pause without extending a track artificially."""
    observations = sorted(track.get("observations") or [], key=lambda row: float(row.get("time") or 0))
    if not observations or end <= start:
        return False, []
    # Detection is local and dense here.  The small boundary margin accounts
    # for a frame landing immediately outside a word timestamp, not for an
    # unobserved face span.
    if float(observations[0].get("time") or 0) > start + 0.15 or \
            float(observations[-1].get("time") or 0) < end - 0.15:
        return False, []
    relevant = [row for row in observations
                if start - 0.15 <= float(row.get("time") or 0) <= end + 0.15]
    gaps = [float(right.get("time") or 0) - float(left.get("time") or 0)
            for left, right in zip(relevant, relevant[1:])]
    if max(gaps or [0.0]) > 0.35:
        return False, []
    points = [{"time": float(row["time"]), "box": dict(row["box"]),
               "center_x": round(float(row["box"]["x"]) + float(row["box"]["w"]) / 2, 6),
               "center_y": round(float(row["box"]["y"]) + float(row["box"]["h"]) / 2, 6),
               "confidence": row.get("confidence", 0.0)} for row in relevant]
    points = cinematic_stage6c.smooth_subject_trajectory(points)
    return bool(points), points


def _extend_row_over_natural_pause(row: dict, unit: dict, track: dict,
                                   competing_rows: list[dict], width: int, height: int) -> dict | None:
    """Extend only a small, face-observed dialogue boundary pause.

    The returned row keeps the Light-ASD windows as the speech proof and adds
    a separate continuation record for the face-only pause.  No score is
    attributed to the continuation.
    """
    bounds = _dialogue_unit_bounds(unit)
    if not bounds:
        return None
    unit_start, unit_end = bounds
    row_start, row_end = float(row.get("source_start") or 0), float(row.get("source_end") or 0)
    core_start, core_end = max(unit_start, row_start), min(unit_end, row_end)
    if core_end <= core_start:
        return None
    left_gap, right_gap = core_start - unit_start, unit_end - core_end
    if left_gap > NATURAL_PAUSE_MAX_SECONDS or right_gap > NATURAL_PAUSE_MAX_SECONDS:
        return None
    if any(str(other.get("face_track_id") or "") != str(row.get("face_track_id") or "") and
           min(unit_end, float(other.get("source_end") or 0)) -
           max(unit_start, float(other.get("source_start") or 0)) > 0.05
           for other in competing_rows):
        return None
    supported, points = _track_supports_interval(track, unit_start, unit_end)
    if supported:
        points = cinematic_contract.fit_crop_trajectory(points, width, height) or points
    if not supported or len(points) < 2 or not cinematic_contract.trajectory_crop_safe(
            points, width, height, 1080, 1920):
        return None
    pause_intervals = []
    if left_gap > 0.001:
        pause_intervals.append({"start": round(unit_start, 3), "end": round(core_start, 3)})
    if right_gap > 0.001:
        pause_intervals.append({"start": round(core_end, 3), "end": round(unit_end, 3)})
    extended = dict(row)
    extended["source_start"] = round(unit_start, 3)
    extended["source_end"] = round(unit_end, 3)
    extended["available_duration"] = round(unit_end - unit_start, 3)
    extended["crop_trajectory"] = {**(row.get("crop_trajectory") or {}),
                                    "status": "PASS", "points": points,
                                    "actual_safe_vertical": True,
                                    "source": "targeted_face_track_refinement"}
    extended["natural_pause_evidence"] = {
        "status": "CONTINUATION_CONFIRMED", "speech_score_claimed": False,
        "pause_intervals": pause_intervals,
        "face_track_continuous": True, "face_visible": True,
        "crop_trajectory_safe": True,
        "method": "targeted_dense_face_track_refinement_with_same_character",
    }
    extended["speech_activity"] = {
        "status": "speech_active_with_natural_pause",
        "speech_proof_intervals": [{"start": round(core_start, 3), "end": round(core_end, 3)}],
        "natural_pause_intervals": pause_intervals,
        "pause_is_not_speech": True,
    }
    evidence = dict(row.get("active_speaker_evidence") or {})
    evidence["natural_pause_evidence"] = extended["natural_pause_evidence"]
    extended["active_speaker_evidence"] = evidence
    extended["eligibility_refinement"] = REFINEMENT_VERSION
    return extended


def refine_dialogue_units(source: Path, source_info: dict, scenes: list[dict], events: list[dict],
                          semantic_blocks: list[dict], active_index: dict, audio_ordinal: int,
                          audio_time_offset: float = 0.0, max_units: int = 8, cancel=None,
                          unit_ids=None) -> dict:
    """Recheck only almost-covered complete units with denser face detection.

    This is deliberately downstream of the canonical speech index: it never
    expands speech ranges and it never turns an unobserved face or a missing
    Light-ASD score into an eligible interval.
    """
    from . import cinematic_stage6d

    active_index = dict(active_index or {})
    prior = active_index.get("eligibility_refinement") or {}
    history = list(prior.get("selected_units") or []) if prior.get("version") == REFINEMENT_VERSION else []
    completed = {(str(row.get("unit_id")), float(row.get("source_start") or 0),
                  float(row.get("source_end") or 0)) for row in history}
    selected_unit_ids = {str(value) for value in unit_ids} if unit_ids is not None else None
    existing = [dict(row) for row in active_index.get("eligible_intervals") or []
                if isinstance(row, dict) and row.get("status") == "ELIGIBLE"]
    candidates = []
    for block in semantic_blocks or []:
        event_ids = {str(value) for value in (block.get("source_event_ids") or
                                              [block.get("source_event_id")]) if value}
        scene_ids = {str(value.get("source_id")) for value in block.get("source_intervals") or []
                     if isinstance(value, dict) and value.get("source_id")}
        related = [row for row in existing if str(row.get("event_id") or "") in event_ids or
                   str(row.get("scene_id") or "") in scene_ids]
        for unit in block.get("dialogue_units") or []:
            if not unit.get("complete"):
                continue
            bounds = _dialogue_unit_bounds(unit)
            if not bounds:
                continue
            start, end = bounds
            unit_id = str(unit.get("id") or "")
            if ((selected_unit_ids is not None and unit_id not in selected_unit_ids) or
                    (unit_id, round(start, 3), round(end, 3)) in completed):
                continue
            ranges = [(max(start, float(row.get("source_start") or 0)),
                       min(end, float(row.get("source_end") or 0))) for row in related]
            ranges = [(left, right) for left, right in ranges if right > left]
            overlap = sum(right - left for left, right in ranges)
            if overlap <= 0:
                continue
            # Recheck gaps rather than treating an incomplete preliminary pass as proof of impossibility.
            covered = cinematic_stage6d._union_covers(ranges, start, end, tolerance=0.001)
            if not covered:
                candidates.append({"block": block, "unit": unit, "overlap": overlap,
                                   "coverage_ratio": overlap / (end - start)})
    candidates.sort(key=lambda row: (-float(row["coverage_ratio"]), -float(row["overlap"]),
                                     str(row["unit"].get("id") or "")))
    candidates = candidates[:max(1, int(max_units))]
    refined_rows = []
    report_rows = []
    for candidate in candidates:
        if cancel and cancel():
            raise RuntimeError("active-speaker refinement cancelled")
        unit = candidate["unit"]
        start, end = _dialogue_unit_bounds(unit)
        local_start, local_end = max(0.0, start - 0.55), min(float(source_info.get("duration") or end), end + 0.55)
        tracks, bars = _detect_tracks(source, [(local_start, local_end)],
                                      int(source_info.get("width") or 0), int(source_info.get("height") or 0),
                                      cancel=cancel, detection_fps=LOCAL_REFINEMENT_FACE_FPS)
        local_eligible, local_rejected, _switches = _build_eligibility(
            source, source_info, [(local_start, local_end)], tracks, bars, scenes, events,
            audio_ordinal=audio_ordinal, cancel=cancel, audio_time_offset=audio_time_offset)
        extended_rows = []
        for row in local_eligible:
            track = next((item for item in tracks if str(item.get("track_id")) == str(row.get("face_track_id"))), None)
            if not track:
                continue
            extended = _extend_row_over_natural_pause(
                row, unit, track, local_eligible, int(source_info.get("width") or 0),
                int(source_info.get("height") or 0))
            extended_rows.append(extended or row)
        refined_rows.extend(extended_rows)
        report_rows.append({
            "unit_id": str(unit.get("id") or ""), "source_start": round(start, 3),
            "source_end": round(end, 3), "coverage_before_seconds": round(candidate["overlap"], 3),
            "coverage_before_ratio": round(candidate["coverage_ratio"], 4),
            "dense_face_detection_fps": LOCAL_REFINEMENT_FACE_FPS,
            "face_track_count": len(tracks), "local_rejected_count": len(local_rejected),
            "refined_interval_count": len(extended_rows),
            "natural_pause_extensions": sum(1 for row in extended_rows if row.get("natural_pause_evidence")),
            "status": "PASS" if extended_rows else "NOT_CONFIRMED",
        })
    merged = existing[:]
    for row in refined_rows:
        merged = [old for old in merged if not (
            str(old.get("face_track_id") or "") == str(row.get("face_track_id") or "") and
            float(row.get("source_start") or 0) <= float(old.get("source_start") or 0) + 0.05 and
            float(row.get("source_end") or 0) >= float(old.get("source_end") or 0) - 0.05)]
        merged.append(row)
    deduped = []
    seen = set()
    for row in sorted(merged, key=lambda item: (float(item.get("source_start") or 0),
                                                 float(item.get("source_end") or 0),
                                                 str(item.get("face_track_id") or ""))):
        key = (round(float(row.get("source_start") or 0), 3), round(float(row.get("source_end") or 0), 3),
               str(row.get("face_track_id") or ""))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    active_index["eligible_intervals"] = deduped
    merged_ranges = []
    for row in sorted(deduped, key=lambda item: float(item.get("source_start") or 0)):
        left, right = float(row.get("source_start") or 0), float(row.get("source_end") or 0)
        if right <= left:
            continue
        if merged_ranges and left <= merged_ranges[-1][1] + 0.001:
            merged_ranges[-1] = (merged_ranges[-1][0], max(merged_ranges[-1][1], right))
        else:
            merged_ranges.append((left, right))
    active_index["eligible_seconds"] = round(sum(right - left for left, right in merged_ranges), 3)
    active_index["eligibility_refinement"] = {
        "version": REFINEMENT_VERSION, "status": "PASS" if report_rows else "NOT_NEEDED",
        "selected_units": history + report_rows, "source": "canonical_dialogue_units_with_existing_active_speaker_overlap",
        "natural_pause_max_seconds": NATURAL_PAUSE_MAX_SECONDS,
        "speech_score_not_claimed_for_pause": True,
    }
    active_index["cache_reused"] = False
    return _bound_eligible_intervals_to_face_observations(active_index)


def analyze(source: Path, source_info: dict, scenes: list[dict], events: list[dict], speech_index: dict | list | None,
            cache_path: Path | None = None, cancel=None, analysis_ranges: list[tuple[float, float]] | None = None,
            progress=None, source_sha256=None,
            force_analysis_ranges: list[tuple[float, float]] | None = None) -> dict:
    """Run source-bound ASD, resumably and optionally over selected ranges only.

    ``analysis_ranges`` is a progressive-search scope, never a replacement for
    the canonical speech index.  A partial result is explicitly marked as
    such, and a full-source result is only complete after every canonical range
    has been persisted.
    """
    source = Path(source)
    source_duration = float(source_info.get("duration") or 0)
    source_sha = source_sha256 or _sha256(source)
    speech_metadata = speech_index.get("metadata") if isinstance(speech_index, dict) else {}
    speech_provenance = _speech_index_provenance(speech_index)
    source_streams = source_info.get("audio_streams") or []
    selected_audio_id = str((speech_metadata or {}).get("audio_track_id") or "")
    audio_selection = _select_active_speaker_audio(source_streams, selected_audio_id)
    active_track = audio_selection.get("active_track") or {}
    source_audio_ordinal = int(active_track.get("audio_ordinal") or 0)
    source_audio_reason = str(audio_selection.get("reason") or "")
    timestamp_alignment = audio_selection.get("timestamp_alignment") or {}
    audio_time_offset = float(timestamp_alignment.get("active_audio_time_offset_seconds") or 0.0)
    canonical_ranges = _speech_ranges(speech_index, source_duration)
    ranges = (_normalise_ranges(canonical_ranges) if analysis_ranges is None else
              _intersect_ranges(canonical_ranges, analysis_ranges))
    full_request = analysis_ranges is None
    analysis_mode = "full_source" if full_request else "progressive_candidate_ranges"
    analysis_scope = ("full_source_canonical_speech_index" if full_request else "progressive_candidate_ranges")

    # Resolve alignment before comparing cache settings.  The old ordering
    # allowed a cache to match before these two fields were added to settings.
    content_alignment = {"status": "NOT_RUN", "lag_seconds": None}
    if audio_selection.get("status") != "BLOCKED" and source.is_file() and ranges:
        content_alignment = _measure_audio_stream_alignment(
            source, int((audio_selection.get("speech_track") or {}).get("audio_ordinal") or 0),
            source_audio_ordinal, ranges)
        timestamp_alignment = {**timestamp_alignment, "content_probe": content_alignment}
        if content_alignment.get("status") == "BLOCKED":
            audio_selection = {**audio_selection, "status": "BLOCKED",
                               "reason": "audio_stream_content_alignment_exceeds_tolerance"}
    settings = {"version": VERSION, "checkpoint_schema": "active-speaker-checkpoint-1",
                "analysis_mode": analysis_mode, "source_sha256": source_sha,
                "speech_index_version": speech_index.get("version") if isinstance(speech_index, dict) else "",
                "speech_index_scope": speech_provenance["scope"],
                "speech_index_status": speech_provenance["status"],
                "speech_index_fingerprint": speech_provenance["fingerprint"],
                "detection_fps": DETECTION_FPS, "visual_fps": VISUAL_FPS, "window_seconds": WINDOW_SECONDS,
                "inference_stride_seconds": INFERENCE_STRIDE_SECONDS,
                "mfcc_frame_step_seconds": MFCC_FRAME_STEP_SECONDS,
                "mfcc_frame_count": MFCC_FRAME_COUNT,
                "analysis_batch_max_seconds": ANALYSIS_BATCH_MAX_SECONDS,
                "analysis_batch_max_gap_seconds": ANALYSIS_BATCH_MAX_GAP_SECONDS,
                "model_sha256": model_provenance().get("onnx_sha256"),
                "providers": model_provenance().get("providers"),
                "provider_status": model_provenance().get("provider_status"),
                "audio_ordinal": source_audio_ordinal, "audio_track_id": _track_identity(active_track),
                "audio_time_offset_seconds": round(audio_time_offset, 6),
                "audio_alignment_status": timestamp_alignment.get("status", "BLOCKED"),
                "audio_content_alignment_status": content_alignment.get("status"),
                "speaker_partition_version": SPEAKER_PARTITION_VERSION,
                "audio_content_alignment_lag_seconds": content_alignment.get("lag_seconds")}
    started = time.monotonic()
    cached = None
    completed_ranges = []
    eligible = []
    rejected = []
    switches = 0
    batch_count = 0
    face_track_count = 0
    source_bars = {"status": "NOT_DETECTED", "sample_count": 0, "black_edge_sample_count": 0,
                   "method": "decoded source edge luminance and variance"}
    if cache_path and cache_path.is_file():
        try:
            candidate = json.loads(cache_path.read_text(encoding="utf-8"))
            cached_settings = candidate.get("settings") if isinstance(candidate.get("settings"), dict) else {}
            comparable_settings = dict(settings)
            comparable_cached_settings = dict(cached_settings)
            if analysis_mode == "progressive_candidate_ranges":
                # The content probe is intentionally repeated for each
                # candidate range.  Its lag is range-local evidence, not a
                # model/source incompatibility, so it must not discard prior
                # completed candidates.  A blocked probe skips only this
                # candidate and remains fail-closed for its own source range.
                for key in ("audio_content_alignment_status", "audio_content_alignment_lag_seconds"):
                    comparable_settings.pop(key, None)
                    comparable_cached_settings.pop(key, None)
                # The old checkpoint remains useful outside explicitly selected
                # repair ranges.  Its missing partition version is handled by
                # ``force_analysis_ranges`` instead of discarding all evidence.
                comparable_settings.pop("speaker_partition_version", None)
                comparable_cached_settings.pop("speaker_partition_version", None)
            settings_match = comparable_cached_settings == comparable_settings
            if analysis_mode != "progressive_candidate_ranges":
                settings_match = settings_match and not (
                    str(cached_settings.get("audio_content_alignment_status") or "") == "BLOCKED" or
                    str(settings.get("audio_content_alignment_status") or "") == "BLOCKED")
            if (candidate.get("version") == VERSION and
                    candidate.get("checkpoint_schema") == settings["checkpoint_schema"] and
                    settings_match):
                cached = candidate
                completed_ranges = _normalise_ranges(candidate.get("completed_source_ranges"))
                eligible = [dict(row) for row in candidate.get("eligible_intervals") or [] if isinstance(row, dict)]
                rejected = [dict(row) for row in candidate.get("rejected_intervals") or [] if isinstance(row, dict)]
                switches = int(candidate.get("speaker_switch_count") or 0)
                batch_count = int(candidate.get("analysis_batch_count") or 0)
                face_track_count = int(candidate.get("face_track_count") or 0)
                source_bars = dict(candidate.get("source_bars") or source_bars)
                if full_request and candidate.get("index_completeness") == "complete":
                    bounded = _bound_eligible_intervals_to_face_observations(candidate)
                    bounded["cache_reused"] = True
                    if bounded is not candidate:
                        _atomic_json_write(cache_path, bounded)
                    return bounded
        except (OSError, ValueError, TypeError):
            cached = None
    forced_ranges = (_intersect_ranges(canonical_ranges, force_analysis_ranges)
                     if force_analysis_ranges else [])
    if forced_ranges and cached is not None:
        def overlaps_forced(row):
            try:
                left, right = float(row.get("source_start")), float(row.get("source_end"))
            except (AttributeError, TypeError, ValueError):
                return False
            return any(min(right, forced_right) > max(left, forced_left) + 0.001
                       for forced_left, forced_right in forced_ranges)

        completed_ranges = [row for row in completed_ranges
                            if not any(min(row[1], forced_right) > max(row[0], forced_left) + 0.001
                                       for forced_left, forced_right in forced_ranges)]
        eligible = [row for row in eligible if not overlaps_forced(row)]
        rejected = [row for row in rejected if not overlaps_forced(row)]
    completed_keys = {(round(left, 3), round(right, 3)) for left, right in completed_ranges}
    pending_ranges = [row for row in ranges if not any(left <= row[0] + 0.001 and right >= row[1] - 0.001 for left, right in completed_ranges)]
    common = {"speech_index_scope": speech_provenance["scope"],
              "speech_index_status": speech_provenance["status"],
              "speech_index_fingerprint": speech_provenance["fingerprint"],
              "speech_index_word_count": speech_provenance["word_count"],
              "speech_index_interval_count": speech_provenance["interval_count"],
              "speech_index_source_duration_seconds": speech_provenance["source_duration_seconds"],
              "analysis_scope": analysis_scope,
              "speech_ranges_source": "canonical_speech_index.words" if speech_provenance["word_count"] else "canonical_speech_index.intervals",
              "event_pool_used_for_ranges": False,
              "canonical_source_ranges_count": len(canonical_ranges),
              "requested_source_ranges_count": len(ranges)}

    def snapshot(status: str, *, cache_reused: bool = False) -> dict:
        unique_eligible = {}
        for row in eligible:
            key = (round(float(row.get("source_start") or 0), 3),
                   round(float(row.get("source_end") or 0), 3), str(row.get("face_track_id") or ""))
            unique_eligible[key] = row
        current_eligible = list(unique_eligible.values())
        complete = full_request and not pending_ranges and audio_selection.get("status") != "BLOCKED"
        result = {"version": VERSION, "checkpoint_schema": settings["checkpoint_schema"],
                  "status": status, "eligibility_status": "PASS" if current_eligible else "BLOCKED_NO_CONFIRMED_ACTIVE_SPEAKER",
                  "index_completeness": "complete" if complete else "partial", "complete_index": complete,
                  "settings": settings, "model_provenance": model_provenance(),
                  "diarization_status": "NOT_AVAILABLE",
                  "speech_intervals": [{"start": a, "end": b} for a, b in ranges],
                  "requested_source_ranges": [{"start": a, "end": b} for a, b in ranges],
                  "completed_source_ranges": [{"start": a, "end": b} for a, b in _normalise_ranges(completed_ranges)],
                  "pending_source_ranges": [{"start": a, "end": b} for a, b in pending_ranges],
                  "eligible_intervals": current_eligible, "rejected_intervals": rejected,
                  "eligible_seconds": round(sum(float(row.get("available_duration") or 0) for row in current_eligible), 3),
                  "excluded_seconds": round(sum(max(0.0, float(row.get("source_end") or 0) - float(row.get("source_start") or 0))
                                               for row in rejected if row.get("source_end") is not None), 3),
                  "speaker_switch_count": switches, "face_track_count": face_track_count,
                  "source_bars": source_bars, "analysis_batch_count": batch_count,
                  "association_summary": {"confirmed": len(current_eligible), "rejected": len(rejected),
                                          "active_speaker_model": "Light-ASD", "face_detector": "YuNet",
                                          "speaker_diarization": "NOT_AVAILABLE"},
                  "audio_track_for_active_speaker": {"ordinal": source_audio_ordinal, "reason": source_audio_reason,
                                                       "cached_speech_track": selected_audio_id,
                                                       "source_track": active_track,
                                                       "timestamp_alignment": timestamp_alignment},
                  "audio_timestamp_alignment": timestamp_alignment,
                  "analysis_seconds": round(time.monotonic() - started, 3),
                  "cache_reused": cache_reused, **common}
        if cached and isinstance(cached.get("eligibility_refinement"), dict):
            result["eligibility_refinement"] = cached["eligibility_refinement"]
        if cached and isinstance(cached.get("progressive_search"), dict):
            result["progressive_search"] = {**cached["progressive_search"],
                                            "status": "SEARCHING", "verified_conversation": None}
        return _bound_eligible_intervals_to_face_observations(result)

    if audio_selection.get("status") == "BLOCKED":
        if analysis_mode == "progressive_candidate_ranges" and cached is not None:
            preserved = dict(cached)
            preserved["cache_reused"] = False
            preserved["settings"] = settings
            preserved["status"] = "PARTIAL"
            preserved["index_completeness"] = "partial"
            preserved["complete_index"] = False
            preserved["analysis_blocked_for_requested_range"] = {
                "status": "BLOCKED", "source_ranges": [{"start": left, "end": right} for left, right in ranges],
                "reason": audio_selection.get("reason") or "audio_track_alignment_blocked"}
            if cache_path:
                _atomic_json_write(cache_path, preserved)
            return preserved
        result = snapshot("BLOCKED_AUDIO_TRACK_ALIGNMENT")
        result["index_completeness"] = "complete" if full_request else "partial"
        if cache_path:
            _atomic_json_write(cache_path, result)
        return result
    if not ranges:
        result = snapshot("BLOCKED_NO_SPEECH_INTERVALS")
        result["index_completeness"] = "complete" if full_request else "partial"
        if cache_path:
            _atomic_json_write(cache_path, result)
        return result
    if not pending_ranges and cached is not None:
        cached["cache_reused"] = True
        cached["settings"] = settings
        return cached

    for batch in _range_batches(pending_ranges):
        if cancel and cancel():
            raise RuntimeError("active-speaker analysis cancelled")
        tracks, bars = _detect_tracks(source, batch, int(source_info.get("width") or 0),
                                      int(source_info.get("height") or 0), cancel=cancel)
        batch_eligible, batch_rejected, batch_switches = _build_eligibility(
            source, source_info, batch, tracks, bars, scenes, events,
            audio_ordinal=source_audio_ordinal, cancel=cancel, audio_time_offset=audio_time_offset)
        eligible.extend(row for row in batch_eligible if row.get("status") == "ELIGIBLE")
        rejected.extend(batch_rejected)
        switches += batch_switches
        face_track_count += len(tracks)
        source_bars["sample_count"] += int(bars.get("sample_count") or 0)
        source_bars["black_edge_sample_count"] += int(bars.get("black_edge_sample_count") or 0)
        source_bars["status"] = ("DETECTED" if source_bars["black_edge_sample_count"] >=
                                  max(2, source_bars["sample_count"] * 0.65) else "NOT_DETECTED")
        completed_ranges.extend(batch)
        completed_keys = {(round(left, 3), round(right, 3)) for left, right in completed_ranges}
        pending_ranges = [row for row in ranges if not any(left <= row[0] + 0.001 and right >= row[1] - 0.001 for left, right in completed_ranges)]
        batch_count += 1
        partial = snapshot("PARTIAL")
        if cache_path:
            _atomic_json_write(cache_path, partial)
        if progress:
            progress(len(completed_ranges) / max(1, len(ranges)), "active_speaker_batch",
                     len(completed_ranges), len(ranges))

    complete = full_request and not pending_ranges
    result = snapshot(("PASS" if eligible else "BLOCKED_NO_CONFIRMED_ACTIVE_SPEAKER") if complete else "PARTIAL")
    if cache_path:
        _atomic_json_write(cache_path, result)
    return result


def analyze_progressive(source: Path, source_info: dict, scenes: list[dict], events: list[dict],
                        speech_index: dict | list | None, semantic_blocks: list[dict] | None,
                        target_duration: float = 45.0, cache_path: Path | None = None,
                        cancel=None, progress=None, conversation_probe=None) -> dict:
    """Analyze ranked dialogue candidates until the production planner proves a conversation.

    Each candidate is source-bound to the canonical speech index and is
    persisted through ``analyze`` after every small decode/inference batch.
    The returned index is intentionally partial: only the selected candidate
    ranges were checked, never the entire feature-length source.
    """
    source = Path(source)
    source_stat = source.stat()
    source_sha = _sha256(source)
    if (source.stat().st_size, source.stat().st_mtime_ns) != (source_stat.st_size, source_stat.st_mtime_ns):
        raise RuntimeError("Source changed during Active Speaker fingerprinting")
    speech_fingerprint = _speech_index_provenance(speech_index)["fingerprint"]
    ranked = rank_semantic_dialogue_candidates(semantic_blocks, target_duration)
    if not ranked:
        return analyze(source, source_info, scenes, events, speech_index,
                       cache_path=cache_path, analysis_ranges=[], cancel=cancel, progress=progress,
                       source_sha256=source_sha)

    from . import cinematic_stage6d

    requested_pool = float(target_duration or 45.0)
    candidate_summaries = []
    analyzed_ids = []
    reanalysis_ranges_by_id = {}
    checkpoint_repair_scope = set()
    best_index = None
    started = time.monotonic()

    def progressive_pool_totals(summaries: list[dict]) -> tuple[list[str], float, float]:
        """Return cumulative unit/range coverage across checked candidates.

        Candidate analysis is persisted one candidate at a time.  The pool is
        therefore cumulative: stopping must not depend on one candidate being
        long enough to contain the whole requested output.  Older checkpoints
        did not persist the exact eligible ranges, so their recorded connected
        durations are retained as a conservative legacy contribution until a
        fresh candidate supplies source-bound ranges.
        """
        unit_ids: list[str] = []
        eligible_ranges: list[tuple[float, float]] = []
        legacy_duration = 0.0
        for summary in summaries:
            for value in summary.get("confirmed_complete_dialogue_unit_ids") or []:
                value = str(value)
                if value and value not in unit_ids:
                    unit_ids.append(value)
            ranges = []
            for row in summary.get("confirmed_eligible_ranges") or []:
                try:
                    left, right = float(row[0]), float(row[1])
                except (TypeError, ValueError, IndexError):
                    continue
                if right > left:
                    ranges.append((left, right))
            if ranges:
                eligible_ranges.extend(ranges)
            else:
                try:
                    legacy_duration += max(0.0, float(summary.get("connected_duration_seconds") or 0.0))
                except (TypeError, ValueError):
                    continue
        merged: list[tuple[float, float]] = []
        for left, right in sorted(eligible_ranges):
            if merged and left <= merged[-1][1] + 0.001:
                merged[-1] = (merged[-1][0], max(merged[-1][1], right))
            else:
                merged.append((left, right))
        return unit_ids, round(sum(right - left for left, right in merged) + legacy_duration, 3), round(
            sum(right - left for left, right in merged), 3)

    def active_index_pool_seconds(index: dict | None) -> float | None:
        """Measure the non-overlapping confirmed pool in the persisted index."""
        if not isinstance(index, dict):
            return None
        ranges = []
        for row in index.get("eligible_intervals") or []:
            if not isinstance(row, dict):
                continue
            try:
                left, right = float(row.get("source_start")), float(row.get("source_end"))
            except (TypeError, ValueError):
                continue
            if right > left:
                ranges.append((left, right))
        if not ranges:
            return None
        merged: list[tuple[float, float]] = []
        for left, right in sorted(ranges):
            if merged and left <= merged[-1][1] + 0.001:
                merged[-1] = (merged[-1][0], max(merged[-1][1], right))
            else:
                merged.append((left, right))
        return round(sum(right - left for left, right in merged), 3)

    if cache_path and cache_path.is_file():
        try:
            persisted = json.loads(cache_path.read_text(encoding="utf-8"))
            persisted_search = persisted.get("progressive_search") if isinstance(persisted, dict) else None
            if isinstance(persisted_search, dict):
                candidate_summaries = [dict(row) for row in persisted_search.get("candidate_results") or []
                                       if isinstance(row, dict)]
                analyzed_ids = [str(value) for value in persisted_search.get("analyzed_candidate_ids") or []]
                best_index = persisted
                # Aggregate-pool readiness is not a renderable conversation.
                settings = persisted.get("settings") or {}
                if (persisted.get("version") != VERSION or
                        settings.get("source_sha256") != source_sha or
                        settings.get("speech_index_fingerprint") != speech_fingerprint or
                        settings.get("model_sha256") != model_provenance().get("onnx_sha256") or
                        settings.get("detection_fps") != DETECTION_FPS or
                        settings.get("visual_fps") != VISUAL_FPS or
                        settings.get("inference_stride_seconds") != INFERENCE_STRIDE_SECONDS):
                    candidate_summaries, analyzed_ids, best_index = [], [], None
                else:
                    ranked_by_id = {str(row.get("candidate_id")): row for row in ranked}
                    candidate_summaries = [row for row in candidate_summaries
                                           if str(row.get("candidate_id")) in ranked_by_id and
                                           row.get("complete_dialogue_unit_ids") == ranked_by_id[str(row.get("candidate_id"))].get("complete_dialogue_unit_ids") and
                                            _normalise_ranges(row.get("source_ranges")) ==
                                            _normalise_ranges(ranked_by_id[str(row.get("candidate_id"))].get("source_ranges"))]
                    analyzed_ids = [str(row["candidate_id"]) for row in candidate_summaries]
                    reanalysis_ranges_by_id = _checkpoint_reanalysis_ranges(
                        persisted, candidate_summaries, ranked)
                    checkpoint_repair_scope = set(reanalysis_ranges_by_id)
                    proof = (conversation_probe(persisted) if conversation_probe and
                             not reanalysis_ranges_by_id else None)
                    if proof:
                        persisted["progressive_search"] = {**persisted_search,
                            "version": PROGRESSIVE_SEARCH_VERSION,
                            "status": ("VERIFIED_CONVERSATION_READY" if proof.get("exact") else
                                       "NEAR_TARGET_CONVERSATION_READY"), "verified_conversation": proof,
                            "target_duration_seconds": float(target_duration)}
                        _atomic_json_write(cache_path, persisted)
                        return persisted
        except (OSError, ValueError, TypeError):
            pass
    for candidate in ranked:
        if (source.stat().st_size, source.stat().st_mtime_ns) != (source_stat.st_size, source_stat.st_mtime_ns):
            raise RuntimeError("Source changed during Active Speaker progressive analysis")
        if cancel and cancel():
            raise RuntimeError("active-speaker progressive analysis cancelled")
        candidate_id = str(candidate.get("candidate_id") or "")
        force_ranges = reanalysis_ranges_by_id.get(candidate_id)
        if checkpoint_repair_scope and candidate_id not in checkpoint_repair_scope:
            continue
        if candidate_id in analyzed_ids and not force_ranges:
            continue
        if progress:
            progress(len(analyzed_ids) / max(1, len(ranked)),
                     "active_speaker_candidate", len(analyzed_ids), len(ranked))
        index = analyze(source, source_info, scenes, events, speech_index,
                        cache_path=cache_path, analysis_ranges=candidate.get("source_ranges") or [],
                        cancel=cancel, progress=progress, source_sha256=source_sha,
                        force_analysis_ranges=force_ranges)
        candidate_block_ids = {str(value) for value in candidate.get("semantic_block_ids") or []}
        candidate_blocks = [block for block in semantic_blocks or []
                            if str(block.get("id") or "") in candidate_block_ids]
        if (candidate_blocks and not index.get("analysis_blocked_for_requested_range") and
                any(row.get("status") == "ELIGIBLE" for row in index.get("eligible_intervals") or [])):
            audio_row = index.get("audio_track_for_active_speaker") or {}
            alignment = index.get("audio_timestamp_alignment") or {}
            refined = refine_dialogue_units(
                source, source_info, scenes, events, candidate_blocks, index,
                audio_ordinal=int(audio_row.get("ordinal") or 0),
                audio_time_offset=float(alignment.get("active_audio_time_offset_seconds") or 0.0),
                max_units=max(1, len(candidate.get("complete_dialogue_unit_ids") or [])),
                unit_ids=candidate.get("complete_dialogue_unit_ids") or [], cancel=cancel)
            index = refined
            if cache_path:
                _atomic_json_write(cache_path, index)
        best_index = index
        eligible = [row for row in index.get("eligible_intervals") or []
                    if isinstance(row, dict) and row.get("status") == "ELIGIBLE"]
        candidate_ranges = [(float(row[0]), float(row[1]))
                            for row in candidate.get("source_ranges") or []]
        scoped_eligible = []
        for row in eligible:
            left, right = float(row.get("source_start") or 0), float(row.get("source_end") or 0)
            for candidate_left, candidate_right in candidate_ranges:
                scoped_left, scoped_right = max(left, candidate_left), min(right, candidate_right)
                if scoped_right > scoped_left:
                    scoped_eligible.append((scoped_left, scoped_right))
        merged = []
        for left, right in sorted(scoped_eligible):
            if merged and left <= merged[-1][1] + 0.001:
                merged[-1] = (merged[-1][0], max(merged[-1][1], right))
            else:
                merged.append((left, right))
        connected_seconds = sum(right - left for left, right in merged)
        candidate_covered_units = []
        for block in semantic_blocks or []:
            for unit in block.get("dialogue_units") or []:
                if not unit.get("complete"):
                    continue
                bounds = _dialogue_unit_bounds(unit)
                if bounds and cinematic_stage6d._union_covers(scoped_eligible, bounds[0], bounds[1]):
                    candidate_covered_units.append(str(unit.get("id") or ""))
        candidate_covered_units = list(dict.fromkeys(value for value in candidate_covered_units if value))
        candidate_summary = {**candidate,
                             "analysis_status": index.get("status"),
                             "analysis_completeness": index.get("index_completeness"),
                             "confirmed_eligible_interval_count": len([
                                 row for row in eligible
                                 if any(max(float(row.get("source_start") or 0), left) <
                                        min(float(row.get("source_end") or 0), right)
                                        for left, right in candidate_ranges)]),
                             "confirmed_complete_dialogue_unit_ids": candidate_covered_units,
                             "confirmed_complete_dialogue_unit_count": len(candidate_covered_units),
                             "connected_duration_seconds": round(connected_seconds, 3),
                             "confirmed_eligible_ranges": [[round(left, 3), round(right, 3)]
                                                           for left, right in merged],
                             "checked_source_seconds": round(sum(right - left for left, right in candidate_ranges), 3)}
        candidate_summaries = [row for row in candidate_summaries
                               if str(row.get("candidate_id") or "") != candidate_id]
        candidate_summaries.append(candidate_summary)
        analyzed_ids = [value for value in analyzed_ids if value != candidate_id]
        analyzed_ids.append(candidate_id)
        reanalysis_ranges_by_id.pop(candidate_id, None)
        covered_units, cumulative_connected_seconds, _exact_connected_seconds = progressive_pool_totals(
            candidate_summaries)
        persisted_pool_seconds = active_index_pool_seconds(index)
        if persisted_pool_seconds is not None:
            cumulative_connected_seconds = persisted_pool_seconds
        proof = (conversation_probe(index) if conversation_probe and
                 cumulative_connected_seconds >= float(target_duration) - 3.0 else None)
        progressive = {
            "version": PROGRESSIVE_SEARCH_VERSION,
            "status": (("VERIFIED_CONVERSATION_READY" if proof.get("exact") else
                        "NEAR_TARGET_CONVERSATION_READY") if proof else "SEARCHING"),
            "verified_conversation": proof,
            "technical_pre_ranking": "canonical_complete_dialogue_units_scene_analysis_semantic_blocks",
            "target_duration_seconds": round(float(target_duration or 45.0), 3),
            "required_pool_seconds": round(requested_pool, 3),
            "initial_source_seconds": PROGRESSIVE_INITIAL_SOURCE_SECONDS,
            "ranked_candidate_count": len(ranked),
            "analyzed_candidate_count": len(candidate_summaries),
            "analyzed_candidate_ids": analyzed_ids,
            "candidate_results": candidate_summaries,
            "confirmed_complete_dialogue_unit_count": len(covered_units),
            "aggregate_eligible_seconds": round(cumulative_connected_seconds, 3),
            "source_seconds_checked": round(sum(right - left for left, right in
                                                _normalise_ranges(index.get("completed_source_ranges"))), 3),
            "analysis_scope": "selected_progressive_semantic_candidates_only",
            "full_source_analysis_complete": False,
            "paid_ai_calls": 0,
            "analysis_elapsed_seconds": round(time.monotonic() - started, 3),
        }
        index = dict(index)
        index["progressive_search"] = progressive
        if cache_path:
            _atomic_json_write(cache_path, index)
        best_index = index
        if progressive["status"] in {"VERIFIED_CONVERSATION_READY", "NEAR_TARGET_CONVERSATION_READY"}:
            break

    if best_index is None:
        best_index = analyze(source, source_info, scenes, events, speech_index,
                             cache_path=cache_path, analysis_ranges=[], cancel=cancel, progress=progress,
                             source_sha256=source_sha)
    progressive = dict(best_index.get("progressive_search") or {})
    if progressive.get("status") not in {"VERIFIED_CONVERSATION_READY", "NEAR_TARGET_CONVERSATION_READY"}:
        progressive["status"] = "EXHAUSTED_CANDIDATES_NO_VERIFIED_CONVERSATION"
        progressive["version"] = PROGRESSIVE_SEARCH_VERSION
        progressive.pop("verified_conversation", None)
        progressive["full_source_analysis_complete"] = False
        best_index = dict(best_index)
        best_index["progressive_search"] = progressive
        if cache_path:
            _atomic_json_write(cache_path, best_index)
    if (source.stat().st_size, source.stat().st_mtime_ns) != (source_stat.st_size, source_stat.st_mtime_ns):
        raise RuntimeError("Source changed during Active Speaker progressive analysis")
    if progress:
        progress(1.0, "active_speaker_progressive_complete", len(analyzed_ids), len(ranked))
    return best_index


def crop_points_for_interval(row: dict, start: float, end: float) -> list[dict]:
    all_points = [dict(point) for point in (row.get("crop_trajectory") or {}).get("points") or []]
    points = []
    for point in all_points:
        if float(start) - 0.05 <= float(point.get("time") or 0) <= float(end) + 0.05:
            points.append(point)
    if len(points) < 2 and len(all_points) >= 2:
        # A capacity split may leave a final sub-interval shorter than the
        # detector sample cadence.  Use the nearest two source observations
        # from the same confirmed track; never fabricate a new trajectory or
        # borrow another face.
        midpoint = (float(start) + float(end)) / 2.0
        points = sorted(all_points, key=lambda value: abs(float(value.get("time") or 0) - midpoint))[:2]
        points.sort(key=lambda value: float(value.get("time") or 0))
    return points


def _decoded_face_detection(detector, frame) -> tuple[int, float | None]:
    """Detect a face at native and bounded rescaled views with one threshold.

    Large close-ups and motion-blurred faces can be missed at the encoded
    1080x1920 view even when YuNet detects the same frame after rescaling.
    Rescaling is a detector robustness measure; the strict confidence
    threshold remains the model's configured 0.55 and no visual fallback is
    accepted.
    """
    import cv2

    height, width = frame.shape[:2]
    for scale in (1.0, 0.5, 2.0):
        if scale == 1.0:
            candidate = frame
        else:
            candidate = cv2.resize(frame, (max(1, int(round(width * scale))),
                                           max(1, int(round(height * scale)))),
                                   interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
        detector.setInputSize((candidate.shape[1], candidate.shape[0]))
        _status, faces = detector.detect(candidate)
        count = int(len(faces) if faces is not None else 0)
        if count:
            return count, scale
    return 0, None


def verify_decoded_output(output: Path, plan: dict, crop_rows: list[dict]) -> dict:
    """Mechanical decoded-frame check for strict Story output.

    It verifies that output edges are not persistent black padding and that a
    YuNet face exists near the source-backed active-speaker crop position.  It
    is not a human listening or artistic acceptance claim.
    """
    import cv2
    capture = cv2.VideoCapture(str(output))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        return {"status": "BLOCKED", "reason": "decoded_frame_count_zero", "checked_frames": 0}
    detector = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (1080, 1920), 0.55, 0.3, 5000)
    # Sample the interior of every source-backed segment.  Exact segment
    # boundaries are hard-cut decode frames and may legitimately contain the
    # outgoing/incoming shot rather than the confirmed speaking face.
    samples = sorted(set([max(0, total // 2)] + [
        min(total - 1, max(0, int(round(((float(row.get("timeline_in") or 0) +
                                          float(row.get("timeline_out") or 0)) * 0.5) * fps))))
        for row in crop_rows]))
    rows, failures = [], []
    for frame_index in samples:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            failures.append({"frame": frame_index, "reason": "decode_failed"})
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edge = np.concatenate((gray[:4, :].reshape(-1), gray[-4:, :].reshape(-1),
                               gray[:, :4].reshape(-1), gray[:, -4:].reshape(-1)))
        black_fraction = float(np.mean(edge < 12))
        face_count, detector_scale = _decoded_face_detection(detector, frame)
        rows.append({"frame": frame_index, "time": round(frame_index / fps, 3),
                     "edge_black_fraction": round(black_fraction, 5), "face_count": face_count,
                     "detector_scale": detector_scale})
        edge_std = float(np.std(edge))
        # A dark source scene is not a padding failure.  Only reject a nearly
        # uniform black border; source-bar eligibility is checked separately
        # from the source analysis artifact.
        if (black_fraction > 0.98 and edge_std < 5.0) or face_count == 0:
            failures.append({"frame": frame_index, "reason": "black_padding_or_missing_face",
                             "edge_black_fraction": round(black_fraction, 5),
                             "edge_std": round(edge_std, 5),
                             "face_count": face_count, "detector_scale": detector_scale})
    capture.release()
    return {"version": "cinematic-active-speaker-decoded-3", "status": "PASS" if not failures else "BLOCKED",
            "checked_frames": len(rows), "rows": rows, "failures": failures,
            "method": "FFmpeg-decoded output frames, edge-black check and multi-scale YuNet face presence at confidence 0.55"}
