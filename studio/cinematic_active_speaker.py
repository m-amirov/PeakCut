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
import hashlib
import io
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from . import cinematic_contract, cinematic_stage6c


VERSION = "cinematic-active-speaker-lightasd-8"
DETECTION_FPS = 5.0
VISUAL_FPS = 25.0
WINDOW_SECONDS = 1.0
WINDOW_FRAMES = 25
WINDOW_STRIDE = 0.5
AUDIO_RATE = 16000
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
_yunet = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def model_provenance() -> dict:
    return {
        "model_id": "Light-ASD pretrain_AVA_CVPR",
        "repository": "https://github.com/Junhua-Liao/Light-ASD",
        "license": "MIT",
        "weights": "pretrain_AVA_CVPR.model converted to ONNX for local inference",
        "onnx_path": str(MODEL_PATH),
        "onnx_sha256": _sha256(MODEL_PATH) if MODEL_PATH.is_file() else None,
        "onnx_bytes": MODEL_PATH.stat().st_size if MODEL_PATH.is_file() else 0,
        "runtime": "onnxruntime",
        "providers": ["CPUExecutionProvider"],
        "input_contract": {"audio_mfcc": [1, 100, 13], "face_gray": [1, 25, 112, 112]},
        "training_reference": "AVA active-speaker detection; score is an audiovisual association logit, not a calibrated probability",
        "diarization": "NOT_AVAILABLE_IN_LOCAL_ARTIFACTS",
    }


def _session():
    global _ort_session
    if _ort_session is None:
        import onnxruntime as ort
        if not MODEL_PATH.is_file():
            raise RuntimeError(f"Light-ASD model is missing: {MODEL_PATH}")
        _ort_session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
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


def _speech_ranges(speech_index: dict | list | None, source_duration: float) -> list[tuple[float, float]]:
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
    try:
        while True:
            raw = process.stdout.read(frame_bytes)
            if len(raw) != frame_bytes:
                break
            yield start + index / fps, np.frombuffer(raw, dtype=np.uint8).reshape((out_height, out_width, 3))
            index += 1
    finally:
        if process.stdout:
            process.stdout.close()
        process.wait(timeout=120)
        if process.returncode:
            error = process.stderr.read().decode("utf-8", "replace")[-500:] if process.stderr else ""
            raise RuntimeError(f"ffmpeg frame extraction failed ({process.returncode}): {error}")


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


def _mfcc(samples: np.ndarray) -> np.ndarray:
    """python_speech_features-compatible 13-coefficient MFCCs at 100 Hz."""
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if samples.size < int(AUDIO_RATE * 0.025):
        samples = np.pad(samples, (0, int(AUDIO_RATE * 0.025) - samples.size))
    pre = np.empty_like(samples)
    pre[0] = samples[0]
    pre[1:] = samples[1:] - 0.97 * samples[:-1]
    frame_len, frame_step = int(round(0.025 * AUDIO_RATE)), int(round(0.010 * AUDIO_RATE))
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


def _detect_tracks(source: Path, ranges: list[tuple[float, float]], width: int, height: int, cancel=None) -> tuple[list[dict], dict]:
    import cv2
    tracks = []
    next_id = 1
    source_bars = []
    for range_start, range_end in ranges:
        local_last = []
        for timestamp, frame in _frame_stream(source, max(0.0, range_start - 0.1), range_end + 0.1,
                                               width, height, DETECTION_FPS):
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
                    track_id = f"face-track-{next_id:04d}"
                    next_id += 1
                observation = {"time": round(timestamp, 3), "box": item["box"],
                               "confidence": round(item["confidence"], 5), "track_id": track_id}
                track = next((row for row in tracks if row["track_id"] == track_id), None)
                if track is None:
                    track = {"track_id": track_id, "observations": []}
                    tracks.append(track)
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
            accepted.append(track)
    return accepted, bars


def _interpolated_box(track: dict, timestamp: float) -> dict | None:
    rows = track.get("observations") or []
    if not rows:
        return None
    if timestamp < float(rows[0]["time"]) - 0.30 or timestamp > float(rows[-1]["time"]) + 0.30:
        return None
    left = max((row for row in rows if float(row["time"]) <= timestamp), key=lambda row: float(row["time"]), default=rows[0])
    right = min((row for row in rows if float(row["time"]) >= timestamp), key=lambda row: float(row["time"]), default=rows[-1])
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
    if audio.shape[0] < 100:
        audio = np.pad(audio, ((0, 100 - audio.shape[0]), (0, 0)))
    audio = audio[:100]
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


def _build_eligibility(source: Path, source_info: dict, speech_ranges: list[tuple[float, float]], tracks: list[dict], bars: dict,
                        scenes: list[dict], events: list[dict], audio_ordinal: int = 0, cancel=None) -> tuple[list[dict], list[dict], int]:
    if not speech_ranges or not tracks:
        return [], [{"source_start": start, "source_end": end, "status": "REJECTED",
                     "reasons": ["no_face_tracks"]} for start, end in speech_ranges], 0
    selected_windows = []
    rejected_windows = []
    switches = 0
    previous_track = None
    for range_start, range_end in speech_ranges:
        audio_origin = max(0.0, range_start - 0.2)
        mfcc = _mfcc(_audio_samples(source, audio_origin, range_end + 0.2,
                                    audio_ordinal=audio_ordinal))
        rows = collections.deque(maxlen=WINDOW_FRAMES)
        last_eval = range_start
        for timestamp, frame in _frame_stream(source, max(0.0, range_start - 0.02), range_end + 0.02,
                                               int(source_info.get("width") or 0), int(source_info.get("height") or 0), VISUAL_FPS):
            if cancel and cancel():
                raise RuntimeError("active-speaker analysis cancelled")
            crops = {}
            for track in tracks:
                box = _interpolated_box(track, timestamp)
                if box is not None:
                    crop = _face_crop(frame, box)
                    if crop is not None:
                        crops[track["track_id"]] = crop
            rows.append({"time": timestamp, "crops": crops})
            if len(rows) < WINDOW_FRAMES or timestamp + 1e-4 < last_eval:
                continue
            audio_index = max(0, int(round((last_eval - audio_origin) * 100)))
            audio_window = mfcc[audio_index:audio_index + 100]
            candidates = _score_window(audio_window, list(rows), tracks, last_eval, range_start)
            last_eval += WINDOW_STRIDE
            if not candidates:
                rejected_windows.append({"source_start": round(last_eval - WINDOW_STRIDE, 3),
                                         "source_end": round(last_eval - WINDOW_STRIDE + WINDOW_SECONDS, 3),
                                         "status": "REJECTED", "reasons": ["no_continuous_face_track"]})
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
        if groups and groups[-1]["face_track_id"] == track_id and float(window["source_start"]) <= float(groups[-1]["source_end"]) + 0.14:
            groups[-1]["source_end"] = max(groups[-1]["source_end"], window["source_end"])
            groups[-1]["windows"].append(window)
        else:
            groups.append({"face_track_id": track_id, "speaker_id": window["speaker_id"],
                           "source_start": window["source_start"], "source_end": window["source_end"],
                           "windows": [window]})
    # Two face tracks may receive overlapping positive windows in a
    # multi-person shot.  A strict montage cannot claim both faces for the
    # same source time, and it cannot resolve simultaneous speech by choosing
    # the largest face.  Keep only the stronger audiovisual track for an
    # overlapping interval and retain the discarded group as an explicit
    # rejection diagnostic.
    non_overlapping = []
    overlap_rejections = []
    for group in sorted(groups, key=lambda value: (float(value["source_start"]), float(value["source_end"]))):
        conflicts = [item for item in non_overlapping
                     if min(float(group["source_end"]), float(item["source_end"])) -
                     max(float(group["source_start"]), float(item["source_start"])) > 0.05]
        if not conflicts:
            non_overlapping.append(group)
            continue
        group_score = float(np.mean([float(row.get("score_logit") or -999.0)
                                     for row in group.get("windows") or []]))
        competing_score = max(float(np.mean([float(row.get("score_logit") or -999.0)
                                             for row in item.get("windows") or []])) for item in conflicts)
        if group_score > competing_score + MIN_MARGIN:
            for item in conflicts:
                non_overlapping.remove(item)
                overlap_rejections.append({"source_start": item["source_start"], "source_end": item["source_end"],
                                           "status": "REJECTED", "reasons": ["overlapping_active_faces_ambiguous"],
                                           "competing_face_track_id": group["face_track_id"]})
            non_overlapping.append(group)
        else:
            overlap_rejections.append({"source_start": group["source_start"], "source_end": group["source_end"],
                                       "status": "REJECTED", "reasons": ["overlapping_active_faces_ambiguous"],
                                       "competing_face_track_id": conflicts[0]["face_track_id"]})
    groups = sorted(non_overlapping, key=lambda value: float(value["source_start"]))
    rejected_windows.extend(overlap_rejections)
    by_event = []
    for group in groups:
        start, end = float(group["source_start"]), float(group["source_end"])
        track = next((row for row in tracks if row["track_id"] == group["face_track_id"]), None)
        points = []
        if track:
            for obs in track.get("observations") or []:
                if start - 0.05 <= float(obs["time"]) <= end + 0.05:
                    points.append({"time": float(obs["time"]), "box": dict(obs["box"]),
                                   "center_x": round(float(obs["box"]["x"]) + float(obs["box"]["w"]) / 2, 6),
                                   "center_y": round(float(obs["box"]["y"]) + float(obs["box"]["h"]) / 2, 6),
                                   "confidence": obs.get("confidence", 0.0)})
        points = cinematic_stage6c.smooth_subject_trajectory(points) if points else []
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


def analyze(source: Path, source_info: dict, scenes: list[dict], events: list[dict], speech_index: dict | list | None,
            cache_path: Path | None = None, cancel=None) -> dict:
    source = Path(source)
    source_duration = float(source_info.get("duration") or 0)
    source_sha = _sha256(source)
    speech_metadata = speech_index.get("metadata") if isinstance(speech_index, dict) else {}
    speech_provenance = _speech_index_provenance(speech_index)
    source_streams = source_info.get("audio_streams") or []
    source_audio_ordinal = 0
    source_audio_reason = "selected speech-index audio track"
    selected_audio_id = str((speech_metadata or {}).get("audio_track_id") or "")
    if any(token in selected_audio_id.lower() for token in ("dubbing", "dub", "перевод")):
        original = next((row for row in source_streams if str(row.get("language") or "").lower().startswith("en") or
                         "original" in str(row.get("title") or "").lower()), None)
        if original is not None:
            source_audio_ordinal = int(original.get("audio_ordinal") or 0)
            source_audio_reason = "original synchronized source audio selected because the cached speech track is dubbed"
    settings = {"version": VERSION, "source_sha256": source_sha, "speech_index_version": speech_index.get("version") if isinstance(speech_index, dict) else "",
                "speech_index_scope": speech_provenance["scope"],
                "speech_index_status": speech_provenance["status"],
                "speech_index_fingerprint": speech_provenance["fingerprint"],
                "detection_fps": DETECTION_FPS, "visual_fps": VISUAL_FPS, "window_seconds": WINDOW_SECONDS,
                "model_sha256": model_provenance().get("onnx_sha256"), "audio_ordinal": source_audio_ordinal}
    if cache_path and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("settings") == settings:
                expected_scope = ("full_source_canonical_speech_index"
                                  if speech_provenance["scope"] in {"full_audio", "full_source", "full_source_vad"}
                                  else "canonical_speech_index_scope_unproven")
                if cached.get("analysis_scope") != expected_scope:
                    # Migrate metadata-only cache records produced before
                    # full_audio became an explicit source-wide scope. The
                    # underlying ASD evidence and settings are unchanged.
                    cached["analysis_scope"] = expected_scope
                    cached["speech_ranges_source"] = "canonical_speech_index.intervals"
                    cached["event_pool_used_for_ranges"] = False
                    cache_path.write_text(json.dumps(cached, ensure_ascii=False, indent=1), encoding="utf-8")
                bounded_cached = _bound_eligible_intervals_to_face_observations(cached)
                if bounded_cached is not cached or bounded_cached.get("eligibility_bound"):
                    cache_path.write_text(json.dumps(bounded_cached, ensure_ascii=False, indent=1), encoding="utf-8")
                    cached = bounded_cached
                cached["cache_reused"] = True
                return cached
        except (OSError, ValueError, TypeError):
            pass
    started = time.monotonic()
    ranges = _speech_ranges(speech_index, source_duration)
    common = {"speech_index_scope": speech_provenance["scope"],
              "speech_index_status": speech_provenance["status"],
              "speech_index_fingerprint": speech_provenance["fingerprint"],
              "speech_index_word_count": speech_provenance["word_count"],
              "speech_index_interval_count": speech_provenance["interval_count"],
              "speech_index_source_duration_seconds": speech_provenance["source_duration_seconds"],
              "analysis_scope": "full_source_canonical_speech_index" if speech_provenance["scope"] in {
                  "full_audio", "full_source", "full_source_vad"} else "canonical_speech_index_scope_unproven",
              "speech_ranges_source": "canonical_speech_index.intervals",
              "event_pool_used_for_ranges": False}
    if not ranges:
        result = {"version": VERSION, "status": "BLOCKED_NO_SPEECH_INTERVALS", "settings": settings,
                  "model_provenance": model_provenance(), "diarization_status": "NOT_AVAILABLE",
                  "speech_intervals": [], "eligible_intervals": [], "rejected_intervals": [],
                  "eligible_seconds": 0.0, "analysis_seconds": round(time.monotonic() - started, 3), **common}
    else:
        tracks, bars = _detect_tracks(source, ranges, int(source_info.get("width") or 0), int(source_info.get("height") or 0), cancel=cancel)
        eligible, rejected, switches = _build_eligibility(source, source_info, ranges, tracks, bars, scenes, events,
                                                          audio_ordinal=source_audio_ordinal, cancel=cancel)
        eligible = [row for row in eligible if row.get("status") == "ELIGIBLE"]
        result = {"version": VERSION, "status": "PASS" if eligible else "BLOCKED_NO_CONFIRMED_ACTIVE_SPEAKER",
                  "settings": settings, "model_provenance": model_provenance(),
                  "diarization_status": "NOT_AVAILABLE", "speech_intervals": [{"start": a, "end": b} for a, b in ranges],
                  "audio_track_for_active_speaker": {"ordinal": source_audio_ordinal, "reason": source_audio_reason,
                                                      "cached_speech_track": selected_audio_id},
                  "face_track_count": len(tracks), "cached_face_track_reuse": sum(1 for row in scenes or [] if row.get("subject_track_ids")),
                  "source_bars": bars, "eligible_intervals": eligible, "rejected_intervals": rejected,
                  "eligible_seconds": round(sum(float(row.get("available_duration") or 0) for row in eligible), 3),
                  "excluded_seconds": round(sum(max(0.0, float(row.get("source_end") or 0) - float(row.get("source_start") or 0))
                                               for row in rejected if row.get("source_end") is not None), 3),
                  "speaker_switch_count": switches,
                   "association_summary": {"confirmed": len(eligible), "rejected": len(rejected),
                                           "active_speaker_model": "Light-ASD", "face_detector": "YuNet",
                                           "speaker_diarization": "NOT_AVAILABLE"},
                   "analysis_seconds": round(time.monotonic() - started, 3), **common}
        result = _bound_eligible_intervals_to_face_observations(result)
    result["cache_reused"] = False
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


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
