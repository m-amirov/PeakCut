"""CPU Silero VAD and a provenance-aware source speech activity map.

This module is deliberately separate from ASR and from the montage solver.
Silero supplies speech-positive evidence; ASR and RMS remain independent
evidence streams and are never silently substituted for one another.
"""
from __future__ import annotations

import ctypes
import bisect
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import media, speech_activity, speech_index


MAP_VERSION = "stage6e2-neural-speech-activity-map-1"
ALGORITHM_VERSION = "stage6e2-silero-vad-source-map-1"
MODEL_ID = "k2-fsa-silero-vad-onnx"
MODEL_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
MODEL_FILENAME = "silero_vad.onnx"
MODEL_SHA256 = "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6"
MODEL_SIZE_BYTES = 643854
MODEL_LICENSE = "MIT"
DEFAULT_CONFIG = {
    "sample_rate": 16000,
    "threshold": 0.5,
    "min_speech_duration": 0.2,
    "min_silence_duration": 0.4,
    "padding_seconds": 0.15,
    "max_speech_duration": 30.0,
    "window_size": 512,
    "num_threads": 1,
    "provider": "cpu",
    "buffer_size_seconds": 60.0,
    "energy_frame_seconds": 0.02,
    "energy_gap_seconds": 0.12,
}


class SpeechVADCancelled(InterruptedError):
    """The caller requested cancellation during source decoding."""


class SpeechVADModelError(RuntimeError):
    """The pinned model or the installed sherpa runtime is unavailable."""


def _number(value, fallback=0.0):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return fallback
    return value if math.isfinite(value) else fallback


def sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise_config(config: dict | None = None) -> dict:
    out = dict(DEFAULT_CONFIG)
    if isinstance(config, dict):
        out.update(config)
    out["sample_rate"] = int(out["sample_rate"])
    out["threshold"] = float(out["threshold"])
    out["min_speech_duration"] = float(out["min_speech_duration"])
    out["min_silence_duration"] = float(out["min_silence_duration"])
    out["padding_seconds"] = float(out["padding_seconds"])
    out["max_speech_duration"] = float(out["max_speech_duration"])
    out["window_size"] = int(out["window_size"])
    out["num_threads"] = int(out["num_threads"])
    out["buffer_size_seconds"] = float(out["buffer_size_seconds"])
    out["energy_frame_seconds"] = float(out["energy_frame_seconds"])
    out["energy_gap_seconds"] = float(out["energy_gap_seconds"])
    if out["sample_rate"] != 16000:
        raise ValueError("The pinned Silero artifact is configured for 16000 Hz.")
    if not 0.0 < out["threshold"] < 1.0:
        raise ValueError("VAD threshold must be between 0 and 1.")
    if out["min_speech_duration"] <= 0 or out["min_silence_duration"] <= 0:
        raise ValueError("VAD duration parameters must be positive.")
    if out["padding_seconds"] < 0 or out["max_speech_duration"] <= 0:
        raise ValueError("VAD padding and maximum speech duration are invalid.")
    return out


def model_provenance(model_path: Path, config: dict | None = None) -> dict:
    """Validate the pinned artifact and expose runtime/model provenance."""
    path = Path(model_path).resolve()
    if not path.is_file():
        raise SpeechVADModelError(f"Silero VAD model is missing: {path}")
    got_sha = sha256(path)
    if got_sha != MODEL_SHA256:
        raise SpeechVADModelError(
            f"Silero VAD model SHA-256 mismatch: expected {MODEL_SHA256}, got {got_sha}")
    if path.stat().st_size != MODEL_SIZE_BYTES:
        raise SpeechVADModelError(
            f"Silero VAD model size mismatch: expected {MODEL_SIZE_BYTES}, got {path.stat().st_size}")
    try:
        import sherpa_onnx
    except Exception as exc:  # noqa: BLE001
        raise SpeechVADModelError(f"sherpa-onnx cannot be imported: {exc}") from exc
    missing = [name for name in ("VadModelConfig", "VoiceActivityDetector") if not hasattr(sherpa_onnx, name)]
    if missing:
        raise SpeechVADModelError("Installed sherpa-onnx lacks VAD API: " + ", ".join(missing))
    return {
        "model_id": MODEL_ID,
        "filename": MODEL_FILENAME,
        "source_url": MODEL_URL,
        "sha256": got_sha,
        "size_bytes": path.stat().st_size,
        "license": MODEL_LICENSE,
        "runtime": "sherpa-onnx",
        "runtime_version": str(getattr(sherpa_onnx, "version", "unknown")),
        "onnxruntime_version": str(getattr(sherpa_onnx, "onnxruntime_version", "unknown")),
        "provider": "cpu",
        "sample_rate": _normalise_config(config)["sample_rate"],
    }


def cache_key(source_sha256: str, track: dict, canonical_index_key: str, model: dict, config: dict) -> str:
    payload = {
        "source_sha256": str(source_sha256).lower(),
        "audio_track_id": speech_index.audio_track_id(track),
        "canonical_index_key": str(canonical_index_key or ""),
        "model": {key: model.get(key) for key in ("model_id", "sha256", "runtime_version", "provider")},
        "config": _normalise_config(config),
        "algorithm_version": ALGORITHM_VERSION,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def map_path(root: Path, key: str) -> Path:
    return Path(root) / f"speech-map-stage6e2-{str(key)[:24]}.json"


def load_matching_map(root: Path, metadata: dict) -> tuple[Path, dict] | None:
    root = Path(root)
    for path in sorted(root.glob("speech-map-stage6e2-*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if data.get("version") == MAP_VERSION and data.get("metadata") == metadata:
            return path, data
    return None


def load_compatible_map(root: Path, source_sha256: str, audio_track_id: str) -> tuple[Path, dict] | None:
    """Load a complete map for the same source/track when only the ASR key changed."""
    root = Path(root)
    for path in sorted(root.glob("speech-map-stage6e2-*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        metadata = data.get("metadata") if isinstance(data, dict) else None
        if (data.get("version") == MAP_VERSION and data.get("status") == "complete" and
                isinstance(metadata, dict) and metadata.get("source_sha256") == source_sha256 and
                metadata.get("audio_track_id") == audio_track_id):
            return path, data
    return None


def atomic_write(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    temporary.replace(path)


def _current_rss_bytes() -> int | None:
    if sys.platform != "win32":
        return None
    try:
        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong), ("page_fault_count", ctypes.c_ulong),
                ("peak_working_set_size", ctypes.c_size_t), ("working_set_size", ctypes.c_size_t),
                ("quota_peak_paged_pool_usage", ctypes.c_size_t), ("quota_paged_pool_usage", ctypes.c_size_t),
                ("quota_peak_non_paged_pool_usage", ctypes.c_size_t), ("quota_non_paged_pool_usage", ctypes.c_size_t),
                ("pagefile_usage", ctypes.c_size_t), ("peak_pagefile_usage", ctypes.c_size_t),
            ]
        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        ok = psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        return int(counters.peak_working_set_size) if ok else None
    except Exception:  # noqa: BLE001
        return None


class _EnergyAccumulator:
    def __init__(self, sample_rate: int, frame_seconds: float):
        self.sample_rate = sample_rate
        self.frame = max(80, int(round(sample_rate * frame_seconds)))
        self.pending = np.zeros(0, dtype=np.float32)
        self.pending_start = 0
        self.values: list[float] = []
        self.starts: list[int] = []
        self.total_samples = 0

    def push(self, samples: np.ndarray, start_sample: int) -> None:
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if not len(samples):
            return
        if not len(self.pending):
            self.pending_start = int(start_sample)
        merged = np.concatenate((self.pending, samples))
        count = len(merged) // self.frame
        if count:
            frames = merged[:count * self.frame].reshape(count, self.frame)
            rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
            self.values.extend(float(value) for value in rms)
            self.starts.extend(self.pending_start + index * self.frame for index in range(count))
            self.pending_start += count * self.frame
        self.pending = merged[count * self.frame:]
        self.total_samples = max(self.total_samples, int(start_sample) + len(samples))

    def intervals(self, duration: float, gap_seconds: float) -> list[dict]:
        if not self.values:
            return []
        values = np.asarray(self.values, dtype=np.float32)
        floor = float(np.percentile(values, 20))
        threshold = max(10 ** (-48 / 20), floor * 2.0)
        active = values >= threshold
        gap_frames = max(1, int(round(gap_seconds * self.sample_rate / self.frame)))
        run = 0
        for index, value in enumerate(active):
            if value:
                run = 0
            else:
                run += 1
                if run <= gap_frames:
                    active[index] = True
        rows = []
        start = None
        for index, value in enumerate(np.r_[active, False]):
            if value and start is None:
                start = index
            elif not value and start is not None:
                end = index
                left = self.starts[start] / self.sample_rate
                right = min(duration, (self.starts[end - 1] + self.frame) / self.sample_rate)
                if right - left >= 0.08:
                    rms = float(np.sqrt(np.mean(values[start:end] ** 2) + 1e-12))
                    rows.append({"start": round(max(0.0, left), 3), "end": round(max(left, right), 3),
                                 "rms_dbfs": round(20 * math.log10(max(rms, 1e-6)), 3)})
                start = None
        return rows


def _new_vad(model_path: Path, config: dict):
    try:
        import sherpa_onnx
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = str(Path(model_path).resolve())
        cfg.silero_vad.threshold = config["threshold"]
        cfg.silero_vad.min_speech_duration = config["min_speech_duration"]
        cfg.silero_vad.min_silence_duration = config["min_silence_duration"]
        cfg.silero_vad.max_speech_duration = config["max_speech_duration"]
        cfg.silero_vad.window_size = config["window_size"]
        cfg.sample_rate = config["sample_rate"]
        cfg.num_threads = config["num_threads"]
        cfg.provider = config.get("provider", "cpu")
        return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=config["buffer_size_seconds"]), cfg
    except SpeechVADModelError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise SpeechVADModelError(f"Could not create Silero VAD: {exc}") from exc


def _drain(vad, sample_rate: int, limit: float | None = None) -> list[dict]:
    rows = []
    while not vad.empty():
        segment = vad.front
        start = max(0.0, float(segment.start) / sample_rate)
        end = start + len(segment.samples) / sample_rate
        if limit is None or start < limit:
            rows.append({"start": round(start, 3), "end": round(min(end, limit) if limit else end, 3),
                         "sample_start": int(segment.start), "sample_count": len(segment.samples)})
        vad.pop()
    return rows


def infer_samples(samples: np.ndarray, model_path: Path, config: dict | None = None,
                  origin: float = 0.0, cancel=None) -> dict:
    """Run actual sherpa-onnx inference over an in-memory float32 signal."""
    config = _normalise_config(config)
    model = model_provenance(model_path, config)
    vad, vad_config = _new_vad(model_path, config)
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    window = int(vad_config.silero_vad.window_size or config["window_size"])
    rows = []
    processed = 0
    for start in range(0, len(samples), window):
        if cancel and cancel():
            return {"status": "cancelled", "segments": rows, "processed_samples": processed,
                    "duration_seconds": round(processed / config["sample_rate"], 3), "model": model}
        block = samples[start:start + window]
        if len(block) < window:
            block = np.pad(block, (0, window - len(block)))
        vad.accept_waveform(np.ascontiguousarray(block, dtype=np.float32))
        rows.extend(_drain(vad, config["sample_rate"], len(samples) / config["sample_rate"]))
        processed = min(len(samples), start + len(block))
    vad.flush()
    rows.extend(_drain(vad, config["sample_rate"], len(samples) / config["sample_rate"]))
    for row in rows:
        row["start"] = round(row["start"] + origin, 3)
        row["end"] = round(row["end"] + origin, 3)
    return {"status": "complete", "segments": rows, "processed_samples": len(samples),
            "duration_seconds": round(len(samples) / config["sample_rate"], 3), "model": model}


def _terminate(process, force: bool = False) -> None:
    try:
        process.terminate()
        if force:
            process.kill()
        process.wait(timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        try:
            process.kill()
            process.wait(timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            pass


def infer_source(source: Path, audio_ordinal: int, duration: float, model_path: Path,
                 config: dict | None = None, source_start: float = 0.0, source_end: float | None = None,
                 cancel=None, progress=None) -> dict:
    """Stream one selected audio track through FFmpeg and the neural VAD."""
    config = _normalise_config(config)
    model = model_provenance(model_path, config)
    end = float(source_end) if source_end is not None else float(duration)
    start = max(0.0, float(source_start))
    limit = min(float(duration), end)
    if limit <= start:
        return {"status": "complete", "segments": [], "energy_intervals": [], "checked_seconds": 0.0,
                "model": model, "processing_seconds": 0.0, "peak_rss_bytes": _current_rss_bytes()}
    command = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", str(Path(source)),
               "-map", f"0:a:{int(audio_ordinal)}", "-t", f"{limit - start:.3f}", "-vn", "-sn", "-dn",
               "-ac", "1", "-ar", str(config["sample_rate"]), "-f", "f32le", "pipe:1"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               creationflags=media.NO_WINDOW)
    vad, vad_config = _new_vad(model_path, config)
    window = int(vad_config.silero_vad.window_size or config["window_size"])
    energy = _EnergyAccumulator(config["sample_rate"], config["energy_frame_seconds"])
    raw_segments = []
    pending = np.zeros(0, dtype=np.float32)
    consumed = 0
    decoded_samples = 0
    peak_rss = _current_rss_bytes()
    started = time.perf_counter()
    cancelled = False
    try:
        while True:
            if cancel and cancel():
                cancelled = True
                _terminate(process)
                break
            raw = process.stdout.read(window * 32 * 4)
            if not raw:
                break
            values = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=False)
            if not len(values):
                continue
            energy.push(values, int(start * config["sample_rate"]) + decoded_samples)
            decoded_samples += len(values)
            pending = np.concatenate((pending, values))
            usable = len(pending) - (len(pending) % window)
            for offset in range(0, usable, window):
                if cancel and cancel():
                    cancelled = True
                    _terminate(process)
                    break
                block = pending[offset:offset + window]
                vad.accept_waveform(np.ascontiguousarray(block, dtype=np.float32))
                raw_segments.extend(_drain(vad, config["sample_rate"], limit - start))
                consumed += len(block)
            pending = pending[usable:]
            if cancelled:
                break
            checked = min(limit - start, consumed / config["sample_rate"])
            peak_rss = max(peak_rss or 0, _current_rss_bytes() or 0) or peak_rss
            if progress:
                progress(min(1.0, checked / max(0.001, limit - start)), "inference", start + checked, limit)
        if not cancelled:
            if len(pending):
                block = np.pad(pending, (0, max(0, window - len(pending))))
                vad.accept_waveform(np.ascontiguousarray(block[:window], dtype=np.float32))
                raw_segments.extend(_drain(vad, config["sample_rate"], limit - start))
                consumed += len(pending)
            vad.flush()
            raw_segments.extend(_drain(vad, config["sample_rate"], limit - start))
        if process.poll() is None:
            process.wait(timeout=30)
        stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
        if not cancelled and process.returncode:
            raise RuntimeError(f"FFmpeg audio decode failed: {stderr[-1200:]}")
    finally:
        if process.poll() is None:
            _terminate(process, force=True)
        if process.stdout:
            process.stdout.close()
        if process.stderr:
            process.stderr.close()
    checked_samples = decoded_samples if not cancelled else consumed
    checked_seconds = min(limit - start, checked_samples / config["sample_rate"])
    # The detector reports times relative to the selected range.  Convert to
    # absolute source timestamps and clip the last segment to decoded audio.
    segments = []
    for row in raw_segments:
        left = start + float(row["start"])
        right = start + float(row["end"])
        if right > left:
            segments.append({**row, "start": round(max(start, left), 3), "end": round(min(limit, right), 3)})
    return {
        "status": "cancelled" if cancelled else "complete",
        "segments": _merge_intervals(segments),
        "energy_intervals": energy.intervals(limit, config["energy_gap_seconds"]),
        "checked_seconds": round(checked_seconds, 3),
        "model": model,
        "processing_seconds": round(time.perf_counter() - started, 3),
        "peak_rss_bytes": peak_rss,
        "sample_rate": config["sample_rate"],
        "audio_ordinal": int(audio_ordinal),
        "source_start": round(start, 3),
        "source_end": round(limit, 3),
    }


def _merge_intervals(rows: list[dict], gap: float = 0.001) -> list[dict]:
    ordered = []
    for row in sorted(rows or [], key=lambda item: (float(item.get("start") or 0), float(item.get("end") or 0))):
        left = _number(row.get("start"))
        right = _number(row.get("end"), left)
        if right <= left:
            continue
        if ordered and left <= ordered[-1]["end"] + gap:
            ordered[-1]["end"] = round(max(ordered[-1]["end"], right), 3)
            ordered[-1]["sample_count"] = ordered[-1].get("sample_count", 0) + row.get("sample_count", 0)
        else:
            ordered.append({"start": round(left, 3), "end": round(right, 3),
                            "sample_start": row.get("sample_start"), "sample_count": row.get("sample_count", 0)})
    return ordered


def _pad_intervals(rows: list[dict], padding: float, duration: float) -> list[dict]:
    return _merge_intervals([{"start": max(0.0, _number(row.get("start")) - padding),
                              "end": min(duration, _number(row.get("end")) + padding)} for row in rows])


def _overlap(left: tuple[float, float], right: tuple[float, float]) -> float:
    return min(left[1], right[1]) - max(left[0], right[0])


def _asr_windows(index: dict | None) -> list[dict]:
    rows = []
    for row in (index or {}).get("hypotheses") or []:
        if not isinstance(row, dict):
            continue
        rows.append({"window_id": str(row.get("window_id") or ""),
                     "source_start": round(_number(row.get("source_start")), 3),
                     "source_end": round(_number(row.get("source_end")), 3),
                     "status": str(row.get("status") or "unverified"),
                     "word_count": len(row.get("words") or []),
                     "local_provenance": {"window_id": str(row.get("window_id") or ""),
                                          "source_start": round(_number(row.get("source_start")), 3),
                                          "source_end": round(_number(row.get("source_end")), 3),
                                          "status": str(row.get("status") or "unverified")}})
    return rows


class _EvidenceIndex:
    """Sorted interval lookup; activity maps can contain thousands of words."""

    def __init__(self, rows: list[dict], start_key: str = "start", end_key: str = "end"):
        self.rows = sorted(
            [(_number(row.get(start_key)), _number(row.get(end_key)), row)
             for row in rows if _number(row.get(end_key)) > _number(row.get(start_key))],
            key=lambda item: (item[0], item[1]))
        self.starts = [item[0] for item in self.rows]

    def hits(self, bounds: tuple[float, float]) -> list[dict]:
        left, right = bounds
        end_index = bisect.bisect_left(self.starts, right)
        start_index = bisect.bisect_left(self.starts, left)
        # A long overlapping window may begin before this section.  Walk back
        # only through rows whose end still reaches the requested left edge.
        while start_index > 0 and self.rows[start_index - 1][1] > left + 0.001:
            start_index -= 1
        return [row for start, end, row in self.rows[start_index:end_index]
                if min(right, end) - max(left, start) > 0.001]


def _boundary_confidence(state: str, vad_hits: list[dict], asr_hits: list[dict], conflicts: list[dict]) -> dict:
    if state == speech_activity.NOT_CHECKED:
        return {"overall": "not_checked", "start": "not_checked", "end": "not_checked"}
    if asr_hits and not vad_hits:
        level = "low"
        reason = "ASR-positive interval without neural VAD overlap"
    elif conflicts:
        level = "medium"
        reason = "independent speech evidence conflicts at this interval"
    elif vad_hits:
        level = "high"
        reason = "neural VAD boundary with no independent conflict"
    else:
        level = "medium" if state in {speech_activity.NON_SPEECH_AUDIO, speech_activity.SILENCE} else "low"
        reason = "full VAD-negative evidence with auxiliary RMS classification"
    return {"overall": level, "start": level, "end": level, "reason": reason}


def build_activity_map(source_sha256: str, track: dict, canonical_index: dict, duration: float,
                       inference: dict, model: dict, config: dict | None = None,
                       canonical_index_key: str = "") -> dict:
    """Create non-overlapping source intervals from independent evidence."""
    config = _normalise_config(config)
    duration = max(0.0, float(duration))
    checked_end = min(duration, max(0.0, float(inference.get("checked_seconds") or 0.0)))
    source_start = float(inference.get("source_start") or 0.0)
    source_end = float(inference.get("source_end") or duration)
    raw_vad = [{"start": max(source_start, _number(row.get("start"))),
                "end": min(source_end, _number(row.get("end")))}
               for row in inference.get("segments") or []]
    raw_vad = [row for row in raw_vad if row["end"] > row["start"]]
    padded = _pad_intervals(raw_vad, config["padding_seconds"], duration)
    energy_rows = [{"start": max(source_start, _number(row.get("start"))),
                    "end": min(source_end, _number(row.get("end"))),
                    "rms_dbfs": row.get("rms_dbfs")}
                   for row in inference.get("energy_intervals") or []]
    energy_rows = [row for row in energy_rows if row["end"] > row["start"]]
    windows = _asr_windows(canonical_index)
    words = speech_index.normalise_words((canonical_index or {}).get("words") or [])
    padded_index = _EvidenceIndex(padded)
    energy_index = _EvidenceIndex(energy_rows)
    window_index = _EvidenceIndex(windows, "source_start", "source_end")
    word_index = _EvidenceIndex(words, "s", "e")
    points = {0.0, duration, round(checked_end, 3)}
    for rows in (padded, energy_rows, windows):
        for row in rows:
            left = max(0.0, _number(row.get("start", row.get("source_start"))))
            right = min(duration, _number(row.get("end", row.get("source_end")), left))
            if right > left:
                points.update((round(left, 3), round(right, 3)))
    # Word boundaries make ASR/VAD conflicts local instead of spreading them
    # across a whole connected ASR component.
    for word in words:
        if word["e"] > 0 and word["s"] < duration:
            points.update((round(max(0.0, word["s"]), 3), round(min(duration, word["e"]), 3)))
    ordered = sorted(point for point in points if 0.0 <= point <= duration)
    intervals = []
    conflicts = []
    for left, right in zip(ordered, ordered[1:]):
        if right - left <= 0.001:
            continue
        bounds = (left, right)
        checked = left >= source_start - 0.001 and right <= source_start + checked_end + 0.02
        vad_hits = padded_index.hits(bounds)
        asr_hits = word_index.hits(bounds)
        asr_window_hits = window_index.hits(bounds)
        energy_hits = energy_index.hits(bounds)
        if not checked:
            state = speech_activity.NOT_CHECKED
            reason = "source_audio_not_processed"
            conflict_rows = []
            asr_status = "not_checked"
        elif vad_hits and not asr_hits and asr_window_hits:
            state = speech_activity.SPEECH_ACTIVE
            reason = "neural_vad_positive_asr_negative_or_unverified"
            conflict_rows = [{"type": "vad_positive_asr_negative", "start": left, "end": right,
                              "asr_window_ids": [row["window_id"] for row in asr_window_hits]}]
            asr_status = "negative_or_unverified"
        elif asr_hits and not vad_hits:
            state = speech_activity.SPEECH_ACTIVE
            reason = "asr_positive_neural_vad_negative"
            conflict_rows = [{"type": "asr_positive_vad_negative", "start": left, "end": right,
                              "word_ids": [str(row.get("word_id") or "") for row in asr_hits]}]
            asr_status = "positive"
        elif vad_hits or asr_hits:
            state = speech_activity.SPEECH_ACTIVE
            reason = "neural_vad_positive_and_asr_positive" if vad_hits and asr_hits else (
                "neural_vad_positive" if vad_hits else "asr_positive")
            conflict_rows = []
            asr_status = "positive" if asr_hits else "not_observed"
        elif energy_hits:
            state = speech_activity.NON_SPEECH_AUDIO
            reason = "neural_vad_negative_energy_positive"
            conflict_rows = []
            asr_status = "negative_or_unverified" if asr_window_hits else "not_observed"
        else:
            state = speech_activity.SILENCE
            reason = "neural_vad_negative_energy_negative"
            conflict_rows = []
            asr_status = "negative_or_unverified" if asr_window_hits else "not_observed"
        conflicts.extend(conflict_rows)
        intervals.append({
            "start": round(left, 3), "end": round(right, 3), "state": state, "reason": reason,
            "neural_vad_evidence": {"status": "positive" if vad_hits else "negative" if checked else "not_checked",
                                     "intervals": [{"start": row["start"], "end": row["end"]} for row in vad_hits]},
            "asr_evidence": {"status": asr_status,
                             "word_count": len(asr_hits),
                             "word_ids": [str(row.get("word_id") or "") for row in asr_hits],
                             "window_ids": [row["window_id"] for row in asr_window_hits]},
            "energy_evidence": {"status": "positive" if energy_hits else "negative" if checked else "not_checked",
                                 "windows": energy_hits},
            "conflicts": conflict_rows,
            "boundary_confidence": _boundary_confidence(state, vad_hits, asr_hits, conflict_rows),
            "audio_policy": "preserve_original",
        })
    stats = {state: round(sum(row["end"] - row["start"] for row in intervals if row["state"] == state), 3)
             for state in speech_activity.STATES | {speech_activity.NOT_CHECKED}}
    stats["union_speech_duration"] = stats.get(speech_activity.SPEECH_ACTIVE, 0.0)
    stats["union_non_speech_audio_duration"] = stats.get(speech_activity.NON_SPEECH_AUDIO, 0.0)
    stats["silence_duration"] = stats.get(speech_activity.SILENCE, 0.0)
    stats["uncertain_duration"] = stats.get(speech_activity.UNCERTAIN, 0.0)
    stats["unprocessed_duration"] = stats.get(speech_activity.NOT_CHECKED, 0.0)
    stats["interval_count"] = len(intervals)
    stats["conflict_count"] = len(conflicts)
    stats["speech_interval_count"] = sum(row["state"] == speech_activity.SPEECH_ACTIVE for row in intervals)
    stats["non_speech_interval_count"] = sum(row["state"] == speech_activity.NON_SPEECH_AUDIO for row in intervals)
    stats["silence_interval_count"] = sum(row["state"] == speech_activity.SILENCE for row in intervals)
    stats["uncertain_interval_count"] = sum(row["state"] == speech_activity.UNCERTAIN for row in intervals)
    stats["not_checked_interval_count"] = sum(row["state"] == speech_activity.NOT_CHECKED for row in intervals)
    return {
        "version": MAP_VERSION,
        "algorithm_version": ALGORITHM_VERSION,
        "status": "cancelled" if inference.get("status") == "cancelled" else "complete",
        "source": {"sha256": str(source_sha256).lower(), "duration_seconds": round(duration, 3)},
        "audio_track": dict(track or {}),
        "metadata": {
            "source_sha256": str(source_sha256).lower(),
            "audio_track_id": speech_index.audio_track_id(track),
            "canonical_index_key": str(canonical_index_key or ""),
            "model": model,
            "config": config,
            "algorithm_version": ALGORITHM_VERSION,
        },
        "coverage": {"checked_seconds": round(checked_end, 3), "unprocessed_seconds": round(max(0.0, duration - checked_end), 3),
                     "processed_source_start": round(source_start, 3), "processed_source_end": round(source_start + checked_end, 3),
                     "sample_rate": config["sample_rate"], "status": "complete" if checked_end >= duration - 0.02 else "partial"},
        "neural_vad_evidence": {"model": model, "config": config, "raw_intervals": raw_vad, "padded_intervals": padded,
                                 "inference": {key: inference.get(key) for key in ("status", "processing_seconds", "peak_rss_bytes", "checked_seconds", "sample_rate")}},
        "asr_evidence": {"index_key": str(canonical_index_key or ""),
                         "index_version": (canonical_index or {}).get("version"),
                         "windows": windows,
                         "word_count": len(words),
                         "unverified_window_count": sum(row["status"] == "unverified" for row in windows)},
        "energy_evidence": {"method": "rms_auxiliary_only", "intervals": energy_rows,
                             "frame_seconds": config["energy_frame_seconds"], "gap_seconds": config["energy_gap_seconds"]},
        "conflicts": conflicts,
        "boundary_confidence": {"speech_intervals": sum(row["boundary_confidence"]["overall"] == "high" for row in intervals),
                                 "medium": sum(row["boundary_confidence"]["overall"] == "medium" for row in intervals),
                                 "low": sum(row["boundary_confidence"]["overall"] == "low" for row in intervals),
                                 "not_checked": sum(row["boundary_confidence"]["overall"] == "not_checked" for row in intervals)},
        "intervals": intervals,
        "stats": stats,
        "limitations": [
            "VAD-negative means no detected speech under this model/configuration; it is not proof of absolute absence.",
            "ASR-negative or unverified windows are not independently treated as silence.",
            "Silero VAD does not guarantee speech/music or singing/music separation.",
            "Manual listening and artistic acceptance are not part of this artifact.",
        ],
    }
