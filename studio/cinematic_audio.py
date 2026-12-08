"""Shared, local-only audio primitives for the Cinematic renderer.

The renderer, stem reports and preservation checks must decode audio in the
same way.  Keeping these operations here removes a second copy of the
FFmpeg/NumPy diagnostics from the job module while preserving the existing
``cinematic._audio_*`` compatibility names at the call site.
"""
from __future__ import annotations

import math
import os
import re
import subprocess
from pathlib import Path

import numpy as np


_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
SAMPLE_RATE = 8000


def samples(path: Path, start: float = 0.0, duration: float | None = None,
            audio_ordinal: int | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(0.0, start):.3f}", "-i", str(path)]
    if duration is not None:
        cmd += ["-t", f"{max(0.0, duration):.3f}"]
    if audio_ordinal is not None:
        cmd += ["-map", f"0:a:{int(audio_ordinal)}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
    raw, err = proc.communicate(timeout=180)
    if proc.returncode:
        raise RuntimeError(f"Audio verification failed: {err.decode('utf-8', 'replace')[-800:]}")
    return np.frombuffer(raw, dtype=np.float32)


def speed_adjusted_samples(path: Path, start: float, duration: float, speed: float,
                           audio_ordinal: int | None = None) -> np.ndarray:
    """Decode one source interval after the same pitch-preserving speed step as the render."""
    speed = float(speed or 1.0)
    if speed <= 0:
        raise ValueError("speed must be positive")
    if abs(speed - 1.0) < 1e-6:
        return samples(path, start, duration, audio_ordinal=audio_ordinal)
    # Keep the duration before ``-i``: FFmpeg otherwise treats ``-t`` as an
    # output cap and hides the atempo-compressed length by truncating/padding
    # the filtered stream back to the unscaled source duration.
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(0.0, start):.3f}",
           "-t", f"{max(0.0, duration):.3f}", "-i", str(path)]
    if audio_ordinal is not None:
        cmd += ["-map", f"0:a:{int(audio_ordinal)}"]
    cmd += ["-vn", "-af", f"atempo={speed:.6f}", "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-f", "f32le", "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
    raw, err = proc.communicate(timeout=180)
    if proc.returncode:
        raise RuntimeError(f"Speed-adjusted audio verification failed: {err.decode('utf-8', 'replace')[-800:]}")
    return np.frombuffer(raw, dtype=np.float32)


def stereo_samples(path: Path, start: float = 0.0, duration: float | None = None) -> np.ndarray:
    """Decode the signal without mono downmix cancellation."""
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(0.0, start):.3f}", "-i", str(path)]
    if duration is not None:
        cmd += ["-t", f"{max(0.0, duration):.3f}"]
    cmd += ["-vn", "-ac", "2", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
    raw, err = proc.communicate(timeout=180)
    if proc.returncode:
        raise RuntimeError(f"Stereo audio verification failed: {err.decode('utf-8', 'replace')[-800:]}")
    values = np.frombuffer(raw, dtype=np.float32)
    return values[:len(values) - (len(values) % 2)].reshape(-1, 2)


def energy_vad_windows(samples_value: np.ndarray, sample_rate: int = SAMPLE_RATE,
                       origin: float = 0.0, frame_seconds: float = 0.02) -> list[dict]:
    """Find bounded active runs; this is a boundary detector, not ASR."""
    if samples_value is None or len(samples_value) < int(sample_rate * frame_seconds):
        return []
    frame = max(80, int(round(sample_rate * frame_seconds)))
    count = len(samples_value) // frame
    rms = np.sqrt(np.mean(samples_value[:count * frame].reshape(count, frame) ** 2, axis=1) + 1e-12)
    floor = float(np.percentile(rms, 20))
    threshold = max(10 ** (-48 / 20), floor * 2.0)
    active = rms >= threshold
    gap_frames = max(1, int(round(0.12 / frame_seconds)))
    run = 0
    for index, value in enumerate(active):
        if value:
            run = 0
            continue
        run += 1
        if run <= gap_frames:
            active[index] = True
    windows = []
    start = None
    for index, value in enumerate(np.r_[active, False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            end = index
            if end - start >= max(4, int(round(0.08 / frame_seconds))):
                windows.append({"start": round(origin + start * frame_seconds, 3),
                                "end": round(origin + min(len(samples_value) / sample_rate, end * frame_seconds), 3),
                                "rms_dbfs": round(20 * math.log10(max(float(np.sqrt(np.mean(rms[start:end] ** 2))), 1e-6)), 3)})
            start = None
    return windows


def metrics(path: Path) -> dict:
    """Measure a component without treating RMS as intelligibility."""
    if not path or not path.is_file():
        return {"status": "NOT_AVAILABLE"}
    try:
        decoded = samples(path)
        rms = float(np.sqrt(np.mean(decoded * decoded) + 1e-12)) if len(decoded) else 0.0
        dbfs = round(20 * math.log10(max(rms, 1e-6)), 3)
    except Exception as exc:  # noqa: BLE001
        return {"status": "NOT_AVAILABLE", "error": str(exc)[:180]}
    return {"status": "MEASURED", "duration": round(len(decoded) / SAMPLE_RATE, 3), "rms_dbfs": dbfs,
            "note": "RMS and loudness are component diagnostics; they do not prove speech intelligibility."}


def true_peak_metrics(path: Path) -> dict:
    """Measure decoded true peak with FFmpeg's ebur128 filter."""
    if not path or not path.is_file():
        return {"status": "NOT_AVAILABLE"}
    try:
        proc = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
                               "-af", "ebur128=peak=true", "-f", "null", "-"],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              encoding="utf-8", errors="replace", timeout=180, creationflags=_NO_WINDOW)
        if proc.returncode:
            return {"status": "NOT_AVAILABLE", "error": proc.stderr[-180:]}
        match = re.search(r"True peak:\s*Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", proc.stderr)
        if not match:
            return {"status": "NOT_AVAILABLE", "error": "FFmpeg did not report true peak"}
        peak_proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af",
             "astats=metadata=1:reset=0,ametadata=print:key=lavfi.astats.Overall.Peak_level",
             "-f", "null", "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", timeout=180, creationflags=_NO_WINDOW)
        sample_matches = re.findall(r"lavfi\.astats\.Overall\.Peak_level=(-?\d+(?:\.\d+)?)", peak_proc.stderr)
        sample_peak = round(float(sample_matches[-1]), 3) if sample_matches else None
        result = {"status": "MEASURED", "dbtp": round(float(match.group(1)), 3),
                  "unit": "dBTP", "method": "ffmpeg ebur128 peak=true"}
        result["sample_peak_dbfs"] = sample_peak
        result["sample_clipping"] = bool(sample_peak is not None and sample_peak >= 0.0)
        result["sample_peak_method"] = "ffmpeg astats Overall.Peak_level"
        if peak_proc.returncode:
            result["sample_peak_status"] = "NOT_AVAILABLE"
        return result
    except Exception as exc:  # noqa: BLE001
        return {"status": "NOT_AVAILABLE", "error": str(exc)[:180]}


def loudness_metrics(path: Path) -> dict:
    """Measure integrated and short-term loudness on the decoded final mix."""
    if not path or not path.is_file():
        return {"status": "NOT_AVAILABLE"}
    try:
        proc = subprocess.run(["ffmpeg", "-v", "verbose", "-i", str(path),
                               "-af", "ebur128=peak=true:framelog=verbose", "-f", "null", "-"],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              encoding="utf-8", errors="replace", timeout=180, creationflags=_NO_WINDOW)
        if proc.returncode:
            return {"status": "NOT_AVAILABLE", "error": proc.stderr[-180:]}
        text = proc.stderr
        integrated = re.search(r"^\s*I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", text, re.MULTILINE)
        lra = re.search(r"^\s*LRA:\s*(-?\d+(?:\.\d+)?)\s*LU", text, re.MULTILINE)
        short_terms = [float(value) for value in re.findall(r"\bS:\s*(-?\d+(?:\.\d+)?)", text)
                       if float(value) > -99.0]
        if not integrated:
            return {"status": "NOT_AVAILABLE", "error": "FFmpeg did not report integrated loudness"}
        result = {"status": "MEASURED", "integrated_lufs": round(float(integrated.group(1)), 3),
                  "target_integrated_lufs": [-16, -14], "method": "ffmpeg ebur128"}
        if lra:
            result["loudness_range_lu"] = round(float(lra.group(1)), 3)
        result["short_term_lufs"] = ({"min": round(min(short_terms), 3), "max": round(max(short_terms), 3),
                                       "median": round(float(np.median(short_terms)), 3), "samples": len(short_terms)}
                                      if short_terms else
                                      {"status": "NOT_AVAILABLE", "reason": "FFmpeg emitted no short-term frames"})
        return result
    except Exception as exc:  # noqa: BLE001
        return {"status": "NOT_AVAILABLE", "error": str(exc)[:180]}


def window_metrics(path: Path, windows: list[dict]) -> dict:
    try:
        decoded = samples(path)
        if not len(decoded):
            return {"status": "NOT_AVAILABLE"}
        mask = np.zeros(len(decoded), dtype=bool)
        for window in windows or []:
            start = max(0, int(float(window.get("start") or 0) * SAMPLE_RATE))
            end = min(len(decoded), int(float(window.get("end") or 0) * SAMPLE_RATE))
            if end > start:
                mask[start:end] = True
        def dbfs(values):
            return (round(20 * math.log10(max(float(np.sqrt(np.mean(values * values) + 1e-12)), 1e-6)), 3)
                    if len(values) else None)
        return {"status": "MEASURED", "speech_window_rms_dbfs": dbfs(decoded[mask]),
                "pause_rms_dbfs": dbfs(decoded[~mask]), "windows": len(windows or [])}
    except Exception as exc:  # noqa: BLE001
        return {"status": "NOT_AVAILABLE", "error": str(exc)[:180]}


def signal_correlation(source_samples: np.ndarray, processed_samples: np.ndarray) -> float:
    count = min(len(source_samples), len(processed_samples))
    if count < 2:
        return 0.0
    x = source_samples[:count].astype(np.float64)
    y = processed_samples[:count].astype(np.float64)
    x -= float(np.mean(x))
    y -= float(np.mean(y))
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.dot(x, y) / denom) if denom > 1e-9 else 0.0


def bounded_signal_alignment(source_samples: np.ndarray, processed_samples: np.ndarray,
                             sample_rate: int = SAMPLE_RATE, max_shift_seconds: float = 0.12,
                             sync_tolerance_seconds: float = 0.02) -> dict:
    """Find a bounded offset without converting A/V sync errors to PASS."""
    source_samples = np.asarray(source_samples, dtype=np.float32)
    processed_samples = np.asarray(processed_samples, dtype=np.float32)
    direct = signal_correlation(source_samples, processed_samples)
    maximum = min(int(round(max_shift_seconds * sample_rate)), max(len(source_samples), len(processed_samples)))
    best = {"correlation": direct, "lag_samples": 0, "overlap_samples": min(len(source_samples), len(processed_samples))}
    for lag in range(-maximum, maximum + 1):
        source_start, processed_start = (0, lag) if lag >= 0 else (-lag, 0)
        overlap = min(len(source_samples) - source_start, len(processed_samples) - processed_start)
        if overlap < max(160, int(round(sample_rate * 0.08))):
            continue
        correlation = signal_correlation(source_samples[source_start:source_start + overlap],
                                         processed_samples[processed_start:processed_start + overlap])
        if correlation > best["correlation"]:
            best = {"correlation": correlation, "lag_samples": lag, "overlap_samples": overlap}
    denominator = max(len(source_samples), len(processed_samples), 1)
    lag = int(best["lag_samples"])
    return {"direct_correlation": round(direct, 4), "aligned_correlation": round(float(best["correlation"]), 4),
            "alignment_lag_samples": lag, "alignment_lag_ms": round(1000.0 * lag / sample_rate, 3),
            "alignment_applied": lag != 0, "overlap_samples": int(best["overlap_samples"]),
            "overlap_fraction": round(float(best["overlap_samples"]) / denominator, 4),
            "sync_status": "PASS" if abs(lag) <= int(round(sync_tolerance_seconds * sample_rate)) else "FAIL",
            "sync_tolerance_ms": round(sync_tolerance_seconds * 1000.0, 3),
            "max_search_ms": round(max_shift_seconds * 1000.0, 3)}
