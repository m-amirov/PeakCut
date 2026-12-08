"""Stage 6F source-audio preservation regressions.

These are mechanical signal tests only.  They do not assert intelligibility or
human listening acceptance.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("PEAKCUT_DATA", tempfile.mkdtemp(prefix="peakcut-stage6f-audio-test-"))
os.environ.setdefault("DATABASE_URL", "")
sys.path.insert(0, str(ROOT))

from studio import cinematic  # noqa: E402


fails = []


def check(label, condition, detail=""):
    if condition:
        print("PASS", label, detail)
    else:
        print("FAIL", label, detail)
        fails.append(label)


def plan_for(duration=1.0):
    return {"segments": [{"source_id": "audio-shot", "source_in": 0.0, "source_out": duration,
                          "timeline_in": 0.0, "timeline_out": duration}],
            "retained_dialogue_timeline": {"source_audio_policy": "full_selected_segment"}}


def speed_plan_for(source_duration=1.2, speed=1.2):
    return {"segments": [{"source_id": "audio-shot", "source_in": 0.0, "source_out": source_duration,
                          "timeline_in": 0.0, "timeline_out": source_duration / speed,
                          "playback_speed": speed}],
            "retained_dialogue_timeline": {"source_audio_policy": "full_selected_segment"}}


def write_signal(path, rate=48000, duration=1.0, phase=0.0, invert=False):
    t = np.arange(int(rate * duration), dtype=np.float64) / rate
    signal = (0.32 * np.sin(2 * np.pi * 311 * t + phase) +
              0.17 * np.sin(2 * np.pi * 733 * t) +
              0.08 * np.sin(2 * np.pi * 1271 * t))
    if invert:
        signal = -signal
    sf.write(path, signal.astype(np.float32), rate, subtype="PCM_16")


with tempfile.TemporaryDirectory(prefix="stage6f-audio-contract-") as tmp:
    root = Path(tmp)
    source = root / "source.wav"
    normalized = root / "normalized.wav"
    shifted = root / "shifted.wav"
    large_shifted = root / "large-shifted.wav"
    truncated = root / "truncated.wav"
    write_signal(source)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(source), "-af", "volume=-8dB", str(normalized)], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono:d=0.01",
                    "-i", str(source), "-filter_complex", "[0:a][1:a]concat=n=2:v=0:a=1[a]", "-map", "[a]", str(shifted)], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono:d=0.035",
                    "-i", str(source), "-filter_complex", "[0:a][1:a]concat=n=2:v=0:a=1[a]", "-map", "[a]", str(large_shifted)], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(source), "-t", "0.5", str(truncated)], check=True)
    correct = cinematic._verify_source_audio_preservation(source, normalized, plan_for(), {}, 0)
    accelerated = root / "accelerated.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(source), "-af", "atempo=1.2", str(accelerated)], check=True)
    accelerated_result = cinematic._verify_source_audio_preservation(
        source, accelerated, speed_plan_for(), {}, 0)
    small_shift = cinematic._verify_source_audio_preservation(source, shifted, plan_for(), {}, 0)
    large_shift = cinematic._verify_source_audio_preservation(source, large_shifted, plan_for(), {}, 0)
    cut = cinematic._verify_source_audio_preservation(source, truncated, plan_for(), {}, 0)
    missing = cinematic._verify_source_audio_preservation(source, root / "missing.wav", plan_for(), {}, 0)
    check("normalized selected source audio passes", correct["status"] == "PASS")
    check("pitch-preserving accelerated source audio passes", accelerated_result["status"] == "PASS" and
          accelerated_result["segments"][0]["source_time_scaled_for_comparison"] and
          accelerated_result["segments"][0]["playback_speed"] == 1.2)
    check("bounded temporal alignment is reported", small_shift["status"] == "PASS" and
          small_shift["segments"][0]["alignment_applied"] and
          abs(small_shift["segments"][0]["alignment_lag_ms"]) >= 8)
    check("large temporal shift remains a failure", large_shift["status"] == "FAIL" and
          large_shift["segments"][0]["sync_status"] == "FAIL" and
          abs(large_shift["segments"][0]["alignment_lag_ms"]) > 20)
    check("truncated selected audio fails overlap gate", cut["status"] == "FAIL" and
          cut["segments"][0]["overlap_fraction"] < 0.9)
    check("missing selected audio is not a false PASS", missing["status"] == "NOT_AVAILABLE")

    wrong_track = root / "wrong-track.mka"
    other = root / "other.wav"
    write_signal(other, invert=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(source), "-i", str(other),
                    "-map", "0:a", "-map", "1:a", "-c:a", "pcm_s16le", str(wrong_track)], check=True)
    wrong = cinematic._verify_source_audio_preservation(wrong_track, normalized, plan_for(), {}, 1)
    check("wrong source audio track fails preservation", wrong["status"] == "FAIL" and
          wrong["audio_ordinal"] == 1 and wrong["segments"][0]["normalized_correlation"] < 0.02)

if not fails:
    print("ALL PASSED")
sys.exit(1 if fails else 0)
