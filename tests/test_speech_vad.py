"""Stage 6E.2 neural VAD unit and real local inference checks."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from studio import cinematic, speech_activity, speech_index, speech_vad  # noqa: E402


# Keep the mandatory regression self-contained.  This is a short PCM extract
# from the existing production source, not a synthetic speech substitute; the
# 7-GB user source remains an optional production check outside this suite.
MODEL = ROOT / "tests/fixtures/silero_vad.onnx"
SOURCE = ROOT / "tests/fixtures/speech_vad_film_fragment.wav"
fails = []


def check(name, value):
    ok = bool(value)
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        fails.append(name)


def main() -> int:
    check("pinned Silero artifact is present", MODEL.is_file())
    if not MODEL.is_file():
        return 1
    provenance = speech_vad.model_provenance(MODEL)
    check("pinned model SHA-256 and size", provenance["sha256"] == speech_vad.MODEL_SHA256 and
          provenance["size_bytes"] == speech_vad.MODEL_SIZE_BYTES)
    silent = speech_vad.infer_samples(np.zeros(16000 * 2, dtype=np.float32), MODEL)
    check("real inference silence has no speech segments", silent["status"] == "complete" and not silent["segments"])
    tone = speech_vad.infer_samples(np.sin(np.arange(16000 * 2, dtype=np.float32) * 2 * np.pi * 440 / 16000) * 0.1, MODEL)
    check("real inference music-like tone completes", tone["status"] == "complete" and tone["model"]["runtime_version"] == "2.0.1")
    check("real inference on film fragment", SOURCE.is_file())
    if SOURCE.is_file():
        info = cinematic._probe(SOURCE)
        fragment = speech_vad.infer_source(SOURCE, 0, info["duration"], MODEL, source_start=0, source_end=info["duration"])
        check("film fragment inference is real and speech-positive", fragment["status"] == "complete" and bool(fragment["segments"]))
        check("film fragment reports peak RAM", isinstance(fragment.get("peak_rss_bytes"), int) and fragment["peak_rss_bytes"] > 0)
    cancelled = speech_vad.infer_samples(np.zeros(16000, dtype=np.float32), MODEL, cancel=lambda: True)
    check("inference cancellation is explicit", cancelled["status"] == "cancelled")
    try:
        speech_vad.model_provenance(ROOT / "data/models/missing-silero.onnx")
    except speech_vad.SpeechVADModelError:
        model_error = True
    else:
        model_error = False
    check("model load failure is fail-closed", model_error)

    track = {"audio_ordinal": 0, "index": 1, "language": "rus", "title": "DUB (Line)", "codec": "ac3", "channels": 2}
    model = provenance
    config = speech_vad._normalise_config()
    key = speech_vad.cache_key("a" * 64, track, "asr-key", model, config)
    check("cache key changes with track/config provenance", key != speech_vad.cache_key("a" * 64, {**track, "index": 2}, "asr-key", model, config) and
          key != speech_vad.cache_key("a" * 64, track, "asr-key", model, {**config, "threshold": 0.6}))
    canonical = {"version": speech_index.INDEX_VERSION, "hypotheses": [
        {"window_id": "asr:0.000:2.000", "source_start": 0, "source_end": 2, "status": "unverified", "words": []},
        {"window_id": "asr:2.000:4.000", "source_start": 2, "source_end": 4, "status": "speech_detected",
         "words": [{"w": "hello", "s": 2.2, "e": 2.6, "word_id": "w1"}]},
    ], "words": [{"w": "hello", "s": 2.2, "e": 2.6, "word_id": "w1"}]}
    inference = {"status": "complete", "checked_seconds": 4, "source_start": 0, "source_end": 4,
                 "segments": [{"start": 1.0, "end": 2.0}, {"start": 2.8, "end": 3.2}],
                 "energy_intervals": [{"start": 0.0, "end": 0.8, "rms_dbfs": -20}, {"start": 3.3, "end": 3.8, "rms_dbfs": -18}]}
    activity = speech_vad.build_activity_map("a" * 64, track, canonical, 4.0, inference, model, config, "asr-key")
    rows = activity["intervals"]
    check("activity map has non-overlapping source intervals", all(float(row["end"]) <= float(rows[i + 1]["start"]) + 0.001
                                                                    for i, row in enumerate(rows[:-1])))
    check("activity map covers exactly one source duration", abs(sum(row["end"] - row["start"] for row in rows) - 4.0) < 0.01)
    check("unverified ASR window provenance is retained", activity["asr_evidence"]["unverified_window_count"] == 1 and
          activity["asr_evidence"]["windows"][0]["local_provenance"]["window_id"] == "asr:0.000:2.000")
    check("VAD-positive ASR-negative conflict is retained", any(x.get("type") == "vad_positive_asr_negative" for x in activity["conflicts"]))
    check("ASR-positive VAD-negative conflict is retained", any(x.get("type") == "asr_positive_vad_negative" for x in activity["conflicts"]))
    check("all map states are explicit", {row["state"] for row in rows}.issubset(speech_activity.STATES))
    print(f"{len(fails)} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
