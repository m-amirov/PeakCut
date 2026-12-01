"""Fail-closed speech activity evidence for experimental cinematic planning.

Energy activity is useful for finding audio boundaries, but it does not say
what made the signal active.  This module keeps that distinction explicit:
positive speech evidence wins, explicit non-speech evidence is separate, and
an active interval without either kind of evidence stays uncertain.
"""
from __future__ import annotations

from collections.abc import Iterable


SPEECH_ACTIVE = "speech_active"
NON_SPEECH_AUDIO = "non_speech_audio"
SILENCE = "silence"
UNCERTAIN = "uncertain"
NOT_CHECKED = "not_checked"
STATES = {SPEECH_ACTIVE, NON_SPEECH_AUDIO, SILENCE, UNCERTAIN, NOT_CHECKED}


def _bounds(row: dict, start_key: str = "start", end_key: str = "end") -> tuple[float, float] | None:
    if not isinstance(row, dict):
        return None
    try:
        start = float(row.get(start_key, 0) or 0)
        end = float(row.get(end_key, start) or start)
    except (TypeError, ValueError):
        return None
    return (start, end) if end > start else None


def _overlap(left: tuple[float, float], right: tuple[float, float]) -> float:
    return min(left[1], right[1]) - max(left[0], right[0])


def _normalise_ranges(rows: Iterable[dict] | None) -> list[dict]:
    result = []
    for row in rows or []:
        bounds = _bounds(row)
        if not bounds:
            continue
        result.append({"start": round(bounds[0], 3), "end": round(bounds[1], 3),
                       **({"rms_dbfs": row.get("rms_dbfs")} if "rms_dbfs" in row else {})})
    return sorted(result, key=lambda row: (row["start"], row["end"]))


def _word_bounds(row: dict) -> tuple[float, float] | None:
    if not isinstance(row, dict):
        return None
    try:
        start = float(row.get("s", row.get("start", 0)) or 0)
        end = float(row.get("e", row.get("end", start)) or start)
    except (TypeError, ValueError):
        return None
    return (start, end) if end > start else None


def _evidence_for(bounds: tuple[float, float], rows: list[dict], word_mode: bool = False) -> list[dict]:
    evidence = []
    for row in rows:
        row_bounds = _word_bounds(row) if word_mode else _bounds(row)
        if row_bounds and _overlap(bounds, row_bounds) > 0.001:
            evidence.append(row)
    return evidence


def classify_interval(start: float, end: float, *, energy_windows: Iterable[dict] | None = None,
                      speech_windows: Iterable[dict] | None = None,
                      non_speech_windows: Iterable[dict] | None = None,
                      asr_words: Iterable[dict] | None = None) -> dict:
    """Classify one source interval without treating ASR absence as silence.

    ``speech_windows`` and ``non_speech_windows`` are reserved for a real
    speech-specific detector and an explicit non-speech detector respectively.
    ASR word overlap is positive speech evidence, while an active interval with
    no such evidence remains ``uncertain``.
    """
    bounds = (float(start), float(end))
    if bounds[1] <= bounds[0]:
        return {"state": SILENCE, "reason": "empty_interval", "audio_policy": "preserve_original"}
    energy = _normalise_ranges(energy_windows)
    speech = _normalise_ranges(speech_windows)
    non_speech = _normalise_ranges(non_speech_windows)
    words = [row for row in (asr_words or []) if _word_bounds(row)]
    energy_hits = _evidence_for(bounds, energy)
    speech_hits = _evidence_for(bounds, speech)
    asr_hits = _evidence_for(bounds, words, word_mode=True)
    non_speech_hits = _evidence_for(bounds, non_speech)
    if speech_hits or asr_hits:
        state = SPEECH_ACTIVE
        reason = "speech_specific_vad" if speech_hits else "asr_word_overlap"
    elif non_speech_hits:
        state = NON_SPEECH_AUDIO
        reason = "explicit_non_speech_detector"
    elif not energy_hits:
        state = SILENCE
        reason = "no_energy_activity"
    else:
        state = UNCERTAIN
        reason = "energy_activity_without_speech_or_non_speech_proof"
    return {"state": state, "reason": reason,
            "audio_policy": "preserve_original", "energy_windows": energy_hits,
            "speech_windows": speech_hits, "non_speech_windows": non_speech_hits,
            "asr_word_count": len(asr_hits)}


def classify_interval_states(start: float, end: float, *, energy_windows: Iterable[dict] | None = None,
                             speech_windows: Iterable[dict] | None = None,
                             non_speech_windows: Iterable[dict] | None = None,
                             asr_words: Iterable[dict] | None = None) -> list[dict]:
    """Return non-overlapping states split at all supplied evidence bounds."""
    start, end = float(start), float(end)
    if end <= start:
        return []
    energy = _normalise_ranges(energy_windows)
    speech = _normalise_ranges(speech_windows)
    non_speech = _normalise_ranges(non_speech_windows)
    words = [row for row in (asr_words or []) if _word_bounds(row)]
    points = {start, end}
    for rows, word_mode in ((energy, False), (speech, False), (non_speech, False), (words, True)):
        for row in rows:
            bounds = _word_bounds(row) if word_mode else _bounds(row)
            if bounds and bounds[1] > start and bounds[0] < end:
                points.add(max(start, bounds[0]))
                points.add(min(end, bounds[1]))
    ordered = sorted(points)
    states = []
    for left, right in zip(ordered, ordered[1:]):
        if right - left <= 0.001:
            continue
        evidence = classify_interval(left, right, energy_windows=energy, speech_windows=speech,
                                     non_speech_windows=non_speech, asr_words=words)
        row = {"start": round(left, 3), "end": round(right, 3), **evidence}
        if states and states[-1]["state"] == row["state"] and states[-1]["reason"] == row["reason"]:
            states[-1]["end"] = row["end"]
        else:
            states.append(row)
    return states


def safe_visual_intervals(states: Iterable[dict], minimum_seconds: float = 0.65) -> list[tuple[float, float]]:
    """Return only proven non-speech/silent ranges; uncertain stays excluded."""
    safe = []
    for row in states or []:
        if row.get("state") not in {SILENCE, NON_SPEECH_AUDIO}:
            continue
        try:
            start, end = float(row["start"]), float(row["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if end - start >= float(minimum_seconds):
            safe.append((start, end))
    return safe
