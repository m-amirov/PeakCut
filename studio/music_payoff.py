"""Local soundtrack dramaturgy and observed onset cues; not a beat grid.

No timeline edits, new audio assets, track substitution or paid inference.
The existing dialogue ducking and final normalization remain authoritative.
"""
from __future__ import annotations

import math

import numpy as np

VERSION = "cinematic-payoff-v1.3"
LEGACY = "legacy"
FPS = 30
PEAK_ROLES = {"climax", "payoff", "resolution"}


def number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError, OverflowError):
        return None


def enabled(plan, options):
    return (options.get("sound_design_policy") == VERSION
            and options.get("product_profile") == "cinematic-story-v3"
            and options.get("edit_mode") == "cinematic_story"
            and options.get("duration_mode") == "adaptive"
            and plan.get("product_profile") == "cinematic-story-v3"
            and not plan.get("active_speaker_vertical_required")
            and options.get("audio_mode") != "original_audio")


def onsets(samples, sample_rate):
    """Conservative 10 ms energy-attack detector, not BPM or beat phase.

    Return only attacks with a substantial rise over the preceding 40 ms.
    Steady signals, silence and uncertain/weak attacks produce no cue.
    """
    sr = number(sample_rate)
    if sr is None or sr < 1000 or sr > 192000:
        return []
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or x.size > int(sr * 65) or not np.isfinite(x).all():
        return []
    hop = max(1, round(sr * .01))
    count = len(x) // hop
    if count < 10:
        return []
    rms = np.sqrt(np.mean(x[:count * hop].reshape(count, hop) ** 2, axis=1))
    floor = max(.008, float(np.percentile(rms, 90)) * .12)
    candidates = []
    for i in range(4, count - 2):
        prev = float(np.median(rms[i-4:i]))
        current = float(rms[i])
        rise = current - prev
        if current < floor or rise < max(floor * .5, prev * .75):
            continue
        # First attack bin, with sustained energy in at least one next bin.
        if max(rms[i+1:i+3]) < current * .35:
            continue
        at = i * hop / sr
        if candidates and at - candidates[-1]["time"] < .16:
            continue
        candidates.append({"time": round(at, 6), "rise": round(rise, 6)})
    return candidates


def _span(row, left, right):
    if not isinstance(row, dict):
        return None
    a, b = number(row.get(left)), number(row.get(right))
    return (a, b) if a is not None and b is not None and 0 <= a < b else None


def _eligible(plan, segment, total):
    span = _span(segment, "timeline_in", "timeline_out")
    source = _span(segment, "source_in", "source_out")
    if not span or not source or span[0] < total * .5 or span[1] > total + .04 or span[1] - span[0] < .65:
        return False
    if segment.get("visual_role") not in PEAK_ROLES or segment.get("visual_subject_role") != "action_or_object":
        return False
    evidence = segment.get("visual_subject_evidence")
    transition = segment.get("transition")
    if (not isinstance(evidence, dict) or evidence.get("dialogue_active") is not False
            or segment.get("required_dialogue_unit_ids") or not isinstance(transition, dict)
            or number(transition.get("duration")) != 0):
        return False
    units = plan.get("semantic_dialogue_units")
    if not isinstance(units, list):
        return False
    for row in units:
        unit = _span(row, "start", "end")
        if not unit or (unit[0] < source[1] and unit[1] > source[0]):
            return False
    dialogue = plan.get("retained_dialogue_timeline")
    if not isinstance(dialogue, dict):
        return False
    for key in ("immutable_speech_intervals", "audio_windows", "windows"):
        rows = dialogue.get(key) or []
        if not isinstance(rows, list):
            return False
        for row in rows:
            unit = _span(row, "source_s", "source_e")
            if not unit or (unit[0] < source[1] and unit[1] > source[0]):
                return False
    ducking = dialogue.get("ducking") or {}
    if not isinstance(ducking, dict):
        return False
    for row in ducking.get("windows") or []:
        unit = _span(row, "start", "end")
        if not unit or (unit[0] < span[1] and unit[1] > span[0]):
            return False
    return True


def _delay(plan, options, total):
    raw = (plan.get("retained_dialogue_timeline") or {}).get("music_start_after_intro")
    delay = number(raw) if options.get("audio_mode") == "dialogue_intro_music" else 0.0
    return round(max(0.0, min(total, delay or 0.0)) * 1000) / 1000


def frame_bounds(plan, counts):
    """Use actual integer render counts, not rounded saved timeline times."""
    segments = plan.get("segments") or []
    total = number(plan.get("total_duration"))
    if not isinstance(counts, list) or not segments or len(counts) != len(segments) or total is None:
        return {}
    result, start = {}, 0
    for i, (seg, count) in enumerate(zip(segments, counts)):
        span = _span(seg, "timeline_in", "timeline_out")
        transition = seg.get("transition") if isinstance(seg, dict) else None
        if (not span or not isinstance(count, int) or count < 1 or not isinstance(transition, dict)
                or number(transition.get("duration")) != 0):
            return {}
        end = start + count
        if max(abs(start/FPS-span[0]), abs(end/FPS-span[1])) > 1/FPS + .002:
            return {}
        result[i] = (start, end)
        start = end
    return result if abs(start/FPS-total) <= 1/FPS + .002 else {}


def phase_options(options, segment):
    """Keep the user intensity as a ceiling; reserve full force for payoff."""
    if options.get("sound_design_policy") != VERSION:
        return options
    level = number(options.get("effects_intensity_percent"))
    if level is None:
        return options
    weight = {"hook": .90, "build": .75, "escalation": .85,
              "climax": 1.0, "payoff": 1.0, "resolution": .85}.get(segment.get("visual_role"), .85)
    return {**options, "effects_intensity_percent": round(max(0, min(100, level))*weight)}


def build(plan, options, samples, sample_rate, *, bounds=None):
    report = {"version": VERSION, "status": "NOT_APPLICABLE", "gain_points": [], "cue": None,
              "sync_evidence": "NOT_PROVEN", "human_acceptance": "NOT_RUN",
              "source_intervals_changed": False, "new_audio_assets": False}
    total = number(plan.get("total_duration"))
    offset = number(plan.get("music_offset"))
    if not enabled(plan, options) or total is None or not 30 - .04 <= total <= 60 + .04 or offset is None or offset < 0:
        return report
    delay = _delay(plan, options, total)
    report.update(status="NO_ELIGIBLE_SEMANTIC_PEAK", music_offset=offset, music_delay=delay)
    segments = plan.get("segments") or []
    peaks = [(i, s, _span(s, "timeline_in", "timeline_out")) for i, s in enumerate(segments)
             if isinstance(s, dict) and s.get("visual_role") in PEAK_ROLES]
    peaks = [(i, s, span) for i, s, span in peaks if span and total * .45 <= span[0] < span[1] <= total + .04]
    if not peaks:
        return report
    if samples is None:
        report["status"] = "MUSIC_PCM_NOT_AVAILABLE"
        return report
    sr = number(sample_rate)
    if sr is None or sr <= 0 or len(samples) / sr < total - delay - .05:
        report["status"] = "MUSIC_PCM_INCOMPLETE"
        return report
    if not np.isfinite(np.asarray(samples)).all():
        report["status"] = "MUSIC_PCM_INVALID"
        return report
    # Prefer the actual payoff, then climax, then resolution; preserve user gain
    # as a ceiling. No separate gain boost or synthesized stinger over speech.
    priority = {"payoff": 3, "climax": 2, "resolution": 1}
    _, peak, span = max(peaks, key=lambda row: (priority[row[1]["visual_role"]], -row[2][0]))
    peak_time = span[0]
    if peak_time - delay < 2 or total - delay < 4:
        return report
    profile = (plan.get("editing_profile") or {}).get("name")
    depth = 1.2 if profile in {"emotional", "neutral"} else 2.0
    # The envelope only attenuates relative to manual gain. Smooth build into
    # the semantic peak. Existing fades, ducking and mix normalization follow.
    rise_start = max(delay + .5, peak_time - min(3.0, (peak_time-delay)*.4))
    points = [[0.0, -depth], [round(rise_start, 6), -depth], [round(peak_time, 6), 0.0], [round(total, 6), 0.0]]
    report.update(status="PLANNED_MUSIC_ENVELOPE", gain_points=points, peak_time=round(peak_time, 6),
                  peak_role=peak["visual_role"], gain_ceiling_db=0.0)
    if not options.get("beat_sync") or not options.get("effect_music_accents"):
        return report
    if not bounds:
        report["sync_evidence"] = "RENDER_FRAME_CLOCK_NOT_PROVEN"
        return report
    attacks = onsets(samples, sr)
    choices = []
    for index, seg in enumerate(segments):
        if not isinstance(seg, dict) or not _eligible(plan, seg, total):
            continue
        actual_bounds = bounds.get(index)
        if not actual_bounds:
            continue
        start_frame, end_frame = actual_bounds
        start, end = start_frame/FPS, end_frame/FPS
        # Permit one in-shot visual accent close to the existing cut, rather
        # than retiming dialogue or labeling an unphased BPM grid as a beat.
        for attack in attacks:
            at = attack["time"] + delay
            if at < max(delay, start) or at > min(start + .30, end - .30):
                continue
            frame = max(start_frame, round(at * FPS))
            actual = frame / FPS
            if actual >= end - .27 or abs(actual - at) > 1 / FPS:
                continue
            choices.append((priority[seg["visual_role"]], -abs(at - start), attack["rise"], -index,
                            {"segment_index": index, "timeline_frame": frame,
                             "timeline_time": round(actual, 6), "local_frame": frame - start_frame,
                             "local_time": round(actual - start, 6),
                             "source_track_time": round(offset + attack["time"], 6),
                             "source_onset_timeline": round(at, 6), "cut_error_ms": round((at - start)*1000, 3),
                             "effect_error_ms": round((actual-at)*1000, 3)}))
    if choices:
        report["cue"] = max(choices, key=lambda row: row[:4])[-1]
        report["sync_evidence"] = "SOURCE_ENERGY_ATTACK_MEASURED_NOT_BEAT"
    return report


def volume_filter(report):
    points = report.get("gain_points") or [] if isinstance(report, dict) else []
    if len(points) < 2:
        return ""
    clean = []
    for row in points:
        if not isinstance(row, (tuple, list)) or len(row) != 2:
            return ""
        t, db = map(number, row)
        if t is None or db is None or t < 0 or not -3 <= db <= 0 or (clean and t <= clean[-1][0]):
            return ""
        clean.append((t, 10 ** (db/20)))
    expr = f"{clean[-1][1]:.8f}"
    for (a, ga), (b, gb) in reversed(list(zip(clean, clean[1:]))):
        expr = f"if(lt(t,{b:.6f}),{ga:.8f}+({gb-ga:.8f})*clip((t-{a:.6f})/{b-a:.6f},0,1),{expr})"
    return f"volume='{expr}':eval=frame"


def accent_filter(report, profile, options, segment, index):
    """Frame-indexed light lift, only with the measured cue and safe exposure."""
    cue = report.get("cue") if isinstance(report, dict) else None
    if (not cue or cue.get("segment_index") != index or not profile or not profile.get("enabled")
            or not options.get("effect_music_accents") or not options.get("effect_transitions")):
        return ""
    features = segment.get("visual_source_features") or {}
    brightness = number(features.get("brightness")) if isinstance(features, dict) and features.get("origin") == "cached_scene_proxy" else None
    level = number(options.get("effects_intensity_percent")) or 0
    frame = cue.get("local_frame")
    if brightness is None or not .12 <= brightness <= .65 or level < 20 or not isinstance(frame, int) or not 0 <= frame <= 10:
        return ""
    strength = .025 * min(level, 100)/100
    return f"eq=brightness='{strength:.5f}*gte(n,{frame})*max(0,1-(n-{frame})/10)':eval=frame"


def verify_stem(report, samples, sample_rate, visual_applied):
    """Verify time of the attack in the decoded music stem, not a human beat."""
    result = {"status": "NO_CUE", "visual_filter_applied": bool(visual_applied)}
    cue = report.get("cue") if isinstance(report, dict) else None
    if not cue:
        return result
    if not visual_applied:
        return {**result, "status": "VISUAL_ACCENT_NOT_APPLIED"}
    target = number(cue.get("timeline_time"))
    if target is None or samples is None:
        return {**result, "status": "STEM_NOT_AVAILABLE"}
    attacks = onsets(samples, sample_rate)
    nearest = min(attacks, key=lambda row: abs(row["time"] - target), default=None)
    if nearest is None:
        return {**result, "status": "STEM_ATTACK_NOT_FOUND"}
    error = nearest["time"] - target
    return {**result, "status": "STEM_ATTACK_WITHIN_ONE_FRAME" if abs(error) <= 1/FPS else "STEM_ATTACK_NOT_ALIGNED",
            "stem_attack_time": nearest["time"], "error_ms": round(error*1000, 3),
            "beat_phase_proven": False, "final_mixed_audio_beat_proven": False}
