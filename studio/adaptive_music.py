"""Adaptive Music V1.1: conservative local evidence and source-bound cues.

No network, paid inference, licence verification service or audio retiming.
A user-confirmed official source is evidence of provenance, not a guarantee of
legal rights or immunity from Content ID.
"""
from __future__ import annotations

import math
import re
from urllib.parse import urlsplit

import numpy as np

VERSION = "adaptive-music-intelligence-v1.1"


def finite(value, default=None):
    try:
        v = float(value)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError, OverflowError):
        return default


def official_track_url(value):
    try:
        url = urlsplit(str(value or "").strip())
        path = url.path.strip("/")
        return (url.scheme == "https" and url.netloc.lower() in {"ncs.io", "www.ncs.io"}
                and bool(path) and not url.query and not url.fragment
                and path.split("/")[0].lower() not in {
                    "music", "music-for", "free-music", "playlist", "playlists", "help",
                    "usage-policy", "terms", "privacy-policy", "about", "search", "catalogue",
                    "artists", "artist", "login", "register", "releases"})
    except ValueError:
        return False


def ncs_provenance(sidecar, digest):
    """Require explicit attestation bound to the exact audio bytes."""
    if not isinstance(sidecar, dict):
        return False
    return bool(sidecar.get("license_confirmed") is True
                and sidecar.get("license_status") == "confirmed"
                and re.fullmatch(r"[a-f0-9]{64}", str(digest or ""))
                and sidecar.get("sha256") == digest
                and official_track_url(sidecar.get("source_url"))
                and all(isinstance(sidecar.get(k), str) and sidecar[k].strip()
                        for k in ("title", "artist", "version", "attribution"))
                and sidecar.get("rights_scope") == "independent_creator_ugc_only")


def structure(energy, flux, bass, times, duration):
    """Identify sustained energy/bass changes with spectral novelty.

    The output is a list of measured candidates, not a verified musical drop.
    Flat signals and gradual ramps without novelty cannot earn a drop cue.
    """
    duration = finite(duration, 0)
    e, f, b, t = (np.asarray(x, dtype=np.float64) for x in (energy, flux, bass, times))
    empty = {"sections": [], "climax": None, "climax_candidates": [],
             "method": "insufficient_audio_structure_evidence"}
    if (duration <= 0 or len(e) < 3 or not (len(e) == len(f) == len(b) == len(t))
            or not all(np.isfinite(x).all() for x in (e, f, b, t))):
        return empty
    step = float(t[1] - t[0])
    if step <= 0:
        return empty
    # Reduce frame curves to 250ms bins. Cost stays linear in track length.
    hop = max(1, round(.25 / step))
    count = len(e) // hop
    if count < 8:
        return empty
    def bins(x):
        return x[:count * hop].reshape(count, hop).mean(axis=1)
    E, F, B = map(bins, (e, f, b))
    T = t[:count * hop:hop]
    peak_index = int(np.argmax(E))
    scale = max(float(np.percentile(E, 90)), 1e-6)
    if scale <= 1e-5:
        return empty
    width = max(2, round(1.5 / (hop * step)))
    novelty_floor = max(float(np.percentile(F, 65)), .002)
    candidates = []
    for i in range(width, count - width):
        pre, post = float(E[i-width:i].mean()), float(E[i:i+width].mean())
        rise = (post - pre) / scale
        bass_rise = float(B[i:i+width].mean() - B[i-width:i].mean())
        novelty = float(max(F[max(0, i-1):i+2]))
        if post < .38 * scale or rise < .14 or novelty < novelty_floor or bass_rise < .025:
            continue
        score = min(1.0, .45 * min(1., rise / .4)
                    + .30 * min(1., novelty / (novelty_floor * 3))
                    + .25 * min(1., bass_rise / .20))
        candidates.append({"peak_time": round(float(T[i]), 3), "confidence": round(score, 4),
                           "kind": "sustained_rise_with_spectral_bass_novelty",
                           "energy_rise": round(rise, 4), "bass_rise": round(bass_rise, 4),
                           "spectral_novelty": round(novelty, 5)})
    chosen = []
    for row in sorted(candidates, key=lambda x: (-x["confidence"], x["peak_time"])):
        if all(abs(row["peak_time"] - x["peak_time"]) >= 3 for x in chosen):
            chosen.append(row)
        if len(chosen) >= 12:
            break
    def span(row):
        at = row["peak_time"]
        return {**row, "start": round(max(0, at - .5), 3),
                "end": round(min(duration, at + 1.5), 3)}
    chosen = [span(row) for row in chosen]
    peak = span({"peak_time": round(float(T[peak_index]), 3), "confidence": .25,
                 "kind": "energy_peak_only"})
    sections = [{"label": "climax", **row} for row in sorted(chosen, key=lambda x: x["peak_time"])]
    # Only label quiet edge sections if measured, not fixed percentages.
    quiet = min(float(np.percentile(E, 25)), .45 * scale)
    for label, indexes in (("intro", range(count)), ("outro", range(count-1, -1, -1))):
        run = []
        for i in indexes:
            if E[i] > quiet:
                break
            run.append(i)
        if len(run) * hop * step >= .5:
            sections.append({"label": label, "start": round(float(T[min(run)]), 3),
                             "end": round(min(duration, float(T[max(run)]) + hop * step), 3),
                             "confidence": .5})
    return {"sections": sections, "climax": chosen[0] if chosen else peak,
            "climax_candidates": chosen, "method": "local_energy_bass_spectral_novelty_v11",
            "musical_drop_verified": False}


_MOODS = {
    "comedy": ({"comedy", "funny", "playful", "quirky", "meme", "bright"}, .40),
    "emotional": ({"emotional", "sad", "melancholic", "ambient", "melancholic_ambient", "calm_hopeful"}, .32),
    "aura": ({"phonk", "dark", "dark_aggressive", "aura", "bass"}, .76),
    "action": ({"action", "aggressive", "energetic", "dark_aggressive", "epic", "cinematic_energetic"}, .83),
    "suspense": ({"suspense", "tension", "dark", "atmospheric", "dark_cinematic"}, .45),
    "neutral": ({"cinematic", "ambient", "calm_hopeful", "melancholic_ambient"}, .46),
}
_ALIASES = {"funny": "comedy", "meme": "comedy", "humor": "comedy",
            "drama": "emotional", "sad": "emotional", "phonk": "aura",
            "dark_aura": "aura", "action_edit": "action", "phonk_aura": "aura",
            "emotional_edit": "emotional", "tension": "suspense", "thriller": "suspense",
            "comedy_scene": "comedy", "funny_dialogue": "comedy", "meme_moment": "comedy",
            "action_scene": "action", "emotional_scene": "emotional", "suspense_scene": "suspense"}


def scene_context(plan, options):
    """Use only the selected final plan; do not infer a genre from whole film."""
    profile = plan.get("editing_profile") or {}
    label = str(profile.get("name") or "").lower()
    origin = str(profile.get("origin") or "")
    mode = str(options.get("edit_mode") or "")
    explicit = str(options.get("music_mood") or "").strip().lower()
    mood, source = "neutral", "insufficient_scene_evidence"
    if explicit and (explicit in _MOODS or explicit in _ALIASES):
        mood, source = _ALIASES.get(explicit, explicit), "explicit_music_mood"
    elif mode in _ALIASES:
        mood, source = _ALIASES[mode], "explicit_edit_mode"
    elif options.get("visual_preset") in {"emotional", "phonk_aura"}:
        mood, source = ("emotional" if options["visual_preset"] == "emotional" else "aura"), "user_visual_preset"
    elif label in {"emotional", "aura"} and origin != "insufficient_semantic_evidence":
        mood, source = label, "selected_editing_profile"
    else:
        # Structured source-bound labels only; free-text titles and isolated
        # reactions are not proof of comedy or other mood.
        selected_ids = {str(x) for x in plan.get("selected_event_ids") or []}
        selected_ids.update(str(x.get("event_id") or "") for x in plan.get("segments") or [] if isinstance(x, dict))
        selected_ids.discard("")
        counts = {}
        evidence = [(block, str(block.get("source_event_id") or "")) for block in plan.get("semantic_blocks") or []
                    if isinstance(block, dict)]
        evidence += [(event, str(event.get("id") or "")) for event in plan.get("music_event_evidence") or []
                     if isinstance(event, dict)]
        seen = set()
        for block, event_id in evidence:
            if event_id not in selected_ids:
                continue
            for key in ("mood", "emotion", "scene_type", "genre"):
                v = block.get(key)
                if isinstance(v, str):
                    v = v.strip().lower().replace(" ", "_")
                    v = _ALIASES.get(v, v)
                    if v in _MOODS and v != "neutral" and (event_id, v) not in seen:
                        seen.add((event_id, v))
                        counts[v] = counts.get(v, 0) + 1
        if counts:
            mood, source = sorted(counts, key=lambda k: (-counts[k], k))[0], "selected_semantic_blocks"
    total = finite(plan.get("total_duration"), 0)
    windows = []
    dialogue = plan.get("retained_dialogue_timeline") or {}
    for w in (dialogue.get("ducking") or {}).get("windows") or []:
        if not isinstance(w, dict):
            continue
        a, b = finite(w.get("start")), finite(w.get("end"))
        if a is not None and b is not None and 0 <= a < b and total > 0 and a < total:
            windows.append((a, min(b, total)))
    merged = []
    for a, b in sorted(windows):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    density = sum(b-a for a,b in merged) / total if total and windows else None
    peak = None
    priority = {"payoff": 3, "climax": 2, "resolution": 1}
    choices = []
    for seg in plan.get("segments") or []:
        if not isinstance(seg, dict) or seg.get("visual_role") not in priority:
            continue
        at = finite(seg.get("timeline_in"))
        if at is not None and 0 <= at < total:
            choices.append((priority[seg["visual_role"]], -at, at, seg["visual_role"]))
    if choices:
        _, _, at, role = max(choices)
        peak = {"time": round(at, 3), "role": role}
    tags, energy = _MOODS[mood]
    if density is not None and density >= .6:
        energy = min(energy, .48)
    delay = finite(dialogue.get("music_start_after_intro"), 0) if options.get("audio_mode") == "dialogue_intro_music" else 0
    return {"mood": mood, "origin": source, "tags": sorted(tags),
            "energy": energy, "dialogue_density": density, "payoff": peak, "music_delay": max(0, min(total, delay)),
            "total_duration": total, "human_acceptance": "NOT_RUN"}


def alignment(analysis, target_time, duration, *, delay=0, tolerance=0.25):
    """Choose feasible source offset; never claim an alignment if clamped."""
    total = finite(duration, 0)
    track_duration = finite(analysis.get("duration"), 0)
    target_time = finite(target_time)
    delay = finite(delay, 0)
    if target_time is None or total <= 0 or track_duration < total or not delay <= target_time < total:
        return {"status": "NOT_AVAILABLE", "reason": "payoff_or_duration_unavailable"}
    candidates = (analysis.get("structure") or {}).get("climax_candidates") or []
    choices = []
    for row in candidates:
        if not isinstance(row, dict):
            continue
        at = finite(row.get("peak_time"))
        confidence = finite(row.get("confidence"), 0)
        if at is None or not 0 <= at < track_duration or confidence < .45:
            continue
        offset = at - (target_time - delay)
        if offset < 0 or offset + total > track_duration:
            continue
        error = at - offset + delay - target_time
        if abs(error) <= tolerance:
            choices.append((confidence, -offset, row, offset, error))
    if not choices:
        return {"status": "NOT_AVAILABLE", "reason": "no_feasible_measured_cue"}
    _, _, row, offset, error = max(choices, key=lambda x: x[:2])
    return {"status": "MEASURED_HEURISTIC", "method": "source_bound_payoff_to_measured_candidate",
            "track_climax_time": row["peak_time"], "target_montage_time": target_time,
            "music_start_offset": round(offset, 3), "alignment_error_seconds": round(error, 4),
            "cue_kind": row.get("kind"), "speed": 1.0, "pitch_shift": 0.0,
            "musical_drop_verified": False}
