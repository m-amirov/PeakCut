"""Pure semantic-edit contracts for Stage 6D.

The module deliberately has no model, FFmpeg, or filesystem calls.  It turns
word timestamps and the existing scene/event index into auditable editorial
units, then validates the Director's ordered sequence independently of the
Director's own scores.
"""
from __future__ import annotations

import math
import os
import re
import time

from .speech_index import normalised_text


SEMANTIC_VERSION = "cinematic-semantic-5"
_PUNCTUATION = ".?!。！？…"
_WORD_RE = re.compile(r"\S+")
VISUAL_ROLES = ("hook", "build", "escalation", "climax", "payoff", "resolution")


def normalize_visual_role(value, phase=""):
    """Normalize the compact Director role while keeping legacy phases valid."""
    role = str(value or "").strip().lower()
    if role in VISUAL_ROLES:
        return role
    return {"build_up": "build"}.get(str(phase or "").strip().lower(),
                                      str(phase or "").strip().lower()
                                      if str(phase or "").strip().lower() in VISUAL_ROLES else "")


DEFAULT_SEARCH_LIMITS = {
    "wall_clock_seconds": 120.0,
    "max_states": 8192,
    "max_combinations": 1000000,
    "max_memory_bytes": 1024 * 1024 * 1024,
    "max_block_options": 8192,
    "max_variants_per_block": 8192,
}


class SearchCancelled(RuntimeError):
    """The owner cancelled the bounded semantic search."""


def _private_memory_bytes():
    """Return this process' private bytes without adding a runtime dependency."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                            ("PrivateUsage", ctypes.c_size_t)]

            value = Counters()
            value.cb = ctypes.sizeof(Counters)
            get_process_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
            get_process_memory_info.restype = wintypes.BOOL
            get_process_memory_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            if get_process_memory_info(
                    ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(value), value.cb):
                return int(value.PrivateUsage)
        else:
            with open("/proc/self/statm", encoding="ascii") as handle:
                resident_pages = int(handle.read().split()[1])
            return resident_pages * int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError, TypeError):
        return None
    return None


class SearchBudget:
    """Shared, measurable limits for variant generation and semantic search."""

    def __init__(self, limits=None, cancel=None, progress=None):
        values = {**DEFAULT_SEARCH_LIMITS, **(limits or {})}
        self.started = time.monotonic()
        self.deadline = self.started + max(0.1, float(values["wall_clock_seconds"]))
        self.max_states = max(1, int(values["max_states"]))
        self.max_combinations = max(1, int(values["max_combinations"]))
        self.max_memory_bytes = max(0, int(values["max_memory_bytes"]))
        self.absolute_memory_limit_bytes = max(0, int(values.get("absolute_memory_limit_bytes") or 0))
        self.max_block_options = max(1, int(values["max_block_options"]))
        self.max_variants_per_block = max(1, int(values["max_variants_per_block"]))
        self.cancel = cancel
        self.progress = progress
        self.combinations_checked = 0
        self.states_generated = 0
        self.states_pruned = 0
        self.variants_generated = 0
        self.peak_private_bytes = _private_memory_bytes()
        configured_baseline = values.get("memory_baseline_bytes")
        self.baseline_private_bytes = (
            int(configured_baseline) if configured_baseline is not None else self.peak_private_bytes)
        self.memory_baseline_source = "provided" if configured_baseline is not None else "sampled"
        self.limit_reached = False
        self.limit_reasons = []
        self._last_progress = {}
        self._memory_check_counter = 0

    def _limit(self, reason):
        self.limit_reached = True
        if reason not in self.limit_reasons:
            self.limit_reasons.append(reason)

    def tick(self, count=1, phase="", fraction=None):
        self.combinations_checked += max(0, int(count))
        if self.combinations_checked > self.max_combinations:
            self._limit("max_combinations")
        if callable(self.cancel) and self.cancel():
            raise SearchCancelled()
        if time.monotonic() >= self.deadline:
            self._limit("wall_clock_timeout")
        self._memory_check_counter += 1
        if self._memory_check_counter == 1 or self._memory_check_counter % 16 == 0:
            current = _private_memory_bytes()
            if current is not None:
                self.peak_private_bytes = max(self.peak_private_bytes or current, current)
                if (self.baseline_private_bytes is not None and
                        current - self.baseline_private_bytes > self.max_memory_bytes):
                    self._limit("max_memory_bytes")
                if (self.absolute_memory_limit_bytes and
                        current > self.absolute_memory_limit_bytes):
                    self._limit("absolute_memory_bytes")
        if self.progress and phase:
            value = max(0.0, min(1.0, float(fraction or 0.0)))
            previous = self._last_progress.get(phase, -1.0)
            if previous < 0 or value >= previous + 0.05 or value >= 1.0:
                self._last_progress[phase] = value
                self.progress(phase, value, self.report())
        return not self.limit_reached

    def report(self):
        now = time.monotonic()
        return {"wall_clock_seconds": round(now - self.started, 3),
                "wall_clock_limit_seconds": round(self.deadline - self.started, 3),
                "combinations_checked": int(self.combinations_checked),
                "states_generated": int(self.states_generated),
                "states_pruned": int(self.states_pruned),
                "variants_generated": int(self.variants_generated),
                "baseline_private_bytes": self.baseline_private_bytes,
                "memory_baseline_source": self.memory_baseline_source,
                "peak_private_bytes": self.peak_private_bytes,
                "additional_peak_private_bytes": (
                    max(0, int(self.peak_private_bytes - self.baseline_private_bytes))
                    if self.peak_private_bytes is not None and self.baseline_private_bytes is not None else None),
                "limits": {"max_states": self.max_states, "max_combinations": self.max_combinations,
                           "max_memory_bytes": self.max_memory_bytes,
                           "absolute_memory_limit_bytes": self.absolute_memory_limit_bytes,
                           "max_block_options": self.max_block_options,
                           "max_variants_per_block": self.max_variants_per_block},
                "limit_reached": bool(self.limit_reached), "limit_reasons": list(self.limit_reasons)}


def _normalise_words(rows):
    out = []
    for index, row in enumerate(rows or [], 1):
        if not isinstance(row, dict):
            continue
        try:
            start = float(row.get("s", row.get("start", row.get("start_time"))))
            end = float(row.get("e", row.get("end", row.get("end_time", start))))
        except (TypeError, ValueError):
            continue
        text = str(row.get("w", row.get("text", row.get("word", row.get("content", "")))) or "").strip()
        if not text or not math.isfinite(start) or not math.isfinite(end) or end <= start:
            continue
        out.append({"w": text, "s": round(start, 3), "e": round(end, 3),
                    "word_id": str(row.get("word_id") or row.get("id") or f"word-{index:06d}"),
                    "source_segment": row.get("source_segment"),
                    "source_s": row.get("source_s", start), "source_e": row.get("source_e", end),
                    "context_end_proven": bool(row.get("context_end_proven")),
                    "context_end": row.get("context_end")})
    return sorted(out, key=lambda row: (row["s"], row["e"]))


def _ends_sentence(text):
    return str(text or "").rstrip().endswith(tuple(_PUNCTUATION))


def _ends_non_terminal_phrase(text):
    """Return true for punctuation that cannot close a spoken thought."""
    return str(text or "").rstrip().endswith((",", "，", ":", "：", ";", "；", "—", "-"))


def build_dialogue_units(words, scenes=None, gap=0.55, punctuation_pause=0.18,
                         max_words=24, max_duration=8.0, vad_windows=None,
                         context_complete=False):
    """Build complete utterance candidates without trusting punctuation alone.

    A punctuation mark is only a candidate boundary.  A pause, or the end of
    the supplied ASR context together with a non-empty utterance, supplies the
    boundary proof.  This keeps a phrase intact when it crosses sequential
    source shots.
    """
    normalized = _normalise_words(words)
    if not normalized:
        return []
    context_complete = bool(context_complete or any(row.get("context_end_proven") for row in normalized))
    groups, current = [], []
    for word in normalized:
        if current:
            previous = current[-1]
            pause = float(word["s"]) - float(previous["e"])
            split = False
            if pause > float(gap):
                # A pause after a comma/colon is not a safe editorial end.
                # Keep the following words in the same canonical unit so a
                # fixed-duration plan cannot expose a dangling fragment.
                split = not _ends_non_terminal_phrase(previous["w"])
            elif _ends_sentence(previous["w"]) and pause >= float(punctuation_pause):
                split = True
            if split:
                groups.append((current, None))
                current = []
        current.append(word)
    if current:
        groups.append((current, None))

    units = []
    cursor = 0
    for index, (group, group_forced_reason) in enumerate(groups, 1):
        before = normalized[max(0, normalized.index(group[0]) - 3):normalized.index(group[0])]
        after_start = normalized.index(group[-1]) + 1
        after = normalized[after_start:after_start + 3]
        next_pause = (float(after[0]["s"]) - float(group[-1]["e"])) if after else None
        punctuated = _ends_sentence(group[-1]["w"])
        context_end_proven = bool(group[-1].get("context_end_proven"))
        if group_forced_reason:
            proof = group_forced_reason
        elif next_pause is not None and next_pause > float(gap):
            proof = "pause_after"
        elif punctuated and next_pause is not None and next_pause >= float(punctuation_pause):
            proof = "punctuation_plus_pause"
        elif not after and context_complete and context_end_proven:
            proof = "vad_pause_after" if vad_windows else "terminal_punctuation_with_context_end"
        else:
            proof = "unproven_context_boundary"
        start, end = float(group[0]["s"]), float(group[-1]["e"])
        unit = {"id": f"dialogue-{index:04d}", "start": round(start, 3), "end": round(end, 3),
                "text": " ".join(row["w"] for row in group).strip(),
                "words": [dict(row) for row in group], "complete": proof in {
                    "pause_after", "punctuation_plus_pause", "vad_pause_after", "terminal_punctuation_with_context_end"},
                "boundary_proof": proof, "context_before": " ".join(row["w"] for row in before),
                "context_after": " ".join(row["w"] for row in after)}
        shot_ids = []
        for scene in scenes or []:
            try:
                scene_start, scene_end = float(scene.get("start")), float(scene.get("end"))
            except (TypeError, ValueError):
                continue
            if scene_end > start + 0.001 and scene_start < end - 0.001:
                shot_id = str(scene.get("id") or "")
                if shot_id:
                    shot_ids.append(shot_id)
        unit["source_shot_ids"] = shot_ids
        unit["source_interval"] = {"start": round(start, 3), "end": round(end, 3)}
        if vad_windows and not after and context_complete and punctuated:
            active_end = max((float(row.get("end") or 0) for row in vad_windows), default=0.0)
            context_end = max((float(row.get("context_end") or 0) for row in group if row.get("context_end") is not None), default=0.0)
            if active_end < start or (context_end and active_end <= context_end - float(punctuation_pause)):
                unit["boundary_proof"] = "vad_pause_after"
                unit["complete"] = True
        units.append(unit)
    return units


def _overlap(a_start, a_end, b_start, b_end):
    return min(float(a_end), float(b_end)) - max(float(a_start), float(b_start)) > 0.001


def build_semantic_blocks(events, scenes, words=None):
    """Create source-backed editorial blocks from events and full utterances."""
    scene_by_id = {str(row.get("id")): row for row in scenes or [] if isinstance(row, dict)}
    units = build_dialogue_units(words or [], scenes or [])
    blocks = []
    for index, event in enumerate(events or [], 1):
        event_id = str(event.get("id") or f"event-{index:04d}")
        try:
            event_start, event_end = float(event.get("start") or 0), float(event.get("end") or 0)
        except (TypeError, ValueError):
            continue
        event_shots = [scene_by_id[str(shot_id)] for shot_id in event.get("shot_ids") or []
                       if str(shot_id) in scene_by_id]
        source_intervals = [{"source_id": str(scene.get("id")), "start": round(float(scene.get("start") or 0), 3),
                             "end": round(float(scene.get("end") or 0), 3)} for scene in event_shots]
        event_units = [unit for unit in units if _overlap(unit["start"], unit["end"], event_start, event_end)]
        block_type = "speech" if event_units else ("reaction" if event.get("dialogue") else
                                                    "action" if event.get("face_shot_count") or event.get("motion_intensity")
                                                    else "visual_interlude")
        block_id = f"block-{index:04d}"
        boundaries = [round(event_start, 3), round(event_end, 3)]
        for unit in event_units:
            if event_start <= unit["start"] <= event_end:
                boundaries.append(unit["start"])
            if event_start <= unit["end"] <= event_end:
                boundaries.append(unit["end"])
        blocks.append({"id": block_id, "source_event_id": event_id,
                       "source_intervals": source_intervals, "source_start": round(event_start, 3),
                       "source_end": round(event_end, 3), "duration": round(max(0.0, event_end - event_start), 3),
                       "block_type": block_type, "content": str(event.get("dialogue") or "").strip()[:600],
                       "characters": event.get("characters") or event.get("target_characters") or [],
                       "character_role": str(event.get("focus_mode") or "target_character")[:120],
                       "dialogue_units": [dict(unit) for unit in event_units],
                       "dialogue_unit_ids": [unit["id"] for unit in event_units],
                       "required_dialogue_unit_ids": [unit["id"] for unit in event_units if unit.get("complete")],
                       "full_original_dialogue": [unit["text"] for unit in event_units],
                       "dialogue_context": [{"before": unit.get("context_before", ""), "after": unit.get("context_after", "")}
                                            for unit in event_units],
                       "action_or_emotion": str(event.get("action_or_emotion") or event.get("dialogue") or
                                                 event.get("focus_mode") or "visual event")[:240],
                       "theme_tags": [tag for tag in (str(event.get("dominant_visual_group") or ""), block_type) if tag],
                       "allowed_edit_boundaries": sorted(set(boundaries)),
                       "vertical_crop_suitability": "confirmed_target" if any(
                           (scene.get("target_subject_evidence") or {}).get("status") == "confirmed" for scene in event_shots) else "candidate",
                       "dramaturgical_function": "unassigned_until_director",
                       "transition_to_next": {"reason": "", "continuity": ""},
                       "source_connected": bool(source_intervals) and all(
                           str(interval.get("source_id")) in scene_by_id and
                           float(interval.get("end") or 0) > float(interval.get("start") or 0)
                           for interval in source_intervals)})
    # A speech unit can straddle the event boundary created by shot grouping.
    # Keep one editorial owner, but retain every source event/interval needed
    # to render and audit the complete utterance. Continuation blocks no longer
    # duplicate the same unit, which prevents captions/audio from being split
    # or counted twice.
    by_unit = {}
    for block in blocks:
        block["source_event_ids"] = [str(block.get("source_event_id"))]
        for unit in block.get("dialogue_units") or []:
            by_unit.setdefault(str(unit.get("id")), []).append(block)
    for unit_id, owners in by_unit.items():
        if len(owners) < 2:
            continue
        owner = min(owners, key=lambda block: float(block.get("source_start") or 0))
        for continuation in sorted(owners, key=lambda block: float(block.get("source_start") or 0)):
            event_id = str(continuation.get("source_event_id"))
            if event_id not in owner["source_event_ids"]:
                owner["source_event_ids"].append(event_id)
            for interval in continuation.get("source_intervals") or []:
                if interval not in owner["source_intervals"]:
                    owner["source_intervals"].append(dict(interval))
            if continuation is owner:
                continue
            continuation["dialogue_units"] = [unit for unit in continuation.get("dialogue_units") or []
                                               if str(unit.get("id")) != unit_id]
            continuation["dialogue_unit_ids"] = [value for value in continuation.get("dialogue_unit_ids") or []
                                                  if str(value) != unit_id]
            continuation["required_dialogue_unit_ids"] = [value for value in continuation.get("required_dialogue_unit_ids") or []
                                                           if str(value) != unit_id]
            continuation["full_original_dialogue"] = [text for index, text in enumerate(continuation.get("full_original_dialogue") or [])
                                                      if index < len(continuation.get("dialogue_units") or [])]
            continuation["dialogue_context"] = continuation.get("dialogue_context") or []
        owner["source_event_ids"] = list(dict.fromkeys(owner["source_event_ids"]))
        owner["source_intervals"] = sorted(owner["source_intervals"], key=lambda row: float(row.get("start") or 0))
        owner["source_start"] = round(min(float(row.get("start") or owner["source_start"]) for row in owner["source_intervals"]), 3)
        owner["source_end"] = round(max(float(row.get("end") or owner["source_end"]) for row in owner["source_intervals"]), 3)
        owner["duration"] = round(max(0.0, owner["source_end"] - owner["source_start"]), 3)
        owner["allowed_edit_boundaries"] = sorted(set(owner.get("allowed_edit_boundaries") or []) |
                                                   {float(row.get("start") or 0) for row in owner["source_intervals"]} |
                                                   {float(row.get("end") or 0) for row in owner["source_intervals"]})
    return blocks


def _interval_seconds(row):
    return max(0.0, float(row.get("source_out", row.get("end", 0)) or 0) -
               float(row.get("source_in", row.get("start", 0)) or 0))


def _interval_bounds(row):
    try:
        left = float(row.get("source_in", row.get("start", 0)) or 0)
        right = float(row.get("source_out", row.get("end", left)) or left)
    except (TypeError, ValueError):
        return None
    return left, right if right > left else left


def _source_intervals_overlap(left, right, tolerance=0.001):
    """Return whether two source ranges reuse any actual source time."""
    left_bounds = _interval_bounds(left)
    right_bounds = _interval_bounds(right)
    if not left_bounds or not right_bounds:
        return False
    return min(left_bounds[1], right_bounds[1]) - max(left_bounds[0], right_bounds[0]) > float(tolerance)


def _interval_sets_overlap(left_rows, right_rows):
    return any(_source_intervals_overlap(left, right)
               for left in left_rows or [] for right in right_rows or [])


def _interval_union_seconds(rows):
    ranges = sorted((_interval_bounds(row) for row in rows or []), key=lambda value: (value[0], value[1]) if value else (0, 0))
    merged = []
    for bounds in ranges:
        if not bounds or bounds[1] <= bounds[0]:
            continue
        if merged and bounds[0] <= merged[-1][1] + 0.001:
            merged[-1] = (merged[-1][0], max(merged[-1][1], bounds[1]))
        else:
            merged.append(bounds)
    return sum(right - left for left, right in merged)


def _interval_signature(rows):
    return tuple(sorted((str(row.get("parent_shot_id") or _base_source_id(row.get("source_id"))),
                         round(float((_interval_bounds(row) or (0, 0))[0]), 3),
                         round(float((_interval_bounds(row) or (0, 0))[1]), 3))
                        for row in rows or []))


def _compact_interval(row):
    """Keep solver footprint state independent from large evidence payloads."""
    bounds = _interval_bounds(row)
    if not bounds:
        return {"source_id": str(row.get("source_id") or ""), "source_in": 0.0, "source_out": 0.0}
    return {"source_id": str(row.get("source_id") or ""),
            "parent_shot_id": str(row.get("parent_shot_id") or _base_source_id(row.get("source_id"))),
            "source_in": round(bounds[0], 3), "source_out": round(bounds[1], 3)}


def _interval_evidence_status(row, key):
    evidence = row.get(key) or {}
    if not isinstance(evidence, dict):
        return "not_checked"
    status = str(evidence.get("status") or "").lower()
    if status in {"confirmed", "pass", "accepted", "checked_accepted"}:
        return "confirmed"
    if status in {"rejected", "fail", "blocked"}:
        return "rejected"
    return "not_checked"


def _speech_active_evidence(evidence):
    """Use speech-specific states when an opt-in Stage 6E audit provides them.

    Legacy evidence contains only energy ``active_intervals`` and deliberately
    keeps its existing behavior.  Stage 6E adds ``activity_states`` so music,
    noise and effects do not become speech merely because their RMS is high.
    """
    if not isinstance(evidence, dict):
        return []
    states = evidence.get("activity_states")
    if isinstance(states, list):
        return [row for row in states if isinstance(row, dict) and row.get("state") == "speech_active"]
    return list(evidence.get("active_intervals") or [])


def _uncertain_speech_evidence(evidence):
    if not isinstance(evidence, dict) or not isinstance(evidence.get("activity_states"), list):
        return []
    return [row for row in evidence["activity_states"]
            if isinstance(row, dict) and row.get("state") == "uncertain"]


def _speech_free_interval_proven(evidence, start, end):
    """Return true only when an explicit source-bound silent range covers it.

    A passing status, an empty active list, or missing activity evidence is not
    a silence proof.  The range must be produced by the speech/VAD audit and
    cover the complete interval that a trim would retain or remove.
    """
    if not isinstance(evidence, dict):
        return False
    status = str(evidence.get("status") or "").lower()
    if status not in {"measured", "confirmed", "pass", "accepted", "checked_accepted"}:
        return False
    try:
        left, right = float(start), float(end)
    except (TypeError, ValueError):
        return False
    if right <= left:
        return False
    safe_ranges = evidence.get("safe_intervals")
    if not isinstance(safe_ranges, list) or not safe_ranges:
        return False
    cursor = left
    for row in sorted((row for row in safe_ranges if isinstance(row, dict)),
                      key=lambda row: float(row.get("start") or 0)):
        try:
            safe_start, safe_end = float(row["start"]), float(row["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if safe_end <= cursor + 0.001:
            continue
        if safe_start > cursor + 0.001:
            break
        cursor = max(cursor, safe_end)
        if cursor >= right - 0.001:
            return True
    return False


def block_capacity_variants(blocks, scenes, approved_intervals=None, fps=30,
                            budget=None, limits=None, cancel=None, progress=None,
                            require_identity_evidence=True, require_crop_evidence=True,
                            allow_visual_frame_trims=True, visual_trim_steps=None,
                            allow_dialogue_terminal_frame_trims=False):
    """Build whole, source-backed semantic variants for the timeline solver."""
    budget = budget or SearchBudget(limits=limits, cancel=cancel, progress=progress)
    approved = [row for row in (approved_intervals or []) if isinstance(row, dict)]
    by_source = {str(row.get("id")): row for row in scenes or [] if isinstance(row, dict)}
    # The previous implementation rescanned the complete approved interval
    # table for every semantic block.  On a full film this made variant
    # generation spend the wall-clock budget before it had emitted one
    # candidate.  Index once, while retaining the same source/block admission
    # rules and source-bound rows.
    approved_by_block = {}
    approved_by_source = {}
    for item in approved:
        item_block_id = str(item.get("semantic_block_id") or item.get("_semantic_block_id") or "")
        source_id = _base_source_id(item.get("id") or item.get("source_id"))
        if item_block_id:
            approved_by_block.setdefault(item_block_id, []).append(item)
        else:
            approved_by_source.setdefault(source_id, []).append(item)
    out = []
    for block in blocks or []:
        block_id = str(block.get("id") or "")
        source_ids = {str(row.get("source_id")) for row in block.get("source_intervals") or []}
        rows = []
        scoped = list(approved_by_block.get(block_id) or [])
        seen_items = {id(item) for item in scoped}
        for source_id in source_ids:
            for item in approved_by_source.get(_base_source_id(source_id), []):
                if id(item) not in seen_items:
                    scoped.append(item)
                    seen_items.add(id(item))
        for item in scoped:
            source_id = _base_source_id(item.get("id") or item.get("source_id"))
            item_block_id = str(item.get("semantic_block_id") or item.get("_semantic_block_id") or "")
            # Local Story candidates carry an exact semantic-block anchor.
            # Parent scene identity alone is insufficient: a visual VAD gap
            # and a dialogue unit may come from the same scene, but their
            # source intervals must never cross-admit each other's variants.
            if item_block_id:
                if item_block_id != block_id:
                    continue
            elif source_id not in source_ids:
                continue
            source_row = by_source.get(source_id, {})
            left = float(item.get("source_in", item.get("start", source_row.get("start", 0))) or 0)
            right = float(item.get("source_out", item.get("end", source_row.get("end", left))) or left)
            left = max(left, float(source_row.get("start", left) or left))
            right = min(right, float(source_row.get("end", right) or right))
            if right <= left:
                continue
            source_id = str(item.get("id") or item.get("source_id"))
            evidence = item.get("dialogue_boundary_evidence") or item.get("speech_exclusion_evidence") or {}
            base_row = {"source_id": source_id,
                         "parent_shot_id": source_id, "source_in": round(left, 3), "source_out": round(right, 3),
                         "identity_evidence": item.get("identity_evidence") or item.get("target_subject_evidence") or {},
                         "crop_evidence": item.get("crop_evidence") or {"status": "not_checked"},
                         "dialogue_boundary_evidence": evidence or {"status": "not_checked"},
                         "anchor_class": str(item.get("anchor_class") or "target_character"),
                         "crop_anchor": item.get("crop_anchor") or {},
                         "cache_status": item.get("cache_status") or "fresh_checked",
                         "reframe_center_x": item.get("reframe_center_x"),
                         "reframe_center_y": item.get("reframe_center_y"), "face_box": item.get("face_box"),
                         "target_subject_evidence": item.get("target_subject_evidence") or {},
                         "source_interval_kind": item.get("source_interval_kind"),
                         "story_visual_quality": item.get("story_visual_quality") or {},
                         "visual_group_id": item.get("visual_group_id")}
            rows.append(base_row)
            # A full approved shot may contain speech while its persisted VAD
            # evidence proves one or more silent sub-intervals.  Preserve the
            # full row for complete dialogue variants, but expose those safe
            # intervals as separate visual candidates instead of discarding
            # the entire shot or treating active speech as visual capacity.
            safe_intervals = evidence.get("safe_intervals") if isinstance(evidence, dict) else None
            if isinstance(safe_intervals, list):
                parent_id = _base_source_id(source_id)
                for safe in safe_intervals:
                    try:
                        safe_start = max(left, float(safe.get("start")))
                        safe_end = min(right, float(safe.get("end")))
                    except (AttributeError, TypeError, ValueError):
                        continue
                    if safe_end - safe_start <= 0.02:
                        continue
                    derived = dict(base_row)
                    derived["source_id"] = f"{parent_id}::sub-{safe_start:.3f}-{safe_end:.3f}"
                    derived["parent_shot_id"] = parent_id
                    derived["source_in"] = round(safe_start, 3)
                    derived["source_out"] = round(safe_end, 3)
                    derived["source_interval_kind"] = "vad_safe_visual_subinterval"
                    rows.append(derived)
        rows.sort(key=lambda row: (row["source_in"], row["source_out"], row["source_id"]))
        merged = []
        for row in rows:
            if (merged and row["parent_shot_id"] == merged[-1]["parent_shot_id"] and
                    row["source_in"] <= merged[-1]["source_out"] + 0.001 and
                    row.get("source_interval_kind") != "vad_safe_visual_subinterval" and
                    merged[-1].get("source_interval_kind") != "vad_safe_visual_subinterval"):
                merged[-1]["source_out"] = round(max(merged[-1]["source_out"], row["source_out"]), 3)
                for key in ("identity_evidence", "crop_evidence", "dialogue_boundary_evidence"):
                    if _interval_evidence_status(row, key) == "confirmed":
                        merged[-1][key] = row.get(key) or merged[-1].get(key) or {}
            else:
                merged.append(dict(row))
        rows = merged
        units = {str(unit.get("id")): unit for unit in block.get("dialogue_units") or []}
        required = [str(unit.get("id")) for unit in block.get("dialogue_units") or [] if unit.get("complete")]
        variants = []
        generation_stopped = False

        def add_variant(candidate):
            if len(variants) >= budget.max_variants_per_block:
                budget._limit("max_variants_per_block")
                return False
            variants.append(candidate)
            budget.variants_generated += 1
            return True

        for left in range(len(rows)):
            if not budget.tick(phase="variant_generation", fraction=left / max(1, len(rows))):
                generation_stopped = True
                break
            for right in range(left + 1, len(rows) + 1):
                if not budget.tick(phase="variant_generation", fraction=left / max(1, len(rows))):
                    generation_stopped = True
                    break
                group = rows[left:right]
                if right - left > 1 and any(
                        group[index]["source_in"] > group[index - 1]["source_out"] + 0.08 or
                        _source_intervals_overlap(group[index], group[previous])
                        for index in range(1, len(group))
                        for previous in range(index)):
                    break
                overlaps_dialogue = any(
                    row["source_out"] > float(unit.get("start") or 0) and
                    row["source_in"] < float(unit.get("end") or 0)
                    for row in group for unit in (block.get("dialogue_units") or []))
                vad_active = []
                uncertain_active = []
                for row in group:
                    evidence = row.get("dialogue_boundary_evidence") or {}
                    vad_active.extend(_speech_active_evidence(evidence))
                    uncertain_active.extend(_uncertain_speech_evidence(evidence))
                overlaps_vad_activity = any(
                    row["source_out"] > float(active.get("start") or 0) and
                    row["source_in"] < float(active.get("end") or 0)
                    for row in group for active in vad_active)
                overlaps_uncertain_activity = any(
                    row["source_out"] > float(active.get("start") or 0) and
                    row["source_in"] < float(active.get("end") or 0)
                    for row in group for active in uncertain_active)
                overlaps_dialogue = overlaps_dialogue or overlaps_vad_activity
                overlaps_unproven_dialogue = any(
                    not unit.get("complete") and
                    row["source_out"] > float(unit.get("start") or 0) and
                    row["source_in"] < float(unit.get("end") or 0)
                    for row in group for unit in (block.get("dialogue_units") or []))
                covered_dialogue_ids = []
                partial_complete_dialogue = False
                for unit_id in required:
                    unit = units.get(unit_id) or {}
                    ranges = [(row["source_in"], row["source_out"]) for row in group
                              if row["source_out"] > float(unit.get("start") or 0) and
                              row["source_in"] < float(unit.get("end") or 0)]
                    covered = _union_covers(ranges, float(unit.get("start") or 0), float(unit.get("end") or 0))
                    unit_overlaps = bool(ranges)
                    if covered:
                        covered_dialogue_ids.append(unit_id)
                    elif unit_overlaps:
                        partial_complete_dialogue = True
                visual_only = bool(not overlaps_dialogue and not overlaps_vad_activity and not overlaps_uncertain_activity)
                if overlaps_unproven_dialogue or partial_complete_dialogue or overlaps_uncertain_activity or (overlaps_vad_activity and not covered_dialogue_ids) or (
                        not visual_only and not covered_dialogue_ids):
                    continue
                variant_required = covered_dialogue_ids
                duration = round(_interval_union_seconds(group), 3)
                identity_ok = all(
                    _interval_evidence_status(row, "identity_evidence") == "confirmed" or
                    (str(row.get("anchor_class") or "") == "context_face" and
                     (row.get("identity_evidence") or {}).get("identity_credited") is False)
                    for row in group)
                crop_ok = all(_interval_evidence_status(row, "crop_evidence") == "confirmed" for row in group)
                boundary_ok = all(_interval_evidence_status(row, "dialogue_boundary_evidence") != "rejected" for row in group)
                quality_rows = [row.get("story_visual_quality") or {} for row in group]
                quality_duration = sum(max(0.0, float(row.get("source_out") or 0) -
                                          float(row.get("source_in") or 0)) for row in group)
                visual_quality = (sum(float(row.get("score") or 0.0) *
                                      max(0.0, float(source.get("source_out") or 0) -
                                          float(source.get("source_in") or 0))
                                  for row, source in zip(quality_rows, group)) / quality_duration
                                  if quality_duration > 0 else 0.0)
                story_candidate = any(str(row.get("anchor_class") or "") == "story_visual_subject" for row in group)
                duration_frames = (int(math.ceil(duration * float(fps) - 1e-6))
                                   if variant_required else int(round(duration * float(fps))))
                variant = {
                    "variant_id": f"{block_id}:variant-{len(variants) + 1:03d}", "block_id": block_id,
                    "source_intervals": [dict(row) for row in group], "duration": duration,
                    # A complete utterance must receive enough output frames
                    # to cover its source end; rounding a 2.68 s utterance
                    # down to 80 frames would make the final 13 ms invisible
                    # to the audio/caption boundary.
                    "duration_frames": duration_frames, "required_dialogue_unit_ids": variant_required,
                    "variant_kind": ("visual_interlude" if visual_only or not variant_required
                                     else "dialogue_block"),
                    "complete_dialogue_atomic": bool(variant_required or not (block.get("dialogue_units") or [])),
                    "dialogue_continuity": {"status": "PASS" if variant_required else "NOT_APPLICABLE",
                                            "unit_ids": variant_required,
                                            "reason": ("source interval is outside every dialogue unit" if visual_only else
                                                       "selected complete source-backed utterance(s); other block utterances may remain unselected")},
                    "dialogue_exclusion_evidence": {"status": "PASS" if not overlaps_dialogue else "NOT_APPLICABLE",
                                                     "reason": "no dialogue unit overlaps this visual interlude" if visual_only else "selected dialogue unit remains atomic"},
                    "crop_evidence": {"status": "PASS" if crop_ok else "NOT_CHECKED"},
                    "identity_evidence": {"status": "PASS" if identity_ok else "NOT_CHECKED"},
                    "anchor_classes": sorted(set(str(row.get("anchor_class") or "target_character") for row in group)),
                    # Story visual-subject selection is deliberately not a
                    # target-identity claim.  The concrete ASD-to-crop match
                    # is resolved later per selected segment.
                    "identity_credited": (not story_candidate and
                                           not any(str(row.get("anchor_class") or "") == "context_face" for row in group)),
                    "story_visual_quality": {"score": round(visual_quality, 4),
                                             "rows": quality_rows,
                                             "source": "source_scene_face_sharpness_ranking"},
                    "dialogue_boundary_evidence": {"status": "PASS" if boundary_ok else "BLOCKED"},
                    "allowed_edit_boundaries": sorted(set(
                        [float(value) for value in (block.get("allowed_edit_boundaries") or [])] +
                        [row["source_in"] for row in group] + [row["source_out"] for row in group])),
                    "allowed_transitions": ["hard_cut", "natural_pause"],
                    "semantic_relevance": str(block.get("action_or_emotion") or block.get("block_type") or "source-backed semantic block"),
                    "dramaturgical_function": ("source-backed visual interlude outside dialogue" if visual_only else
                                                str(block.get("dramaturgical_function") or "source-backed semantic block")),
                    "full_dialogue_text": [str(unit.get("text") or "") for unit in (block.get("dialogue_units") or []) if str(unit.get("id")) in variant_required],
                    "eligible": bool((identity_ok or not require_identity_evidence) and
                                     (crop_ok or not require_crop_evidence) and boundary_ok and
                                     (bool(variant_required) or visual_only)),
                }
                if not add_variant(variant):
                    generation_stopped = True
                    break
                if allow_dialogue_terminal_frame_trims and variant_required and variant["eligible"]:
                    # A dialogue block may end with a source-backed, dialogue-free
                    # tail scene.  Expose frame-quantized terminal lengths for that
                    # tail so an exact requested duration can be reached without
                    # trimming a complete utterance or inventing material.
                    last_dialogue_row = -1
                    for row_index, row in enumerate(group):
                        evidence = row.get("dialogue_boundary_evidence") or {}
                        row_left, row_right = row["source_in"], row["source_out"]
                        overlaps_unit = any(
                            row_right > float(unit.get("start") or 0) and
                            row_left < float(unit.get("end") or 0)
                            for unit in (block.get("dialogue_units") or []))
                        if (overlaps_unit or _speech_active_evidence(evidence) or
                                _uncertain_speech_evidence(evidence)):
                            last_dialogue_row = row_index
                    terminal_rows = group[last_dialogue_row + 1:] if last_dialogue_row >= 0 else []
                    terminal_proof = all(
                        _speech_free_interval_proven(
                            row.get("dialogue_boundary_evidence") or {},
                            row["source_in"], row["source_out"])
                        for row in terminal_rows)
                    if terminal_rows and terminal_proof:
                        final_row = terminal_rows[-1]
                        final_full_frames = int(round(_interval_seconds(final_row) * float(fps)))
                        if final_full_frames > 1:
                            for final_frames in range(1, final_full_frames + 1):
                                if not budget.tick(phase="variant_generation", fraction=left / max(1, len(rows))):
                                    generation_stopped = True
                                    break
                                trim_frames = final_full_frames - final_frames
                                if trim_frames <= 0:
                                    continue
                                trimmed = dict(variant)
                                trimmed["variant_id"] = f"{block_id}:variant-{len(variants) + 1:03d}"
                                trimmed_intervals = [dict(item) for item in variant["source_intervals"]]
                                final_interval = trimmed_intervals[-1]
                                final_interval["source_out"] = round(
                                    float(final_interval["source_in"]) + final_frames / float(fps), 3)
                                if final_interval["source_out"] <= float(final_interval["source_in"]):
                                    continue
                                trimmed["source_intervals"] = trimmed_intervals
                                trimmed["duration_frames"] = variant["duration_frames"] - trim_frames
                                trimmed["duration"] = round(trimmed["duration_frames"] / float(fps), 3)
                                trimmed["allowed_edit_boundaries"] = sorted(set(
                                    list(variant["allowed_edit_boundaries"]) + [final_interval["source_out"]]))
                                trimmed["duration_variation"] = {
                                    "status": "PASS", "type": "dialogue_terminal_source_frame_trim",
                                    "trim_frames": trim_frames,
                                    "source_dialogue_boundary_proof": "terminal_source_interval_without_active_or_uncertain_speech",
                                }
                                if not add_variant(trimmed):
                                    generation_stopped = True
                                    break
                    if generation_stopped:
                        break
                if allow_visual_frame_trims and visual_only and variant["eligible"] and variant["duration_frames"] > 1:
                    # A silent visual interval may end on any frame inside its
                    # independently VAD-verified source range.  This is a
                    # bounded duration alternative, never a speech trim or a
                    # frozen-frame filler.
                    final_row = group[-1]
                    boundary_evidence = final_row.get("dialogue_boundary_evidence") or {}
                    safe_ranges = (boundary_evidence.get("safe_intervals")
                                   if isinstance(boundary_evidence, dict) else None)
                    if not _speech_free_interval_proven(
                            boundary_evidence, final_row["source_in"], final_row["source_out"]):
                        safe_ranges = []
                    safe_end = max((min(float(row.get("end") or 0), final_row["source_out"])
                                    for row in (safe_ranges or [])
                                    if float(row.get("end") or 0) > final_row["source_in"]), default=0.0)
                    final_full_frames = int(round(_interval_seconds(final_row) * float(fps)))
                    max_final_frames = min(final_full_frames, int(math.floor((safe_end - final_row["source_in"]) * float(fps) + 1e-6)))
                    if visual_trim_steps is None:
                        minimum_final_frames = 1
                        if final_row.get("source_interval_kind") == "vad_safe_visual_subinterval":
                            # A one-frame source interval is not a meaningful
                            # visual pause and cannot satisfy the existing
                            # decoded-audio preservation measurement.  Keep
                            # source-backed interludes at the same minimum as
                            # ordinary renderable shots.
                            minimum_final_frames = max(1, int(math.ceil(0.5 * float(fps))))
                        final_frame_values = range(minimum_final_frames, max_final_frames + 1)
                    else:
                        trim_steps = {int(step) for step in visual_trim_steps if int(step) > 0}
                        final_frame_values = sorted({final_full_frames - step for step in trim_steps
                                                     if 0 < final_full_frames - step <= max_final_frames})
                    for final_frames in final_frame_values:
                        if not budget.tick(phase="variant_generation", fraction=left / max(1, len(rows))):
                            generation_stopped = True
                            break
                        trim_frames = final_full_frames - final_frames
                        if trim_frames <= 0:
                            continue
                        trimmed = dict(variant)
                        trimmed["variant_id"] = f"{block_id}:variant-{len(variants) + 1:03d}"
                        trimmed_intervals = [dict(item) for item in variant["source_intervals"]]
                        final_interval = trimmed_intervals[-1]
                        final_interval["source_out"] = round(
                            float(final_interval["source_in"]) + final_frames / float(fps), 3)
                        if final_interval["source_out"] <= float(final_interval["source_in"]):
                            continue
                        trimmed["source_intervals"] = trimmed_intervals
                        trimmed["duration_frames"] = variant["duration_frames"] - trim_frames
                        trimmed["duration"] = round(trimmed["duration_frames"] / float(fps), 3)
                        trimmed["allowed_edit_boundaries"] = sorted(set(
                            list(variant["allowed_edit_boundaries"]) + [final_interval["source_out"]]))
                        trimmed["duration_variation"] = {
                            "status": "PASS", "type": "visual_vad_silent_frame_trim",
                            "trim_frames": trim_frames, "source_vad_proof": "dialogue_exclusion_evidence",
                        }
                        if not add_variant(trimmed):
                            generation_stopped = True
                            break
                    if generation_stopped:
                        break
                if generation_stopped:
                    break
            if generation_stopped:
                break
        variants_before_pruning = len(variants)
        unique_variants = {}
        for variant in variants:
            key = (int(variant.get("duration_frames") or 0), _interval_signature(variant.get("source_intervals") or []))
            previous = unique_variants.get(key)
            if previous is None or str(variant.get("variant_id") or "") < str(previous.get("variant_id") or ""):
                unique_variants[key] = variant
        variants = sorted(unique_variants.values(), key=lambda row: (row["duration_frames"], row["variant_id"]))
        out.append({"block_id": block_id, "block_type": block.get("block_type"),
                    "required_dialogue_unit_ids": required, "variants": variants,
                    "capacity_seconds": round(max((float(row.get("duration") or 0) for row in variants), default=0.0), 3),
                    "checked_interval_count": len(rows),
                    "unverified_interval_count": sum(1 for row in rows if _interval_evidence_status(row, "crop_evidence") != "confirmed"),
                    "variants_before_pruning": variants_before_pruning,
                    "variants_after_pruning": len(variants),
                    "pruning": {"method": "exact_duration_and_source_interval_deduplication",
                                "preserves_every_unique_duration_and_source_footprint": True},
                    "search_budget": budget.report()})
    return out


def _variant_frame_accounting(variant, fps, frame_scale=1.0):
    """Partition planned frames by interval, not by the enclosing dialogue.

    This is planning evidence, not measured identity coverage of rendered
    pixels. Quantize cumulative duration within the atomic variant so the
    category counts sum exactly to its declared output frame count. Never
    infer a target from the presence of a face or from a mixed block flag.
    """
    scale = max(0.01, float(frame_scale or 1.0))
    total = _scaled_variant_frames(variant, scale, fps)
    counts = {"target": 0, "context": 0, "unknown": 0, "remainder": 0}
    intervals = variant.get("source_intervals") or []
    if total <= 0 or not intervals:
        counts["remainder"] = max(0, total)
        return counts
    spans = []
    previous = 0
    for row in intervals:
        if not isinstance(row, dict):
            return {"target": 0, "context": 0, "unknown": 0, "remainder": total}
        bounds = _interval_bounds(row)
        if not bounds or not all(math.isfinite(x) for x in bounds) or bounds[1] <= bounds[0]:
            return {"target": 0, "context": 0, "unknown": 0, "remainder": total}
        spans.append(bounds[1] - bounds[0])
        boundary = int(round(round(math.fsum(spans), 9) * float(fps) * scale))
        if boundary > total:
            return {"target": 0, "context": 0, "unknown": 0, "remainder": total}
        frames = boundary - previous
        previous = boundary
        anchor = row.get("anchor_class")
        evidence = row.get("identity_evidence") or {}
        if not isinstance(evidence, dict):
            evidence = {}
        if (anchor == "target_character" and evidence.get("identity_credited") is not False and
                _interval_evidence_status(row, "identity_evidence") == "confirmed"):
            category = "target"
        elif (anchor == "context_face" and
              evidence.get("identity_credited") is False):
            category = "context"
        else:
            category = "unknown"
        counts[category] += frames
    counts["remainder"] = total - previous
    return counts


def _scaled_variant_frames(variant, scale, fps):
    """Convert source frames to output frames without over-crediting speed-up."""
    intervals = variant.get("source_intervals") or []
    if scale < 1.0 and intervals:
        # ``duration_frames`` is intentionally ceil-quantized for source
        # variants.  Using it after a speed-up can credit a fractional frame
        # for every dialogue block and make a 45-second plan short at render
        # time.  The immutable source intervals are the conservative bound.
        source_seconds = sum(max(0.0, _interval_seconds(row))
                             for row in intervals if isinstance(row, dict))
        source_frames = source_seconds * float(fps)
    else:
        source_frames = float(variant.get("duration_frames") or
                              round(float(variant.get("duration") or 0) * float(fps)))
    scaled = source_frames * max(0.01, float(scale or 1.0))
    # A speed-up must not turn a fractional source frame into extra audio/video
    # capacity.  The planner can still choose a longer measured pause when it
    # is available; this floor keeps its duration accounting source-bound.
    return max(0, int(math.floor(scaled + 1e-9)) if scale < 1.0 else int(round(scaled)))


def solve_semantic_timeline(block_variants, director_sequence, target_frames, fps=30, beam_width=8,
                            max_context_frames=None, budget=None, limits=None, cancel=None, progress=None,
                            duration_scale=1.0, preferred_target_frames=None,
                            min_target_frames=None, max_target_frames=None):
    """Choose whole verified block variants with deterministic, bounded frame DP.

    The solver keeps only compact conflict footprints.  Visual combinations are
    generated incrementally and deduplicated before the next combination is
    admitted, so the number of source-backed states never grows as an
    unbounded power set. Context variants never receive target identity credit.
    """
    target_frames = max(1, int(target_frames))
    preferred_target_frames = max(1, int(preferred_target_frames or target_frames))
    min_target_frames = max(1, int(min_target_frames if min_target_frames is not None else target_frames))
    max_target_frames = max(min_target_frames,
                            int(max_target_frames if max_target_frames is not None else target_frames))
    duration_scale = max(0.01, float(duration_scale or 1.0))
    context_limit = (max(0, int(max_context_frames)) if max_context_frames is not None else None)
    budget = budget or SearchBudget(limits=limits, cancel=cancel, progress=progress)
    accounting_cache = {}

    def accounting(variant):
        key = id(variant)
        if key not in accounting_cache:
            accounting_cache[key] = _variant_frame_accounting(variant, fps, duration_scale)
        return accounting_cache[key]

    def context_frames(variants):
        if context_limit is not None:
            return sum(accounting(variant)["context"] for variant in variants)
        return sum(_scaled_variant_frames(variant, duration_scale, fps)
                   for variant in variants
                   if variant.get("identity_credited") is False or "context_face" in (variant.get("anchor_classes") or []))

    def rank(item):
        return (-item["score"], item["frames"],
                [str(x.get("variant_id")) for x in item["variants"]])

    rows_by_block = {}
    for row in block_variants or []:
        if not isinstance(row, dict) or not row.get("block_id"):
            continue
        block_id = str(row.get("block_id"))
        if "variants" in row:
            rows_by_block[block_id] = dict(row)
        elif row.get("variant_id"):
            grouped = rows_by_block.setdefault(block_id, {"block_id": block_id, "variants": [],
                                                          "required_dialogue_unit_ids": []})
            grouped["variants"].append(dict(row))
            grouped["required_dialogue_unit_ids"] = list(dict.fromkeys(
                grouped["required_dialogue_unit_ids"] + [str(value) for value in row.get("required_dialogue_unit_ids") or []]))
    sequence_ids = [str(value) for value in (director_sequence or {}).get("block_ids") or []]
    if not sequence_ids:
        sequence_ids = [str(row.get("block_id")) for row in block_variants or [] if row.get("block_id")]
    sequence_ids = list(dict.fromkeys(sequence_ids))
    reasons = {str(row.get("block_id")): str(row.get("transition_reason") or "")
               for row in (director_sequence or {}).get("rows") or [] if isinstance(row, dict)}

    sequence_rows = {}
    filtered_variants = {}
    for block_id in sequence_ids:
        row = rows_by_block.get(block_id) or {}
        sequence_row = next((item for item in (director_sequence or {}).get("rows") or []
                             if isinstance(item, dict) and str(item.get("block_id")) == block_id), {})
        sequence_rows[block_id] = sequence_row
        required = [str(value) for value in sequence_row.get("required_dialogue_unit_ids") or []]
        mandatory_block = bool(required or sequence_row.get("required"))
        filtered_variants[block_id] = [variant for variant in row.get("variants") or []
                                       if isinstance(variant, dict) and variant.get("eligible", True) and
                                       (not mandatory_block or set(required).issubset(
                                           {str(value) for value in variant.get("required_dialogue_unit_ids") or []}))]

    # Build one union footprint per block.  The old implementation compared
    # every variant with every other variant and appended the same interval for
    # each match.  A variant interval only needs a boolean "may conflict"
    # marker, so block unions preserve the safety rule without duplicate
    # conflict records or variant-index drift after filtering.
    block_union = {}
    for block_id, variants in filtered_variants.items():
        intervals = [_compact_interval(interval)
                     for variant in variants for interval in variant.get("source_intervals") or []]
        intervals.sort(key=lambda item: (_interval_bounds(item) or (0, 0)))
        merged = []
        for interval in intervals:
            bounds = _interval_bounds(interval)
            if not bounds or bounds[1] <= bounds[0]:
                continue
            if merged and bounds[0] <= merged[-1]["source_out"] + 0.001:
                merged[-1]["source_out"] = max(merged[-1]["source_out"], bounds[1])
            else:
                merged.append({"source_in": bounds[0], "source_out": bounds[1]})
        block_union[block_id] = merged
    cross_block_conflicts = {}
    for block_id, variants in filtered_variants.items():
        other_ranges = [interval for other_id, ranges in block_union.items() if other_id != block_id
                        for interval in ranges]
        for variant_index, variant in enumerate(variants):
            if not budget.tick(phase="conflict_index", fraction=variant_index / max(1, len(variants))):
                break
            for interval_index, interval in enumerate(variant.get("source_intervals") or []):
                compact = _compact_interval(interval)
                if any(_source_intervals_overlap(compact, other) for other in other_ranges):
                    if len(cross_block_conflicts) >= budget.max_combinations:
                        budget._limit("max_conflict_records")
                        break
                    cross_block_conflicts[(block_id, variant_index, interval_index)] = compact
    conflict_index_report = {
        "records": len(cross_block_conflicts),
        "merged_block_union_intervals": sum(len(value) for value in block_union.values()),
        "method": "one-record-per-filtered-variant-interval; merged cross-block unions",
    }

    states = {0: {"frames": 0, "context_frames": 0, "variants": [], "used": [], "score": 0.0}}
    missing_required = []
    search_limit_reached = bool(budget.limit_reached)
    source_overlap_error = False
    max_reachable_frames = 0
    capacity_upper_bound_frames = 0
    for block_number, block_id in enumerate(sequence_ids):
        if not budget.tick(phase="solver_search", fraction=block_number / max(1, len(sequence_ids))):
            search_limit_reached = True
            break
        row = rows_by_block.get(block_id) or {}
        sequence_row = sequence_rows.get(block_id) or {}
        required = [str(value) for value in sequence_row.get("required_dialogue_unit_ids") or []]
        mandatory_block = bool(required or sequence_row.get("required"))
        variants = filtered_variants.get(block_id, [])
        candidates = []
        for variant_index, variant in sorted(enumerate(variants), key=lambda item: str(item[1].get("variant_id") or "")):
            if not budget.tick(phase="solver_search", fraction=block_number / max(1, len(sequence_ids))):
                search_limit_reached = True
                break
            duration = _scaled_variant_frames(variant, duration_scale, fps)
            if duration <= 0 or duration > max_target_frames:
                continue
            if context_limit is not None:
                partition = accounting(variant)
                if partition["unknown"] or partition["remainder"]:
                    continue
                if partition["context"] > context_limit:
                    continue
            intervals = [_compact_interval(interval) for interval in variant.get("source_intervals") or []]
            if any(_source_intervals_overlap(left, right)
                   for index, left in enumerate(intervals)
                   for right in intervals[index + 1:]):
                continue
            conflict_intervals = [cross_block_conflicts[(block_id, variant_index, interval_index)]
                                  for interval_index, _interval in enumerate(intervals)
                                  if (block_id, variant_index, interval_index) in cross_block_conflicts]
            if len(candidates) >= budget.max_variants_per_block:
                budget._limit("max_variants_per_block")
                search_limit_reached = True
                break
            candidates.append((duration, intervals, conflict_intervals, variant))
        if search_limit_reached:
            break
        repeatable_visuals = bool(candidates) and all(
            str(variant.get("variant_kind") or "") in {"visual_interlude", "visual_block"} and
            not variant.get("required_dialogue_unit_ids") for _duration, _keys, _conflict_keys, variant in candidates)
        block_options = [{"frames": 0, "context_frames": 0, "variants": [], "used": [], "conflict_used": [], "score": 0.0}]
        if repeatable_visuals:
            # Incremental frontier: each candidate is combined only with the
            # already bounded frontier.  Exact duration/context/source
            # footprints are deduplicated before the next candidate arrives.
            for candidate_index, (duration, keys, conflict_keys, variant) in enumerate(candidates):
                if not budget.tick(phase="variant_frontier", fraction=candidate_index / max(1, len(candidates))):
                    search_limit_reached = True
                    break
                by_key = {(option["frames"], option.get("context_frames", 0),
                           _interval_signature(option.get("conflict_used") or [])): option
                          for option in block_options}
                for option in list(block_options):
                    if not budget.tick(phase="variant_frontier", fraction=candidate_index / max(1, len(candidates))):
                        search_limit_reached = True
                        break
                    if _interval_sets_overlap(keys, option["used"]):
                        continue
                    new_frames = option["frames"] + duration
                    new_context = option.get("context_frames", 0) + context_frames([variant])
                    if new_frames > max_target_frames or (context_limit is not None and new_context > context_limit):
                        continue
                    used = list(option["used"]) + keys
                    conflict_used = list(option["conflict_used"]) + conflict_keys
                    candidate = {"frames": new_frames, "context_frames": new_context,
                                 "variants": option["variants"] + [variant], "used": used,
                                 "conflict_used": conflict_used,
                                 "score": option["score"] + float(variant.get("semantic_score") or 0.0) + duration / preferred_target_frames}
                    # The complete source footprint is retained on the option
                    # for the final plan and for within-block overlap checks.
                    # Only the cross-block conflict footprint affects future
                    # compatibility; using the full footprint here needlessly
                    # keeps equivalent states whose intervals can never meet a
                    # later block.
                    key = (new_frames, new_context, _interval_signature(conflict_used))
                    previous = by_key.get(key)
                    if previous is None or candidate["score"] > previous["score"]:
                        by_key[key] = candidate
                if search_limit_reached:
                    break
                if len(by_key) > budget.max_block_options:
                    budget._limit("max_block_options")
                    budget.states_pruned += len(by_key) - budget.max_block_options
                    search_limit_reached = True
                    break
                block_options = sorted(by_key.values(), key=rank)
        else:
            for candidate_index, (duration, keys, conflict_keys, variant) in enumerate(candidates):
                if not budget.tick(phase="variant_frontier", fraction=candidate_index / max(1, len(candidates))):
                    search_limit_reached = True
                    break
                context = context_frames([variant])
                if duration > max_target_frames or (context_limit is not None and context > context_limit):
                    continue
                block_options.append({"frames": duration, "context_frames": context, "variants": [variant], "used": keys,
                                      "conflict_used": conflict_keys,
                                      "score": float(variant.get("semantic_score") or 0.0) + duration / preferred_target_frames})
                if len(block_options) > budget.max_block_options:
                    budget._limit("max_block_options")
                    search_limit_reached = True
                    break
            if search_limit_reached:
                break
            block_options = block_options[1:]
            if not mandatory_block:
                block_options.insert(0, {"frames": 0, "context_frames": 0, "variants": [], "used": [],
                                         "conflict_used": [], "score": 0.0})
        if search_limit_reached:
            break
        if mandatory_block and not block_options:
            missing_required.append(block_id)
        capacity_upper_bound_frames += max((int(option.get("frames") or 0) for option in block_options), default=0)
        next_states = {}
        state_limit_hit = False
        for state in states.values():
            for option in block_options:
                if not budget.tick(phase="solver_search", fraction=(block_number + 0.5) / max(1, len(sequence_ids))):
                    search_limit_reached = True
                    break
                new_frames = state["frames"] + option["frames"]
                new_context_frames = state.get("context_frames", 0) + option.get("context_frames", 0)
                if (new_frames > max_target_frames or
                        (context_limit is not None and new_context_frames > context_limit) or
                        _interval_sets_overlap(option.get("conflict_used") or [], state["used"])):
                    continue
                used = list(state["used"]) + list(option.get("conflict_used") or [])
                candidate = {"frames": new_frames, "context_frames": new_context_frames,
                             "variants": state["variants"] + option["variants"], "used": used,
                             "score": state["score"] + option["score"]}
                key = (new_frames, new_context_frames, _interval_signature(used))
                previous = next_states.get(key)
                if previous is None or candidate["score"] > previous["score"]:
                    next_states[key] = candidate
                    budget.states_generated += 1
                    if len(next_states) > budget.max_states:
                        budget._limit("max_states")
                        budget.states_pruned += len(next_states) - budget.max_states
                        state_limit_hit = True
                        search_limit_reached = True
                        break
            if search_limit_reached:
                break
        if search_limit_reached:
            break
        ordered = sorted(next_states.values(), key=rank)
        max_reachable_frames = max(max_reachable_frames, max((state["frames"] for state in ordered), default=0))
        exact = [state for state in ordered
                 if min_target_frames <= state["frames"] <= max_target_frames]
        states = {(_state["frames"], _state.get("context_frames", 0), _interval_signature(_state["used"])): _state
                  for _state in exact}
        remaining = max(0, max(1, int(beam_width)) - len(states))
        for state in ordered:
            key = (state["frames"], state.get("context_frames", 0), _interval_signature(state["used"]))
            if key in states:
                continue
            if remaining <= 0:
                break
            states[key] = state
            remaining -= 1
    search_limit_reached = bool(search_limit_reached or budget.limit_reached)
    acceptable = [state for state in states.values()
                  if min_target_frames <= state["frames"] <= max_target_frames]
    best = max(acceptable, key=lambda item: (item["score"],
                                              -abs(item["frames"] - preferred_target_frames),
                                              item["frames"])) if acceptable else None
    if best is None:
        best = max(states.values(), key=lambda item: (item["frames"], item["score"])) if states else None
    variant_counts = {"before_pruning": sum(int(row.get("variants_before_pruning") or 0)
                                             for row in block_variants or [] if isinstance(row, dict)),
                      "after_pruning": sum(int(row.get("variants_after_pruning") or len(row.get("variants") or []))
                                            for row in block_variants or [] if isinstance(row, dict))}
    if best is None:
        return {"version": "stage6d-semantic-timeline-1", "status": "BLOCKED", "target_frames": target_frames,
                "preferred_target_frames": preferred_target_frames,
                "min_target_frames": min_target_frames, "max_target_frames": max_target_frames,
                "total_frames": 0, "errors": ["search_limit_reached" if search_limit_reached else "no_verified_block_variant"],
                "selected_block_ids": [], "source_intervals": [], "full_dialogue_text": [],
                "required_dialogue_unit_ids": [],
                "reachability_status": "SEARCH_LIMIT_REACHED" if search_limit_reached else "SEARCH_EXHAUSTED",
                "search_status": "SEARCH_LIMIT_REACHED" if search_limit_reached else "SEARCH_EXHAUSTED",
                "search_resource": (budget.report().get("limit_reasons") or [None])[0],
                "max_reachable_frames": 0, "variant_counts": variant_counts,
                "context_limit_frames": context_limit, "duration_scale": duration_scale,
                "search_limit_reached": search_limit_reached,
                "conflict_index": conflict_index_report,
                "search_budget": budget.report()}
    selected_variants = best["variants"]
    intervals, seen = [], set()
    selected_blocks, dialogue_text, required_units, transition_reasons = [], [], [], []
    for variant in selected_variants:
        block_id = str(variant.get("block_id") or "")
        sequence_row = sequence_rows.get(block_id) or {}
        selected_blocks.append(block_id)
        required_units.extend(str(value) for value in variant.get("required_dialogue_unit_ids") or [])
        dialogue_text.extend(str(value) for value in variant.get("full_dialogue_text") or [] if str(value).strip())
        transition_reasons.append(reasons.get(block_id, ""))
        variant_intervals = list(variant.get("source_intervals") or [])
        source_duration_frames = int(variant.get("duration_frames") or 0)
        variant_frames = _scaled_variant_frames(variant, duration_scale, fps)
        interval_lengths = [max(0.0, _interval_seconds(interval)) for interval in variant_intervals]
        interval_total = sum(interval_lengths)
        # A variant's duration is frame-quantized by the solver. Preserve
        # that exact allocation when it is expanded into montage segments;
        # independently rounding each source interval can lose a frame at
        # every visual cut.
        allocated_frames = []
        if variant_frames > 0 and interval_total > 0:
            allocated_frames = []
            cumulative = 0.0
            previous_boundary = 0
            for index, length in enumerate(interval_lengths):
                cumulative += length
                # The variant-level frame count is authoritative.  Do not
                # add a per-interval ceil/round reserve: that can make the
                # expanded intervals exceed the DP state and later force the
                # montage layer to trim the final dialogue unit.
                boundary = (variant_frames if index == len(interval_lengths) - 1 else
                            int(round(cumulative * float(fps) * duration_scale)))
                boundary = max(previous_boundary, min(variant_frames, boundary))
                allocated_frames.append(boundary - previous_boundary)
                previous_boundary = boundary
        else:
            allocated_frames = [0 for _length in interval_lengths]
        for interval_index, interval in enumerate(variant_intervals):
            key = (str(interval.get("parent_shot_id") or _base_source_id(interval.get("source_id"))),
                   round(float(interval.get("source_in") or 0), 3), round(float(interval.get("source_out") or 0), 3))
            if key in seen:
                continue
            if _interval_sets_overlap(intervals, [interval]):
                source_overlap_error = True
                continue
            seen.add(key)
            item = dict(interval)
            item.update({"semantic_block_id": block_id, "variant_id": variant.get("variant_id"),
                         "source_duration_frames": int(round(interval_lengths[interval_index] * float(fps)))
                         if interval_index < len(interval_lengths) else 0,
                         "output_duration_frames": int(allocated_frames[interval_index]) if interval_index < len(allocated_frames) else 0,
                         "transition_reason": transition_reasons[-1],
                         "required_dialogue_unit_ids": [str(value) for value in variant.get("required_dialogue_unit_ids") or []],
                         "phase": str(sequence_row.get("phase") or ""),
                         "visual_role": normalize_visual_role(sequence_row.get("visual_role"), sequence_row.get("phase")),
                         "director_required": bool(sequence_row.get("director_required") or sequence_row.get("required")),
                         "capacity_fallback": bool(sequence_row.get("capacity_fallback"))})
            intervals.append(item)
    errors = ["missing_required_block_variant:" + block_id for block_id in missing_required]
    if source_overlap_error:
        errors.append("source_interval_overlap")
    within_range = min_target_frames <= best["frames"] <= max_target_frames
    feasible_after_limit = bool(search_limit_reached and within_range and not source_overlap_error and not missing_required)
    if search_limit_reached and not feasible_after_limit and "search_limit_reached" not in errors:
        errors.append("search_limit_reached")
    if not within_range and not search_limit_reached:
        if capacity_upper_bound_frames < min_target_frames:
            errors.append("insufficient_verified_material")
        else:
            errors.append("search_exhausted")
    if ((director_sequence or {}).get("rows") or (director_sequence or {}).get("transition_reasons")) and any(not value for value in transition_reasons[1:]):
        errors.append("transition_reasoning_missing")
    reachability_status = ("FEASIBLE" if within_range and not source_overlap_error and not missing_required else
                           "SEARCH_LIMIT_REACHED" if search_limit_reached else
                           "INSUFFICIENT_VERIFIED_MATERIAL" if missing_required or capacity_upper_bound_frames < min_target_frames else
                           "SEARCH_EXHAUSTED")
    search_status = ("SEARCH_LIMIT_REACHED_AFTER_FEASIBLE" if feasible_after_limit else
                     "SEARCH_LIMIT_REACHED" if search_limit_reached else "SEARCH_EXHAUSTED")
    selected_context_frames = int(best.get("context_frames", 0))
    selected_target_frames = int(best["frames"] - selected_context_frames)
    accounting_report = {}
    if context_limit is not None:
        totals = {key: sum(accounting(variant)[key] for variant in selected_variants)
                  for key in ("target", "context", "unknown", "remainder")}
        selected_target_frames = totals["target"]
        if (totals["context"] != selected_context_frames or sum(totals.values()) != best["frames"] or
                totals["unknown"] or totals["remainder"] or totals["context"] > context_limit):
            errors.append("context_accounting_inconsistent")
        accounting_report = {"frame_accounting_method": "interval_cumulative_quantization_v1",
                             "unknown_frames": totals["unknown"], "remainder_frames": totals["remainder"],
                             "unfilled_target_frames": max(0, preferred_target_frames - int(best["frames"]))}
    return {"version": "stage6d-semantic-timeline-1", "status": "PASS" if not errors else "BLOCKED",
            "target_frames": target_frames, "preferred_target_frames": preferred_target_frames,
            "min_target_frames": min_target_frames, "max_target_frames": max_target_frames,
            "fps": fps, "duration_scale": duration_scale,
            "total_frames": int(best["frames"]),
            "target_identity_frames": selected_target_frames, "context_frames": selected_context_frames,
            **accounting_report, "context_limit_frames": context_limit,
            "max_reachable_frames": int(max(max_reachable_frames, best["frames"])),
            "total_seconds": round(best["frames"] / float(fps), 3), "selected_block_ids": selected_blocks,
            "selected_variant_ids": [str(row.get("variant_id")) for row in selected_variants],
            "source_intervals": intervals, "required_dialogue_unit_ids": list(dict.fromkeys(required_units)),
            "full_dialogue_text": dialogue_text, "transition_reasons": transition_reasons,
            "errors": errors, "reachability_status": reachability_status,
            "search_status": search_status,
            "search_resource": (budget.report().get("limit_reasons") or [None])[0],
            "search_limit_reached": search_limit_reached,
            "capacity_upper_bound_frames": int(capacity_upper_bound_frames), "variant_counts": variant_counts,
            "conflict_index": conflict_index_report,
            "search_budget": budget.report(),
             "method": "bounded incremental semantic block DP; deduplicated interval-union conflict index"}


def fast_connected_episode_variants(blocks, scenes, fps=30):
    """Build one bounded, whole-unit variant for each connected source block.

    This is deliberately independent from :func:`block_capacity_variants`.
    The normal capacity builder explores every connected interval window, which
    is useful for optimisation but is not an acceptable production gate when a
    source-backed conversation already has a complete, renderable episode.
    This path only admits the block's own source intervals and never invents a
    crop, a dialogue boundary, or a duplicate source interval.
    """
    by_scene = {str(row.get("id")): row for row in scenes or []
                if isinstance(row, dict) and row.get("id")}
    grouped = []
    rejected = []
    for block in blocks or []:
        if not isinstance(block, dict) or not block.get("id"):
            continue
        block_id = str(block.get("id"))
        intervals = []
        for interval_index, raw in enumerate(block.get("source_intervals") or []):
            if not isinstance(raw, dict):
                continue
            source_id = str(raw.get("source_id") or raw.get("id") or "")
            if not source_id:
                continue
            scene = by_scene.get(source_id) or {}
            try:
                left = float(raw.get("source_in", raw.get("start", scene.get("start", 0))) or 0)
                right = float(raw.get("source_out", raw.get("end", scene.get("end", left))) or left)
                scene_left = float(scene.get("start", left) or left)
                scene_right = float(scene.get("end", right) or right)
            except (TypeError, ValueError):
                continue
            left, right = max(left, scene_left), min(right, scene_right)
            if right <= left + 0.001:
                continue
            # A source scene may contain several complete dialogue units.  The
            # render plan needs a unique segment identity for each bounded
            # occurrence, while provenance and overlap checks must continue to
            # use the immutable parent scene id.  This mirrors the existing
            # local-story candidate convention and prevents the technical
            # duplicate-shot gate from confusing two distinct intervals with a
            # repeated clip.
            render_id = f"{source_id}::story-{block_id}-{interval_index}"
            row = dict(raw)
            row.update({"source_id": render_id, "parent_shot_id": source_id,
                        "source_in": round(left, 3), "source_out": round(right, 3),
                        "start": round(left, 3), "end": round(right, 3),
                        "anchor_class": str(raw.get("anchor_class") or "story_visual_subject"),
                        "identity_evidence": raw.get("identity_evidence") or
                            {"status": "not_confirmed", "identity_credited": False,
                             "source": "fast_connected_episode"},
                        "crop_evidence": raw.get("crop_evidence") or
                            {"status": "not_required", "source": "cinematic_story"},
                        "dialogue_boundary_evidence": raw.get("dialogue_boundary_evidence") or
                            {"status": "source_bound_complete_unit",
                             "source": "canonical_complete_dialogue_unit"}})
            intervals.append(row)
        intervals.sort(key=lambda row: (row["source_in"], row["source_out"], row["source_id"]))
        if not intervals:
            rejected.append({"block_id": block_id, "reason": "no_valid_source_interval"})
            continue
        if any(_source_intervals_overlap(left, right) for index, left in enumerate(intervals)
               for right in intervals[index + 1:]):
            rejected.append({"block_id": block_id, "reason": "source_interval_overlap"})
            continue
        units = [unit for unit in block.get("dialogue_units") or []
                 if isinstance(unit, dict) and unit.get("complete") and unit.get("id")]
        missing_units = []
        for unit in units:
            try:
                unit_left = float(unit.get("start") or 0)
                unit_right = float(unit.get("end") or unit_left)
            except (TypeError, ValueError):
                missing_units.append(str(unit.get("id")))
                continue
            if not _union_covers([(row["source_in"], row["source_out"]) for row in intervals],
                                 unit_left, unit_right, tolerance=0.0001):
                missing_units.append(str(unit.get("id")))
        if missing_units:
            rejected.append({"block_id": block_id, "reason": "complete_unit_not_covered",
                             "dialogue_unit_ids": missing_units})
            continue
        duration = _interval_union_seconds(intervals)
        required = [str(unit.get("id")) for unit in units]
        variant = {
            "variant_id": f"{block_id}:fast-connected-001",
            "block_id": block_id,
            "source_intervals": intervals,
            "duration": round(duration, 3),
            "duration_frames": (int(math.ceil(duration * float(fps) - 1e-6))
                                 if required else int(round(duration * float(fps)))),
            "required_dialogue_unit_ids": required,
            "variant_kind": "dialogue_block" if required else "visual_interlude",
            "complete_dialogue_atomic": bool(required),
            "dialogue_continuity": {"status": "PASS" if required else "NOT_APPLICABLE",
                                     "unit_ids": required,
                                     "reason": "one source-connected interval set per canonical block"},
            "dialogue_exclusion_evidence": {"status": "PASS" if not required else "NOT_APPLICABLE",
                                             "reason": "source-backed connected episode"},
            "crop_evidence": {"status": "NOT_REQUIRED", "source": "cinematic_story"},
            "identity_evidence": {"status": "NOT_CONFIRMED", "identity_credited": False,
                                   "source": "cinematic_story_visual_role"},
            "anchor_classes": sorted({str(row.get("anchor_class") or "story_visual_subject")
                                       for row in intervals}),
            "identity_credited": False,
            "story_visual_quality": {"score": 0.0, "source": "fast_connected_episode"},
            "dialogue_boundary_evidence": {"status": "PASS" if required else "NOT_APPLICABLE",
                                             "source": "canonical_complete_dialogue_unit"},
            "allowed_edit_boundaries": sorted({value for row in intervals
                                                for value in (row["source_in"], row["source_out"])}),
            "allowed_transitions": ["hard_cut", "natural_pause"],
            "semantic_relevance": str(block.get("action_or_emotion") or
                                       block.get("block_type") or "source-backed semantic block"),
            "dramaturgical_function": str(block.get("dramaturgical_function") or
                                           "source-backed connected episode"),
            "full_dialogue_text": [str(unit.get("text") or "") for unit in units],
            "eligible": True,
            "fast_fallback": True,
        }
        grouped.append({"block_id": block_id, "block_type": block.get("block_type"),
                        "required_dialogue_unit_ids": required, "variants": [variant],
                        "capacity_seconds": round(duration, 3), "checked_interval_count": len(intervals),
                        "variants_before_pruning": 1, "variants_after_pruning": 1,
                        "fast_fallback": True})
    return grouped, rejected


def fast_connected_episode_plan(blocks, director_sequence, target_frames, fps=30,
                                duration_scale=1.0, preferred_target_frames=None,
                                min_target_frames=None, max_target_frames=None,
                                limits=None, cancel=None, progress=None):
    """Plan one complete connected episode with predictable bounded work."""
    grouped, rejected = fast_connected_episode_variants(blocks, [], fps=fps)
    # ``blocks`` contain the source intervals already clipped to the source
    # scene bounds.  The empty scene list above is intentional: this fallback
    # must not rescan or regenerate the full approved interval table.
    budget = SearchBudget(limits=limits or {
        "wall_clock_seconds": 8.0, "max_states": 512,
        "max_combinations": 10000, "max_block_options": 128,
        "max_variants_per_block": 4,
    }, cancel=cancel, progress=progress)
    result = solve_semantic_timeline(
        grouped, director_sequence, target_frames, fps=fps, beam_width=64,
        budget=budget, duration_scale=duration_scale,
        preferred_target_frames=preferred_target_frames,
        min_target_frames=min_target_frames, max_target_frames=max_target_frames)
    result["method"] = "fast_connected_episode_sliding_window_v1"
    result["algorithm_version"] = "cinematic-fast-connected-episode-1"
    result["fast_fallback"] = True
    result["candidate_rejections"] = rejected
    result["candidate_count"] = len(grouped)
    result["block_variants"] = grouped
    return result


def director_sequence(notes, blocks):
    """Validate and normalize a Director V3 sequence by source-backed block ID."""
    known = {str(block.get("id")): block for block in blocks or []}
    by_event = {str(block.get("source_event_id")): block for block in blocks or []}
    raw = notes.get("sequence") if isinstance(notes, dict) else None
    if not isinstance(raw, list):
        raw = notes.get("director_sequence") if isinstance(notes, dict) else None
    rows, seen = [], set()
    for item in raw or []:
        if isinstance(item, dict):
            block_id = str(item.get("block_id") or item.get("semantic_block_id") or "")
            if not block_id:
                block_id = str(item.get("source_event_id") or item.get("event_id") or "")
            reason = str(item.get("reason") or "")[:300]
            transition_reason = str(item.get("transition_reason") or item.get("transition") or "")[:300]
            phase = str(item.get("phase") or "")[:40]
            visual_role = normalize_visual_role(item.get("visual_role"), phase) if isinstance(item, dict) else ""
        else:
            block_id, reason, transition_reason, phase, visual_role = str(item), "", "", "", ""
        block_id = str(by_event.get(block_id, {}).get("id") or block_id)
        if block_id not in known or block_id in seen:
            continue
        seen.add(block_id)
        rows.append({"block_id": block_id, "reason": reason, "transition_reason": transition_reason, "phase": phase,
                     "visual_role": visual_role,
                     "required_dialogue_unit_ids": [str(x) for x in item.get("required_dialogue_unit_ids", [])]
                     if isinstance(item, dict) and isinstance(item.get("required_dialogue_unit_ids"), list) else [],
                     "allowed_visual_interludes": [str(x) for x in item.get("allowed_visual_interludes", [])]
                     if isinstance(item, dict) and isinstance(item.get("allowed_visual_interludes"), list) else []})
    if not rows:
        return {"status": "NOT_AVAILABLE", "block_ids": [], "rows": [], "transition_reasons": [],
                "errors": ["director_sequence_missing"]}
    reasons = [row["transition_reason"] for row in rows]
    errors = []
    if len(rows) > 1:
        errors.extend("transition_reasoning_missing" for reason in reasons if not reason)
    return {"status": "PASS" if not errors else "FAIL", "block_ids": [row["block_id"] for row in rows],
            "rows": rows, "transition_reasons": reasons, "errors": errors}


def _selected_block_ids(plan):
    out = []
    for segment in plan.get("segments") or []:
        block_id = str(segment.get("semantic_block_id") or "")
        if block_id and block_id not in out:
            out.append(block_id)
    return out


def _base_source_id(value):
    value = str(value or "").split("::sub-", 1)[0]
    # Local Story candidates carry a deterministic unit suffix after the
    # immutable scene id.  Conflict and membership checks must compare that
    # parent scene, not mistake a planner-owned suffix for a new source shot.
    return value.split("::story-", 1)[0]


def _segment_belongs_to_block(segment, block):
    source_id = _base_source_id(segment.get("source_id"))
    event_id = str(segment.get("event_id") or "")
    block_event_ids = {str(value) for value in (block.get("source_event_ids") or [block.get("source_event_id")]) if value}
    if event_id and event_id not in block_event_ids:
        return False
    intervals = block.get("source_intervals") or []
    try:
        left = float(segment.get("source_in") or 0)
        right = float(segment.get("source_out") or 0)
    except (TypeError, ValueError):
        return False
    matching_ranges = []
    for interval in intervals:
        try:
            i_left = float(interval.get("start") or 0)
            i_right = float(interval.get("end") or 0)
        except (TypeError, ValueError):
            return False
        source_matches = _base_source_id(interval.get("source_id")) == source_id
        if (source_matches or event_id) and i_right > i_left:
            matching_ranges.append((i_left, i_right))
    # One render segment may intentionally span contiguous source visual
    # intervals from the same complete utterance. Membership is therefore
    # checked against their union, not only against the first scene row.
    return bool(right > left and matching_ranges and _union_covers(matching_ranges, left, right, tolerance=0.06))


def _union_covers(ranges, start, end, tolerance=0.05):
    covered = float(start)
    for left, right in sorted((float(a), float(b)) for a, b in ranges if float(b) > float(a)):
        if left > covered + tolerance:
            break
        covered = max(covered, right)
    return covered >= float(end) - tolerance


def _word_key(word):
    return (str(word.get("word_id") or ""), str(word.get("w") or "").strip().lower(),
            round(float(word.get("source_s", word.get("s", 0)) or 0), 3),
            round(float(word.get("source_e", word.get("e", 0)) or 0), 3))


def _caption_word_present(unit_word, retained_words, allow_source_bound_recheck=False):
    """Match saved semantic words to canonical speech evidence.

    A canonical speech index may clip a word at a recovered scene boundary or
    realign its end by a few frames.  That is still the same source-backed
    word; requiring the historical window ``word_id`` and exact endpoints
    would reject valid legacy responses. Text and a tight source-time match
    remain mandatory, except for an explicitly provenance-checked bounded
    Story recheck word that overlaps the same source interval.
    """
    if _word_key(unit_word) in {_word_key(word) for word in retained_words}:
        return True
    text = normalised_text(unit_word.get("w"))
    if not text:
        return False
    try:
        start = float(unit_word.get("source_s", unit_word.get("s")))
        end = float(unit_word.get("source_e", unit_word.get("e")))
    except (TypeError, ValueError):
        return False
    for word in retained_words:
        if allow_source_bound_recheck and word.get("source_bound_recheck"):
            try:
                other_start = float(word.get("source_s", word.get("s")))
                other_end = float(word.get("source_e", word.get("e")))
            except (TypeError, ValueError):
                continue
            overlap = min(end, other_end) - max(start, other_start)
            if overlap > 0.02:
                return True
        if normalised_text(word.get("w")) != text:
            continue
        try:
            other_start = float(word.get("source_s", word.get("s")))
            other_end = float(word.get("source_e", word.get("e")))
        except (TypeError, ValueError):
            continue
        overlap = min(end, other_end) - max(start, other_start)
        if overlap > 0.02 and abs(start - other_start) <= 0.12 and abs(end - other_end) <= 0.12:
            return True
    return False


def semantic_quality_report(plan):
    """Independently verify source-backed semantic ordering and boundaries."""
    blocks = plan.get("semantic_blocks") or []
    if not blocks:
        return {"status": "NOT_APPLICABLE", "checks": {}, "errors": []}
    known = {str(block.get("id")): block for block in blocks}
    sequence = plan.get("director_sequence") or {}
    original_sequence = plan.get("director_sequence_original") or sequence
    selected = _selected_block_ids(plan)
    sequence_ids = [str(x) for x in sequence.get("block_ids") or [] if str(x) in known]
    original_sequence_ids = [str(x) for x in original_sequence.get("block_ids") or [] if str(x) in known]
    segment_block_ids = [str(row.get("semantic_block_id") or "") for row in plan.get("segments") or []
                         if str(row.get("semantic_block_id") or "")]
    collapsed_segment_block_ids = []
    for block_id in segment_block_ids:
        if not collapsed_segment_block_ids or collapsed_segment_block_ids[-1] != block_id:
            collapsed_segment_block_ids.append(block_id)
    sequence_subset = [block_id for block_id in sequence_ids if block_id in selected]
    selected_sequence_order = [block_id for block_id in selected if block_id in sequence_ids]
    required_sequence = [str(row.get("block_id")) for row in (original_sequence.get("rows") or sequence.get("rows") or [])
                         if isinstance(row, dict) and (row.get("required_dialogue_unit_ids") or row.get("required") or
                                                       row.get("director_required"))]
    actual_rank = [sequence_ids.index(block_id) for block_id in collapsed_segment_block_ids if block_id in sequence_ids]
    block_membership = all(_segment_belongs_to_block(segment, known.get(str(segment.get("semantic_block_id") or ""), {}))
                           for segment in plan.get("segments") or [])
    sequence_rows = sequence.get("rows") or []
    transition_values = [str(value or "") for value in sequence.get("transition_reasons") or []]
    if not transition_values and sequence_rows:
        transition_values = [str(row.get("transition_reason") or "") for row in sequence_rows]
    local_story = str(plan.get("semantic_status") or "") == "local_conversation"
    local_sequence = local_story or str(plan.get("semantic_status") or "") == "local_visual"
    if local_sequence:
        director_order_applied = bool(sequence_ids) and all(block_id in sequence_ids for block_id in selected) and \
            selected_sequence_order == selected and \
            collapsed_segment_block_ids == list(dict.fromkeys(collapsed_segment_block_ids)) and \
            all(left <= right for left, right in zip(actual_rank, actual_rank[1:]))
    else:
        director_order_applied = bool(sequence_ids) and all(block_id in sequence_ids for block_id in selected) and \
            selected_sequence_order == selected and \
            collapsed_segment_block_ids == list(dict.fromkeys(collapsed_segment_block_ids)) and \
            all(left <= right for left, right in zip(actual_rank, actual_rank[1:])) and \
            all(block_id in selected for block_id in required_sequence) and \
            all(block_id in selected for block_id in original_sequence_ids)
    checks = {
        "semantic_blocks_present": bool(blocks),
        "source_intervals_connected": all(bool(block.get("source_connected")) and isinstance(block.get("source_intervals"), list)
                                           and all(float(row.get("end") or 0) > float(row.get("start") or 0)
                                                   for row in block.get("source_intervals") or []) for block in blocks),
        "director_order_applied": director_order_applied,
        "transition_reasoning": len(collapsed_segment_block_ids) <= 1 or
                               len(transition_values) >= len(collapsed_segment_block_ids) - 1 and
                               all(value.strip() for value in transition_values[:len(collapsed_segment_block_ids) - 1]),
        "no_irrelevant_scenes": bool(segment_block_ids) and block_membership,
        "dialogue_boundary_integrity": True,
        "caption_coverage": True,
    }
    units = {str(unit.get("id")): unit for unit in plan.get("semantic_dialogue_units") or []}
    selected_segments = plan.get("segments") or []
    semantic_timeline = plan.get("semantic_timeline") or {}
    selected_unit_ids = {str(unit_id) for unit_id in (semantic_timeline.get("required_dialogue_unit_ids") or [])}
    for block_id in selected:
        block = known[block_id]
        for unit_id in block.get("required_dialogue_unit_ids") or []:
            if local_story and selected_unit_ids and str(unit_id) not in selected_unit_ids:
                continue
            unit = units.get(str(unit_id))
            if not unit:
                checks["dialogue_boundary_integrity"] = False
                continue
            start, end = float(unit.get("start") or 0), float(unit.get("end") or 0)
            ranges = [(float(row.get("source_in") or 0), float(row.get("source_out") or 0))
                      for row in selected_segments if str(row.get("semantic_block_id") or "") == block_id]
            if not _union_covers(ranges, start, end):
                checks["dialogue_boundary_integrity"] = False
    selected_ranges = [(float(row.get("source_in") or 0), float(row.get("source_out") or 0))
                       for row in selected_segments]
    for unit in units.values():
        if not selected_ranges:
            continue
        start, end = float(unit.get("start") or 0), float(unit.get("end") or 0)
        overlap = any(min(right, end) - max(left, start) > 0.05 for left, right in selected_ranges)
        if overlap and (not unit.get("complete") or not _union_covers(selected_ranges, start, end)):
            checks["dialogue_boundary_integrity"] = False
            break
    timeline = plan.get("retained_dialogue_timeline") or {}
    caption_recheck_active = ((plan.get("caption_source_bound_recheck") or {}).get("status") == "APPLIED")
    if timeline and any(block.get("required_dialogue_unit_ids") for block in known.values() if block.get("id") in selected):
        retained_words = list(timeline.get("words") or [])
        for block_id in selected:
            for unit_id in known[block_id].get("required_dialogue_unit_ids") or []:
                if local_story and selected_unit_ids and str(unit_id) not in selected_unit_ids:
                    continue
                unit = units.get(str(unit_id))
                if unit and any(not _caption_word_present(word, retained_words, caption_recheck_active)
                                for word in unit.get("words") or []):
                    checks["caption_coverage"] = False
    # A complete unit must be represented by complete source words even when
    # it was not marked required by the Director. Exact timestamp/word keys
    # avoid accepting a coincidental substring from another caption.
    if timeline:
        retained_words = list(timeline.get("words") or [])
        for unit in units.values():
            if unit.get("complete") and any(not _caption_word_present(word, retained_words, caption_recheck_active)
                                             for word in unit.get("words") or []):
                if any(min(float(row.get("source_out") or 0), float(unit.get("end") or 0)) -
                       max(float(row.get("source_in") or 0), float(unit.get("start") or 0)) > 0.05
                       for row in selected_segments):
                    checks["caption_coverage"] = False
                    break
    errors = [name for name, value in checks.items() if not value]
    return {"status": "PASS" if not errors else "FAIL", "checks": checks, "errors": errors,
            "selected_block_ids": selected, "director_block_ids": sequence_ids,
            "original_director_block_ids": original_sequence_ids,
            "transition_reasons": sequence.get("transition_reasons") or []}


def capacity_audit(*, scenes, blocks, notes=None, strict_vertical=None, plan=None,
                   semantic_timeline=None, requested_duration=0.0, references=None):
    """Produce a mechanical capacity ladder with explicit losses.

    Every stage is a set of source-backed intervals.  The report intentionally
    does not turn AI scores into proof of identity, crop safety or artistic fit.
    """
    notes = notes if isinstance(notes, dict) else {}
    scenes = [row for row in scenes or [] if isinstance(row, dict)]
    blocks = [row for row in blocks or [] if isinstance(row, dict)]
    strict_vertical = strict_vertical if isinstance(strict_vertical, dict) else {}
    confirmed_ids = {str(row.get("id")) for row in scenes
                     if (row.get("target_subject_evidence") or {}).get("status") == "confirmed"}
    confirmed_ids.update(str(value) for value in notes.get("global_candidate_shot_ids") or [])
    strict_ids = {str(value) for value in strict_vertical.get("accepted_shot_ids") or []}
    by_id = {str(row.get("id")): row for row in scenes}
    incomplete = []
    for block in blocks:
        for unit in block.get("dialogue_units") or []:
            if not unit.get("complete"):
                incomplete.append(unit)

    def seconds(rows):
        return round(sum(max(0.0, float(row.get("end") or row.get("source_out") or 0) -
                          float(row.get("start") or row.get("source_in") or 0)) for row in rows), 3)

    def unique_intervals(rows):
        result = {}
        for row in rows or []:
            bounds = _interval_bounds(row)
            if not bounds:
                continue
            parent = str(row.get("parent_shot_id") or _base_source_id(row.get("id") or row.get("source_id")))
            key = (parent, round(bounds[0], 3), round(bounds[1], 3))
            result.setdefault(key, {"parent_shot_id": parent, "source_in": bounds[0], "source_out": bounds[1]})
        return list(result.values())

    def unique_interval_seconds(rows):
        return round(_interval_union_seconds(unique_intervals(rows)), 3)

    global_rows = [by_id[shot_id] for shot_id in sorted(confirmed_ids) if shot_id in by_id]
    crop_rows = []
    for shot_id in strict_ids:
        if "::sub-" in shot_id:
            base, value = shot_id.split("::sub-", 1)
            try:
                left, right = value.split("-", 1)
                crop_rows.append({"id": shot_id, "start": float(left), "end": float(right), "base_id": base})
            except ValueError:
                continue
        elif shot_id in by_id:
            row = by_id[shot_id]
            crop_rows.append({"id": shot_id, "start": row.get("start"), "end": row.get("end")})
    proven_rows, visual_rows = [], []
    for row in crop_rows:
        left, right = float(row.get("start") or 0), float(row.get("end") or 0)
        overlaps_incomplete = any(min(right, float(unit.get("end") or 0)) -
                                  max(left, float(unit.get("start") or 0)) > 0.02 for unit in incomplete)
        if not overlaps_incomplete:
            proven_rows.append(row)
        if row.get("id", "").find("::sub-") >= 0:
            visual_rows.append(row)
    strict_base_ids = {_base_source_id(value) for value in strict_ids}
    global_unrepresented = [row for row in global_rows if str(row.get("id")) not in strict_base_ids]
    rejected_rows = [row for row in strict_vertical.get("rejected") or [] if isinstance(row, dict)]
    rejection_groups = {}
    for row in rejected_rows:
        source_id = _base_source_id(row.get("source_id"))
        source = by_id.get(source_id) or {}
        reason = str(row.get("reason") or "unspecified strict preflight rejection")
        group = rejection_groups.setdefault(reason, {"reason": reason, "count": 0, "seconds": 0.0, "source_ids": []})
        group["count"] += 1
        group["seconds"] += max(0.0, float(source.get("end") or 0) - float(source.get("start") or 0))
        if source_id and source_id not in group["source_ids"]:
            group["source_ids"].append(source_id)
    interval_audit = [row for row in strict_vertical.get("interval_audit") or [] if isinstance(row, dict)]
    interval_status_counts = {"checked_accepted": 0, "reused_cached": 0, "rejected": 0, "not_checked": 0}
    for row in interval_audit:
        status = str(row.get("status") or "not_checked")
        if status not in interval_status_counts:
            status = "not_checked"
        interval_status_counts[status] += 1
    incomplete_details = [{"id": str(unit.get("id")), "text": unit.get("text"),
                           "start": unit.get("start"), "end": unit.get("end"),
                           "boundary_proof": unit.get("boundary_proof"),
                           "source_shot_ids": unit.get("source_shot_ids") or []}
                          for unit in incomplete]
    sequence = notes.get("director_sequence") if isinstance(notes.get("director_sequence"), dict) else {}
    sequence_ids = [str(value) for value in sequence.get("block_ids") or []]
    thematic_blocks = [block for block in blocks if str(block.get("id")) in set(sequence_ids)]
    plan_capacity = None
    plan_capacity_source = "not_measured"
    if isinstance(plan, dict):
        plan_capacity = (plan.get("timeline_diagnostics") or {}).get("estimated_selection_capacity")
        if plan_capacity is None:
            plan_capacity = plan.get("total_duration")
        if plan_capacity is not None:
            plan_capacity_source = "persisted_plan"
    if plan_capacity is None and isinstance(semantic_timeline, dict):
        total_frames = semantic_timeline.get("total_frames")
        solver_fps = float(semantic_timeline.get("fps") or 30.0)
        if total_frames is not None:
            plan_capacity = round(float(total_frames) / solver_fps, 3)
            plan_capacity_source = "current_semantic_solver_run"
    measured_segments = ((plan or {}).get("segments") if isinstance(plan, dict) else None)
    if measured_segments is None and isinstance(semantic_timeline, dict):
        measured_segments = semantic_timeline.get("source_intervals") or []
    stages = [
        {"name": "global_confirmed_source_shots", "count": len(global_rows), "seconds": seconds(global_rows),
         "reason": "YuNet/SFace or reused source-backed target evidence plus Global Discovery IDs"},
        {"name": "strict_vertical_crop_intervals", "count": len(crop_rows), "seconds": seconds(crop_rows),
         "reason": "strict preflight accepted 9:16 target trajectory"},
        {"name": "dialogue_boundary_proven_intervals", "count": len(proven_rows), "seconds": seconds(proven_rows),
         "reason": "no overlap with unproven source speech; complete utterances remain atomic"},
        {"name": "vad_verified_speech_free_visual_intervals", "count": len(visual_rows), "seconds": seconds(visual_rows),
         "reason": "independent source-audio VAD complement; ASR absence alone is not accepted"},
        {"name": "thematic_semantic_blocks", "count": len(thematic_blocks),
         "seconds": round(sum(float(block.get("duration") or 0) for block in thematic_blocks), 3),
         "reason": "Director-ordered source-backed blocks"},
        {"name": "real_montage_capacity", "count": len(measured_segments or []),
         "seconds": round(float(plan_capacity), 3) if plan_capacity is not None else 0.0,
         "reason": "final planner capacity after identity, crop, speech and block constraints"},
    ]
    losses = []
    for previous, current in zip(stages, stages[1:]):
        loss = max(0.0, float(previous["seconds"]) - float(current["seconds"]))
        losses.append({"from": previous["name"], "to": current["name"], "lost_seconds": round(loss, 3),
                       "reason": current["reason"] if loss > 0 else "no measured loss at this boundary"})
    variant_counts = {}
    if isinstance(semantic_timeline, dict):
        variant_counts = semantic_timeline.get("variant_counts") or {}
    if not variant_counts and isinstance(plan, dict):
        variant_rows = plan.get("semantic_block_capacity_variants") or []
        variant_counts = {"before_pruning": sum(int(row.get("variants_before_pruning") or 0)
                                                 for row in variant_rows if isinstance(row, dict)),
                          "after_pruning": sum(int(row.get("variants_after_pruning") or len(row.get("variants") or []))
                                                for row in variant_rows if isinstance(row, dict))}
    verified_unique = unique_intervals(crop_rows)
    max_reachable_frames = int((semantic_timeline or {}).get("max_reachable_frames") or 0) if isinstance(semantic_timeline, dict) else 0
    capacity_upper_bound_frames = int((semantic_timeline or {}).get("capacity_upper_bound_frames") or 0) \
        if isinstance(semantic_timeline, dict) else 0
    reachability_status = str((semantic_timeline or {}).get("reachability_status") or "INSUFFICIENT_VERIFIED_MATERIAL") \
        if isinstance(semantic_timeline, dict) else "INSUFFICIENT_VERIFIED_MATERIAL"
    candidate_provenance = strict_vertical.get("candidate_pool_provenance") or {}
    reconciliation = {
        "unique_parent_shots": len({str(row.get("parent_shot_id") or _base_source_id(row.get("id"))) for row in verified_unique}),
        "unique_source_intervals": len(verified_unique),
        "confirmed_duration_without_double_count_seconds": unique_interval_seconds(crop_rows),
        "variants_before_pruning": int(variant_counts.get("before_pruning") or 0),
        "variants_after_pruning": int(variant_counts.get("after_pruning") or 0),
        "max_reachable_frames": max_reachable_frames,
        "max_reachable_seconds": round(max_reachable_frames / 30.0, 3),
        "capacity_upper_bound_frames": capacity_upper_bound_frames,
        "capacity_upper_bound_seconds": round(capacity_upper_bound_frames / 30.0, 3),
        "target_frames": int(round(float(requested_duration or 0) * 30)),
        "exact_target_reachable": reachability_status == "FEASIBLE",
        "reachability_status": reachability_status,
        "global_candidate_shot_count": int(candidate_provenance.get("global_candidate_count") or
                                             len(notes.get("global_candidate_shot_ids") or [])),
        "reused_cached_record_count": int(interval_status_counts.get("reused_cached") or 0),
        "unit_explanation": "global_candidate_shot_count counts unique parent-shot candidates; reused_cached_record_count counts interval-audit cache records, including derived/sub intervals and repeated audit entries, not distinct shots",
    }
    return {"version": "stage6d-capacity-audit-1", "requested_duration_seconds": round(float(requested_duration or 0), 3),
            "references": list(references or []), "stages": stages, "losses": losses,
            "incomplete_dialogue_unit_ids": [str(unit.get("id")) for unit in incomplete],
            "incomplete_dialogue_units": incomplete_details,
            "strict_vertical_rejections": list(rejection_groups.values()),
            "interval_diagnostics": {
                "global_confirmed_not_in_strict_ids": [str(row.get("id")) for row in global_unrepresented],
                "global_confirmed_not_in_strict_count": len(global_unrepresented),
                "global_confirmed_not_in_strict_seconds": seconds(global_unrepresented),
                "strict_rejected_count": len(rejected_rows),
                "strict_rejected_seconds": round(sum(float(row.get("seconds") or 0) for row in rejection_groups.values()), 3),
                "safe_visual_interval_count": len(visual_rows),
                "safe_visual_interval_seconds": seconds(visual_rows),
            },
            "interval_audit": interval_audit,
            "interval_status_counts": interval_status_counts,
            "reconciliation": reconciliation,
            "final_montage_capacity": {"seconds": round(float(plan_capacity), 3) if plan_capacity is not None else None,
                                        "frames": int((semantic_timeline or {}).get("total_frames") or 0)
                                        if isinstance(semantic_timeline, dict) else None,
                                        "provenance": plan_capacity_source},
            "status": "PASS" if plan_capacity is not None and float(plan_capacity) >= float(requested_duration or 0) - 0.067 else "BLOCKED",
            "method": "source-backed interval ladder; diagnostic only until independent visual/listening/user review"}
