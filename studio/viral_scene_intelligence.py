"""Bounded editorial preferences; never a quality gate or a retention forecast."""
from __future__ import annotations

import math
import re

VERSION = "viral-scene-intelligence-v1"
_CONTINUATION = re.compile(r"^(?:и|но|а|поэтому|так что|потому что|ведь|and|but|so|because)\b", re.I)
_UNKNOWN = re.compile(r"<unk>|\ufffd|\[(?:inaudible|noise)\]", re.I)
_PAIRS = (("question", "reveal"), ("expectation", "turn"),
          ("turn", "reaction"), ("reveal", "reaction"), ("dilemma", "reveal"))


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _bounds(row, a="start", b="end"):
    if not isinstance(row, dict):
        return None
    left, right = _number(row.get(a)), _number(row.get(b))
    return (left, right) if left is not None and right is not None and 0 <= left < right else None


def evidence(unit, assess_dialogue):
    """Use complete canonical dialogue only; missing ASR is unknown."""
    bounds = _bounds(unit)
    if not bounds or unit.get("complete") is not True or not unit.get("id"):
        return None
    text = unit.get("text")
    if not isinstance(text, str) or not text.strip() or _UNKNOWN.search(text):
        return None
    cues = set(assess_dialogue([text]).get("cues") or [])
    return {"id": str(unit["id"]), "start": bounds[0], "end": bounds[1],
            "cues": cues, "continuation": bool(_CONTINUATION.match(text.strip())),
            "question_end": text.rstrip().endswith(("?", "？"))}


def index_units(blocks, assess_dialogue):
    indexed = {}
    for block in blocks or []:
        if not isinstance(block, dict):
            continue
        for unit in block.get("dialogue_units") or []:
            if not isinstance(unit, dict) or not unit.get("id"):
                continue
            key = str(unit["id"])
            if key not in indexed:
                indexed[key] = evidence(unit, assess_dialogue)
    return indexed


def assess_window(units, indexed, start, end, *, clock="source"):
    """Evaluate cue timing, not cue count. No inference of actual humor or views."""
    start, end = _number(start), _number(end)
    unknown = {"version": VERSION, "status": "UNKNOWN", "score": None,
               "clock": clock, "provenance": "local_editorial_heuristic",
               "retention_measured": False, "artistic_acceptance": "NOT_RUN"}
    if start is None or end is None or end <= start:
        return unknown
    ids = {str(unit.get("id")) for unit in units or [] if isinstance(unit, dict) and unit.get("id")}
    rows = sorted((indexed[key] for key in ids if indexed.get(key) and
                   start - .001 <= indexed[key]["start"] < indexed[key]["end"] <= end + .001),
                  key=lambda row: (row["start"], row["end"], row["id"]))
    if len(rows) < 3 or len(rows) / max(1, len(ids)) < .6:
        return {**unknown, "evidence_count": len(rows), "unit_count": len(ids)}
    span = end - start
    early = [row for row in rows if row["start"] - start <= 3.0 and
             row["cues"] & {"question", "expectation", "turn", "reveal"}]
    first_cue = early[0] if early else None
    # Each ordered pair must use distinct, non-overlapping canonical units.
    # A reaction, profanity or repeated question alone is not a punchline.
    pairs = []
    previous = {}
    for row in rows:
        for setup, payoff in _PAIRS:
            anchor = previous.get(setup)
            if anchor and payoff in row["cues"] and anchor["end"] <= row["start"] + .001:
                pairs.append((anchor, row, setup + "_" + payoff))
        for cue in row["cues"]:
            previous[cue] = row
    terminal = [pair for pair in pairs if pair[1]["end"] >= start + span * .60]
    payoff = terminal[-1] if terminal else None
    gap = max([max(0., rows[0]["start"] - start), max(0., end - rows[-1]["end"])] +
              [max(0., b["start"] - a["end"]) for a, b in zip(rows, rows[1:])])
    dimensions = {
        "hook": 75 if first_cue else 40,
        "payoff": 80 if payoff else (55 if pairs else 40),
        "context_independence_proxy": 35 if rows[0]["continuation"] else 60,
        "closure_proxy": 35 if rows[-1]["question_end"] else (75 if payoff else 55),
        "pacing_proxy": max(30., 70. - max(0., gap - 2.) * 7.),
    }
    score = sum(dimensions[k] * w for k, w in (("hook", .25), ("payoff", .30),
                ("context_independence_proxy", .20), ("closure_proxy", .15), ("pacing_proxy", .10)))
    return {**unknown, "status": "HEURISTIC", "score": round(score, 4), "dimensions": dimensions,
            "evidence_count": len(rows), "unit_count": len(ids),
            "hook_unit_id": first_cue["id"] if first_cue else None,
            "hook_offset_seconds": round(first_cue["start"] - start, 3) if first_cue else None,
            "payoff_unit_id": payoff[1]["id"] if payoff else None,
            "setup_unit_id": payoff[0]["id"] if payoff else None,
            "ordered_pattern": payoff[2] if payoff else None,
            "max_dialogue_gap_seconds": round(gap, 3),
            "comedy_status": "NOT_VERIFIED", "context_status": "NOT_VERIFIED"}


def ranking_delta(report, *, scale=1.0):
    value = _number(report.get("score")) if isinstance(report, dict) and report.get("version") == VERSION else None
    if value is None or not 0 <= value <= 100:
        return 0.0
    return max(-1., min(1., (value - 50.) / 25.)) * scale


def output_report(plan, assess_dialogue):
    """Score only retained, source-covered output phrases, not discarded dialogue."""
    duration = _number(plan.get("total_duration"))
    intervals = sorted(bounds for segment in plan.get("segments") or []
                       if (bounds := _bounds(segment, "source_in", "source_out")))
    merged = []
    for left, right in intervals:
        if merged and left <= merged[-1][1] + .002:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    units, indexed = [], {}
    for index, phrase in enumerate((plan.get("retained_dialogue_timeline") or {}).get("phrases") or []):
        if not isinstance(phrase, dict):
            continue
        unit = {**phrase, "id": "retained-phrase-" + str(index)}
        units.append(unit)
        source = _bounds(phrase, "source_s", "source_e")
        if (not source or not (phrase.get("source_segments") or phrase.get("source_segment")) or
                not any(left <= source[0] + .002 and source[1] <= right + .002 for left, right in merged)):
            continue
        indexed[unit["id"]] = evidence(unit, assess_dialogue)
    return assess_window(units, indexed, 0., duration, clock="output")


def rank_batch(rows):
    """A ranking of editorial estimates, with unknown scores last."""
    def key(row):
        score = _number(row.get("score"))
        valid = score is not None and 0 <= score <= 100
        return (not valid, -score if valid else 0., str(row.get("job_id") or ""))
    return [{**row, "rank": index + 1} for index, row in enumerate(sorted(rows, key=key))]


def caption_center(boxes, *, default=1094):
    """Pick a stable central caption band from sampled output-space faces.

    Boxes use normalized output coordinates. Unknown coverage retains the
    Signature layout. This is only a sampled overlap preference.
    """
    faces = []
    for box in boxes or []:
        if not isinstance(box, dict):
            continue
        x, y, w, h = (_number(box.get(k)) for k in ("x", "y", "w", "h"))
        if None in (x, y, w, h) or not (0 <= x < 1 and 0 <= y < 1 and w > 0 and h > 0):
            continue
        # Caption width is bounded by the existing Signature safe zone.
        if x + w > .1 and x < .9:
            faces.append((max(0., y * 1920 - 20), min(1920., (y + h) * 1920 + 20)))
    if not faces:
        return default
    def overlap(center):
        return max(max(0., min(center + 125, b) - max(center - 125, a)) for a, b in faces)
    return min((default, 820, 1320), key=lambda center: (overlap(center), abs(center - default)))
