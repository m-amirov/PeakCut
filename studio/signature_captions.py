"""Shared caption parsing and legacy migration aliases; no V1 renderer."""
from __future__ import annotations

import math
import re

VERSION = "peakcut-signature-v1"
LEGACY = "legacy"
FONT = "Montserrat Black"
SIZE = 76  # ASS em size, not visible glyph height
SPACING = 3.0
MAX_WIDTH = 864
MAX_WORDS = 5
MAX_CHARS = 32
Y = 1094


def _time(ticks: int) -> str:
    h, rest = divmod(ticks, 360000)
    m, rest = divmod(rest, 6000)
    s, cs = divmod(rest, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _words(rows, duration):
    out = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        try:
            start, end = float(row["s"]), float(row["e"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(start) or not math.isfinite(end) or end < start or end <= 0 or start >= duration:
            continue
        # Never pass source text through as ASS override syntax.
        text = re.sub(r"[\x00-\x1f\x7f{}\\]+", " ", str(row.get("w") or "")).strip().upper()
        if text:
            out.append((text, max(0.0, start), min(duration, end)))
    return sorted(out, key=lambda x: x[1])


def _groups(words):
    current = []
    for word in words:
        if current and (len(current) >= MAX_WORDS or
                        sum(len(x[0]) + 1 for x in current) + len(word[0]) > MAX_CHARS or
                        word[1] - current[-1][2] > 0.40 or current[-1][0].endswith((".", "?", "!", "…"))):
            yield current
            current = []
        current.append(word)
    if current:
        yield current


def _accent(word):
    token = word.strip(".,!?…:;«»\"'—-()")
    if token in {"НЕТ", "НИКОГДА", "НЕЛЬЗЯ"}:
        return "8888FF"  # ASS BGR: red, explicit denial
    if token in {"ДА", "ВЕРНО", "ТОЧНО"}:
        return "78E853"  # green, explicit affirmation
    if token in {"ПОЧЕМУ", "ЗАЧЕМ", "КАК", "ЧТО", "КТО", "ГДЕ", "КОГДА"} and word.endswith("?"):
        return "F4DD42"  # cyan, explicit question
    if token in {"ВДРУГ", "ОКАЗЫВАЕТСЯ"}:
        return "54E1FF"  # yellow, explicit turn marker
    return None


def build_ass(rows, duration, measure):
    """Compatibility import: retired versions always render the current Signature."""
    from .signature_captions_v21 import build_ass as current
    return current(rows, duration, measure)
