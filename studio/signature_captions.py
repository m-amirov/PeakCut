"""Unified Russian Story captions. ASS only; source words stay immutable."""
from __future__ import annotations

import math
import re

VERSION = "peakcut-signature-v1"
LEGACY = "legacy"
FONT = "Noto Sans"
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


def _layout(group, measure):
    """Choose fixed positions for at most two lines; future words are invisible."""
    def width(word, size):
        return max(1.0, measure(word[0], size)) + max(0, len(word[0]) - 1) * SPACING

    def line_width(line, size):
        return sum(width(w, size) for w in line) + max(0, len(line) - 1) * size * 0.27

    # Leave space for the outline and glow inside the width budget.
    limit = MAX_WIDTH - 24
    for size in range(SIZE, 29, -1):
        if line_width(group, size) <= limit:
            return [group], size, width, line_width
        splits = [(group[:i], group[i:]) for i in range(1, len(group))]
        fits = [pair for pair in splits if max(line_width(line, size) for line in pair) <= limit]
        if fits:
            pair = min(fits, key=lambda p: abs(line_width(p[0], size) - line_width(p[1], size)))
            return list(pair), size, width, line_width
    # Pathological single ASR token: horizontally scale just enough to stay safe.
    # The caller computes this per line without truncating recognized text.
    return [group], 28, width, line_width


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


def build_ass(rows, duration: float, measure) -> str:
    """Each visible word starts at or after its ASR timestamp (centisecond ceil)."""
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{FONT},{SIZE},&H00FFFFFF,&H00FFFFFF,&H00101010,&H70000000,-1,0,0,0,100,100,{SPACING},0,1,1.8,1.5,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    groups = list(_groups(_words(rows, duration)))
    events = []
    duration_cs = math.floor(duration * 100 + 1e-8)
    for index, group in enumerate(groups):
        latest_end = max(w[2] for w in group)
        boundary = groups[index + 1][0][1] if index + 1 < len(groups) else duration
        end = min(duration_cs, math.floor(min(boundary, latest_end + 0.16) * 100 + 1e-8))
        lines, size, width, line_width = _layout(group, measure)
        accent_index = next((i for i, w in enumerate(group) if _accent(w[0])), -1)
        cursor = 0
        for li, line in enumerate(lines):
            total = line_width(line, size)
            scale = min(1.0, (MAX_WIDTH - 24) / max(total, 1))
            x = (1080 - total * scale) / 2
            y = Y + (li - (len(lines) - 1) / 2) * size * 1.15
            for word in line:
                text, start, word_end = word
                w = width(word, size) * scale
                begin = math.ceil(start * 100 - 1e-8)
                color = _accent(text) if cursor == accent_index else None
                cursor += 1
                if begin < end:
                    # No fade across a tight speech boundary; keep short words legible.
                    fade_in = max(0, min(80, int((word_end - start) * 250), (end - begin) * 3))
                    fade_out = max(0, min(140, int((end / 100 - latest_end) * 1000), (end - begin) * 3))
                    pos = f"\\an5\\pos({x + w / 2:.1f},{y:.1f})\\fs{size}\\fscx{scale * 100:.3f}\\fad({fade_in},{fade_out})"
                    ink = color or "FFFFFF"
                    glow = f"{pos}\\c&H{ink}&\\3c&H{ink}&\\bord3\\shad0\\blur6\\alpha&H80&"
                    face = f"{pos}\\c&H{ink}&\\bord1.8\\shad1.5"
                    for layer, tags in ((0, glow), (1, face)):
                        events.append(f"Dialogue: {layer},{_time(begin)},{_time(end)},Cap,,0,0,0,,{{{tags}}}{text}")
                x += w + size * 0.27 * scale
    return header + "\n".join(events) + "\n"
