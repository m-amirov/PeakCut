"""Signature V2: uniform Cyrillic ExtraBold with a small per-word entrance."""
from __future__ import annotations

import math

from .signature_captions import _accent, _time, _words

VERSION = "peakcut-signature-v2"
FONT = "Montserrat ExtraBold"
SIZE = 86
SPACING = 3.0
MAX_WIDTH = 864
MAX_WORDS = 5
MAX_CHARS = 32
Y = 1094


def _begin(word):
    return math.ceil(word[1] * 100 - 1e-8)


def _groups(words):
    current = []
    for word in words:
        # Do not split simultaneous quantized onsets into mutually exclusive
        # groups: the earlier group would lose its last word at the boundary.
        if current and _begin(word) > _begin(current[-1]) and (
                len(current) >= MAX_WORDS or
                sum(len(x[0]) + 1 for x in current) + len(word[0]) > MAX_CHARS or
                word[1] - current[-1][2] > 0.40 or current[-1][0].endswith((".", "?", "!", "…"))):
            yield current
            current = []
        current.append(word)
    if current:
        yield current


def _layout(group, measure):
    def width(word, size):
        return max(1.0, measure(word[0], size)) + max(0, len(word[0]) - 1) * SPACING

    def gap(size):
        # Natural word space, deliberately narrower than V1's 0.27 em.
        return max(8.0, size * 0.18)

    def line_width(line, size):
        return sum(width(w, size) for w in line) + max(0, len(line) - 1) * gap(size)

    limit = MAX_WIDTH - 28
    splits = [(group[:i], group[i:]) for i in range(1, len(group))]
    for size in range(SIZE, 29, -1):
        if line_width(group, size) <= limit:
            return [group], size, width, gap, line_width
        fits = [pair for pair in splits if max(line_width(line, size) for line in pair) <= limit]
        if fits:
            pair = min(fits, key=lambda p: abs(line_width(p[0], size) - line_width(p[1], size)))
            return list(pair), size, width, gap, line_width
    # Preserve all words, including pathological ASR bursts, in at most two lines.
    lines = min(splits, key=lambda pair: max(line_width(line, 30) for line in pair)) if splits else [group]
    return list(lines), 30, width, gap, line_width


def build_ass(rows, duration, measure):
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{FONT},{SIZE},&H00FFFFFF,&H00FFFFFF,&H00101010,&H70000000,0,0,0,0,100,100,{SPACING},0,1,1.8,1.5,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    groups = list(_groups(_words(rows, duration)))
    events = []
    duration_cs = math.floor(duration * 100 + 1e-8)
    for index, group in enumerate(groups):
        latest_end = max(w[2] for w in group)
        boundary = _begin(groups[index + 1][0]) if index + 1 < len(groups) else duration_cs
        end = min(duration_cs, boundary, max(_begin(group[-1]) + 1, math.floor((latest_end + 0.16) * 100 + 1e-8)))
        lines, size, width, gap, line_width = _layout(group, measure)
        accent_index = next((i for i, w in enumerate(group) if _accent(w[0])), -1)
        cursor = 0
        for li, line in enumerate(lines):
            total = line_width(line, size)
            scale = min(1.0, (MAX_WIDTH - 28) / max(total, 1))
            x = (1080 - total * scale) / 2
            y = Y + (li - (len(lines) - 1) / 2) * size * 1.10
            for word in line:
                text, start, word_end = word
                w = width(word, size) * scale
                begin = _begin(word)
                color = _accent(text) if cursor == accent_index else None
                cursor += 1
                if begin < end:
                    visible_ms = (end - begin) * 10
                    spoken_ms = max(0, int((word_end - start) * 1000))
                    # Small settle-in, no overshoot or changes to settled words.
                    # Short words remain instantly legible instead of fading away.
                    entrance = min(100, visible_ms // 3, spoken_ms // 2)
                    fade_in = min(35, entrance // 3) if entrance >= 45 else 0
                    fade_out = max(0, min(140, int((end / 100 - latest_end) * 1000), visible_ms // 3))
                    px = x + w / 2
                    if entrance >= 45:
                        motion = (f"\\move({px:.1f},{y + 6:.1f},{px:.1f},{y:.1f},0,{entrance})"
                                  f"\\fscx{scale * 92:.3f}\\fscy92"
                                  f"\\t(0,{entrance},\\fscx{scale * 100:.3f}\\fscy100)")
                    else:
                        motion = f"\\pos({px:.1f},{y:.1f})\\fscx{scale * 100:.3f}\\fscy100"
                    pos = f"\\an5{motion}\\fs{size}\\fad({fade_in},{fade_out})"
                    ink = color or "FFFFFF"
                    glow = f"{pos}\\c&H{ink}&\\3c&H{ink}&\\bord3\\shad0\\blur6\\alpha&H80&"
                    face = f"{pos}\\c&H{ink}&\\bord1.8\\shad1.5"
                    for layer, tags in ((0, glow), (1, face)):
                        events.append(f"Dialogue: {layer},{_time(begin)},{_time(end)},Cap,,0,0,0,,{{{tags}}}{text}")
                x += (width(word, size) + gap(size)) * scale
    return header + "\n".join(events) + "\n"
