"""Signature 2.1: native libass line spacing and isolated word motion.

Each word event lays out the same full line, masking all other glyphs. No
manual per-word x coordinates: libass owns advances, kerning and spaces.
"""
from __future__ import annotations

import math

from .signature_captions import _accent, _time, _words
from .signature_captions_v2 import _begin, _groups

VERSION = "peakcut-signature-v2.1"
FONT = "Montserrat Black"
SIZE = 86
SPACING = 3.0
MAX_WIDTH = 864
Y = 1094


def _layout(group, measure):
    def width(line, size):
        text = " ".join(word[0] for word in line)
        return max(1.0, measure(text, size)) + max(0, len(text) - 1) * SPACING

    limit = MAX_WIDTH - 32
    splits = [(group[:i], group[i:]) for i in range(1, len(group))]
    for size in range(SIZE, 29, -1):
        if width(group, size) <= limit:
            return [group], size, width
        fits = [pair for pair in splits if max(width(line, size) for line in pair) <= limit]
        if fits:
            return list(min(fits, key=lambda pair: abs(width(pair[0], size) - width(pair[1], size)))), size, width
    lines = min(splits, key=lambda pair: max(width(line, 30) for line in pair)) if splits else [group]
    return list(lines), 30, width


def _masked_line(line, target, visible_tags, scale):
    hidden = f"\\alpha&HFF&\\fscx{scale * 100:.3f}\\fscy100"
    # Reset the scale on spaces as well, so an animated word never changes
    # the advance of a neighboring space. The native line is always centered.
    space = "{" + hidden + "}\\h"
    return space.join("{" + (visible_tags if i == target else hidden) + "}" + word[0]
                      for i, word in enumerate(line))


def _group_end(groups, index, duration_cs):
    group = groups[index]
    latest_end = max(w[2] for w in group)
    boundary = _begin(groups[index + 1][0]) if index + 1 < len(groups) else duration_cs
    return min(duration_cs, boundary, max(_begin(group[-1]) + 1, math.floor((latest_end + 0.16) * 100 + 1e-8)))


def group_windows(rows, duration):
    """Use exactly the same group clock as the ASS renderer."""
    groups = list(_groups(_words(rows, duration)))
    duration_cs = math.floor(duration * 100 + 1e-8)
    return [{"index": i, "start": _begin(group[0]) / 100,
             "end": _group_end(groups, i, duration_cs) / 100}
            for i, group in enumerate(groups) if _group_end(groups, i, duration_cs) > _begin(group[0])]


def build_ass(rows, duration, measure, *, positions=None):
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
        end = _group_end(groups, index, duration_cs)
        center = (positions or {}).get(index, Y)
        center = center if center in (Y, 820, 1320) else Y
        lines, size, width = _layout(group, measure)
        accent_index = next((i for i, w in enumerate(group) if _accent(w[0])), -1)
        cursor = 0
        for li, line in enumerate(lines):
            scale = min(1.0, (MAX_WIDTH - 32) / max(width(line, size), 1))
            y = center + (li - (len(lines) - 1) / 2) * size * 1.18
            for wi, word in enumerate(line):
                text, start, word_end = word
                begin = _begin(word)
                color = _accent(text) if cursor == accent_index else None
                cursor += 1
                if begin >= end:
                    continue
                visible_ms = (end - begin) * 10
                spoken_ms = max(0, int((word_end - start) * 1000))
                entrance = min(200, max(0, visible_ms - 60), spoken_ms)
                animated = entrance >= 120
                fade_in = min(30, entrance // 5) if animated else 0
                fade_out = max(0, min(140, int((end / 100 - latest_end) * 1000), visible_ms // 3))
                if animated:
                    peak = int(entrance * 0.58)
                    move = f"\\move(540,{y + 12:.1f},540,{y:.1f},0,{entrance})"
                    # No horizontal overshoot: it could collide with a word
                    # already on screen. Vertical bounce supplies the 108% peak.
                    motion = (f"\\fscx{scale * 80:.3f}\\fscy80"
                              f"\\t(0,{peak},\\fscx{scale * 100:.3f}\\fscy108)"
                              f"\\t({peak},{entrance},\\fscy100)")
                else:
                    move = f"\\pos(540,{y:.1f})"
                    motion = f"\\fscx{scale * 100:.3f}\\fscy100"
                base = f"\\an5{move}\\fs{size}\\fad({fade_in},{fade_out})"
                ink = color or "FFFFFF"
                for layer, ink_tags in (
                    (0, f"\\alpha&H80&\\c&H{ink}&\\3c&H{ink}&\\bord3\\shad0\\blur6"),
                    (1, f"\\alpha&H00&\\c&H{ink}&\\3c&H101010&\\bord1.8\\shad1.5\\blur0"),
                ):
                    body = _masked_line(line, wi, ink_tags + motion, scale)
                    events.append(f"Dialogue: {layer},{_time(begin)},{_time(end)},Cap,,0,0,0,,{{{base}}}{body}")
    return header + "\n".join(events) + "\n"
