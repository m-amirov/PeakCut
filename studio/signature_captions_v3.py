"""PeakCut Signature V3: semantic, compact typography rendered by libass.

The renderer calculates a complete group layout before emitting any word
event.  Each event keeps the same full line (future glyphs are alpha-masked),
so libass owns advances and kerning while previously revealed words stay put.
"""
from __future__ import annotations

import math
import re

from .signature_captions import _time, _words
from .signature_captions_v2 import _begin


VERSION = "peakcut-signature-v3"
FONT = "Montserrat Black"
FONT_FILE = "Montserrat-Black.ttf"
COLORS = {
    "white": "#FFFFFF",
    "signature_yellow": "#FFDA53",
    "strong_yellow": "#FFD500",
}
WHITE = "FFFFFF"
SIGNATURE_YELLOW = "FFDA53"
STRONG_YELLOW = "FFD500"
SIZE = 96
ACCENT_SIZE = 116
SPACING = 1.5
MAX_WIDTH = 760
MAX_WORDS = 8
MAX_CHARS = 48
DEFAULT_POSITION = {"x": 540, "y": 1094}
POSITION_CANDIDATES = (
    {"x": 540, "y": 560}, {"x": 540, "y": 820}, {"x": 540, "y": 1094},
    {"x": 540, "y": 1320}, {"x": 540, "y": 1510},
    {"x": 400, "y": 820}, {"x": 680, "y": 820},
    {"x": 400, "y": 1094}, {"x": 680, "y": 1094},
    {"x": 400, "y": 1320}, {"x": 680, "y": 1320},
)
_PUNCTUATION = (".", "?", "!", "…")
_NEGATIONS = {"НЕ", "НИ", "НЕТ", "НИКОГДА", "НЕЛЬЗЯ", "БЕЗ"}
_QUESTION_WORDS = {"ПОЧЕМУ", "ЗАЧЕМ", "КАК", "ЧТО", "КТО", "ГДЕ", "КОГДА"}
_EMOTIONAL_WORDS = {"БОЖЕ", "УЖАС", "СМЕШНО", "СТРАШНО", "СЕРЬЁЗНО", "ПРАВДА", "ВАЖНО"}
_ACTION_WORDS = {
    "ИДИ", "УЙТИ", "УХОДИ", "БЕГИ", "СМОТРИ", "СЛУШАЙ", "ОТВЕТИТЬ", "ОТВЕТЬ",
    "ПОСТАРАЙСЯ", "ДЕЛАЙ", "ДЕЛАТЬ", "СДЕЛАЛ", "СДЕЛАЙ", "ПОДОЖДИ", "ОСТАНОВИСЬ",
}
_KEY_PHRASES = {
    ("ВСЁ", "ТАКИ"): SIGNATURE_YELLOW,
    ("НЕ", "МОЖЕТ"): STRONG_YELLOW,
    ("НЕ", "НАДО"): STRONG_YELLOW,
    ("НИ", "ЗА", "ЧТО"): STRONG_YELLOW,
}
_TOKEN_RE = re.compile(r"[А-ЯЁA-Z0-9]+", re.IGNORECASE)


def _token(word: str) -> str:
    match = _TOKEN_RE.search(str(word or ""))
    return match.group(0).upper() if match else str(word or "").strip().upper()


def _ass_color(rgb: str) -> str:
    value = str(rgb).lstrip("#").upper()
    if len(value) != 6 or not re.fullmatch(r"[0-9A-F]{6}", value):
        value = WHITE
    # ASS stores colours as BBGGRR, with an explicit opaque alpha component.
    return f"&H00{value[4:6]}{value[2:4]}{value[0:2]}&"


def _groups(words):
    current = []
    for word in words:
        if current and _begin(word) > _begin(current[-1]) and (
                len(current) >= MAX_WORDS or
                sum(len(x[0]) + 1 for x in current) + len(word[0]) > MAX_CHARS or
                word[1] - current[-1][2] > 0.40 or
                current[-1][0].endswith(_PUNCTUATION)):
            yield current
            current = []
        current.append(word)
    if current:
        yield current


def _accent_map(group):
    """Return local word indexes and their display-layer accent colour."""
    tokens = [_token(word[0]) for word in group]
    accents = {}
    for phrase, color in _KEY_PHRASES.items():
        for start in range(len(tokens) - len(phrase) + 1):
            if tuple(tokens[start:start + len(phrase)]) == phrase:
                for index in range(start, start + len(phrase)):
                    accents[index] = color
    for index, token in enumerate(tokens):
        if re.search(r"\d", token) or any(mark in group[index][0] for mark in ("₽", "$", "€", "%")):
            accents[index] = STRONG_YELLOW
        elif token in _NEGATIONS or token in _QUESTION_WORDS or group[index][0].rstrip().endswith("?"):
            accents[index] = STRONG_YELLOW
        elif token in _EMOTIONAL_WORDS or token in _ACTION_WORDS:
            accents.setdefault(index, SIGNATURE_YELLOW)
    return accents


def _primary_span(group, accents):
    if not accents:
        return None
    spans = []
    for start in sorted(accents):
        if start and start - 1 in accents and accents[start - 1] == accents[start]:
            continue
        end = start
        while end + 1 in accents and accents[end + 1] == accents[start]:
            end += 1
        spans.append((end - start + 1, start, end))
    return max(spans, key=lambda row: (row[0], -abs(row[1] - len(group) / 2))) if spans else None


def _balanced_chunks(group, measure):
    if len(group) <= 3:
        return [(0, len(group))]
    # Keep phrases short enough to remain legible, with a deterministic split
    # independent of the frame or the current reveal time.
    best = None
    for split in range(1, len(group)):
        left, right = group[:split], group[split:]
        left_width = measure(" ".join(x[0] for x in left), SIZE)
        right_width = measure(" ".join(x[0] for x in right), SIZE)
        score = max(left_width, right_width) + abs(left_width - right_width) * .15
        if best is None or score < best[0]:
            best = (score, split)
    return [(0, best[1]), (best[1], len(group))] if best else [(0, len(group))]


def _semantic_chunks(group, accents, measure):
    primary = _primary_span(group, accents)
    if primary:
        _, start, end = primary
        chunks = [(0, start), (start, end + 1), (end + 1, len(group))]
        chunks = [chunk for chunk in chunks if chunk[0] < chunk[1]]
        if len(chunks) <= 3:
            return chunks
        # Merge the shorter non-accent tail when a long phrase would otherwise
        # create a fourth line.
        return [(0, start), (start, end + 1), (end + 1, len(group))]
    return _balanced_chunks(group, measure)


def _line_width(line, size, measure):
    text = " ".join(word[0] for word in line)
    return max(1.0, measure(text, size)) + max(0, len(text) - 1) * SPACING


def layout_group(group, measure):
    """Return the complete stable composition for one timed semantic group."""
    accents = _accent_map(group)
    chunks = _semantic_chunks(group, accents, measure)
    sizes = {1: [ACCENT_SIZE if accents else SIZE],
             2: [88, ACCENT_SIZE - 8],
             3: [82, ACCENT_SIZE, 92]}.get(len(chunks), [SIZE] * len(chunks))
    lines = []
    for line_index, (start, end) in enumerate(chunks[:3]):
        line = group[start:end]
        size = sizes[min(line_index, len(sizes) - 1)]
        width = _line_width(line, size, measure)
        scale = min(1.0, (MAX_WIDTH - 24) / max(width, 1.0))
        line_accents = {index - start: color for index, color in accents.items() if start <= index < end}
        lines.append({"words": line, "start_index": start, "size": size,
                      "width": width, "scale": scale, "accent_words": line_accents,
                      "color": "#" + next(iter(line_accents.values()), WHITE)})
    return {"lines": lines, "accent_words": accents,
            "max_width": max((line["width"] * line["scale"] for line in lines), default=0.0)}


def _group_end(groups, index, duration_cs):
    group = groups[index]
    latest_end = max(word[2] for word in group)
    boundary = _begin(groups[index + 1][0]) if index + 1 < len(groups) else duration_cs
    return min(duration_cs, boundary,
               max(_begin(group[-1]) + 1, math.floor((latest_end + 0.16) * 100 + 1e-8)))


def group_windows(rows, duration):
    groups = list(_groups(_words(rows, duration)))
    duration_cs = math.floor(duration * 100 + 1e-8)
    return [{"index": index, "start": _begin(group[0]) / 100,
             "end": _group_end(groups, index, duration_cs) / 100}
            for index, group in enumerate(groups)
            if _group_end(groups, index, duration_cs) > _begin(group[0])]


def _position(value):
    if isinstance(value, dict):
        try:
            x, y = int(value.get("x", DEFAULT_POSITION["x"])), int(value.get("y", DEFAULT_POSITION["y"]))
        except (TypeError, ValueError):
            return dict(DEFAULT_POSITION)
        if 160 <= x <= 920 and 300 <= y <= 1650:
            return {"x": x, "y": y}
    return dict(DEFAULT_POSITION)


def choose_position(samples, previous=None, block_width=780, block_height=330):
    """Choose a stable safe region from sampled face boxes.

    No/insufficient evidence deliberately keeps the previous stable position
    or the neutral center.  A position is changed only between caption groups.
    """
    prior = _position(previous)
    faces = []
    for sample in samples or []:
        for box in sample or []:
            try:
                x, y, w, h = (float(box[key]) for key in ("x", "y", "w", "h"))
            except (KeyError, TypeError, ValueError):
                continue
            if 0 <= x < 1 and 0 <= y < 1 and w > 0 and h > 0 and x + w <= 1.1 and y + h <= 1.1:
                faces.append((x * 1080 - 24, y * 1920 - 36, (x + w) * 1080 + 24, (y + h) * 1920 + 36))
    if len(faces) < 2:
        return prior

    def score(candidate):
        left, top = candidate["x"] - block_width / 2, candidate["y"] - block_height / 2
        right, bottom = candidate["x"] + block_width / 2, candidate["y"] + block_height / 2
        overlap = 0.0
        for fx0, fy0, fx1, fy1 in faces:
            overlap += max(0.0, min(right, fx1) - max(left, fx0)) * max(0.0, min(bottom, fy1) - max(top, fy0))
        edge = max(0.0, 100 - left) + max(0.0, right - 980) + max(0.0, 250 - top) + max(0.0, bottom - 1680)
        movement = math.hypot(candidate["x"] - prior["x"], candidate["y"] - prior["y"]) * 0.08
        return overlap + edge * 1000 + movement

    return dict(min(POSITION_CANDIDATES, key=score))


def _masked_line(line, target, visible_tags, scale):
    hidden = f"\\alpha&HFF&\\fscx{scale * 100:.3f}\\fscy100"
    space = "{" + hidden + "}\\h"
    return space.join("{" + (visible_tags if index == target else hidden) + "}" + word[0]
                      for index, word in enumerate(line))


def build_ass(rows, duration, measure, *, positions=None):
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes
; PeakCut Signature V3 palette: #FFFFFF #FFDA53 #FFD500

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{FONT},{SIZE},&H00FFFFFF,&H00FFFFFF,&H00101010,&H00000000,1,0,0,0,100,100,{SPACING},0,1,2.1,1.1,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    groups = list(_groups(_words(rows, duration)))
    events = []
    duration_cs = math.floor(duration * 100 + 1e-8)
    for group_index, group in enumerate(groups):
        latest_end = max(word[2] for word in group)
        end = _group_end(groups, group_index, duration_cs)
        position = _position((positions or {}).get(group_index))
        layout = layout_group(group, measure)
        line_step = max(78.0, min(112.0, max(line["size"] for line in layout["lines"]) * .80))
        for line_index, line_info in enumerate(layout["lines"]):
            line = line_info["words"]
            y = position["y"] + (line_index - (len(layout["lines"]) - 1) / 2) * line_step
            for word_index, word in enumerate(line):
                global_index = line_info["start_index"] + word_index
                text, start, word_end = word
                begin = _begin(word)
                if begin >= end:
                    continue
                visible_ms = (end - begin) * 10
                spoken_ms = max(0, int((word_end - start) * 1000))
                entrance = min(180, max(0, visible_ms - 45), spoken_ms)
                animated = entrance >= 100
                fade_in = min(28, entrance // 5) if animated else 0
                fade_out = max(0, min(120, int((end / 100 - latest_end) * 1000), visible_ms // 3))
                if animated:
                    peak = int(entrance * .56)
                    move = f"\\move({position['x']},{y + 9:.1f},{position['x']},{y:.1f},0,{entrance})"
                    motion = (f"\\fscx{line_info['scale'] * 80:.3f}\\fscy80"
                              f"\\t(0,{peak},\\fscx{line_info['scale'] * 100:.3f}\\fscy104)"
                              f"\\t({peak},{entrance},\\fscy100)")
                else:
                    move = f"\\pos({position['x']},{y:.1f})"
                    motion = f"\\fscx{line_info['scale'] * 100:.3f}\\fscy100"
                base = f"\\an5{move}\\fs{line_info['size']}\\fsp{SPACING}\\fad({fade_in},{fade_out})"
                ink = _ass_color(line_info["accent_words"].get(word_index, COLORS["white"]))
                for layer, ink_tags in (
                        (0, f"\\alpha&H80&\\c{ink}\\3c{ink}\\bord2.7\\shad0\\blur3"),
                        (1, f"\\alpha&H00&\\c{ink}\\3c&H00101010&\\bord1.7\\shad1\\blur0")):
                    body = _masked_line(line, word_index, ink_tags + motion, line_info["scale"])
                    events.append(f"Dialogue: {layer},{_time(begin)},{_time(end)},Cap,,0,0,0,,{{{base}}}{body}")
    return header + "\n".join(events) + "\n"
