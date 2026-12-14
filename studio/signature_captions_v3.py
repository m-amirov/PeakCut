"""PeakCut Signature V3.1: semantic, compact typography rendered by libass.

The renderer calculates a complete group layout before emitting any word
event. Each event keeps the same full line (future glyphs are alpha-masked),
so libass owns advances and kerning while previously revealed words stay put.
V3.1 is a refinement of the V3 contract; ``LEGACY_VERSION`` is accepted for
saved V3 plans and resolves to this renderer without changing source words.
"""
from __future__ import annotations

import math
import re

from .signature_captions import _time, _words
from .signature_captions_v2 import _begin


VERSION = "peakcut-signature-v3.1"
LEGACY_VERSION = "peakcut-signature-v3"
FONT = "Oswald"
FONT_FILE = "Oswald-Bold.ttf"
FONT_LICENSE = "SIL Open Font License 1.1"
FONT_LICENSE_FILE = "OFL-oswald.txt"
COLORS = {
    "white": "#FFFFFF",
    "signature_yellow": "#FFDA53",
    "strong_yellow": "#FFD500",
}
WHITE = "FFFFFF"
SIGNATURE_YELLOW = "FFDA53"
STRONG_YELLOW = "FFD500"

# These are ASS em sizes. The layout below may lower a long line's em size
# inside the readable range before it ever considers ScaleX. V2.1 keeps its
# own Montserrat constants and is not affected by these values.
SIZE = 128
ACCENT_SIZE = 178
HELPER_SIZE = 122
# A dense three-word helper may use 110 em to keep ScaleX above 90%; normal
# helper lines remain at the 115–135 em target range.
MIN_SIZE = 110
MIN_ACCENT_SIZE = 150
MIN_SCALE = 0.90
SPACING = 1.0
MAX_WIDTH = 900
MAX_HEIGHT = 560
MAX_WORDS = 8
# Keep very long semantic runs in separate timed groups so a 1–3 line block
# never needs sub-90% glyph compression. This still keeps the requested
# six-word semantic example together (38 display characters with spaces).
MAX_CHARS = 39
DEFAULT_POSITION = {"x": 540, "y": 1094}
DEFAULT_BLOCK_WIDTH = 840
DEFAULT_BLOCK_HEIGHT = 420
POSITION_CANDIDATES = (
    {"x": 540, "y": 560}, {"x": 540, "y": 700}, {"x": 540, "y": 820},
    {"x": 540, "y": 1094}, {"x": 540, "y": 1320}, {"x": 540, "y": 1450},
    {"x": 540, "y": 1510}, {"x": 300, "y": 700}, {"x": 400, "y": 820},
    {"x": 680, "y": 820}, {"x": 780, "y": 700}, {"x": 300, "y": 1094},
    {"x": 400, "y": 1094}, {"x": 680, "y": 1094}, {"x": 780, "y": 1094},
    {"x": 300, "y": 1320}, {"x": 400, "y": 1320}, {"x": 680, "y": 1320},
    {"x": 780, "y": 1320}, {"x": 300, "y": 1450}, {"x": 780, "y": 1450},
)
_PUNCTUATION = (".", "?", "!", "…")
_NEGATIONS = {"НЕ", "НИ", "НЕТ", "НИКОГДА", "НЕЛЬЗЯ", "БЕЗ"}
_QUESTION_WORDS = {"ПОЧЕМУ", "ЗАЧЕМ", "КАК", "ЧТО", "КТО", "ГДЕ", "КОГДА", "КАКОЙ"}
_EMOTIONAL_WORDS = {"БОЖЕ", "УЖАС", "СМЕШНО", "СТРАШНО", "СЕРЬЁЗНО", "ПРАВДА", "ВАЖНО"}
_ACTION_WORDS = {
    "ИДИ", "УЙТИ", "УХОДИ", "БЕГИ", "СМОТРИ", "СЛУШАЙ", "ПОСЛУШАЙ", "ОТВЕТИТЬ", "ОТВЕТЬ",
    "ПОСТАРАЙСЯ", "ДЕЛАЙ", "ДЕЛАТЬ", "СДЕЛАЛ", "СДЕЛАЙ", "ПОДОЖДИ", "ОСТАНОВИСЬ",
    "ПРОИСХОДИТ", "ПРОИСХОДИТЬ",
}
_STOP_WORDS = {
    "И", "А", "НО", "ТЫ", "Я", "МНЕ", "МЕНЯ", "У", "НАС", "ЗДЕСЬ", "ТАК", "ВСЁ", "ТАКИ",
    "ЭЛЬ", "БОС", "УЖЕ", "ЕЩЁ", "ЧТО", "КАКОЙ",
    "В", "ВО", "ИЗ", "ИЗО", "К", "КО", "С", "СО", "О", "ОБ", "ОБО",
    "НА", "ПО", "ПОД", "НАД", "ПРИ", "ДО", "ДЛЯ", "ОТ", "ЗА", "ПРО",
    "ЧЕРЕЗ", "МЕЖДУ", "ЛИ", "ЖЕ", "БЫ", "Б",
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


def _parts(word: str) -> list[str]:
    return [match.upper() for match in _TOKEN_RE.findall(str(word or ""))] or [_token(word)]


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
    """Return one primary semantic span and its display-layer accent colour.

    Question words and negations are only fallback candidates. This prevents
    every grammatical marker from becoming yellow while retaining a useful
    accent when a group has no stronger action, name, number or turn.
    """
    tokens = [_parts(word[0]) for word in group]
    flat = [(token, index) for index, parts in enumerate(tokens) for token in parts]
    candidates = []

    for phrase, color in _KEY_PHRASES.items():
        plen = len(phrase)
        for start in range(len(flat) - plen + 1):
            if tuple(token for token, _ in flat[start:start + plen]) != phrase:
                continue
            indices = [index for _, index in flat[start:start + plen]]
            candidates.append((108, min(indices), max(indices), color))

    for index, word in enumerate(group):
        token = _token(word[0])
        if re.search(r"\d", token) or any(mark in word[0] for mark in ("₽", "$", "€", "%")):
            candidates.append((94, index, index, STRONG_YELLOW))
        elif token in _ACTION_WORDS or token in _EMOTIONAL_WORDS:
            candidates.append((82, index, index, SIGNATURE_YELLOW))

    for index, word in enumerate(group):
        token = _token(word[0])
        if word[0].rstrip().endswith("?") and token not in _STOP_WORDS:
            candidates.append((70, index, index, SIGNATURE_YELLOW))

    # The source text is already uppercase by this layer, so this is
    # intentionally conservative and never rewrites the ASR token.
    for index, word in enumerate(group):
        token = _token(word[0])
        if token and token not in _STOP_WORDS and token not in _QUESTION_WORDS:
            candidates.append((52, index, index, SIGNATURE_YELLOW))
        elif token in _NEGATIONS:
            candidates.append((38, index, index, STRONG_YELLOW))

    if not candidates:
        return {}
    best = max(candidates, key=lambda row: (row[0], row[2] - row[1],
                                             -abs((row[1] + row[2]) / 2 - len(group) / 2)))
    _, start, end, color = best
    return {index: color for index in range(start, end + 1)}


def _primary_span(group, accents):
    if not accents:
        return None
    indexes = sorted(accents)
    return min(indexes), max(indexes)


def _all_chunks(count):
    """Generate every deterministic 1–3 line word partition."""
    yield [(0, count)]
    for split in range(1, count):
        yield [(0, split), (split, count)]
    for first in range(1, count - 1):
        for second in range(first + 1, count):
            yield [(0, first), (first, second), (second, count)]


def _line_width(line, size, measure):
    text = " ".join(word[0] for word in line)
    return max(1.0, measure(text, size)) + max(0, len(text) - 1) * SPACING


def _line_role(start, end, accents):
    if not accents:
        return "helper"
    span = (min(accents), max(accents))
    if start == span[0] and end == span[1] + 1:
        return "accent"
    if any(start <= index < end for index in accents):
        return "accent_mix"
    return "helper"


def _line_size(line, role, available_width, measure):
    preferred = ACCENT_SIZE if role == "accent" else 164 if role == "accent_mix" else SIZE
    minimum = MIN_ACCENT_SIZE if role in {"accent", "accent_mix"} else MIN_SIZE
    size = preferred
    width = _line_width(line, size, measure)
    if width > available_width:
        size = max(minimum, math.floor(preferred * available_width / width))
        width = _line_width(line, size, measure)
    scale = min(1.0, available_width / max(width, 1.0))
    return size, width, scale


def _layout_candidate(group, chunks, accents, measure, available_width):
    lines = []
    for start, end in chunks:
        line = group[start:end]
        role = _line_role(start, end, accents)
        size, width, scale = _line_size(line, role, available_width, measure)
        line_accents = {index - start: color for index, color in accents.items() if start <= index < end}
        lines.append({"words": line, "start_index": start, "size": size,
                      "width": width, "scale": scale, "role": role,
                      "accent_words": line_accents,
                      "color": "#" + next(iter(line_accents.values()), WHITE)})
    max_size = max((line["size"] for line in lines), default=SIZE)
    line_step = max(94.0, min(142.0, max_size * .74))
    block_width = max((line["width"] * line["scale"] for line in lines), default=0.0) + 24
    block_height = max_size + line_step * max(0, len(lines) - 1) + 34
    isolated = sum(line["role"] == "accent" for line in lines)
    min_scale = min((line["scale"] for line in lines), default=1.0)
    widths = [line["width"] * line["scale"] for line in lines]
    imbalance = max(widths, default=0) - min(widths, default=0)
    score = (len(lines) - 1) * 11 + imbalance * .018 - isolated * 36
    if len(lines) == 1 and min_scale < .97:
        score += 100
    if min_scale < MIN_SCALE:
        score += 10000 + (MIN_SCALE - min_scale) * 10000
    if block_height > MAX_HEIGHT:
        score += (block_height - MAX_HEIGHT) * 30
    return {"lines": lines, "accent_words": accents, "max_width": block_width - 24,
            "block_width": block_width, "block_height": block_height,
            "line_step": line_step, "min_scale": min_scale,
            "available_width": available_width, "score": score}


def layout_group(group, measure, *, available_width=MAX_WIDTH):
    """Return the complete stable composition for one timed semantic group."""
    # Keep outline/shadow padding inside the 840–900 px central block target.
    available_width = max(1.0, min(float(available_width), MAX_WIDTH - 24))
    accents = _accent_map(group)
    candidates = [_layout_candidate(group, chunks, accents, measure, available_width)
                  for chunks in _all_chunks(len(group))]
    readable = [candidate for candidate in candidates
                if candidate["min_scale"] >= MIN_SCALE and candidate["block_height"] <= MAX_HEIGHT]
    return min(readable or candidates, key=lambda candidate: candidate["score"])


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


def group_layouts(rows, duration, measure):
    """Return stable per-group layouts for placement and render metadata."""
    return [layout_group(group, measure) for group in _groups(_words(rows, duration))]


def _position(value):
    if isinstance(value, dict):
        try:
            x, y = int(value.get("x", DEFAULT_POSITION["x"])), int(value.get("y", DEFAULT_POSITION["y"]))
        except (TypeError, ValueError):
            return dict(DEFAULT_POSITION)
        if 100 <= x <= 980 and 250 <= y <= 1700:
            return {"x": x, "y": y}
    return dict(DEFAULT_POSITION)


def choose_position(samples, previous=None, block_width=None, block_height=None, *, layout=None):
    """Choose a stable safe region from sampled face boxes and real block size.

    No/insufficient evidence deliberately keeps the previous stable position
    or the neutral center. A position is changed only between caption groups.
    """
    if isinstance(layout, dict):
        block_width = layout.get("block_width", block_width)
        block_height = layout.get("block_height", block_height)
    block_width = max(1.0, float(block_width or DEFAULT_BLOCK_WIDTH))
    block_height = max(1.0, float(block_height or DEFAULT_BLOCK_HEIGHT))
    prior = _position(previous)
    faces = []
    for sample in samples or []:
        for box in sample or []:
            try:
                x, y, w, h = (float(box[key]) for key in ("x", "y", "w", "h"))
            except (KeyError, TypeError, ValueError):
                continue
            if 0 <= x < 1 and 0 <= y < 1 and w > 0 and h > 0 and x + w <= 1.1 and y + h <= 1.1:
                # Extra top/bottom margin protects eyes and mouth, not merely
                # the detector rectangle. All coordinates remain output-space.
                faces.append((x * 1080 - 30, y * 1920 - 54,
                              (x + w) * 1080 + 30, (y + h) * 1920 + 78))
    if len(faces) < 2:
        return prior

    def score(candidate):
        left, top = candidate["x"] - block_width / 2, candidate["y"] - block_height / 2
        right, bottom = candidate["x"] + block_width / 2, candidate["y"] + block_height / 2
        overlap = 0.0
        for fx0, fy0, fx1, fy1 in faces:
            overlap += max(0.0, min(right, fx1) - max(left, fx0)) * max(0.0, min(bottom, fy1) - max(top, fy0))
        # Leave room for app chrome and the crop boundary. The score is a
        # preference, not a reason to shrink the calculated composition.
        edge = max(0.0, 44 - left) + max(0.0, right - 1036) + max(0.0, 240 - top) + max(0.0, bottom - 1680)
        movement = math.hypot(candidate["x"] - prior["x"], candidate["y"] - prior["y"]) * 0.08
        return overlap + edge * 1000 + movement

    return dict(min(POSITION_CANDIDATES, key=score))


def _masked_line(line, target, visible_tags, scale):
    fixed_scale = f"\\fscx{scale * 100:.3f}\\fscy100"
    hidden = f"\\alpha&HFF&{fixed_scale}"
    space = "{" + hidden + "}\\h"
    return space.join("{" + (visible_tags + fixed_scale if index == target else hidden) + "}" + word[0]
                      for index, word in enumerate(line))


def build_ass(rows, duration, measure, *, positions=None):
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes
; PeakCut Signature V3.1 palette: #FFFFFF #FFDA53 #FFD500

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{FONT},{SIZE},&H00FFFFFF,&H00FFFFFF,&H00101010,&H00000000,1,0,0,0,100,100,{SPACING},0,1,2.1,0.9,5,0,0,0,1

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
        line_step = layout["line_step"]
        for line_index, line_info in enumerate(layout["lines"]):
            line = line_info["words"]
            y = position["y"] + (line_index - (len(layout["lines"]) - 1) / 2) * line_step
            for word_index, word in enumerate(line):
                text, start, word_end = word
                begin = _begin(word)
                if begin >= end:
                    continue
                visible_ms = (end - begin) * 10
                spoken_ms = max(0, int((word_end - start) * 1000))
                entrance = min(160, max(0, visible_ms - 45), spoken_ms)
                animated = entrance >= 100
                fade_in = min(24, entrance // 5) if animated else 0
                fade_out = max(0, min(120, int((end / 100 - latest_end) * 1000), visible_ms // 3))
                if animated:
                    # Keep horizontal scale constant. A small vertical settle
                    # gives the glyphs an entrance without changing advances.
                    move = f"\\move({position['x']},{y + 8:.1f},{position['x']},{y:.1f},0,{entrance})"
                else:
                    move = f"\\pos({position['x']},{y:.1f})"
                base = f"\\an5{move}\\fs{line_info['size']}\\fsp{SPACING}\\fad({fade_in},{fade_out})"
                ink = _ass_color(line_info["accent_words"].get(word_index, COLORS["white"]))
                for layer, ink_tags in (
                        (0, f"\\alpha&H80&\\c{ink}\\3c{ink}\\bord2.5\\shad0\\blur2"),
                        (1, f"\\alpha&H00&\\c{ink}\\3c&H00101010&\\bord1.6\\shad0.8\\blur0")):
                    body = _masked_line(line, word_index, ink_tags, line_info["scale"])
                    events.append(f"Dialogue: {layer},{_time(begin)},{_time(end)},Cap,,0,0,0,,{{{base}}}{body}")
    return header + "\n".join(events) + "\n"
