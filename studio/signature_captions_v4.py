"""PeakCut Signature V4: a deterministic RGBA caption layer with animated ink.

Signature V4 deliberately keeps the V3.1 grouping and timestamp contract, but
does not ask libass to fake an animated texture.  The layer renderer draws the
already-planned glyph masks into a streamed RGBA frame sequence.  Texture uses the approved C clustered chipped-ink field, with discrete seeded
exposures rather than a smooth brightness gradient.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

from . import signature_captions_v3 as v3
from .chipped_ink import ChippedInk, COVERAGE, SEED, STYLE, TEXTURE_FPS


VERSION = "peakcut-signature-v4"
FONT = "Oswald"
FONT_FILE = "Oswald-Bold.ttf"
FONT_LICENSE = "SIL Open Font License 1.1"
FONT_LICENSE_FILE = "OFL-oswald.txt"
FONT_PATH = Path(__file__).resolve().parent / "fonts" / FONT_FILE
COLORS = {"white": "#F5F5F5", "signature_yellow": "#FFD84D"}
DEFAULT_POSITION = dict(v3.DEFAULT_POSITION)
TEXTURE_SEED = SEED
TEXTURE_STYLE = STYLE
# Keep the measured calibration variants reproducible. The user selected
# light coverage and requested a slower exposure cadence.
TEXTURE_PROFILES = {"control": COVERAGE, "moderate": .06, "light": .03, "light_slow": .03}
TEXTURE_PROFILE_FPS = {"control": TEXTURE_FPS, "moderate": TEXTURE_FPS,
                       "light": TEXTURE_FPS, "light_slow": 10.0}
DEFAULT_TEXTURE_PROFILE = "light_slow"
TEXTURE_COVERAGE = TEXTURE_PROFILES[DEFAULT_TEXTURE_PROFILE]
TEXTURE_UPDATE_RATE = TEXTURE_PROFILE_FPS[DEFAULT_TEXTURE_PROFILE]
TEXTURE_INTENSITY = TEXTURE_COVERAGE  # legacy metadata key
ENTRANCE_MS = 120
OUTLINE_PX = 3
SPACING = 12.0  # minimum visible gap in final 1080px output, after scaling
LAYOUT_VERSION = "reference-typography-v44"
# The square reference edits use short compact blocks, not full-width titles.
# Map that visual hierarchy to the portrait canvas without changing timestamps.
MAX_WIDTH = 560
MAX_HEIGHT = 390
_OUTLINE = (16, 16, 16)


def _measure(text: str, size: float) -> float:
    font = ImageFont.truetype(str(FONT_PATH), 200)
    return float(font.getlength(str(text))) * float(size) / 200.0


def _rgb(value: str) -> tuple[int, int, int]:
    value = str(value).lstrip("#")
    if len(value) != 6:
        return (245, 245, 245)
    return tuple(int(value[index:index + 2], 16) for index in (0, 2, 4))


def _word_factor(text: str, accented: bool) -> float:
    if accented:
        return 0.84
    token = "".join(char for char in str(text).upper() if char.isalnum())
    return 0.52 if len(token) <= 3 else 0.59


def layout_group(group, measure=_measure, *, available_width: float = MAX_WIDTH) -> dict:
    """Use V3.1's stable line choice and add bounded per-word sizing."""
    available_width = max(1.0, min(float(available_width), MAX_WIDTH - 24))
    base = v3.layout_group(group, lambda text, size: measure(text, size * 0.68),
                           available_width=available_width)

    def outline_width(text, size):
        box = ImageFont.truetype(str(FONT_PATH), int(size)).getbbox(text, stroke_width=OUTLINE_PX)
        return float(box[2] - box[0])
    lines = []
    for source in base["lines"]:
        words = source["words"]
        accents = dict(source.get("accent_words") or {})
        factors = [_word_factor(word[0], index in accents)
                   for index, word in enumerate(words)]
        sizes = [max(1, int(round(float(source["size"]) * factor))) for factor in factors]
        widths = [outline_width(word[0], size) for word, size in zip(words, sizes)]
        # Keep the gap in output pixels, independent of glyph compression.
        gaps = max(0, len(words) - 1) * SPACING
        budget = max(1.0, available_width - gaps - 2 * len(words))
        width = sum(widths)
        scale = min(1.0, budget / max(width, 1.0))
        if scale < v3.MIN_SCALE:
            # Keep whole words and readable glyph proportions.  Reduce the
            # selected word sizes before allowing x compression below V3's
            # established floor.
            reduction = max(0.82, budget / max(width, 1.0) / v3.MIN_SCALE)
            sizes = [max(1, int(round(size * reduction))) for size in sizes]
            widths = [outline_width(word[0], size) for word, size in zip(words, sizes)]
            width = sum(widths)
            scale = min(1.0, budget / max(width, 1.0))
        lines.append({**source, "word_sizes": sizes, "word_factors": factors,
                      "width": width, "scale": scale, "output_width": width * scale + gaps})
    # V3 may isolate every word when one accent receives a separate line.
    # Keep the approved accent colouring, but form a compact cluster when the
    # actual raster bounds fit. This makes the V4 spacing contract observable
    # on short phrases without changing long-line compression behavior.
    if (len(lines) > 1 and
            all(len(line.get("words") or []) == 1 for line in lines)):
        merged_width = sum(float(line.get("width") or 0) for line in lines) + (len(lines) - 1) * SPACING
        if merged_width <= available_width:
            words = [line["words"][0] for line in lines]
            merged = {**lines[0], "words": words, "start_index": 0,
                      "size": max(int(line.get("size") or v3.SIZE) for line in lines),
                      "word_sizes": [size for line in lines for size in line.get("word_sizes") or []],
                      "word_factors": [factor for line in lines for factor in line.get("word_factors") or []],
                      "accent_words": dict(base.get("accent_words") or {}),
                      "width": merged_width - (len(lines) - 1) * SPACING,
                      "scale": 1.0, "output_width": merged_width,
                      "role": "accent_mix" if base.get("accent_words") else "helper"}
            lines = [merged]
    max_size = max((max(line["word_sizes"]) for line in lines), default=v3.SIZE)
    outline_pad = OUTLINE_PX + 3
    line_heights = [max((ImageFont.truetype(str(FONT_PATH), int(size)).getbbox(
        word[0], stroke_width=OUTLINE_PX)[3] -
        ImageFont.truetype(str(FONT_PATH), int(size)).getbbox(
            word[0], stroke_width=OUTLINE_PX)[1] + outline_pad * 2
        for word, size in zip(line["words"], line["word_sizes"])), default=max_size)
                    for line in lines]
    # Reference phrases are stacked tightly, with the largest line defining
    # a shared left edge. Use measured heights so descenders never collide.
    line_gap = 2.0
    content_height = sum(line_heights) + line_gap * max(0, len(lines) - 1)
    cursor = -content_height / 2.0
    centers = []
    for height in line_heights:
        centers.append(cursor + height / 2.0)
        cursor += height + line_gap
    line_step = max(64.0, max(line_heights, default=max_size) + line_gap)
    block_width = max((line["output_width"] for line in lines), default=0.0) + 24
    block_height = content_height + 34
    return {**base, "layout_version": LAYOUT_VERSION, "lines": lines, "block_width": block_width,
            "max_width": block_width - 24,
            "block_height": block_height, "line_step": line_step, "line_centers": centers,
            "min_scale": min(line["scale"] for line in lines) if lines else 1.0}


def group_windows(rows, duration: float) -> list[dict]:
    return v3.group_windows(rows, duration)


def group_layouts(rows, duration: float, measure=_measure) -> list[dict]:
    return [layout_group(group, measure) for group in v3._groups(v3._words(rows, duration))]


def default_placement_rows(rows, duration: float, positions: dict | None = None,
                           measure=_measure) -> list[dict]:
    windows = group_windows(rows, duration)
    layouts = group_layouts(rows, duration, measure)
    positions = positions or {}
    result = []
    for index, window in enumerate(windows):
        position = positions.get(index) or DEFAULT_POSITION
        layout = layouts[index] if index < len(layouts) else {}
        result.append({**window, "position": dict(position), "center": position["y"],
                      "block_width": layout.get("block_width"),
                      "block_height": layout.get("block_height"),
                      "line_count": len(layout.get("lines") or []),
                      "line_sizes": [max(line.get("word_sizes") or [line.get("size")])
                                     for line in layout.get("lines") or []],
                      "min_scale": layout.get("min_scale"), "changed": False,
                      "evidence": "default_stable_safe_position"})
    return result


def placement_evidence(samples, previous=None, block_width=None, block_height=None, *, layout=None):
    """Find a fixed group anchor outside measured face regions.

    A single valid observation is useful but never proves the whole group.
    Worst-case intersection takes precedence over average overlap/movement.
    A positive intersection or no observations remains explicitly unresolved.
    Coordinates and measured layout bounds are in 1080x1920 output space.
    """
    if isinstance(layout, dict):
        block_width = layout.get("block_width", block_width)
        block_height = layout.get("block_height", block_height)
    width = max(1.0, float(block_width or MAX_WIDTH))
    height = max(1.0, float(block_height or MAX_HEIGHT))
    prior = v3._position(previous or DEFAULT_POSITION)
    xlo, xhi = math.ceil(44 + width / 2), math.floor(1036 - width / 2)
    ylo, yhi = math.ceil(240 + height / 2), math.floor(1680 - height / 2)
    if xlo > xhi or ylo > yhi:
        return {"position": prior, "status": "BLOCK_TOO_LARGE", "face_count": 0,
                "max_overlap_px2": None}
    def clamp(x, y):
        return (max(xlo, min(xhi, int(round(x)))),
                max(ylo, min(yhi, int(round(y)))))
    faces = []
    for sample in samples or []:
        for box in sample or []:
            try:
                x, y, w, h = (float(box[key]) for key in ("x", "y", "w", "h"))
            except (KeyError, TypeError, ValueError):
                continue
            if (all(math.isfinite(v) for v in (x, y, w, h)) and
                    0 <= x < 1 and 0 <= y < 1 and w > 0 and h > 0 and
                    x + w <= 1.1 and y + h <= 1.1):
                faces.append((x * 1080 - 30, y * 1920 - 54,
                              (x + w) * 1080 + 30, (y + h) * 1920 + 78))
    anchor = clamp(prior["x"], prior["y"])
    if not faces:
        return {"position": {"x": anchor[0], "y": anchor[1]},
                "status": "NOT_MEASURED", "face_count": 0, "max_overlap_px2": None}
    xs = {xlo, xhi, anchor[0], 540}
    ys = {ylo, yhi, anchor[1], 700, 1094, 1450}
    for left, top, right, bottom in faces:
        xs.update((math.floor(left - width / 2), math.ceil(right + width / 2)))
        ys.update((math.floor(top - height / 2), math.ceil(bottom + height / 2)))
    # Bound work for long tracks while retaining extrema and regular coverage.
    def bounded(values, lo, hi):
        values = sorted({max(lo, min(hi, v)) for v in values})
        if len(values) <= 32:
            return values
        return [values[round(i * (len(values)-1) / 31)] for i in range(32)]
    candidates = {clamp(x, y) for x in bounded(xs, xlo, xhi)
                  for y in bounded(ys, ylo, yhi)}
    candidates.add(anchor)
    candidates.update(clamp(p["x"], p["y"]) for p in v3.POSITION_CANDIDATES)
    def score(candidate):
        x, y = candidate
        left, right = x - width / 2, x + width / 2
        top, bottom = y - height / 2, y + height / 2
        overlaps = [max(0.0, min(right, fx1) - max(left, fx0)) *
                    max(0.0, min(bottom, fy1) - max(top, fy0))
                    for fx0, fy0, fx1, fy1 in faces]
        return (max(overlaps), sum(overlaps),
                math.hypot(x - anchor[0], y - anchor[1]), x, y)
    best = min(candidates, key=score)
    overlap = score(best)[0]
    return {"position": {"x": best[0], "y": best[1]},
            "status": "SAMPLED_CLEAR" if overlap == 0 else "OVERLAP_UNRESOLVED",
            "face_count": len(faces), "max_overlap_px2": round(overlap, 3)}


def choose_position(samples, previous=None, block_width=None, block_height=None, *, layout=None):
    return placement_evidence(samples, previous, block_width, block_height,
                              layout=layout)["position"]


def build_ass(rows, duration: float, measure, *, positions=None) -> str:
    """Write a diagnostic-compatible ASS; V4 rendering never burns this file."""
    from . import signature_captions_v3
    ass = signature_captions_v3.build_ass(rows, duration, measure, positions=positions)
    return ("; PeakCut Signature V4 diagnostic ASS; native output uses RGBA stream\n"
            f"; Native layout: {LAYOUT_VERSION}\n" + ass)


@dataclass(frozen=True)
class _Glyph:
    fill: Image.Image
    outline: Image.Image
    advance: float
    outline_left: float
    outline_top: float
    pad: int


class SignatureV4Renderer:
    """Cache glyph masks/layout and yield one transparent frame at a time."""

    def __init__(self, rows: list[dict], duration: float, *, seed: int = TEXTURE_SEED,
                 measure=_measure, positions: dict | None = None,
                 texture_profile: str = DEFAULT_TEXTURE_PROFILE):
        self.rows = [dict(row) for row in rows or []]
        self.duration = max(0.0, float(duration))
        self.seed = int(seed)
        if texture_profile not in TEXTURE_PROFILES:
            raise ValueError("Unknown Signature texture profile")
        self.texture_profile = texture_profile
        self.texture_coverage = TEXTURE_PROFILES[texture_profile]
        self.texture_fps = TEXTURE_PROFILE_FPS[texture_profile]
        self.measure = measure
        self.groups = list(v3._groups(v3._words(self.rows, self.duration)))
        self.windows = group_windows(self.rows, self.duration)
        self.layouts = [layout_group(group, measure) for group in self.groups]
        self.positions = {int(index): dict(value) for index, value in (positions or {}).items()
                          if isinstance(value, dict)}
        self._glyphs: dict[tuple[str, int, float], _Glyph] = {}
        self._ink_group_index = None
        self._ink_field = None
        self._ink_origin = (0, 0)
        # Production feeds raw RGBA frames to FFmpeg. Empty frames are exact
        # transparent RGBA and can be reused without allocating an 8.3 MB
        # Pillow canvas for every pre-entrance or inter-group frame.
        self._blank_frame_bytes = b"\x00" * (1080 * 1920 * 4)
        self._compiled = [self._compile_group(index, group, self.layouts[index])
                          for index, group in enumerate(self.groups)]

    @property
    def glyph_cache_size(self) -> int:
        return len(self._glyphs)

    def _position(self, index: int) -> dict:
        value = self.positions.get(index) or DEFAULT_POSITION
        try:
            x, y = int(value.get("x", DEFAULT_POSITION["x"])), int(value.get("y", DEFAULT_POSITION["y"]))
        except (TypeError, ValueError):
            return dict(DEFAULT_POSITION)
        return {"x": x, "y": y}

    def group_position(self, index: int) -> dict:
        """Return the persisted/native position for evidence manifests."""
        return self._position(int(index))

    def _glyph(self, text: str, size: int, scale: float) -> _Glyph:
        key = (str(text), int(size), round(float(scale), 5))
        cached = self._glyphs.get(key)
        if cached is not None:
            return cached
        font = ImageFont.truetype(str(FONT_PATH), int(size))
        outline_box = font.getbbox(text, stroke_width=OUTLINE_PX)
        pad = OUTLINE_PX + 3
        width = max(1, outline_box[2] - outline_box[0] + pad * 2)
        height = max(1, outline_box[3] - outline_box[1] + pad * 2)
        fill = Image.new("L", (width, height), 0)
        outline = Image.new("L", (width, height), 0)
        ImageDraw.Draw(fill).text((pad - outline_box[0], pad - outline_box[1]), text,
                                  font=font, fill=255)
        ImageDraw.Draw(outline).text((pad - outline_box[0], pad - outline_box[1]), text,
                                     font=font, fill=255, stroke_width=OUTLINE_PX,
                                     stroke_fill=255)
        if scale != 1.0:
            scaled_width = max(1, int(round(width * float(scale))))
            fill = fill.resize((scaled_width, height), Image.Resampling.LANCZOS)
            outline = outline.resize((scaled_width, height), Image.Resampling.LANCZOS)
        glyph = _Glyph(fill=fill, outline=outline,
                       advance=float(font.getlength(text)) * float(scale),
                       outline_left=float(outline_box[0]) * float(scale),
                       outline_top=float(outline_box[1]), pad=max(1, int(round(pad * float(scale)))))
        self._glyphs[key] = glyph
        return glyph

    def _compile_group(self, group_index: int, group: list[tuple[str, float, float]], layout: dict) -> list[dict]:
        position = self._position(group_index)
        compiled = []
        for line_index, line in enumerate(layout.get("lines") or []):
            words = line["words"]
            sizes = line.get("word_sizes") or [line.get("size")] * len(words)
            line_scale = float(line.get("scale") or 1.0)
            glyphs = [self._glyph(word[0], int(size), line_scale)
                      for word, size in zip(words, sizes)]
            # Position the actual raster ink bounds, not nominal font advances.
            # Use the same origin formula as frame_image, including bearings.
            boxes = [ImageChops.lighter(glyph.outline, glyph.fill).getbbox()
                     or (0, 0, glyph.outline.width, glyph.outline.height)
                     for glyph in glyphs]
            widths = [box[2] - box[0] for box in boxes]
            total = sum(widths) + max(0, len(glyphs) - 1) * SPACING
            # Anchor the whole phrase, not each individual line. Already revealed
            # words must never move when later lines become visible.
            block_ink_width = max(total, float(layout["block_width"]) - 24)
            x = int(round(float(position["x"]) - block_ink_width / 2.0))
            line_y = float(position["y"]) + float(layout["line_centers"][line_index])
            accent_words = line.get("accent_words") or {}
            for local_index, (word, glyph, box, width) in enumerate(zip(words, glyphs, boxes, widths)):
                original_index = int(line.get("start_index") or 0) + local_index
                origin = x - box[0] - glyph.outline_left + glyph.pad
                compiled.append({"text": word[0], "start": word[1], "end": word[2],
                                 "group_index": group_index, "word_index": original_index,
                                 "x": origin, "y": line_y, "glyph": glyph,
                                 "color": _rgb(COLORS["signature_yellow"] if local_index in accent_words
                                               else COLORS["white"]),
                                 "visible": False})
                x += width + SPACING
        return compiled

    def _active_specs(self, timestamp: float) -> list[dict]:
        for index, window in enumerate(self.windows):
            if float(window["start"]) <= timestamp < float(window["end"]):
                return [spec for spec in self._compiled[index]
                        if timestamp >= float(spec["start"])]
        return []

    def word_positions(self, timestamp: float) -> list[dict]:
        specs = []
        for index, group in enumerate(self._compiled):
            for spec in group:
                specs.append({"text": spec["text"], "x": round(spec["x"], 4),
                              "y": round(spec["y"], 4),
                              "visible": timestamp >= float(spec["start"]),
                              "group_index": index})
        return specs

    def visible_word_specs(self, timestamp: float) -> list[dict]:
        """Expose the exact native glyph specs used for this frame."""
        return list(self._active_specs(float(timestamp)))

    def ink_mask(self, timestamp: float) -> Image.Image:
        mask = Image.new("L", (1080, 1920), 0)
        for spec in self._active_specs(float(timestamp)):
            glyph = spec["glyph"]
            left = int(round(spec["x"] + glyph.outline_left - glyph.pad))
            top = int(round(spec["y"] - glyph.outline.height / 2))
            mask.paste(ImageChops.lighter(glyph.outline, glyph.fill), (left, top))
        return mask

    def _group_ink(self, group_index: int):
        # One bounded field for the whole phrase, including future words, so
        # revealing a new word does not move or regenerate the existing ink.
        if self._ink_group_index != group_index or self._ink_field is None:
            specs = self._compiled[group_index]
            boxes = []
            for spec in specs:
                glyph = spec["glyph"]
                left = int(round(spec["x"] + glyph.outline_left - glyph.pad))
                top = int(round(spec["y"] - glyph.outline.height / 2))
                boxes.append((left, top, left + glyph.fill.width, top + glyph.fill.height))
            left, top = min(b[0] for b in boxes), min(b[1] for b in boxes)
            right, bottom = max(b[2] for b in boxes), max(b[3] for b in boxes)
            self._ink_field = ChippedInk((bottom - top, right - left), seed=self.seed,
                                         coverage=self.texture_coverage, texture_fps=self.texture_fps)
            self._ink_origin = (left, top)
            self._ink_group_index = group_index
        return self._ink_field, self._ink_origin

    def _paste_fill(self, frame: Image.Image, spec: dict, opacity: float, timestamp: float) -> None:
        glyph = spec["glyph"]
        left = int(round(spec["x"] + glyph.outline_left - glyph.pad))
        top = int(round(spec["y"] - glyph.outline.height / 2))
        ink, (origin_x, origin_y) = self._group_ink(spec["group_index"])
        rgba = ink.paint_glyph(np.asarray(glyph.fill, dtype=np.uint8), spec["color"], timestamp,
                               x=left - origin_x, y=top - origin_y, opacity=opacity)
        frame.alpha_composite(Image.fromarray(rgba), (left, top))

    def frame_image(self, timestamp: float, active_specs: list[dict] | None = None) -> Image.Image:
        timestamp = max(0.0, float(timestamp))
        frame = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
        for spec in self._active_specs(timestamp) if active_specs is None else active_specs:
            entrance = max(0.0, min(1.0, (timestamp - float(spec["start"])) /
                                     max(0.001, ENTRANCE_MS / 1000.0)))
            opacity = entrance * entrance * (3.0 - 2.0 * entrance)
            glyph = spec["glyph"]
            outline = Image.new("RGBA", glyph.outline.size, (*_OUTLINE, int(round(opacity * 235))))
            outline.putalpha(glyph.outline.point(lambda value: int(value * opacity * .92)))
            left = int(round(spec["x"] + glyph.outline_left - glyph.pad))
            top = int(round(spec["y"] - glyph.outline.height / 2))
            frame.alpha_composite(outline, (left, top))
            self._paste_fill(frame, spec, opacity, timestamp)
        return frame

    def frame_bytes(self, timestamp: float) -> bytes:
        timestamp = max(0.0, float(timestamp))
        active_specs = self._active_specs(timestamp)
        if not active_specs:
            return self._blank_frame_bytes
        return self.frame_image(timestamp, active_specs=active_specs).tobytes()


__all__ = [
    "VERSION", "FONT", "FONT_FILE", "FONT_LICENSE", "FONT_LICENSE_FILE", "COLORS",
    "TEXTURE_SEED", "TEXTURE_INTENSITY", "TEXTURE_COVERAGE", "TEXTURE_STYLE",
    "TEXTURE_UPDATE_RATE", "ENTRANCE_MS",
    "DEFAULT_POSITION", "LAYOUT_VERSION", "group_windows", "group_layouts", "layout_group",
    "default_placement_rows", "choose_position", "build_ass", "SignatureV4Renderer",
]
