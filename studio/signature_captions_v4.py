"""PeakCut Signature V4: a deterministic RGBA caption layer with animated ink.

Signature V4 deliberately keeps the V3.1 grouping and timestamp contract, but
does not ask libass to fake an animated texture.  The layer renderer draws the
already-planned glyph masks into a streamed RGBA frame sequence.  Texture is a
smooth, seeded spatial field rather than per-frame random noise, so the same
seed and timestamps produce the same pixels.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

from . import signature_captions_v3 as v3


VERSION = "peakcut-signature-v4"
FONT = "Oswald"
FONT_FILE = "Oswald-Bold.ttf"
FONT_LICENSE = "SIL Open Font License 1.1"
FONT_LICENSE_FILE = "OFL-oswald.txt"
FONT_PATH = Path(__file__).resolve().parent / "fonts" / FONT_FILE
COLORS = {"white": "#F5F5F5", "signature_yellow": "#FFD84D"}
DEFAULT_POSITION = dict(v3.DEFAULT_POSITION)
TEXTURE_SEED = 24017
TEXTURE_INTENSITY = 0.16
TEXTURE_UPDATE_RATE = 15.0
ENTRANCE_MS = 120
OUTLINE_PX = 4
SPACING = 2.0
MAX_WIDTH = v3.MAX_WIDTH
MAX_HEIGHT = v3.MAX_HEIGHT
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
        return 1.08
    token = "".join(char for char in str(text).upper() if char.isalnum())
    return 0.95 if len(token) <= 3 else 1.0


def layout_group(group, measure=_measure, *, available_width: float = MAX_WIDTH) -> dict:
    """Use V3.1's stable line choice and add bounded per-word sizing."""
    base = v3.layout_group(group, measure, available_width=available_width)
    lines = []
    for source in base["lines"]:
        words = source["words"]
        accents = dict(source.get("accent_words") or {})
        factors = [_word_factor(word[0], index in accents)
                   for index, word in enumerate(words)]
        sizes = [max(1, int(round(float(source["size"]) * factor))) for factor in factors]
        widths = [float(measure(word[0], size)) for word, size in zip(words, sizes)]
        width = sum(widths) + max(0, len(words) - 1) * SPACING
        scale = min(float(source.get("scale") or 1.0), float(available_width) / max(width, 1.0))
        if scale < v3.MIN_SCALE:
            # Keep whole words and readable glyph proportions.  Reduce the
            # selected word sizes before allowing x compression below V3's
            # established floor.
            reduction = max(0.82, float(available_width) / max(width, 1.0) / v3.MIN_SCALE)
            sizes = [max(1, int(round(size * reduction))) for size in sizes]
            widths = [float(measure(word[0], size)) for word, size in zip(words, sizes)]
            width = sum(widths) + max(0, len(words) - 1) * SPACING
            scale = min(1.0, float(available_width) / max(width, 1.0))
        lines.append({**source, "word_sizes": sizes, "word_factors": factors,
                      "width": width, "scale": scale})
    max_size = max((max(line["word_sizes"]) for line in lines), default=v3.SIZE)
    line_step = max(94.0, min(142.0, max_size * .74))
    block_width = max((line["width"] * line["scale"] for line in lines), default=0.0) + 24
    block_height = max_size + line_step * max(0, len(lines) - 1) + 34
    return {**base, "lines": lines, "block_width": block_width,
            "block_height": block_height, "line_step": line_step,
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


def choose_position(samples, previous=None, block_width=None, block_height=None, *, layout=None):
    """Reuse V3's conservative position candidates and hysteresis behavior."""
    return v3.choose_position(samples, previous or DEFAULT_POSITION,
                              block_width, block_height, layout=layout)


def build_ass(rows, duration: float, measure, *, positions=None) -> str:
    """Write a diagnostic-compatible ASS; V4 rendering never burns this file."""
    from . import signature_captions_v3
    ass = signature_captions_v3.build_ass(rows, duration, measure, positions=positions)
    return "; PeakCut Signature V4 diagnostic ASS; native output uses RGBA stream\n" + ass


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
                 measure=_measure, positions: dict | None = None):
        self.rows = [dict(row) for row in rows or []]
        self.duration = max(0.0, float(duration))
        self.seed = int(seed)
        self.measure = measure
        self.groups = list(v3._groups(v3._words(self.rows, self.duration)))
        self.windows = group_windows(self.rows, self.duration)
        self.layouts = [layout_group(group, measure) for group in self.groups]
        self.positions = {int(index): dict(value) for index, value in (positions or {}).items()
                          if isinstance(value, dict)}
        self._glyphs: dict[tuple[str, int, float], _Glyph] = {}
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

    def _glyph(self, text: str, size: int, scale: float) -> _Glyph:
        key = (str(text), int(size), round(float(scale), 5))
        cached = self._glyphs.get(key)
        if cached is not None:
            return cached
        font = ImageFont.truetype(str(FONT_PATH), int(size))
        fill_box = font.getbbox(text)
        outline_box = font.getbbox(text, stroke_width=OUTLINE_PX)
        pad = OUTLINE_PX + 3
        width = max(1, outline_box[2] - outline_box[0] + pad * 2)
        height = max(1, outline_box[3] - outline_box[1] + pad * 2)
        fill = Image.new("L", (width, height), 0)
        outline = Image.new("L", (width, height), 0)
        ImageDraw.Draw(fill).text((pad - fill_box[0], pad - fill_box[1]), text,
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
            advances = [glyph.advance for glyph in glyphs]
            total = sum(advances) + max(0, len(glyphs) - 1) * SPACING * line_scale
            x = float(position["x"]) - total / 2.0
            line_y = float(position["y"]) + (line_index - (len(layout["lines"]) - 1) / 2) * float(layout["line_step"])
            accent_words = line.get("accent_words") or {}
            for local_index, (word, glyph, advance) in enumerate(zip(words, glyphs, advances)):
                original_index = int(line.get("start_index") or 0) + local_index
                compiled.append({"text": word[0], "start": word[1], "end": word[2],
                                 "group_index": group_index, "word_index": original_index,
                                 "x": x, "y": line_y, "glyph": glyph,
                                 "color": _rgb(COLORS["signature_yellow"] if local_index in accent_words
                                               else COLORS["white"]),
                                 "visible": False})
                x += advance + SPACING * line_scale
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

    def ink_mask(self, timestamp: float) -> Image.Image:
        mask = Image.new("L", (1080, 1920), 0)
        for spec in self._active_specs(float(timestamp)):
            glyph = spec["glyph"]
            left = int(round(spec["x"] + glyph.outline_left - glyph.pad))
            top = int(round(spec["y"] - glyph.outline.height / 2))
            mask.paste(ImageChops.lighter(glyph.outline, glyph.fill), (left, top))
        return mask

    def _field(self, width: int, height: int, origin_x: float, origin_y: float, timestamp: float) -> np.ndarray:
        if width <= 0 or height <= 0:
            return np.zeros((max(1, height), max(1, width)), dtype=np.float32)
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        phase = (self.seed % 997) * 0.017

        def field_at(t: float) -> np.ndarray:
            gx, gy = xx + float(origin_x), yy + float(origin_y)
            slow = np.sin(gx / 47.0 + t * 1.8 + phase) + np.cos(gy / 61.0 - t * 1.35 - phase)
            medium = np.sin((gx + gy) / 23.0 + t * 2.7 + phase * .7)
            spots = np.cos(gx / 13.0 - gy / 31.0 + t * 3.2 - phase)
            return np.clip(.5 + .24 * slow / 2.0 + .18 * medium + .08 * spots, 0.0, 1.0)

        # Interpolate deterministic 15 Hz keyframes.  There is no fresh random
        # state per output frame and the spatial motion remains continuous.
        tick = math.floor(float(timestamp) * TEXTURE_UPDATE_RATE)
        fraction = float(timestamp) * TEXTURE_UPDATE_RATE - tick
        left = field_at(tick / TEXTURE_UPDATE_RATE)
        right = field_at((tick + 1) / TEXTURE_UPDATE_RATE)
        return left * (1.0 - fraction) + right * fraction

    def _paste_fill(self, frame: Image.Image, spec: dict, opacity: float, timestamp: float) -> None:
        glyph = spec["glyph"]
        mask = np.asarray(glyph.fill, dtype=np.float32) / 255.0
        texture = self._field(glyph.fill.width, glyph.fill.height, spec["x"], spec["y"], timestamp)
        rgb = np.asarray(spec["color"], dtype=np.float32)[None, None, :]
        brightness = 0.90 + 0.12 * texture[:, :, None]
        alpha_factor = 1.0 - TEXTURE_INTENSITY * (0.22 + 0.78 * (1.0 - texture))
        rgba = np.empty((glyph.fill.height, glyph.fill.width, 4), dtype=np.uint8)
        rgba[:, :, :3] = np.clip(rgb * brightness, 0, 255).astype(np.uint8)
        rgba[:, :, 3] = np.clip(mask * alpha_factor * float(opacity) * 255.0, 0, 255).astype(np.uint8)
        layer = Image.fromarray(rgba)
        left = int(round(spec["x"] + glyph.outline_left - glyph.pad))
        top = int(round(spec["y"] - glyph.outline.height / 2))
        frame.alpha_composite(layer, (left, top))

    def frame_image(self, timestamp: float) -> Image.Image:
        timestamp = max(0.0, float(timestamp))
        frame = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
        for spec in self._active_specs(timestamp):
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
        return self.frame_image(timestamp).tobytes()


__all__ = [
    "VERSION", "FONT", "FONT_FILE", "FONT_LICENSE", "FONT_LICENSE_FILE", "COLORS",
    "TEXTURE_SEED", "TEXTURE_INTENSITY", "TEXTURE_UPDATE_RATE", "ENTRANCE_MS",
    "DEFAULT_POSITION", "group_windows", "group_layouts", "layout_group",
    "default_placement_rows", "choose_position", "build_ass", "SignatureV4Renderer",
]
