"""Signature V4.3: approved clustered chipped ink (prototype variant C).

Keep the prototype's seeded field, threshold, discrete exposures and RGB
blend. Region painting allows the native renderer to share a phrase field
without allocating a full-frame texture or changing the glyph alpha.
"""
from __future__ import annotations

import numpy as np

COVERAGE = .09
TEXTURE_FPS = 15.0
SEED = 24017
REFERENCE_GLYPH_HEIGHT = 80
STYLE = "chipped_ink_clustered_c"


class ChippedInk:
    def __init__(self, shape, glyph_height=REFERENCE_GLYPH_HEIGHT, seed=SEED,
                 coverage=COVERAGE, texture_fps=TEXTURE_FPS, clustered=True):
        self.h, self.w = shape
        self.coverage = coverage
        self.texture_fps = texture_fps
        self.glyph_height = glyph_height
        self.scale = max(.45, glyph_height / 90.)
        rng = np.random.default_rng(seed)
        H, W = self.h + 128, self.w + 128
        # OpenCV is optional elsewhere in PeakCut; do not make importing the
        # existing caption policies depend on it. Match the approved demo's
        # interpolation when it is available (normal requirements install).
        try:
            import cv2
        except ImportError:
            cv2 = None

        def noise(cell):
            v = rng.standard_normal((max(2, round(H / cell)),
                                     max(2, round(W / cell)))).astype('float32')
            if cv2 is not None:
                return cv2.resize(v, (W, H), interpolation=cv2.INTER_LINEAR)
            # Float32 half-pixel bilinear interpolation, also for downsampling.
            # Pillow's bilinear downsampling adds filtering; use separable
            # NumPy interpolation instead to retain the fine grain.
            ys = np.clip((np.arange(H) + .5) * v.shape[0] / H - .5, 0, v.shape[0] - 1)
            xs = np.clip((np.arange(W) + .5) * v.shape[1] / W - .5, 0, v.shape[1] - 1)
            x0, y0 = xs.astype(int), ys.astype(int)
            x1, y1 = np.minimum(x0 + 1, v.shape[1] - 1), np.minimum(y0 + 1, v.shape[0] - 1)
            fx, fy = (xs - x0).astype('float32'), (ys - y0).astype('float32')
            horiz = v[:, x0] * (1 - fx) + v[:, x1] * fx
            return horiz[y0] * (1 - fy[:, None]) + horiz[y1] * fy[:, None]

        s = self.scale
        coarse = noise(12 * s)
        medium = noise(4.0 * s)
        fine = noise(1.65 * s)
        grit = noise(.85 * s)
        self.field = ((.62 * medium + .52 * fine + .30 * grit + .72 * coarse)
                      if clustered else (.48 * medium + .67 * fine + .42 * grit + .29 * coarse))
        self.field -= self.field.mean()
        self.field /= max(1e-6, self.field.std())
        self.threshold = float(np.quantile(self.field, 1 - self.coverage))

    def mask_region(self, t, alpha, *, x=0, y=0):
        h, w = alpha.shape
        if x < 0 or y < 0 or x + w > self.w or y + h > self.h:
            raise ValueError("Chipped ink region is outside the phrase field")
        k = max(0, int(t * self.texture_fps + 1e-7))
        sx, sy = (k * 11) % 129 + x, (k * 7) % 129 + y
        score = self.field[sy:sy + h, sx:sx + w]
        if not (alpha >= 245).any():
            return np.zeros(alpha.shape, np.float32)
        core = score > self.threshold
        fringe = (score > self.threshold - .25) & ~core
        return (core.astype(np.float32) * .97 + fringe.astype(np.float32) * .36) * (alpha > 0)

    def apply_region(self, rgba, t, *, x=0, y=0):
        if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
            raise ValueError("Chipped ink requires uint8 RGBA")
        m = self.mask_region(t, rgba[:, :, 3], x=x, y=y)
        out = rgba.copy()
        out[:, :, :3] = np.rint(rgba[:, :, :3] * (1 - m[..., None]) + 8 * m[..., None]).astype(np.uint8)
        return out

    def apply(self, rgba, t):
        if rgba.shape != (self.h, self.w, 4):
            raise ValueError("Chipped ink layer does not match phrase field")
        return self.apply_region(rgba, t)

    def paint_glyph(self, alpha, color, t, *, x=0, y=0, opacity=1.0):
        """Apply C before the independent word entrance alpha ramp."""
        rgba = np.empty((*alpha.shape, 4), dtype=np.uint8)
        rgba[:, :, :3] = color
        rgba[:, :, 3] = alpha
        rgba = self.apply_region(rgba, t, x=x, y=y)
        rgba[:, :, 3] = np.clip(alpha.astype(np.float32) * float(opacity), 0, 255).astype(np.uint8)
        return rgba
