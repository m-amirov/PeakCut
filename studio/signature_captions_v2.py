"""Shared caption grouping and legacy migration aliases; no V2 renderer."""
from __future__ import annotations

import math

from .signature_captions import _accent, _time, _words

VERSION = "peakcut-signature-v2"
FONT = "Montserrat Black"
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


def build_ass(rows, duration, measure):
    """Compatibility import: retired versions always render the current Signature."""
    from .signature_captions_v21 import build_ass as current
    return current(rows, duration, measure)
