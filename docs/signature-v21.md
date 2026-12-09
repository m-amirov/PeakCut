# Signature 2.1 typography and word motion

The unchanged upstream Montserrat Black font is bundled from
[Montserrat](https://github.com/JulietaUla/Montserrat/tree/555facfb2a18c72c3c0380f0d9c0f060453a9058),
`fonts/ttf/Montserrat-Black.ttf`, Git blob
`b4359a040f6ccf3f87a2ae3bf7312e4f2baf3a95`, weight 900, full Russian uppercase
alphabet. The existing OFL-montserrat.txt applies to both Montserrat faces.

Signature 2.1 centers native lines rather than computing absolute positions
from measured individual word widths. Other words are alpha-masked in each
word event, so libass determines the real space and glyph advances. Every
word event starts no earlier than its ASR onset. The 200 ms entrance moves
up 12 px and scales from 80% to 100% horizontally, and from 80% to 108%
to 100% vertically. Horizontal overshoot is intentionally avoided to limit
collisions. Brief words are immediately visible. All profiles use the
same captions; existing V1/V2 plans retain their stored rendering policy.
No change to narrative pacing, source intervals, speech or AI.
