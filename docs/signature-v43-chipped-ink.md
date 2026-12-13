# Signature V4.3 — Chipped Ink (approved variant C)

The V4 RGBA caption policy (`peakcut-signature-v4`) now uses the approved C
clustered chipped-ink texture rather than the rejected smooth brightness field.
Select the existing Signature V4.3 option in the UI. V4.3 is recommended for new
Story jobs; V3.1 remains available as a stable alternative. Saved word timestamps,
word reveal, font, layout, adaptive
placement, audio and render contracts are otherwise unchanged. Existing V4
plans use the updated texture when rendered again; existing MP4s are untouched.

The procedural field retains the prototype's seed 24017, reference glyph height
80 px at 1080x1920, nominal core coverage 0.09, 15 Hz discrete exposures,
clustered multi-scale weights, threshold and fringe, and dark RGB blend.
Coverage is a field quantile, not a guarantee of identical black-pixel counts
on every glyph. A single phrase-local field is cached while the group is active;
all words share the same texture coordinates. Texture does not change glyph
alpha, outlines or entrance opacity. OpenCV is used when available; the optional
NumPy bilinear fallback may differ slightly in rounding. No new dependency,
font, media asset or external download is required.

The existing V4 renderer still uses the bundled Oswald Bold and current layout,
not the temporary demo font. Approval was for the texture, not a claim that the
entire production caption matches the prototype pixel-for-pixel.

Regression: `python -m unittest discover -s tests -p test_chipped_ink.py`, then
`python tests/test_signature_captions_v4.py` in the normal PeakCut environment.
The latter includes native render/decode and word-layout tests. The legacy
metadata key `texture_intensity` now denotes nominal chipped-ink coverage;
`texture_style` and `texture_coverage` identify the actual effect explicitly.
