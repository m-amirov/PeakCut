# Visual Editing Intelligence V1.1 — Reference Calibration & Cinematic Finishing

Implementation candidate. Four supplied edited reference MP4s and their time-coded evidence informed the direction; unedited matching film sources are unavailable. This is reference-informed calibration of heuristics, **not** reproduction of LUTs or source-matched artistic acceptance.

## Runtime
- New adaptive Cinematic Story uses reference-visual-v1.1. Explicit V1 or legacy still work; existing persisted jobs without a marker keep legacy. Existing intensity and effect toggles are reused.
- New plans carry bounded cached scene brightness, sharpness and motion proxies. No repeated full-source analysis, paid model calls, raw media in Git or new runtime dependencies. Old plans without the fields get a mild grade; no invented source measurements.
- Source-conditioned gamma and contrast avoid further darkening already dark clips or strong highlights. Restrained cold shadows/warm highlights and luma-only detail are based on the observed style, not an asserted exact match. These are full-source proxy features, not a histogram of the final crop.
- New punch-in uses a smooth approach and hold, not a sinusoidal zoom back out. Existing sampled subject containment remains necessary; no change to the reframe/selection algorithm.
- At most one semantic impact on an existing late payoff/climax/resolution action/object cut, only when source dialogue index and retained windows allow it. No arbitrary ending montage, no inserted clips, no changes to source time, audio or caption clock. Emotional and neutral profiles do not force accents.
- Highlight-only luma bloom uses a small downscaled mask; subtle single brightness lift decays within 0.45 seconds. Two-frame weighted motion blending is optional for stronger motion and intensity, not optical-flow blur. No white flash/strobing, external overlays or letterbox. No speed ramp or camera shake introduced.
- New filters run before Signature V2.1. Optional graph removed before inline graph crop fallback; recognized filter-graph failure retries once without optional effects. Audio and existing technical gates remain unchanged. Reports describe planned graph, not artistic approval.

## Verification and release
Local exact module/test blob checks: tests/test_visual_editing.py and tests/test_visual_finishing.py, 11 passing tests on FFmpeg 7.1.5, including 36-frame zoom render and 60-frame concat/AAC synthetic render. Full repository regression, Windows render, actual saved-plan A/B, new narrative reframe selection and climax montage planning remain NOT_RUN or unimplemented. Do not merge before the mandatory project checks and reconciliation with Publishing Intelligence. Human visual and listening acceptance remains NOT_RUN.
