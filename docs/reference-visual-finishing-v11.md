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
Local exact module/test blob checks: tests/test_visual_editing.py and tests/test_visual_finishing.py, 12 passing tests on FFmpeg 7.1.5, including 36-frame zoom render and 60-frame, 2.000-second concat/AAC synthetic render. Full repository regression, Windows render, actual saved-plan A/B, new narrative reframe selection and climax montage planning remain NOT_RUN or unimplemented. Publishing Intelligence main 3628953 is included in the branch; verify both in the full suite before merge. Human visual and listening acceptance remains NOT_RUN.

## Exposure and timing regression found during reference stress tests

Four 1.5-second excerpts from the supplied, already-edited reference videos were processed with identical center crops at 1080x1920, 30 fps. This is a filter stress test, not a reconstruction of the reference style or a production reframe. The first implementation increased near-black pixels on dark source material; the worst case was a cheeseburger insert (12.88% to 26.54% of sampled center ROI pixels below normalized luma 0.025). Corrected the midpoint-contrast root cause: no positive contrast at source proxy brightness below 0.38, conservative positive lift/gamma, split-tone only at 0.38–0.70, sharpness only when measured and not too dark. The final short temporal blend uses 7:1 weights and only the first 0.18 seconds of the single selected accent. Reassert 1/30 clock and consecutive PTS after optional filters to prevent framesync/tmix timestamp drift. Full regression and exact source-matched A/B remain outstanding.

### Final repeated stress test (exact tested V1.1 module blobs)

FFmpeg 7.1.5, 70% intensity, 1.5s per excerpt. Baseline and processed crops identical; 8/8 outputs decoded successfully, each 45 frames at 1080x1920, 30 fps. Sampled center ROI at 2 fps, luma threshold <0.025 for near-black and >0.97 for near-white. These are descriptive pixel fractions, not proof of recovered detail or clipping-free imagery.

| Reference / source time | Near-black baseline | Initial V1.1 | Final V1.1 | Near-white baseline → final |
|---|---:|---:|---:|---:|
| One more lie / 89.8s | 11.04% | 12.27% | 9.34% | 0.07% → 0.09% |
| Friendship / 68.0s | 14.86% | 15.09% | 14.46% | 0.91% → 1.00% |
| Mentalist / 87.0s | 21.91% | 26.89% | 13.45% | 0.00% → 0.00% |
| Cheeseburger / 39.0s | 12.88% | 26.54% | 6.39% | 0.26% → 0.45% |

The dark-scene guard prevented the observed near-black increase in all four excerpts; tiny near-white increases remain measurable. The excerpts already contain creator text, crop and black bars, not produced by PeakCut. For this isolated stress test the cheeseburger accent was explicitly selected to exercise bloom and temporal blend (not a claim that the full planner selected it). Inputs emitted H.264 mmco warnings during source seeks; every final output full decode exited zero. No audio in these previews. No human acceptance, unedited source-matched A/B, full suite or Windows validation. The synthetic render separately verified 60 frames and 2.000s video/audio.

Commands actually run in an isolated temporary module directory: python -m unittest discover -s tests -p 'test_visual*.py' -v (12 tests); python -m compileall -q studio tests (only the two visual modules and two test files); FFmpeg/FFprobe on the eight local preview files. Tested blob SHAs: visual_editing.py e45fd8b50020098dcb55392a2eb1ebd4a7bddc61; visual_finishing.py 618ea1766a625923f48ced0b89cf27cae46ec858; test_visual_editing.py b64b9104f594e02c5cded0864cab614cc76f5b93; test_visual_finishing.py 549cc65eac37dd36aafb854ddde64db374af0572.
