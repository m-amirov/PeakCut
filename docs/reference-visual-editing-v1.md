# Reference-Driven Visual Editing V1 — experimental foundation

Status: implementation candidate; actual reference clips and real source renders have not been evaluated. Do not treat this as reference-style parity or a production release.

## What changes

New adaptive Cinematic Story jobs use reference-visual-v1; older persisted options without a marker keep legacy. Existing visual presets, intensity and individual toggles are respected. The natural preset uses the existing post-selection editorial profile as a weak proxy, never as measured genre or audience evidence. Explicit emotional, phonk, dark and film presets take precedence.

A bounded per-segment grade, restrained smooth punch-in and optional subtle music-marker lift are added before the existing caption pass. Punch-in requires dense sampled source boxes and the full rendered crop-centre envelope to fit the narrower viewport; without sufficient evidence it is omitted. No new source intervals, speed changes, dialogue modifications, overlay assets or paid AI calls are introduced. Existing vignette/grain remain available. No extra quality gate is added. Effects report records planned graph decisions, not artistic acceptance; successful render/decode must be established separately.

## Reference evidence / remaining scope

Previously identified channels: DarkEd1tRus, skeles_edit, Yukimmiko, 4ESH1R. Only channel identifiers were available for this implementation; no reference video was analyzed. No numerical style setting is presented as a measured reference property. The action/hype profile is reserved until reliable motion/style evidence exists. No new speed ramps, motion blur, camera shake, flash, bloom/halation or reframe selection algorithm are implemented in this slice. These require representative footage and A/B evaluation, not automatic defaults.

Follow the project skills peakcut-reference-analysis, peakcut-cinematic-direction, peakcut-smart-reframe, and peakcut-viewer-judgment. Analyze authorized local reference clips, time-code cuts, grade, zoom and accents, distinguish measurement from inference, and calibrate profiles with a held-out sample. Re-render the same saved edit plan with visual_editing_policy legacy and reference-visual-v1 (rerender accepts this setting); preserve the baseline MP4 and artifacts outside the rerender output path first. Compare the same frames, audio, caption timing, source intervals, crop containment and full playback. A user must judge the artistic result. Never claim reference equivalence from synthetic tests.

## Verification

Run python tests/test_visual_editing.py, existing Stage 6F and Story profile/integration tests, then python tests/run.py per AGENTS.md. On the user's Windows machine additionally verify real 30–60 s MP4s, FFprobe, full decode, runtime, and unchanged original speech and Signature V2.1. No paid calls needed for saved-plan re-render. Until completed, production acceptance is NOT_RUN.
