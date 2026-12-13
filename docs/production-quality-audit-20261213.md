# PeakCut production quality audit — 2026-12-13

Baseline: main 18385ec1dfd7077529383ac4b2204fcb2e61751d. Scope: source inspection of cinematic planning, story graph/retrieval, source/shot binding, crop, captions, audio, render and quality checks, plus sampling the supplied historical output. This is not an exhaustive runtime audit.

## Findings and changes

- Partial per-shot face trajectories could be applied across unresolved source scenes; an old anchor could survive a cut. Preserve hard-cut semantics, choose a local visible fallback only when speaker identity is not proven, and mark unresolved anchors separately from measured evidence.
- Local face-track IDs are not global speaker identity. Bind production speaker windows spatially to observed faces; forward windows to the sampler. Keep confirmed switches cut-aware and do not replace a known speaker just because a bystander fits the crop.
- Applied crop visibility auditing must retain cut markers. Report clipped samples, unresolved segments and minimum visible fraction without presenting a partial proof as final artistic acceptance.
- Signature V4 placement should use the actual render crop and mirror state, not the pre-render path. Keep existing typography and spacing fixes.
- Story retrieval uses a whole-source index but lexical matching and early adjacent-region probes limited coverage. Downweight common terms and nearby pairs, distribute probes across occupied regions, preserve sparse single-region exploration and prefer genuinely separated source witnesses. All probes remain UNCONFIRMED until exact source-bound semantic links are reviewed. This is not semantic embedding retrieval.

## Remaining priorities

1. Measure final decoded face visibility on real outputs against source observations, including source cuts, occlusions, off-screen speech, rapid movement, and faces wider than a 9:16 fill crop. An impossible crop needs a source-bound alternate shot or an explicit output-format policy; no fabricated evidence or silent letterbox fallback.
2. Improve global semantic concept generation, multilingual retrieval and meaningful context expansion; include visual events without speech only when source evidence exists. Evaluate coherence, hook, payoff, and candidate yield on independent films under the authorized budget. Structural montage integrity is not semantic quality.
3. Improve editorial pacing, reactions, purposeful visual focus, subtitle timing and listening quality on fresh clips, without adding arbitrary transitions or forced cuts.
4. Profile end-to-end cold and warm runs; share immutable film analysis across batch jobs. Do not optimize the subtitle renderer merely on the basis of the historical four-hour job.
5. Establish independent multi-film production acceptance and a human viewer rubric. Technical PASS is not artistic PASS.

## Validation

Isolated Python runs of exact GitHub blob contents: subject framing unit tests 21/21, story retrieval unit tests 9/9. Full checkout was unavailable (github.com DNS resolution failure in the execution environment); full regression suite, production integration tests, movie graph suite and fresh real-film rendering have not been run here. No new paid AI requests. Validate branch on the Windows production checkout before merging. Run the existing targeted framing, retrieval, movie graph, transport, caption and render resilience tests, then python tests/run.py, compileall and git diff --check. Preserve main-first workflow and user files.
