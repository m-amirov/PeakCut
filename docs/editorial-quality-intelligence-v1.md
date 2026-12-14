# Editorial Quality Intelligence V1 — bounded integration

Independent diagnostic and bounded correction layer, not a second Director, a hard publication gate or a human quality score.
Runs for Cinematic Story before the candidate render and again inside the existing quality_gate; embedded in quality-gate.json, metrics.json and the public cinematic job payload.
No paid calls, new models, or full film analysis. Final three seconds decoded with a bounded 15 s FFmpeg scene-change probe. A short tail cut is a review flag, even if planned; never automatically remove a legitimate reaction or dialogue.
Uses existing subject framing audits, plan roles, caption word intervals and Adaptive Music alignment metadata. Missing data is not acceptance. Hook/pacing/payoff flags are hypotheses, not viewer analytics.

When a terminal segment is an independently proven source-bound `story-vad-gap` with no dialogue overlap, no reaction role and explicit scene-boundary evidence, the correction pass may remove that segment. It is bounded to two cycles and five seconds, checks cancellation before each cycle, preserves the prior plan until the corrected plan passes validation, rebinds music metadata, and reuses captions when retained dialogue is unchanged. Ambiguous, dialogue-bearing, reaction or evidence-incomplete tails remain `REVIEW_REQUIRED`.

The Signature accent fallback excludes common Russian prepositions and particles. Explicit phrase accents remain unchanged. The existing Story mirror policy is not changed.

## Validation required before merging

On the Windows checkout run baseline and final python tests/run.py; targeted editorial, signature V3/V4 and production quality tests; compileall, pip check, git diff --check. Replay the 53.233 s PR10 clip with the source, plan and crop evidence; investigate the late decoded cut around 52.867 s and the lost visual focus against source frames. Fix the verified root causes with minimal regression-tested changes; do not automatically trim or change crop without source and retained-dialogue proof. Validate new output against the baseline using paired human playback/listening and exact source evidence. No paid calls by default. Keep artistic/listening acceptance separate. No merge before mandatory gates pass.

Production correction is implemented and regression-tested. Mechanical validation of the isolated PR10 replay passes for the improved candidate; editorial identity/focus, artistic acceptance, listening acceptance and publication readiness remain separate gates and are not inferred from that mechanical PASS.

The reproducible local evidence package is under `tmp/editorial-quality-v1-validation-20261214/validation-report.md` and is intentionally outside Git.

## Initial real-file evidence

The exact diagnostic module detected a decoded scene change at 52.867 s in both supplied 53.233333 s PR10 exports (0.366 s before end), with about 1.3 s probe time per file. No source plan was available here, so planned-cut correspondence is unknown. This demonstrates detection, not a repaired ending or a confirmed root cause.
