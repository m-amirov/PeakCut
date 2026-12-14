# Editorial Quality Intelligence V1 — initial integration

Independent diagnostic layer, not a second Director, a hard publication gate or a human quality score.
Runs for Cinematic Story inside the existing quality_gate; embedded in quality-gate.json and metrics.json.
No paid calls, new models, or full film analysis. Final three seconds decoded with a bounded 15 s FFmpeg scene-change probe. A short tail cut is a review flag, even if planned; never automatically remove a legitimate reaction or dialogue.
Uses existing subject framing audits, plan roles, caption word intervals and Adaptive Music alignment metadata. Missing data is not acceptance. Hook/pacing/payoff flags are hypotheses, not viewer analytics.

The Signature accent fallback excludes common Russian prepositions and particles. Explicit phrase accents remain unchanged. The existing Story mirror policy is not changed.

## Validation required before merging

On the Windows checkout run baseline and final python tests/run.py; targeted editorial, signature V3/V4 and production quality tests; compileall, pip check, git diff --check. Replay the 53.233 s PR10 clip with the source, plan and crop evidence; investigate the late decoded cut around 52.867 s and the lost visual focus against source frames. Fix the verified root causes with minimal regression-tested changes; do not automatically trim or change crop without source and retained-dialogue proof. Validate new output against the baseline using paired human playback/listening and exact source evidence. No paid calls by default. Keep artistic/listening acceptance separate. No merge before mandatory gates pass.

This initial implementation is diagnostic and a subtitle fallback fix, not completed editorial optimization. Full production repair and evaluation remain open.

## Initial real-file evidence

The exact diagnostic module detected a decoded scene change at 52.867 s in both supplied 53.233333 s PR10 exports (0.366 s before end), with about 1.3 s probe time per file. No source plan was available here, so planned-cut correspondence is unknown. This demonstrates detection, not a repaired ending or a confirmed root cause.
