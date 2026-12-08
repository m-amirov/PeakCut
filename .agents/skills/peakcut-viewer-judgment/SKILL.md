---
name: peakcut-viewer-judgment
description: >-
  Use for blind evaluation of PeakCut clip quality, humor, retention hypotheses and regression comparison of Discovery, Director or Viewer Judge.
---

# Viewer judgment and evaluation
Own independent quality assessment, not selection or rendering. Inspect studio/brain.py, existing viewer judge and tests/test_viewer_judge.py before changing it. Preserve its current experimental/non-selection contract unless the user explicitly authorizes a behavior change.

1. Define a small fixed evaluation set and rubric before modifying a ranking prompt or montage algorithm. Include weak clips, near misses, different genres and user-rated examples where available. Keep source/clip IDs and hashes; separate calibration from holdout.
2. Blind the reviewer to old/new version, upstream scores and selected model where feasible. Compare the same source, clip request and budget; shuffle display order. Avoid judging a candidate solely from the same model's rationale.
3. Evaluate hook, standalone clarity, payoff, emotional or comedic impact, pacing, ending, speech/subtitle fidelity and framing. For comedy check whether setup/reaction actually makes the joke work. Give concrete time-coded reasons. A score without evidence is a hypothesis.
4. Separate deterministic technical checks (duration, source mapping, decode, crop bounds) from model assessments and human playback/listening. Explicitly record unavailable evidence. A transcript cannot prove visual appeal; a contact sheet cannot prove rhythm or audio quality.
5. Report paired wins/ties/losses, specific regressions, sample size, uncertain cases and cost where measured. Use actual viewer analytics only when available. Model confidence and proxy scores do not establish predicted views or retention.
6. Reuse existing test harness, artifacts and response replay where appropriate; avoid a separate generic evaluation framework or expensive full-source renders for every minor edit. Do not add a hard quality threshold unless justified and authorized.

For a real media deliverable report technical, model and human verdicts separately. Human acceptance remains NOT_RUN when no human review occurred; do not promote a release or claim artistic PASS based on automated evidence alone.
