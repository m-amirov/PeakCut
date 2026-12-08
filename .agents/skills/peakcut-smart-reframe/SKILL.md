---
name: peakcut-smart-reframe
description: >-
  Use for Active Speaker, face tracking, subject continuity, vertical crop geometry and Smart Reframe defects in PeakCut.
---

# Smart Reframe
Inspect studio/cinematic_active_speaker.py, cinematic_contract.py, cinematic.py and relevant foreground/active-speaker tests. Respect source and output coordinate systems, timestamps and current vertical product contract.

1. Reproduce the failed interval. Record source geometry, rotation, shot boundaries, face tracks, selected audio track and audiovisual speaker evidence. Distinguish visible faces, identity continuity and actual speaker confidence; the largest face is not automatically the speaker.
2. Select framing from the narrative subject (speaker, listener reaction or meaningful action). Reset or reconcile tracking at shot changes; preserve composition and avoid rapid pan/zoom, edge clipping or switches driven by one noisy observation.
3. Prove the crop remains within the source and protects the relevant subject throughout the interval, including between sampled points. Use an existing supported static anchor when dynamic trajectory is unproven and it can meet the contract. Do not claim a safe fallback when it cannot. No letterbox/blur/overlay workaround for Cinematic Story.
4. Trace uncertainty (occlusion, offscreen speech, multiple speakers, no face, dubbing) and use existing conservative behavior. Do not hallucinate identities or equate tracking confidence with semantic correctness.
5. Check a targeted fixture and representative frames/motion from the exact output, including shot transitions, speaker changes and edge cases. Report geometry/trajectory evidence separately from human visual quality. Do not lower existing safety thresholds just to pass a render.

For performance issues use peakcut-media-performance; for editorial subject selection use peakcut-cinematic-direction. Do not introduce a new detector or model merely to repair one bad crop.
