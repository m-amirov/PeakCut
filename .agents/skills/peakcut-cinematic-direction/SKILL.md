---
name: peakcut-cinematic-direction
description: >-
  Use for Cinematic Story dramaturgy, edit decisions, adaptive 30–60 second duration, pacing, transitions and finishing from source footage.
---

# Cinematic direction and editing
Own the story arc and edit decisions after discovery. Inspect current studio/cinematic.py, cinematic_stage6d.py, cinematic_stage6f.py, cinematic_contract.py, cinematic_finishing.py and relevant duration/production tests as needed. Current code and user requirements govern; do not resurrect obsolete fixed-duration contracts.

- Establish a concise creative intent: hook, setup, escalation, payoff and satisfying end, or an appropriate non-dialogue arc. Preserve chronology and causal/character continuity unless the source supports an intentional alternative. Cut redundant context, not information essential to understand the scene.
- For new Cinematic Story jobs use the established adaptive 30–60 s product contract; preserve legacy fixed jobs as specified in current code. Choose duration from natural semantic boundaries and actual edit-frame accounting, not an arbitrary midpoint. Preserve complete dialogue units, reaction and meaningful pauses. Never pad with freeze frames, repeated shots, empty tails or fabricated audio. Do not accelerate speech merely to fill a target.
- Keep a source-bound edit decision record: source intervals, event/shot IDs, required dialogue units, playback speed, output frames, transitions, duration rationale. Keep source time and output time distinct; account for overlaps and audio mapping. Use the existing planner and renderer; repair root causes rather than bypassing safety checks.
- Choose rhythm from the scene's emotional function and genre: comedy may need a pause/reaction; action can cut faster; emotional scenes need breathing room. Music and effects support the original dialogue, never bury it. Avoid gratuitous effects. Respect current 9:16 Cinematic Story framing policy; no letterbox, blur background or unauthorized overlays.
- Verify representative start, cuts, payoff and end in the exact rendered MP4 if available. Use actual playback and listening where possible; ffprobe/decode and contact sheets establish different facts, not artistic approval.

Handoff to peakcut-asr-dialogue or peakcut-smart-reframe for specialist changes; use peakcut-viewer-judgment for independent review. Preserve existing tests and gates; do not add blanket gates for artistic preferences.

Mandatory current product direction: Cross-Episode Story First (AGENTS.md). Assemble at least two genuinely distinct narrative situations from the same film, preferably three or more, linked by a premise, escalation/contrast and a payoff in another episode. A single scene with many camera cuts or shortened pauses is not a finished production edit. Never manufacture temporal gaps or unrelated inserts. Use eligible Pixabay music as part of finishing unless the user explicitly opts out. For native direct EDL use the executable gate; do not assume the standard planner has been upgraded by this rule alone.
