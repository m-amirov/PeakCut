---
name: film-production
description: Produce multiple 30–60 second vertical movie edits from an authorized local film using Codex as the editor and PeakCut's direct EDL tools. Use for making clips, not developing the application.
---

# Codex Native Production V1

Read docs/codex-native-production-v1.md and AGENTS.md. Do not edit application code, install models, use paid external providers, upload or publish during production. Use authorized local source media only. Use the existing PeakCut skills for discovery, direction, ASR, reframe, reference analysis and viewer judgment; use the direct EDL contract instead of the штатный AI Director.

1. Choose an explicit source and audio stream, requested count (default 5), unique workspace under tmp. Run init. Reuse a matching full-source canonical ASR index if available; otherwise index using the already installed local model. Run scenes once. Keep artifacts.
2. Page catalog over the WHOLE source; read every page and save a coverage ledger and ranked shortlist. Use $peakcut-audience-discovery and $peakcut-cinematic-direction. Prefer comedy, memes, emotional stakes and context that an unfamiliar viewer understands. No invented dialogue, plot, or timestamps. Verify candidates with inspect and source audio; use visual-only beats only with actual frame evidence.
3. Use $film-direct-edl to build one batch EDL, select distinct stories, choose the shortest naturally complete 30–60s duration, validate, and save the shortlist including rejected candidates.
4. Use $film-caption-audio to check speech, position native Signature captions and choose optional licensed local Pixabay music. Use $peakcut-smart-reframe for source-bound crop centers. Split at real cuts when appropriate; do not make a face detection claim without evidence.
5. Render one clip first; inspect before/after, then render the others if no systemic problem. Every output is a draft. Use $film-output-review in a separate reviewer session if available, or clearly mark self-review. Evidence must bind to actual MP4 hashes.
6. Repair only confirmed defects with a new revision (maximum two), preserve prior results. No repeated full-film analysis. If tools cannot fix the issue or listening is unavailable, stop with BLOCKED, not PASS.
7. Save title/description/tags as draft metadata only, EDL, technical evidence, review, source/license provenance and elapsed time. No publication or copyright clearance claim. Report actual agent quota when known; otherwise NOT_MEASURED.

Before each render run framing-preview for the final EDL. Open EVERY page: source / vertical crop / native captions. Correct wrong centers and caption placements before expensive rendering; regenerate previews when EDL changes. A generated preview is not a visual PASS. Existing blocked r0 drafts can receive new honest review with defects and then r1; do not rebuild film caches.
