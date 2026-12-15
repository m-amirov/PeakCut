# Agentic Editor V1 — experimental offline handoff

The feature is off by default. Set PEAKCUT_AGENTIC_EDITOR=1 only in a local
pilot environment for Story First jobs, with the existing scene selector
enabled. No new dependencies or paid-provider fallback are introduced in
the offline Story First exchange.

## Flow

1. Keep the existing source analysis, canonical speech index, graph and
   candidate admission. The Story First exchange exports
   agentic-editor-<digest>-request.json inside the job directory.
2. The offline editor reads its prompt and schema and writes the named
   answer file with {"request_digest": "...", "answer": { ... }}. Use only
   supplied source evidence IDs. Missing/stale answers fail closed. The
   original candidate and graph validation remains mandatory.
3. Existing direct planner and native renderer still own renderability.
   If a reviewed candidate cannot be admitted, do not call the paid Director.
4. A technically valid native candidate is checked against an output-bound
   review. Missing/failed review or listening evidence leaves result.draft.mp4
   with the review request, not a new successful result.mp4.

The separate CLI can prepare and validate whole-arc variants using existing
graph artifacts and validate an output-review artifact:

    python -m tools.agentic_editor prepare --graph graph.json --variants variants.json --output packet.json
    python -m tools.agentic_editor select --graph graph.json --packet packet.json --answer answer.json --count 3 --output selection.json
    python -m tools.agentic_editor review --video result.draft.mp4 --duration 32 --review review.json --output checked.json

For the CLI select command, answer.json is the direct schema response (not
the production exchange wrapper). Output paths must be new files.
The review object contains output_sha256, full_timeline_reviewed, dimensions
(technical, visual, editorial, caption, listening; each with status and
evidence), and defects (kind, severity, start, end, evidence). Defect kinds
are framing, caption, audio, edit_boundary; severity P0/P1. These assertions
are external reviewer evidence, not a substitute for decode or listening.
Publication and rights remain separate NOT_RUN states.

The bounded repair API accepts caller-provided native render/review
callbacks, performs at most two repairs, checks the output hash and refuses
a same-path or same-content retry. It is not yet a production crop/ASR
repair executor. Native draft resume, repair callback wiring, full real
film A/B, visual and listening acceptance are required before merge.

## Caption change

Native Signature V4 retains Oswald Bold, white/yellow palette, the approved
C chipped-ink texture (9%, 15 Hz), word reveal and original timing. The new
reference-compact-v1 layout uses a narrower block (560 px maximum nominal
width on a 1080 px canvas), smaller helper words, stronger relative accents,
measured line heights and a stable shared left edge. Adaptive positioning
still consumes the existing reframe evidence. Preview cache is invalidated.
The diagnostic ASS is not the native RGBA render. Existing rendered MP4s
are not rewritten. This is a reference-informed approximation, not a claim
of pixel parity; compare native output with the actual reference MP4s.

Caption semantic triage flags isolated suspicious Cyrillic letters and
malformed display text with timestamps; it does not rewrite words based on
spelling alone. Confirm corrections against source audio and canonical IDs.

## Release gate

Run targeted and full regression tests, verify native RGBA pixels, FFprobe
and full decode, and test the offline request/resume path and repair
callbacks on a second real film. Record actual measured duration, framing,
caption errors, diversity, time/RAM/VRAM, paid usage and listening. Do not
merge or enable by default until production A/B demonstrates improvement.
