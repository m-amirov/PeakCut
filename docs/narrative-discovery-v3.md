# Narrative Discovery V3 and Adaptive Music Intelligence V1.1 audit

Baseline: a83a1213e2ebee35bb064f0ef442097c25b0d23e. GitHub baseline labels Adaptive Music V1, not V1.1. Changes here provide V1.1 soundtrack timing corrections, not a new music library or complete new music selector.

## Narrative Discovery V3

- Reuse the production semantic movie index and its bounded dense neighbors; no additional encoder or provider call.
- Build chronological three-event hypotheses from two semantic retrieval edges with score at least 0.48. Limit incoming/outgoing edges per event to six. Require sufficient available moment capacity and source discontinuity; the exact packet witness must independently satisfy chronology, non-overlap, 30–60 seconds and packet limits.
- Editorial lenses: comedy/reaction, revelation, character/emotion, action/consequence, setup/payoff, generic dramatic context. Cues are hypotheses, not facts, and do not establish causal relationships or viewer quality.
- Reserve up to three chain slots within existing concept budget, alongside pairs, nonlexical retrieval and exploration. No forced three-event edit. Existing pair and expansion paths remain. No schema expansion, extra provider request, or automatic paid call. Transport version 1.4.0 invalidates old Story First approvals via existing cache version.
- Dedicated prompt asks independent exact link review for adjacent events, rejects superficial similarity and unrelated padding. Existing graph validation, source-bound link review, whole-arc review where required, planning and montage integrity remain authoritative. No automatic approval from the new layer.
- Remaining: full-film quality evaluation, visual-only assembly, explicit batch exclusion-aware retrieval before packet generation (existing downstream exclusions remain), artistic pacing and composition-aware shot selection.

## Adaptive Music V1.1 source review

Baseline local music selection filters rights/content-ID metadata, checks duration, ranks mood/energy/rhythm/structure/history, and snapshots selected bytes. NCS local policy is not proof of publication rights. No rights policy was relaxed.

Confirmed code defects:
1. Auto alignment targeted a fixed 70% of runtime even if the finished plan had an explicit payoff/climax. Story First now rebinds soundtrack metadata after the dialogue/caption clock is prepared, respecting manual sync, intro delay and full-window duration contract. The report distinguishes requested target, actual estimated peak, residual error, and peaks outside the available window.
2. Saved plan music replacement set sync_error_frames=0 for any nearest marker. Now report measured timeline minus marker-offset+delay at 30 FPS, or unknown if outside the music window. This is metadata-based timing, not decoded beat verification.
3. Saved plan replacement could keep the old track ID/title. Update these fields from the new snapshot; manifest includes selection components and explicit estimated marker provenance.

Source intervals, caption timings, video and dialogue are not modified by the rebind. Existing no-retime, manual gain, ducking, rights and audio-only balance retry are preserved. Ordinary user track replacement still renders the saved plan; do not describe that as audio-only. The older music_payoff module has an explicit active-speaker vertical exclusion; this stage does not change it. Auto track choice still occurs before final story planning using options, not the finished narrative. Listening, final mixed-audio alignment, actual output identity, track suitability and loudness are not proven by this source audit.

## Validation

Isolated Python execution on exact Git blob copies: Narrative Discovery 5/5, Adaptive Music V1.1 timing 5/5, Story Arc Retrieval 11/11. compileall on six tested files passed. Full checkout failed DNS; production graph/transport, real music rendering, full suite before/after, independent film tests and listening remain NOT RUN. No paid calls made. Keep draft until local required gates pass.
