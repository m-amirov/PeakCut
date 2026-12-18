# Codex Native Production V1 (experimental)

Codex makes decisions; a local Python CLI owns source-bound validation, media evidence and native rendering. This branch is based on main, not PR #15. No existing runtime, web UI, planner or Agentic Editor changes. No provider calls; Codex subscription quota is separate and not measured by the tool. Existing PeakCut local model/library and installed FFmpeg are required. No model or media added to Git.

## Current production mode — Codex as Video Editor V1

Codex owns all creative and editorial decisions from source discovery to final cut: story, hook, shot choice, pacing, source-cut boundaries, speaker/reaction focus, static/dynamic crop keyframes, subtitle corrections based on actual audio evidence, caption positions, music selection/offset/levels, supported visual finishing, and revision decisions. PeakCut is the instrument layer, not a competing director. Use automated tools where they help, not as the primary source of editorial decisions. A BLOCKED solver or association proposal does not veto an alternative independently measured, editor-authored crop or a better source angle. YuNet independent geometry, actual preview/render evidence, source/word binding, approved caption style, music eligibility and final admission remain required; no false boxes, fabricated identity, fake listening, or disabling gates. SFace and measured trajectory proposals are optional aids, not prerequisites for a manually authored trajectory. If required faces cannot be verified under the existing final gate, choose a better source plan or retain BLOCKED.

Use the new pre-EDL workshop to inspect and audition short source intervals and alternative framing without first committing to a complete story EDL. Codex may use temporary local scripts, FFmpeg and available local tools for creative exploration in a unique workspace; never silently patch production code, add dependencies, use paid services or publish as part of editing. Experimental effects or alternate renderers must be clearly labeled diagnostics and cannot inherit native production acceptance. Preserve source, caches, historical drafts and rights evidence. Full native production still goes through the shared deterministic renderer and its exact checks. Do not promise human-equivalent full-motion viewing or listening when not available. Use a separate reviewer context if available; otherwise disclose self-review.

The previous Holiday/transfer/association benchmarks are frozen historical diagnostic work, not ongoing prerequisites for this editor-led pilot. Do not repeat them or tune models in this task. Resume one new cross-episode pilot, one clip only first, with deliberate shot selection and cheap pre-render experimentation. No new algorithm development unless a concrete tool defect blocks production. Measure outcome, elapsed time, number of draft shots/alternatives and actual repairs; prefer a useful clip over a larger stack of reports.

See docs/codex-as-video-editor-v1.md for the EDL-free shot workshop.

## Quick start (PowerShell, repository root)

    python -m tools.codex_production --help
    ffprobe -v error -show_streams -of json "D:\Films\film.mkv"
    $w = "tmp\codex-native-001"
    python -m tools.codex_production init --workspace $w --source "D:\Films\film.mkv" --audio-ordinal 0 --language ru --count 5
    python -m tools.codex_production index --workspace $w
    # Or index --workspace $w --reuse path-to-canonical-index.json [--coverage path-to-vad-coverage.json]
    python -m tools.codex_production scenes --workspace $w
    python -m tools.codex_production catalog --workspace $w --start 0 --end 300
    python -m tools.codex_production inspect --workspace $w --name candidate-01 --start 120 --end 145 --frames 16
    python -m tools.codex_production status --workspace $w
    python -m tools.codex_production music-catalog --workspace $w
    python -m tools.codex_production recheck --workspace $w --name phrase-01 --start 123 --end 129
    python -m tools.codex_production validate --workspace $w --edl "$w\edl.json"
    python -m tools.codex_production caption-plan --workspace $w --edl "$w\edl.json" --clip clip-01
    python -m tools.codex_production render --workspace $w --edl "$w\edl.json" --clip clip-01
    python -m tools.codex_production inspect --workspace $w --clip clip-01 --name review-01-a --start 0 --end 20
    python -m tools.codex_production review --workspace $w --clip clip-01 --review "$w\review-01.json"

Select the actual audio ordinal (zero-based among audio streams), not global stream index. Inspect metadata and audio, don't assume track 0 is Russian. Continue catalog through the entire duration in <=600s pages. Pages are saved to catalog/ and complete page coverage is an admission gate; this proves generation, not agent reading or story understanding. Read every page. The status command reports progress without restarting analysis. Inspect is at most 30 seconds/24 frames per request; returns separate WAV and timestamped contact sheet. A WAV file alone is not listening evidence. A failed render directory is retained; start a fresh workspace for a repeated engineering smoke rather than overwriting evidence. ASR uses the installed local model and overlapping checkpointed windows; matching full-source indices can be imported with coverage proof. No source-file writes. Do not put workspace inside tracked source locations; never commit media, transcripts or temporary output.

## Direct EDL JSON

Illustrative shape only; numbers and IDs must be obtained from actual catalog and source evidence. All frame numbers refer to source seconds * 30, not encoded source frame indices. Clip timeline is hard-cut concat, no playback speed changes or fabricated frames. An actual EDL must contain exactly the requested number of clips.

    {
      "version": "codex-native-production-v1",
      "source_sha256": "...",
      "manifest_digest": "...",
      "speech_digest": "...",
      "audio_ordinal": 0,
      "clips": [{
        "id": "clip-01",
        "title": "Short title",
        "story": "Self-contained conflict and resolution",
        "story_type": "dialogue",
        "duration_reason": "Complete payoff, no padding",
        "beats": {
          "hook": {"source_frame": 3000, "reason": "actual hook", "word_ids": ["actual-id"]},
          "setup": {"source_frame": 3120, "reason": "actual context", "word_ids": ["actual-id"]},
          "escalation": {"source_frame": 3400, "reason": "actual escalation", "word_ids": ["actual-id"]},
          "payoff": {"source_frame": 5400, "reason": "actual later payoff", "word_ids": ["actual-later-id"]}
        },
        "shots": [{
          "start_frame": 3000, "end_frame": 3480, "center_x": 0.5, "center_y": 0.5,
          "intent": "source-bound premise",
          "framing_evidence": "inspect artifact and frame times"
        }, {
          "start_frame": 5100, "end_frame": 5580, "center_x": 0.5, "center_y": 0.5,
          "intent": "source-bound consequence",
          "framing_evidence": "inspect artifact and frame times"
        }],
        "story_edit": {
          "policy": "cross-episode-story-first-v1",
          "premise": "actual connecting premise",
          "cross_episode_payoff": "actual later consequence",
          "episodes": [
            {"start_frame": 3000, "end_frame": 3480, "episode": "earlier situation",
             "function": "premise", "connection": "establishes cause", "source_evidence": "actual inspection"},
            {"start_frame": 5100, "end_frame": 5580, "episode": "later situation",
             "function": "payoff", "connection": "reveals consequence", "source_evidence": "actual inspection"}
          ]
        },
        "caption_corrections": [],
        "caption_positions": {},
        "music": {"track_id": "actual-eligible-library-id", "offset": 0, "gain_db": -24}
      }]
    }

Catalog supplies manifest/speech digests. A visual beat without word IDs needs visual_evidence. Adjacent camera cuts preserve continuous words; removed intervals may not split words. Distinct clips cannot overlap source intervals. Maximum 24 shots per clip, 6 clips per batch, 30–60s exact frame budget. Each shot has a static center or bounded shot-local crop keyframes; no identity claim. If a safe fullscreen crop is geometrically impossible, reject or mark unresolved; no implicit blur/background fallback. Source with unsupported SAR/rotation is blocked.

Use recheck on an original-source interval of at most 20 seconds to save a second local ASR hypothesis and original WAV. This is REVIEW_REQUIRED, not a confirmed rewrite. Use caption-plan before render to inspect exact native group indices, bounds and mapped words. Caption correction rows: word_id, source_text, action (replace/remove), display_text for replace, source_audio_verified=true, evidence citing actual source audio. Native renderer consumes only mapped display words; canonical source index remains unchanged. Optional caption_positions keys are native group indices (stringified) with integer x/y in 1080x1920 output coordinates; full measured block must fit safe area for explicit position. Use native caption-timeline group data and source/output contact sheets; no automatic face detection in this CLI. Default renderer on this branch is Signature V4.4 Light Slow (3%, 10 FPS). No promise of reference parity. Music: {track_id, offset, gain_db} referencing an eligible existing local library track. music-catalog reads imported metadata without modifying the index. The file hash must match recorded SHA-256. Require confirmed Pixabay provenance, license and eligible Content ID observation. Missing eligible music blocks normal rendering; null requires explicit user authorization and --allow-no-music. Final audio includes original speech and sidechain ducked music when admitted; compare listening. No rights determination.

## Evidence and repair

Each clip/revision has immutable clip.json, edl.json, admission.json, filter.txt, base.mp4, result.mp4, captions-timeline.json, native layer/pixel evidence, publication-draft.json and technical.json. Optionally add publication: {description, tags} to each clip. If missing, metadata remains INCOMPLETE. FFprobe counts decoded frames and full decode is mandatory. Pixel checks compare actual native overlay against retained caption-free base. Final native caption layer uses existing libx264 path; optional NVENC applies to base only. For a repaired clip use --revision 1 or 2 with --clip and a revised full batch EDL; previous revision must have an exact-hash BLOCKED review with defects. Preserve all artifacts, do not restart the film analysis.

Review JSON:
    {
      "output_sha256": "actual SHA256 from technical.json",
      "full_timeline_reviewed": false,
      "reviewer_mode": "self_review",
      "inspection_ids": ["review-01-a", "review-01-b"],
      "dimensions": {
        "visual": {"status": "NOT_RUN", "evidence": "what was actually inspected"},
        "editorial": {"status": "NOT_RUN", "evidence": ""},
        "caption": {"status": "NOT_RUN", "evidence": ""},
        "listening": {"status": "NOT_RUN", "evidence": ""}
      },
      "defects": []
    }

FAIL defects have kind framing/caption/audio/edit_boundary/story, severity P0/P1, start/end in output seconds and evidence. Review only accepts PASS/FAIL with evidence, otherwise NOT_RUN. Acceptance additionally requires full interval coverage by output inspection records bound to the exact MP4, WAV and contact-sheet hashes. This does not prove a person watched/listened. Review history is append-only; submit a new review after listening without re-rendering. A separate reviewer is preferable (reviewer_mode independent_agent or human); the tool validates attestations, not their truth. No publication action; REVIEW_ACCEPTED does not establish rights or publication approval.

## Evaluation and release

- Run tests.test_codex_production, tests.test_codex_production_media, existing native caption tests and tests/run.py. Use synthetic source integration before the actual film. Validate no network/ASR downloads, no source changes, no repeated clip intervals, revision limit, FFmpeg frame/audio accounting, real pixel evidence.
- Produce five clips from a NEW authorized film, comparable to normal PeakCut and PR15 using same audio/renderer style when practical. Keep actual baseline and new files separate, record version differences. Compare story quality, text accuracy, face containment, caption layout, sound and elapsed time/CPU/RAM/VRAM, agent usage where available, and unresolved defects. Compare overall process, not merely render time. No synthetic or sparse review evidence as artistic PASS.
- Existing seven PeakCut specialist skills remain; four new orchestration/EDL/audio/review skills complement them. Third-party skill repositories were not installed; audit license, commands and data exposure first if later needed.
- V1 is manually orchestrated in Codex session, no automatic Codex CLI/SDK subprocess or web integration. Full end-to-end production acceptance is mandatory before merging; keep PR draft. No claims of independent review or publication unless actually performed.

## Framing preview (required for each new render)

    python -m tools.codex_production framing-preview --workspace $w --edl "$w\edl.json" --clip clip-01

Open every generated page. Each row has wide source, exact planned crop at preview resolution, and native RGBA caption overlay. Samples cover shot edges, midpoint, every two seconds, nearby detected scene boundaries and caption-group terminal frames (180 sample limit; BLOCKED rather than dropping evidence). The preview uses the same crop filter as base render. It is not a proof of all decoded frames or speech accuracy. Changing crop, EDL or caption layout invalidates the key. Render requires generated pages with matching hashes, not an assertion of artistic approval. For existing r0 outputs submit corrected review with concrete defects, preview the revised EDL, then render r1 one clip at a time; preserve other clips' latest EDL and all existing artifacts. Music catalog now reports exclusions, counts and index presence, without changing license policy.

## Signature V4.4 isolated proof

The shared compact `reference-typography-v44` renderer and its associated pixel-integrity correction are imported from PR #15; other Agentic changes are not merged. V4.4 requires native and visual validation before release. Preview cache and new native integrity contracts identify the layout version.

    python -m tools.codex_production caption-proof --workspace $w --clip clip-01 --revision 2 --name compact-c01 --times 6.5 9 12 33 36 51 54 57.5

The command checks existing base/output/timeline hashes, decodes the exact CFR frame indices at preview resolution, and emits three columns: saved final MP4, saved caption-free base, candidate native RGBA overlay. Use optional --positions with a JSON mapping of group indices to integer x/y coordinates; do not modify saved timelines. These are still images, not newly encoded MP4, pixel-integrity acceptance, or listening proof. Review representative normal and failure intervals, including entry/exit of caption groups. No new revision or full rerender is authorized merely by this preview.

A declared caption PASS with listening other than PASS is downgraded to NOT_RUN for the effective review. Explicit defects override conflicting PASS dimensions. Declared values remain available for audit. Existing historical review artifacts are not rewritten.

## Texture calibration

Candidate profiles: control 9%, moderate 6%, light 3%. Historical calibration profiles retain the same seeded field, 15 FPS exposures, typography, positions and alpha. The current default is light_slow (3%, 10 FPS). Coverage is a field quantile, not a guaranteed fraction of visible dark glyph pixels. Use caption-proof --texture-profile moderate (or light), separate names and identical times/positions. Native comparison demos may set texture_profile in a separate copied demo timeline; the native renderer and paired pixel verifier use that profile and record it in evidence. Never edit production timelines or exceed revision limits. No profile is approved solely by these tests.

## Selected texture and retained-speech audit

The production default on this branch is now light_slow (3%, 10 Hz); the prior light, moderate and control calibration profiles retain their 15 Hz behavior. Video stays 30 FPS and the 120 ms word entrance is unchanged. Record the actual texture profile, coverage and cadence. Existing media and historical evidence are not rewritten.

    python -m tools.codex_production speech-audit --workspace $w --edl "$w\edl.json" --clip clip-01 --name speech-c01

The audit covers retained source runs only, using short core windows, real source context (1.0 and 2.5s), original audio ordinal, and two local hypotheses. The second pass uses center-channel speech-band audio for known layouts with FC or filtered downmix otherwise. It saves WAV hashes, word-level differences, canonical IDs, source and EDL digests, and model metadata. Maximum 32 windows / 300 decoded seconds per clip; no automatic corrections or independent-model confidence claims. The same model can repeat the same error. Listening and semantic approval remain separate. Evaluate WER/CER on human-transcribed excerpts before claiming a recognition improvement. No downloads or full-film reanalysis.

## Optional independent speech verifier

No dependencies or weights are installed by this feature. Provision a local CTranslate2 multilingual Whisper model and compatible faster-whisper/CTranslate2 packages only with explicit approval. CPU int8 is the initial compatibility path; CUDA int8_float16 is opt-in and must pass actual driver/DLL and memory checks. No implicit CPU fallback, model ID download or cloud call.

    python -m tools.codex_production independent-speech --workspace $w --audit speech-c05-v1 --name independent-c05 --model-dir <local-ct2-model-directory> --device cpu

Reuses the original downmix WAVs from existing speech-audit artifacts, verifies hashes and source/index bindings, and defaults to disputed windows (maximum 12 / 240 seconds). Specify --windows with zero-based indices for a fixed benchmark. Reports Whisper words with source timestamps and differences, never applies corrections. Optional --reference JSON: {"audit_sha256":"...", "windows":[{"index":0,"human_listened":true,"text":"human transcript of exact core only","evidence":"reviewer and interval"}]}. Aggregate WER/CER use identical reference windows and summed errors/denominators; references are user attestations, not verified by software. No acceptance or improvement claim without real reference evidence. Do not feed existing ASR as a prompt to the independent recognizer.

## Human reference without another inference

    python -m tools.codex_production speech-reference-pack --workspace $w --audit speech-c05-v1 --independent cpu-c05-v1-final --name ref-c05 --windows 0 2

Open the emitted review.html locally. Listen to the context and exact PCM core. Transcribe only the core; leave unclear or incomplete windows unchecked. The offline page hides ASR hypotheses and exports a partial reference.json with explicit human attestations. No automatic corrections.

    python -m tools.codex_production speech-reference-score --workspace $w --audit speech-c05-v1 --independent cpu-c05-v1-final --name scored-c05 --reference <downloaded-reference.json>

Scores existing hypotheses, not a new inference; report and audit hashes, core intervals and source audio hashes must match. Scores apply only to attested reference windows. Neither the HTML form nor metric calculation proves a human actually listened. No automatic release or source modifications.


## Mandatory production format — Cross-Episode Story First

PeakCut must create an authored short story from different meaningful episodes of the same film, not a 30–60s scene extract. A sequence of camera angles within one conversation, chase, argument or gag is still one episode. The reference edits use a premise, later evidence/actions/reactions and consequences in other situations. Search the whole film for thematic or causal links; prefer 3+ meaningful episodes, require at least 2. Establish a hook, development/contrast and a payoff in a different episode. Use source dialogue and actions accurately; never splice lines to fabricate events, causality or character intent. Chronological source order remains the default direct-EDL constraint.

Before rendering, the direct EDL must pass the cross-episode-story-first-v1 structural gate. Nearby source spans (gap under 8s) are grouped, with at least two blocks retaining >=3s each; hook and payoff must bind to different substantial blocks. These conservative floors reject camera-cut inflation and token inserts, not prove different narrative scenes. Supply story_edit with policy, premise, cross_episode_payoff, and episodes matching the actual computed source block boundaries; each episode includes episode, function, connection and source_evidence. Review whether the episodes truly are distinct situations and jointly tell one story. Never manufacture a gap or insert unrelated filler to pass arithmetic. If no qualifying story exists, choose another candidate or stop BLOCKED. Technical/structural PASS is not editorial PASS.

Music is part of the requested production format. Select an appropriate, hash-verified, license-confirmed Pixabay track before render; plan mood, timing and dialogue ducking. If no eligible track exists, report BLOCKED_NO_ELIGIBLE_MUSIC with specific exclusion reasons and recover/verify legitimate provenance rather than silently making No Music. Only an explicit user request authorizes --allow-no-music. Observed not_registered_observed is not a permanent guarantee against claims; registered, blocked, claimed, ambiguous/unknown and unconfirmed tracks remain excluded by the direct production policy. Never invent licenses or bypass rights checks.

Keep existing historical artifacts read-only. Signature V4.4 Light Slow (3%, 10 FPS, 120ms word entrance) and the existing ASR/Whisper verification are unchanged.


## Mandatory framing review — Direct Reframe V1

For direct production, an existing contact sheet is not approval. Split at real source shot cuts; never interpolate across a camera cut. Choose the visible speaking/acting subject or meaningful reaction/object, not the largest arbitrary face. Static center is acceptable only if all measured target boxes remain inside the crop. For motion, use optional shot-local crop_keyframes with 2–12 ordered points, frame=0 and frame=end_frame-start_frame-1, normalized centers; the first center must equal the shot's center_x/center_y. The renderer interpolates on the original shot CFR clock, including sampled preview. Keep motion restrained and avoid unnecessary pans or abrupt target switches. Reject/replan when required targets cannot fit 9:16; no unrelated face or silent fallback.

Generate framing-preview for the final EDL. It now includes one-second samples, source cuts, caption endpoints and crop keyframes (max 240). For each exact sample in preview.json review full source, crop and caption preview. Write a review JSON with version "direct-reframe-v1", preview_key, preview_sha256 (actual SHA of preview.json), all_pages_reviewed:true, reviewer_mode, and samples (one per shot/source_frame). Each sample has shot, source_frame, composition:"CLEAR", evidence, targets:[{subject,box:{x,y,w,h}}]; boxes are normalized to the original unpadded source image, not the preview canvas or cropped image. Mark actual visible required faces or key objects, never fabricate boxes from crop positions. Include all required interacting subjects; if composition is unresolved, repair or choose another shot. For source edge clipping already present in the film, inspect whether the shot remains usable. Run framing-approve --workspace ... --edl ... --clip ... --review ... before render. The CLI checks full sample coverage and target containment with a small edge reserve, binds approval to exact preview bytes and revalidates at render. Geometric checks prove only sampled annotated containment, not identity, active speaker, uninterrupted tracking, or actual reviewer perception. Review playback independently and retain NOT_RUN when unavailable. No weakened gate for old previews.

Use the generated framing-review-template.json as the exact sample ledger; fill actual target boxes and review evidence in a separate working JSON. Its unreviewed placeholders intentionally fail admission. Do not copy crop rectangles into target boxes. The sparse-vs-full FFmpeg regression compares raw frame hashes on a moving crop to prevent a sample-index/time-clock mismatch.


## Direct Visual Finishing V1

Default: natural_cinematic at 35% with mild luma sharpening (0.18), no grain, vignette or mirror unless justified. Per-shot visual_finish can specify preset (existing Stage 6F visual presets), intensity 0–65, sharpen 0–0.4, vignette/grain/mirror booleans. Preset off disables grading and sharpening. For mirror=true require mirror_reason and mirror_review with source_text_clear, screen_direction_safe, character_continuity_safe, asymmetric_details_safe all true based on actual source inspection. Never mirror readable signs, numbers, logos or important asymmetric props, or break screen direction and continuity. This is an editorial tool, not a copyright or platform detection workaround.

The exact same filter chain runs in framing-preview and base rendering: source-coordinate crop (including moving crop), optional horizontal flip, bounded color grade, mild sharpening, optional soft vignette/static grain, then native captions. No geometry change after crop, no subtitle mirroring or modification to original audio/timeline. Preview cache binds the effect chain; rerun approval for changed visual decisions. Technical report records actual applied filters for each shot, not visual acceptance. Compare adjacent shots for skin tones, exposure, consistent grade and artifacts. No blind blanket effects. Defer zoom, shake, flashes, speed ramps, motion blur and beat transitions until separately implemented and tested; do not claim these are active.


## Production regression lessons — cross-episode r2

The existing Daddy's Home cross-episode r0/r1/r2 batch is a frozen regression example, not a release-approved output. Do not extend its two-repair limit. Use a different authorized film for the next production experiment; compare transferable quality, not just improved results on a memorized timeline.

- Before committing an EDL, choose source plans that genuinely support portrait composition. Inspect the complete intended face/head or key object, not a narrow box around eyes, nose, mouth, or the already-visible crop. Identify the editorially required subject from the source action and context. If multiple faces are necessary and cannot fit, use another verified reaction/angle or replan; don't mark a partial face as contained. Split at actual source camera cuts, including ones missed by proxy scene proposals.
- Keep routine framing-preview and framing-approve. Additionally inspect dense source/crop comparisons at fast movement, target switches, real cut boundaries, and near-edge risk (roughly every 0.1–0.25s over short risk intervals). Check both sides of each cut; compare crop geometry with the actual rendered frame. Never claim continuous tracking or identity based on annotated boxes alone. Evaluate caption placement against eyes and mouth in the final, mirrored/graded composition. Retain the approved Signature style; move groups when necessary.
- Plan the hook, emotional/comedic/action beats, reaction shots and payoff before rendering. For each clip prepare an editorial finishing note explaining cut rhythm, transitions between source episodes, musical entry/offset, accents and ending, and per-shot supported visual decisions. Use available direct finishing presets, mild sharpening, justified mirror, vignette and grain selectively. Avoid blanket mirroring, gratuitous effects, synthetic causality, or forced beat cuts that damage dialogue. Music-accent planning may use actual track analysis or verified waveform markers; do not claim automatic beat synchronization, zoom, speed ramps, motion blur, or transition filters that are not implemented. Preserve original voice, source continuity, exact frame clock and rights gates.
- Render one pilot clip and inspect the actual output before scaling. A second clip must tell a genuinely different cross-episode story, not a near-duplicate. A technical or structural PASS, or absence of newly identified P1 defects in sparse samples, is not editorial acceptance. Keep residual defects and unavailable playback/listening explicit.


## Direct Music Rhythm and bounded Punch Zoom

The Just Go with It pilot retained about 62% of its output in one final dialogue episode. Treat dominant episode share above 50% as an editorial warning, not a universal numeric rejection: justify why a long payoff cannot be shortened, or add meaningful linked evidence/reactions without padding. A strong story and intelligible speech outrank cutting on music. Compare eligible tracks for mood and development, don't default to the same track solely because it previously passed.

Run music-rhythm --workspace ... --edl ... --clip ... --name ... before final framing preview. It decodes only the eligible track segment plus up to four seconds on each side, detects local spectral-flux onset candidates, and ranks nearby offsets using existing edit joins (episode joins weighted most). The report binds exact audio bytes, EDL and track hash. It proposes offsets only; choose one after editorial review and edit the EDL explicitly. Re-run to record final alignment. Onset alignment is NOT a confirmed BPM/beat grid or listening acceptance; do not claim automatic beat-synced cuts, alter dialogue speed, or move word boundaries to force matches.

Optional per-shot punch_zoom (1.0–1.08) and punch_zoom_reason allow a small fixed scale increase before the normal moving crop. This is a fixed punch-in on a shot, not animated Micro Zoom. Use only on a verified meaningful shot/reaction with sufficient composition reserve. Reframing containment uses the tighter source rectangle; preview and render share the same scale/crop chain. Reject any clipped target, do not zoom across an actual camera cut, don't manufacture a cut to force a punch-in. Subtitles are still added after all effects. No changes to approved Signature style or audio-source timeline.


## Independent source-face geometry (The Holiday regression)

The Holiday r2 exposed crop-centered invented/narrow review boxes. Freeze all three revisions. The completed historical benchmark used the existing EDL on source frames only; do not extend its repair limit. Use the existing bundled YuNet model with strict inference, no download, no silent Haar fallback. Run framing-preview if needed, then:

    python -m tools.codex_production face-evidence --workspace $w --edl $edl --clip clip-01

This produces independent-faces/report.json in the exact preview directory, with full uncropped decoded source images (up to 960 px width), annotated images, measured face IDs and containment, every six CFR frames plus the regular preview samples. No rendering of MP4. Counts are measurements/candidate risks, not identity or artistic proof. Inspect the known bad intervals and measure detection misses/false detections; do not claim independent detection solves profile faces or identity.

For new framing-approve, include face_evidence_sha256 from the generated report. In each original review sample every face target must carry kind:"face", face_id (that sample's measured ID), actual box and subject; the independent box must overlap the annotation (IoU >= 0.5) and itself fit the crop. Additional dense risk samples (multiple faces, no face, or sole face clipped) require explicit dense_face_reviews using the generated review-addon-template.json; choose relevant measured face IDs, not the biggest face blindly. For an actually meaningful nonface shot/target use kind:"object", actual object box, object_reason and, if no face selected, row nonface_reason. No fabricated nonface exceptions for visible required faces or detector misses. Reject/replan if the intended face is undetected or clipped. A nonface exception remains editorial evidence, not machine-verified object identity. The render gate rechecks the exact model/report/image hashes and the independent review. The extra sole-face-contained dense samples are diagnostic, not reviewed identity tracking. Do not equate any sampled detector status with continuous motion or editorial acceptance. No code change to source audio, captions, music, or prior outputs.

Independent-face reports also expose per-detection center_candidate and shot_candidates (only if each sample has exactly one measured face and the union fits one static crop). These are measured geometry proposals, not automatic subject selection or identity claims. Validate the actual intended subject and motion before using a candidate. If no static candidate exists, use a measured shot-local trajectory or reject the shot.


## Measured trajectory proposals

Historical diagnostic command (optional; do not repeat for the editor-led pilot):

    python -m tools.codex_production face-trajectory --workspace $w --edl $edl --clip clip-01 --name holiday-trajectory-v1

This reads the exact source/preview/model/image-bound evidence. It proposes a static center when the measured union fits; otherwise it solves per-sample containment intervals with a conservative speed budget (0.85 portrait viewport spans/s per axis), simplifies the path to at most 12 keyframes, and rechecks every measured sample. This is a conservative candidate solver, not a complete optimizer or identity tracker. A BLOCKED result may be a limitation of the budget/solver, not proof no possible trajectory exists.

Multi-face shots require explicit per-sample editorial selection: optional --selection JSON with face_evidence_sha256 and samples [{shot,source_frame,face_ids:[...],reason:"actual inspected subject"}]. For each selected shot cover every measured sample. Do not select by largest face or arbitrary crop position. Missing detections remain blocked; never interpolate across source camera cuts. Confirm real source cuts separately. Preserve static safe shots; if required faces cannot fit, choose another verified angle or replan rather than force a crop. Proposals do not edit the EDL, approve framing, or prove continuous motion. Compare actual short source-bound crop previews; use a separate diagnostic artifact, not a fourth Holiday production revision. Recompute final preview/evidence and approval for any new production EDL.


## Historical measured trajectory transfer benchmark

Holiday diagnostic validation reported seven of ten shot candidates with 142/142 retained sample positions contained, three blocked (selected faces cannot fit or motion budget exceeded). This is a fixed development case, not a held-out test or full clip acceptance. Preserve r0/r1/r2 and the diagnostic artifacts. No additional Holiday production revision.

The historical transfer protocol froze solver parameters and evaluated at least twelve previously uncalibrated source shots across two available authorized local films, using existing source/ASR/scene caches where possible. Record source SHA, exact intervals, intended subjects and expected behavior before evaluating. Include static single faces, moving faces, shot boundaries/occlusions, and multi-person or geometrically unsuitable wide plans. Use existing valid direct EDL workspaces/preview reports or isolated diagnostic fixtures; don't manufacture a 30–60s story solely for this benchmark. Use actual uncropped YuNet detections and measured trajectory candidates, with explicit inspected selections where ambiguous. Report every planned case, including detector misses, not just successes. Preserve baseline and candidate crops at identical source frame times. Inspect short diagnostic outputs at dense sample times and, where possible, playback; no full production MP4 required. Record per-shot selected-face containment, target coverage, false approvals, false blocks, source-cut handling, max crop speed, key count and elapsed time. Separate correct rejections from solver failures. Any required face lost in a purportedly safe output blocks advancement; missing/ambiguous targets cannot be relabeled as objects to pass. Use a held-out comparison, not further tuning on Holiday. For an editor-led pilot, use measured static/trajectory candidates where useful or author a better crop before final framing preview, recompute evidence and approval on the changed EDL, select portrait-compatible source angles upstream and preserve editorial intent. Full-shot/identity/listening acceptance remains separate. No additional models or new visual effects during calibration.


## Anchor-associated subject proposals (transfer benchmark follow-up)

Transfer V1 yielded 2/13 geometric candidates. Six ambiguous shots were not resolved with explicit target selection. Do not compare all-detection baseline containment with successful-only selected-face containment. Freeze the original benchmark. For the six ambiguous cases, independently select the intended anonymous film subject on actual uncropped source frames before inspecting new candidate scores. Use one to three anchors per shot, each {shot,source_frame,face_id,reason} in an anchors JSON bound to face_evidence_sha256. If more than one simultaneous face is essential, use existing explicit per-sample multi-target selection instead of this single-target proposal.

    python -m tools.codex_production face-associate --workspace $w --edl $edl --clip $clip --name anchor-benchmark-v1 --anchors $anchors

Uses existing local YuNet and SFace, no model downloads. On exact saved source images, repeat strict YuNet, match actual boxes to the independent ledger, extract ephemeral SFace features with measured landmarks. Compare each face to the fixed anchors (provisional cosine floor .50, runner-up margin .10); reject missing/ambiguous features and discontinuous position changes. No template drift, named-person identification, cross-shot matching, missing-box interpolation or automatic EDL edit. A complete single-target association proposes a trajectory using the existing solver. Report also separates association failure from geometry/motion failure. Never treat similarity as identity proof. Inspect all proposed selections and actual diagnostic frames independently. selection-proposal.json is UNREVIEWED and face-trajectory refuses it until an explicitly reviewed separate selection is prepared. Never use an automatically produced reason as review evidence. For future benchmark comparisons use the same required-subject denominator, including failed cases; this historical test is not a prerequisite for the editor-led pilot. Missing detections need separate source diagnosis (occlusion, cut, detector miss); wide unsuitable shots should be replaced upstream, not forced through crop. No change to captions/music/finishing.
