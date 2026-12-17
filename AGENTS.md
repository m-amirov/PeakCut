# Working on PeakCut

A short map for contributors and AI coding assistants.

## Current production mode — Codex as Video Editor V1

Codex owns all creative and editorial decisions from source discovery to final cut: story, hook, shot choice, pacing, source-cut boundaries, speaker/reaction focus, static/dynamic crop keyframes, subtitle corrections based on actual audio evidence, caption positions, music selection/offset/levels, supported visual finishing, and revision decisions. PeakCut is the instrument layer, not a competing director. Use automated tools where they help, not as the primary source of editorial decisions. A BLOCKED solver or association proposal does not veto an alternative independently measured, editor-authored crop or a better source angle. YuNet independent geometry, actual preview/render evidence, source/word binding, approved caption style, music eligibility and final admission remain required; no false boxes, fabricated identity, fake listening, or disabling gates. SFace and measured trajectory proposals are optional aids, not prerequisites for a manually authored trajectory. If required faces cannot be verified under the existing final gate, choose a better source plan or retain BLOCKED.

Use the new pre-EDL workshop to inspect and audition short source intervals and alternative framing without first committing to a complete story EDL. Codex may use temporary local scripts, FFmpeg and available local tools for creative exploration in a unique workspace; never silently patch production code, add dependencies, use paid services or publish as part of editing. Experimental effects or alternate renderers must be clearly labeled diagnostics and cannot inherit native production acceptance. Preserve source, caches, historical drafts and rights evidence. Full native production still goes through the shared deterministic renderer and its exact checks. Do not promise human-equivalent full-motion viewing or listening when not available. Use a separate reviewer context if available; otherwise disclose self-review.

The previous Holiday/transfer/association benchmarks are frozen historical diagnostic work, not ongoing prerequisites for this editor-led pilot. Do not repeat them or tune models in this task. Resume one new cross-episode pilot, one clip only first, with deliberate shot selection and cheap pre-render experimentation. No new algorithm development unless a concrete tool defect blocks production. Measure outcome, elapsed time, number of draft shots/alternatives and actual repairs; prefer a useful clip over a larger stack of reports.

See docs/codex-as-video-editor-v1.md.

## Installing or updating PeakCut for someone

**Before installing, ask the person where to put it**, and suggest a short, permanent folder: `C:\peakcut` on
Windows, `~/peakcut` on a Mac or Linux. Do not just clone into the folder you happen to be running in: AI assistants
often run in a temporary, scratch or session workspace, which gets deleted, and whose path is long enough that
Windows cannot load the speech library (Windows can't open files whose full path is over 260 characters; the error
is "DLL load failed ... The filename or extension is too long"). Tell the person where you put it.

**When updating**, look at where PeakCut is first. If its folder path is long (roughly over 100 characters) or inside
a temporary or assistant workspace, ask the person whether to move it to `C:\peakcut` (or `~/peakcut`) as part of the
update. Moving is safe when done like this: clone the latest version into the new folder, copy over `.env`,
`storage.json` and the `data` folder if there is one (the videos and clips; `storage.json` may point to a data folder
elsewhere, which then stays where it is), install the requirements, start it from the new folder, check the clips
are there, and only then offer to delete the old folder. Never delete anything without asking.

## Run and test

- Run: `python -m studio.server` (settings from `.env`; see `.env.example`). Needs Python 3.10+ and `ffmpeg`.
- The English speech model (about 480 MB) downloads by itself on first start; `python -m studio.fetch_model` gets it
  ahead of time. Other spoken languages (Arabic, about 107 MB) download only when asked for, in Settings → Speech
  models or with `python -m studio.fetch_model ar`.
- Tests: `python tests/run.py`. It starts a throwaway copy on a spare port with an empty data folder. Run it
  before and after any change to `studio/`. No keys needed.
- To try a risky change by hand without touching real data:
  `PEAKCUT_DATA=<temp folder> PEAKCUT_PORT=8766 python -m studio.server`.

## Where things are

| File | What it does |
|---|---|
| `studio/server.py` | Every web route, and the gate that runs before each request (who is asking, limits, headers) |
| `studio/config.py` | Every setting, read from environment variables |
| `studio/ai.py` | The only code that talks to an AI service, and the AI settings saved from the dashboard (`ai.json` in the data folder) |
| `studio/brain.py` | The prompts: finding clips, live judging, hooks and titles, caption fixes |
| `studio/usage.py` | The record of AI calls and tokens shown on the AI usage page |
| `studio/jobs.py` | The video pipeline and the fair queue |
| `studio/live.py` | Live recording and clipping |
| `studio/transcribe.py`, `studio/asr_worker.py` | Speech to text, here or on a second machine, one model per spoken language |
| `studio/fetch_model.py` | The speech models (`MODELS`: one row per spoken language) and downloading them |
| `tools/export_arabic_model.py` | How the Arabic model was converted for sherpa-onnx (run once, on Google Colab) |
| `studio/render.py` | Cutting, layouts and captions (ffmpeg and Pillow) |
| `studio/media.py` | Downloading (yt-dlp), probing, audio |
| `studio/auth.py`, `studio/account.py`, `studio/admin.py` | Sign-in, deleting things, the admin dashboard |
| `studio/db.py` | Database tables (SQLAlchemy core; SQLite or PostgreSQL) |
| `web/index.html` | The whole signed-in app, one file, no build step |

## Rules worth knowing

- **Sign-in is off by default** (`config.ACCOUNTS`): every request then belongs to one built-in owner
  (`auth.local_user()`). With `PEAKCUT_ACCOUNTS=1` it is a normal multi-user site. Both paths are tested.
- **Who is asking** always comes from the session (`ctx.uid()`), never from the request body. Background threads
  set it themselves with `ctx.as_user(...)`.
- **Anything that changes what a user sees must call `ctx.bump()`**. The page polls `/api/sync`, which answers
  from memory when that user's counter has not moved.
- **Text from videos is untrusted**: it goes into prompts through `brain._safe` and out through `brain._text`.
- **Adding an AI provider**: add a row to `PROVIDERS` in `studio/ai.py`. If it speaks the OpenAI chat format that
  is all; otherwise add one function that returns `(parsed JSON, tokens in, tokens out)`.
- **Adding a spoken language**: add a row to `MODELS` in `studio/fetch_model.py`. Any NVIDIA NeMo transducer model
  exported for sherpa-onnx works; its word pieces must mark word starts with `▁`. The language a video is in comes
  from `options["lang"]` (or a creator's `lang`) and is passed to `transcribe.transcribe(..., lang=...)`.
- **Clips are rendered in a short temporary folder** and moved into place (`render.render_clip`): ffmpeg's caption
  step cannot open paths longer than 260 characters on Windows.
- **Secrets** are read from the environment or from files named by `*_FILE` settings. Never write a key, a real
  address or a personal path into a tracked file.
- **Pages** are plain HTML, CSS and JavaScript. Keep the existing palette, no shadows, and hover states that
  change colour only.
- Comments and messages are written in plain language for people who do not program. Keep that tone.

## Main-first Git Workflow

### Git Workflow

- Начальная и конечная ветка каждой задачи — `main`. По умолчанию вся разработка ведётся непосредственно в `main`.
- Не создавать отдельные ветки для этапов, исправлений или небольших задач без объективной необходимости. Временная ветка или worktree допустимы только при требованиях PR/review, изоляции или параллельной работе.
- Все завершённые и проверенные изменения должны быть интегрированы в `main`. После обязательных проверок они должны быть отправлены в `origin/main`: локальный коммит без push не завершает задачу.
- После интеграции вернуться в `main` и удалить только task-owned временные ветки и worktree, если доказано, что они полностью интегрированы, не содержат незакоммиченных данных и не используются другой работой. Удалять локальную ветку только через `git branch -d`; удалённую — только после подтверждённой интеграции и без force.
- Не оставлять рабочее окружение на временной ветке и не создавать новые ветки с названием очередного Stage без необходимости.
- Никогда не удалять ветки с уникальными неинтегрированными изменениями, чужие ветки/worktree или пользовательские данные. Не использовать `git branch -D`, force-push, `reset --hard`, принудительное удаление worktree или обход branch protection.
- Если интеграцию блокируют проверки, review, конфликт, branch protection или права, сохранить изменения и сообщить `BLOCKED` с точной причиной. Не обходить release gates ради формального завершения.

### Workspace Policy

- Единственный постоянный рабочий каталог PeakCut: `D:\HardWork\PeakCut`.
- Не создавать без необходимости отдельные копии репозитория, постоянные Git worktree, установки для каждого Stage, дублирующиеся Python virtual environments, копии ASR-моделей или отдельные постоянные каталоги пользовательских данных.
- Временные каталоги для тестов разрешены, но после проверки их содержимого должны безопасно удаляться. Рабочие видео, клипы, настройки, модели и диагностические артефакты хранятся в штатной структуре данных PeakCut либо в согласованном постоянном data directory.
- Перед переносом или удалением рабочего каталога остановить активные записи и рендеры. Не перезаписывать одну базу данных, настройки или пользовательские данные другой копией без проверки и штатной миграции, когда она существует. Не переносить секреты в Git.

### Completion Gate

Задача считается завершённой только если изменения реализованы, обязательные проверки фактически выполнены, изменения закоммичены, интегрированы в `main` и присутствуют в `origin/main`, а `HEAD` равен `origin/main`, текущая ветка — `main`, worktree чистый, безопасно удаляемые task-owned временные ветки/worktree очищены и пользовательские данные сохранены. В финале указывать фактически запущенные команды, final SHA, статус временных веток и известные блокеры; не выдавать непроверенное за PASS.


## Mandatory production format — Cross-Episode Story First

PeakCut must create an authored short story from different meaningful episodes of the same film, not a 30–60s scene extract. A sequence of camera angles within one conversation, chase, argument or gag is still one episode. The reference edits use a premise, later evidence/actions/reactions and consequences in other situations. Search the whole film for thematic or causal links; prefer 3+ meaningful episodes, require at least 2. Establish a hook, development/contrast and a payoff in a different episode. Use source dialogue and actions accurately; never splice lines to fabricate events, causality or character intent. Chronological source order remains the default direct-EDL constraint.

Before rendering, the direct EDL must pass the cross-episode-story-first-v1 structural gate. Nearby source spans (gap under 8s) are grouped, with at least two blocks retaining >=3s each; hook and payoff must bind to different substantial blocks. These conservative floors reject camera-cut inflation and token inserts, not prove different narrative scenes. Supply story_edit with policy, premise, cross_episode_payoff, and episodes matching the actual computed source block boundaries; each episode includes episode, function, connection and source_evidence. Review whether the episodes truly are distinct situations and jointly tell one story. Never manufacture a gap or insert unrelated filler to pass arithmetic. If no qualifying story exists, choose another candidate or stop BLOCKED. Technical/structural PASS is not editorial PASS.

Music is part of the requested production format. Select an appropriate, hash-verified, license-confirmed Pixabay track before render; plan mood, timing and dialogue ducking. If no eligible track exists, report BLOCKED_NO_ELIGIBLE_MUSIC with specific exclusion reasons and recover/verify legitimate provenance rather than silently making No Music. Only an explicit user request authorizes --allow-no-music. Observed not_registered_observed is not a permanent guarantee against claims; registered, blocked, claimed, ambiguous/unknown and unconfirmed tracks remain excluded by the direct production policy. Never invent licenses or bypass rights checks.

Keep existing historical artifacts read-only. Signature V4.4 Light Slow (3%, 10 FPS, 120ms word entrance) and the existing ASR/Whisper verification are unchanged.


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
