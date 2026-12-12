# PeakCut — Editorial Intelligence V2.1: Executable Editorial Direction

Status: `EXPERIMENTAL_OPT_IN / NATIVE_INTEGRATION_AND_PRODUCTION_VALIDATION_REQUIRED`.

This repository includes the experimental renderer adapter, executable command contracts, tests, and local replay tool. The external installer is no longer needed. This development integration is not a production release or an artistic acceptance. Ordinary plans remain unchanged.

Inspected main commit: `80169dbee89f4bddcddab89d4d32095e2d5f818e`.
Git blob `studio/cinematic.py`: `16b2c6e8d4eb975ede31fa81f0f10b3cb3ed113b`.
Git blob `tests/run.py`: `cacfa4b8f2e940dae8393db879e140d779c47b59`.

## What's implemented

- Versioned, source-SHA-bound executable video commands: `reaction`, `semantic_insert`, `j_cut`, `l_cut`.
- Frame-exact replacement of a window in a native Story segment; the original segment plan, audio mapping, dialogue, caption timing and duration remain unchanged.
- Real FFmpeg `trim`/`split`/`concat` graph, appended to the existing native renderer; alternate source audio is never mapped.
- J-cut: unused tail of the previous shot while the next audio has started. L-cut: unused head of the next shot while the previous audio continues.
- Source scene boundaries, repeated-footage prevention, immutable audio-clock fingerprint, exact-operation approval digest, validation against the current scene cache.
- Smart Reframe V2 fresh reaction-track analysis, source-box containment and safe static fallback for Windows inline FFmpeg graphs. When an approved reaction cannot be framed with sufficient sampled evidence, the original picture is kept and the command is reported as `NOT_APPLIED`.
- Object/physical-consequence inserts use a source-reviewed static crop center; no automated object containment claim.
- Bounded local proposals from existing event/scene cache and adjacent unused handles. These are review suggestions, **not automatically approved semantic decisions**.
- Native render trace with source ranges, exact output frames, composition evidence, actual graph label and filter-graph SHA. `RENDER_COMPLETED` describes successful native rendering, not artistic acceptance.
- Production A/B replay using existing Smart Reframe V2 variants and locked audio/caption options. Reports actual decode, frame count, PCM hash, ASS hash, original artifacts, applied commands and measured grayscale difference. Creates before/after/source contact sheets for applied commands.

## Boundaries

This is the initial executable subset of V2.1, not a fully autonomous director. No film-specific montage choices have been invented. Semantic review of exact source footage is still required. The package does not implement full autonomous semantic search, independent dialogue selection/reordering, genre-adaptive story restructuring or audience-retention learning. Comedy dialogue timing is preserved, not re-optimized. The native renderer still owns audio, subtitles, original Story timeline, and Smart Reframe V2. No new paid AI requests, ASR or Discovery are required by the replay tool.

Supported experimental scope: cinematic Story, 30 fps, 30–60 s, hard-cut timeline, native-speed edited segment; square-pixel source; up to six commands with one per base segment, 9–90 output frames each. These are implementation bounds, not universal aesthetic rules. Crossfade timelines, same-segment multi-insert editing, and independently retimed speech are not supported. The V2.1 path is opt-in via `edit-plan.json` field `editorial_direction_v21`; ordinary plans remain on the old path. No default-policy or Signature V4 changes. No new global quality gate. A/B replay exits nonzero if it cannot demonstrate the requested changes and preservation checks.

## Run the focused tests on a local PeakCut checkout

```powershell
Set-Location D:\HardWork\PeakCut
$env:PYTHONIOENCODING = 'utf-8'
python tests/test_editorial_direction_v21.py
python tests/test_editorial_direction_v21_integration.py
```

The previous installer is not required for this repository revision. Preserve saved production artifacts and untracked directories.

## Production replay

Baseline is the existing `smart-reframe-v2-c02-a`, `smart-reframe-v2-c02-b` and `smart-reframe-v2-c04` in job `cin-fe3a4e9cfefd42`, not the old V2 render. The tool uses their saved edit plans, existing source, scene/event caches and existing replay options.

For C02-B, for example:

```powershell
python tools/replay_editorial_direction_v21.py propose --candidate-id editorial-v2-c02-b-spider-extended --output D:\HardWork\c02b-v21-review.json
```

This produces `proposals` and an empty `commands` array. The operator/agent must inspect the exact proposed source intervals, original scene context and preserved audio. Pick only semantically relevant visual reactions or consequence inserts. Do not select a speaking face with mismatched retained dialogue. If adjacent handles are not available, use an independently reviewed unused scene interval. Do not add a cut simply to increase cut count. If no good edit is found, report it rather than invent one.

Copy the chosen proposal to `commands` and supply the reviewed fields. Each command must have the following shape (placeholder values below are illustrative and **must not be used as actual source selections**):

```json
{
  "id": "reviewed-reaction-1",
  "kind": "reaction",
  "segment_index": 0,
  "start_frame": 100,
  "frame_count": 30,
  "source_scene_id": "<actual cached scene ID>",
  "source_start": 0.0,
  "visual_subject_role": "listener_reaction",
  "face_box": {"x": 0.4, "y": 0.2, "w": 0.15, "h": 0.25},
  "crop_center": null,
  "evidence": {
    "status": "APPROVED",
    "origin": "local_agent_source_review",
    "dialogue_safe": true,
    "source_sha256": "<actual SHA from review file>",
    "reason": "<specific observed relationship to retained dialogue>",
    "reference": "<actual reviewed source frames/time interval and listening/visual evidence>",
    "continuity": "same_event"
  }
}
```

`origin` must honestly describe the reviewer (`human_source_review`, `local_agent_source_review`, `authorized_director_source_review`). A detected face alone is not evidence that the person is a listener or that the cut preserves meaning. `explicit_noncontinuous_montage` can be used for independently reviewed cross-event consequence shots. `semantic_insert` with `action_or_object` uses `crop_center: [x,y]` instead of face_box. `j_cut` must occupy the beginning of the next output segment using an adjacent unused tail from the previous source shot. `l_cut` must occupy the end of the current output segment using the adjacent unused head of the next source shot. Do not modify the old plan to force compliance.

Seal the reviewed commands and execute the native renderer:

```powershell
python tools/replay_editorial_direction_v21.py seal --candidate-id editorial-v2-c02-b-spider-extended --review D:\HardWork\c02b-v21-review.json --output D:\HardWork\c02b-v21-sealed.json
python tools/replay_editorial_direction_v21.py render --candidate-id editorial-v2-c02-b-spider-extended --review D:\HardWork\c02b-v21-sealed.json --variant r1
```

`seal` binds the reviewed operation digest; it does not create semantic approval. Rendering rejects stale source, scene boundaries, plan or operation digest. For C02-A and C04 use `editorial-v2-c02-a-spider-compact` and `editorial-v2-c04-money-renegotiation`. If the actual C02-A timeline contains a crossfade, report `unsupported` for this first implementation rather than altering the base plan. Outputs go to new `editorial-v21-<variant>-r1` directories. Old files are never overwritten. Change the `--variant` identifier for a retry.

Inspect `editorial-execution-v21.json`, `editorial-v21-validation.json`, `editorial-before-after.jpg`, and actual MP4. Compare the output picture to the exact approved source, including neighboring frames and lip-sync/continuity. Native graph completion and downsampled grayscale difference alone do not prove semantic correctness or decoded-pixel subject containment. Verify the base video clock, original audio PCM and ASS, full decode, 1080x1920/30fps, frame count, black-frame check and source boundaries. Do not claim artistic acceptance without user review. If the replay indicates an unchanged MP4, a skipped command, unsupported plan, or different audio/captions, investigate and report it, not PASS.

## Local verification performed in the preparation environment

- GitHub read-only inspection of actual main at stated SHA. All seven cinematic integration anchors and one test-runner anchor each matched once. Both source blob IDs recorded.
- `python tests/test_editorial_direction_v21.py`: 31 tests passed (26 pure contract/retrieval tests, five FFmpeg pixel tests).
- FFmpeg tests used lossless synthetic fixtures with exact frame checks and identical decoded audio. The independent two-dialogue test moved the red/blue picture boundary from frame 45 to 57 (J) or 33 (L), keeping 90 frames and the 3-second PCM unchanged.
- `python -m compileall -q .`: PASS for package files.
- Native integration tests are included, but not run here. `apply.py` has not been run on the real checkout. Full tests/run.py, real film review, production renders, source-box proof of actual selected inserts, human listening and artistic acceptance remain NOT_RUN/PENDING.
- Container network cannot clone GitHub; the original film and local D: production caches are not accessible. No changes were pushed during the original package preparation. The subsequent repository integration is experimental opt-in. The 31 focused tests were rerun successfully before the development commit. No new paid AI calls were performed.

## Release gates

Before production activation: independently review the patch, run the focused and native tests, run short local probes or bounded A/B on source-reviewed commands, resolve errors, compare all output artifacts, verify old files and budget ledger, then run `PYTHONIOENCODING=utf-8` full `tests/run.py` once, `compileall`, `git diff --check`. Do not skip actual native integration or production validation because the synthetic test passes. Do not activate the experimental path by default or declare it production-ready before these gates. Verify the exact commit used for validation. Keep artistic acceptance `PENDING_USER_REVIEW`; do not activate Signature V4 or proceed to music V3 yet.
