# Codex as Video Editor V1

This is the current experimental direct-production workflow on PR #16, not the web UI or standard planner. Read AGENTS.md and the existing film-production, film-direct-edl, film-caption-audio and film-output-review skills. The editor makes all creative decisions; deterministic local tools provide media, measurement and rendering. Existing final gates stay unchanged.

## Shot workshop

After initializing a source workspace, prepare a JSON plan bound to the exact source SHA and selected audio ordinal. No complete EDL, ASR, story admission, or scene catalog is required for this command. Times are normalized source CFR30 frame ticks, end exclusive. Example (replace SHA and actual intervals with inspected values):

```json
{
  "version": "codex-editor-preview-v1",
  "source_sha256": "actual-source-sha256",
  "audio_ordinal": 0,
  "shots": [
    {"id":"source-a","start_frame":3000,"end_frame":3120,"view":"source","intent":"inspect action and dialogue"},
    {"id":"crop-a","start_frame":3000,"end_frame":3120,"view":"compare","intent":"favor the reaction","center_x":0.65,"center_y":0.5},
    {"id":"crop-b","start_frame":3000,"end_frame":3120,"view":"compare","intent":"test moving composition","center_x":0.35,"center_y":0.5,
      "crop_keyframes":[{"frame":0,"center_x":0.35,"center_y":0.5},{"frame":119,"center_x":0.65,"center_y":0.5}]}
  ]
}
```

```powershell
.venv\Scripts\python.exe -m tools.codex_production editor-preview --workspace $w --plan $plan --name hook-explore-01 --step 6
```

Source view: 640×384 letterboxed original; comparison view: 640×384 original alongside 216×384 portrait using the **same native crop/finishing chain**, including static or shot-local dynamic crop, mirror, fixed punch-in and supported grade. The paired video carries the actual chosen source audio track (stereo AAC), not generated speech or music. Every artifact is a bounded diagnostic, not final quality proof. Contact sheets sample the generated MP4 itself and record exact source/preview frames. No captions/music in this workshop. Optional step 3/6/15/30 frames (default 15); max 12 alternatives, 12 seconds per alternative, 60 seconds total and 320 sampled frames per invocation. Alternatives can overlap or be out of order; final EDL cannot. All outputs live under editor-previews/<unique-name>/ and are hash-bound. Original renders are untouched. Do not select source shot boundaries using the proxy alone if actual cuts are uncertain.

## Editor-led cycle

1. Read the film catalog and approved references, select a story, shortlist meaningful alternative angles/reactions. Inspect source before deciding composition. Avoid single-scene extracts and dominant uninterrupted dialogue; 30–60 s according to story. Do not force arbitrary shot counts or cuts.
2. Use shot workshop to compare candidates before locking EDL. Manually author or adjust centers/keyframes when better than solver proposals. If source angle cannot preserve required subjects, replace it while preserving actual narrative. Use optional face-associate/face-trajectory when useful.
3. Choose native caption positions, check dialogue against source audio if listening available, use current approved Signature V4.4 Light Slow (3%, 10 Hz, 120 ms). Use eligible Pixabay track and plan mood, offset, dynamic accents, ducking. Use available visual finishing with editorial justification.
4. Compose the final EDL with real story/shot evidence and run the existing validate, framing-preview, face-evidence and framing-approve gates. Recompute final evidence after changes. No EDL-free diagnostic can satisfy production admission. No forced solver success or fabricated face boxes.
5. Native render one draft, review actual output, repair at most twice. Compare against references, retain limitations and rights/publication NOT_RUN. Do not continue more clips until user reviews the pilot.

No new models, autonomous Codex API invocation, UI integration or automatic quality claims are introduced by this workflow.
