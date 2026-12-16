---
name: film-direct-edl
description: Create and validate Codex Native Production V1 source-bound EDLs, shot-local framing decisions and bounded revisions for movie Shorts.
---

Read docs/codex-native-production-v1.md for the real CLI and example contract. Use catalog and inspect, not guessed source time. Edit source-time normalized 30fps frame ticks; output timeline is the sum of selected frame spans. Keep source chronology and no overlap across clips. At an editorially meaningful point cite a canonical word ID or observed source frame for each beat. Do not pad, speed up, repeat, or create a generic scene extract. For each shot specify an intentional visual subject and source-frame crop evidence. Preserve a safe fullscreen crop, use source-context/reaction where needed; if impossible report unresolved, do not switch to unrelated faces. Validate before render. Never infer artistic quality from EDL admission.

Run framing-preview for every clip; inspect all pages including both sides of scene proposals and each caption group. A static crop across multiple source shots is unsafe unless evidence proves it; split at verified source cuts and select a distinct crop center for each shot if required. Do not select only comfortable representative frames. If full-width footage cannot retain key objects or interacting subjects in fullscreen crop, choose a different moment or report unresolved. No arbitrary center default as evidence.
