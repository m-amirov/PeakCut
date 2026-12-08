# PeakCut Skills Pack V1 — audit and routing

Audit date: 2026-12-08. PeakCut baseline: `5b44c1d5d74f16808b3f0dccd1c8fb7d47223de4`. WFA repository tree reviewed at `74eb02f6e58fcd793e2353593d0569cc45a6d336`.

## Findings and scope

The complete tracked baseline tree was inspected for existing project skills and relevant modules/tests. No existing .agents/skills files were found. Targeted review covered AGENTS.md, cinematic contracts, AI budget/replay, active speaker, finishing, speech index and quality module entry points, and adaptive-duration/viewer-judge test content. Adaptive duration is already represented in main and tests, including legacy behavior and natural boundaries; this audit does not certify their runtime correctness. WFA already provides general planning, debugging, review, Git, regression, verification, release and video-production guidance. WFA's video-production skill targets game evidence/trailers, and narrative-dialogue-editor targets authored fiction; neither owns automatic source-film discovery or ASR fidelity. The local WFA installation and uncommitted Windows workspace were not accessible.

## Source decisions

The [AgentSkill Codex catalog](https://agentskill.sh/for/codex) and targeted video/Whisper listings were screened, not exhaustively audited across every catalog entry. Selected ECC SKILL.md text reviewed through GitHub (blob SHA below; links are mutable upstream locations). These are independently authored PeakCut instructions based on project needs and general concepts, not imported upstream files or executable code.

| Candidate | Reviewed source blob | Decision |
|---|---|---|
| [video-editing](https://github.com/affaan-m/ECC/blob/main/skills/video-editing/SKILL.md) | 524f075989aff50a74ca3b3159b6a9200eee82fa | Adopt source-bound editing/proxies/output inspection concepts; exclude external editor/provider stack. |
| [taste](https://github.com/affaan-m/ECC/blob/main/skills/taste/SKILL.md) | 1b307d33af748841382842a6e79b80f7972507fd | Adopt coherent creative direction; exclude genre-specific prescriptions and generated assets. |
| [taste-distillation](https://github.com/affaan-m/ECC/blob/main/skills/taste-distillation/SKILL.md) | e844b6b2902cf15e9e2a2bd7d34b84d8775cc5bc | Adopt measurement/provenance concepts; exclude scripts, asset extraction and provider calls. |
| [taste-application](https://github.com/affaan-m/ECC/blob/main/skills/taste-application/SKILL.md) | Source text reviewed in part; no full bundle audit | Adopt source-aware cadence concept, no imported pipeline. |
| [eval-harness](https://github.com/affaan-m/ECC/blob/main/skills/eval-harness/SKILL.md) | 133193446a3116e96648081aabcf4f2ea863b0e0 | Adopt independent grading and paired regression concepts; exclude framework and execution utilities. |
| media-whisper, video-processor | Catalog metadata only; direct pages unavailable during audit | Do not install; overlap with existing ASR/FFmpeg and unverified supporting files. |
| Remotion, fal.ai, VideoDB, external editors, generic testing/orchestration | Catalog screening | Not needed for this scope; new dependencies/services or WFA duplication. |

No third-party executable scripts, package installs, network hooks, providers, generated assets, or additional runtime gates are introduced. Catalog security scores are not a substitute for source review. No upstream code was copied, so no upstream package license is relied on for redistribution.

## Project routing

Use only the relevant project skill(s) under .agents/skills, which is the Codex repository skill location. AGENTS.md and explicit task requirements retain precedence. Do not load all skills for every task.

| Task | Primary skill |
|---|---|
| Candidate ranking, memes, diversity | peakcut-audience-discovery |
| Competitor/reference metrics | peakcut-reference-analysis |
| Narrative, montage, adaptive duration and finishing | peakcut-cinematic-direction |
| ASR, dialogue boundaries, subtitles | peakcut-asr-dialogue |
| Active Speaker, vertical crop | peakcut-smart-reframe |
| Blind review, model evaluation and quality comparisons | peakcut-viewer-judgment |
| Performance, resource use, AI cost | peakcut-media-performance |

Editing and direction are intentionally combined to avoid duplicate context. Generic WFA skills still own engineering verification and release. This is a documentation-only change: it does not implement Audience-Aware Discovery, alter runtime behavior, modify existing gates, or approve any render/release. Scope checks should verify skill front matter, directory/name matching, new-file-only diff, and repository readback. Local Codex discovery and runtime tests require the local environment and are not implied by repository installation.
