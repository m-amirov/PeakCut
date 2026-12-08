---
name: peakcut-media-performance
description: >-
  Use for PeakCut slow video processing, FFmpeg/NVENC, ASR/ASD CPU or GPU fallback, cache reuse, memory, AI cost and job resource bottlenecks.
---

# Media performance
Inspect studio/media.py, render.py, jobs.py, load.py, cinematic_active_speaker.py, cinematic_ai.py and ai_budget.py as relevant. Measure on the actual target host when available; do not assume CUDA/NVENC availability from a GPU name.

1. Record baseline source identity, duration, options, commit, stage timings, hardware/provider, peak memory/VRAM, decode passes, model calls and cost where available. Distinguish queue delay, local compute, I/O, network, retries and rendering.
2. Trace the dominant bottleneck to its owner. Reuse source analysis/proxies, valid speech/face caches and paid-response replay. Cache keys must include the inputs/model/version/track needed for correctness; never treat stale or partial evidence as complete.
3. Prefer one bounded decode/analysis pass, batching and measured concurrency over repeatedly reading the entire movie. Respect resource admission, cancellation and existing temporary path handling on Windows. Do not create persistent copies of media/model caches or touch active jobs.
4. Probe actual FFmpeg encoders, runtime execution provider and memory limits before claiming acceleration. Verify fallback behavior; a successful GPU probe does not establish that the real job used it. Compare same input/output contract, not faster degraded media.
5. Preserve manual budget settings and existing ledger/reservation/retry semantics. Use existing replay/fixtures for development. Do not initiate paid calls, raise budget or retry ambiguous paid requests without authorization and accounting.
6. Run targeted regression and comparable timing samples; report actual stage deltas, cache hit/miss, resource use and quality parity. If the production host or media is absent, mark performance unmeasured.

Keep scope small; do not rewrite the pipeline, remove safeguards, change model providers or add generic profiling infrastructure without demonstrated need.
