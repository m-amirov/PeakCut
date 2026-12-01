# PeakCut Stage 6E.2 — Neural Speech VAD (r46)

Status: **complete**. Paid AI calls: **0**.
Source: `data/users/u_local/cinematic/cin-eb7789638f9243/source.mkv`, SHA-256 `5dea0802699c25765d84b7825e1b8193ae7819da7ad61bfa7b428b727ee6d49c`.
Track: ordinal **0**, stream **1**, `rus` / `DUB (Line)`.
Model: `k2-fsa-silero-vad-onnx`, sherpa-onnx `2.0.1`, SHA-256 `9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6`, size **643854 bytes**, license **MIT**.
Cache: `data/users/u_local/cinematic/cin-stage6d-semantic-guy-r46-audit/speech-map-stage6e2-1708379fa50e5a93f45200cf.json`, key `1708379fa50e5a93f45200cfe3f5b7db2815c09ca04e3900b77452896b0c69da`.
Activity-map SHA-256: `b84e90b24009aa3ae5bfdd55d79c0ba984d13b2afbe196e1a46d1053e8574741`, size **19112879 bytes**.

## Coverage and durations

Processed: **6898.592 s**; processing time: **59.25 s**; peak RAM: **221331456 bytes**.
Speech-active union: **4572.340 s**; non-speech audio: **1703.576 s**; silence: **622.676 s**; uncertain: **0.000 s**; not checked: **0.032 s**.
Conflicts: **3747**. ASR windows: **431**, unverified: **83**.

## Stage 6E.1 recovery audit

Previously unverified intervals: **16** / **16.350 s**.
VAD speech recovered: **5** / **3.082 s**; visual non-speech recovered: **11** / **11.350 s**; still unconfirmed: **0**.

## Representative inference

| ID | Source interval | VAD segments | Status |
|---|---:|---:|---|
| dialogue-0028 | 1916.660–1923.120 | 1 | complete |
| dialogue-0030 | 1960.380–1971.280 | 1 | complete |
| dialogue-0034 | 1990.880–1997.480 | 1 | complete |
| dialogue-0052 | 3341.760–3345.180 | 1 | complete |
| dialogue-0054 | 3353.160–3358.320 | 2 | complete |
| dialogue-0063 | 3568.940–3573.800 | 3 | complete |
| dialogue-0075 | 3697.460–3703.100 | 1 | complete |
| dialogue-0093 | 4602.220–4625.980 | 4 | complete |
| dialogue-0096 | 4717.820–4729.140 | 1 | complete |
| dialogue-0097 | 4731.380–4735.700 | 1 | complete |

Human listening/transcription verification: **NOT_RUN**.
Automated VAD evidence is not artistic acceptance and does not prove absolute absence of speech on VAD-negative intervals.
