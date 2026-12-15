# Cinematic product audit and UI reliability — 2026-12-15

Baseline: 52c29c1280eeeae1d7765438a9ebc80c0e6996bf. Visual Subject Intelligence V1 remains a separate draft PR (#13). This patch does not change framing, montage selection, ASR, caption style, music, or provider retry permissions.

## Evidence and priorities

Four user-provided reference MP4s: 2026-12-10 20-03-58 (55.31 s, 1080x1080), 20-04-02 (60.00 s, 1080x1080), 20-04-05 (58.33 s, 1080x1080), 2026-12-12 06-34-51 (35.76 s, 720x1280). The fourth includes a landscape image in a black portrait canvas. Rush Hour output: 33.50 s, 1080x1920. Frame contact sheets and loudness measurements support visual comparison only; human listening and retention analytics are unavailable. Do not copy square/letterbox layout or normalize to the references' loudness.

P0: recover anchored visual subjects without inventing identities; inspect Rush Hour 0–6, 8–13, 16–20, 23–25 s against horizontal source; validate PR #13 on two films. P0: one end-to-end live Discovery after explicit user consent, then batch completion; the local recovered output is not evidence that the revised provider contract works. P1: compare source-bound story candidates for immediate hook, meaningful setup/development/payoff, reactions and emotional/comedic outcome. Do not favor unrelated scenes, force cuts or claim measured retention. P1: review transcript against selected audio and caption spacing/face overlap separately from pixel integrity. P1: compare music/dialogue mix by human listening; retain license/rights gates. P2: simplify job navigation, batch summary and diagnostics after actual browser testing.

## Implemented

- Keyed job-card reconciliation replaces blanket innerHTML polling. Stable cards and their media DOM nodes survive updates; shared-budget changes update individual child markup. New completion revision replaces the old preview. Preserve compatible select values and disclosure state. Guard concurrent polling and ignore responses for a replaced view.
- Do not display terminal analysis ETA or unknown planned duration as zero; distinguish a downloadable render from artistic/listening/rights/publication approval. Compact public quality summary contains only measured gate fields or explicit unconfirmed defaults.
- Prioritize stage-specific failure kind over generic response-validation status; speech-index, graph, batch-wait and whole-arc failures have distinct labels.
- Rebuild/resume explicitly local-only; changing a budget ceiling does not start a provider request. Cancelled positive-budget confirmation sends no PATCH. Selecting a library track switches the actual music mode.
- No new paid retry endpoint added: need actual request digest and explicit per-stage consent bound to current validated contract, and tests for shared ledger/sibling isolation.

## Validation

Isolated Chromium DOM fixture: 8/8 checks passed with the exact cinematic-ui.js blob 4c6e0ca17fe133b86f89d082fdaf0c69a6a826e8. Browser file navigation was restricted, so fixture HTML was loaded with the identical script inlined. The fixture checks node identity and state, not actual media playback, real authenticated API, or full application layout. Test fixture in tests/fixtures/cinematic-ui-state.html. Python regression and static UI assertions added but not executed here. Git checkout blocked by DNS; user's local browser/server inaccessible. Full baseline/final suites and real UI validation required before integration. No production render or paid call made. Main unchanged.

Local acceptance: run the existing baseline and final suites (UTF-8), targeted job recovery and UI i18n tests, compileall, pip check, git diff --check; serve the fixture locally and verify all checks; actual UI playback through >=5 polling cycles, sibling budget changes, music selection, cancel consent (network no PATCH), retry semantics, Russian/English, narrow and desktop layout, status/failure text, stale response, and real job download. Do not merge before mandatory gates.
