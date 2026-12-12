# Editorial Intelligence V2.2 — bounded autonomous director (experimental)

Development baseline: `a73885d580f54f4018d6670fc6d95b6ac202b4e1`.
This adds a source-bound, opt-in post-planner picture review to the existing
Cinematic Director and V2.1 native renderer. It does not replace Story Arc,
ASR, audio, captions, or Smart Reframe V2. No default activation.

## Pipeline

1. Build the ordinary Story audio/timeline and captions as before.
2. Retrieve bounded, diverse unused same-event or nearby scene windows and
   safe adjacent J/L handles. Preserve the opening and end; prioritize linked
   retained dialogue rather than a fixed cut frequency. Batch-excluded source
   intervals are not reused. At most eight candidates per request.
3. Decode five exact alternate source samples plus two base source pictures
   per candidate into a labeled image packet. Bind the actual images, scene
   IDs, ranges, retained dialogue and immutable V2.1 audio contract to the
   request fingerprint. Use the existing Director model and existing budget
   estimator, reservation and provider path; at most one attempt. A separate
   `ai-request-editorial-v22.json` protects the original Director artifact.
4. The model may select zero to three known operations, with a specific
   dialogue link and visual justification. No new timestamps from the model.
   Unknown/stale IDs, false same-event claims, duplicates, unmatched dialogue,
   uncertain visible mouth activity, unsupported geometry and invalid source
   footprints do not execute. Reaction and J/L require same-event evidence,
   matching checked neural VAD negative / zero ASR words and an actual sampled
   face match. This reduces false lip-sync; it does not prove it continuously.
5. For object-only commands, require no detected face in the reviewed samples,
   local template association and viable crop. At render, re-decode the actual
   alternate frame range and associate the object template on every analysis
   frame; reject ambiguous, lost, excessively fast or unsupported tracks.
   Reuse native 9:16 crop geometry, safe static fallback and bounded dynamic
   trajectory when a runtime graph file is supported. No new model installed.
6. Compile the decisions into the already validated V2.1 command contract.
   The same native renderer replaces only picture frames, not audio. All
   approvals are labeled authorized model source review, never human review.

## Enablement and budget

`editorial_direction_v22_enabled: true` is a strict, opt-in Story option in the
native API/worker and the compact experimental UI checkbox. Default false. Existing explicit
`ai_mode=enabled`, `director_budget_permission=true` and positive configured
budget are required before the live request. The stage must have remaining
budget in the same persistent (possibly shared batch) ledger. Cached and
local-only recovery paths make no new calls. If preflight cannot establish
cost, provider fails, no safe edit exists, or plan is unsupported, the ordinary
base Story remains available. No fabricated approval or provider retry.
The report `editorial-direction-v22-report.json` records actual scope, estimate,
selected/approved/rejected operations and status; the existing V2.1 execution
trace records commands actually rendered. Ledger is authoritative for usage.

## Saved production validation (no repeat ASR/Discovery)

From the local repo use the preflight-only command first:

```powershell
$env:PYTHONIOENCODING = 'utf-8'
python tools/prepare_editorial_direction_v22.py --candidate-id editorial-v2-c02-b-spider-extended --output D:\HardWork\c02b-v22-review.json
```

This produces a sibling `c02b-v22-review.report.json` with the exact request
scope and estimate; it also writes a `PREFLIGHT_ONLY` request artifact with no
reservation and does not contact the provider or produce a sealed review.
Only after explicit permission for a paid run, use a **new output filename**
and `--allow-paid`. The command still requires the saved job's existing budget
permission and positive remaining ledger budget, and never resets the ledger.
If the model selects safe commands, it writes a V2.1-compatible sealed review.
Then render it without a new provider call:

```powershell
python tools/replay_editorial_direction_v21.py render --candidate-id editorial-v2-c02-b-spider-extended --review D:\HardWork\c02b-v22-live.json --variant v22-r1
```

Use C02-A, C04 candidate IDs from existing V2.1 tooling as additional checks.
For a genuinely unseen moment, validate the ordinary worker opt-in on a new
source-bound Story plan with cached or legitimately authorized Discovery.
Do not treat preselected benchmark scenes as proof of generalization.

## Tests and limits

Run `python tests/test_editorial_direction_v22.py` and
`python tests/test_editorial_direction_v22_integration.py`, then full
`tests/run.py` once on the final checkout. The development tests use mocks
and synthetic source frames; no live provider call, original film or native
production render was executed during development. Native integration,
full regression suite, real production replay, A/B PCM/ASS equality, decoded
frame changes and human listening/artistic review remain required.

Initial scope is hard-cut 30–60s Cinematic Story, native-speed edited segment,
square pixels, one insert per base segment. No crossfade or audio retiming;
no automatic global activation. Genre-sensitive prompt guidance and dialogue-
anchored proposals are implemented, but full autonomous restructuring, robust
visual understanding, neural object tracking, measured retention and continuous
lip-sync proof are not. Conservative rejection is expected; no edit is a valid
result. Do not promise artistic or autonomous production acceptance based on
synthetic tests. Do not change Signature V3.1, music, or advance to V3 until
production evidence supports V2.2.
