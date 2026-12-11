# Story Arc Intelligence V1 — production integration

Status: engineering integration complete; live AI/render/artistic verification
is `PENDING`. This document does not claim production verification.

No paid AI request or user-media render was performed for this integration.

## Why this exists

The current conversation candidate search in studio/cinematic.py ranks contiguous
source windows and stops at long unproven dialogue gaps. V2 whole-story review
scores these windows; it does not itself construct a new edit from distant
source moments. Story Arc Intelligence adds a separate chronological graph of
approved moments. A gap in source time is not included in output duration.

## Current API

- build_catalog(moments, source_sha256=..., source_duration=...): input moment
  rows have id, event_id, start, end, evidence_ids. The caller must derive these
  from canonical source evidence and approved intervals, not model timestamps.
  The catalog digest binds the exact interval list to a source SHA.
- plan_arcs(catalog, review, excluded_intervals=...): review references the
  catalog digest, source SHA and links. Each link has from, to, relation, score,
  from_evidence and to_evidence. Link evidence IDs must belong to their
  corresponding endpoint. This validates references, not semantic truth.
- Output is CANDIDATE_ONLY, with selected_source_intervals, event_ids,
  moment_ids, link_evidence, natural_duration_seconds and score provenance.
  Source envelope is diagnostic only. Rendered duration is NOT measured.
- Search currently uses chronological non-overlapping paths, bounded beam
  enumeration, two or more distinct events, natural duration 30–60 seconds,
  and greedy disjoint batch selection. Limit exhaustion retains found paths.
  Beam pruning and greedy selection do not prove global optimality.
- The offline modules remain provider-free and do not approve a render. The
  production adapter supplies the existing full-source provenance, verifies
  actual cached frame bytes, consumes an already obtained/cached Story-Link
  response, and maps selected exact intervals into the existing Story solver.
  Missing semantic or visual evidence remains explicitly unavailable.

## Production integration

1. `cinematic._story_arc_full_source_provenance` accepts Story First only after
   the existing `speech_index.full_source_index_proof` passes for the current
   source. Semantic blocks and canonical complete units are reused. Absence of
   ASR text is not treated as absence of speech.
2. `studio/story_arc_integration.py` verifies source-frame paths, bytes, image
   decoding and SHA-256 values under the current job directory. Optional visual
   moments still require independently supplied VAD-safe intervals and visual
   observations; a frame hash or character/keyword match alone is insufficient.
3. `discovery_contract` adds bounded Story-Link output to the existing
   Discovery request. It reuses the established prompt, model, transport
   estimator, preflight, budget ledger, request provenance and batch cache. It
   does not introduce another mandatory provider call or an all-pairs loop.
4. `plan_from_discovery` validates exact packet scope and source evidence,
   ranks complete arcs as wholes when a review response exists, and otherwise
   labels the result `editorial_link_estimate` / `NOT_RUN`; it never presents
   missing artistic review as PASS. The review dimensions are hook, context,
   coherence, development, payoff, emotional impact, contextual comedy, pacing
   and unnecessary-tail control, with the supported nine arc types.
5. Story First is selected through `story_arc_mode=story_first`; the public
   Cinematic Story profile uses it for new jobs, while historical saved jobs
   normalize to `scene_first`. If source-wide proof or Story-Link evidence is
   unavailable, the existing contiguous Scene First planner remains the
   explicit fallback and the Story Arc status remains BLOCKED/NO_CANDIDATE.
6. `candidate_to_story_inputs` and the existing `_story_solver_blocks` pass
   exact selected source intervals and complete unit IDs. Duration is the sum
   of selected source moments; source gaps are omitted and not restored by the
   solver. Chronological order is retained; nonchronological editing and J/L
   cuts are not implemented.
7. Keep existing Signature V2.1 / V2 placement unchanged until a separate
   Signature V3 change (semantic typography, white/yellow accent, progressive
   reveal and stable adaptive placement). Do not combine visual redesign with
   this planner integration.

## Verification

Focused command: `python -m unittest tests.test_story_arc_intelligence
tests.test_movie_story_graph tests.test_story_arc_review
tests.test_story_arc_integration -v`.

Baseline and final full `python tests/run.py` runs, normal-runner registration,
mocked transport/budget checks, distant moments, invalid IDs, incomplete
dialogue, exact interval reuse and no fabricated connection on missing review
have been executed. Existing jobs were only replayed offline; no paid calls
were made. A separately authorized production batch is still required for
distinct story concepts, real 30–60 second 1080x1920 MP4s, ffprobe/full decode,
human listening and artistic review. Do not declare production ready on
synthetic tests alone. Existing V2 gates and user data must be preserved.

## Movie Story Graph & Semantic Link Discovery (implemented offline adapter)

`studio/movie_story_graph.py` provides three deterministic steps:

- `build_movie_graph(blocks, canonical_units, source_sha256=..., source_duration=...)`
  consumes current source-connected semantic blocks and canonical dialogue units.
  The caller must validate full-source provenance with the existing cache/speech
  index checks and supply all units, including incomplete ones. The full-source
  cache's top-level complete-unit list alone is not sufficient. Moment candidates
  preserve complete utterances, reject conflicting/partial speech and uncovered
  intervals, and include text in their identity. Defaults: 4–25 seconds per moment,
  at most 3 seconds of internal dialogue gap, short and long alternatives per
  starting unit. Analysis coverage is NOT render approval.
- `discovery_packets(graph, ...)` creates bounded JSON payloads and response
  schemas; no network call. The default packet limit is 12, 20 moments per packet,
  14,000 compact JSON bytes including schema, 24 links per response. These are
  prototype upper bounds, not a budget recommendation or provider token estimate.
  Sparse lexical retrieval and eight time buckets favor cross-film coverage.
  Whole utterances are never truncated. Coverage and omitted IDs are reported;
  sampling is not an exhaustive semantic search.
- `collect_links(graph, discovery, responses)` accepts responses indexed by
  request ID. It checks request digest, source graph, exact packet membership,
  chronological non-overlap, distinct events, allowed relation type and evidence
  IDs. Duplicate rows within a packet are rejected. Conflicting links across
  packets are discarded; consistent repeated estimates retain the lower score.
  It returns the existing arc planner's review contract. Missing responses do
  not create links. Evidence references prove membership, not semantic truth.

The isolated test suite exercises catalog -> mocked discovery -> accepted links ->
multi-moment arc candidate (35 seconds assembled across a 2,010-second source
envelope), invalid/cross-packet evidence, incomplete speech, bounds, digest
binding, coverage and conflicting links. Run:
`python -m unittest discover -s tests -p 'test_movie_story_graph.py' -v`.

The engineering adapter now covers full-source provenance, actual frame-byte
verification, existing transport/budget/cache contracts and exact-interval
Director/solver mapping. A Story-Link response without a separate whole-arc
review remains explicitly labelled `NOT_RUN`; a live AI response, real render
and independent artistic acceptance are still separate release gates. Do not
use the 12-packet ceiling as a default paid request count; select the actual
number from the user's remaining budget and existing provider constraints.

## Visual moment evidence and whole-arc ranking (offline)

- `story_arc_review.visual_moments` admits a visual moment only from an explicit
  source-bound VAD-safe interval with no overlapping canonical utterance and no
  contradictory speech-active/uncertain evidence. A caller supplies source-verified
  frame references and an observation with 2–8 frames spanning at least half the
  interval. The interval is 1–25 seconds. Frame hashes and descriptions are
  included in the visual moment identity. The production adapter additionally
  reads and decodes actual cached frame bytes and recomputes their hashes;
  visual interpretation remains an estimate, not manual acceptance.
- `movie_story_graph.extend_with_visual_moments` adds these moments to the same
  source graph without fake transcript units. Existing discovery packets include
  visual descriptions and frame references alongside dialogue. They are text
  evidence packets, not multimodal frame uploads. Old graph reviews cannot be
  reused against a changed catalog. Absence of speech is not a visual description.
- `plan_arcs(..., disjoint=False)` retains overlapping candidate alternatives
  for whole-arc review; default behavior remains unchanged.
- `story_arc_review.review_packet` binds ordered moment IDs and exact source
  intervals to the graph digest and review request. Nine editorial dimensions:
  hook, context, coherence, development, payoff, emotional impact, contextual
  comedy, pacing and unnecessary-tail control. These weights are initial
  heuristic defaults, not calibrated audience behavior. Missing or misplaced
  hook/payoff anchors cap only their editorial scores. The packet does not
  measure exact output-second hook timing.
- `select_ranked_arcs` checks exact packet and candidate scope, ranks reviewed
  candidates first, and only then applies disjoint source interval selection.
  Unknown whole-arc reviews retain separately labelled link-score fallback.
  Scores are not render gates; the output is still a candidate, not an edit plan.

Regression files: `tests/test_story_arc_review.py` and
`tests/test_story_arc_integration.py`. Run all Story Arc files with:
`python -m unittest discover -s tests -p 'test_story_arc*.py' -v` and
`python -m unittest discover -s tests -p 'test_movie_story_graph.py' -v`.
The focused regression result in this workspace was `129/129`; the final full
runner ended with `All tests passed.` These are engineering gates only, not
live production or artistic acceptance.
