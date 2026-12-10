# Story Arc Intelligence V1 — experimental foundation

Status: isolated candidate generator; NOT integrated or production verified.
Do not merge during the parallel Viral Scene Intelligence V2 production verification.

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
- The prototype accepts a precomputed editorial review. It does not call an
  AI provider, identify characters, extract moments, prove dialogue
  completeness, or judge narrative coherence independently. Scores are not
  observed retention. No existing production behavior changes.

## Integration after V2

1. Reconcile this branch with the verified origin/main after V2. Inspect the
   actual canonical dialogue units, visual scene/event evidence and approved
   interval contracts. Build a deterministic full-film moment catalog with
   complete dialogue or grounded visual evidence. Never fabricate timecodes.
2. Add bounded semantic link discovery with existing budget/transport/cache
   infrastructure, reusing V2 event and whole-story evidence where valid.
   Distinguish shared characters from actual causal/thematic links. Ask for
   explicit setup/payoff, contrast, callback, revelation or escalation
   evidence; rank whole arcs rather than maximizing isolated scene scores.
   Avoid quadratic all-pairs requests and duplicate paid calls per batch.
3. Add a separate story-first candidate path, preserving contiguous-scene
   fallback. Map selected exact intervals into the existing Director and
   render solver. Do not silently include skipped source gaps by using the
   outer envelope. Validate speech boundaries, frame accounting, source
   bounds and safe crop using the existing technical contracts. Keep actual
   batch exclusions at interval granularity.
4. Add coherent hook/context/development/payoff ranking and compare with
   contiguous alternatives. Do not turn subjective editorial preferences
   into mandatory blocking quality gates. Nonchronological editing and J/L
   cuts require separate evidence and render support, and are not implemented.
5. Keep existing Signature V2.1 / V2 placement unchanged until a separate
   Signature V3 change (semantic typography, white/yellow accent, progressive
   reveal and stable adaptive placement). Do not combine visual redesign
   with the first planner integration.

## Verification

Isolated command: python -m unittest discover -s tests -p test_story_arc_intelligence.py -v

Before integration: full suite python tests/run.py before and after the
production change; add the new tests to the normal runner; mocked transport
and budget checks; regression for distant moments, invalid IDs, incomplete
dialogue, actual interval reuse, and no fabricated connection on missing
review. Replay existing jobs without paid calls. Then run one authorized
production batch with at least two distinct story concepts when the source
supports them, actual 30–60 second 1080x1920 MP4s, ffprobe and full decode,
and human listening/artistic review. Do not declare production ready on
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

Remaining integration: current full-source provenance adapter, visual-only
moments with independently grounded evidence, existing transport estimator,
budget ledger and batch cache reuse, authorized provider invocation, global
whole-arc editorial ranking and exact-interval Director/solver adapter.
Do not use the 12-packet ceiling as a default paid request count; select the
actual number from the user's remaining budget and existing provider constraints.
No production behavior changes until V2 is verified and the new mode is wired.

## Visual moment evidence and whole-arc ranking (offline)

- `story_arc_review.visual_moments` admits a visual moment only from an explicit
  source-bound VAD-safe interval with no overlapping canonical utterance and no
  contradictory speech-active/uncertain evidence. A caller supplies source-verified
  frame references and an observation with 2–8 frames spanning at least half the
  interval. The interval is 1–25 seconds. Frame hashes and descriptions are
  included in the visual moment identity. This is reference validation; visual
  interpretation, actual frame extraction/verification and full-source VAD
  provenance remain production integration work.
- `movie_story_graph.extend_with_visual_moments` adds these moments to the same
  source graph without fake transcript units. Existing discovery packets include
  visual descriptions and frame references alongside dialogue. They are text
  evidence packets, not multimodal frame uploads. Old graph reviews cannot be
  reused against a changed catalog. Absence of speech is not a visual description.
- `plan_arcs(..., disjoint=False)` retains overlapping candidate alternatives
  for whole-arc review; default behavior remains unchanged.
- `story_arc_review.review_packet` binds ordered moment IDs and exact source
  intervals to the graph digest and review request. Six editorial dimensions:
  hook (20%), context (15%), coherence (25%), development (15%), payoff (20%),
  emotion (5%). These weights are initial heuristic defaults, not calibrated
  audience behavior. Missing or misplaced hook/payoff anchors cap only their
  editorial scores. The packet does not measure exact output-second hook timing.
- `select_ranked_arcs` checks exact packet and candidate scope, ranks reviewed
  candidates first, and only then applies disjoint source interval selection.
  Unknown whole-arc reviews retain separately labelled link-score fallback.
  Scores are not render gates; the output is still a candidate, not an edit plan.

Regression file: `tests/test_story_arc_review.py` (9 integration-style offline
tests). Run all three isolated files with:
`python -m unittest discover -s tests -p 'test_story_arc*.py' -v` and
`python -m unittest discover -s tests -p 'test_movie_story_graph.py' -v`.
The actual published story_arc_review.py blob
d1bb8845a35ad641863457924f7508a913a7a493 was independently extracted, SHA-checked,
compiled and exercised in nine standalone synthetic smoke tests. The repository
test files and full suite have not been run in the current environment; network
clone and production Windows workspace are unavailable. Do not equate this
smoke result with integration or production acceptance.

Next: validate the existing source-wide semantic artifact and VAD evidence in
a production adapter, extract/verify source frames, connect visual/semantic
observations and whole-arc reviews to the existing transport estimator,
manual budget ledger and batch cache, then map only exact selected source
intervals to Director/solver. No paid calls or render in this stage. V2 must
finish production verification before integration into main.
