# Story First V1.2.1: semantic contract and targeted expansion

Base main: f4e383fa3c4955f5063087fefd6783bf36a7982c.
The V1.2.1 changes are integrated into main. A production render still requires
the separate live-budget authorization and is not implied by engineering tests.

## Changes

- Generate the allowed relation vocabulary from the same RELATIONS set used
  by the local validator; include concise definitions and explicitly disallow
  dialogue_continuation. Keep the lightweight json_object provider transport.
- Allocate evidence aliases per moment occurrence; reject non-string alias
  values, duplicate pairs and unexpected fields. Distinguish individually
  valid rows from accepted links (a mixed invalid response remains fail-closed).
- Keep source-scoped endpoints of rejected links only as UNCONFIRMED retrieval
  hypotheses without their relation or score. Validate original canonical
  packet identity and graph scope before using those endpoints.
- Retrieve short chains and look outside the prior packet for non-overlapping
  distinct-event context. The initial retrieval heuristic requires shared
  lexical terms and a gap of at least 30 seconds from the seed envelope.
  Search is bounded (4 seeds, 2 packets, 8 moments per packet, 9000 bytes per
  packet, 18000 bytes total; provider preflight still applies). These are
  conservative initial parameters, not measured editorial optima.
- Construct a new request with complete canonical moments, fresh aliases,
  packet scope and parent digest. No previous relation or score is accepted
  into the expansion plan. Require fresh source-bound links, a complete
  30–60-second arc, a seed moment and newly retrieved context.
- Prepare the expansion preview without spending. The optional second
  exchange is gated by story_arc_expansion_allowed=true, explicit budget
  permission, a positive persisted budget and actual preflight; local
  recovery never pays for it. No retry loop. Preserve both request artifacts
  (ai-request-discovery.json and ai-request-story-expansion.json).
- Preserve Scene First and signature rendering. Version the dedicated
  Story First cache contract; do not invalidate unchanged Scene First keys.

## Director audit

The local production planner rebuilds the exact source-bound conversation
sequence via _story_local_sequence after rebinding a Story First arc.
Its chronology is not taken directly from the paid Director sequence.
However, Director response validity participates in recovery decisions and
other downstream selection/metadata logic. Do not equate this static
observation with proof that Director is redundant in every production case.
The optional direct route is now enabled only when the validated Story First
arc contains at least two distinct source events, exact non-overlapping source
intervals, complete canonical dialogue units, and a 30–60-second natural
duration. It hands the arc to the existing local planner and preserves the
technical plan gates with the explicit status
DIRECTOR_SKIPPED_SOURCE_BOUND_STORY_ARC and plan_source=STORY_FIRST_LOCAL_PLAN.
It does not claim a provider answer, does not fill source gaps, and does not
fall back to Scene First when the source-bound validation fails.

## Verification

The helper and transport/integration regressions pass in the repository
environment. The mandatory helper, transport, full-suite and compile checks
were run before integration:
- studio/story_arc_expansion.py: 6fd878eea53d9bd3d57c9c19bb225ad7488b0476
- tests/test_story_arc_expansion.py: 9fa994647a663f8de7eccfd32a936158815c4c08

The tests use synthetic dialogue with timings from the reported short chains.
They do not prove semantic expansion on the actual film. The production
transport/integration regression cases include a mocked end-to-end direct local
route and must be run with the repository's full suite before merge. No paid
calls are part of engineering verification.

## Next local step

Replay the exact saved V1.2 response against its original contract and current
source graph. Confirm accepted_link_count=0 for dialogue_continuation,
preserve authentic unconfirmed hypotheses, inspect the retrieved full-film
context and verify actual serialized expansion request/preflight. Use the
existing pilot ledger (reported ceiling 0.08, spent 0.02487897, remaining
0.05512103) without resetting or bypassing it. Only make a fresh request with
explicit permission. Prefer the prepared targeted review if the real prior
seed can be authentically expanded; otherwise use corrected Discovery.
