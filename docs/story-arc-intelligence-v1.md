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
