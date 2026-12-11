# Story First V1.1.1 independent audit

Base: 75db34ecb383e3df4ba33ac7c941bad8353ae5ea.
Status: review branch; production integration and full regression NOT RUN.

## Confirmed defects and changes

- Temporal coverage probes could occupy all six detail packets. Limit their
  share at concept selection, interleave targeted concepts ahead of probes,
  and preserve distinct-event source-time capacity before optional
  alternatives. Capacity hints are retrieval hypotheses, not semantic proof.
- Longest-only packet seeds could exceed payload bounds and be dropped even
  when a compact alternative fit. Test complete alternatives against actual
  JSON packet bytes; never truncate canonical units.
- Compaction estimated a schema without the Story-Link extension. Estimate
  the augmented schema and compact whole packets when necessary, returning
  the same effective packet scope to the live request and response validator.
  Do not repeat nested packet schemas in the prompt.
- Adaptive planning still used the outer source span for disjoint arcs.
  Compute duration from exact reviewed intervals and bound optional VAD gaps
  to those intervals, including alternative candidate recovery. Keep the
  legacy contiguous-scene behavior. Avoid speed-up if it makes an exact arc
  shorter than 30 seconds.
- Carry batch source exclusions into the arc planner and do not clamp an
  out-of-range ordinal onto the last already-selected story.
- Do not attach an unrelated contiguous Whole Story review to Story First.
- Keep exact model-reviewed valid paths eligible before shortlist truncation;
  reject malformed IDs and review types. Distinguish beam/search exhaustion
  from actual discovery coverage. Fix preceding-context seed diagnostics.
- Opt-in internal/API option: story_arc_require_candidate=true, combined with
  story_arc_mode=story_first. In this pilot mode a missing source-bound
  candidate skips paid Director and disallows local scene fallback. Default
  normal Scene First/fallback behavior is unchanged.

## Verification performed in isolated environment

The exact published blobs of studio/story_arc_retrieval.py
(fcb60428b859f156946f8fac717ef100a931be2f) and
tests/test_story_arc_retrieval.py
(a0f29320d97e29d1e82b3e902cd8ef39c8add9c9) match the locally tested files.

Commands from temporary workspace:
- python -m unittest discover -s tests -v: 8/8 standalone helper tests.
- python -m compileall -q studio tests: isolated two files only.

The full repository cannot be cloned in this environment (DNS failure).
New integration/planner/review regression cases are registered but have NOT
been executed. No production replay, render, provider calls, or charges.
Do not merge before the normal baseline and full regression gates.

## Remaining production work

The current hierarchy is still local lexical retrieval plus a single semantic
exchange. It does not retrieve new material after receiving a short seed.
If real offline payload inspection or the next authorized Discovery still
finds only short seeds, implement a bounded, separately budgeted targeted
retrieval/review round, not automatic unrelated padding or repeated full-film
requests. Do not copy previous semantic ratings to expanded intervals.
The visual-only graph admission and actual visual-only render adapter are
still incomplete: the latter requires dialogue units. Verify exact Director
scope and all recovery paths against selected source intervals using a real
or mocked production pipeline, rather than only testing the graph.
Use the real pilot cache and ledger locally; no paid retry without permission.
