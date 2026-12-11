# Story First V1.3 — whole-arc selection

Base main: 72898cebdab9e91e7c372061d6ff021e8f35b8a3.
Status: review branch; baseline/full repository regression and live render pending.

## Implementation

- Contextual boundary search now considers zero extra events, preserves
  original complete canonical units (identity, text, timing), and bounds
  enumeration to 256 anchor combinations and 12000 states. Rank by minimal
  added context and duration rather than targeting 38 seconds.
- Convert authenticated expansion packets to at most six complete source-bound
  variants, interleaving seeds. The text-only payload deduplicates exact
  moments and uses compact candidate/utterance aliases. It contains complete
  dialogue, ordered intervals, seed hypothesis and anchor changes.
- The model reviews each entire variant using json_object with reviews:
  id, accepted, score, reason, hook, payoff. Rejected/absent reviews never
  approve a variant. Validate exact graph/catalog/request digest, source
  intervals, canonical units and candidate-scoped ordered evidence. No
  pairwise links are fabricated. Preserve WHOLE_ARC_AI_REVIEW_ACCEPTED
  provenance separately from human editorial acceptance.
- Production expansion prepares and submits this contract through the
  existing estimator, permission checks, ledger and request artifacts.
  Initial dedicated link Discovery and Scene First contracts remain intact.
  The event adapter/direct admission check is preliminary, NOT a full solver
  or render proof. The actual planner retains all technical gates.
- _prepare_story_first_whole_arc_request can prepare a saved authentic
  expansion preview offline. Internal runtime option
  _story_first_prepared_expansion enables one review without repaying
  initial Discovery. Validate its exact graph and packet scope first;
  if stale, reconstruct from original source evidence, never rewrite hashes.
  No paid review without explicit expansion permission and positive budget.
- Accepted reviews flow to the existing direct Story First adapter.
  If that route cannot admit the reviewed variant, stop rather than buy
  a redundant Director. No synthetic relation or inherited seed score.

## Tests and verification scope

Isolated environment: 10/10 tests from the exact published
tests/test_story_arc_whole_selection.py executed with the exact published
studio/story_arc_whole_selection.py and extracted existing dependency
functions (catalog/digest/interval and narrative similarity).
Commands: python -m unittest discover -s tests -v; python -m compileall -q studio tests
in the temporary isolated workspace.
Git blob hashes: 51b2ad962cb1afbf4fee39fa07da1afdfd335620 (module),
c83c5ab4a09e8cfb52c0bf83967b45dec3d4ac22 (test).
This is not a full repository run. Boundary and integration regression
changes are registered in tests/run.py, but not executed here. Git clone
and ls-remote fail due to DNS; no existing Actions workflow. No local
Windows source, provider artifacts, or ledger available. No paid calls.

## Local integration and pilot

Run baseline and final full tests, plus focused expansion, whole-selection
and discovery transport tests before merging. Verify the last V1.2.2 raw
provider response: the reported links omit required ea/eb and cannot pass
the unmodified validator as shown. A regression rejects this shape. Determine
whether actual raw response differed or a local script added evidence.
Audit graph digest drift on identical inputs; do not rewrite old bindings.

Rebuild current exact variants from the saved source-bound expansion preview
and validate each using the actual local planner (no rendering or provider
calls required for the dry plan, when local artifacts permit). Prepare the
actual V1.3 request and preflight; reject unrenderable variants before payment.
Use the same ledger (reported ceiling $0.08, spent $0.02746287, remaining
$0.05253713). Obtain explicit authorization before a single fresh whole-arc
exchange. Never run another initial Discovery, Director or Viewer Judge for
this pilot. On accepted exact variant, render through the existing planner;
check timeline, ffprobe, full decode and Quality Gates. On all rejection,
report actual reasons, not NO_SUPPORTED_EXPANSION. No new architecture
iteration solely to force a candidate. Artistic/listening acceptance pending.
