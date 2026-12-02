# Stage 6F.1 Narrative Character Edit contract

Status: `PROPOSED_NOT_USER_APPROVED`.

This contract is a mechanical binding policy for a source-backed narrative
edit. It does not grant Director, owner, listening, rights, artistic, or
publication acceptance.

## Rationale

Strict Character Montage remains unchanged: the existing 80% target identity
threshold and global target identification are preserved. Narrative editing
needs a separate accounting because a confirmed interlocutor may be necessary
to complete a spoken exchange, while that frame is not evidence that the target
character is visible.

The renderer therefore measures three non-overlapping categories:

- `target_identity`: only `target_character` anchors, using the existing 80%
  threshold;
- `context`: a confirmed, source-backed `context_face` anchor used for dialogue
  continuity, with zero target identity credit;
- `unknown`: anything explicitly marked unknown, measured separately with zero
  target identity credit and a production block.

## Required evidence

- Every selected segment must be present in the saved external proposal.
- Every segment must have a saved source-backed strict vertical crop anchor.
- The final render must be 100% strict vertical crop coverage, with no
  letterbox, blur background, adaptive foreground, mirroring, or random
  distortion.
- Context is allowed only when its saved anchor is confirmed as dialogue
  context; it never increases target coverage.
- Unknown or unbound material is not a production-approved fallback.
- The 80% target threshold is not lowered to pass a particular PoC.

The contract remains proposed until the user/Director supplies the independent
approval and the separate artistic, listening, rights, and publication gates
are explicitly verified.
