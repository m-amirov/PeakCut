# Viral Scene Intelligence V2

Scope: adaptive Cinematic Story. V1 and legacy modes remain available.

- Discovery may receive at most six complete canonical dialogue windows (5000 serialized UTF-8 bytes for the whole-story section, no clipped utterances), including one shorter alternative where a valid existing window is available.
- The exact schema and prompt are used by transport estimation, preview, reservation and provider call. If whole-story transport cannot fit, use event-only Discovery. There is no mandatory new AI stage.
- A whole-story rating is an editorial preference, not approval of any cut. It is tied to source SHA, chronological unit IDs/timestamps and canonical transcript digest. Invalid or absent whole-story rows do not invalidate otherwise usable event scores. The Director and existing planner remain authoritative for feasibility and source bounds.
- Timing and comedy evidence adjust the model estimate; long tails, late hooks and absent payoff anchors do not receive full credit. Only existing whole-dialogue windows are compared, not arbitrary intra-utterance cuts.
- A candidate AI estimate is distinct from the final output heuristic and from independent viewer review. Historical offline V1 replays have no V2 semantic ratings until a new authorized Discovery response exists.
- Optional caption placement uses two samples per selected group, up to 24 groups and an eight-second soft sampling limit; insufficient evidence keeps Signature V2.1. Existing decoded pixel checks and fallback are retained.
- Speaker evidence rejects ambiguous distinct subjects and will not confirm a different sole face merely because it is visible. This does not guarantee all speakers are correctly framed.

## Optional independent viewer judge

Default: no provider call. Generate a blind packet of six frames and timestamped retained transcript of the actual final MP4:

```powershell
.venv\Scripts\python.exe -m studio.viral_viewer_judge --job-dir "<completed job directory>"
```

To explicitly request an additional paid review using the existing user budget ledger, stop all PeakCut workers/server and other ledger writers first (the current ledger lock is process-local), then run:

```powershell
.venv\Scripts\python.exe -m studio.viral_viewer_judge --job-dir "<completed job directory>" --model google/gemini-3.1-flash-lite --authorize-paid --server-stopped
```

This is not required for production. The command refuses an absent/mismatched ledger, and reserves through the existing cinematic budget guard. A review is bound to the exact final asset SHA, written to viral-viewer-review.json, and never changes the render or selection. It uses sampled frames and retained ASR, not full-motion viewing or listening. The review does not certify publication, rights or audience retention.

## Verification required before merging

Run the new whole-story tests and the complete existing regression suite, validate preflight/transport with mocked providers, replay the five saved V1 jobs with no paid calls, then separately authorize and test a fresh V2 Discovery on the same source. Verify score provenance, short alternatives, batch reuse, no source overlaps, five real MP4 files, decoded captions and listening/artistic A/B. Legacy offline replay cannot demonstrate semantic scoring by Gemini V2.
