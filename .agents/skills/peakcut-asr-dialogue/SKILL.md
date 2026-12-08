---
name: peakcut-asr-dialogue
description: >-
  Use for ASR, VAD, speech coverage, canonical word timestamps, subtitle fidelity and natural dialogue boundaries in PeakCut.
---

# ASR and dialogue fidelity
Inspect studio/transcribe.py, asr_worker.py, speech_index.py, speech_vad.py, caption_display.py and cinematic_stage6d.py as applicable. Read the current language/model and track contract before proposing changes.

1. Trace the selected audio track, language/model, source hash, scope, timestamp offsets and speech index provenance. A partial speech index is not proof of full-source coverage. VAD absence is not proof of silence when coverage or signal is uncertain.
2. Identify the first failing layer: audio extraction/track choice, ASR recognition, timestamp mapping, reconciliation, dialogue segmentation, caption display or render. Keep raw ASR separate from canonical words and display-only edits; never invent words, rewrite source dialogue or silently drop necessary speech.
3. Preserve complete semantic turns. A comma or short pause alone cannot establish closure; evaluate neighboring words, punctuation, continuation and available acoustic/context evidence. Treat unknown or clipped boundaries explicitly. Prefer bounded source-context repair and reuse valid cached evidence.
4. Map caption intervals through actual segment/speed/transition timing. Check ordering, clipping, language, readability, sync, overlapping speakers and text changes. Keep censorship or presentation transformations display-only per current policy.
5. Test the specific failure with realistic fixtures including Russian dialogue when relevant, punctuation/pauses, speech crossing segment boundaries, unknown tokens, track/language mismatch and partial coverage. Measure ASR accuracy only against genuine reference transcription; distinguish word error from segmentation error.
6. If actual media is accessible, listen at normal playback speed to the precise output, compare source and exported words, and document time-coded defects. Otherwise mark listening NOT_RUN; do not call subtitle/ASR artistic acceptance PASS from logs alone.

Use existing engines and caches; no model migration, downloads, paid transcription or new dependencies without task-specific approval.
