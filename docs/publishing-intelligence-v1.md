# Publishing Intelligence V1

After a Cinematic Story passes the existing technical Quality Gate and its
candidate is promoted to result.mp4, prepare a reviewable publication draft:
publication-metadata.json, publication.txt and (when extraction succeeds)
publication-cover.jpg. Failures are non-blocking. No publishing account, AI
request, ASR, full render or extra model is required.

The title candidates are exact complete opening ASR phrases (at most three)
inside the selected source intervals, with question-first local ranking.
No suitable phrase means a neutral draft needing editorial review. The title
limit is 100 characters; avoid copying known technical markers or profanity
into publication text without changing subtitles. This is not a semantic
spoiler detector or a guarantee of monetization. User-supplied publication
metadata can set title, description and film_title, or disable generation.
Film titles are not inferred from source filenames.

The cover is a measured choice among at most five early frames from the
final video, with an output frame index and time. Select that frame in the
YouTube Shorts upload interface; the JPEG is a reference, not a claim that
the platform accepts custom uploads. See
https://support.google.com/youtube/answer/10343433 and
https://support.google.com/youtube/answer/57404.

Each package identifies the final asset by SHA-256, source intervals,
story_key, job and batch identifiers. No invented audience metrics or
publication IDs. All rights and editorial review remain separate.

Existing completed Story jobs can be prepared without rerendering:

    python -m studio.publishing_intelligence --job-dir <job directory> --film-title "<confirmed film title>"

Optional --title and --description override the suggestions. Run only on a
completed job while it is not being rebuilt or rerendered. This local command
writes publication sidecars only; restart or refresh the app if a cached job
list has not noticed the new files.

Integration tests and the normal tests/run.py must pass on the production
checkout before merging. Validate the real saved Story plans without paid
calls and verify the owner-scoped artifact URLs. No upload or auto-comment.
