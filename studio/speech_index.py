"""Canonical source-time speech index for cinematic caption and dialogue work.

This module deliberately has no FFmpeg or model dependency.  It owns the
provenance key, the overlap reconciliation rules, and the resumable index
shape.  Callers provide decoded audio and an existing local ASR recognizer.
All timestamps in this module are source timestamps; timeline mapping belongs
to the montage planner and is never persisted here.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path


INDEX_VERSION = "stage6e1-canonical-speech-index-1"
ALGORITHM_VERSION = "stage6e1-overlap-align-v2"
WORD_NORMALISATION_VERSION = "unicode-casefold-edge-punctuation-v1"
INDEX_FILE_PREFIX = "speech-index-stage6e1-"
FULL_SOURCE_SCOPES = frozenset({"full_audio", "full_source", "full_source_vad", "full_timeline"})
FULL_SOURCE_TAIL_TOLERANCE_SECONDS = 2.5

_WORD_RE = re.compile(r"\s+")
_EDGE_PUNCTUATION = "\"'«»“”„‟.,!?;:()[]{}<>—–-"


def _number(value, fallback=0.0):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return fallback
    return value if math.isfinite(value) else fallback


def word_text(row: dict | None) -> str:
    if not isinstance(row, dict):
        return ""
    return str(row.get("w", row.get("text", row.get("word", row.get("content", "")))) or "").strip()


def normalised_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value or "")).casefold().strip()
    value = value.strip(_EDGE_PUNCTUATION)
    return _WORD_RE.sub(" ", value)


def normalise_words(rows: list[dict] | None) -> list[dict]:
    out = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        start = _number(row.get("s", row.get("start", row.get("start_time"))), -1.0)
        end = _number(row.get("e", row.get("end", row.get("end_time", start))), -1.0)
        text = word_text(row)
        if not text or start < 0 or end <= start:
            continue
        item = {"w": text, "s": round(start, 3), "e": round(end, 3)}
        for key in ("word_id", "confidence", "context_end_proven", "context_end"):
            if row.get(key) not in (None, ""):
                item[key] = row[key]
        out.append(item)
    return sorted(out, key=lambda row: (row["s"], row["e"]))


def audio_track_id(track: dict | None) -> str:
    """Return a stable identity for the selected source audio stream."""
    track = track if isinstance(track, dict) else {}
    fields = (
        ("ordinal", track.get("audio_ordinal", track.get("ordinal", ""))),
        ("stream", track.get("index", "")),
        ("language", str(track.get("language") or "").strip().lower()),
        ("title", str(track.get("title") or "").strip()),
        ("codec", str(track.get("codec") or track.get("codec_name") or "").strip().lower()),
        ("channels", track.get("channels", "")),
    )
    return "|".join(f"{key}={value}" for key, value in fields)


def cache_metadata(source_sha256: str, track: dict | None, language: str, model_version: dict | str,
                   algorithm_version: str = ALGORITHM_VERSION) -> dict:
    model = model_version if isinstance(model_version, dict) else {"id": str(model_version)}
    payload = {
        "source_sha256": str(source_sha256 or "").lower(),
        "audio_track_id": audio_track_id(track),
        "language": str(language or "").strip().lower(),
        "model": model,
        "algorithm_version": str(algorithm_version),
        "word_normalisation_version": WORD_NORMALISATION_VERSION,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {**payload, "cache_key": hashlib.sha256(encoded).hexdigest()}


def index_path(root: Path, cache_key: str) -> Path:
    return Path(root) / f"{INDEX_FILE_PREFIX}{str(cache_key)[:24]}.json"


def load_matching_index(root: Path, metadata: dict) -> tuple[Path, dict] | None:
    root = Path(root)
    for path in sorted(root.glob(f"{INDEX_FILE_PREFIX}*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if data.get("version") != INDEX_VERSION:
            continue
        if data.get("metadata") == metadata:
            return path, data
    return None


def _read_index(path: Path) -> dict | None:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def full_source_index_proof(index: dict, expected_metadata: dict | None = None,
                            source_sha256: str = "", coverage_report: dict | None = None) -> dict | None:
    """Return source-wide coverage evidence, or ``None`` for an unsafe index.

    A directory name, file size, or word count is not a completeness proof.
    The producer must mark the search scope and persist a completed window
    build whose source-time windows cover the source from start to finish.
    """
    if not isinstance(index, dict) or index.get("version") != INDEX_VERSION or index.get("status") != "complete":
        return None
    metadata = index.get("metadata") if isinstance(index.get("metadata"), dict) else {}
    if expected_metadata is not None and metadata != expected_metadata:
        return None
    expected_hash = str(source_sha256 or (expected_metadata or {}).get("source_sha256") or "").lower()
    if expected_hash and str(metadata.get("source_sha256") or "").lower() != expected_hash:
        return None
    if not metadata.get("source_sha256") or not metadata.get("audio_track_id") or not metadata.get("language"):
        return None
    if not isinstance(metadata.get("model"), dict) or not metadata["model"].get("model_id"):
        return None
    if not metadata.get("algorithm_version") or not metadata.get("word_normalisation_version"):
        return None
    scope = str(index.get("search_scope") or metadata.get("search_scope") or "").strip().lower()
    if scope not in FULL_SOURCE_SCOPES:
        return None
    if not isinstance(index.get("hypotheses"), list) or not isinstance(index.get("intervals"), list) or \
            not isinstance(index.get("words"), list):
        return None
    source = index.get("source") if isinstance(index.get("source"), dict) else {}
    duration = _number(source.get("duration"), 0.0)
    if duration <= 0 or index.get("timestamp_space") != "source" or index.get("timeline_mapping") != "not_present":
        return None
    build = index.get("build") if isinstance(index.get("build"), dict) else {}
    try:
        completed_windows = int(build.get("completed_windows"))
        total_windows = int(build.get("total_windows"))
    except (TypeError, ValueError):
        return None
    if build.get("status") != "complete" or total_windows <= 0 or completed_windows != total_windows:
        return None
    ranges = []
    for row in index.get("hypotheses"):
        if not isinstance(row, dict):
            continue
        start = _number(row.get("source_start"), -1.0)
        end = _number(row.get("source_end"), -1.0)
        if 0 <= start < end:
            ranges.append((start, min(duration, end)))
    merged = source_intervals(ranges, duration)
    covered_start = merged[0][0] if merged else None
    covered_end = merged[-1][1] if merged else None
    active_ranges_cover_source = (len(merged) == 1 and covered_start <= 0.01 and
                                  covered_end >= duration - FULL_SOURCE_TAIL_TOLERANCE_SECONDS)
    vad_report_proves_source = False
    if not active_ranges_cover_source and scope == "full_source_vad" and isinstance(coverage_report, dict):
        report_metadata = coverage_report.get("metadata") if isinstance(coverage_report.get("metadata"), dict) else {}
        coverage = coverage_report.get("coverage") if isinstance(coverage_report.get("coverage"), dict) else {}
        try:
            vad_checked = float(coverage_report.get("vad_checked_seconds") or 0)
            report_duration = float(coverage_report.get("source_duration_seconds") or 0)
            requested_windows = int(coverage.get("requested_windows") or 0)
            completed_windows = int(coverage.get("completed_windows") or 0)
        except (TypeError, ValueError):
            vad_checked, report_duration = 0.0, 0.0
            requested_windows, completed_windows = 0, 0
        vad_report_proves_source = (
            coverage_report.get("status") == "complete" and
            str(coverage_report.get("search_scope") or "").lower() == "full_source_vad" and
            (not report_metadata or report_metadata == metadata) and
            abs(report_duration - duration) <= 0.01 and
            bool(coverage.get("complete")) and requested_windows > 0 and
            completed_windows == requested_windows and
            vad_checked >= duration - FULL_SOURCE_TAIL_TOLERANCE_SECONDS)
        if vad_report_proves_source:
            covered_start, covered_end = 0.0, duration
    if not active_ranges_cover_source and not vad_report_proves_source:
        return None
    stats = index.get("stats") if isinstance(index.get("stats"), dict) else {}
    if stats.get("hypothesis_count") not in (None, len(index["hypotheses"])):
        return None
    if stats.get("interval_count") not in (None, len(index["intervals"])):
        return None
    if stats.get("word_count") not in (None, len(index["words"])):
        return None
    return {"scope": scope, "source_duration_seconds": duration,
            "covered_start_seconds": covered_start, "covered_end_seconds": covered_end,
            "covered_seconds": round(covered_end - covered_start, 3),
            "completed_windows": completed_windows, "total_windows": total_windows,
            "coverage_proof": "full_source_vad_report" if vad_report_proves_source else "hypothesis_union"}


def load_full_source_index(root: Path, metadata: dict | None = None,
                           source_sha256: str = "", preferred_path: Path | None = None,
                           coverage_report: dict | None = None) -> tuple[Path, dict] | None:
    """Find a compatible complete source-wide index without using word count as proof."""
    root = Path(root)
    expected_hash = str(source_sha256 or (metadata or {}).get("source_sha256") or "")
    paths = []
    if preferred_path:
        preferred = Path(preferred_path)
        if preferred.is_file():
            paths.append(preferred)
    if root.is_dir():
        paths.extend(sorted(root.rglob(f"{INDEX_FILE_PREFIX}*.json"), key=lambda path: str(path).lower()))
    seen = set()
    valid = []
    for path in paths:
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        index = _read_index(path)
        if index is None:
            continue
        if full_source_index_proof(index, expected_metadata=metadata, source_sha256=expected_hash,
                                   coverage_report=coverage_report):
            try:
                modified_ns = path.stat().st_mtime_ns
            except OSError:
                modified_ns = 0
            valid.append((modified_ns, str(path).lower(), path, index))
    if not valid:
        return None
    _modified_ns, _path_key, path, index = max(valid, key=lambda row: (row[0], row[1]))
    return path, index


def load_compatible_index(root: Path, metadata: dict) -> tuple[Path, dict] | None:
    """Find an older algorithm index safe to migrate into a new cache key."""
    stable_keys = ("source_sha256", "audio_track_id", "language", "model", "word_normalisation_version")
    root = Path(root)
    for path in sorted(root.glob(f"{INDEX_FILE_PREFIX}*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        old_metadata = data.get("metadata") if isinstance(data, dict) else None
        if data.get("version") != INDEX_VERSION or not isinstance(old_metadata, dict):
            continue
        if all(old_metadata.get(key) == metadata.get(key) for key in stable_keys):
            return path, data
    return None


def _overlap(left: dict, right: dict) -> float:
    return min(float(left["e"]), float(right["e"])) - max(float(left["s"]), float(right["s"]))


def _temporal_match(left: dict, right: dict) -> bool:
    overlap = _overlap(left, right)
    left_duration = max(0.001, float(left["e"]) - float(left["s"]))
    right_duration = max(0.001, float(right["e"]) - float(right["s"]))
    # A tiny overlap is common at the boundary between two consecutive
    # words.  It is not enough evidence that the words are the same token.
    # Require a substantial overlap for dissimilar text, while allowing close
    # timestamps for spelling/word-form variants.
    if overlap >= 0.12 and overlap >= 0.35 * min(left_duration, right_duration):
        return True
    similarity = _text_similarity(left.get("w", ""), right.get("w", ""))
    if similarity >= 0.65 and overlap >= 0.02:
        return True
    return abs(float(left["s"]) - float(right["s"])) <= 0.06 and abs(float(left["e"]) - float(right["e"])) <= 0.10


def _text_similarity(left: str, right: str) -> float:
    a, b = normalised_text(left), normalised_text(right)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _align(reference: list[dict], candidate: list[dict]) -> list[tuple[int, int]]:
    """Align one window to another using order, source time and word text."""
    n, m = len(reference), len(candidate)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] - 0.70
        back[i][0] = (i - 1, 0, "skip_ref")
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] - 0.70
        back[0][j] = (0, j - 1, "skip_candidate")
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            choices = [(dp[i - 1][j] - 0.70, (i - 1, j, "skip_ref")),
                       (dp[i][j - 1] - 0.70, (i, j - 1, "skip_candidate"))]
            left, right = reference[i - 1], candidate[j - 1]
            if _temporal_match(left, right):
                similarity = _text_similarity(left["w"], right["w"])
                time_score = 0.65 if _overlap(left, right) >= 0.02 else 0.15
                # Same-time alternatives are intentionally alignable: the
                # caller records the conflict and chooses one hypothesis.
                score = 1.35 + (2.20 * similarity) + time_score
                if similarity < 0.35:
                    score -= 0.55
                choices.append((dp[i - 1][j - 1] + score, (i - 1, j - 1, "match")))
            dp[i][j], back[i][j] = max(choices, key=lambda item: item[0])
    pairs = []
    i, j = n, m
    while i or j:
        previous = back[i][j]
        if previous is None:
            break
        pi, pj, kind = previous
        if kind == "match":
            pairs.append((pi, pj))
        i, j = pi, pj
    return list(reversed(pairs))


def _hypothesis_quality(hypothesis: dict) -> tuple[float, int, str]:
    start = _number(hypothesis.get("source_start"))
    end = _number(hypothesis.get("source_end"), start)
    words = normalise_words(hypothesis.get("words"))
    return (round(max(0.0, end - start), 3), len(words), str(hypothesis.get("window_id") or ""))


def _candidate_word(row: dict, hypothesis_id: str) -> dict:
    item = {"w": row["w"], "s": row["s"], "e": row["e"], "hypothesis_id": hypothesis_id}
    if row.get("word_id"):
        item["word_id"] = str(row["word_id"])
    if row.get("confidence") is not None:
        item["confidence"] = row["confidence"]
    return item


def _choose_cluster(cluster: list[dict], reference_id: str) -> tuple[dict, list[str]]:
    counts = {}
    for row in cluster:
        key = normalised_text(row["w"])
        counts[key] = counts.get(key, 0) + 1
    # Prefer consensus, then the longest-context reference when tied.  This
    # is selection between hypotheses, never a text rewrite.
    reference_text = next((row["w"] for row in cluster if row["hypothesis_id"] == reference_id), "")
    reference_key = normalised_text(reference_text)
    chosen_key = max(counts, key=lambda key: (counts[key], key == reference_key))
    chosen = next(row for row in cluster if normalised_text(row["w"]) == chosen_key)
    alternatives = sorted({str(row["w"]) for row in cluster if normalised_text(row["w"]) != chosen_key})
    result = {key: value for key, value in chosen.items() if key != "hypothesis_id"}
    result["hypothesis_ids"] = sorted({str(row["hypothesis_id"]) for row in cluster})
    result["hypothesis_count"] = len(result["hypothesis_ids"])
    if alternatives:
        result["conflicting_alternatives"] = alternatives[:8]
    return result, alternatives


def reconcile_hypotheses(hypotheses: list[dict] | None) -> dict:
    """Return one source-time sequence for overlapping ASR hypotheses.

    Words are clustered by source-time overlap across *different* hypotheses.
    The previous implementation aligned every window to one global reference;
    with a long film that made the words outside that reference look like
    legitimate edge insertions.  The temporal sweep below keeps each window's
    sequence as evidence, then selects one member for every overlapping
    cluster.  A word is never removed merely because its text repeats:
    sequential words remain separate unless their source timestamps overlap
    as one hypothesis.
    """
    rows = []
    for original in hypotheses or []:
        if not isinstance(original, dict):
            continue
        words = normalise_words(original.get("words"))
        start = _number(original.get("source_start"), words[0]["s"] if words else 0.0)
        end = _number(original.get("source_end"), words[-1]["e"] if words else start)
        if end <= start:
            continue
        rows.append({**original, "source_start": round(start, 3), "source_end": round(end, 3),
                     "words": words, "window_id": str(original.get("window_id") or f"window-{len(rows) + 1:04d}")})
    if not rows:
        return {"words": [], "conflicts": [], "reference_hypothesis_id": "", "hypothesis_count": 0}
    rows.sort(key=lambda row: (row["source_start"], row["source_end"], row["window_id"]))
    reference_id = rows[0]["window_id"]
    current = [_candidate_word(word, reference_id) for word in rows[0]["words"]]
    current_start = rows[0]["source_start"]
    current_end = rows[0]["source_end"]
    conflicts = []

    def canonical_word(word: dict, hypothesis_ids: set[str], alternatives: list[str] | None = None) -> dict:
        result = {key: value for key, value in word.items() if key != "hypothesis_id"}
        result["hypothesis_ids"] = sorted(str(value) for value in hypothesis_ids)
        result["hypothesis_count"] = len(result["hypothesis_ids"])
        if alternatives:
            result["conflicting_alternatives"] = sorted(set(str(value) for value in alternatives))[:8]
        return result

    def near_word(word: dict, others: list[dict], tolerance: float = 0.25) -> bool:
        return any(float(other.get("e", 0.0)) >= float(word.get("s", 0.0)) - tolerance
                   and float(other.get("s", 0.0)) <= float(word.get("e", 0.0)) + tolerance
                   for other in others)

    def preferred_spelling(old_word: dict, new_word: dict) -> tuple[dict, list[str]]:
        old_text = normalised_text(old_word.get("w"))
        new_text = normalised_text(new_word.get("w"))
        if old_text == new_text:
            return new_word, []
        if old_text and new_text and (old_text.startswith(new_text) or new_text.startswith(old_text)):
            selected, alternative = ((old_word, new_word) if len(old_text) >= len(new_text)
                                     else (new_word, old_word))
            return selected, [alternative.get("w")]
        # A later overlapping window may begin or end with less context and
        # produce an isolated lexical variant. Keep the established source
        # spelling while retaining the later form as a conflict diagnostic.
        return old_word, [new_word.get("w")]

    # Merge windows in source order.  Each new window replaces only the
    # already-covered overlap with its own coherent word sequence and appends
    # its new suffix.  This prevents the old global-reference bug from
    # concatenating unmatched edge words from every window.
    for row_index, row in enumerate(rows[1:], 1):
        hypothesis_id = row["window_id"]
        start = row["source_start"]
        end = row["source_end"]
        prior_words = [word for previous in rows[:row_index] for word in previous.get("words") or []]
        future_words = [word for following in rows[row_index + 1:] for word in following.get("words") or []]
        long_context_boundary = end - start >= 10.0
        candidate = []
        for raw_word in row["words"]:
            # A decoder window often starts or ends inside an existing word.
            # If the adjacent overlapping window has evidence at that edge,
            # keep one source-bound copy instead of appending the fragment.
            leading_edge = float(raw_word.get("s", 0.0)) < start + 0.8
            trailing_edge = float(raw_word.get("s", 0.0)) >= end - 0.8
            if (long_context_boundary and
                    ((leading_edge and near_word(raw_word, prior_words))
                     or (trailing_edge and near_word(raw_word, future_words)))):
                continue
            candidate.append(_candidate_word(raw_word, hypothesis_id))
        if not candidate:
            continue
        if (start >= current_start and row["source_end"] <= current_end
                and (start > current_start or row["source_end"] < current_end)):
            # A shorter context cannot improve the already selected longer
            # sequence and must not remove its suffix.
            continue
        if start >= current_end - 0.01:
            current.extend(candidate)
            current_start = min(current_start, start)
            current_end = max(current_end, row["source_end"])
            continue

        current_overlap = [word for word in current if word["e"] > start - 0.02 and word["s"] < current_end + 0.02]
        candidate_overlap_with_index = [(index, word) for index, word in enumerate(candidate)
                                        if word["e"] > start - 0.02 and word["s"] < current_end + 0.02]
        candidate_overlap = [word for _, word in candidate_overlap_with_index]
        if not candidate_overlap:
            current.extend(word for word in candidate if word["s"] >= current_end - 0.02)
            current_start = min(current_start, start)
            current_end = max(current_end, row["source_end"])
            continue

        pairs = _align(current_overlap, candidate_overlap)
        support = {}
        for current_index, candidate_index in pairs:
            old_word = current_overlap[current_index]
            new_word = candidate_overlap[candidate_index]
            old_ids = set(old_word.get("hypothesis_ids") or ([old_word.get("hypothesis_id")] if old_word.get("hypothesis_id") else []))
            support[candidate_overlap_with_index[candidate_index][0]] = old_ids | {hypothesis_id}
            if normalised_text(old_word["w"]) != normalised_text(new_word["w"]):
                conflicts.append({"source_s": new_word["s"], "source_e": new_word["e"],
                                  "selected": new_word["w"], "alternatives": [old_word["w"]],
                                  "hypothesis_ids": sorted(old_ids | {hypothesis_id})})

        # Preserve current words that end before the new hypothesis actually
        # starts speaking in the overlap.  This matters when an utterance
        # crosses a window boundary and the next decoder starts with its last
        # word rather than with an exact copy of the boundary timestamp.
        replacement_start = candidate_overlap[0]["s"]
        prefix = [word for word in current if word["e"] <= replacement_start]
        if prefix:
            previous = prefix[-1]
            first_overlap = candidate_overlap[0]
            if (normalised_text(previous["w"]) == normalised_text(first_overlap["w"])
                    and abs(previous["e"] - first_overlap["s"]) <= 0.04):
                # The new window starts exactly at the end of the same word;
                # keep one occurrence while leaving genuine spaced repeats.
                prefix.pop()
        paired_current_indices = {current_index for current_index, _ in pairs}
        preserved_current = []
        for current_index, old_word in enumerate(current_overlap):
            if current_index in paired_current_indices:
                continue
            if float(old_word.get("e", 0.0)) <= replacement_start + 0.02:
                continue
            covered = any(float(candidate_word.get("s", 0.0)) <= float(old_word.get("s", 0.0)) + 0.02
                          and float(candidate_word.get("e", 0.0)) >= float(old_word.get("e", 0.0)) - 0.02
                          for candidate_word in candidate_overlap)
            if not covered:
                preserved_current.append(old_word)
        merged_candidate = []
        for candidate_index, word in enumerate(candidate):
            ids = support.get(candidate_index, {hypothesis_id})
            alternatives = []
            selected_word = word
            for current_index, paired_candidate_index in pairs:
                if candidate_overlap_with_index[paired_candidate_index][0] == candidate_index:
                    selected_word, alternatives = preferred_spelling(current_overlap[current_index], word)
                    break
            merged_candidate.append(canonical_word(
                selected_word, ids, alternatives if alternatives and any(
                    normalised_text(value) != normalised_text(selected_word["w"])
                    for value in alternatives) else None))
        preserved_current = [old_word for old_word in preserved_current
                             if not any(normalised_text(old_word.get("w")) == normalised_text(new_word.get("w"))
                                        and float(old_word.get("e", 0.0)) >= float(new_word.get("s", 0.0)) - 0.02
                                        and float(old_word.get("s", 0.0)) <= float(new_word.get("e", 0.0)) + 0.02
                                        for new_word in merged_candidate)]
        current = prefix + preserved_current + merged_candidate
        current_start = min(current_start, start)
        current_end = max(current_end, row["source_end"])

    current.sort(key=lambda row: (row["s"], row["e"], row.get("word_id", "")))
    # Resolve a generic ASR tokenisation disagreement such as "не" followed
    # by "неизученное" at the same source time.  Prefer the compound token
    # only when it explicitly contains the adjacent token; this is not text
    # correction and cannot invent a word.
    compacted = []
    for word in current:
        if compacted:
            previous = compacted[-1]
            previous_text = normalised_text(previous.get("w"))
            word_text = normalised_text(word.get("w"))
            if (previous_text and word_text and word_text.startswith(previous_text)
                    and word_text != previous_text
                    and float(word.get("s", 0.0)) <= float(previous.get("e", 0.0)) + 0.08):
                word["s"] = min(float(previous.get("s", 0.0)), float(word.get("s", 0.0)))
                word["e"] = max(float(previous.get("e", 0.0)), float(word.get("e", 0.0)))
                word["hypothesis_ids"] = sorted(set(previous.get("hypothesis_ids") or []) |
                                                   set(word.get("hypothesis_ids") or []))
                word["hypothesis_count"] = len(word["hypothesis_ids"])
                word.setdefault("conflicting_alternatives", []).append(previous.get("w"))
                compacted[-1] = word
                continue
            alternatives = [str(value) for value in (word.get("conflicting_alternatives") or [])]
            compound = next((value for value in alternatives
                              if normalised_text(value).startswith(previous_text)
                              and normalised_text(value) != previous_text), "")
            if (compound and float(word.get("s", 0.0)) <= float(previous.get("e", 0.0)) + 0.08):
                word["w"] = compound
                word["s"] = min(float(previous.get("s", 0.0)), float(word.get("s", 0.0)))
                word["e"] = max(float(previous.get("e", 0.0)), float(word.get("e", 0.0)))
                word["hypothesis_ids"] = sorted(set(previous.get("hypothesis_ids") or []) |
                                                   set(word.get("hypothesis_ids") or []))
                word["hypothesis_count"] = len(word["hypothesis_ids"])
                compacted[-1] = word
                continue
        compacted.append(word)
    current = compacted
    for index, row in enumerate(current, 1):
        row["word_id"] = str(row.get("word_id") or f"canonical:{reference_id}:{index:04d}")
        row.pop("hypothesis_id", None)
    return {"words": current, "conflicts": conflicts, "reference_hypothesis_id": reference_id,
            "hypothesis_count": len(rows), "matched_hypothesis_ids": sorted(row["window_id"] for row in rows)}


def _components(hypotheses: list[dict], gap: float = 0.05) -> list[list[dict]]:
    rows = sorted(hypotheses or [], key=lambda row: (_number(row.get("source_start")), _number(row.get("source_end"))))
    components, current, right = [], [], -float("inf")
    for row in rows:
        start = _number(row.get("source_start"))
        end = _number(row.get("source_end"), start)
        if current and start > right + gap:
            components.append(current)
            current = []
        current.append(row)
        right = max(right, end)
    if current:
        components.append(current)
    return components


def reconcile_intervals(hypotheses: list[dict] | None) -> dict:
    intervals, words = [], []
    for component in _components(hypotheses or []):
        result = reconcile_hypotheses(component)
        start = min(_number(row.get("source_start")) for row in component)
        end = max(_number(row.get("source_end"), start) for row in component)
        has_words = bool(result["words"])
        explicit_no_speech = all(str(row.get("status") or "") == "verified_no_speech" for row in component)
        status = "speech_detected" if has_words else "verified_no_speech" if explicit_no_speech else "unverified"
        if result["conflicts"] and has_words:
            status = "conflicting_asr_hypotheses"
        interval = {"source_start": round(start, 3), "source_end": round(end, 3), "status": status,
                    "hypothesis_ids": [str(row.get("window_id") or "") for row in component],
                    "word_count": len(result["words"]), "conflict_count": len(result["conflicts"]),
                    "conflicts": result["conflicts"]}
        intervals.append(interval)
        words.extend(result["words"])
    words.sort(key=lambda row: (row["s"], row["e"]))
    return {"intervals": intervals, "words": words,
            "conflict_count": sum(row["conflict_count"] for row in intervals),
            "hypothesis_count": len(hypotheses or [])}


def build_index(metadata: dict, source_name: str, source_duration: float, hypotheses: list[dict] | None,
                status: str = "complete") -> dict:
    reconciled = reconcile_intervals(hypotheses or [])
    hypothesis_statuses = [str(row.get("status") or "unverified") for row in hypotheses or []
                           if isinstance(row, dict)]
    return {"version": INDEX_VERSION, "metadata": metadata,
            "source": {"name": str(source_name or ""), "duration": round(_number(source_duration), 3)},
            "timestamp_space": "source",
            "timeline_mapping": "not_present",
            "status": status,
            "hypotheses": hypotheses or [],
            "intervals": reconciled["intervals"],
            "words": reconciled["words"],
            "stats": {"hypothesis_count": reconciled["hypothesis_count"],
                      "interval_count": len(reconciled["intervals"]),
                      "word_count": len(reconciled["words"]),
                      "conflict_count": reconciled["conflict_count"],
                      "speech_interval_count": sum(row["status"] in {"speech_detected", "conflicting_asr_hypotheses"}
                                                    for row in reconciled["intervals"]),
                      "verified_no_speech_interval_count": sum(row["status"] == "verified_no_speech"
                                                               for row in reconciled["intervals"]),
                      "unverified_interval_count": sum(row["status"] == "unverified"
                                                       for row in reconciled["intervals"]),
                      "speech_hypothesis_count": sum(status == "speech_detected" for status in hypothesis_statuses),
                      "verified_no_speech_hypothesis_count": sum(status == "verified_no_speech"
                                                                  for status in hypothesis_statuses),
                      "unverified_hypothesis_count": sum(status == "unverified" for status in hypothesis_statuses)}}


def merge_hypotheses(index: dict | None, new_hypotheses: list[dict], source_name: str = "",
                     source_duration: float = 0.0) -> dict:
    existing = list((index or {}).get("hypotheses") or [])
    by_id = {str(row.get("window_id")): row for row in existing if isinstance(row, dict) and row.get("window_id")}
    for row in new_hypotheses or []:
        if isinstance(row, dict) and row.get("window_id"):
            by_id[str(row["window_id"])] = row
    metadata = dict((index or {}).get("metadata") or {})
    return build_index(metadata, source_name or (index or {}).get("source", {}).get("name", ""),
                       source_duration or (index or {}).get("source", {}).get("duration", 0),
                       list(by_id.values()), status="complete")


def atomic_write(path: Path, data: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def source_sha256(path: Path, chunk_size: int = 1024 * 1024, cancel=None, progress=None) -> str:
    digest = hashlib.sha256()
    total = max(1, Path(path).stat().st_size)
    done = 0
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            if cancel and cancel():
                raise InterruptedError("source hash cancelled")
            digest.update(chunk)
            done += len(chunk)
            if progress:
                progress(done / total)
    return digest.hexdigest()


def source_intervals(intervals: list[dict] | None, duration: float, padding: float = 0.0) -> list[tuple[float, float]]:
    """Merge requested source ranges while retaining continuous audio context."""
    limit = max(0.0, _number(duration))
    rows = []
    for row in intervals or []:
        if isinstance(row, dict):
            start = _number(row.get("start", row.get("source_start")))
            end = _number(row.get("end", row.get("source_end")), start)
        else:
            try:
                start, end = float(row[0]), float(row[1])
            except (TypeError, ValueError, IndexError):
                continue
        if end > start:
            rows.append((max(0.0, start - padding), min(limit, end + padding) if limit else end + padding))
    if not rows:
        rows = [(0.0, limit)]
    rows.sort()
    merged = []
    for start, end in rows:
        if merged and start <= merged[-1][1] + 0.01:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return [(round(start, 3), round(end, 3)) for start, end in merged if end - start >= 0.02]


def full_source_search_ranges(duration: float, vad_result: dict | None = None,
                              words: list[dict] | None = None) -> tuple[list[tuple[float, float]], str]:
    """Plan speech search independently of the AI candidate pool.

    Only completed source-wide VAD may narrow ASR windows. Keep positive
    existing ASR evidence even when VAD misses it. An absent, partial, empty
    or malformed VAD result is not proof of silence.
    """
    limit = max(0.0, _number(duration))
    if limit <= 0:
        return [], "empty_source"
    vad = vad_result if isinstance(vad_result, dict) else {}
    # A selected audio stream can end a small amount before the container's
    # video duration (for example, a short video-only tail). Treat that
    # bounded tail as an explicit unknown/full-audio range instead of
    # discarding an otherwise complete source-wide VAD pass.
    vad_tail_tolerance = 2.5
    vad_end = _number(vad.get("source_end"), -1.0)
    vad_checked = _number(vad.get("checked_seconds"), -1.0)
    complete = (vad.get("status") == "complete"
                and abs(_number(vad.get("source_start"), -1.0)) <= 0.001
                and vad_end >= limit - vad_tail_tolerance
                and vad_checked >= limit - vad_tail_tolerance)
    if not complete:
        return [(0.0, limit)], "full_audio"
    positive = []
    for row in vad.get("segments") or []:
        if not isinstance(row, dict):
            continue
        start = _number(row.get("start"), -1.0)
        end = min(limit, _number(row.get("end"), -1.0))
        if 0 <= start < end:
            positive.append({"start": start, "end": end})
    if not positive:
        return [(0.0, limit)], "full_audio"
    positive.extend({"start": word["s"], "end": word["e"]}
                    for word in normalise_words(words) if word["s"] < limit)
    if vad_end < limit:
        positive.append({"start": max(0.0, vad_end), "end": limit})
    return source_intervals(positive, limit, padding=0.35), "full_source_vad"


def search_coverage(ranges: list[tuple[float, float]], index: dict, duration: float) -> dict:
    """Count unique seconds of requested and completed ASR, not overlap sums."""
    planned = {(round(float(start), 3), round(float(end), 3)) for start, end in ranges}
    by_id = {str(row.get("window_id")): row for row in index.get("hypotheses") or []
             if isinstance(row, dict)}
    completed = []
    for start, end in sorted(planned):
        row = by_id.get(f"asr:{start:.3f}:{end:.3f}")
        if (row is not None and _number(row.get("source_start"), -1.0) == start
                and _number(row.get("source_end"), -1.0) == end):
            completed.append((start, end))

    def seconds(rows):
        if not rows:
            return 0.0
        return round(sum(right - left for left, right in source_intervals(rows, duration)), 3)

    return {"requested_windows": len(planned), "completed_windows": len(completed),
            "requested_seconds": seconds(planned), "completed_seconds": seconds(completed),
            "complete": len(completed) == len(planned)}


def window_ranges(intervals: list[dict] | None, duration: float, window_seconds: float = 24.0,
                  stride_seconds: float = 16.0, padding: float = 0.0) -> list[tuple[float, float]]:
    """Create overlapping continuous ASR windows, never montage-shot windows."""
    window = max(1.0, float(window_seconds))
    stride = max(0.25, min(window, float(stride_seconds)))
    ranges = []
    for region_start, region_end in source_intervals(intervals, duration, padding=padding):
        start = region_start
        while start < region_end - 0.001:
            end = min(region_end, start + window)
            ranges.append((round(start, 3), round(end, 3)))
            if end >= region_end - 0.001:
                break
            start = min(region_end - window, start + stride) if region_end - start > window else region_end
    return ranges


def build_from_audio(metadata: dict, source_name: str, source_duration: float, intervals: list[dict] | None,
                     decode_audio, recognise, language: str, existing_index: dict | None = None,
                     window_seconds: float = 24.0, stride_seconds: float = 16.0, padding: float = 0.0,
                     cancel=None, progress=None, output_path: Path | None = None) -> dict:
    """Build or resume a canonical index using caller-supplied local ASR.

    The checkpoint is written after every window.  Cancellation leaves a
    valid ``status=cancelled`` index with the hypotheses already completed;
    rerunning with the same provenance skips those windows.
    """
    ranges = window_ranges(intervals, source_duration, window_seconds, stride_seconds, padding)
    existing = list((existing_index or {}).get("hypotheses") or [])
    known = {str(row.get("window_id")): row for row in existing if isinstance(row, dict) and row.get("window_id")}
    failures = list((existing_index or {}).get("build", {}).get("failures") or [])
    completed = 0

    def checkpoint(state: str):
        index = build_index(metadata, source_name, source_duration, list(known.values()), status=state)
        index["build"] = {"status": state, "completed_windows": completed, "total_windows": len(ranges),
                           "failures": failures}
        if output_path:
            atomic_write(output_path, index)
        return index

    if not ranges:
        return checkpoint("complete")
    for index, (start, end) in enumerate(ranges, 1):
        window_id = f"asr:{start:.3f}:{end:.3f}"
        if window_id in known:
            failures = [row for row in failures if str(row.get("window_id")) != window_id]
            completed += 1
            if progress:
                progress(completed, len(ranges), start, end, "cached")
            continue
        if cancel and cancel():
            return checkpoint("cancelled")
        try:
            local = normalise_words(recognise(decode_audio(start, end), language))
            shifted = [{**row, "s": round(start + row["s"], 3), "e": round(min(end, start + row["e"]), 3),
                        "word_id": f"{window_id}:{word_index:04d}"}
                       for word_index, row in enumerate(local, 1)
                       if start + row["e"] > start and start + row["s"] < end]
            known[window_id] = {"window_id": window_id, "source_start": start, "source_end": end,
                                "words": shifted, "status": "speech_detected" if shifted else "unverified"}
            failures = [row for row in failures if str(row.get("window_id")) != window_id]
            state = "speech_detected" if shifted else "unverified"
        except Exception as exc:  # noqa: BLE001 - preserve a resumable diagnostic
            failures.append({"window_id": window_id, "source_start": start, "source_end": end,
                             "error": str(exc)[:240]})
            state = "unverified"
        completed += 1
        result = checkpoint("in_progress")
        if progress:
            progress(completed, len(ranges), start, end, state)
        if cancel and cancel():
            result["status"] = "cancelled"
            result["build"]["status"] = "cancelled"
            if output_path:
                atomic_write(output_path, result)
            return result
    return checkpoint("complete")
