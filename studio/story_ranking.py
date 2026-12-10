"""Rank complete source-bound stories using validated event-level AI evidence.

This is an aggregation of existing scores, not a new model judgement of a
whole story. Missing recommendations are unknown, not zero-interest votes.
"""
from __future__ import annotations

import math

from . import viral_scene_intelligence, whole_story_intelligence

VERSION = "story-ranking-v3"


def _ids(values) -> set[str]:
    return {str(value) for value in (values or []) if value}


def _score(row):
    value = row.get("score") if isinstance(row, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and 0 <= value <= 100 else None


def rank_arcs(arcs, scores, *, director_event_ids=None, whole_story_review=None):
    """Return ranked copies before diversity filtering; preserve local ties."""
    director_ids = _ids(director_event_ids)
    scores = scores if isinstance(scores, dict) else {}
    rows = []
    for ordinal, (events, report) in enumerate(arcs or []):
        ids = _ids(report.get("event_ids"))
        observed = [_score(scores.get(value)) for value in sorted(ids)]
        observed = [value for value in observed if value is not None]
        count = len(observed)
        mean = round(sum(observed) / count, 4) if count else None
        coverage = round(count / len(ids), 6) if ids else 0.0
        fully_scored = bool(ids) and count == len(ids)
        exact_scope = bool(ids and director_ids and ids == director_ids)
        delta = viral_scene_intelligence.ranking_delta(report.get("viral_scene_intelligence"), scale=8.0)
        editorial = max(0.0, min(100.0, mean + delta)) if mean is not None else None
        whole = whole_story_intelligence.matching_score(report, whole_story_review)
        rank_score = whole["score"] if whole is not None else editorial
        enriched = {**report,
                    "story_ranking_version": VERSION,
                    "ai_conversation_score": mean,
                    "viral_editorial_adjustment": round(delta, 4),
                    "ai_editorial_rank_score": round(rank_score, 4) if rank_score is not None else None,
                    "ai_whole_story_estimate": whole,
                    "ai_scored_event_count": count,
                    "ai_story_event_count": len(ids),
                    "ai_score_coverage": coverage,
                    "ai_story_score_origin": ("whole_story_ai_estimate" if whole is not None else
                                              "event_score_aggregation" if count else "NOT_RETURNED"),
                    "ai_director_sequence_match_count": len(ids & director_ids),
                    "ai_director_scope_exact_match": exact_scope}
        # Prefer an exact validated Director scope, then actual evidence.
        # A fully scored arc must not lose to a high-mean partial arc merely
        # because the latter has an optimistic observed subset.
        # Whole-window evidence is independently validated. A known weak
        # whole-story estimate may still rank below a stronger legacy score;
        # unknown coverage remains a fallback, not an automatic rejection.
        key = (not exact_scope, not (whole is not None or bool(count)),
               not (whole is not None or fully_scored),
               -(rank_score if rank_score is not None else 0.0), -coverage, ordinal)
        rows.append((key, events, enriched))
    rows.sort(key=lambda row: row[0])
    return [(events, report) for _, events, report in rows]


def overlaps_consumed(start, end, exclusions) -> bool:
    """Use canonical story bounds, never the outer event reserve."""
    try:
        start, end = float(start), float(end)
    except (TypeError, ValueError, OverflowError):
        return False
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        return False
    for row in exclusions or []:
        if isinstance(row, dict):
            left, right = row.get("start"), row.get("end")
        else:
            try:
                left, right = row
            except (TypeError, ValueError):
                continue
        try:
            left, right = float(left), float(right)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(left) and math.isfinite(right) and right > left and end > left and start < right:
            return True
    return False


def batch_ordinal(options: dict) -> int:
    """Do not apply a second offset to an already filtered candidate pool."""
    ordinal = max(0, int(options.get("batch_index") or 0))
    for row in options.get("batch_excluded_source_intervals") or []:
        if not isinstance(row, dict):
            continue
        try:
            left, right = float(row.get("start")), float(row.get("end"))
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(left) and math.isfinite(right) and right > left:
            return 0
    return ordinal
