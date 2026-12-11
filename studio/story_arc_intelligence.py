"""Experimental chronological multi-moment planner; no AI or render side effects.

Input moments must come from the existing approved-source interval catalog.
Link scores are editorial estimates, not evidence that a cut is safe.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict

VERSION = "story-arc-intelligence-v1"
RELATIONS = frozenset({"setup_payoff", "cause_effect", "callback", "contrast",
                       "character_development", "escalation", "revelation", "reaction"})
ARC_TYPES = frozenset({"character_arc", "comedy_arc", "emotional_arc", "contrast_arc",
                       "callback_arc", "aura_arc", "mystery_arc", "relationship_arc",
                       "action_arc"})
RELATION_TO_ARC_TYPE = {
    "character_development": "character_arc",
    "setup_payoff": "comedy_arc",
    "reaction": "emotional_arc",
    "contrast": "contrast_arc",
    "callback": "callback_arc",
    "revelation": "mystery_arc",
    "cause_effect": "action_arc",
    "escalation": "action_arc",
}


def _number(value):
    return (float(value) if type(value) in (int, float) and
            abs(value) <= 1e12 and math.isfinite(value) else None)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _interval(row):
    if not isinstance(row, dict):
        return None
    a, b = _number(row.get("start")), _number(row.get("end"))
    return (a, b) if a is not None and b is not None and 0 <= a < b else None


def _overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def _identifier(value):
    return isinstance(value, str) and bool(value.strip())


def build_catalog(moments, *, source_sha256, source_duration):
    """Freeze approved intervals and their source evidence; reject ambiguous IDs."""
    duration = _number(source_duration)
    if not isinstance(source_sha256, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", source_sha256):
        raise ValueError("invalid_source_sha256")
    if duration is None or duration <= 0:
        raise ValueError("invalid_source_duration")
    rows = [r for r in moments if isinstance(r, dict) and _identifier(r.get("id"))]
    counts = Counter(r["id"] for r in rows)
    admitted = []
    for r in rows:
        interval = _interval(r)
        evidence = r.get("evidence_ids")
        if (counts[r["id"]] != 1 or not interval or interval[1] > duration or
                not _identifier(r.get("event_id")) or not isinstance(evidence, list) or
                not evidence or not all(_identifier(v) for v in evidence)):
            continue
        admitted.append({"id": r["id"], "event_id": r["event_id"],
                         "start": interval[0], "end": interval[1],
                         "evidence_ids": sorted(set(evidence))})
    admitted.sort(key=lambda r: (r["start"], r["end"], r["id"]))
    catalog = {"version": VERSION, "source_sha256": source_sha256.lower(),
               "source_duration": duration, "moments": admitted}
    return {**catalog, "catalog_digest": _digest(catalog)}


def plan_arcs(catalog, review, *, excluded_intervals=(), minimum=30., maximum=60.,
              limit=5, beam_width=64, max_expansions=20000, max_moments=8,
              disjoint=True):
    """Select disjoint chronological paths. Time is summed, not envelope length.

    Reviews must reference this exact catalog, with source evidence on both
    ends of every link. A missing review yields no arcs, not invented links.
    Limits bound enumeration; partial results survive exhaustion.
    """
    lower, upper = _number(minimum), _number(maximum)
    if lower is None or upper is None or not 30 <= lower <= upper <= 60:
        raise ValueError("invalid_duration_bounds")
    if any(type(n) is not int or n < 1 for n in (limit, beam_width, max_expansions, max_moments)):
        raise ValueError("invalid_search_limits")
    original = {k: v for k, v in catalog.items() if k != "catalog_digest"}
    digest = _digest(original)
    if catalog.get("version") != VERSION or catalog.get("catalog_digest") != digest:
        raise ValueError("invalid_catalog")
    result = {"version": VERSION, "source_sha256": catalog["source_sha256"],
              "catalog_digest": digest, "arcs": [], "expansions": 0,
              "limit_reached": False, "beam_pruned": False, "rejected_links": 0,
              "render_verified": False}
    if (not isinstance(review, dict) or review.get("source_sha256") != catalog["source_sha256"] or
            review.get("catalog_digest") != digest or not isinstance(review.get("links"), list)):
        return {**result, "status": "NO_BOUND_REVIEW"}
    exclusions = [_interval(r) for r in excluded_intervals]
    if any(v is None for v in exclusions):
        raise ValueError("invalid_exclusion")
    by_id = {r["id"]: r for r in catalog["moments"]}
    allowed = {k for k, r in by_id.items() if not any(_overlaps(_interval(r), e) for e in exclusions)}
    outgoing = defaultdict(list)
    link_evidence = {}
    raw_links = [r for r in review["links"] if isinstance(r, dict)]
    result["rejected_links"] = len(review["links"]) - len(raw_links)
    keys = Counter((r.get("from"), r.get("to")) for r in raw_links
                   if _identifier(r.get("from")) and _identifier(r.get("to")))
    for r in raw_links:
        a, b = r.get("from"), r.get("to")
        score, relation = _number(r.get("score")), r.get("relation")
        if (not _identifier(a) or not _identifier(b) or a not in by_id or b not in by_id or
                keys[a, b] != 1 or not isinstance(relation, str) or relation not in RELATIONS or
                score is None or not 0 <= score <= 100 or
                not isinstance(r.get("from_evidence"), str) or not isinstance(r.get("to_evidence"), str) or
                r["from_evidence"] not in by_id[a]["evidence_ids"] or
                r["to_evidence"] not in by_id[b]["evidence_ids"] or
                by_id[a]["end"] > by_id[b]["start"]):
            result["rejected_links"] += 1
            continue
        if a in allowed and b in allowed:
            outgoing[a].append((b, score, relation))
            link_evidence[a, b] = {"from": a, "to": b, "relation": relation, "score": score,
                                   "from_evidence": r["from_evidence"], "to_evidence": r["to_evidence"]}
    for links in outgoing.values():
        links.sort(key=lambda x: (-x[1], x[0], x[2]))
    def duration(mid):
        return by_id[mid]["end"] - by_id[mid]["start"]
    def rank(state):
        ids, _, scores, _ = state
        return (-sum(scores) / len(scores) if scores else 0., -min(scores) if scores else 0., ids)
    frontier = [((k,), duration(k), (), ()) for k in sorted(allowed)
                if outgoing[k] and duration(k) <= upper]
    candidates = []
    # Keep every seed eligible for a first edge; prune subsequent frontiers.
    for _ in range(max_moments - 1):
        following = []
        for ids, total, scores, relations in frontier:
            for nxt, score, relation in outgoing[ids[-1]]:
                if result["expansions"] >= max_expansions:
                    result["limit_reached"] = True
                    break
                result["expansions"] += 1
                new_total = total + duration(nxt)
                if new_total > upper + 1e-9:
                    continue
                state = (ids + (nxt,), new_total, scores + (score,), relations + (relation,))
                if (new_total >= lower - 1e-9 and
                        len({by_id[k]["event_id"] for k in state[0]}) >= 2):
                    candidates.append(state)
                following.append(state)
            if result["limit_reached"]:
                break
        if result["limit_reached"] or not following:
            break
        following.sort(key=rank)
        result["beam_pruned"] |= len(following) > beam_width
        frontier = following[:beam_width]
    # Whole-arc review may need overlapping alternatives before final diversity selection.
    consumed = list(exclusions)
    for ids, total, scores, relations in sorted(candidates, key=rank):
        intervals = [_interval(by_id[k]) for k in ids]
        if any(_overlaps(i, e) for i in intervals for e in consumed):
            continue
        relation_counts = Counter(relations)
        dominant_relation = sorted(relation_counts, key=lambda value: (-relation_counts[value], value))[0]
        result["arcs"].append({"arc_id": "arc-" + _digest([digest, ids])[:24],
                               "moment_ids": list(ids), "event_ids": list(dict.fromkeys(by_id[k]["event_id"] for k in ids)),
                               "selected_source_intervals": [dict(by_id[k]) for k in ids],
                               "natural_duration_seconds": round(total, 6),
                               "source_span_seconds": intervals[-1][1] - intervals[0][0],
                               "relations": list(relations),
                               "arc_type": RELATION_TO_ARC_TYPE.get(dominant_relation, "action_arc"),
                               "link_evidence": [dict(link_evidence[a, b]) for a, b in zip(ids, ids[1:])],
                               "editorial_link_score": round(sum(scores) / len(scores), 4),
                               "score_origin": "editorial_link_estimate", "status": "CANDIDATE_ONLY"})
        if disjoint:
            consumed.extend(intervals)
        if len(result["arcs"]) >= limit:
            break
    return {**result, "status": ("CANDIDATES_AVAILABLE" if result["arcs"] else
                                 "SEARCH_LIMIT_REACHED" if result["limit_reached"] else
                                 "NO_CANDIDATE_IN_BEAM" if result["beam_pruned"] else "NO_CANDIDATE")}
