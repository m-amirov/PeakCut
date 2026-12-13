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

VERSION = "story-arc-intelligence-v2"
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
    a = next((_number(row.get(key)) for key in ("start", "source_in", "source_start")
              if _number(row.get(key)) is not None), None)
    b = next((_number(row.get(key)) for key in ("end", "source_out", "source_end")
              if _number(row.get(key)) is not None), None)
    return (a, b) if a is not None and b is not None and 0 <= a < b else None


def _overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


# Source gaps up to the existing semantic block merge tolerance are not
# evidence of a separate editorial cut. This is a minimum structural check,
# not a substitute for semantic review or proof of a distinct film scene.
MONTAGE_MIN_SOURCE_GAP = 3.0
MONTAGE_DOMINANT_RUN_RATIO = 0.85


def _distinct_values(rows, keys):
    values = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        for key in keys:
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                values.add(value.strip())
                break
    return values


def _coherence_status(rows):
    values = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        value = row.get("cross_scene_coherence")
        if isinstance(value, bool):
            values.append("PASS" if value else "FAIL")
        elif isinstance(value, str) and value.strip():
            values.append(value.strip().upper())
    if not values:
        return "NOT_MEASURED"
    return "PASS" if all(value in {"PASS", "CONFIRMED", "MEASURED"} for value in values) else "BLOCKED"


def montage_source_metrics(rows):
    """Measure source discontinuities independently of shot/event labels.

    Merge overlap and short omissions before calculating contiguous runs.
    This detects scene extracts, not narrative coherence.
    """
    if not isinstance(rows, list):
        return {"status": "NOT_MEASURED", "has_editorial_source_cut": False,
                "invalid_interval_count": 1}
    intervals = [_interval(row) for row in rows]
    if not intervals or any(value is None for value in intervals):
        return {"status": "NOT_MEASURED", "has_editorial_source_cut": False,
                "source_interval_count": len([value for value in intervals if value is not None]),
                "invalid_interval_count": sum(value is None for value in intervals)}
    ordered_rows = [row for _interval_value, row in sorted(zip(intervals, rows), key=lambda item: item[0])]
    intervals.sort()
    runs = [list(intervals[0])]
    gaps = []
    for start, end in intervals[1:]:
        gap = start - runs[-1][1]
        if gap > MONTAGE_MIN_SOURCE_GAP:
            gaps.append(gap)
            runs.append([start, end])
        else:
            runs[-1][1] = max(runs[-1][1], end)
    durations = [end - start for start, end in runs]
    selected_duration = sum(durations)
    source_span = runs[-1][1] - runs[0][0]
    dominant_ratio = max(durations) / selected_duration
    meaningful_cuts = len(gaps)
    scene_ids = _distinct_values(ordered_rows, ("source_scene_id", "scene_id"))
    event_ids = _distinct_values(ordered_rows, ("semantic_event_id", "event_id", "_semantic_event_id"))
    shot_ids = _distinct_values(ordered_rows, ("source_shot_id", "source_id", "shot_id"))
    beat_values = _distinct_values(ordered_rows, ("narrative_role", "visual_role", "phase", "beat"))
    payoff_values = {value.lower() for value in beat_values}
    payoff_presence = ("PASS" if payoff_values.intersection({"payoff", "resolution", "ending", "climax"})
                       else "NOT_MEASURED")
    coherence = _coherence_status(ordered_rows)
    score_components = [
        (min(1.0, meaningful_cuts / 2.0), 0.35),
        (max(0.0, 1.0 - dominant_ratio), 0.45),
    ]
    if event_ids:
        score_components.append((min(1.0, max(0, len(event_ids) - 1) / 2.0), 0.20))
    score_weight = sum(weight for _value, weight in score_components)
    structural_score = (0.0 if len(runs) == 1 else
                        round(100.0 * sum(value * weight for value, weight in score_components) / score_weight, 2))
    if len(runs) == 1:
        classification = "CONTIGUOUS_SOURCE_EXTRACT"
    elif dominant_ratio >= MONTAGE_DOMINANT_RUN_RATIO:
        classification = "DOMINANT_CONTIGUOUS_EXTRACT"
    else:
        classification = "MULTI_RUN_MONTAGE"
    return {
        "status": "MEASURED", "has_editorial_source_cut": bool(gaps),
        "source_interval_count": len(intervals), "source_run_count": len(runs),
        "source_time_span_seconds": round(source_span, 6),
        "source_span_seconds": round(source_span, 6),
        "selected_source_duration_seconds": round(selected_duration, 6),
        "largest_source_gap_seconds": round(max(gaps, default=0.0), 6),
        "meaningful_editorial_cut_count": meaningful_cuts,
        "largest_contiguous_source_run_ratio": round(dominant_ratio, 6),
        "single_scene_dominance": round(dominant_ratio, 6),
        "unique_source_scenes": len(scene_ids) if scene_ids else None,
        "source_scene_identity_status": "MEASURED" if scene_ids else "NOT_MEASURED",
        "unique_source_shots": len(shot_ids) if shot_ids else None,
        "unique_semantic_events": len(event_ids) if event_ids else 0,
        "narrative_beats_covered": len(beat_values),
        "narrative_beat_values": sorted(beat_values),
        "cross_scene_coherence": coherence,
        "payoff_presence": payoff_presence,
        "montage_classification": classification,
        "structural_montage_score": structural_score,
        "score_scope": "source_interval_structure_only_not_artistic_acceptance",
        "gap_threshold_seconds": MONTAGE_MIN_SOURCE_GAP,
        "gap_threshold_policy": "gaps_at_or_below_threshold_merge; only larger gaps count as editorial cuts",
    }


def has_editorial_source_cut(rows):
    """Reject contiguous source extracts even when split into many event IDs."""
    return montage_source_metrics(rows)["has_editorial_source_cut"]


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
                        len({by_id[k]["event_id"] for k in state[0]}) >= 2 and
                        has_editorial_source_cut([by_id[k] for k in state[0]])):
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


def _hierarchical_link_graph(catalog, review, excluded_intervals):
    """Validate links once for seed discovery and targeted expansion."""
    original = {k: v for k, v in catalog.items() if k != "catalog_digest"}
    digest = _digest(original)
    if (catalog.get("version") != VERSION or catalog.get("catalog_digest") != digest or
            not isinstance(review, dict) or review.get("source_sha256") != catalog.get("source_sha256") or
            review.get("catalog_digest") != digest or not isinstance(review.get("links"), list)):
        return None
    exclusions = [_interval(row) for row in excluded_intervals]
    if any(row is None for row in exclusions):
        raise ValueError("invalid_exclusion")
    by_id = {row["id"]: row for row in catalog.get("moments") or []}
    allowed = {key for key, row in by_id.items()
               if not any(_overlaps(_interval(row), excluded) for excluded in exclusions)}
    outgoing, incoming, evidence = defaultdict(list), defaultdict(list), {}
    raw = [row for row in review["links"] if isinstance(row, dict)]
    rejected = len(review["links"]) - len(raw)
    keys = Counter((row.get("from"), row.get("to")) for row in raw
                   if _identifier(row.get("from")) and _identifier(row.get("to")))
    accepted = 0
    for row in raw:
        left, right = row.get("from"), row.get("to")
        score, relation = _number(row.get("score")), row.get("relation")
        valid = (_identifier(left) and _identifier(right) and keys[left, right] == 1 and
                 left in by_id and right in by_id and
                 left in allowed and right in allowed and left != right and
                 isinstance(relation, str) and relation in RELATIONS and score is not None and
                 0 <= score <= 100 and isinstance(row.get("from_evidence"), str) and
                 isinstance(row.get("to_evidence"), str) and
                 row["from_evidence"] in by_id[left].get("evidence_ids", []) and
                 row["to_evidence"] in by_id[right].get("evidence_ids", []) and
                 by_id[left]["event_id"] != by_id[right]["event_id"] and
                 by_id[left]["end"] <= by_id[right]["start"])
        if not valid:
            rejected += 1
            continue
        edge = {"from": left, "to": right, "relation": relation, "score": score,
                "from_evidence": row["from_evidence"], "to_evidence": row["to_evidence"]}
        outgoing[left].append((right, score, relation))
        incoming[right].append((left, score, relation))
        evidence[left, right] = edge
        accepted += 1
    for rows in outgoing.values():
        rows.sort(key=lambda item: (-item[1], item[0], item[2]))
    for rows in incoming.values():
        rows.sort(key=lambda item: (-item[1], item[0], item[2]))
    return {"digest": digest, "by_id": by_id, "allowed": allowed,
            "outgoing": outgoing, "incoming": incoming, "evidence": evidence,
            "rejected": rejected, "accepted": accepted,
            "coverage": review.get("discovery_coverage") or {}}


def plan_hierarchical_arcs(catalog, review, *, excluded_intervals=(), minimum=30.,
                           maximum=60., limit=5, beam_width=96, max_expansions=20000,
                           max_moments=12, disjoint=True, preferred_sequences=()):
    """Discover short seeds, then expand only through validated semantic links.

    A short link is retained as a seed and never promoted by duration padding,
    event envelopes or inherited scores.  Every added moment must be an exact
    catalog row reached by its own validated link edge; source gaps remain
    omitted and natural duration is the sum of selected intervals.
    """
    lower, upper = _number(minimum), _number(maximum)
    if lower is None or upper is None or not 30 <= lower <= upper <= 60:
        raise ValueError("invalid_duration_bounds")
    if any(type(n) is not int or n < 1 for n in (limit, beam_width, max_expansions, max_moments)):
        raise ValueError("invalid_search_limits")
    result = {"version": VERSION, "source_sha256": catalog.get("source_sha256"),
              "catalog_digest": catalog.get("catalog_digest"), "arcs": [],
              "seed_candidates": [], "short_seed_count": 0, "expansion_attempts": [],
              "expansions": 0, "limit_reached": False, "beam_pruned": False, "render_verified": False,
              "diagnostics": {"valid_links": 0, "rejected_links": 0,
                              "short_seed_count": 0, "expanded_candidate_count": 0,
                              "duration_variant_count": 0}}
    graph = _hierarchical_link_graph(catalog, review, excluded_intervals)
    if graph is None:
        return {**result, "status": "NO_BOUND_REVIEW",
                "failure_reason": "insufficient_discovery_coverage"}
    result["diagnostics"].update(valid_links=graph["accepted"], rejected_links=graph["rejected"])
    if not graph["accepted"]:
        coverage = graph["coverage"]
        reason = ("insufficient_discovery_coverage" if coverage and
                  coverage.get("covered_moment_count", 0) < coverage.get("total_moment_count", 0)
                  else "no_semantic_links")
        return {**result, "status": "NO_SEMANTIC_LINKS", "failure_reason": reason}
    by_id = graph["by_id"]

    def duration(ids):
        return sum(by_id[mid]["end"] - by_id[mid]["start"] for mid in ids)

    def rank(state):
        ids, total, scores, _relations = state
        return (-sum(scores) / len(scores) if scores else 0., -min(scores) if scores else 0.,
                -total, ids)

    def row_for(state, *, seed_duration=None, candidate_stage="complete_arc"):
        ids, total, scores, relations = state
        intervals = [dict(by_id[mid]) for mid in ids]
        relation_counts = Counter(relations)
        dominant = sorted(relation_counts, key=lambda value: (-relation_counts[value], value))[0]
        seed_duration = total if seed_duration is None else seed_duration
        return {"arc_id": "arc-" + _digest([graph["digest"], ids])[:24],
                "moment_ids": list(ids),
                "event_ids": list(dict.fromkeys(by_id[mid]["event_id"] for mid in ids)),
                "selected_source_intervals": intervals,
                "natural_duration_seconds": round(total, 6),
                "source_span_seconds": round(intervals[-1]["end"] - intervals[0]["start"], 6),
                "relations": list(relations),
                "arc_type": RELATION_TO_ARC_TYPE.get(dominant, "action_arc"),
                "link_evidence": [dict(graph["evidence"][a, b]) for a, b in zip(ids, ids[1:])],
                "expansion_evidence": ([dict(graph["evidence"][a, b]) for a, b in zip(ids, ids[1:])]
                                       if candidate_stage == "expanded_arc" else []),
                "editorial_link_score": round(sum(scores) / len(scores), 4),
                "score_origin": "editorial_link_estimate",
                "candidate_stage": candidate_stage,
                "seed_duration_seconds": round(seed_duration, 6),
                "status": "CANDIDATE_ONLY"}

    frontier = [((mid,), duration((mid,)), (), ()) for mid in sorted(graph["allowed"])
                if graph["outgoing"].get(mid)]
    all_states, complete = [], []
    # Keep every validated direct relation as a seed, even when it is below
    # the render minimum.  Subsequent levels are beam bounded.
    for _depth in range(max_moments - 1):
        following = []
        for state in frontier:
            ids, total, scores, relations = state
            for nxt, score, relation in graph["outgoing"].get(ids[-1], []):
                if nxt in ids or graph["by_id"][nxt]["event_id"] in {by_id[mid]["event_id"] for mid in ids}:
                    continue
                if result["expansions"] >= max_expansions:
                    result["limit_reached"] = True
                    break
                result["expansions"] += 1
                new_ids = ids + (nxt,)
                new_total = total + duration((nxt,))
                if new_total > upper + 1e-9:
                    continue
                new_state = (new_ids, new_total, scores + (score,), relations + (relation,))
                all_states.append(new_state)
                following.append(new_state)
                if (new_total >= lower - 1e-9 and len({by_id[mid]["event_id"] for mid in new_ids}) >= 2
                        and has_editorial_source_cut([by_id[mid] for mid in new_ids])):
                    seed_duration = duration(new_ids[:2])
                    stage = "expanded_arc" if seed_duration < lower else "complete_arc"
                    complete.append(row_for(new_state, seed_duration=seed_duration,
                                            candidate_stage=stage))
            if result["limit_reached"]:
                break
        if result["limit_reached"] or not following:
            break
        following.sort(key=rank)
        result["beam_pruned"] |= len(following) > beam_width
        frontier = following[:beam_width]
    # Direct edges are the short seed set.  Include longer partial states only
    # when they provide a distinct expansion route.
    seed_states = []
    for left, edges in graph["outgoing"].items():
        for right, score, relation in edges:
            state = ((left, right), duration((left, right)), (score,), (relation,))
            if state[1] <= upper + 1e-9:
                seed_states.append(state)
    seed_states.sort(key=rank)
    for state in seed_states:
        row = row_for(state, candidate_stage="short_seed" if state[1] < lower else "complete_arc")
        if state[1] < lower:
            row["status"] = "SHORT_SEED"
            row["missing_narrative_functions"] = ["context", "development", "payoff"]
            result["seed_candidates"].append(row)
        elif (has_editorial_source_cut(row["selected_source_intervals"]) and
              not any(candidate["moment_ids"] == row["moment_ids"] for candidate in complete)):
            complete.append(row)
    result["short_seed_count"] = len(result["seed_candidates"])
    result["diagnostics"]["short_seed_count"] = len(result["seed_candidates"])
    result["diagnostics"]["expanded_candidate_count"] = sum(
        row.get("candidate_stage") == "expanded_arc" for row in complete)
    result["diagnostics"]["duration_variant_count"] = len(complete)

    for seed in result["seed_candidates"]:
        ids = tuple(seed["moment_ids"])
        variants = [row for row in complete if
                    any(tuple(row["moment_ids"][i:i+2]) == ids for i in range(len(row["moment_ids"])-1))]
        reasons = []
        if variants:
            reasons.append("supported_expansion_found")
        else:
            for state in all_states:
                if len(state[0]) > len(ids) and any(
                        state[0][i:i+2] == ids for i in range(len(state[0])-1)):
                    reasons.append("insufficient_narrative_duration")
            if not reasons:
                reasons.append("no_supported_expansion")
        result["expansion_attempts"].append({
            "seed_arc_id": seed["arc_id"], "seed_moment_ids": list(ids),
            "seed_duration_seconds": seed["natural_duration_seconds"],
            "missing_narrative_functions": seed["missing_narrative_functions"],
            "duration_variants": [row["natural_duration_seconds"] for row in variants],
            "status": "PASS" if variants else "REJECTED",
            "reason": reasons[0], "source_bound": True,
            "score_inherited": False,
        })
    consumed = [_interval(row) for row in excluded_intervals]
    if any(row is None for row in consumed):
        raise ValueError("invalid_exclusion")
    selected = []
    preferred = {tuple(seq) for seq in preferred_sequences
                 if isinstance(seq, (list, tuple)) and all(_identifier(mid) for mid in seq)}
    # A model-reviewed sequence is still required to be a complete validated
    # path. Preserve it for actual whole-arc review before the shortlist cap.
    for row in sorted(complete, key=lambda value: (tuple(value["moment_ids"]) not in preferred,
                                                    -float(value.get("editorial_link_score") or 0),
                                                    -float(value.get("natural_duration_seconds") or 0),
                                                    value["arc_id"])):
        spans = [_interval(moment) for moment in row["selected_source_intervals"]]
        if any(_overlaps(left, right) for left in spans for right in consumed):
            continue
        selected.append(row)
        if disjoint:
            consumed.extend(spans)
        if len(selected) >= limit:
            break
    result["arcs"] = selected
    if selected:
        result["status"] = "CANDIDATES_AVAILABLE"
        return result
    if result["limit_reached"] or result["beam_pruned"]:
        result["status"] = "SEARCH_LIMIT_REACHED" if result["limit_reached"] else "NO_CANDIDATE_IN_BEAM"
        result["failure_reason"] = "search_limit_reached" if result["limit_reached"] else "beam_pruned"
    elif result["short_seed_count"]:
        reasons = {row["reason"] for row in result["expansion_attempts"]}
        result["status"] = "NO_SUPPORTED_EXPANSION" if "no_supported_expansion" in reasons else "INSUFFICIENT_NARRATIVE_DURATION"
        result["failure_reason"] = ("no_supported_expansion" if result["status"] == "NO_SUPPORTED_EXPANSION"
                                     else "insufficient_narrative_duration")
    else:
        result["status"] = "NO_CANDIDATE"
        result["failure_reason"] = "insufficient_narrative_duration"
    return result
