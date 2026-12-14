"""Bounded editorial retrieval helpers; no semantic or render approval."""
from __future__ import annotations

from itertools import product


def prioritize_concepts(concepts):
    """Spend roughly two targeted slots per exploratory slot when available."""
    targeted, probes = [], []
    for row in concepts:
        bucket = (targeted if (row.get("retrieval_origin") == "lexical_retrieval"
                  and row.get("retrieval_terms")) or (row.get("retrieval_origin") in {"hybrid_semantic_retrieval", "narrative_chain_v3"}
                  and row.get("semantic_retrieval_score", 0) > 0) else probes)
        bucket.append(row)
    ordered = []
    while targeted or probes:
        ordered.extend(targeted[:2])
        del targeted[:2]
        if probes:
            ordered.append(probes.pop(0))
    return ordered


def _duration(row):
    return row["end"] - row["start"]


def _overlaps(a, b):
    return a["start"] < b["end"] and b["start"] < a["end"]


def _distance(a, b):
    return max(0., a["start"] - b["end"], b["start"] - a["end"])


def choose_detail_moments(by_event, concept, *, max_moments, fits, terms_for, semantic_for=None):
    """Keep a nonoverlapping distinct-event witness before optional alternatives.

    This is retrieval, not a proof of story coherence. The witness measures
    only known source-time capacity. Whole rows are passed to fits unchanged.
    No unrelated padding is added. A short packet remains useful as a seed.
    """
    seed_events = list(dict.fromkeys(concept.get("event_ids") or []))
    if not 2 <= len(seed_events) <= min(3, max_moments):
        return [], []

    def alternatives(event_id):
        rows = sorted(by_event.get(event_id, []), key=lambda r: (-_duration(r), r["id"]))
        # Include compact alternatives, not only the longest transcript rows.
        return list({r["id"]: r for r in rows[:4] + rows[-2:]}.values())

    pairs = []
    for combination in product(*(alternatives(event) for event in seed_events)):
        total = sum(map(_duration, combination))
        pair = sorted(combination, key=lambda r: (r["start"], r["id"]))
        if total > 60. or any(_overlaps(a,b) for a,b in zip(pair,pair[1:])):
            continue
        if len(seed_events) == 3 and (total < 30. or
                [row["event_id"] for row in pair] != seed_events or not any(
                _distance(a,b) > 3. for a,b in zip(pair,pair[1:]))):
            continue
        pairs.append((pair, total))
    pairs.sort(key=lambda item: (item[1] < 30.,
                                not any(_distance(a, b) > 3.0 for a, b in zip(item[0], item[0][1:])),
                                abs(item[1] - 30.) if item[1] >= 30. else -item[1],
                                tuple(r["id"] for r in item[0])))
    witness = next((pair for pair, _ in pairs if fits([r["id"] for r in pair])), None)
    if witness is None:
        return [], []
    witness = list(witness)
    # Search contextual neighbours, including close source context with
    # different words. These are hypotheses which still require model links.
    seed_terms = set(concept.get("retrieval_terms") or [])
    for row in witness:
        seed_terms.update(terms_for(row))
    candidates = []
    for event_id in sorted(by_event):
        if event_id in seed_events:
            continue
        for row in alternatives(event_id):
            shared = len(seed_terms.intersection(terms_for(row)))
            distance = min(_distance(row, seed) for seed in witness)
            semantic = max((semantic_for(seed["event_id"], event_id) for seed in witness),
                           default=0.) if semantic_for else 0.
            if shared or distance <= 12. or semantic >= .48:
                candidates.append((-max(float(shared), semantic * 3.), distance, -_duration(row), row["id"], row))
    candidates.sort(key=lambda item: item[:4])
    # At most 48 ranked neighbours are examined for additional context.
    candidates = candidates[:48]
    while len(witness) < max_moments and sum(map(_duration, witness)) < 30.:
        used = {r["event_id"] for r in witness}
        total = sum(map(_duration, witness))
        choice = None
        for *_, row in candidates:
            if (row["event_id"] in used or any(_overlaps(row, r) for r in witness)
                    or total + _duration(row) > 60.):
                continue
            if fits([r["id"] for r in witness] + [row["id"]]):
                choice = row
                break
        if choice is None:
            break
        witness.append(choice)
    # Give the reviewer more editorial choices after protecting the witness.
    # Alternatives never contribute to the witness capacity diagnostic.
    ids = [r["id"] for r in sorted(witness, key=lambda r: (r["start"], r["id"]))]
    for *_, row in candidates:
        if len(ids) >= max_moments:
            break
        if row["event_id"] in {r["event_id"] for r in witness} or row["id"] in ids:
            continue
        if fits(ids + [row["id"]]):
            ids.append(row["id"])
            break
    for event_id in dict.fromkeys(r["event_id"] for r in witness):
        if len(ids) >= max_moments:
            break
        for row in alternatives(event_id):
            if row["id"] not in ids and fits(ids + [row["id"]]):
                ids.append(row["id"])
                break
    return ids, [r["id"] for r in sorted(witness, key=lambda r: (r["start"], r["id"]))]


def selected_ranges(report):
    """None means legacy contiguous selection; an empty tuple is invalid Story First."""
    if report.get("story_first") is not True:
        return None
    import math
    ranges = []
    for row in report.get("selected_source_intervals") or []:
        try:
            a, b = float(row["start"]), float(row["end"])
        except (KeyError, TypeError, ValueError, OverflowError):
            return ()
        if not math.isfinite(a) or not math.isfinite(b) or not 0 <= a < b:
            return ()
        ranges.append((a, b))
    ranges.sort()
    if any(b > c for (_, b), (c, _) in zip(ranges, ranges[1:])):
        return ()
    return tuple(ranges)


def source_duration_for_report(report):
    """Never interpret the envelope of a disjoint story as usable duration."""
    ranges = selected_ranges(report)
    if ranges is None:
        return float(report.get("source_span_seconds") or 0.)
    return sum(b - a for a, b in ranges)


def restrict_gaps(gaps, ranges):
    """Clip optional VAD gaps to reviewed moments before performing analysis."""
    if ranges is None:
        return list(gaps)
    return [(max(left, a), min(right, b)) for left, right in gaps for a, b in ranges
            if max(left, a) < min(right, b)]
