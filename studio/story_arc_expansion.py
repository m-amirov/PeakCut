"""Bounded retrieval of fresh context for unconfirmed Story First seeds."""
from collections import defaultdict
from itertools import combinations, product
import hashlib
import json
import re


def terms(text):
    return set(re.findall(r"[^\W\d_]{4,}", str(text).casefold()))


def duration(rows):
    return sum(row["end"] - row["start"] for row in rows)


def seed_paths(rows, hypotheses, *, max_seeds=4, max_moments=6, max_states=512):
    """Use only canonical endpoint identities, never model relation or score."""
    by_id = {r["id"]: r for r in rows}
    outgoing = defaultdict(set)
    for edge in hypotheses:
        a, b = by_id.get(edge.get("from")), by_id.get(edge.get("to"))
        if a and b and a["event_id"] != b["event_id"] and a["end"] <= b["start"]:
            outgoing[a["id"]].add(b["id"])
    paths, seen = [], set()
    queue = [(key,) for key in sorted(outgoing)]
    while queue and len(seen) < max_states:
        path = queue.pop(0)
        if path in seen:
            continue
        seen.add(path)
        chain = [by_id[mid] for mid in path]
        if len(path) >= 2 and duration(chain) < 30:
            paths.append(path)
        if len(path) >= max_moments or duration(chain) >= 30:
            continue
        used = {row["event_id"] for row in chain}
        queue.extend(path + (nxt,) for nxt in sorted(outgoing.get(path[-1], ()))
                     if by_id[nxt]["event_id"] not in used)
    paths.sort(key=lambda p: (-duration([by_id[mid] for mid in p]), -len(p), p))
    selected = []
    for path in paths:
        if not any(set(path) <= set(other) for other in selected):
            selected.append(path)
        if len(selected) >= max_seeds:
            break
    return selected


def expand_seed(rows, seed_ids, seen_ids, *, fits, max_moments=8, min_gap=30.):
    """Return one new, distinct-event witness with distant relevant context.

    Lexical overlap is only a retrieval signal. The complete chain must be
    reviewed afresh by the model. Never manufacture a semantic edge.
    """
    by_id = {row["id"]: row for row in rows}
    if not seed_ids or len(seed_ids) >= max_moments or any(mid not in by_id for mid in seed_ids):
        return []
    chosen = sorted((by_id[mid] for mid in seed_ids), key=lambda r: (r["start"], r["id"]))
    if not fits([r["id"] for r in chosen]):
        return []
    if len({r["event_id"] for r in chosen}) != len(chosen) or any(
            a["end"] > b["start"] for a, b in zip(chosen, chosen[1:])):
        return []
    seed_left, seed_right = chosen[0]["start"], chosen[-1]["end"]

    def text_terms(row):
        return terms(" ".join([*(str(u.get("text") or "") for u in row.get("units") or []),
                               str((row.get("visual") or {}).get("description") or "")]))

    seed_terms = set().union(*(text_terms(r) for r in chosen))
    if not seed_terms:
        return []
    ranked = []
    for row in rows:
        if row["id"] in seen_ids or row["id"] in seed_ids:
            continue
        shared = len(seed_terms & text_terms(row))
        gap = max(0., row["start"] - seed_right, seed_left - row["end"])
        if shared and gap >= min_gap:
            ranked.append((-shared, -min(row["end"] - row["start"], 30.), row["id"], row))
    ranked.sort(key=lambda x: x[:3])
    for *_, row in ranked[:64]:
        if len(chosen) >= max_moments:
            break
        if row["event_id"] in {r["event_id"] for r in chosen} or any(
                row["start"] < r["end"] and r["start"] < row["end"] for r in chosen):
            continue
        trial = sorted(chosen + [row], key=lambda r: (r["start"], r["id"]))
        if duration(trial) <= 60. and fits([r["id"] for r in trial]):
            chosen = trial
        if duration(chosen) >= 30.:
            return [r["id"] for r in chosen] if len(chosen) > len(seed_ids) else []
    return []


def _scene_ids(row):
    evidence = row.get("source_intervals") or []
    return {str(value.get("source_id")) for value in evidence
            if isinstance(value, dict) and value.get("source_id")}


def _complete_unit_count(row):
    return sum(unit.get("complete") is True for unit in row.get("units") or []
               if isinstance(unit, dict))


def _non_overlapping(rows):
    ordered = sorted(rows, key=lambda value: (value["start"], value["end"], value["id"]))
    return all(left["end"] <= right["start"] for left, right in zip(ordered, ordered[1:]))


def contextual_boundary_alternatives(rows, seed_ids, *, fits, seen_ids=(), protected_ids=(),
                                     max_variants=8, max_moments=8, minimum=30., maximum=60.,
                                     preferred_minimum=32., preferred_maximum=45., local_window=45.,
                                     max_states=12000, semantic_for=None):
    """Find source-bound contextual variants for an already reviewed short seed.

    This is deliberately different from :func:`expand_seed`: alternatives may
    share a source event or scene with an anchor, and nearby complete dialogue
    is eligible without a 30-second gap.  Added rows are retrieval witnesses
    only; callers must obtain fresh semantic links for the final variant.
    """
    by_id = {row.get("id"): row for row in rows
             if isinstance(row, dict) and row.get("id") and
             row.get("units") and all(isinstance(unit, dict) and unit.get("complete") is True
                                       for unit in row.get("units")) and
             isinstance(row.get("start"), (int, float)) and
             isinstance(row.get("end"), (int, float))}
    if (not seed_ids or any(mid not in by_id for mid in seed_ids) or
            len(seed_ids) > max_moments or type(max_states) is not int or max_states < 1):
        return []
    seeds = [by_id[mid] for mid in seed_ids]
    if (not _non_overlapping(seeds) or
            len({row.get("event_id") for row in seeds}) != len(seeds)):
        return []
    forbidden = set(seen_ids) | set(protected_ids)
    seed_events = {row.get("event_id") for row in seeds}

    alternatives = []
    for seed in seeds:
        options = [seed]
        for row in rows:
            if (row.get("id") == seed.get("id") or row.get("event_id") != seed.get("event_id") or
                    row.get("id") in forbidden or row.get("id") not in by_id):
                continue
            # Keep every original canonical utterance with its exact text and
            # timing; a longer unrelated window of the same event is not an
            # expansion. New semantic approval is still required.
            seed_units = {u["id"]: u for u in seed["units"] if u.get("id")}
            row_units = {u["id"]: u for u in row["units"] if u.get("id")}
            if (not seed_units or row["start"] > seed["start"] or row["end"] < seed["end"]
                    or any(row_units.get(uid) != unit for uid, unit in seed_units.items())):
                continue
            options.append(row)
        options.sort(key=lambda row: (row["id"] != seed["id"],
                                     -(row["end"] - row["start"]), row["id"]))
        alternatives.append(options[:4])

    def local_to(anchor, row):
        if row.get("event_id") in seed_events or row.get("id") in forbidden:
            return False
        if row["end"] <= anchor["start"]:
            gap = anchor["start"] - row["end"]
        elif row["start"] >= anchor["end"]:
            gap = row["start"] - anchor["end"]
        else:
            return False
        return bool(_scene_ids(anchor) & _scene_ids(row)) or gap <= float(local_window)

    candidates, semantic_candidates = [], []
    for row in rows:
        if (row.get("id") not in by_id or row.get("id") in forbidden or
                row.get("id") in seed_ids or row.get("event_id") in seed_events):
            continue
        if any(local_to(anchor, row) for anchor in seeds):
            candidates.append(row)
        elif semantic_for and _non_overlapping([*seeds, row]):
            relevance = max(semantic_for(anchor["event_id"], row["event_id"]) for anchor in seeds)
            if relevance >= .48:
                semantic_candidates.append((relevance, row))
    candidates.sort(key=lambda row: (
        min(abs(row["end"] - anchor["start"]) if row["end"] <= anchor["start"] else
            abs(row["start"] - anchor["end"]) if row["start"] >= anchor["end"] else 1e9
            for anchor in seeds),
        -(row["end"] - row["start"]), row["id"]))
    semantic_candidates.sort(key=lambda item: (-item[0], -(item[1]["end"] - item[1]["start"]), item[1]["id"]))
    semantic_ids = {row["id"] for _, row in semantic_candidates[:8]}
    # Reserve bounded space for distant meaning-based alternatives; do not
    # let a long list of nearby dialogue exclude every remote hypothesis.
    if semantic_ids:
        candidates = candidates[:24] + [row for _, row in semantic_candidates[:8]]

    variants = []
    seen_variants = set()
    states = 0
    # Visit zero-context replacements before more intrusive additions.
    # Bound combination enumeration as well as payload size.
    anchor_combinations = []
    from itertools import islice
    for chosen_anchors in islice(product(*alternatives), 256):
        if (len({row.get("event_id") for row in chosen_anchors}) != len(chosen_anchors) or
                not _non_overlapping(chosen_anchors)):
            continue
        anchor_ids = {row["id"] for row in chosen_anchors}
        available = [row for row in candidates if row["id"] not in anchor_ids and
                     row.get("event_id") not in {a.get("event_id") for a in chosen_anchors}]
        anchor_combinations.append((chosen_anchors, available[:32]))
    for context_count in range(0, min(3, max(0, max_moments - len(seeds))) + 1):
        for chosen_anchors, available in anchor_combinations:
            for context_rows in combinations(available, context_count):
                if states >= max_states:
                    break
                states += 1
                selected = list(chosen_anchors) + list(context_rows)
                if (len({row.get("event_id") for row in selected}) != len(selected) or
                        not _non_overlapping(selected)):
                    continue
                total = duration(selected)
                if not minimum - 1e-6 <= total <= maximum + 1e-6:
                    continue
                ids = tuple(row["id"] for row in sorted(selected, key=lambda value: (value["start"], value["id"])))
                if ids == tuple(seed_ids) or ids in seen_variants or not fits(list(ids)):
                    continue
                seen_variants.add(ids)
                variants.append({
                    "variant_id": "context-" + _digest(ids)[:16],
                    "moment_ids": list(ids),
                    "seed_moment_ids": list(seed_ids),
                    "anchor_moment_ids": list(seed_ids),
                    "anchor_selected_ids": [row["id"] for row in chosen_anchors],
                    "new_moment_ids": [mid for mid in ids if mid not in seed_ids],
                    "context_moment_ids": [row["id"] for row in context_rows],
                    **({"semantic_context_moment_ids": [row["id"] for row in context_rows
                                                        if row["id"] in semantic_ids]}
                       if semantic_ids else {}),
                    "natural_duration_seconds": round(total, 6),
                    "preferred_duration": preferred_minimum - 1e-6 <= total <= preferred_maximum + 1e-6,
                    "semantic_status": "UNCONFIRMED",
                })
            if states >= max_states:
                break
        if states >= max_states:
            break
    seed_duration = duration(seeds)
    # Prefer the least intrusive sufficient extension. Duration preference
    # is only a tie-breaker, not a fixed 38-second target.
    variants.sort(key=lambda row: (len(row["context_moment_ids"]),
                                  row["natural_duration_seconds"] - seed_duration,
                                  not row["preferred_duration"], row["variant_id"]))
    selected = variants[:max_variants]
    if max_variants > 1 and semantic_ids and not any(
            row.get("semantic_context_moment_ids") for row in selected):
        remote = next((row for row in variants if row.get("semantic_context_moment_ids")), None)
        if remote:
            selected = selected[:max_variants-1] + [remote]
    return selected


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()
