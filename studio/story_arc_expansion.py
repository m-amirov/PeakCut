"""Bounded retrieval of fresh context for unconfirmed Story First seeds."""
from collections import defaultdict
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
