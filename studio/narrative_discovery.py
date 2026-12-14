"""Bounded editorial hypothesis retrieval, not semantic approval."""
from collections import defaultdict
import hashlib
import json

VERSION = "narrative-discovery-v3"
MAX_EDGES_PER_EVENT = 6

LENSES = (
    ("comedy_reaction", {"humor", "surprise"}, "Look for a setup, comic reversal and reaction."),
    ("revelation", {"deception", "revelation"}, "Look for a concealment, clue and revelation."),
    ("character_emotion", {"conflict", "resolution", "loss"}, "Look for a character choice and emotional consequence."),
    ("action_consequence", {"escape", "pursuit", "rescue", "theft", "recovery"}, "Look for a goal, escalation and outcome."),
    ("setup_payoff", {"promise", "consequence"}, "Look for a setup and meaningful payoff."),
)


def lens_for(rows):
    tags = set().union(*(set((row.get("semantic") or {}).get("cue_tags") or []) for row in rows))
    ranked = [(len(tags & cues), -i, name, prompt) for i, (name, cues, prompt) in enumerate(LENSES)]
    count, _, name, prompt = max(ranked)
    return (name, prompt) if count else ("dramatic_context", "Look for a compelling setup, development and outcome.")


def build_chains(index, pairs, *, limit=24):
    """Enumerate chronological three-event paths over bounded supported edges.

    Temporal probes and generic lexical overlap alone cannot create a chain.
    A semantic edge is only a retrieval hint. Exact review still has to prove
    both adjacent links; no inferred causality or synthetic source intervals.
    """
    if limit <= 0:
        return []
    rows = {r["event_id"]: r for r in index.get("rows", []) if r.get("moment_ids")}
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for pair in pairs:
        ids = pair.get("event_ids") or []
        if len(ids) != 2 or any(e not in rows for e in ids):
            continue
        a, b = ids
        score = float(pair.get("semantic_retrieval_score") or 0)
        if score < .48 or rows[a]["source_start"] >= rows[b]["source_start"]:
            continue
        incoming[b].append((score, a, pair))
        outgoing[a].append((score, b, pair))
    result = []
    for middle in sorted(set(incoming) & set(outgoing)):
        before = sorted(incoming[middle], key=lambda x: (-x[0], x[1]))[:MAX_EDGES_PER_EVENT]
        after = sorted(outgoing[middle], key=lambda x: (-x[0], x[1]))[:MAX_EDGES_PER_EVENT]
        for s1, a, p1 in before:
            for s2, c, p2 in after:
                ids = [a, middle, c]
                if len(set(ids)) != 3:
                    continue
                events = [rows[e] for e in ids]
                # Event envelopes can overlap, but the eventual exact witness
                # is checked by the packet builder. Require a real source gap
                # somewhere and enough available duration for a full story.
                if not any(y["source_start"] - x["source_end"] > 3 for x,y in zip(events,events[1:])):
                    continue
                capacity = sum(float(e.get("duration_max") or 0) for e in events)
                if capacity < 30:
                    continue
                lens, instruction = lens_for(events)
                score = min(s1,s2)*75 + (s1+s2)*10 + min(5., capacity/12)
                key = hashlib.sha256(json.dumps([index.get("index_digest"), ids, VERSION],
                                               separators=(",",":")).encode()).hexdigest()[:24]
                result.append({"concept_id":"narrative-"+key, "event_ids":ids,
                    "seed_moment_ids":[e["moment_ids"][0] for e in events],
                    "retrieval_terms":sorted(set(p1.get("retrieval_terms",[])) | set(p2.get("retrieval_terms",[])))[:8],
                    "retrieval_score":round(score,4), "semantic_retrieval_score":round(min(s1,s2),5),
                    "retrieval_origin":"narrative_chain_v3", "semantic_status":"UNCONFIRMED",
                    "narrative_lens":lens, "hypothesis":instruction+" Verify each link; reject unrelated context.",
                    "source_distance_seconds":round(events[-1]["source_start"]-events[0]["source_start"],6),
                    "candidate_arc_types":p1.get("candidate_arc_types",[])})
    result.sort(key=lambda r:(-r["retrieval_score"],r["concept_id"]))
    # Diversify by lens and event coverage rather than repeat one protagonist.
    selected, covered, lenses = [], set(), set()
    while result and len(selected)<limit:
        chosen = min(result,key=lambda r:(
            r["narrative_lens"] in lenses,
            -len(set(r["event_ids"])-covered),
            -r["retrieval_score"],r["concept_id"]))
        result.remove(chosen)
        selected.append(chosen)
        covered.update(chosen["event_ids"])
        lenses.add(chosen["narrative_lens"])
    return selected
