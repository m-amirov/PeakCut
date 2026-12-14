"""Source-bound semantic retrieval hints. Never approves a story or a cut."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import threading
from collections import OrderedDict, defaultdict
from pathlib import Path

VERSION = "semantic-movie-understanding-v1"
MAX_UNITS = 12
MAX_NEIGHBORS = 8
MIN_SIMILARITY = .48
_CACHE = OrderedDict()
_LOCK = threading.RLock()
_MODEL = None

# Small bilingual cue vocabulary; these are retrieval hints, not inferred facts.
_CUES = {
    "promise": r"\b(?:promise\w*|swear\w*|обещ\w*|клян\w*)\b",
    "consequence": r"\b(?:consequence\w*|punish\w*|regret\w*|последств\w*|наказ\w*|пожалел\w*)\b",
    "deception": r"\b(?:lie|lies|lying|fake\w*|pretend\w*|обман\w*|врань\w*|притвор\w*|лж\w*)\b",
    "revelation": r"\b(?:truth|reveal\w*|discover\w*|правд\w*|разоблач\w*|раскры\w*)\b",
    "escape": r"\b(?:escape\w*|flee\w*|runaway|сбеж\w*|побег\w*|убег\w*)\b",
    "pursuit": r"\b(?:chase\w*|pursu\w*|hunt\w*|погон\w*|преслед\w*)\b",
    "theft": r"\b(?:steal\w*|stole|stolen|rob\w*|краж\w*|укра\w*|ограб\w*)\b",
    "recovery": r"\b(?:recover\w*|retrieve\w*|return\w*|возвращ\w*|вернул\w*|вернуть)\b",
    "conflict": r"\b(?:fight\w*|argu\w*|threat\w*|конфликт\w*|угроз\w*|ссор\w*|драк\w*)\b",
    "resolution": r"\b(?:forgiv\w*|apolog\w*|reconcil\w*|простил\w*|извин\w*|примир\w*)\b",
    "humor": r"\b(?:joke\w*|laugh\w*|funny|comedy|comic\w*|шут\w*|смеш\w*|комед\w*|смех\w*)\b",
    "surprise": r"\b(?:surpris\w*|shock\w*|unexpected|неожидан\w*|удив\w*|шок\w*)\b",
    "loss": r"\b(?:grief|mourn\w*|lost|loss|утрат\w*|потер\w*|горю\w*)\b",
    "rescue": r"\b(?:rescu\w*|save\w*|спас\w*|выруч\w*)\b",
}
_PATTERNS = {key: re.compile(value, re.IGNORECASE) for key, value in _CUES.items()}
_RELATIONS = (
    ("promise", "consequence", "setup_payoff"),
    ("deception", "revelation", "revelation"),
    ("escape", "pursuit", "cause_effect"),
    ("theft", "recovery", "setup_payoff"),
    ("conflict", "resolution", "character_development"),
    ("humor", "surprise", "reaction"),
    ("loss", "rescue", "contrast"),
)
_TOPICS = {"deception", "escape", "pursuit", "theft", "conflict", "rescue"}


def _clean(value, limit=320):
    return " ".join(str(value or "").split())[:limit]


def _spread(rows, cap):
    if len(rows) <= cap:
        return rows
    return [rows[round(i * (len(rows) - 1) / (cap - 1))] for i in range(cap)]


def event_documents(graph, rows):
    """Deduplicate overlapping moment alternatives; keep source IDs and exact evidence.

    Text excerpts are used only for local retrieval. Never replace canonical dialogue.
    Context fields are existing analysis estimates, not verified character identity.
    """
    by_event = defaultdict(list)
    evidence = graph.get("evidence") or {}
    for moment in graph.get("catalog", {}).get("moments") or []:
        by_event[str(moment["event_id"])].append(moment)
    profiles, documents = {}, {}
    for row in rows:
        event_id = str(row["event_id"])
        units, contexts, visuals, characters = {}, set(), set(), set()
        verified = set()
        for moment in by_event[event_id]:
            detail = evidence.get(moment["id"]) or {}
            for unit in detail.get("units") or []:
                if unit.get("complete") is True and unit.get("id") and unit.get("text"):
                    units[str(unit["id"])] = unit
            context = detail.get("event_context") or {}
            characters.update(_clean(v, 80).casefold() for v in context.get("characters") or [] if v)
            for key in ("reaction", "scene_type", "theme"):
                if context.get(key):
                    contexts.add(_clean(context[key]))
            visual = detail.get("visual") or {}
            frames = visual.get("verified_frame_ids") or []
            if frames and visual.get("description"):
                visuals.add(_clean(visual["description"]))
                verified.update(str(v) for v in frames)
        ordered = sorted(units.values(), key=lambda u: (float(u["start"]), str(u["id"])))
        all_parts = [_clean(u["text"], 1000) for u in ordered] + sorted(contexts | visuals)
        tags = sorted(key for key, pattern in _PATTERNS.items() if any(pattern.search(p) for p in all_parts))
        chunks = [_clean(u["text"]) for u in _spread(ordered, MAX_UNITS)]
        chunks += _spread(sorted(contexts | visuals), 4)
        chunks = list(dict.fromkeys(p for p in chunks if p))
        profiles[event_id] = {
            "status": "RETRIEVAL_HINTS" if chunks else "INDEX_ONLY",
            "cue_tags": tags, "characters": sorted(characters)[:8],
            "canonical_unit_count": len(ordered),
            "indexed_unit_count": min(len(ordered), MAX_UNITS),
            "verified_visual_frame_count": len(verified),
            "context_status": "ANALYSIS_ESTIMATE" if contexts or characters else "NOT_AVAILABLE",
            "semantic_proof": "NOT_PROVIDED",
        }
        if chunks and row.get("moment_ids"):
            documents[event_id] = chunks
    return profiles, documents


def model_signature(model_dir):
    """Fingerprint installed files without leaking local paths in reports."""
    if not model_dir:
        return "not_configured"
    root = Path(model_dir)
    try:
        if not root.is_dir():
            return "model_not_installed"
        files = [(str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns)
                 for p in sorted(root.rglob("*")) if p.is_file()]
        available = importlib.util.find_spec("sentence_transformers") is not None
        if not available:
            return "dependency_missing"
        if not (root / "model.safetensors").is_file():
            return "safetensors_missing"
        return hashlib.sha256(json.dumps([str(root.resolve()), files, available],
                                         separators=(",", ":")).encode()).hexdigest()
    except (OSError, ValueError, ImportError):
        return "model_unavailable"


def _encode(model_dir, signature, chunks):
    global _MODEL
    from sentence_transformers import SentenceTransformer
    if _MODEL is None or _MODEL[0] != signature:
        _MODEL = (signature, SentenceTransformer(str(Path(model_dir).resolve()), device="cpu",
                                                local_files_only=True, trust_remote_code=False,
                                                model_kwargs={"use_safetensors": True}))
    return _MODEL[1].encode(chunks, batch_size=16, show_progress_bar=False,
                            normalize_embeddings=True, convert_to_numpy=True)


def dense_neighbors(documents, *, model_dir=None, encode=None, signature=None):
    """Bounded chunk embedding + normalized event pooling + sparse nearest neighbors.

    Only top neighbors are persisted in the index, never vectors or transcripts.
    An injected encoder is for offline tests; production uses a local model only.
    """
    signature = signature or model_signature(model_dir)
    if not documents:
        return {}, {"status": "NO_DOCUMENTS", "model_signature": signature}
    if encode is None and signature in {"not_configured", "model_not_installed", "model_unavailable",
                                        "dependency_missing", "safetensors_missing"}:
        return {}, {"status": signature.upper(), "model_signature": signature}
    try:
        import numpy as np
        ids = sorted(documents)
        chunks = [chunk for event in ids for chunk in documents[event]]
        matrix = np.asarray((encode or (lambda values: _encode(model_dir, signature, values)))(chunks),
                            dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks) or not 1 <= matrix.shape[1] <= 4096:
            raise ValueError("invalid_embedding_shape")
        if not np.isfinite(matrix).all():
            raise ValueError("invalid_embedding_values")
        vectors, offset = [], 0
        for event in ids:
            count = len(documents[event])
            batch = matrix[offset:offset+count]
            offset += count
            batch = batch / np.maximum(np.linalg.norm(batch, axis=1, keepdims=True), 1e-8)
            pooled = batch.mean(axis=0)
            vectors.append(pooled / max(float(np.linalg.norm(pooled)), 1e-8))
        vectors = np.asarray(vectors, dtype=np.float32)
        result = {}
        # Avoid a full NxN similarity matrix. The local encoder is CPU-only.
        for start in range(0, len(ids), 64):
            scores = vectors[start:start+64] @ vectors.T
            for index, values in enumerate(scores, start):
                values[index] = -1.
                eligible = sorted((j for j, score in enumerate(values) if score >= MIN_SIMILARITY),
                                  key=lambda j: (-float(values[j]), ids[j]))[:MAX_NEIGHBORS]
                result[ids[index]] = {ids[j]: round(float(np.clip(values[j], -1, 1)), 5) for j in eligible}
        return result, {"status": "LOCAL_EMBEDDINGS", "model_signature": signature,
                        "event_count": len(ids), "chunk_count": len(chunks),
                        "dimensions": int(matrix.shape[1]), "neighbor_limit": MAX_NEIGHBORS}
    except Exception as exc:
        # Optional model failure must not block existing lexical discovery.
        return {}, {"status": "ENCODER_UNAVAILABLE", "reason": type(exc).__name__,
                    "model_signature": signature}


def build_features(graph, rows, *, model_dir=None, encode=None):
    profiles, documents = event_documents(graph, rows)
    signature = model_signature(model_dir)
    key = (VERSION, graph.get("graph_digest"), signature)
    with _LOCK:
        hit = encode is None and graph.get("graph_digest") and key in _CACHE
        if hit:
            neighbors, report = _CACHE[key]
            _CACHE.move_to_end(key)
        else:
            neighbors, report = dense_neighbors(documents, model_dir=model_dir, encode=encode,
                                                signature=signature)
            if encode is None and graph.get("graph_digest") and report["status"] == "LOCAL_EMBEDDINGS":
                _CACHE[key] = (neighbors, report)
                while len(_CACHE) > 2:
                    _CACHE.popitem(last=False)
    return profiles, neighbors, {**report, "version": VERSION,
        "mode": "HYBRID_DENSE" if report["status"] == "LOCAL_EMBEDDINGS" else "STRUCTURED_HINTS_ONLY",
        "profile_count": len(profiles), "document_count": len(documents),
        "semantic_proof": "NOT_PROVIDED"}


def pair_hint(first, second, neighbors):
    """Score only retrieval relevance. No causal or character identity claim."""
    a, b = first.get("semantic") or {}, second.get("semantic") or {}
    at, bt = set(a.get("cue_tags") or []), set(b.get("cue_tags") or [])
    characters = set(a.get("characters") or []) & set(b.get("characters") or [])
    shared_topics = at & bt & _TOPICS
    aid, bid = str(first["event_id"]), str(second["event_id"])
    dense = max(neighbors.get(aid, {}).get(bid, 0.), neighbors.get(bid, {}).get(aid, 0.))
    relations = [relation for left, right, relation in _RELATIONS if left in at and right in bt]
    # Complementary cues without a common contextual anchor are too generic.
    contextual = bool(characters or shared_topics or dense >= MIN_SIMILARITY)
    cue_score = (min(.65, .25 + .15 * len(relations) + .1 * bool(shared_topics))
                 if contextual and relations else .35 if shared_topics else 0.)
    score = max(float(dense), cue_score)
    return {"score": round(score, 5), "dense_similarity": round(float(dense), 5),
            "relation_hints": sorted(set(relations)) if contextual else [],
            "semantic_status": "UNCONFIRMED"}
