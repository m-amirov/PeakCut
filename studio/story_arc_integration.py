"""Production adapters for the source-bound Story Arc Intelligence V1 path.

The adapters deliberately sit between the existing Cinematic analysis/AI
contracts and the offline Story Arc modules.  They do not call a provider or
render media.  They only admit source evidence that has been verified by the
current job and turn a reviewed arc back into the existing Story planner's
event/block shape.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from copy import deepcopy
from pathlib import Path

from . import movie_story_graph, story_arc_intelligence, story_arc_review

VERSION = "story-arc-integration-v1"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def discovery_contract(graph: dict, *, max_packets: int = 1, max_moments: int = 8,
                       max_bytes: int = 7000, max_links: int = 24) -> dict:
    """Return a bounded optional Story-Link extension for existing Discovery.

    The ordinary event Discovery remains the source of the request and owns
    transport/budget/cache accounting.  This extension is deliberately small,
    but it must carry enough distinct moments for a 30-60 second arc. One
    compact packet avoids exceeding the Discovery input-token ceiling while
    allowing a connected three-moment path; duplicate moments from one visual
    event are excluded by the graph packet builder; uncovered graph moments are
    reported rather than silently represented as semantically reviewed.
    """
    packets = movie_story_graph.discovery_packets(
        graph, max_packets=max_packets, max_moments=max_moments,
        max_bytes=max_bytes, max_links=max_links)
    properties = {
        "packet_request_id": {"type": "string"},
        "from": {"type": "string"}, "to": {"type": "string"},
        "from_evidence": {"type": "string"}, "to_evidence": {"type": "string"},
        "relation": {"type": "string", "enum": sorted(story_arc_intelligence.RELATIONS)},
        "score": {"type": "number", "minimum": 0, "maximum": 100},
    }
    schema = {"type": "array", "maxItems": max_links * max(1, max_packets),
              "items": {"type": "object", "additionalProperties": False,
                        "required": list(properties), "properties": properties}}
    # Google AI Studio rejects the otherwise useful full Story-Link schema
    # when it is nested into the already bounded Discovery schema: the
    # combination of a large maxItems value, relation enum and numeric bounds
    # exceeds its constraint-state limit.  Keep the strict contract for local
    # validation, but send a provider-safe transport shape.  IDs and relation
    # membership are still checked by story_link_responses/plan_from_discovery.
    transport_properties = {
        key: {"type": "number" if key == "score" else "string"}
        for key in properties
    }
    transport_schema = {
        "type": "array", "maxItems": 12,
        "items": {"type": "object", "additionalProperties": False,
                  "required": list(properties), "properties": transport_properties},
    }
    return {"version": VERSION, "graph_digest": graph.get("graph_digest"),
            "packets": packets, "schema": schema, "transport_schema": transport_schema,
            "covered_moment_count": packets.get("covered_moment_count", 0),
            "total_moment_count": packets.get("total_moment_count", 0),
            "uncovered_moment_ids": packets.get("uncovered_moment_ids", [])}


def augment_discovery_schema(base_schema: dict, contract: dict | None) -> dict:
    """Add the Story-Link output to the established Discovery schema."""
    if not isinstance(contract, dict) or not isinstance(base_schema, dict):
        return base_schema
    schema = deepcopy(base_schema)
    properties = schema.setdefault("properties", {})
    properties["story_links"] = contract.get("transport_schema") or contract.get("schema")
    required = schema.setdefault("required", [])
    if "story_links" not in required:
        required.append("story_links")
    return schema


def story_link_prompt(contract: dict | None) -> str:
    if not isinstance(contract, dict) or not contract.get("packets", {}).get("packets"):
        return ""
    packets = contract["packets"]["packets"]
    return ("\nRequired Story Arc link review for Story First: inspect the supplied packet moments as a whole. "
            "Return story_links for every defensible relation supported by dialogue and/or "
            "source-bound visual evidence. Shared words or characters alone are insufficient. "
            "Preserve chronological from/to order. The from and to fields must use the exact "
            "moment IDs (the IDs beginning with moment-), never event IDs. Each row must include "
            "the exact packet_request_id and dialogue evidence IDs from that packet; omit uncertain links. "
            "Prefer a connected chain whose summed exact moment durations reaches 30-60 seconds; "
            "add further supported links rather than stopping at a short pair. "
            "If no defensible relation exists, return an empty story_links array. "
            "This is editorial evidence, not render approval.\nStory-link packets:\n" +
            json.dumps(packets, ensure_ascii=False, separators=(",", ":")))


def story_link_responses(contract: dict | None, answer: dict | None) -> dict:
    """Split one existing Discovery response into exact packet replays."""
    if not isinstance(contract, dict) or not isinstance(answer, dict):
        return {}
    packet_ids = {row.get("payload", {}).get("request_id") for row in
                  contract.get("packets", {}).get("packets", [])}
    grouped = {request_id: [] for request_id in packet_ids if request_id}
    for row in answer.get("story_links") or []:
        if not isinstance(row, dict):
            continue
        request_id = row.get("packet_request_id")
        if request_id not in grouped:
            continue
        grouped[request_id].append({key: row.get(key) for key in (
            "from", "to", "from_evidence", "to_evidence", "relation", "score")})
    return {request_id: {"request_id": request_id, "links": links}
            for request_id, links in grouped.items()}


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _source_path(root: Path, value) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        candidate = (root / value).resolve()
    except (OSError, RuntimeError, TypeError, ValueError):
        return None
    try:
        candidate.relative_to(root.resolve())
    except (OSError, RuntimeError, ValueError):
        return None
    return candidate


def verify_source_frames(*, source_root: str | Path, source_sha256: str,
                         source_duration: float, frame_refs) -> dict:
    """Read and verify actual cached source-frame files.

    A frame hash supplied by a caller is not trusted: the hash is recomputed
    from the bytes read from the job directory.  Invalid paths, unsupported
    files and corrupt images are rejected without creating visual moments.
    """
    root = Path(source_root).resolve()
    if not re.fullmatch(r"[a-fA-F0-9]{64}", str(source_sha256 or "")):
        raise ValueError("invalid_source_sha256")
    try:
        duration = float(source_duration)
    except (TypeError, ValueError):
        raise ValueError("invalid_source_duration")
    if duration <= 0:
        raise ValueError("invalid_source_duration")
    rows, rejected = [], []
    seen = set()
    for row in frame_refs or []:
        if not isinstance(row, dict):
            rejected.append({"reason": "not_object"})
            continue
        fid = str(row.get("id") or "")
        try:
            timestamp = float(row.get("time"))
        except (TypeError, ValueError):
            timestamp = -1.0
        path = _source_path(root, row.get("path") or row.get("source_path"))
        if (not fid or fid in seen or path is None or not path.is_file() or
                path.suffix.lower() not in IMAGE_SUFFIXES or not 0 <= timestamp < duration):
            rejected.append({"id": fid, "reason": "invalid_frame_reference"})
            continue
        try:
            raw = path.read_bytes()
        except OSError:
            rejected.append({"id": fid, "reason": "frame_read_failed"})
            continue
        if not raw or len(raw) > 4 * 1024 * 1024:
            rejected.append({"id": fid, "reason": "frame_size_invalid"})
            continue
        try:
            from PIL import Image
            with Image.open(io.BytesIO(raw)) as image:
                image.verify()
            with Image.open(io.BytesIO(raw)) as image:
                width, height, image_format = image.width, image.height, image.format
        except Exception as exc:  # noqa: BLE001 - malformed frame is evidence rejection
            rejected.append({"id": fid, "reason": "frame_decode_failed", "error": str(exc)[:160]})
            continue
        digest = _sha256(raw)
        expected = str(row.get("frame_sha256") or "").lower()
        if expected and expected != digest:
            rejected.append({"id": fid, "reason": "frame_hash_mismatch"})
            continue
        seen.add(fid)
        rows.append({"id": fid, "event_id": str(row.get("event_id") or ""),
                     "time": timestamp, "source_sha256": str(source_sha256).lower(),
                     "frame_sha256": digest, "path": str(path.relative_to(root)).replace("\\", "/"),
                     "bytes": len(raw), "width": int(width), "height": int(height),
                     "format": str(image_format or "").lower()})
    return {"status": "PASS" if rows else "NOT_AVAILABLE", "frames": rows,
            "accepted_count": len(rows), "rejected": rejected,
            "source_root_scope": str(root)}


def build_production_graph(*, blocks, canonical_units, source_sha256, source_duration,
                           full_source_provenance: dict | None = None,
                           source_root: str | Path | None = None,
                           visual_intervals=None, visual_observations=None,
                           frame_refs=None, event_evidence=None,
                           min_seconds=4., max_seconds=25., max_gap=3.) -> dict:
    """Build the graph only from current full-source, source-bound evidence.

    Missing full-source proof blocks the Story First path.  Visual moments are
    optional and remain absent unless the caller supplies VAD-safe intervals,
    observations and frame files that pass byte-level verification.
    """
    proof = full_source_provenance if isinstance(full_source_provenance, dict) else {}
    if proof.get("status") != "PASS":
        return {"version": VERSION, "status": "BLOCKED",
                "reason": "full_source_provenance_required", "graph": None,
                "visual_evidence": {"status": "NOT_RUN"}}
    graph = movie_story_graph.build_movie_graph(
        blocks, canonical_units, source_sha256=source_sha256,
        source_duration=source_duration, min_seconds=min_seconds,
        max_seconds=max_seconds, max_gap=max_gap)
    event_index = {str(row.get("id")): row for row in (event_evidence or [])
                   if isinstance(row, dict) and row.get("id")}
    if event_index:
        for moment in graph["catalog"]["moments"]:
            event = event_index.get(str(moment.get("event_id")))
            evidence = graph["evidence"].get(moment["id"])
            if not event or not isinstance(evidence, dict):
                continue
            evidence["event_context"] = {
                "characters": [str(value)[:100] for value in (event.get("characters") or [])[:8]],
                "reaction": str(event.get("reaction") or event.get("action_or_emotion") or "")[:240],
                "visual_group": str(event.get("dominant_visual_group") or "")[:120],
                "shot_count": int(event.get("shot_count") or 0),
                "source_shot_ids": [str(value) for value in (event.get("shot_ids") or [])[:32]],
            }
    visual = {"status": "NOT_RUN", "frames": [], "accepted_count": 0}
    if visual_intervals or visual_observations or frame_refs:
        if source_root is None:
            visual = {"status": "NOT_AVAILABLE", "reason": "source_root_required",
                      "accepted_count": 0, "frames": []}
        else:
            visual = verify_source_frames(source_root=source_root,
                                          source_sha256=source_sha256,
                                          source_duration=source_duration,
                                          frame_refs=frame_refs or [])
            if visual.get("frames") and visual_intervals and visual_observations:
                extended = movie_story_graph.extend_with_visual_moments(
                    graph, intervals=visual_intervals,
                    canonical_units=canonical_units,
                    frames=visual["frames"], observations=visual_observations)
                graph = extended
                visual["accepted_moment_count"] = max(
                    0, len(graph["catalog"]["moments"]) -
                    len(movie_story_graph.build_movie_graph(
                        blocks, canonical_units, source_sha256=source_sha256,
                        source_duration=source_duration, min_seconds=min_seconds,
                        max_seconds=max_seconds, max_gap=max_gap)["catalog"]["moments"]))
            else:
                visual["accepted_moment_count"] = 0
            if visual.get("frames"):
                frame_by_event = {}
                for frame in visual["frames"]:
                    event_id = str(frame.get("event_id") or "")
                    if event_id:
                        frame_by_event.setdefault(event_id, []).append(frame)
                for moment in graph["catalog"]["moments"]:
                    evidence = graph["evidence"].get(moment["id"])
                    if isinstance(evidence, dict):
                        evidence["verified_frame_ids"] = [row["id"] for row in
                                                           frame_by_event.get(str(moment.get("event_id")), [])]
    graph["source_provenance"] = proof
    graph["visual_evidence"] = {key: value for key, value in visual.items()
                                if key not in {"frames"}}
    graph.pop("graph_digest", None)
    graph["graph_digest"] = story_arc_intelligence._digest(
        {key: value for key, value in graph.items() if key != "graph_digest"})
    return {"version": VERSION, "status": "PASS", "reason": "source_bound_graph_ready",
            "graph": graph, "visual_evidence": visual}


def plan_from_discovery(graph_payload: dict, discovery: dict | None = None,
                        responses: dict | None = None, review_response: dict | None = None,
                        *, limit=5, excluded_intervals=()) -> dict:
    """Join existing mocked/cached link responses and whole-arc review.

    The function is intentionally provider-free.  The caller owns provider
    transport, estimator and budget ledger; this adapter consumes only the
    exact response packets that were actually obtained or replayed.
    """
    graph = (graph_payload or {}).get("graph") if isinstance(graph_payload, dict) else None
    if not isinstance(graph, dict):
        return {"version": VERSION, "status": "BLOCKED", "reason": "graph_unavailable",
                "candidates": [], "selected": None}
    discovery = discovery if isinstance(discovery, dict) else movie_story_graph.discovery_packets(graph)
    packet_discovery = (discovery.get("packets") if isinstance(discovery.get("packets"), dict)
                        else discovery)
    responses = responses if isinstance(responses, dict) else {}
    links = movie_story_graph.collect_links(graph, packet_discovery, responses)
    candidates = story_arc_intelligence.plan_arcs(
        graph["catalog"], links, excluded_intervals=excluded_intervals,
        disjoint=False)
    packet = story_arc_review.review_packet(graph, candidates.get("arcs") or [])
    selected = story_arc_review.select_ranked_arcs(
        graph, candidates.get("arcs") or [], packet,
        review_response, limit=limit, excluded_intervals=excluded_intervals)
    return {"version": VERSION,
            "status": "PASS" if selected.get("arcs") else "NO_CANDIDATE",
            "graph_digest": graph.get("graph_digest"), "discovery": discovery,
            "link_review": links, "candidate_count": len(candidates.get("arcs") or []),
            "review_packet": packet, "selected": selected.get("arcs") or [],
            "render_verified": False, "artistic_acceptance": "NOT_RUN",
            "new_paid_ai_calls": 0, "new_paid_ai_calls_usd": 0.0}


def candidate_to_story_inputs(graph: dict, arc_row: dict, events: list[dict],
                              blocks: list[dict]) -> tuple[list[dict], dict] | None:
    """Convert one reviewed graph arc to existing Story event/block inputs."""
    if not isinstance(graph, dict) or not isinstance(arc_row, dict):
        return None
    catalog = {row["id"]: row for row in graph.get("catalog", {}).get("moments", [])
               if isinstance(row, dict) and row.get("id")}
    evidence = graph.get("evidence") if isinstance(graph.get("evidence"), dict) else {}
    event_by_id = {str(row.get("id")): row for row in events or [] if isinstance(row, dict) and row.get("id")}
    block_by_event = {}
    for block in blocks or []:
        if not isinstance(block, dict):
            continue
        for event_id in [block.get("source_event_id")] + list(block.get("source_event_ids") or []):
            if event_id:
                block_by_event.setdefault(str(event_id), block)
    story_events, used_units, intervals = [], set(), []
    for moment_id in arc_row.get("moment_ids") or []:
        moment = catalog.get(str(moment_id))
        ev = evidence.get(str(moment_id)) if isinstance(evidence, dict) else None
        if not moment or not isinstance(ev, dict):
            return None
        units = [dict(row) for row in ev.get("units") or []
                  if isinstance(row, dict) and row.get("complete") is True and row.get("id")]
        if not units or any(str(row["id"]) in used_units for row in units):
            return None
        event_id = str(moment.get("event_id") or "")
        event = event_by_id.get(event_id)
        block = block_by_event.get(event_id)
        if not event or not block:
            return None
        marked = dict(event)
        marked["_story_block_id"] = str(ev.get("block_id") or block.get("id") or "")
        marked["_story_unit_ids"] = [str(row["id"]) for row in units]
        marked["_story_units"] = units
        marked["start"], marked["end"] = moment["start"], moment["end"]
        story_events.append(marked)
        used_units.update(str(row["id"]) for row in units)
        intervals.append(dict(moment))
    if len(story_events) < 2 or len({str(row.get("id")) for row in story_events}) < 2:
        return None
    story_events.sort(key=lambda row: (float(row.get("start") or 0), str(row.get("id") or "")))
    units = [row for event in story_events for row in event.get("_story_units") or []]
    report = {"status": "PASS", "method": "story_arc_intelligence_v1",
              "story_first": True, "arc_id": arc_row.get("arc_id"),
              "arc_type": str(arc_row.get("arc_type") or ""),
              "event_ids": [str(row.get("id")) for row in story_events],
              "moment_ids": [str(row) for row in arc_row.get("moment_ids") or []],
              "complete_unit_ids": [str(row.get("id")) for row in units],
              "required_dialogue_unit_intervals": [
                  {"unit_id": str(row.get("id")), "start": float(row.get("start")),
                   "end": float(row.get("end")), "kind": "complete_canonical_dialogue_unit"}
                  for row in units],
              "selected_source_intervals": intervals,
              "source_start": min(row["start"] for row in intervals),
              "source_end": max(row["end"] for row in intervals),
              "story_start": min(row["start"] for row in intervals),
              "story_end": max(row["end"] for row in intervals),
              "source_span_seconds": round(max(row["end"] for row in intervals) -
                                            min(row["start"] for row in intervals), 6),
              "natural_duration_seconds": round(sum(row["end"] - row["start"] for row in intervals), 6),
              "planned_natural_duration_seconds": round(sum(row["end"] - row["start"] for row in intervals), 6),
              "link_evidence": [dict(row) for row in arc_row.get("link_evidence") or []],
              "whole_arc_review": arc_row.get("whole_arc_review"),
              "editorial_rank_score": arc_row.get("editorial_rank_score"),
              "editorial_rank_origin": arc_row.get("editorial_rank_origin", "editorial_link_estimate"),
              "technical_event_reserve": {"status": "TECHNICAL_ONLY",
                  "start": min(float(row.get("start") or 0) for row in story_events),
                  "end": max(float(row.get("end") or 0) for row in story_events),
                  "event_ids": [str(row.get("id")) for row in story_events],
                  "reason": "event envelope is not part of Story duration or source selection"},
              "duration_selection_reason": "Sum of exact selected source moments; source gaps are omitted.",
              "editorial_acceptance": "NOT_RUN"}
    return story_events, report
