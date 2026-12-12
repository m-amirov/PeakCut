"""Render Editorial Intelligence V2 candidates through the native pipeline.

This command is local and bounded: it reuses the saved source, event, scene,
semantic-block, canonical speech and music caches.  It never calls ASR,
Discovery or an AI provider and refuses to overwrite an existing render.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from studio import cinematic  # noqa: E402
from tools.render_editorial_intelligence_v11 import read_json, render_candidate, sha256  # noqa: E402


DEFAULT_JOB_ID = "cin-fe3a4e9cfefd42"
DEFAULT_USER = "u_local"
V2_PLAN_NAMES = {
    "editorial-v2-c02-a-spider-compact": "editorial-v2-c02-a-spider-compact",
    "editorial-v2-c02-b-spider-extended": "editorial-v2-c02-b-spider-extended-v3",
    "editorial-v2-c04-money-renegotiation": "editorial-v2-c04-money-renegotiation",
}
CAPTION_COMPARISON_NAME = "editorial-v2-c03-caption-corrected-v2"
CAPTION_C01_COMPARISON_NAME = "editorial-v2-c01-caption-corrected-v2"


def _canonical(root):
    candidates = list(root.glob("speech-index-stage6e1-*.json"))
    path = max(candidates,
               key=lambda item: len((read_json(item, {}) or {}).get("words") or []),
               default=None)
    if path is None:
        raise RuntimeError("canonical_full_source_speech_index_missing")
    data = read_json(path, {})
    if not isinstance(data, dict) or not data.get("words"):
        raise RuntimeError("canonical_full_source_speech_index_invalid")
    return path, data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", default=DEFAULT_JOB_ID)
    parser.add_argument("--user", default=DEFAULT_USER)
    parser.add_argument("--skip-caption-comparison", action="store_true")
    args = parser.parse_args()
    root = (REPO / "data" / "users" / args.user / "cinematic" / args.job_id).resolve()
    started = time.perf_counter()
    job = read_json(root / "job.json", {})
    plans_data = read_json(root / "editorial-v2-preview-plans.json", {})
    semantic = read_json(root / "semantic-blocks-source.json", {})
    events_data = read_json(root / "event-analysis.json", {})
    scenes_data = read_json(root / "scene-analysis.json", {})
    music_analysis = read_json(root / "music-analysis.json", {})
    corrections = read_json(root / "caption-display-corrections.json", {})
    if not all(isinstance(value, dict) for value in (job, plans_data, semantic, corrections)):
        raise RuntimeError("editorial_v2_saved_inputs_missing")
    source_sha = str(job.get("source_sha256") or "")
    if plans_data.get("source_sha256") != source_sha or corrections.get("source_sha256") != source_sha:
        raise RuntimeError("editorial_v2_source_provenance_mismatch")
    source = root / "source.mkv"
    if not source.is_file() or sha256(source) != source_sha:
        raise RuntimeError("source_mkv_sha256_mismatch")
    events = events_data.get("events") if isinstance(events_data, dict) else events_data
    scenes = scenes_data.get("scenes") if isinstance(scenes_data, dict) else scenes_data
    blocks = semantic.get("blocks") or []
    if not isinstance(events, list) or not isinstance(scenes, list) or not blocks:
        raise RuntimeError("cached_source_semantics_missing")
    canonical_path, canonical = _canonical(root)
    plans = plans_data.get("plans") or []
    if {str(row.get("candidate_id")) for row in plans} != set(V2_PLAN_NAMES):
        raise RuntimeError("editorial_v2_candidate_scope_invalid")
    results = []
    for candidate in plans:
        existing_output = root / V2_PLAN_NAMES[str(candidate.get("candidate_id"))] / "result.mp4"
        existing_report = existing_output.parent / "production-validation.json"
        if existing_output.is_file() and existing_report.is_file():
            results.append(read_json(existing_report, {}))
            continue
        results.append(render_candidate(
            root, job, candidate, events, scenes, blocks, canonical_path, canonical,
            music_analysis, plan_names=V2_PLAN_NAMES,
            caption_corrections=corrections.get("corrections") or []))

    # Produce a mechanical A/B artifact proving the confirmed corrections are
    # applied in the display layer without replacing the prior C03 MP4.
    correction_results = []
    if not args.skip_caption_comparison:
        old_plans = read_json(root / "editorial-preview-plans.json", {})
        # The V2 file intentionally contains only the three V2 candidates; the
        # old C03 plan is retained in the V1 file under this stable name.
        old_plans = read_json(root / "editorial-intelligence-preflight.json", {})
        comparison_specs = [
            ("editorial-c01-fake-family-confession", CAPTION_C01_COMPARISON_NAME),
            ("editorial-c03-border-secondary-line", CAPTION_COMPARISON_NAME),
        ]
        for candidate_id, variant_name in comparison_specs:
            candidate = next((row for row in old_plans.get("plans") or []
                              if row.get("candidate_id") == candidate_id), None)
            if candidate is None:
                raise RuntimeError(f"{candidate_id}_plan_for_caption_comparison_missing")
            output = root / variant_name / "result.mp4"
            validation = output.parent / "production-validation.json"
            if output.is_file() and validation.is_file():
                correction_results.append(read_json(validation, {}))
                continue
            correction_results.append(render_candidate(
                root, job, candidate, events, scenes, blocks, canonical_path, canonical,
                music_analysis,
                plan_names={candidate_id: variant_name},
                caption_corrections=corrections.get("corrections") or []))
    correction_result = next((row for row in correction_results
                              if row.get("candidate_id") == "editorial-c03-border-secondary-line"), None)
    report = {
        "version": "editorial-intelligence-v2-render-report-1",
        "job_id": args.job_id,
        "source_sha256": source_sha,
        "source_cache_reused": True,
        "asr_rerun": False,
        "full_discovery_rerun": False,
        "new_paid_ai_calls": 0,
        "new_paid_ai_cost_usd": 0.0,
        "candidates": results,
        "caption_correction_comparison": correction_result,
        "caption_correction_comparisons": correction_results,
        "artistic_acceptance": "PENDING_USER_REVIEW",
        "human_listening": "NOT_RUN",
        "retention_measured": False,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    output = root / "editorial-intelligence-v2-render-report.json"
    cinematic._json_write(output, report)
    print(json.dumps({
        "status": "PASS",
        "rendered": [row.get("output") for row in results],
        "caption_correction_comparison": (correction_result or {}).get("output"),
        "new_paid_ai_calls": 0,
        "new_paid_ai_cost_usd": 0.0,
        "elapsed_seconds": report["elapsed_seconds"],
        "report": str(output),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
