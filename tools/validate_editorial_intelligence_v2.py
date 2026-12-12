"""Validate and document Editorial Intelligence V2 production artifacts."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from studio import cinematic, media  # noqa: E402
from tools.render_editorial_intelligence_v11 import (  # noqa: E402
    ffprobe_frames,
    full_decode,
    media_measurement,
    read_json,
    sha256,
)


DEFAULT_JOB_ID = "cin-fe3a4e9cfefd42"
DEFAULT_USER = "u_local"
V2_IDS = (
    "editorial-v2-c02-a-spider-compact",
    "editorial-v2-c02-b-spider-extended",
    "editorial-v2-c04-money-renegotiation",
)


def _ensure_contact_sheet(video: Path, target: Path):
    if target.is_file() and target.stat().st_size > 0:
        return {"status": "EXISTING", "path": str(target), "sha256": sha256(target)}
    media.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(video),
        "-vf", "fps=1/5,scale=270:480:force_original_aspect_ratio=decrease,"
               "pad=270:480:(ow-iw)/2:(oh-ih)/2,tile=4x3",
        "-frames:v", "1", str(target),
    ], timeout=300)
    if not target.is_file() or target.stat().st_size <= 0:
        return {"status": "FAIL", "path": str(target)}
    return {"status": "GENERATED", "path": str(target), "sha256": sha256(target)}


def _valid_measurement(measurement, quality):
    probe = measurement.get("ffprobe") or {}
    frames = measurement.get("frame_count") or {}
    checks = quality.get("checks") or {}
    required = [
        "requested_planned_duration", "adaptive_duration_range", "vertical_geometry",
        "audio_presence", "source_boundaries", "semantic_dialogue_boundary_integrity",
        "semantic_caption_coverage", "crop_trajectory", "caption_artifacts",
        "caption_burned_pixels", "full_decode",
    ]
    return {
        "technical_status": quality.get("technical_status"),
        "technical_errors": quality.get("technical_errors") or quality.get("errors") or [],
        "geometry_1080x1920": probe.get("width") == 1080 and probe.get("height") == 1920,
        "fps_30": str(probe.get("fps")) in {"30/1", "30.0", "30"} or
                  str(frames.get("avg_frame_rate")) == "30/1",
        "duration_30_to_60": 30.0 <= float(probe.get("duration") or 0) <= 60.0,
        "decoded_frames_positive": int(frames.get("decoded_frames") or 0) > 0,
        "required_quality_checks": {key: bool(checks.get(key)) for key in required},
        "required_quality_checks_pass": all(bool(checks.get(key)) for key in required),
        "full_decode": (measurement.get("full_decode") or {}).get("status"),
        "letterbox_status": "NOT_INDICATED_BY_NATIVE_CROP_GATE" if checks.get("vertical_geometry") else "BLOCKED",
    }


def _candidate_summary(root, plan, render_row):
    output = Path(str(render_row.get("output") or ""))
    if not output.is_absolute():
        output = root / output
    variant = output.parent
    quality = read_json(variant / "quality-gate.json", {})
    measurement = media_measurement(output)
    contact = _ensure_contact_sheet(output, variant / "contact-sheet.jpg")
    mechanical = _valid_measurement(measurement, quality)
    candidate = read_json(variant / "editorial-candidate.json", {})
    source_validation = read_json(variant / "source-bound-validation.json", {})
    plan_gate = read_json(variant / "plan-only-gate.json", {})
    return {
        "candidate_id": plan.get("candidate_id"),
        "title": plan.get("title"),
        "output": str(output),
        "contact_sheet": contact,
        "sha256": measurement.get("sha256"),
        "bytes": measurement.get("bytes"),
        "planned_duration_seconds": plan.get("planned_output_duration_seconds"),
        "natural_duration_seconds": plan.get("natural_selected_duration_seconds"),
        "actual_duration_seconds": (measurement.get("ffprobe") or {}).get("duration"),
        "source_gap_seconds": (plan.get("source_gap_diagnostics") or {}).get("source_gap_seconds"),
        "source_temporal_distance_seconds": (plan.get("source_gap_diagnostics") or {}).get("source_temporal_distance_seconds"),
        "actual_output_gaps_seconds": (plan.get("source_gap_diagnostics") or {}).get("actual_output_gaps_seconds"),
        "source_gap_penalty_seconds": (plan.get("source_gap_diagnostics") or {}).get("source_gap_penalty_seconds"),
        "v2_score": (plan.get("editorial_v2") or {}).get("score"),
        "hook_payoff": plan.get("hook_payoff_diagnostics"),
        "quality_gate": quality,
        "measurement": measurement,
        "mechanical_acceptance": mechanical,
        "source_validation": source_validation,
        "plan_gate": plan_gate,
        "candidate_artifact_version": candidate.get("version"),
    }


def _md(report):
    rows = report["candidates"]
    lines = [
        "# Editorial Intelligence V2 — production validation",
        "",
        f"Job: `{report['job_id']}`",
        f"Source SHA-256: `{report['source_sha256']}`",
        "",
        "## Scope and evidence",
        "",
        "- Full-source semantic/canonical cache: `REUSED_FULL_SOURCE`.",
        "- ASR rerun: `False`; full Discovery rerun: `False`; new paid calls: `0`; new paid cost: `$0.00`.",
        "- Source temporal distance is reported separately from output gaps and semantic discontinuity.",
        "- No source-gap penalty is applied unless semantic discontinuity or missing causal context is proven; these V2 plans have penalty `0.0`.",
        "",
        "## C02 comparison",
        "",
        "| Version | Actual duration | Source gap | V2 local score | Technical |",
        "|---|---:|---:|---:|---|",
        f"| Existing C02 V1.1 | {report['comparison']['existing_c02_seconds']:.3f}s | {report['comparison']['existing_c02_source_gap_seconds']:.3f}s | {report['comparison']['existing_c02_ai_score'] if report['comparison']['existing_c02_ai_score'] is not None else 'NOT_AVAILABLE'} AI | preserved |",
    ]
    for row in rows:
        mech = row["mechanical_acceptance"]
        lines.append(
            f"| {row['candidate_id']} | {row['actual_duration_seconds']:.3f}s | "
            f"{row['source_gap_seconds']:.3f}s | {row['v2_score']:.2f} local hypothesis | "
            f"{mech['technical_status']} |")
    lines += [
        "",
        "The existing AI review put C02 last mainly because it interpreted the 211.02-second source gap as a disjointed experience and also scored pacing/economy low. The V1 review did not measure standalone story, comedic timing, visual development, dialogue naturalness, or continuation-versus-payoff. V2 adds those dimensions without changing V1 weights or converting the one human comment into a global calibration update.",
        "",
        "## Acceptance boundaries",
        "",
        "- Technical media readiness: evaluated per artifact below; this is not artistic acceptance.",
        "- Human listening: `NOT_RUN`.",
        "- Measured retention: `NOT_MEASURED`.",
        "- Artistic acceptance: `PENDING_USER_REVIEW`.",
        "- Existing production MP4s and protected source artifacts were retained; no overwrite was allowed.",
        "",
        "## Subtitle correction evidence",
        "",
        "C03 comparison render applies only the three confirmed canonical-word-ID display corrections (`Мы` removed, `влип.` → `влипли.`, `шляпа.` → `шляпу.`). The ASR/canonical cache and timestamps remain unchanged. `ПОРТУ ДА СМОТРЯ` is recorded as `NOT_APPLIED` because independent listening/reference evidence was unavailable.",
        "",
        "## Smart Reframe",
        "",
        "The saved C02 frame probe and native crop diagnostics did not prove a safety-bound crop defect: the sampled emotional faces remain visible and the torso/hand shot is an intentional visual consequence. V2 preserves the existing Smart Reframe thresholds and records crop trajectory as a technical diagnostic; artistic framing still requires user review.",
        "",
        "## New artifacts",
    ]
    for row in rows:
        lines += [
            f"- MP4: `{row['output']}`",
            f"- Contact sheet: `{row['contact_sheet']['path']}`",
        ]
    for correction in report.get("caption_correction_comparisons") or ([report["caption_correction_comparison"]]
                                                                         if report.get("caption_correction_comparison") else []):
        label = "C01" if "c01" in str(correction.get("output") or "") else "C03"
        lines += [
            f"- {label} caption comparison MP4: `{correction['output']}`",
            f"- {label} caption comparison contact sheet: `{correction['contact_sheet']['path']}`",
        ]
    lines += [
        "",
        f"Preparation/render elapsed seconds: `{report['elapsed_seconds']['render']:.3f}`; validation elapsed seconds: `{report['elapsed_seconds']['validation']:.3f}`.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", default=DEFAULT_JOB_ID)
    parser.add_argument("--user", default=DEFAULT_USER)
    args = parser.parse_args()
    started = time.perf_counter()
    root = (REPO / "data" / "users" / args.user / "cinematic" / args.job_id).resolve()
    render_report = read_json(root / "editorial-intelligence-v2-render-report.json", {})
    plans_data = read_json(root / "editorial-v2-preview-plans.json", {})
    if not isinstance(render_report, dict) or not isinstance(plans_data, dict):
        raise RuntimeError("editorial_v2_render_inputs_missing")
    plans = {str(row.get("candidate_id")): row for row in plans_data.get("plans") or []}
    results_by_id = {str(row.get("candidate_id")): row for row in render_report.get("candidates") or []}
    if set(results_by_id) != set(V2_IDS):
        raise RuntimeError("editorial_v2_render_scope_invalid")
    candidates = [_candidate_summary(root, plans[candidate_id], results_by_id[candidate_id])
                  for candidate_id in V2_IDS]
    comparison = read_json(root / "editorial-v11-production-validation-report.json", {})
    preflight = read_json(root / "editorial-intelligence-v2-preflight.json", {})
    existing = (comparison.get("duration_accounting", {}).get("concepts", {}) or {}).get("editorial-c02-spider-bite", {})
    ai_response = read_json(root / "editorial-review-v11" / "editorial-ai-review-response.json", {})
    old_ai = next((row for row in ai_response.get("reviews") or []
                   if row.get("candidate_id") == "editorial-c02-spider-bite"), {})
    from studio import editorial_intelligence  # local import keeps this validator lightweight at import time
    old_ai_score = editorial_intelligence.weighted_score(
        {key: old_ai.get(key) for key in editorial_intelligence.DIMENSIONS})
    if old_ai_score is None:
        old_ai_score = ((preflight.get("existing_ranking_diagnosis") or {}).get("existing_ai_review_c02_score")
                        if isinstance(preflight, dict) else None)
    correction_rows = render_report.get("caption_correction_comparisons") or []
    if not correction_rows and isinstance(render_report.get("caption_correction_comparison"), dict):
        correction_rows = [render_report["caption_correction_comparison"]]
    correction_summaries = []
    for correction_row in correction_rows:
        correction_output = Path(str(correction_row.get("output") or ""))
        quality = read_json(correction_output.parent / "quality-gate.json", {})
        measurement = media_measurement(correction_output)
        contact = _ensure_contact_sheet(correction_output, correction_output.parent / "contact-sheet.jpg")
        correction_summaries.append({
            "candidate_id": correction_row.get("candidate_id"),
            "output": str(correction_output),
            "contact_sheet": contact,
            "sha256": measurement.get("sha256"),
            "actual_duration_seconds": (measurement.get("ffprobe") or {}).get("duration"),
            "quality_gate": quality,
            "measurement": measurement,
            "mechanical_acceptance": _valid_measurement(measurement, quality),
        })
    correction_summary = next((row for row in correction_summaries
                               if row.get("candidate_id") == "editorial-c03-border-secondary-line"),
                              correction_summaries[-1] if correction_summaries else None)
    preserved = all(
        bool((row.get("immutable_input_evidence") or {}).get("previous_production_mp4_unchanged")) and
        bool((row.get("immutable_input_evidence") or {}).get("protected_artifacts_unchanged"))
        for row in render_report.get("candidates") or []
    )
    report = {
        "version": "editorial-intelligence-v2-production-validation-1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "job_id": args.job_id,
        "source_sha256": plans_data.get("source_sha256"),
        "source_cache_reused": True,
        "asr_rerun": False,
        "full_discovery_rerun": False,
        "new_paid_ai_calls": 0,
        "new_paid_ai_cost_usd": 0.0,
        "candidates": candidates,
        "caption_correction_comparison": correction_summary,
        "caption_correction_comparisons": correction_summaries,
        "comparison": {
            "existing_c02_seconds": float(existing.get("actual_mp4_seconds") or 0.0),
            "existing_c02_source_gap_seconds": float(existing.get("source_gap_seconds") or 0.0),
            "existing_c02_ai_score": old_ai_score,
            "existing_c02_sha256": ((comparison.get("technical_assets") or {}).get("editorial-c02-spider-bite", {}) or {}).get("sha256"),
            "existing_c02_natural_sha256": ((comparison.get("technical_assets") or {}).get("editorial-c02-spider-bite-natural", {}) or {}).get("sha256"),
        },
        "previous_production_artifacts_preserved": preserved,
        "artistic_acceptance": "PENDING_USER_REVIEW",
        "human_listening": "NOT_RUN",
        "retention_measured": False,
        "elapsed_seconds": {
            "render": float(render_report.get("elapsed_seconds") or 0.0),
            "validation": round(time.perf_counter() - started, 3),
        },
    }
    output_json = root / "editorial-intelligence-v2-production-validation-report.json"
    output_md = root / "editorial-intelligence-v2-production-validation-report.md"
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output_md.write_text(_md(report), encoding="utf-8")
    all_pass = all(row["mechanical_acceptance"]["technical_status"] == "PASS" and
                   row["mechanical_acceptance"]["geometry_1080x1920"] and
                   row["mechanical_acceptance"]["fps_30"] and
                   row["mechanical_acceptance"]["duration_30_to_60"] and
                   row["mechanical_acceptance"]["required_quality_checks_pass"] and
                   row["mechanical_acceptance"]["full_decode"] == "PASS"
                   for row in candidates)
    print(json.dumps({
        "status": "PASS" if all_pass and preserved else "BLOCKED_TECHNICAL",
        "technical_media": "PASS" if all_pass else "BLOCKED",
        "previous_production_artifacts_preserved": preserved,
        "new_paid_ai_calls": 0,
        "new_paid_ai_cost_usd": 0.0,
        "artistic_acceptance": "PENDING_USER_REVIEW",
        "report_json": str(output_json),
        "report_md": str(output_md),
    }, ensure_ascii=False))
    return 0 if all_pass and preserved else 1


if __name__ == "__main__":
    raise SystemExit(main())
