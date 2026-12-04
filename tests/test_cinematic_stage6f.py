"""Stage 6F deterministic finishing, provenance and safety contracts."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("PEAKCUT_DATA", tempfile.mkdtemp(prefix="peakcut-stage6f-test-"))
os.environ.setdefault("DATABASE_URL", "")
sys.path.insert(0, str(ROOT))

from studio import cinematic, cinematic_finishing  # noqa: E402
from studio import cinematic_stage6f  # noqa: E402


fails = []


def check(label, condition, detail=""):
    if condition:
        print("PASS", label, detail)
    else:
        print("FAIL", label, detail)
        fails.append(label)


opts = cinematic.normalize_options({"edit_mode": "narrative_character_edit"})
check("Natural Cinematic 25 percent is the default", opts["visual_preset"] == "natural_cinematic" and opts["effects_intensity_percent"] == 25)
off = cinematic.normalize_options({"visual_preset": "off", "effects_intensity_percent": 140})
check("visual intensity is bounded and Off disables toggles", off["effects_intensity_percent"] == 100 and not off["effect_vignette"])
filter_a, row_a = cinematic_finishing.effect_filter(opts, crop_verified=True)
filter_b, row_b = cinematic_finishing.effect_filter(opts, crop_verified=True)
check("visual filters are deterministic and have no temporal random noise", filter_a == filter_b and "random" not in filter_a.lower() and "soft_vignette" in row_a["applied"])
full_filter, _ = cinematic_finishing.effect_filter({**opts, "effects_intensity_percent": 100}, crop_verified=True)
check("vignette strength scales with intensity", filter_a != full_filter and "PI/5*0.2500" in filter_a)
zero_filter, zero_row = cinematic_finishing.effect_filter({**opts, "effects_intensity_percent": 0}, crop_verified=True)
check("zero intensity disables every visual filter", zero_filter == "null" and not zero_row["applied"])
blocked_filter, blocked_row = cinematic_finishing.effect_filter(opts, crop_verified=False)
check("microzoom is blocked without composition proof", blocked_filter == filter_a and blocked_row["micro_zoom"] == "BLOCKED_NO_COMPOSITION_RESERVE")
check("microzoom is not reported as applied without an executed zoom filter", "micro_zoom_guarded_by_crop" not in row_a["applied"])
check("beat sync is not claimed as musical accent alignment", row_a["music_accents"] == "NOT_PROVEN_BEAT_SYNC_ONLY")
edge_box = {"x": 0.98, "y": 0.82, "w": 0.12, "h": 0.24}
check("letterbox-safe composition does not fail on detector edge overflow",
      cinematic._crop_trajectory_valid([{"mode": "letterbox_safe", "center_x": 0.5, "center_y": 0.5,
                                          "trajectory": [{"box": edge_box}]}]))
check("dynamic crop still rejects detector edge overflow",
      not cinematic._crop_trajectory_valid([{"mode": "crop_dynamic", "center_x": 0.5, "center_y": 0.5,
                                             "trajectory": [{"box": edge_box}]}]))
metadata_args = cinematic_finishing.ffmpeg_metadata_args({"title": "Stage 6F", "channel": "Channel", "language": "ru"})
check("metadata export clears inherited tracks and chapters", "-map_metadata" in metadata_args and "-1" in metadata_args and "-dn" in metadata_args and "artist=Channel" in metadata_args)
check("metadata export uses ISO 639-2 MP4 language", "language=rus" in metadata_args)
try:
    cinematic_finishing.normalize_export_metadata({"language": "not a language"})
except ValueError:
    check("invalid export language is rejected", True)
else:
    check("invalid export language is rejected", False)

with tempfile.TemporaryDirectory(prefix="stage6f-contract-") as tmp:
    root = Path(tmp)
    plan_path, proposal_path, anchors_path = root / "plan.json", root / "proposal.json", root / "anchors.json"
    plan = {"segments": [
        {"source_id": "shot-target", "candidate_id": "shot-target", "source_in": 1, "source_out": 2, "timeline_in": 0, "timeline_out": 1, "crop": {}},
        {"source_id": "shot-context", "candidate_id": "shot-context", "source_in": 2, "source_out": 3, "timeline_in": 1, "timeline_out": 2, "crop": {}},
    ]}
    proposal = {"status": "PROPOSED_DIAGNOSTIC_ONLY_NOT_PRODUCTION_APPROVED", "new_paid_ai_calls_usd": 0,
                "selection": [{"source_id": "shot-target"}, {"source_id": "shot-context"}]}
    anchors = {"segments": [
        {"source_id": "shot-target", "anchor_class": "target_character", "actual_safe_vertical": True, "geometry_safe_crop_coverage": 1,
         "target_identity_detection_coverage": 1, "trajectory": [{"time": 1, "box": {"x": .3, "y": .2, "w": .2, "h": .3}}]},
        {"source_id": "shot-context", "anchor_class": "context_face", "actual_safe_vertical": True, "geometry_safe_crop_coverage": 1,
         "target_identity_detection_coverage": .1, "trajectory": [{"time": 2, "box": {"x": .2, "y": .2, "w": .2, "h": .3}}]},
    ]}
    for path, value in ((plan_path, plan), (proposal_path, proposal), (anchors_path, anchors)):
        path.write_text(json.dumps(value), encoding="utf-8")
    bound = cinematic_stage6f.bind_external_director_plan(plan_path, proposal_path, anchors_path)
    coverage = cinematic.character_coverage_report(bound, [
        {"mode": "crop_dynamic", "anchor_class": "target_character", "target_time_coverage": 1},
        {"mode": "crop_dynamic", "anchor_class": "context_face", "target_time_coverage": 1, "identity_credited": False},
    ])
    check("external plan binds target and context anchors separately", bound["edit_mode"] == "narrative_character_edit" and
          bound["segments"][1]["external_anchor"]["anchor_class"] == "context_face")
    check("context frames never count toward the 80 percent identity gate", coverage["context_frame_seconds"] == 1 and
          coverage["context_frames_identity_credit"] == 0 and coverage["target_presence_status"] == "BLOCKED")
    unknown_coverage = cinematic.character_coverage_report(bound, [
        {"mode": "crop_dynamic", "anchor_class": "target_character", "target_time_coverage": 1},
        {"mode": "crop_dynamic", "anchor_class": "unknown", "target_time_coverage": 1, "identity_credited": False},
    ])
    check("unknown frames are measured separately from target identity", unknown_coverage["unknown_frame_seconds"] == 1 and
          unknown_coverage["target_presence_seconds"] == 1 and unknown_coverage["unknown_frames_identity_credit"] == 0)

    narrative_gate = cinematic.quality_gate({
        "requested_duration": 1.0, "total_duration": 1.0, "source_duration": 3.0,
        "edit_mode": "narrative_character_edit", "external_director": {"status": "bound"},
        "narrative_context_policy": "allow_dialogue_context",
        "narrative_edit_contract": {"version": "narrative-character-edit-6f1-proposed"},
        "segments": [{"source_id": "narrative-shot", "source_in": 0.0, "source_out": 1.0,
                       "timeline_in": 0.0, "timeline_out": 1.0, "transition": {"duration": 0.0}}],
        "captions": {"mode": "off"},
    }, root / "missing-narrative-gate.mp4")
    check("narrative target keeps the strict 80 percent reference without lowering it",
          narrative_gate["narrative_target_identity"]["strict_reference"] == 0.80 and
          "character_presence_target_below_strict_80_reference" in narrative_gate["technical_non_blocking_diagnostics"])

with tempfile.TemporaryDirectory(prefix="stage6f-aac-") as tmp:
    output = Path(tmp) / "aac.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:d=1",
                    "-af", "volume=-12dB", "-c:a", "aac", "-b:a", "192k", "-ac", "2", str(output)], check=True)
    metrics = cinematic._true_peak_metrics(output)
    check("true peak regression measures decoded AAC", metrics.get("status") == "MEASURED" and metrics.get("method") == "ffmpeg ebur128 peak=true")
    check("decoded AAC clipping is reported separately", metrics.get("sample_peak_dbfs") is not None and
          metrics.get("sample_clipping") is False)

if not fails:
    print("ALL PASSED")
sys.exit(1 if fails else 0)
