"""Run the Stage 6E.3 Narrative Director through the normal cinematic job path.

This evidence runner creates a new sibling job from the preserved Stage 6E.2
inputs. It never writes to the Stage 6C.5 output and does not make AI calls.
The renderer remains ``studio.cinematic._run_job``; the script only prepares a
normal saved job so the same path can also be started from the PeakCut UI.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio import cinematic  # noqa: E402


SOURCE_JOB = ROOT / "data/users/u_local/cinematic/cin-eb7789638f9243"
CACHE_JOB = ROOT / "data/users/u_local/cinematic/cin-stage6d-semantic-guy-r46-audit"
OUTPUT = Path(os.getenv(
    "PEAKCUT_STAGE6E3_OUTPUT",
    str(ROOT / "data/users/u_local/cinematic/cin-stage6e3-narrative-guy-r1"),
)).resolve()
REQUESTED_DURATION = float(os.getenv("PEAKCUT_STAGE6E3_DURATION", "30"))


def read_json(path: Path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return default


def copy_tree_with_hardlinks(source: Path, destination: Path) -> None:
    for item in source.rglob("*"):
        target = destination / item.relative_to(source)
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(item, target)
            except OSError:
                shutil.copy2(item, target)


def main() -> int:
    if OUTPUT.exists():
        raise SystemExit(f"Refusing to overwrite existing Stage 6E.3 output: {OUTPUT}")
    source = (SOURCE_JOB / "source.mkv").resolve()
    if not source.is_file() or not (CACHE_JOB / "scene-analysis.json").is_file():
        raise SystemExit("The preserved source or Stage 6E.2 scene cache is missing.")

    OUTPUT.mkdir(parents=True)
    copy_tree_with_hardlinks(CACHE_JOB / "frames", OUTPUT / "frames")
    for path in [CACHE_JOB / "scene-analysis.json", CACHE_JOB / "event-analysis.json",
                 CACHE_JOB / "caption-asr-cache.json", CACHE_JOB / "source-reference.json",
                 *sorted(CACHE_JOB.glob("speech-index-stage6e1-*.json")),
                 *sorted(CACHE_JOB.glob("speech-map-stage6e2-*.json"))]:
        if path.is_file():
            shutil.copy2(path, OUTPUT / path.name)

    old_job = read_json(CACHE_JOB / "job.json", {})
    notes = read_json(CACHE_JOB / "ai-scene-selection.json", {})
    options = cinematic.normalize_options(old_job.get("effective_options") or old_job.get("options") or {})
    options.update({
        "planning_mode": "semantic_director",
        "semantic_director_v3": True,
        "semantic_director_only": True,
        "speech_activity_mode": "speech_specific",
        "duration": REQUESTED_DURATION,
        "edit_mode": "character_edit",
        "ai_scene_selector": True,
        "ai_budget_usd": 0.0,
        "keep_original_dialogue": True,
        "audio_ducking": True,
        "music_track_id": "trk-dc74e59b09b64b",
    })
    options = cinematic.normalize_options(options)
    job = dict(old_job)
    job.update({
        "id": OUTPUT.name,
        "user": "u_local",
        "dir": str(OUTPUT),
        "source_path": str(source),
        "source": cinematic.validate_video(source),
        "options": options,
        "effective_options": options,
        "status": "queued",
        "stage": "Stage 6E.3 queued",
        "progress": 0.0,
        "error": "",
        "repeat": False,
        "rebuild_plan": False,
        "cancel_requested": False,
        "reuse_cached_event_analysis": True,
        "reuse_cached_director_notes": True,
        "cached_director_notes": notes,
        "_dialogue_context_seconds": 8.0,
    })
    (OUTPUT / "job.json").write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
    cinematic._run_job(job)
    summary = {
        "output": str(OUTPUT),
        "status": job.get("status"),
        "stage": job.get("stage"),
        "error": job.get("error", ""),
        "plan_only_gate": str(OUTPUT / "plan-only-gate.json") if (OUTPUT / "plan-only-gate.json").is_file() else None,
        "result": str(OUTPUT / "result.mp4") if (OUTPUT / "result.mp4").is_file() else None,
        "paid_ai_calls": 0,
        "requested_duration": REQUESTED_DURATION,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if job.get("status") == "done" else 2


if __name__ == "__main__":
    raise SystemExit(main())
