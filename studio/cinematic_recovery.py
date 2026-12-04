"""Checkpoint and recovery records for persisted Cinematic jobs.

This module owns only immutable recovery evidence.  Planning, rendering and
provider calls stay in their existing production modules; recovery cannot
silently become a second pipeline.
"""
from __future__ import annotations

import shutil
import time
import uuid
from pathlib import Path
from typing import Callable


SNAPSHOT_FILES = ("job.json", "error.json", "director-budget-report.json", "ai-scene-selection.json",
                  "ai-request-discovery.json", "ai-request-director.json", "global-discovery.json")


def preserve_snapshot(job: dict, write_json: Callable[[Path, object], None], now: Callable[[], float]) -> str:
    """Copy the failed diagnostics before a same-source recovery mutates them."""
    root = Path(str(job.get("dir") or ""))
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime()) + "-" + uuid.uuid4().hex[:6]
    target = root / "recovery-history" / stamp
    target.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in SNAPSHOT_FILES:
        source = root / name
        if source.is_file():
            shutil.copy2(source, target / name)
            copied.append(name)
    write_json(target / "snapshot.json", {"version": "peakcut-recovery-snapshot-1",
                                           "source_sha256": job.get("source_sha256"),
                                           "job_id": job.get("id"), "files": copied,
                                           "created_at": now()})
    return str(target.relative_to(root)).replace("\\", "/")


def recovery_plan(job: dict, snapshot: str, *, resume_ai: bool,
                  director_retry_only: bool = False) -> dict:
    """Describe a local replay/rebuild without authorizing a provider call."""
    return {
        "version": "peakcut-recovery-plan-1",
        "status": "READY_TO_REPLAY_SAVED_RESPONSES" if resume_ai else "READY_TO_REBUILD_FROM_SAVED_ANALYSIS",
        "paid_operations_allowed": False,
        "job_id": job.get("id"), "source_sha256": job.get("source_sha256"),
        "resume_from": "ai_scene_selection" if resume_ai else "saved_analysis",
        "director_retry_only": director_retry_only,
        "discovery_reused": director_retry_only,
        "new_paid_ai_call_made": False,
        "reusable_artifacts": ["scene-analysis.json", "event-analysis.json", "frames/",
                                "dialogue-search.json", "music-analysis.json", "source-provenance.json"],
        "failed_diagnostics_preserved_at": snapshot,
        "note": "Only verified settled responses may be replayed. Missing checkpoints require a separate paid operation.",
    }
