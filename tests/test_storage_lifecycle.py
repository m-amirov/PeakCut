"""Storage lifecycle, hard-link accounting and fail-closed admission checks."""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(tempfile.mkdtemp(prefix="peakcut-storage-lifecycle-"))
os.environ["PEAKCUT_DATA"] = str(DATA)
os.environ["PEAKCUT_STORAGE_FILE"] = str(DATA / "storage.json")
os.environ["DATABASE_URL"] = ""
sys.path.insert(0, str(ROOT))

from studio import cinematic, speech_index, storage  # noqa: E402


fails = []


def check(label, condition):
    if condition:
        print("PASS", label)
    else:
        print("FAIL", label)
        fails.append(label)


def make_job(job_id, status="done"):
    root = DATA / "users" / "u_local" / "cinematic" / job_id
    root.mkdir(parents=True, exist_ok=True)
    job = {"id": job_id, "user": "u_local", "dir": str(root), "status": status,
           "source_path": str(root / "source.mp4")}
    (root / "job.json").write_text(json.dumps(job), encoding="utf-8")
    return root, job


done, job = make_job("cin-lifecycle-done")
(done / "result.mp4").write_bytes(b"final")
(done / "result.candidate-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.mp4").write_bytes(b"candidate")
(done / "result.base.mp4").write_bytes(b"base")
(done / "dialogue-component.wav").write_bytes(b"wav")
(done / "speech-index-stage6e1-full.json").write_text(json.dumps({"status": "complete", "words": [1]}), encoding="utf-8")
(done / "ai-usage.json").write_text(json.dumps({"paid_calls": 0}), encoding="utf-8")
(done / "recovery-history").mkdir()
(done / "recovery-history" / "checkpoint.json").write_text("keep", encoding="utf-8")
(done / "source.mp4").write_bytes(b"source")
protected = []
for relative in ("result-cinematic-story-production-v2.mp4", "result.pre-review.mp4",
                 "result.custom.base.mp4", "result.draft.mp4", "frames/final-review.mp4",
                 "stage6e1-evidence/ai-request-director.json",
                 "source-dialogue-excerpts/speech-index-stage6e1-full.json",
                 "director-input-package/response.tmp"):
    path = done / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"preserve exactly")
    os.utime(path, (1, 1))
    protected.append(path)
expired_frame = done / "frames" / "frame-0001.jpg"
expired_frame.write_bytes(b"regenerable image")
os.utime(expired_frame, (1, 1))
unknown = DATA / "users" / "u_local" / "cinematic" / "cin-unknown"
unknown.mkdir(parents=True)
unknown_candidate = unknown / "result.candidate-eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee.mp4"
unknown_candidate.write_bytes(b"unknown ownership/status")

preview = storage.cleanup_temporary(dry_run=True)
preview_paths = {Path(row["path"]).name for row in preview["candidates"]}
check("preview includes reproducible candidate and stem", {"result.candidate-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.mp4", "dialogue-component.wav"} <= preview_paths)
check("preview excludes final, speech index, ledger and recovery", not ({"result.mp4", "speech-index-stage6e1-full.json", "ai-usage.json", "checkpoint.json"} & preview_paths))
applied = storage.cleanup_temporary()
check("cleanup preserves custom finals, comparison videos, drafts and analysis evidence",
      all(path.read_bytes() == b"preserve exactly" for path in protected))
check("expired diagnostic image is still cleaned", not expired_frame.exists())
check("missing job metadata prevents cleanup", unknown_candidate.exists())
check("apply removes reproducible files", not (done / "result.candidate-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.mp4").exists() and not (done / "dialogue-component.wav").exists())
check("apply preserves final and evidence", (done / "result.mp4").is_file() and (done / "speech-index-stage6e1-full.json").is_file() and
      (done / "ai-usage.json").is_file() and (done / "recovery-history" / "checkpoint.json").is_file())
check("cleanup is idempotent", storage.cleanup_temporary()["files"] == 0)
check("physical reclaim is reported separately from logical bytes", applied["physical_bytes"] <= applied["logical_bytes"])

active, _active_job = make_job("cin-lifecycle-active", status="running")
(active / "result.candidate-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.mp4").write_bytes(b"active")
check("active job artifact is protected", not any(Path(row["path"]).name == "result.candidate-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.mp4"
                                                    for row in storage.cleanup_temporary(dry_run=True)["candidates"]))

# A candidate hard-linked to a kept final has zero physical reclaim even though
# its logical path is removable.
linked, linked_job = make_job("cin-lifecycle-hardlink")
(linked / "result.mp4").write_bytes(b"same inode")
os.link(linked / "result.mp4", linked / "result.candidate-cccccccccccccccccccccccccccccccc.mp4")
linked_preview = storage.cleanup_temporary(dry_run=True)
linked_row = next(row for row in linked_preview["candidates"] if Path(row["path"]).name == "result.candidate-cccccccccccccccccccccccccccccccc.mp4")
check("hard-linked candidate has zero physical reclaim", linked_preview["physical_bytes"] < linked_preview["logical_bytes"] and linked_row["bytes"] > 0)
storage.cleanup_temporary()
check("hard-link target remains after candidate cleanup", (linked / "result.mp4").is_file())

measured, _measured_job = make_job("cin-lifecycle-measured")
(measured / "result.candidate-dddddddddddddddddddddddddddddddd.mp4").write_bytes(b"m" * 10)
real_disk_usage = storage.shutil.disk_usage
usage = iter((SimpleNamespace(total=100, used=90, free=100),
              SimpleNamespace(total=100, used=85, free=105)))
storage.shutil.disk_usage = lambda _path: next(usage)
try:
    measured_cleanup = storage.cleanup_temporary()
finally:
    storage.shutil.disk_usage = real_disk_usage
check("cleanup separates estimated deletion from measured free-space change",
      measured_cleanup["estimated_reclaimed_bytes"] == 10 and
      measured_cleanup["reclaimed_bytes"] == 5 and
      measured_cleanup["free_space_change_bytes"] == 5)

# The source-copy policy removes only PeakCut's internal link and then prunes
# an unreferenced canonical source. The external original is untouched.
source_job, source_job_data = make_job("cin-lifecycle-source")
external = DATA / "external-original.mp4"
external.write_bytes(b"original")
store = DATA / "users" / "u_local" / "cinematic" / ".sources"
store.mkdir(parents=True)
canonical = store / "source-sha.mp4"
os.link(external, canonical)
internal = source_job / "source.mp4"
os.link(canonical, internal)
source_job_data["source_path"] = str(internal)
storage.set_storage_policy(keep_source=False)
storage.cleanup_job_artifacts({**source_job_data, "status": "done"}, "success")
check("minimal source policy removes only internal copy", not internal.exists() and external.exists() and not canonical.exists())
storage.set_storage_policy(keep_source=True)

# Mutable JSON is copied, never hard-linked into another job.
json_source = DATA / "source-analysis.json"
json_dest = DATA / "job-analysis.json"
json_source.write_text('{"value": 1}', encoding="utf-8")
cinematic._hardlink_or_copy(json_source, json_dest)
json_dest.write_text('{"value": 2}', encoding="utf-8")
check("mutable analysis JSON is not shared by hard link", json_source.read_text(encoding="utf-8") == '{"value": 1}')
immutable_dest = DATA / "source-bound-analysis.json"
cinematic._link_source_bound(json_source, immutable_dest)
cinematic._json_write(immutable_dest, {"value": 3})
check("source-bound replacement cannot mutate the shared source", json_source.read_text(encoding="utf-8") == '{"value": 1}')

small = DATA / "small.mp4"
small.write_bytes(b"x")
real_disk_usage = storage.shutil.disk_usage
storage.shutil.disk_usage = lambda _path: SimpleNamespace(total=100, used=99, free=1)
try:
    try:
        storage.ensure_capacity(small)
    except ValueError as exc:
        blocked = "not enough room" in str(exc).lower()
    else:
        blocked = False
finally:
    storage.shutil.disk_usage = real_disk_usage
check("small-space admission fails closed", blocked)

# A bounded index may coexist with a complete source-wide index. The replay
# tool must choose the latter by persisted scope and coverage, not word count
# or a directory name.
from tools.render_active_speaker_vertical import select_full_source_speech_index  # noqa: E402
index_root = DATA / "users" / "u_local" / "cinematic" / "cin-index-selection"
(index_root / "active-speaker-vertical-v1").mkdir(parents=True)
(index_root / "active-speaker-vertical-full-source-v2").mkdir(parents=True)
source_hash = "source-hash"
metadata = {"source_sha256": source_hash, "audio_track_id": "track", "language": "ru",
            "model": {"model_id": "test-model"}, "algorithm_version": "test-algorithm",
            "word_normalisation_version": "test-normalisation", "cache_key": "test-cache"}
(index_root / "active-speaker-vertical-v1" / "speech-index-stage6e1-x.json").write_text(
    json.dumps({"status": "complete", "metadata": metadata, "words": list(range(104)), "intervals": []}),
    encoding="utf-8")
full = {"version": speech_index.INDEX_VERSION, "metadata": metadata,
        "source": {"name": "film.mkv", "duration": 10.0}, "timestamp_space": "source",
        "timeline_mapping": "not_present", "status": "complete",
        "hypotheses": [{"window_id": "full", "source_start": 0.0, "source_end": 10.0,
                        "words": [{"w": "complete", "s": 1.0, "e": 2.0}], "status": "speech_detected"}],
        "intervals": [{"source_start": 0.0, "source_end": 10.0, "status": "speech_detected"}],
        "words": list(range(9959)), "stats": {"hypothesis_count": 1, "interval_count": 1, "word_count": 9959},
        "build": {"status": "complete", "completed_windows": 1, "total_windows": 1, "failures": []},
        "search_scope": "full_source"}
(index_root / "active-speaker-vertical-full-source-v2" / "speech-index-stage6e1-x.json").write_text(
    json.dumps(full), encoding="utf-8")
selected_path, selected_index = select_full_source_speech_index(index_root, source_hash)
check("full-source selector preserves the complete speech index",
      "full-source" in str(selected_path) and selected_index["search_scope"] == "full_source")

job_scratch = done / "result.candidate-ffffffffffffffffffffffffffffffff.mp4"
job_scratch.write_bytes(b"scratch")
storage.cleanup_job_artifacts(job, "success")
check("per-job cleanup protects final variants and evidence",
      not job_scratch.exists() and all(path.read_bytes() == b"preserve exactly" for path in protected))
outside = DATA / "outside-job"
outside.mkdir()
outside_candidate = outside / job_scratch.name
outside_candidate.write_bytes(b"outside")
storage.cleanup_job_artifacts({"dir": str(outside), "status": "done"}, "success")
check("per-job cleanup refuses unowned directories", outside_candidate.exists())

shutil.rmtree(DATA, ignore_errors=True)
sys.exit(1 if fails else 0)
