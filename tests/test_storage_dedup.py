"""Cinematic source deduplication: dry-run, hard links, deletion and safe stats."""
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(tempfile.mkdtemp(prefix="peakcut-source-dedup-"))
os.environ["PEAKCUT_DATA"] = str(DATA)
os.environ["DATABASE_URL"] = ""
sys.path.insert(0, str(ROOT))

from studio import cinematic, storage  # noqa: E402


fails = []


def check(label, condition, detail=""):
    if condition:
        print("PASS", label, detail)
    else:
        print("FAIL", label, detail)
        fails.append(label)


def info():
    return {"duration": 4.0, "has_video": True, "has_audio": True, "audio_streams": [],
            "width": 320, "height": 180}


cinematic.validate_video = lambda _path: info()
payload = (b"same cinematic source\n" * 20000) + b"end\n"
first = DATA / "incoming-one.mkv"
second = DATA / "incoming-two.mp4"
first.write_bytes(payload)
second.write_bytes(payload)

# New jobs consume the upload and share one immutable source inode.
j1 = cinematic.create_job("u_local", first, "one.mkv", {"music_source": "original_audio", "duration": 15})
j2 = cinematic.create_job("u_local", second, "two.mp4", {"music_source": "original_audio", "duration": 15})
r1, r2 = cinematic.get_job("u_local", j1["id"]), cinematic.get_job("u_local", j2["id"])
r1["status"], r2["status"] = "done", "done"
p1, p2 = Path(r1["source_path"]), Path(r2["source_path"])
store = DATA / "users" / "u_local" / "cinematic" / ".sources"
canonical = list(store.glob("*"))
check("new duplicate uploads leave no input copies", not first.exists() and not second.exists())
check("new duplicate jobs keep their original source paths", p1.is_file() and p2.is_file())
check("new duplicate jobs share the same hard-linked inode", os.path.samefile(p1, p2) and len(canonical) == 1)
check("source bytes are fingerprinted in the job", r1.get("source_sha256") == hashlib.sha256(payload).hexdigest())

cinematic.delete_job("u_local", j1["id"])
check("deleting one job keeps the shared source", p2.is_file() and p2.read_bytes() == payload)
cinematic.delete_job("u_local", j2["id"])
check("deleting the last job removes the orphaned canonical source", not p2.exists() and not any(store.glob("*")))

# A legacy pair is deliberately not linked before the migration dry-run.
legacy_root = DATA / "users" / "u_local" / "cinematic"
legacy = []
for index in (1, 2):
    d = legacy_root / f"cin-legacy-{index}"
    d.mkdir(parents=True)
    source = d / "source.mkv"
    source.write_bytes(payload)
    result = d / "result.mp4"
    result.write_bytes(b"finished mp4 bytes" + bytes([index]))
    legacy.append((d, source, hashlib.sha256(result.read_bytes()).hexdigest()))
    (d / "job.json").write_text(json.dumps({"id": d.name, "status": "done", "kind": "cinematic_edit",
                                              "source_path": str(source), "source": {"name": source.name}}), encoding="utf-8")

before_mp4 = [x[2] for x in legacy]
dry = storage.deduplicate_sources(dry_run=True)
check("dry-run reports the duplicate without changing paths", dry["duplicate_count"] == 1 and
      dry["potential_bytes"] == len(payload) and all(x[1].is_file() for x in legacy))
check("dry-run does not create the source store", not store.exists())

applied = storage.deduplicate_sources(dry_run=False)
check("migration creates one canonical source and preserves both paths", applied["changed"] == 2 and
      all(x[1].is_file() for x in legacy) and os.path.samefile(legacy[0][1], legacy[1][1]))
check("migration records source fingerprints", all(json.loads((x[0] / "job.json").read_text(encoding="utf-8")).get("source_sha256") ==
                                                   hashlib.sha256(payload).hexdigest() for x in legacy))
check("migration preserves finished MP4 hashes", before_mp4 == [hashlib.sha256((x[0] / "result.mp4").read_bytes()).hexdigest() for x in legacy])

storage._used["at"] = 0
stats = storage.info(local=False)
check("storage reports physical bytes separately from logical bytes", stats["physical_bytes"] < stats["logical_bytes"] and stats["duplicate_count"] == 1)

# Housekeeping removes only known stale temporary uploads, never analysis caches or fresh work.
tmp = cinematic.config.TMP_DIR
stale_upload = tmp / "uploads" / "up-stale"
stale_upload.mkdir(parents=True)
(stale_upload / "meta.json").write_text("{}", encoding="utf-8")
(stale_upload / "00000.part").write_bytes(b"partial")
stale_incoming = tmp / "cinematic-incoming" / "stale.mkv"
stale_incoming.parent.mkdir(parents=True, exist_ok=True)
stale_incoming.write_bytes(b"abandoned")
fresh_incoming = tmp / "cinematic-incoming" / "fresh.mkv"
fresh_incoming.write_bytes(b"active")
analysis_cache = tmp / "cinematic-music" / "fresh-analysis.wav"
analysis_cache.parent.mkdir(parents=True, exist_ok=True)
analysis_cache.write_bytes(b"keep")
old = 1
for path in (stale_upload / "meta.json", stale_upload / "00000.part", stale_incoming):
    os.utime(path, (old, old))
os.utime(stale_upload, (old, old))
cleaned = storage.cleanup_temporary(now=old + 2 * 24 * 3600)
check("automatic cleanup removes stale temporary files", cleaned["bytes"] >= 18 and not stale_upload.exists() and not stale_incoming.exists())
check("automatic cleanup preserves fresh and analysis files", fresh_incoming.is_file() and analysis_cache.is_file())

print("ALL PASSED" if not fails else f"{len(fails)} FAILED: {fails}")
shutil.rmtree(DATA, ignore_errors=True)
sys.exit(1 if fails else 0)
