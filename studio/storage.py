"""Where PeakCut keeps everything: one folder, which the owner can see, open and move.

Everything PeakCut makes or downloads lives in one folder: the videos, the clips, the recordings, the list of
creators, the database and the speech model. By default that is the "data" folder inside PeakCut's own folder.
It can be moved (to a bigger drive, for instance) from Settings, Storage: the choice is written to storage.json,
and the next time PeakCut starts it moves what is there and carries on from the new place (see config.py; nothing
is moved while PeakCut is running, when files are open)."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import config, load

_used = {"at": 0.0, "bytes": 0, "logical": 0}
_breakdown = {"at": 0.0, "categories": []}


def _file_key(path: Path):
    try:
        stat = path.stat()
        return (int(stat.st_dev), int(stat.st_ino))
    except OSError:
        return ("path", str(path.resolve()))


def _size(folder: Path, seen=None) -> int:
    total = 0
    seen = seen if seen is not None else set()
    for root, _dirs, files in os.walk(folder):
        for f in files:
            try:
                path = Path(root) / f
                key = _file_key(path)
                if key in seen:
                    continue
                seen.add(key)
                total += path.stat().st_size
            except OSError:
                pass
    return total


def _logical_size(folder: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(folder):
        for f in files:
            try:
                total += (Path(root) / f).stat().st_size
            except OSError:
                pass
    return total


def _refresh_used():
    seen = set()
    _used.update(at=time.time(), bytes=_size(config.DATA_DIR, seen), logical=_logical_size(config.DATA_DIR))


def used_bytes() -> int:
    """How much physical data PeakCut's folder holds, counting each file ID once."""
    if time.time() - _used["at"] > 60:
        _refresh_used()
    return _used["bytes"]


def logical_used_bytes() -> int:
    if time.time() - _used["at"] > 60:
        _refresh_used()
    return _used["logical"]


def _cache_bytes() -> int:
    seen = set()
    total = _size(config.TMP_DIR, seen)
    total += _size(config.DATA_DIR / "music" / "analysis", seen)
    return total


_ACTIVE_STATUSES = {"queued", "running", "live"}
_SAFE_TEMP_SUFFIXES = {".part", ".tmp", ".ytdl", ".unpacking"}
_CLEANABLE_JOB_STATUSES = {"done", "error", "failed", "cancelled", "interrupted"}
# Only UUID-named scratch renders from the production worker are disposable.
_CANDIDATE_RENDER = re.compile(r"result\.candidate-[0-9a-f]{32}(?:\.candidate-[0-9a-f]{32})?(?:\.base)?\.mp4\Z")
_PROTECTED_JOB_DIRS = {"recovery-history", "director-input-package"}
_DIAGNOSTIC_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _owned_job_root(root: Path) -> bool:
    try:
        parts = root.absolute().relative_to(config.USERS_DIR.absolute()).parts
        return (len(parts) == 3 and parts[1] == "cinematic" and parts[2].startswith("cin-")
                and root.resolve() == config.USERS_DIR.resolve().joinpath(*parts))
    except (OSError, RuntimeError, ValueError):
        return False


def _read_storage_file() -> dict:
    try:
        value = json.loads(config.STORAGE_FILE.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def storage_policy() -> dict:
    """The Storage page policy; it never includes secrets or user media paths beyond the existing folder setting."""
    value = _read_storage_file()
    keep = value.get("cinematic_keep_source")
    if keep is None:
        keep = config.KEEP_SOURCE
    return {"automatic_cleanup": value.get("automatic_cleanup", True) is not False,
            "minimal_storage": value.get("minimal_storage", True) is not False,
            "cinematic_keep_source": bool(keep),
            "source_policy": "keep_for_editing" if bool(keep) else "delete_internal_copy_after_success",
            "source_policy_note": ("The imported source remains available for later editing."
                                    if bool(keep) else
                                    "Only PeakCut's internal copy is removed after success; the original outside PeakCut is never deleted, and a later edit needs that original again.")}


def set_storage_policy(*, keep_source=None, automatic_cleanup=None, minimal_storage=None) -> dict:
    value = _read_storage_file()
    if keep_source is not None:
        value["cinematic_keep_source"] = bool(keep_source)
    if automatic_cleanup is not None:
        value["automatic_cleanup"] = bool(automatic_cleanup)
    if minimal_storage is not None:
        value["minimal_storage"] = bool(minimal_storage)
    config.STORAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = config.STORAGE_FILE.with_suffix(config.STORAGE_FILE.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(config.STORAGE_FILE)
    return storage_policy()


def _job_roots():
    users = [x for x in config.USERS_DIR.iterdir() if x.is_dir()] if config.USERS_DIR.is_dir() else []
    for user in users:
        root = user / "cinematic"
        if not root.is_dir():
            continue
        for job_root in root.iterdir():
            if job_root.is_dir() and _owned_job_root(job_root):
                yield user.name, job_root


def _job_status(root: Path) -> str:
    try:
        value = json.loads((root / "job.json").read_text(encoding="utf-8"))
        return str(value.get("status") or "").lower() if isinstance(value, dict) else ""
    except (OSError, ValueError, TypeError):
        return ""


def _cinematic_active() -> bool:
    try:
        from . import cinematic
        return bool(cinematic.any_running())
    except Exception:  # noqa: BLE001 - storage cleanup must never stop startup
        return True  # Unknown activity is not evidence that shared scratch is idle.


def _path_in_recovery(path: Path, root: Path) -> bool:
    try:
        relative = path.relative_to(root)
        return (bool(_PROTECTED_JOB_DIRS.intersection(part.lower() for part in relative.parts)) or
                path.is_symlink() or path.resolve() != root.resolve() / relative)
    except (OSError, RuntimeError, ValueError):
        return True


def _job_candidate(path: Path, root: Path, status: str, now: float, outcome: str = "") -> str:
    """Return a reason only for a generated, reproducible artifact."""
    if status not in _CLEANABLE_JOB_STATUSES or _path_in_recovery(path, root):
        return ""
    name = path.name.lower()
    suffix = path.suffix.lower()
    if name.startswith("source.") or name.startswith("music-source"):
        return ""
    if suffix == ".mp4":
        # Neither the containing directory nor an arbitrary .pre-/.base.
        # substring is proof that a video is temporary.
        if _CANDIDATE_RENDER.fullmatch(name):
            return "orphan candidate render"
        if name == "result.base.mp4" and status == "done":
            final = path.with_name("result.mp4")
            if final.is_file() and not final.is_symlink() and final.stat().st_size > 0:
                return "caption base render after final output"
        return ""
    if suffix in _SAFE_TEMP_SUFFIXES:
        return "unfinished staging file"
    if status == "done" and suffix == ".wav":
        return "regenerable audio stem after successful render"
    rel = {part.lower() for part in path.relative_to(root).parts}
    if (suffix in _DIAGNOSTIC_IMAGE_SUFFIXES and
            ("frames" in rel or "stage6e1-evidence" in rel or "source-dialogue-excerpts" in rel) and
            now - path.stat().st_mtime >= config.STORAGE_DIAGNOSTICS_TTL_SECONDS):
        return "expired regenerable diagnostic"
    if (status in {"error", "failed", "cancelled", "interrupted"} and suffix == ".wav" and
            now - path.stat().st_mtime >= config.STORAGE_FAILED_ARTIFACT_TTL_SECONDS):
        return "failed-job temporary audio"
    return ""


def _tmp_candidates(now: float, active: bool) -> list[dict]:
    out = []
    if active or not config.TMP_DIR.is_dir():
        return out
    for entry in config.TMP_DIR.iterdir():
        name = entry.name.lower()
        if name in {"runtime"}:
            continue
        if name == "uploads":
            ttl = 15 * 60
        elif name in {"cinematic-incoming", "cinematic-music"}:
            ttl = 24 * 3600
        else:
            ttl = config.STORAGE_DIAGNOSTICS_TTL_SECONDS
        targets = list(entry.iterdir()) if name in {"uploads", "cinematic-incoming", "cinematic-music"} and entry.is_dir() else [entry]
        for target in targets:
            paths = [target] if target.is_file() else [x for x in target.rglob("*") if x.is_file()]
            try:
                newest = max([target.stat().st_mtime] + [x.stat().st_mtime for x in paths])
            except OSError:
                continue
            if now - newest < ttl:
                continue
            for path in paths:
                try:
                    out.append({"path": path, "reason": "stale temporary artifact", "job_id": "", "bytes": path.stat().st_size})
                except OSError:
                    pass
    return out


def _cleanup_candidates(now: float | None = None, outcome: str = "") -> list[dict]:
    now = time.time() if now is None else float(now)
    active = _cinematic_active()
    out = _tmp_candidates(now, active)
    for uid, root in _job_roots():
        status = _job_status(root)
        if status not in _CLEANABLE_JOB_STATUSES:
            continue
        for path in root.rglob("*"):
            try:
                if not path.is_file():
                    continue
                reason = _job_candidate(path, root, status, now, outcome)
                if reason:
                    out.append({"path": path, "reason": reason, "job_id": root.name, "uid": uid, "bytes": path.stat().st_size})
            except (OSError, ValueError):
                pass
    return out


def _cleanup_summary(candidates: list[dict]) -> dict:
    links = {}
    for item in candidates:
        try:
            path = Path(item["path"])
            st = path.stat()
            key = _file_key(path)
            links.setdefault(key, {"size": st.st_size, "links": int(getattr(st, "st_nlink", 1)), "count": 0})["count"] += 1
        except OSError:
            continue
    physical = sum(row["size"] for row in links.values() if row["links"] <= row["count"])
    logical = sum(int(item.get("bytes") or 0) for item in candidates)
    return {"files": len(candidates), "logical_bytes": logical, "logical_gb": round(logical / 1e9, 3),
            "physical_bytes": physical, "physical_gb": round(physical / 1e9, 3),
            "candidates": [{"path": str(item["path"]), "reason": item["reason"], "job_id": item.get("job_id", ""),
                            "bytes": int(item.get("bytes") or 0)} for item in candidates]}


def cleanup_temporary(now: float | None = None, *, dry_run: bool = False, automatic: bool = False) -> dict:
    """Preview/apply only owned, reproducible artifacts; never touch source, finals, AI, ledgers or recovery history."""
    if automatic and not storage_policy()["automatic_cleanup"]:
        return {"files": 0, "bytes": 0, "logical_bytes": 0, "physical_bytes": 0, "gb": 0.0, "skipped": "automatic_cleanup_disabled"}
    candidates = _cleanup_candidates(now)
    summary = _cleanup_summary(candidates)
    result = {**summary, "dry_run": bool(dry_run), "bytes": 0, "gb": 0.0,
              "estimated_reclaimed_bytes": 0, "estimated_reclaimed_gb": 0.0,
              "reclaimed_bytes": 0, "reclaimed_gb": 0.0,
              "free_space_change_bytes": None, "free_space_change_gb": None}
    if dry_run or not candidates:
        result["bytes"] = summary["physical_bytes"]
        result["gb"] = summary["physical_gb"]
        result["estimated_reclaimed_bytes"] = summary["physical_bytes"]
        result["estimated_reclaimed_gb"] = summary["physical_gb"]
        return result
    try:
        before = shutil.disk_usage(config.DATA_DIR).free
    except OSError:
        before = None
    removed = 0
    for item in candidates:
        try:
            path = Path(item["path"])
            if item.get("job_id"):
                root = config.USERS_DIR / item["uid"] / "cinematic" / item["job_id"]
                if (not _owned_job_root(root) or
                        not _job_candidate(path, root, _job_status(root),
                                           time.time() if now is None else float(now))):
                    continue
            elif path.is_symlink() or not path.resolve().is_relative_to(config.TMP_DIR.resolve()):
                continue
            if path.is_file():
                path.unlink()
                removed += 1
        except (OSError, RuntimeError, ValueError):
            pass
    # Empty directories are only the containers of the files just removed;
    # pruning them keeps the old upload/incoming layout from accumulating.
    for folder in sorted({Path(item["path"]).parent for item in candidates}, key=lambda p: len(p.parts), reverse=True):
        try:
            while folder != config.TMP_DIR and folder.is_relative_to(config.TMP_DIR):
                folder.rmdir()
                folder = folder.parent
        except OSError:
            pass
    if removed:
        _used["at"] = 0
        _breakdown["at"] = 0
    try:
        after = shutil.disk_usage(config.DATA_DIR).free
    except OSError:
        after = None
    free_delta = max(0, after - before) if before is not None and after is not None else 0
    # Physical bytes estimate data no longer needed by the files; reclaimed
    # bytes is the measured filesystem free-space change only.
    estimated = summary["physical_bytes"]
    result.update(files=removed, bytes=estimated, gb=round(estimated / 1e9, 3),
                  estimated_reclaimed_bytes=estimated, estimated_reclaimed_gb=round(estimated / 1e9, 3),
                  reclaimed_bytes=free_delta, reclaimed_gb=round(free_delta / 1e9, 3),
                  free_delta_bytes=free_delta, free_space_change_bytes=free_delta,
                  free_space_change_gb=round(free_delta / 1e9, 3),
                  free_before_bytes=before, free_after_bytes=after)
    return result


def cleanup_job_artifacts(job: dict, outcome: str) -> dict:
    """Clean the current job's owned render scratch after success/error/cancel without touching its evidence."""
    policy = storage_policy()
    if not policy["automatic_cleanup"]:
        return {"files": 0, "bytes": 0, "reclaimed_bytes": 0, "skipped": "automatic_cleanup_disabled"}
    root = Path(str(job.get("dir") or ""))
    status = str(job.get("status") or "").lower()
    if (not job.get("dir") or not root.is_dir() or not _owned_job_root(root) or
            status not in _CLEANABLE_JOB_STATUSES or _job_status(root) != status):
        return {"files": 0, "bytes": 0, "reclaimed_bytes": 0}
    now = time.time()
    candidates = []
    for path in root.rglob("*"):
        try:
            if path.is_file():
                reason = _job_candidate(path, root, str(job.get("status") or "").lower(), now, outcome)
                if reason and (outcome == "success" or reason not in {"expired regenerable diagnostic", "failed-job temporary audio"}):
                    candidates.append({"path": path, "reason": reason, "job_id": str(job.get("id") or ""), "bytes": path.stat().st_size})
        except (OSError, ValueError):
            pass
    if outcome == "success" and not policy["minimal_storage"]:
        candidates = [item for item in candidates if item["reason"] in {"unfinished staging file", "orphan candidate render"}]
    summary = _cleanup_summary(candidates)
    if candidates:
        before = shutil.disk_usage(config.DATA_DIR).free
        for item in candidates:
            try:
                path = Path(item["path"])
                if _job_candidate(path, root, _job_status(root), now, outcome):
                    path.unlink()
            except (OSError, RuntimeError, ValueError):
                pass
        _used["at"] = 0
        _breakdown["at"] = 0
        try:
            after = shutil.disk_usage(config.DATA_DIR).free
            reclaimed = max(0, after - before)
        except OSError:
            after, reclaimed = None, 0
    else:
        reclaimed = 0
    if outcome == "success" and not policy["cinematic_keep_source"]:
        source = Path(str(job.get("source_path") or ""))
        try:
            if (_job_status(root) == "done" and source.is_file() and not source.is_symlink() and
                    source.parent.resolve() == root.resolve() and source.name.startswith("source.")):
                source.unlink()
                from . import cinematic
                cinematic._prune_source_store(str(job.get("user") or ""))
        except (OSError, ValueError):
            pass
    estimated = summary["physical_bytes"]
    return {**summary, "files": len(candidates), "bytes": estimated,
            "estimated_reclaimed_bytes": estimated, "estimated_reclaimed_gb": round(estimated / 1e9, 3),
            "reclaimed_bytes": reclaimed, "reclaimed_gb": round(reclaimed / 1e9, 3),
            "free_space_change_bytes": reclaimed, "free_space_change_gb": round(reclaimed / 1e9, 3),
            "free_before_bytes": before if candidates else None,
            "free_after_bytes": after if candidates else None}


def expected_peak_bytes(source_path: Path) -> int:
    """Conservative local estimate: source, decoded audio/analysis and one render, not a media quota."""
    try:
        size = max(1, int(Path(source_path).stat().st_size))
    except OSError:
        size = 1 << 30
    return int(size * 1.75 + 4 * 1e9)


def ensure_capacity(source_path: Path) -> dict:
    expected = expected_peak_bytes(source_path)
    reserve = int(config.STORAGE_FREE_RESERVE_GB * 1e9)
    try:
        free_before = shutil.disk_usage(config.DATA_DIR).free
    except OSError as exc:
        raise ValueError(f"PeakCut could not inspect free space on {drive_of(config.DATA_DIR)}.") from exc
    cleaned = {"files": 0, "bytes": 0}
    if free_before < reserve + expected:
        cleaned = cleanup_temporary(automatic=True)
    try:
        free_after = shutil.disk_usage(config.DATA_DIR).free
    except OSError:
        free_after = free_before
    if free_after < reserve + expected:
        raise ValueError(f"Not enough room on {drive_of(config.DATA_DIR)} for this job: {free_after / 1e9:.1f} GB free, "
                         f"about {expected / 1e9:.1f} GB peak space is expected, and {config.STORAGE_FREE_RESERVE_GB:g} GB must remain free.")
    return {"free_before_bytes": free_before, "free_after_bytes": free_after, "expected_peak_bytes": expected,
            "cleaned": cleaned}


def _category_stats() -> list[dict]:
    if time.time() - _breakdown["at"] <= 60:
        return _breakdown["categories"]
    totals = {}
    seen = {}
    categories = ("final_videos", "sources", "models", "analysis", "temporary", "other")
    for key in categories:
        totals[key] = {"logical": 0, "physical": 0, "files": 0}
        seen[key] = set()
    for root, _dirs, files in os.walk(config.DATA_DIR):
        for name in files:
            path = Path(root) / name
            try:
                size = path.stat().st_size
                rel = path.relative_to(config.DATA_DIR)
                parts = set(rel.parts)
                if "models" in parts:
                    key = "models"
                elif "tmp" in parts or path.suffix.lower() in _SAFE_TEMP_SUFFIXES:
                    key = "temporary"
                elif ".sources" in parts or path.name.lower().startswith("source."):
                    key = "sources"
                elif path.suffix.lower() == ".mp4":
                    key = "final_videos"
                elif "cinematic" in parts and path.suffix.lower() in {".json", ".jpg", ".jpeg", ".png", ".ass", ".srt", ".txt", ".md"}:
                    key = "analysis"
                elif path.suffix.lower() == ".wav":
                    key = "temporary"
                else:
                    key = "other"
                totals[key]["logical"] += size
                totals[key]["files"] += 1
                file_key = _file_key(path)
                if file_key not in seen[key]:
                    seen[key].add(file_key)
                    totals[key]["physical"] += size
            except OSError:
                pass
    labels = {"final_videos": "Final and comparison videos", "sources": "Original sources", "models": "ML models",
              "analysis": "Analysis caches and reports", "temporary": "Temporary and regenerable files", "other": "Other PeakCut data"}
    result = [{"key": key, "label": labels[key], "files": totals[key]["files"], "logical_bytes": totals[key]["logical"],
               "physical_bytes": totals[key]["physical"], "logical_gb": round(totals[key]["logical"] / 1e9, 3),
               "physical_gb": round(totals[key]["physical"] / 1e9, 3)} for key in categories]
    _breakdown.update(at=time.time(), categories=result)
    return result


def deduplicate_sources(dry_run: bool = True, uid: str | None = None) -> dict:
    from . import cinematic
    return cinematic.deduplicate_sources(dry_run=dry_run, uid=uid)


def drive_of(path: Path) -> str:
    p = Path(path).resolve()
    return p.drive or p.anchor or str(p)


def full_message() -> str:
    """What to tell someone when there is no room for a new video: which drive, how much is left, what to do."""
    try:
        free = shutil_free(config.DATA_DIR)
    except OSError:
        free = 0.0
    return (f"The drive PeakCut saves to ({drive_of(config.DATA_DIR)}) is almost full: {free:.1f} GB free, and PeakCut needs "
            f"at least {load.MIN_FREE_DISK_GB:g} GB to make clips safely. Free up some space on that drive, or move "
            f"PeakCut's folder to a bigger drive in Settings, Storage.")


def shutil_free(path: Path) -> float:
    import shutil
    return shutil.disk_usage(path).free / 1e9


def pending() -> str:
    """A new folder that was chosen and takes effect at the next start, or ""."""
    try:
        d = json.loads(config.STORAGE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    p = str(d.get("path") or "")
    return p if p and Path(p).resolve() != config.DATA_DIR.resolve() else ""


def info(local: bool) -> dict:
    import shutil
    try:
        u = shutil.disk_usage(config.DATA_DIR)
        free, total = u.free / 1e9, u.total / 1e9
    except OSError:
        free, total = 0.0, 0.0
    from . import cinematic
    source = cinematic.source_storage_stats()
    physical = used_bytes()
    logical = logical_used_bytes()
    usage = (total - free) / total if total else 0.0
    preview = cleanup_temporary(dry_run=True)
    return {"path": str(config.DATA_DIR.resolve()), "drive": drive_of(config.DATA_DIR), "free_gb": round(free, 1),
            "total_gb": round(total, 1), "used_gb": round(physical / 1e9, 2), "physical_bytes": physical,
            "logical_bytes": logical, "logical_gb": round(logical / 1e9, 2), "cache_bytes": _cache_bytes(),
            "cache_gb": round(_cache_bytes() / 1e9, 2), "min_free_gb": load.MIN_FREE_DISK_GB,
            "source": source, "duplicate_count": source["duplicate_count"], "duplicate_bytes": source["duplicate_bytes"],
            "duplicate_gb": source["duplicate_gb"],
            "warning": usage >= config.STORAGE_WARNING_THRESHOLD,
            "usage_percent": round(usage * 100, 2), "free_reserve_gb": config.STORAGE_FREE_RESERVE_GB,
            "cleanup_threshold": config.STORAGE_CLEANUP_THRESHOLD,
            "regenerable_cache_limit_gb": config.STORAGE_REGENERABLE_CACHE_LIMIT_GB,
            "categories": _category_stats(), "cleanable": preview,
            "policy": storage_policy(), "models_path": str(config.MODELS_DIR.resolve()), "tmp_path": str(config.TMP_DIR.resolve()),
            "full": free < load.MIN_FREE_DISK_GB, "fixed": config.DATA_FROM == "env", "pending": pending(),
            # opening a folder or showing a "choose folder" window only makes sense on the computer PeakCut runs on
            "local": bool(local)}


def open_folder():
    """Show PeakCut's folder in the computer's file manager."""
    p = str(config.DATA_DIR.resolve())
    if sys.platform == "win32":
        os.startfile(p)                                   # noqa: S606 - the owner's own folder, on their own computer
    elif sys.platform == "darwin":
        subprocess.Popen(["open", p])
    else:
        subprocess.Popen(["xdg-open", p])


_PICK = ("import tkinter as tk\nfrom tkinter import filedialog\nr = tk.Tk()\nr.withdraw()\nr.attributes('-topmost', True)\n"
         "print(filedialog.askdirectory(title='Choose where PeakCut keeps its videos and clips') or '')\n")


def pick_folder() -> str:
    """The computer's own "choose a folder" window. Returns the folder, or "" if it was closed or cannot be shown."""
    try:
        r = subprocess.run([sys.executable, "-c", _PICK], capture_output=True, text=True, timeout=600,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired):
        return ""
    out = (r.stdout or "").strip().splitlines()
    return str(Path(out[-1])) if r.returncode == 0 and out and out[-1].strip() else ""


def change(path: str, move: bool = True) -> dict:
    """Choose a new folder. It is checked now (it can be made, written to, and has room) and used from the next
    start; with `move`, what is in the current folder is moved there then."""
    if config.DATA_FROM == "env":
        raise ValueError("The folder is set with PEAKCUT_DATA in the .env file. Change it there, or remove that line to choose it here.")
    raw = str(path or "").strip().strip('"')
    if not raw:
        raise ValueError("Choose a folder.")
    new = Path(os.path.expanduser(raw))
    if not new.is_absolute():
        raise ValueError("Give the whole path of the folder, for example D:\\PeakCut.")
    new, old = new.resolve(), config.DATA_DIR.resolve()
    if new == old:
        raise ValueError("That is the folder PeakCut already uses.")
    if old in new.parents or new in old.parents:
        raise ValueError("Choose a folder that is not inside PeakCut's current folder (or the other way round).")
    try:
        new.mkdir(parents=True, exist_ok=True)
        probe = new / ".peakcut-write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError:
        raise ValueError("PeakCut can't write to that folder. Choose another one, or check the drive is connected.")
    need = used_bytes() / 1e9 if move and drive_of(new) != drive_of(old) else 0.0
    if shutil_free(new) < need + load.MIN_FREE_DISK_GB:
        raise ValueError(f"There isn't enough room there: {shutil_free(new):.1f} GB free, and PeakCut needs about "
                         f"{need + load.MIN_FREE_DISK_GB:.1f} GB.")
    data = {"path": str(new)}
    if move:
        data["move_from"] = str(old)
    tmp = config.STORAGE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(config.STORAGE_FILE)
    return {"path": str(new), "move": bool(move)}


def cancel_change():
    """Forget a chosen folder that has not taken effect yet."""
    if pending():
        if config.DATA_FROM == "chosen":
            config.STORAGE_FILE.write_text(json.dumps({"path": str(config.DATA_DIR.resolve())}, indent=1), encoding="utf-8")
        else:
            config.STORAGE_FILE.unlink(missing_ok=True)
