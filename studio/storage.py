"""Where PeakCut keeps everything: one folder, which the owner can see, open and move.

Everything PeakCut makes or downloads lives in one folder: the videos, the clips, the recordings, the list of
creators, the database and the speech model. By default that is the "data" folder inside PeakCut's own folder.
It can be moved (to a bigger drive, for instance) from Settings, Storage: the choice is written to storage.json,
and the next time PeakCut starts it moves what is there and carries on from the new place (see config.py; nothing
is moved while PeakCut is running, when files are open)."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import config, load

_used = {"at": 0.0, "bytes": 0, "logical": 0}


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


def cleanup_temporary(now: float | None = None) -> dict:
    """Remove only stale, known temporary upload files; never touch source, clips or analysis caches."""
    now = time.time() if now is None else float(now)
    removed_bytes = 0
    removed_files = 0
    upload_root = config.TMP_DIR / "uploads"
    if upload_root.is_dir():
        for entry in upload_root.iterdir():
            try:
                files = list(entry.rglob("*")) if entry.is_dir() else [entry]
                newest = max([entry.stat().st_mtime] + [x.stat().st_mtime for x in files if x.is_file()])
                if now - newest < 15 * 60:
                    continue
                bytes_before = _size(entry) if entry.is_dir() else entry.stat().st_size
                if entry.is_dir():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
                removed_bytes += bytes_before
                removed_files += len([x for x in files if x.is_file()]) or 1
            except OSError:
                pass
    for name in ("cinematic-incoming", "cinematic-music"):
        folder = config.TMP_DIR / name
        if not folder.is_dir():
            continue
        for path in folder.iterdir():
            try:
                if path.is_file() and now - path.stat().st_mtime >= 24 * 3600:
                    removed_bytes += path.stat().st_size
                    path.unlink()
                    removed_files += 1
            except OSError:
                pass
    if removed_files:
        _used["at"] = 0
    return {"files": removed_files, "bytes": removed_bytes, "gb": round(removed_bytes / 1e9, 3)}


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
    return {"path": str(config.DATA_DIR.resolve()), "drive": drive_of(config.DATA_DIR), "free_gb": round(free, 1),
            "total_gb": round(total, 1), "used_gb": round(physical / 1e9, 2), "physical_bytes": physical,
            "logical_bytes": logical, "logical_gb": round(logical / 1e9, 2), "cache_bytes": _cache_bytes(),
            "cache_gb": round(_cache_bytes() / 1e9, 2), "min_free_gb": load.MIN_FREE_DISK_GB,
            "source": source, "duplicate_count": source["duplicate_count"], "duplicate_bytes": source["duplicate_bytes"],
            "duplicate_gb": source["duplicate_gb"],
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
