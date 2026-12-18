"""Codex Video Editor V1 job adapter.

This module is deliberately separate from ``studio.cinematic``.  The latter
is the existing automatic AI Director; Codex Editor jobs only use it for the
source/music stores and deterministic media helpers.  Editorial decisions
are made by a local Codex app-server process and are never silently replaced
by the old Director.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

from . import cinematic, config, ctx, jobs, media

VERSION = "codex-video-editor-v1"
MAX_CLIPS = 6
MIN_DURATION = 30
MAX_DURATION = 60
MAX_REPAIRS = 2
STARTUP_TIMEOUT_SECONDS = 20.0
EVENT_POLL_SECONDS = 0.25
CANCEL_GRACE_SECONDS = 5.0
PROCESS_TERMINATE_TIMEOUT_SECONDS = 2.0
JOB_SAVE_RETRIES = 8
JOB_SAVE_RETRY_DELAY_SECONDS = 0.05
JOB_ROOT_NAME = "codex-editor"
JOB_RE = re.compile(r"^[A-Za-z0-9_-]{8,80}$")
APPROVAL_DECISIONS = {"accept", "acceptForSession", "decline", "cancel"}

_lock = threading.RLock()
_queue: queue.Queue[str] = queue.Queue()
_jobs: dict[tuple[str, str], dict] = {}
_processes: dict[tuple[str, str], dict] = {}
_worker: threading.Thread | None = None

_STAGE_ORDER = ("queued", "source", "analysis", "stories", "edl", "framing", "captions", "music", "render", "review", "complete")
_STAGE_PROGRESS = {name: round(index / (len(_STAGE_ORDER) - 1) * 100, 1)
                   for index, name in enumerate(_STAGE_ORDER)}
_COMMAND_STAGE = {
    "init": "source", "index": "analysis", "scenes": "analysis", "catalog": "stories",
    "story-edit": "stories", "edl": "edl", "validate": "edl", "framing-preview": "framing",
    "framing-approve": "framing", "face-evidence": "framing", "face-trajectory": "framing",
    "caption-proof": "captions", "speech-audit": "captions", "independent-asr": "captions",
    "music-rhythm": "music", "render": "render", "inspect": "review", "review": "review",
    "ffprobe": "review", "decode": "review",
}
_EVENT_EOF = object()


def _now() -> float:
    return time.time()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _write(path: Path, value: object):
    cinematic._json_write(path, value)


def _read(path: Path, default):
    return cinematic._json_read(path, default)


def _job_dir(uid: str, jid: str) -> Path:
    if not JOB_RE.fullmatch(jid):
        raise ValueError("Unknown Codex Video Editor job.")
    return config.user_dir(uid) / JOB_ROOT_NAME / jid


def _job_file(uid: str, jid: str) -> Path:
    return _job_dir(uid, jid) / "job.json"


def _save(job: dict):
    # Multiple app-server event threads and the cancel/approval HTTP handlers
    # can persist one job concurrently.  Serialize the replace-based JSON
    # write so Windows never observes the shared .tmp file half-written.  A
    # concurrent UI read can briefly keep job.json open without delete sharing;
    # retry that transient sharing violation instead of losing the production
    # turn after all of its expensive work has completed.
    with _lock:
        path = Path(job["dir"]) / "job.json"
        for attempt in range(JOB_SAVE_RETRIES):
            try:
                _write(path, job)
                return
            except PermissionError:
                if attempt + 1 >= JOB_SAVE_RETRIES:
                    raise
                time.sleep(JOB_SAVE_RETRY_DELAY_SECONDS * (attempt + 1))


def _public(job: dict) -> dict:
    out = json.loads(json.dumps(job, ensure_ascii=False, default=str))
    out.pop("dir", None)
    out.pop("source_path", None)
    out.pop("workspace", None)
    out.pop("codex_command", None)
    out.pop("pending_approval_request", None)
    pending = job.get("pending_approval")
    out["pending_approval"] = ({"summary": str(pending.get("summary") or "Command/file approval")[:1000]}
                                 if isinstance(pending, dict) else None)
    return out


def _load_job(uid: str, jid: str) -> dict | None:
    key = (uid, jid)
    with _lock:
        if key in _jobs:
            return _jobs[key]
    path = _job_file(uid, jid)
    row = _read(path, None)
    if not isinstance(row, dict) or row.get("id") != jid:
        return None
    row["dir"] = str(path.parent)
    row["user"] = uid
    with _lock:
        _jobs[key] = row
    return row


def _load_all():
    if not config.USERS_DIR.is_dir():
        return
    for user in config.USERS_DIR.iterdir():
        if not user.is_dir():
            continue
        root = user / JOB_ROOT_NAME
        for path in root.glob("*/job.json") if root.is_dir() else ():
            uid, jid = user.name, path.parent.name
            row = _read(path, None)
            if not isinstance(row, dict) or not JOB_RE.fullmatch(jid):
                continue
            row.update(dir=str(path.parent), user=uid, id=jid)
            if row.get("status") in {"queued", "running", "waiting_approval", "cancelling"}:
                previous_status = row.get("status")
                row.update(status="interrupted", stage="Interrupted", error="PeakCut was restarted; resume is available.",
                           recovered_from_status=previous_status, recovered_at=_now(), cancel_requested=False,
                           pending_approval=None, pending_approval_request=None)
                _write(path, row)
            with _lock:
                _jobs[(uid, jid)] = row


def _worker_loop():
    while True:
        jid_key = _queue.get()
        if jid_key is None:
            return
        uid, jid = jid_key.split(":", 1)
        try:
            job = _load_job(uid, jid)
            if job:
                _run_job(job)
        except Exception as exc:  # noqa: BLE001 - persisted for the UI and resume path
            job = _load_job(uid, jid)
            if job:
                _finish(job, "error", "Failed", str(exc))
        finally:
            _queue.task_done()


def start():
    global _worker
    with _lock:
        _load_all()
        if _worker and _worker.is_alive():
            return
        _worker = threading.Thread(target=_worker_loop, name="codex-video-editor", daemon=True)
        _worker.start()


def any_running() -> bool:
    with _lock:
        return any(j.get("status") in {"queued", "running", "waiting_approval", "cancelling"} for j in _jobs.values())


def list_jobs(uid: str) -> list[dict]:
    with _lock:
        rows = [j for (owner, _), j in _jobs.items() if owner == uid]
    rows.sort(key=lambda j: -float(j.get("created") or 0))
    return [_public(x) for x in rows]


def get_job(uid: str, jid: str) -> dict | None:
    row = _load_job(uid, jid)
    return _public(row) if row else None


def _source_row(uid: str, source_id: str) -> tuple[Path, dict] | None:
    if source_id.startswith("cinematic:"):
        wanted = source_id.split(":", 1)[1]
        for row in cinematic._source_records(uid):
            if str(row["job"].get("id")) == wanted:
                meta = row["job"].get("source") or {}
                return row["path"], {"name": meta.get("name") or row["path"].name,
                                      "source_id": source_id, "kind": "cinematic",
                                      "artifact_root": str(row["job"].get("codex_cache_root") or row["path"].parent)}
    if source_id.startswith("job:"):
        wanted = source_id.split(":", 1)[1]
        for row in jobs.all_jobs():
            if row.get("user") != uid or str(row.get("id")) != wanted:
                continue
            path = Path(str(row.get("source_path") or (row.get("source") or {}).get("path") or ""))
            if path.is_file():
                return path, {"name": (row.get("source") or {}).get("name") or path.name,
                              "source_id": source_id, "kind": "video",
                              "artifact_root": str(path.parent)}
    return None


def list_sources(uid: str) -> list[dict]:
    found: dict[str, dict] = {}
    for row in cinematic._source_records(uid):
        path = row["path"]
        source_id = "cinematic:" + str(row["job"].get("id"))
        found[source_id] = _source_public(source_id, path, (row["job"].get("source") or {}).get("name"))
    for row in jobs.all_jobs():
        if row.get("user") != uid:
            continue
        path = Path(str(row.get("source_path") or (row.get("source") or {}).get("path") or ""))
        if path.is_file():
            source_id = "job:" + str(row.get("id"))
            found.setdefault(source_id, _source_public(source_id, path, (row.get("source") or {}).get("name")))
    return sorted(found.values(), key=lambda x: (str(x.get("name") or "").lower(), x["id"]))


def _source_public(source_id: str, path: Path, name: str | None) -> dict:
    result = {"id": source_id, "name": str(name or path.name)[:180], "size": 0, "sha256": "", "duration": 0}
    try:
        result["size"] = path.stat().st_size
        result["sha256"] = _sha256(path)
        info = cinematic.validate_video(path)
        result["duration"] = round(float(info.get("duration") or 0), 3)
    except (OSError, ValueError, RuntimeError):
        result["warning"] = "Source metadata could not be measured yet."
    return result


def music_options() -> list[dict]:
    result = []
    try:
        for track in cinematic.list_music():
            allowed = cinematic._music_automatic_allowed(track)
            public = {k: track.get(k) for k in ("id", "title", "artist", "duration", "genres", "moods", "source_type")}
            public.update(eligible=bool(allowed), exclusion_reason=None if allowed else "license_or_content_id_not_confirmed")
            result.append(public)
    except (OSError, ValueError, RuntimeError):
        pass
    return result


def _codex_executable() -> str:
    configured = str(config.env("PEAKCUT_CODEX_BIN", "")).strip()
    candidates = [configured] if configured else []
    # Prefer the native executable.  On Windows a .cmd shim cannot be passed
    # directly to CreateProcess without going through cmd.exe.
    candidates += ["codex.exe", "codex.cmd", "codex"]
    for candidate in candidates:
        if not candidate:
            continue
        resolved = shutil.which(candidate) or (candidate if Path(candidate).is_file() else "")
        if resolved:
            return resolved
    raise RuntimeError("Installed Codex CLI was not found. Set PEAKCUT_CODEX_BIN or add codex to PATH.")


def _command(executable: str, *args: str) -> list[str]:
    if Path(executable).suffix.lower() in {".cmd", ".bat"}:
        return [os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", executable, *args]
    return [executable, *args]


def adapter_status() -> dict:
    try:
        executable = _codex_executable()
    except RuntimeError as exc:
        return {"available": False, "error": str(exc)}
    version = ""
    try:
        done = subprocess.run(_command(executable, "--version"), capture_output=True, text=True, timeout=10, check=False)
        version = (done.stdout or done.stderr).strip().splitlines()[0][:120]
    except (OSError, subprocess.SubprocessError):
        version = "unknown"
    return {"available": True, "executable": Path(executable).name, "version": version,
            "transport": "app-server/stdio", "authorization": "Codex local session"}


def _validate_options(options: dict) -> dict:
    options = options if isinstance(options, dict) else {}
    try:
        count = int(options.get("count", 1))
        minimum = int(options.get("min_duration", 30))
        maximum = int(options.get("max_duration", 60))
    except (TypeError, ValueError):
        raise ValueError("Count and duration must be whole numbers.")
    if not 1 <= count <= MAX_CLIPS:
        raise ValueError(f"Clip count must be between 1 and {MAX_CLIPS}.")
    if not MIN_DURATION <= minimum <= MAX_DURATION or not MIN_DURATION <= maximum <= MAX_DURATION or minimum > maximum:
        raise ValueError(f"Duration must be a range from {MIN_DURATION} to {MAX_DURATION} seconds.")
    music_source = str(options.get("music_source") or "library")
    if music_source not in {"library", "original_audio", "none"}:
        raise ValueError("Unknown music source.")
    track_id = str(options.get("music_track_id") or "")[:160]
    if music_source == "library":
        tracks = {str(x.get("id")): x for x in cinematic.list_music()}
        if not track_id or track_id not in tracks:
            raise ValueError("Choose a music track from the verified library.")
        if not cinematic._music_automatic_allowed(tracks[track_id]):
            raise ValueError("This track is not eligible for automatic production.")
    return {"count": count, "min_duration": minimum, "max_duration": maximum,
            "music_source": music_source, "music_track_id": track_id,
            "language": str(options.get("language") or "en")[:20],
            "audio_ordinal": max(0, int(options.get("audio_ordinal", 0) or 0))}


def create_job(uid: str, incoming: Path | None, filename: str, source_id: str, options: dict) -> dict:
    normalized = _validate_options(options)
    selected = _source_row(uid, source_id) if source_id else None
    if incoming is None and not selected:
        raise ValueError("Choose a film or upload a video.")
    if incoming is not None and not incoming.is_file():
        raise ValueError("The uploaded video is not available.")
    try:
        source = incoming if incoming is not None else selected[0]
        source_info = cinematic.validate_video(source)
        if float(source_info.get("duration") or 0) < MIN_DURATION:
            raise ValueError("The source film must be at least 30 seconds long.")
        jid = "cde-" + uuid.uuid4().hex[:16]
        root = config.user_dir(uid) / JOB_ROOT_NAME / jid
        production = root / "production"
        # The direct-production `init` command creates its workspace atomically
        # with `exist_ok=False`; keep the job root separate so a fresh job does
        # not make Codex hit WinError 183 before it can create manifest.json.
        root.mkdir(parents=True, exist_ok=False)
        destination = root / (cinematic._clean_name(filename or source.name, "source") or "source.mp4")
        digest, canonical = cinematic._store_source_link(uid, Path(source), destination)
        job = {"id": jid, "user": uid, "dir": str(root), "kind": VERSION, "created": _now(), "updated": _now(),
               "status": "queued", "stage": "Queued", "progress": 0.0, "stage_times": {},
               "progress_source": "queued", "cancel_requested": False, "token_usage": {},
               "started_at": None, "finished_at": None, "error": None, "warnings": [], "logs": [],
               "source": {"name": Path(filename or source.name).name[:180], "size": destination.stat().st_size,
                          "sha256": digest, "duration": round(float(source_info.get("duration") or 0), 3)},
               "source_path": str(destination), "source_artifact_root": str((selected[1].get("artifact_root") if selected else "") or ""),
               "source_preserved": True, "workspace": str(production),
               "options": normalized, "cache_reused": False, "codex_thread_id": None, "codex_turn_id": None,
               "codex_cli_version": adapter_status().get("version", ""), "pending_approval": None,
               "pending_approval_request": None, "repair_count": 0, "outputs": [],
               "technical_acceptance": "NOT_RUN", "artistic_acceptance": "NOT_RUN",
               "semantic_acceptance": "NOT_RUN", "listening_acceptance": "NOT_RUN", "publication_acceptance": "NOT_RUN"}
        _write(root / "request.json", {"version": VERSION, "source_sha256": digest, "options": normalized})
        _save(job)
        with _lock:
            _jobs[(uid, jid)] = job
        _queue.put(f"{uid}:{jid}")
        if incoming and Path(incoming).exists() and not cinematic._same_file(Path(incoming), destination):
            Path(incoming).unlink(missing_ok=True)
        return _public(job)
    except Exception:
        if incoming and Path(incoming).exists() and selected is None:
            # The API owns this temporary upload; do not retain a failed copy.
            Path(incoming).unlink(missing_ok=True)
        raise


def _append_log(job: dict, message: str):
    line = str(message or "").strip()
    if not line:
        return
    job.setdefault("logs", []).append({"at": _now(), "text": line[:2000]})
    job["logs"] = job["logs"][-160:]
    job["updated"] = _now()
    _save(job)


def _set_stage(job: dict, stage: str, progress: float | None = None, progress_source: str | None = None):
    stage = stage or "analysis"
    previous = str(job.get("stage_key") or "")
    if previous == stage:
        if progress is not None and float(progress) > float(job.get("progress") or 0):
            job["progress"] = min(100.0, float(progress))
            job["progress_source"] = progress_source or "app_server_reported_progress"
            job["updated"] = _now()
            _save(job)
        return
    if previous and stage in _STAGE_ORDER and previous in _STAGE_ORDER and _STAGE_ORDER.index(stage) < _STAGE_ORDER.index(previous):
        return
    now = _now()
    if previous:
        row = job.setdefault("stage_times", {}).setdefault(previous, {})
        active_started = float(row.pop("active_started", row.get("started") or now))
        row.setdefault("started", row.get("started") or active_started)
        row["finished"] = now
        row["seconds"] = round(float(row.get("seconds") or 0) + max(0, now - active_started), 3)
    job["stage_key"] = stage
    job["stage"] = stage.replace("_", " ").title()
    if progress is None:
        progress = _STAGE_PROGRESS.get(stage, job.get("progress") or 0)
        progress_source = progress_source or "app_server_stage_milestone"
    else:
        progress_source = progress_source or "app_server_reported_progress"
    job["progress"] = max(float(job.get("progress") or 0), min(100.0, float(progress)))
    job["progress_source"] = progress_source
    row = job.setdefault("stage_times", {}).setdefault(stage, {"started": now})
    row.setdefault("started", now)
    row["active_started"] = now
    job["updated"] = now
    _save(job)


def _stage_from_command(command: str) -> str | None:
    """Map an actual app-server command item, never free-form output text."""
    raw = str(command or "").strip().lower()
    first = re.split(r"\s+", raw, maxsplit=1)[0].strip("\"'")
    executable = re.split(r"[\\/]", first)[-1]
    direct = {"python", "python.exe", "py", "ffmpeg", "ffprobe", "codex", "codex.exe"}
    wrappers = {"pwsh", "pwsh.exe", "powershell", "powershell.exe", "cmd", "cmd.exe"}
    if executable not in direct and executable not in wrappers:
        return None
    if executable in wrappers:
        # app-server reports the actual shell invocation as the command item.
        # Only inspect the structured production module invocation inside that
        # wrapper; do not infer a stage from arbitrary stdout text.
        match = re.search(r"tools[._-]codex_production\s+([a-z0-9_.-]+)", raw)
        if match:
            return _COMMAND_STAGE.get(match.group(1))
        return None
    tokens = re.findall(r"[A-Za-z0-9_.-]+", raw)
    for token in reversed(tokens):
        if token in _COMMAND_STAGE:
            return _COMMAND_STAGE[token]
    return None


def _reported_progress(params: dict, item: dict) -> float | None:
    for owner in (params, item):
        for key in ("progress", "fraction", "completion"):
            value = owner.get(key) if isinstance(owner, dict) else None
            if isinstance(value, (int, float)):
                value = float(value)
                if 0 <= value <= 1:
                    return value * 100
                if 0 <= value <= 100:
                    return value
    return None


def _merge_token_usage(job: dict, usage: dict):
    totals = job.setdefault("token_usage", {})
    aliases = {
        "totalTokens": "total_tokens", "inputTokens": "input_tokens", "outputTokens": "output_tokens",
        "cachedInputTokens": "cached_input_tokens", "cacheWriteInputTokens": "cache_write_input_tokens",
        "reasoningOutputTokens": "reasoning_output_tokens", "modelContextWindow": "model_context_window",
    }

    def merge(values: dict, prefix: str = ""):
        for key, value in values.items():
            if isinstance(value, (int, float)):
                normalized = aliases.get(str(key), str(key))
                totals[f"{prefix}{normalized}"] = value

    for key, value in usage.items():
        if isinstance(value, (int, float)):
            merge({key: value})
        elif isinstance(value, dict):
            merge(value, "last_" if str(key) == "last" else "")


def _prompt(job: dict, repair: dict | None = None, resume: bool = False) -> str:
    root = Path(job["workspace"])
    source = Path(job["source_path"])
    options = job["options"]
    repair_text = ""
    if repair:
        repair_text = (f"\nThis is targeted repair {job.get('repair_count', 0)} of {MAX_REPAIRS} for clip "
                       f"{repair.get('clip_id') or 'the affected clip'}. Preserve all prior revisions and use only "
                       f"the confirmed defect below; do not rerun whole-film analysis.\nDEFECT: {repair['instruction']}\n")
    return f"""You are the editorial authority for PeakCut Codex Video Editor V1.
Read {config.ROOT / 'AGENTS.md'} and the relevant film-production/direct-EDL skill instructions before acting.
Work only in this production workspace: {root}
Source film (read-only): {source}
Source SHA-256: {job['source']['sha256']}

The requested production is {options['count']} standalone MP4 clips, each {options['min_duration']}–{options['max_duration']} seconds.
Music: {options['music_source']} {options.get('music_track_id') or ''}
Language: {options['language']}; source audio ordinal: {options['audio_ordinal']}.
Matching read-only PeakCut source artifacts, if present, are at: {job.get('source_artifact_root') or 'not supplied for an upload'}
Reuse only artifacts whose source SHA-256 exactly matches the source above; otherwise rebuild the missing artifact.

Codex must perform the whole editorial process: inspect the full film, find genuinely distinct cross-episode stories,
author the direct EDL, choose source-bound crops, check captions with independent ASR evidence, choose/align eligible
music, render with the existing detectors, ASR, FFmpeg and Signature V4.4, inspect the actual outputs, and make only
evidence-backed targeted repairs. Use the existing tools/caches; never invoke studio.cinematic's AI Director, invent
transcript words or character identity, pad with repeats, alter the source audio/timeline, or manufacture causality.
Run the local commands with {config.ROOT / '.venv' / 'Scripts' / 'python.exe'} -m tools.codex_production and the requested
--workspace path. The whole-source catalog is required before EDL admission. If no qualifying story, music or framing
evidence exists, preserve the prior artifacts and report BLOCKED rather than weakening a gate.

Write a concise production-summary.json and leave all command outputs/reports in the workspace. Technical, artistic,
listening and publication acceptance are separate: technical MP4 validity may pass while artistic/listening/publication
remain NOT_RUN. Do not upload, publish, merge, edit tracked PeakCut code, change secrets, or use dangerous sandbox/
approval bypass flags. If Codex requests command/file approval, wait for the user-facing approval decision.
{('Resume from existing caches and the saved thread; inspect status first, run init exactly once if the workspace is empty and manifest.json is missing, then continue only the missing stage.' if resume else 'Start with init, then reuse or create local caches, index the source and build the EDL.')}
{repair_text}"""


def _send(proc: dict, message: dict):
    data = (json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8")
    with proc["stdin_lock"]:
        proc["process"].stdin.write(data)
        proc["process"].stdin.flush()


def _approval_event(job: dict, proc: dict, event: dict) -> bool:
    method = str(event.get("method") or "")
    # JSON-RPC request ids may legally be zero; test for presence rather than
    # truthiness so the first approval request is not silently ignored.
    if "id" not in event or event.get("id") is None or "approval" not in method.lower():
        return False
    request_id = event["id"]
    params = event.get("params") or {}
    job["pending_approval"] = {"id": request_id, "method": method,
                                "summary": str(params.get("reason") or params.get("command") or method)[:1000],
                                "cwd": str(params.get("cwd") or "")[:300]}
    proc["approval_id"] = request_id
    proc["approval_event"] = event
    _set_stage(job, "analysis")
    job["status"] = "waiting_approval"
    job["updated"] = _now()
    _save(job)
    # Do not block the stdout reader here.  Codex is already suspended on the
    # JSON-RPC request; the UI approval endpoint sends the response while this
    # reader remains available for cancellation and subsequent events.
    return True


def _handle_event(job: dict, proc: dict, event: dict):
    if not isinstance(event, dict):
        return
    if _approval_event(job, proc, event):
        return
    if "id" in event and "result" in event:
        result = event.get("result") or {}
        if isinstance(result, dict):
            thread = result.get("thread") or {}
            turn = result.get("turn") or {}
            if thread.get("id"):
                job["codex_thread_id"] = thread["id"]
            if turn.get("id"):
                job["codex_turn_id"] = turn["id"]
    method = str(event.get("method") or "")
    params = event.get("params") or {}
    if isinstance(params, dict):
        usage = params.get("usage") or params.get("tokenUsage") or params.get("token_usage")
        if isinstance(usage, dict):
            _merge_token_usage(job, usage)
    if method in {"item/started", "item/completed", "command/started", "command/completed"}:
        item = params.get("item") if isinstance(params, dict) else {}
        item = item if isinstance(item, dict) else {}
        command = item.get("command") or item.get("scriptPath") or item.get("name")
        if not command and isinstance(params, dict):
            command = params.get("command")
        stage = _stage_from_command(str(command or ""))
        if stage:
            reported = _reported_progress(params, item)
            source = "app_server_reported_progress" if reported is not None else "app_server_stage_milestone"
            previous = str(job.get("stage_key") or "")
            if (previous in _STAGE_ORDER and stage in _STAGE_ORDER
                    and _STAGE_ORDER.index(stage) < _STAGE_ORDER.index(previous)):
                # Verification commands can legitimately run after render/music
                # while the saved stage must remain monotonic.  Surface that
                # late work as review instead of leaving the UI on an obsolete
                # earlier stage or trusting free-form command output.
                stage = "review"
                reported = max(float(reported or 0), _STAGE_PROGRESS["review"])
                source = "app_server_late_verification"
            _set_stage(job, stage, reported if method.endswith("completed") else None, source)
    if method.endswith("/completed") or method in {"error", "turn/failed"}:
        _append_log(job, (params.get("message") if isinstance(params, dict) else "") or method)
    if method == "turn/completed":
        turn = params.get("turn") if isinstance(params, dict) else {}
        status = str((turn or {}).get("status") or params.get("status") or "completed")
        proc["turn_status"] = status
        proc["turn_completed"] = True
        proc["turn_succeeded"] = status.lower() in {"completed", "success", "succeeded"}
    if method in {"error", "turn/failed"}:
        proc["error"] = str(params.get("message") or params.get("error") or "Codex turn failed")[:2000]
    job["updated"] = _now()
    _save(job)


def _record_event(job: dict, event: dict):
    with (Path(job["dir"]) / "codex-events.jsonl").open("a", encoding="utf-8") as events:
        events.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")


def _stdout_reader(proc: subprocess.Popen, events: queue.Queue):
    """Keep the blocking pipe read off the turn/cancel controller."""
    try:
        while True:
            raw = proc.stdout.readline()
            if not raw:
                break
            events.put(raw)
    except (OSError, ValueError):
        pass
    finally:
        events.put(_EVENT_EOF)


def _decode_line(raw) -> str:
    return raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)


def _terminate_process(proc: subprocess.Popen):
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=PROCESS_TERMINATE_TIMEOUT_SECONDS)
        return
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        proc.kill()
        proc.wait(timeout=PROCESS_TERMINATE_TIMEOUT_SECONDS)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _run_codex_turn(job: dict, prompt: str, resume: bool = False):
    executable = _codex_executable()
    version = job.get("codex_cli_version") or ""
    if job.get("cancel_requested"):
        raise InterruptedError("Cancelled before Codex execution started.")
    proc = subprocess.Popen(_command(executable, "app-server", "--listen", "stdio://"), cwd=str(config.ROOT),
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    stdout_events: queue.Queue = queue.Queue()
    state = {"process": proc, "stdin_lock": threading.Lock(), "approval_wait": threading.Event(),
             "cancelled": False, "turn_status": "", "turn_completed": False, "turn_succeeded": False,
             "error": None, "event_queue": stdout_events, "stdout_eof": False,
             "cancel_seen_at": None, "interrupt_sent": False}
    key = (job["user"], job["id"])
    with _lock:
        _processes[key] = state
    threading.Thread(target=_stdout_reader, args=(proc, stdout_events), daemon=True).start()
    threading.Thread(target=_read_stderr, args=(job, proc), daemon=True).start()
    request_id = 0

    def request(method: str, params: dict):
        nonlocal request_id
        request_id += 1
        _send(state, {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        return request_id

    def next_event(timeout: float):
        try:
            raw = stdout_events.get(timeout=max(0.0, timeout))
        except queue.Empty:
            return None
        if raw is _EVENT_EOF:
            state["stdout_eof"] = True
            return _EVENT_EOF
        line = _decode_line(raw).strip()
        if not line:
            return None
        try:
            event = json.loads(line)
        except ValueError:
            _append_log(job, line[-1000:])
            return None
        if isinstance(event, dict):
            _record_event(job, event)
            _handle_event(job, state, event)
        return event

    def check_cancel(thread_id: str | None):
        if job.get("cancel_requested"):
            state["cancelled"] = True
        if not state.get("cancelled"):
            return
        if state["cancel_seen_at"] is None:
            state["cancel_seen_at"] = time.monotonic()
        if thread_id and job.get("codex_turn_id") and not state["interrupt_sent"]:
            try:
                request("turn/interrupt", {"threadId": thread_id, "turnId": job["codex_turn_id"]})
            except OSError:
                pass
            state["interrupt_sent"] = True
        if time.monotonic() - state["cancel_seen_at"] >= CANCEL_GRACE_SECONDS:
            raise InterruptedError("Cancelled by the user; app-server produced no further events.")

    try:
        request("initialize", {"clientInfo": {"name": "peakcut", "title": "PeakCut Codex Video Editor", "version": VERSION},
                                "capabilities": {}})
        _send(state, {"jsonrpc": "2.0", "method": "initialized", "params": {}})
        if resume and job.get("codex_thread_id"):
            thread_request_id = request("thread/resume", {"threadId": job["codex_thread_id"]})
        else:
            thread_request_id = request("thread/start", {"cwd": str(config.ROOT), "approvalPolicy": "on-request", "sandbox": "workspace-write"})
        thread_id = None
        deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
        while not thread_id:
            check_cancel(None)
            if proc.poll() is not None:
                raise RuntimeError("Codex app-server exited before returning a thread id.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(f"Codex app-server startup timed out after {STARTUP_TIMEOUT_SECONDS:.1f}s.")
            event = next_event(min(EVENT_POLL_SECONDS, remaining))
            if event is _EVENT_EOF:
                raise RuntimeError("Codex app-server closed stdout before returning a thread id.")
            if not isinstance(event, dict):
                continue
            result = event.get("result") or {}
            if isinstance(result, dict) and (result.get("thread") or {}).get("id"):
                thread_id = result["thread"]["id"]
            if isinstance(result, dict) and result.get("id") and result.get("status") in {"active", "idle", "running"}:
                thread_id = result["id"]
            params = event.get("params") or {}
            if isinstance(params, dict):
                thread_id = thread_id or params.get("threadId") or (params.get("thread") or {}).get("id")
            if event.get("id") == thread_request_id and resume and not thread_id:
                thread_id = job.get("codex_thread_id")
            if thread_id:
                job["codex_thread_id"] = thread_id
                _save(job)
        check_cancel(thread_id)
        request("turn/start", {"threadId": thread_id, "input": [{"type": "text", "text": prompt}]})
        while True:
            check_cancel(thread_id)
            if proc.poll() is not None:
                if state.get("turn_succeeded"):
                    break
                raise RuntimeError("Codex app-server exited without a successful turn/completed event.")
            event = next_event(EVENT_POLL_SECONDS)
            if event is _EVENT_EOF:
                if state.get("turn_succeeded"):
                    break
                raise RuntimeError("Codex app-server closed stdout without a successful turn/completed event.")
            if state.get("error"):
                if state.get("cancelled"):
                    raise InterruptedError("Cancelled by the user; app-server interrupted the turn.")
                raise RuntimeError(state["error"])
            if state.get("turn_completed"):
                if state.get("turn_succeeded"):
                    break
                if state.get("cancelled"):
                    raise InterruptedError("Cancelled by the user; app-server interrupted the turn.")
                raise RuntimeError(f"Codex turn ended with status {state.get('turn_status') or 'unknown'}.")
    finally:
        state["approval_wait"].set()
        _terminate_process(proc)
        with _lock:
            _processes.pop(key, None)
        if version:
            job["codex_cli_version"] = version


def _read_stderr(job: dict, proc: subprocess.Popen):
    try:
        for raw in proc.stderr:
            text = raw.decode("utf-8", "replace").strip()
            if text:
                _append_log(job, text)
    except (OSError, ValueError):
        pass


def _postflight(job: dict):
    workspace = Path(job["workspace"])
    source = Path(job["source_path"])
    outputs = []
    technical_failures = []
    if not source.is_file() or _sha256(source) != job["source"]["sha256"]:
        technical_failures.append("source_changed")
    latest_reports: dict[str, Path] = {}
    for report_path in workspace.glob("renders/*/r*/technical.json"):
        clip = report_path.parent.parent.name
        revision = report_path.parent.name
        match = re.fullmatch(r"r(\d+)", revision)
        if not match:
            continue
        current = latest_reports.get(clip)
        if current is None or int(match.group(1)) > int(current.parent.name[1:]):
            latest_reports[clip] = report_path
    for report_path in sorted(latest_reports.values(), key=lambda path: path.parent.parent.name):
        report = _read(report_path, {})
        result = report_path.parent / "result.mp4"
        if not result.is_file():
            technical_failures.append(f"missing:{result.parent.name}/{result.parent.parent.name}")
            continue
        try:
            technical_status = str(report.get("technical_status") or "NOT_RUN").upper()
            if technical_status != "PASS":
                technical_failures.append(f"technical_status:{result.parent.parent.name}/{result.parent.name}:{technical_status}")
            actual = _sha256(result)
            if actual != str(report.get("output_sha256") or ""):
                technical_failures.append(f"hash:{result.name}")
            probe = media.probe(result)
            if not probe.get("duration") or not probe.get("width"):
                technical_failures.append(f"probe:{result.name}")
            duration = float(probe.get("duration") or 0)
            if duration < float(job["options"]["min_duration"]) - 0.25 or duration > float(job["options"]["max_duration"]) + 0.25:
                technical_failures.append(f"duration:{result.name}:{duration:.3f}")
            decode = subprocess.run(["ffmpeg", "-v", "error", "-i", str(result), "-f", "null", "-"],
                                    capture_output=True, text=True, timeout=900, check=False)
            if decode.returncode:
                technical_failures.append(f"decode:{result.name}")
            outputs.append({"clip": report_path.parent.parent.name, "revision": report_path.parent.name,
                            "name": result.name, "path": str(result), "url": f"/media/codex-editor/{job['id']}/{result.relative_to(Path(job['dir'])).as_posix()}",
                            "sha256": actual, "duration": duration,
                            "technical_status": technical_status,
                            "artistic_status": str(report.get("artistic_status") or report.get("artistic_acceptance") or "NOT_RUN").upper(),
                            "visual_status": report.get("visual_status", "NOT_RUN"),
                            "listening_status": str(report.get("listening_status") or report.get("listening_acceptance") or "NOT_RUN").upper(),
                            "publication_status": str(report.get("publication_status") or report.get("publication_acceptance") or "NOT_RUN").upper(),
                            "semantic_status": str(report.get("semantic_status") or report.get("semantic_acceptance") or "NOT_RUN").upper()})
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            technical_failures.append(f"verify:{result.name}:{exc}")
    job["outputs"] = outputs
    expected = int(job["options"]["count"])
    clip_count = len({x["clip"] for x in outputs})
    if clip_count != expected:
        technical_failures.append(f"expected_{expected}_clips_got_{clip_count}")

    def aggregate(key: str) -> str:
        statuses = [str(x.get(key) or "NOT_RUN").upper() for x in outputs]
        if not statuses or all(status == "NOT_RUN" for status in statuses):
            return "NOT_RUN"
        return "PASS" if len(statuses) == expected and all(status == "PASS" for status in statuses) else "BLOCKED"

    job["technical_acceptance"] = "PASS" if outputs and not technical_failures else "BLOCKED" if technical_failures else "NOT_RUN"
    job["artistic_acceptance"] = aggregate("artistic_status")
    job["semantic_acceptance"] = aggregate("semantic_status")
    job["listening_acceptance"] = aggregate("listening_status")
    job["publication_acceptance"] = aggregate("publication_status")
    job["verification"] = {"ffprobe": "PASS" if outputs and not technical_failures else "BLOCKED",
                            "full_decode": "PASS" if outputs and not technical_failures else "BLOCKED",
                            "current_revisions": {x["clip"]: x["revision"] for x in outputs},
                            "failures": technical_failures}
    job["warnings"] = sorted(set((job.get("warnings") or []) + technical_failures))
    return bool(outputs) and not technical_failures


def _finish(job: dict, status: str, stage: str, error: str | None = None):
    if job.get("stage_key") and status == "done":
        _set_stage(job, "complete")
    elif job.get("stage_key") and status in {"error", "partial"}:
        _set_stage(job, "review")
    finished = _now()
    started = float(job.get("started_at") or 0)
    if started:
        job["elapsed_seconds"] = round(max(0, finished - started), 3)
    job.update(status=status, stage=stage, error=(error or None), finished_at=finished, updated=finished,
               pending_approval=None, pending_approval_request=None)
    _save(job)


def _run_job(job: dict):
    if job.get("status") == "cancelled" or job.get("cancel_requested"):
        if job.get("status") != "cancelled":
            _finish(job, "cancelled", "Cancelled before execution", "Cancelled before Codex started.")
        return
    job.update(status="running", started_at=job.get("started_at") or _now(), error=None, finished_at=None)
    _set_stage(job, "source")
    _save(job)
    repair = job.pop("repair_request", None)
    resume = bool(job.get("codex_thread_id"))
    try:
        _run_codex_turn(job, _prompt(job, repair=repair, resume=resume), resume=resume)
        ok = _postflight(job)
        _finish(job, "done" if ok else "partial", "Complete" if ok else "Technical checks need attention",
                None if ok else "Some requested outputs or technical checks are incomplete.")
    except InterruptedError as exc:
        _finish(job, "cancelled", "Cancelled", str(exc))
    except Exception as exc:  # persisted; resume remains available
        _postflight(job)
        _finish(job, "error", "Failed", str(exc)[:2000])


def cancel_job(uid: str, jid: str) -> dict:
    job = _load_job(uid, jid)
    if not job:
        raise FileNotFoundError(jid)
    if job.get("status") not in {"queued", "running", "waiting_approval"}:
        raise ValueError("Only a running Codex production can be cancelled.")
    job["cancel_requested"] = True
    key = (uid, jid)
    with _lock:
        proc = _processes.get(key)
    if not proc and job.get("status") == "queued":
        _finish(job, "cancelled", "Cancelled before execution", "Cancelled before Codex started.")
        return _public(job)
    job["status"] = "cancelling"
    if proc:
        proc["cancelled"] = True
        pending = job.get("pending_approval")
        if isinstance(pending, dict):
            try:
                _send(proc, {"jsonrpc": "2.0", "id": pending.get("id"),
                             "result": {"decision": "cancel"}})
            except OSError:
                pass
        proc["approval_wait"].set()
    _save(job)
    return _public(job)


def resume_job(uid: str, jid: str) -> dict:
    job = _load_job(uid, jid)
    if not job:
        raise FileNotFoundError(jid)
    if job.get("status") in {"queued", "running", "waiting_approval", "cancelling"}:
        raise ValueError("This Codex production is already active.")
    job.update(status="queued", stage="Queued for safe resume", stage_key="queued",
               progress=0.0, progress_source="resume_restart",
               error=None, cancel_requested=False, finished_at=None, cache_reused=True,
               resume_count=int(job.get("resume_count") or 0) + 1, updated=_now())
    _save(job)
    _queue.put(f"{uid}:{jid}")
    return _public(job)


def approve_job(uid: str, jid: str, decision: str) -> dict:
    if decision not in APPROVAL_DECISIONS:
        raise ValueError("Unknown approval decision.")
    job = _load_job(uid, jid)
    if not job:
        raise FileNotFoundError(jid)
    key = (uid, jid)
    with _lock:
        proc = _processes.get(key)
    if not proc or not job.get("pending_approval"):
        raise ValueError("This job is not waiting for approval.")
    request_id = job["pending_approval"]["id"]
    _send(proc, {"jsonrpc": "2.0", "id": request_id, "result": {"decision": decision}})
    proc["approval_wait"].set()
    job["pending_approval"] = None
    job["pending_approval_request"] = None
    if job.get("status") == "waiting_approval":
        job["status"] = "running"
    job["updated"] = _now()
    _save(job)
    return _public(job)


def repair_job(uid: str, jid: str, instruction: str, clip_id: str = "") -> dict:
    job = _load_job(uid, jid)
    if not job:
        raise FileNotFoundError(jid)
    if job.get("status") not in {"done", "partial", "error", "interrupted"}:
        raise ValueError("Targeted repairs are available after the current turn finishes.")
    if int(job.get("repair_count") or 0) >= MAX_REPAIRS:
        raise ValueError("The bounded repair limit has been reached.")
    text = str(instruction or "").strip()
    if not text or len(text) > 1600:
        raise ValueError("Describe one confirmed defect in 1–1600 characters.")
    job["repair_count"] = int(job.get("repair_count") or 0) + 1
    job["repair_request"] = {"instruction": text, "clip_id": str(clip_id or "")[:120]}
    job.update(status="queued", stage="Queued targeted repair", progress=0.0,
               progress_source="repair_restart", error=None, finished_at=None, updated=_now())
    _save(job)
    _queue.put(f"{uid}:{jid}")
    return _public(job)


def artifact(uid: str, jid: str, relative: str) -> Path:
    job = _load_job(uid, jid)
    if not job:
        raise FileNotFoundError(jid)
    root = Path(job["dir"]).resolve()
    path = (root / relative).resolve()
    if root not in path.parents or path == root or not path.is_file():
        raise FileNotFoundError(relative)
    if path == Path(job["source_path"]).resolve() or path.name in {"codex-events.jsonl", "request.json"}:
        raise FileNotFoundError(relative)
    return path
