"""HTTP API for the standalone Codex Video Editor mode."""

import json
import os
from pathlib import Path

from fastapi import APIRouter, Body, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from . import cinematic, codex_editor, config, ctx

router = APIRouter()


def _upload(file: UploadFile) -> Path:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in cinematic.VIDEO_EXTS:
        raise HTTPException(400, "That file type is not supported here.")
    root = config.TMP_DIR / "codex-editor-incoming"
    root.mkdir(parents=True, exist_ok=True)
    path = root / (os.urandom(10).hex() + ext)
    try:
        with path.open("wb") as out:
            while chunk := file.file.read(4 * 1024 * 1024):
                out.write(chunk)
        return path
    except OSError:
        path.unlink(missing_ok=True)
        raise HTTPException(507, "PeakCut could not save this file.")


@router.get("/api/codex-editor/options")
def options():
    return {"version": codex_editor.VERSION, "limits": {"max_clips": codex_editor.MAX_CLIPS,
            "min_duration": codex_editor.MIN_DURATION, "max_duration": codex_editor.MAX_DURATION},
            "sources": codex_editor.list_sources(ctx.uid()), "music": codex_editor.music_options(),
            "adapter": codex_editor.adapter_status()}


@router.get("/api/codex-editor/jobs")
def jobs_list():
    return {"jobs": codex_editor.list_jobs(ctx.uid())}


@router.get("/api/codex-editor/jobs/{jid}")
def job_detail(jid: str):
    row = codex_editor.get_job(ctx.uid(), jid)
    if not row:
        raise HTTPException(404, "No such Codex Video Editor job.")
    return row


@router.post("/api/codex-editor/jobs")
def job_create(video: UploadFile | None = File(None), source_id: str = Form(""), options: str = Form("{}")):
    incoming = _upload(video) if video and video.filename else None
    try:
        try:
            raw = json.loads(options)
        except (TypeError, ValueError):
            raise HTTPException(400, "The production settings are not valid JSON.")
        if not isinstance(raw, dict):
            raise HTTPException(400, "The production settings must be an object.")
        return codex_editor.create_job(ctx.uid(), incoming, video.filename if video else "", source_id, raw)
    except HTTPException:
        if incoming:
            incoming.unlink(missing_ok=True)
        raise
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        if incoming:
            incoming.unlink(missing_ok=True)
        raise HTTPException(400, str(exc))


@router.post("/api/codex-editor/jobs/{jid}/cancel")
def job_cancel(jid: str):
    try:
        return codex_editor.cancel_job(ctx.uid(), jid)
    except FileNotFoundError:
        raise HTTPException(404, "No such Codex Video Editor job.")
    except ValueError as exc:
        raise HTTPException(409, str(exc))


@router.post("/api/codex-editor/jobs/{jid}/resume")
def job_resume(jid: str):
    try:
        return codex_editor.resume_job(ctx.uid(), jid)
    except FileNotFoundError:
        raise HTTPException(404, "No such Codex Video Editor job.")
    except ValueError as exc:
        raise HTTPException(409, str(exc))


@router.post("/api/codex-editor/jobs/{jid}/approval")
def job_approval(jid: str, body: dict = Body(...)):
    try:
        return codex_editor.approve_job(ctx.uid(), jid, str((body or {}).get("decision") or ""))
    except FileNotFoundError:
        raise HTTPException(404, "No such Codex Video Editor job.")
    except ValueError as exc:
        raise HTTPException(409, str(exc))


@router.post("/api/codex-editor/jobs/{jid}/repair")
def job_repair(jid: str, body: dict = Body(...)):
    body = body if isinstance(body, dict) else {}
    try:
        return codex_editor.repair_job(ctx.uid(), jid, str(body.get("instruction") or ""), str(body.get("clip_id") or ""))
    except FileNotFoundError:
        raise HTTPException(404, "No such Codex Video Editor job.")
    except ValueError as exc:
        raise HTTPException(409, str(exc))


@router.get("/media/codex-editor/{jid}/{relative:path}")
def job_artifact(jid: str, relative: str):
    try:
        path = codex_editor.artifact(ctx.uid(), jid, relative)
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "Artifact not found.")
    media_type = "video/mp4" if path.suffix.lower() == ".mp4" else "application/json" if path.suffix.lower() == ".json" else "application/octet-stream"
    return FileResponse(path, media_type=media_type, headers={"Cache-Control": "private, max-age=300"})
