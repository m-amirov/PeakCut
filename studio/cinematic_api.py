"""Cinematic and music HTTP routes.

The router keeps upload, music-library and Cinematic job lifecycle endpoints
together while preserving the public server URL and auth gate."""

import json
import os
from pathlib import Path

from fastapi import APIRouter, Body, File, Form, HTTPException, UploadFile

from . import cinematic, config, ctx

router = APIRouter()
# ================================================================ cinematic edit and local music
def _cinematic_upload(file: UploadFile, allowed: set[str]) -> Path:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in allowed:
        raise HTTPException(400, "That file type is not supported here.")
    root = config.TMP_DIR / "cinematic-incoming"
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


@router.get("/api/music")
def music_library(q: str = "", genre: str = "", mood: str = "", favorite: int = 0, min_bpm: float | None = None,
                  max_bpm: float | None = None, min_duration: float | None = None, max_duration: float | None = None):
    try:
        tracks = cinematic.list_music({"q": q[:120], "genre": genre[:40], "mood": mood[:40], "favorite": True if favorite else None,
                                       "min_bpm": min_bpm, "max_bpm": max_bpm, "min_duration": min_duration, "max_duration": max_duration})
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"tracks": tracks,
            "categories": sorted({x for t in cinematic.list_music() for x in (t.get("genres") or [])})}


@router.post("/api/music/import")
def music_import(file: UploadFile = File(...), title: str = Form(""), artist: str = Form(""), genres: str = Form(""), moods: str = Form(""),
                 source_url: str = Form(""), license_type: str = Form(""), license_url: str = Form(""), license_text: str = Form(""),
                 attribution: str = Form(""), allowed_platforms: str = Form(""), license_confirmed: str = Form("false"),
                 content_id_status: str = Form("unknown")):
    path = _cinematic_upload(file, cinematic.MUSIC_EXTS)
    try:
        return cinematic.import_music(path, {"title": title, "artist": artist, "genres": genres, "moods": moods,
                                             "source_url": source_url, "license_type": license_type, "license_url": license_url,
                                             "license_text": license_text, "attribution": attribution,
                                             "allowed_platforms": allowed_platforms, "license_confirmed": license_confirmed.lower() == "true",
                                             "content_id_status": content_id_status})
    except ValueError as e:
        raise HTTPException(400, str(e))
    finally:
        path.unlink(missing_ok=True)


@router.post("/api/music/upload")
def music_upload(file: UploadFile = File(...)):
    path = _cinematic_upload(file, cinematic.MUSIC_EXTS)
    try:
        return cinematic.temp_music(path)
    except ValueError as e:
        raise HTTPException(400, str(e))
    finally:
        path.unlink(missing_ok=True)


@router.post("/api/cinematic/music-preview")
def cinematic_music_preview(body: dict = Body(...)):
    try:
        # The preview belongs to the current public product.  Normalize the
        # same way as upload so stale clients cannot preview removed modes and
        # mistake that response for a valid Story configuration.
        options = cinematic.normalize_options(cinematic.story_product_options(body if isinstance(body, dict) else {}))
        minimum_duration, maximum_duration = cinematic._story_duration_bounds(options)
        music, reason, warnings = cinematic.choose_music(options, options["duration"], record_usage=False)
        if not music:
            return {"status": ("original_audio" if options["music_source"] == "original_audio" else
                                "no_music" if options["music_source"] == "none" else "music_required"),
                    "title": "", "reason": reason, "warnings": warnings}
        decoded = cinematic.verify_music_decode(Path(music["path"]))
        return {"status": "selected", "title": music.get("title") or Path(music["path"]).stem,
                "track_id": music.get("track_id", ""), "duration": decoded.get("duration", 0),
                "segment": {"start": options["music_start_offset"],
                            "end": options["music_start_offset"] + maximum_duration,
                            "min_end": options["music_start_offset"] + minimum_duration,
                            "max_end": options["music_start_offset"] + maximum_duration,
                            "duration_mode": options.get("duration_mode", "fixed")},
                "reason": reason, "warnings": warnings}
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        raise HTTPException(400, str(e))


@router.put("/api/music/{tid}")
def music_edit(tid: str, body: dict = Body(...)):
    try:
        return cinematic.update_music(tid, body)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.post("/api/music/{tid}/analyze")
def music_analyze(tid: str):
    try:
        return cinematic.reanalyze_music(tid)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.delete("/api/music/{tid}")
def music_drop(tid: str, body: dict = Body(...)):
    try:
        return cinematic.delete_music(tid, bool(body.get("confirm")))
    except PermissionError as e:
        raise HTTPException(409, str(e))
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))


@router.get("/api/cinematic/jobs")
def cinematic_jobs():
    return cinematic.list_jobs(ctx.uid())


@router.post("/api/cinematic/signature-preview")
def signature_preview():
    try:
        return cinematic.signature_preview()
    except (OSError, RuntimeError, ValueError) as e:
        raise HTTPException(500, f"Signature preview could not be rendered: {e}")


@router.post("/api/cinematic/upload")
def cinematic_upload_video(video: UploadFile = File(...), options: str = Form("{}")):
    path = _cinematic_upload(video, cinematic.VIDEO_EXTS)
    try:
        try:
            raw = json.loads(options)
        except ValueError:
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        try:
            count = max(1, min(10, int(raw.get("batch_count", 1) or 1)))
        except (TypeError, ValueError):
            raise HTTPException(400, "The number of Cinematic Stories must be a whole number from 1 to 10.")
        if count == 1:
            return cinematic.create_job(ctx.uid(), path, video.filename or "source.mp4",
                                        cinematic.story_product_options(raw))
        batch_id = "batch-" + os.urandom(8).hex()
        ledger_path = config.user_dir(ctx.uid()) / "cinematic" / batch_id / "ai-budget-ledger.json"
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        base = dict(raw)
        base.update({"batch_count": count, "batch_id": batch_id, "batch_total": count,
                     "batch_shared_ledger_path": str(ledger_path)})
        jobs = []
        current_source = path
        for index in range(count):
            item = dict(base)
            item["batch_index"] = index
            try:
                created = cinematic.create_job(ctx.uid(), current_source, video.filename or "source.mp4",
                                               cinematic.story_product_options(item))
            except Exception as exc:  # retain already-created children for independent recovery
                return {"status": "partial", "batch_id": batch_id, "requested_count": count,
                        "created_count": len(jobs), "jobs": jobs, "error": str(exc)[:300]}
            jobs.append(created)
            internal = cinematic.get_job(ctx.uid(), created["id"])
            current_source = Path(str((internal or {}).get("source_store_path") or current_source))
        return {"status": "queued", "batch_id": batch_id, "requested_count": count,
                "created_count": len(jobs), "jobs": jobs}
    except ValueError as e:
        message = str(e)
        if "not enough room" in message.lower() or "almost full" in message.lower():
            raise HTTPException(507, message)
        raise HTTPException(400, message)
    except (RuntimeError, FileNotFoundError) as e:
        raise HTTPException(400, str(e))
    finally:
        path.unlink(missing_ok=True)


def cinematic_or_404(jid: str):
    job = cinematic.get_job(ctx.uid(), jid)
    if not job:
        raise HTTPException(404, "No such cinematic edit.")
    return job


@router.post("/api/cinematic/jobs/{jid}/cancel")
def cinematic_cancel(jid: str):
    try:
        return cinematic.cancel_job(ctx.uid(), jid)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))


@router.delete("/api/cinematic/jobs/{jid}")
def cinematic_delete(jid: str):
    try:
        return cinematic.delete_job(ctx.uid(), jid)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(409, str(e))


@router.post("/api/cinematic/jobs/{jid}/rebuild")
def cinematic_rebuild(jid: str):
    try:
        job = cinematic_or_404(jid)
        options = job.get("effective_options") or job.get("options") or {}
        if options.get("product_profile") != cinematic.STORY_PRODUCT_PROFILE:
            raise ValueError("This is a historical edit. Import its source to create a new Cinematic Story.")
        return cinematic.rebuild(ctx.uid(), jid)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(409, str(e))


@router.post("/api/cinematic/jobs/{jid}/retry-discovery")
def cinematic_retry_discovery(jid: str, body: dict = Body(default={})):
    """Preview or explicitly authorize one paid Story First Discovery."""
    try:
        return cinematic.authorize_paid_discovery_retry(ctx.uid(), jid, body)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(409, str(e))


@router.post("/api/cinematic/jobs/{jid}/resume-batch")
def cinematic_resume_batch(jid: str):
    try:
        job = cinematic_or_404(jid)
        options = job.get("effective_options") or job.get("options") or {}
        if options.get("product_profile") != cinematic.STORY_PRODUCT_PROFILE:
            raise ValueError("This is a historical edit. Import its source to create a new Cinematic Story.")
        return cinematic.resume_batch(ctx.uid(), jid)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(409, str(e))


@router.post("/api/cinematic/jobs/{jid}/agentic-review")
def cinematic_agentic_review(jid: str, body: dict = Body(default={})):
    """Submit output-bound offline review and, when valid, bounded repairs."""
    try:
        return cinematic.resume_agentic_review(ctx.uid(), jid, body)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(409, str(e))


@router.patch("/api/cinematic/jobs/{jid}/budget")
def cinematic_budget_update(jid: str, body: dict = Body(default={} )):
    try:
        if not isinstance(body, dict) or "budget_usd" not in body:
            raise ValueError("budget_usd is required.")
        permission = body.get("permission") if "permission" in body else None
        return cinematic.update_budget(ctx.uid(), jid, body.get("budget_usd"), permission)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.post("/api/cinematic/jobs/{jid}/render")
def cinematic_render_again(jid: str, body: dict = Body(default={})):
    try:
        job = cinematic_or_404(jid)
        options = job.get("effective_options") or job.get("options") or {}
        if options.get("product_profile") != cinematic.STORY_PRODUCT_PROFILE:
            raise ValueError("This is a historical edit. Import its source to create a new Cinematic Story.")
        changes = {key: body[key] for key in ("caption_render_policy", "caption_style", "caption_size", "caption_position",
                                              "caption_color", "caption_highlight_color", "visual_preset",
                                              "effects_intensity_percent", "music_source", "music_track_id",
                                              "music_sync_mode", "music_mood", "music_start_offset")
                   if isinstance(body, dict) and key in body}
        return cinematic.rerender(ctx.uid(), jid, changes)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(409, str(e))
