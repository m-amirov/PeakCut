"""Local, reviewable publication drafts for validated Cinematic Story exports.

No provider calls, publication actions, rights inference or source reanalysis.
All suggested quotes come from the retained opening dialogue, not the film index.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path

VERSION = "publishing-intelligence-v1"
PACKAGE = "publication-metadata.json"
TEXT = "publication.txt"
COVER = "publication-cover.jpg"
_TITLE_LIMIT = 100
# Conservative metadata-only rejection. Never alter source ASR or captions.
_UNSAFE = re.compile(r"[<>\[\]{}\\/@]|https?\b|\b(?:unk|inaudible|noise|silence)\b|\b\d{5,}\b", re.I)
_PROFANITY = re.compile(r"\b(?:бля\w*|\w*пизд\w*|\w*ху(?:й|я|ю|ем|ев|йн)\w*|(?:за|вы|по|на|от|пере|про|у|раз|об|под|с)?[её]б(?:ать|ал|ан|ёт|ешь|ись|ут)\w*|долбо[её]б\w*|мудак\w*|сука\w*|fuck\w*|shit\w*)\b", re.I)


def _text(value):
    return " ".join(str(value or "").split())


def _safe(value, maximum):
    value = _text(value)
    if not value or len(value) > maximum or _UNSAFE.search(value) or _PROFANITY.search(value):
        return ""
    return value


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _atomic(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def _read(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def opening_quotes(plan, duration):
    """Use complete, retained, early output-timeline phrases only."""
    phrases = (plan.get("retained_dialogue_timeline") or {}).get("phrases") or []
    cutoff = min(9.0, duration * 0.25)
    selected = []
    for segment in plan.get("segments") or []:
        left, right = _number(segment.get("source_in")), _number(segment.get("source_out"))
        if left is not None and right is not None and 0 <= left < right:
            selected.append((left, right))
    selected.sort()
    rows = []
    for phrase in phrases:
        if not isinstance(phrase, dict) or phrase.get("complete") is not True:
            continue
        start, end = _number(phrase.get("start")), _number(phrase.get("end"))
        if start is None or end is None or not 0 <= start < end <= cutoff:
            continue
        if not phrase.get("source_segments") and not phrase.get("source_segment"):
            continue
        left, right = _number(phrase.get("source_s")), _number(phrase.get("source_e"))
        if left is None or right is None or not 0 <= left < right:
            continue
        cursor = left
        for a, b in selected:
            if b <= cursor:
                continue
            if a > cursor + .002:
                break
            cursor = max(cursor, b)
            if cursor >= right - .002:
                break
        if cursor < right - .002:
            continue
        text = _safe(phrase.get("text"), _TITLE_LIMIT - 2)
        if not text or not 3 <= len(text.split()) <= 14 or not text.endswith(("?", "!", ".")):
            continue
        if len(re.findall(r"[А-Яа-яЁё]", text)) < 5:
            continue
        rows.append({"title": f"«{text}»", "origin": "retained_opening_asr_quote",
                     "output_start": round(start, 3), "output_end": round(end, 3),
                     "source_start": _number(phrase.get("source_s")),
                     "source_end": _number(phrase.get("source_e")),
                     "question": text.endswith("?")})
    rows.sort(key=lambda row: (not row["question"], row["output_start"]))
    result, seen = [], set()
    for row in rows:
        key = row["title"].casefold()
        if key not in seen:
            result.append(row)
            seen.add(key)
        if len(result) == 3:
            break
    return result


def draft(plan, options, job, *, asset_sha256, duration, cover=None, license_data=None):
    """Build a draft without inventing film names, character identities or outcomes."""
    requested = options.get("publication_metadata") or {}
    metadata = options.get("export_metadata") or {}
    requested = requested if isinstance(requested, dict) else {}
    metadata = metadata if isinstance(metadata, dict) else {}
    film_title = _safe(requested.get("film_title") or plan.get("film_title"), 120)
    manual_title = _safe(requested.get("title") or metadata.get("title"), _TITLE_LIMIT)
    manual_description = _safe(requested.get("description") or metadata.get("description"), 2000)
    quotes = opening_quotes(plan, duration)
    candidates = ([{"title": manual_title, "origin": "user_metadata"}] if manual_title else []) + quotes
    if not candidates:
        candidates = [{"title": "Кинофрагмент" + (f" — {film_title}" if film_title and len(film_title) <= 84 else ""),
                       "origin": "neutral_fallback_needs_editor"}]
    title = candidates[0]["title"]
    rights = license_data if isinstance(license_data, dict) else {}
    description = manual_description or (f"Фрагмент фильма «{film_title}»." if film_title else "Кинофрагмент с оригинальной сценой.")
    if quotes and not manual_description:
        description += "\n\nРеплика из начала сцены: " + quotes[0]["title"]
    selected_music = job.get("selected_music") or {}
    ncs_music = str(selected_music.get("source_type") or rights.get("source_type") or "").lower() == "ncs_local"
    music_credit = _text(rights.get("attribution"))[:1000] if ncs_music else ""
    if music_credit and music_credit not in description:
        description += "\n\nМузыка:\n" + music_credit
    tags = ["#кино", "#shorts", "#фильмы"]
    if quotes:
        tags.append("#диалог")
    if ncs_music:
        tags.append("#ncs")
    film_tag = "".join(c for c in film_title if c.isalnum())
    if 2 <= len(film_tag) <= 30 and "#" + film_tag.casefold() not in [tag.casefold() for tag in tags]:
        tags.append("#" + film_tag)
    comment = ("Как бы вы ответили на этот вопрос?" if quotes and quotes[0]["question"] else
               "Как вы поняли этот момент?")
    intervals = []
    for row in plan.get("segments") or []:
        a, b = _number(row.get("source_in")), _number(row.get("source_out"))
        if a is not None and b is not None and 0 <= a < b:
            intervals.append([round(a, 6), round(b, 6)])
    source_hash = str(job.get("source_sha256") or "").lower()
    if not re.fullmatch(r"[a-f0-9]{64}", source_hash):
        source_hash = ""
    story_key = (hashlib.sha256(json.dumps([source_hash, intervals], separators=(",", ":")).encode()).hexdigest()
                 if re.fullmatch(r"[a-fA-F0-9]{64}", source_hash) and intervals else None)
    return {"version": VERSION, "status": "PROPOSED_NOT_PUBLISHED", "editorial_review": "REQUIRED",
            "title": title, "title_candidates": candidates[:4], "description": description,
            "hashtags": tags, "pinned_comment": comment, "film_title": film_title,
            "proposed_thumbnail": cover or {"status": "NOT_AVAILABLE"}, "asset": "result.mp4",
            "asset_sha256": asset_sha256, "story_key": story_key, "source_sha256": source_hash,
            "source_intervals": intervals, "output_duration_seconds": round(duration, 6),
            "job_id": str(job.get("id") or ""), "batch_id": options.get("batch_id") or None,
            "batch_index": options.get("batch_index"), "batch_total": options.get("batch_total"),
            "language": "ru", "music": {"title": _text(selected_music.get("title"))[:240],
                                           "artist": _text(selected_music.get("artist"))[:240],
                                           "source_type": _text(selected_music.get("source_type"))[:80],
                                           "credit": music_credit},
            "attribution": _text(metadata.get("attribution") or rights.get("attribution"))[:1000],
            "licensing": {"status": "REVIEW_REQUIRED", "music_license_status": rights.get("status") or "NOT_PROVIDED",
                          "reason": "Music evidence alone does not establish film or publication rights."},
            "platform_variants": {"youtube": {"title": title, "description": description + "\n\n" + " ".join(tags),
                                              "pinned_comment": comment},
                                  "instagram": {"caption": description + "\n\n" + " ".join(tags)},
                                   "tiktok": {"caption": title + " " + " ".join(tags) + ("\n" + music_credit if music_credit else "")}},
            "feedback": {"platform_video_id": None, "published_at": None, "metrics_status": "NOT_COLLECTED"},
            "publication_allowed": False, "new_paid_ai_calls_usd": 0.0,
            "limitations": ["Local opening-ASR suggestions are not semantic spoiler or profanity guarantees.",
                            "Frame ranking measures visual properties, not viewer interest.",
                            "Owner, artistic, rights and publication acceptance remain separate."]}


def select_cover(video, destination, duration, fps=30):
    """Extract at most five exact early CFR frames in one bounded decode."""
    import numpy as np
    from PIL import Image, ImageFilter

    last = max(0, math.ceil(duration * fps) - 1)
    frames = sorted({min(last, int(t * fps)) for t in (0.6, 1.5, 3.0, 5.0, 8.0) if t <= duration * .25})
    if not frames:
        frames = [0]
    with tempfile.TemporaryDirectory(prefix="peakcut-cover-") as temp:
        root = Path(temp)
        expression = "+".join(f"eq(n,{n})" for n in frames)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-threads", "2", "-i", str(video),
                        "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", f"select='{expression}'",
                        "-frames:v", str(len(frames)), "-fps_mode", "passthrough", "-q:v", "2",
                        str(root / "frame-%02d.jpg")], check=True, timeout=30, capture_output=True)
        extracted = sorted(root.glob("frame-*.jpg"))
        if len(extracted) != len(frames):
            raise ValueError("Cover frame extraction count mismatch")
        scored = []
        for index, (frame, path) in enumerate(zip(frames, extracted)):
            with Image.open(path) as image:
                sample = image.convert("L").resize((270, 480))
                # Exclude central subtitle band and extreme edges from scoring.
                sample = sample.crop((25, 30, 245, 235))
                gray = np.asarray(sample, dtype=np.float32)
                mean, contrast = float(gray.mean()), float(gray.std())
                sharpness = float(np.asarray(sample.filter(ImageFilter.FIND_EDGES), dtype=np.float32)[2:-2, 2:-2].mean())
                score = min(1.0, sharpness / 35) + min(1.0, contrast / 60) - abs(mean - 120) / 120
                if mean < 12 or mean > 243 or contrast < 8:
                    continue
                scored.append((score, -index, frame, path))
        if not scored:
            return {"status": "NOT_AVAILABLE", "reason": "no usable early frame"}
        score, _, frame, path = max(scored)
        tmp = destination.with_suffix(".jpg.tmp")
        tmp.write_bytes(path.read_bytes())
        tmp.replace(destination)
        return {"status": "PROPOSED_NOT_REVIEWED", "path": destination.name,
                "output_frame_index": frame, "output_time_seconds": round(frame / fps, 6),
                "sampled_frame_indices": frames, "visual_score": round(score, 4),
                "origin": "final_mp4_early_frame_visual_heuristic",
                "youtube_note": "Select the corresponding frame in the Shorts upload interface."}


def prepare(job_dir, plan, options, job, gate, *, license_data=None):
    """Regenerate sidecars only for the final validated MP4; never modify it."""
    root = Path(job_dir)
    if gate.get("technical_status") != "PASS":
        raise ValueError("Publication draft requires a technically validated result")
    if options.get("product_profile") != "cinematic-story-v3":
        raise ValueError("Publishing Intelligence V1 is scoped to Cinematic Story")
    duration = _number(gate.get("actual_duration")) or _number(plan.get("total_duration"))
    if duration is None or duration <= 0:
        raise ValueError("Missing validated output duration")
    video = root / "result.mp4"
    asset_hash = _sha256(video)
    try:
        cover = select_cover(video, root / COVER, duration)
    except Exception:
        cover = {"status": "NOT_AVAILABLE", "reason": "cover extraction failed"}
    if cover.get("status") != "PROPOSED_NOT_REVIEWED":
        (root / COVER).unlink(missing_ok=True)
    result = draft(plan, options, job, asset_sha256=asset_hash, duration=duration,
                   cover=cover, license_data=license_data)
    youtube = result["platform_variants"]["youtube"]
    text = (f"Заголовок\n{youtube['title']}\n\nОписание\n{youtube['description']}\n\n"
            f"Предложение закреплённого комментария\n{result['pinned_comment']}\n\n"
            "Перед публикацией проверьте текст, видео и права.\n")
    _atomic(root / TEXT, text)
    _atomic(root / PACKAGE, json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Prepare a publication draft from a completed Story job without rerendering")
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--film-title")
    parser.add_argument("--title")
    parser.add_argument("--description")
    args = parser.parse_args()
    root = args.job_dir
    job, plan, gate = (_read(root / name) for name in ("job.json", "edit-plan.json", "quality-gate.json"))
    if job.get("status") != "done":
        parser.error("The saved job must be done")
    options = job.get("effective_options") or job.get("options") or {}
    overrides = {key: value for key, value in (("film_title", args.film_title), ("title", args.title),
                                                   ("description", args.description)) if value is not None}
    options = {**options, "publication_metadata": {**(options.get("publication_metadata") or {}), **overrides}}
    rights = _read(root / "license.json").get("license") or {}
    result = prepare(root, plan, options, job, gate, license_data=rights)
    print(json.dumps({"status": result["status"], "asset_sha256": result["asset_sha256"], "package": PACKAGE}, ensure_ascii=False))


if __name__ == "__main__":
    main()
