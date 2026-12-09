"""Local cinematic-edit engine.

This module is deliberately separate from the established highlight pipeline.  It keeps its own small, JSON-backed
job records, uses FFmpeg for media work, and never makes an AI call unless a caller explicitly opts into the bounded
scene-selector.  Music is local-only: there is no catalogue downloader and unknown licence data stays unknown.
"""
from __future__ import annotations

import hashlib
import gc
import json
import math
import os
import queue
import re
import shutil
import subprocess
import threading
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from . import ai_budget, audience_discovery, config, ctx, load, media, story_ranking, editing_profile, signature_captions, visual_editing, visual_finishing
from . import narrative_pacing, signature_captions_v2, signature_captions_v21, publishing_intelligence
from . import (cinematic_contract, cinematic_stage6c, cinematic_stage6d, cinematic_stage6e,
               cinematic_ai, cinematic_audio, cinematic_recovery, cinematic_stage6f, cinematic_finishing,
               cinematic_active_speaker, speech_activity, speech_index, speech_vad, light_uniquization, caption_display)


ANALYZER_VERSION = "cinematic-audio-1"
PLANNER_VERSION = "cinematic-planner-6d"
SEMANTIC_VERSION = cinematic_stage6d.SEMANTIC_VERSION
TIMELINE_VERSION = "cinematic-timeline-1"
AI_DIRECTOR_PROMPT_VERSION = "cinematic-director-compact-3"
AI_DISCOVERY_MAX_EVENTS = 48
AI_DISCOVERY_MAX_IMAGES = 12
AI_DIRECTOR_MAX_IMAGES = 4
AI_DISCOVERY_MAX_TEXT_TOKENS = 12_000
AI_DIRECTOR_MAX_TEXT_TOKENS = 20_000
FPS = 30
DURATION_TOLERANCE = 2 / FPS
STORY_MIN_DURATION_SECONDS = 30.0
STORY_MAX_DURATION_SECONDS = 60.0
STORY_MIN_FRAMES = int(round(STORY_MIN_DURATION_SECONDS * FPS))
STORY_MAX_FRAMES = int(round(STORY_MAX_DURATION_SECONDS * FPS))
STORY_MAX_UNPROVEN_DIALOGUE_GAP_SECONDS = 12.0
FULL_SOURCE_SEMANTIC_CACHE_FILE = "semantic-blocks-source.json"
FULL_SOURCE_SEMANTIC_SCOPE = "full_source_semantic"
# This is an output-evidence floor, not a discovery or Active Speaker search
# limit.  A shorter source fragment cannot provide a stable decoded-face and
# caption/audio-overlap observation in the strict vertical deliverable.
ACTIVE_SPEAKER_MIN_RENDERABLE_INTERVAL = 0.50
_FILTER_COMPLEX_SCRIPT_SUPPORT = None
DIALOGUE_BOUNDARY_RECOVERY_VERSION = "cinematic-dialogue-boundary-recovery-1"
DIALOGUE_BOUNDARY_RECOVERY_MAX_ATTEMPTS = 4
DIALOGUE_BOUNDARY_RECOVERY_MAX_SECONDS = 45.0
DIALOGUE_BOUNDARY_RECOVERY_MAX_MEMORY_BYTES = 256 * 1024 * 1024
DIALOGUE_BOUNDARY_RECOVERY_MAX_CANDIDATES = 24
DIALOGUE_BOUNDARY_RECOVERY_MAX_DIAGNOSTIC_SEGMENTS = 256
DIALOGUE_BOUNDARY_RECOVERY_MAX_DIAGNOSTIC_PHRASES = 64
DIALOGUE_BOUNDARY_RECOVERY_MAX_DIAGNOSTIC_INTERVALS = 256
SOURCE_DIALOGUE_CONTINUITY_GAP = 0.12
STORY_BOUNDED_ASR_ALGORITHM_VERSION = f"{speech_index.ALGORITHM_VERSION}-story-overlap24-stride12-v5-boundary-preserving"
STORY_BOUNDED_ASR_WINDOW_SECONDS = 24.0
STORY_BOUNDED_ASR_STRIDE_SECONDS = 12.0
MUSIC_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg"}
VIDEO_EXTS = {".mp4", ".mkv", ".mov"}
ATMOSPHERE_TAGS = {
    "dramatic": {"cinematic", "dramatic", "orchestral"},
    "dark_cinematic": {"dark", "ambient", "suspense", "electronic"},
    "emotional": {"emotional", "piano", "ambient", "cinematic"},
    "epic": {"epic", "orchestral", "trailer"},
    "natural_film": {"instrumental", "ambient", "cinematic", "natural"},
    "phonk": {"phonk", "action", "electronic"},
}
INTENSITY = {"light": 5.0, "medium": 3.5, "strong": 2.25}
def _semantic_search_limits() -> dict:
    return {
        "wall_clock_seconds": config.CINEMATIC_SOLVER_TIMEOUT_SECONDS,
        "max_states": config.CINEMATIC_SOLVER_MAX_STATES,
        "max_combinations": config.CINEMATIC_SOLVER_MAX_COMBINATIONS,
        "max_memory_bytes": config.CINEMATIC_SOLVER_MAX_MEMORY_BYTES,
        "max_block_options": config.CINEMATIC_SOLVER_MAX_BLOCK_OPTIONS,
        "max_variants_per_block": config.CINEMATIC_SOLVER_MAX_VARIANTS_PER_BLOCK,
    }


STORY_PRODUCT_PROFILE = "cinematic-story-v3"
STORY_PRODUCT_PRESETS = {"natural_cinematic", "dark_cinematic", "film_look", "emotional", "phonk_aura", "off"}

DEFAULT_OPTIONS = {
    "product_profile": "",
    "mirror_video": False,
    "music_source": "auto",
    "music_track_id": "",
    "music_upload_id": "",
    "music_genre": "",
    "music_start_offset": 0.0,
    "atmosphere": "dramatic",
    # Accepted Cinematic Story V2 production profile. Explicit values from a
    # saved job or the UI still win in normalize_options().
    "duration": 45,
    # ``fixed`` is the compatibility default for plans created before the
    # adaptive Story UI. New Story jobs carry an explicit ``adaptive`` marker.
    "duration_mode": "fixed",
    "duration_min_seconds": STORY_MIN_DURATION_SECONDS,
    "duration_max_seconds": STORY_MAX_DURATION_SECONDS,
    "effects_intensity": "medium",
    "visual_preset": "natural_cinematic",
    "effects_intensity_percent": 25,
    "effect_color_grading": True,
    "effect_micro_zoom": True,
    "effect_vignette": True,
    "effect_film_grain": False,
    "effect_music_accents": True,
    "effect_transitions": True,
    "beat_sync": True,
    "dynamic_zoom": True,
    "color_grading": True,
    "smart_reframe": True,
    "smooth_transitions": True,
    "speed_ramp": False,
    "keep_original_dialogue": True,
    "audio_ducking": True,
    "target_platform": "local",
    # AI is opt-in.  ``cached`` is an explicit no-call mode and never falls
    # back to a local plan when a compatible source-bound answer is missing.
    "ai_mode": "disabled",
    "ai_scene_selector": False,
    "planning_mode": "stage6c5",
    "semantic_director_v3": False,
    "semantic_director_only": False,
    "ai_director_required": False,
    "edit_focus": "auto",
    "edit_focus_text": "",
    "ai_model": "google/gemini-3.1-flash-lite",
    "edit_mode": "cinematic_story",
    "narrative_context_policy": "strict_target_only",
    "export_metadata": {},
    "publication_metadata": {},
    "discovery_model": "google/gemini-3.1-flash-lite",
    "director_model": "google/gemini-3.1-pro-preview",
    # The public Cinematic Story default is $0.20.  A zero budget remains an
    # explicit opt-in for fully local generation and is preserved by parsing.
    "director_budget_usd": 0.20,
    "director_budget_permission": False,
    "director_retry_attempts": 3,
    "ai_output_token_limit": 2048,
    "ai_discovery_output_token_limit": 1024,
    "ai_director_output_token_limit": 2048,
    "batch_count": 1,
    "batch_id": "",
    "batch_index": 0,
    "batch_total": 1,
    "batch_excluded_source_intervals": [],
    "batch_shared_ledger_path": "",
    "caption_mode": "all_dialogue",
    # Internal display-policy marker.  New public Story options preserve the
    # recognized profanity; historical saved options keep the old filter.
    "caption_display_policy": "legacy_censored",
    "caption_render_policy": signature_captions.LEGACY,
    "profile_editing_policy": editing_profile.LEGACY_POLICY,
    "visual_editing_policy": visual_editing.LEGACY,
    "caption_style": "cinematic",
    "caption_language": "ru",
    "caption_size": 104,
    "caption_position": "bottom",
    "caption_color": "FFF8EE",
    "caption_highlight_color": "FFD27A",
    "audio_mode": "dialogue_music",
    "audio_language": "",
    "audio_track_index": -1,
    "speech_activity_mode": "legacy_energy",
    "speech_volume_db": 0.0,
    "music_volume_db": -5.5,
    "ducking_depth_db": 6.0,
    "ducking_attack_ms": 80,
    "ducking_release_ms": 350,
    "target_character": "",
    "target_reference_times": [],
    "target_reference_shot_ids": [],
    "transition_style": "auto",
}
ALLOWED_ATMOSPHERES = set(ATMOSPHERE_TAGS)
ALLOWED_INTENSITY = set(INTENSITY)
EDIT_FOCUS = {"auto", "character", "event", "emotional", "action"}
EDIT_MODES = {"cinematic_story", "character_edit", "narrative_character_edit", "action_edit", "emotional_edit", "phonk_aura"}
STORY_VISUAL_SUBJECT_ROLES = {"speaking_subject", "listener_reaction", "narrative_context", "action_or_object"}
CAPTION_MODES = {"off", "dialogue_only", "key_dialogue", "all_dialogue"}
CAPTION_STYLES = {"cinematic", "aura_phonk", "dynamic", "movie_original"}
CAPTION_POSITIONS = {"top", "middle", "bottom"}
AUDIO_MODES = {"music_only", "dialogue_intro_music", "music_key_dialogue", "dialogue_music", "original_audio"}
TRANSITION_STYLES = {"auto", "hard_cut", "selective_crossfade"}
STRICT_VERTICAL_MODES = {"crop_dynamic", "crop_static", "speaker_vertical"}
CAPTION_LANGUAGES = {"en", "ru", "ar"}
PACING_PROFILES = {
    "cinematic_story": {"name": "Cinematic", "min": 2.0, "max": 5.0, "target": 3.3},
    "character_edit": {"name": "Character", "min": 2.0, "max": 5.5, "target": 3.5},
    "narrative_character_edit": {"name": "Narrative Character", "min": 2.0, "max": 5.5, "target": 3.5},
    "emotional_edit": {"name": "Emotional", "min": 3.0, "max": 6.0, "target": 4.5},
    "action_edit": {"name": "Action", "min": 0.8, "max": 2.5, "target": 1.45},
    "phonk_aura": {"name": "Phonk / Aura", "min": 0.5, "max": 2.0, "target": 1.1},
}
_HEX = re.compile(r"^[0-9A-Fa-f]{6}$")
_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _is_character_edit(value) -> bool:
    mode = value.get("edit_mode") if isinstance(value, dict) else value
    return str(mode or "") in {"character_edit", "narrative_character_edit"}


def _is_narrative_character_edit(value) -> bool:
    mode = value.get("edit_mode") if isinstance(value, dict) else value
    return str(mode or "") == "narrative_character_edit"


def _is_active_speaker_vertical_story(value) -> bool:
    """Return the explicit strict Active Speaker Story compatibility mode."""
    mode = value.get("edit_mode") if isinstance(value, dict) else value
    return str(mode or "") == "cinematic_story" and bool(
        value.get("_active_speaker_vertical_enforced") if isinstance(value, dict) else False)


def _is_adaptive_story(value) -> bool:
    """Return true only for newly created Cinematic Story adaptive plans."""
    return bool(isinstance(value, dict) and
                value.get("product_profile") == STORY_PRODUCT_PROFILE and
                value.get("edit_mode") == "cinematic_story" and
                str(value.get("duration_mode") or "fixed").lower() == "adaptive")


def _story_duration_bounds(options: dict) -> tuple[float, float]:
    minimum = max(1.0, float(options.get("duration_min_seconds") or STORY_MIN_DURATION_SECONDS))
    maximum = max(minimum, float(options.get("duration_max_seconds") or STORY_MAX_DURATION_SECONDS))
    return minimum, maximum


def _story_candidate_search_args(options: dict) -> tuple[float | None, dict]:
    if _is_adaptive_story(options):
        minimum, maximum = _story_duration_bounds(options)
        return None, {"min_duration": minimum, "max_duration": maximum}
    return float(options.get("duration") or 45), {}


def _story_ai_candidate_search_args(options: dict, semantic_blocks: list[dict] | None = None) -> tuple[float | None, dict, float]:
    """Map Story output bounds to source bounds used by Discovery/Director.

    The local planner applies Light Uniquization before solving.  AI must see
    the same source-time candidate scope, while the public adaptive contract
    remains an output range of 30--60 seconds.
    """
    duration, bounds = _story_candidate_search_args(options)
    speed = 1.0
    if (options.get("product_profile") == STORY_PRODUCT_PROFILE and
            options.get("edit_mode") == "cinematic_story"):
        speed = light_uniquization.choose_story_speed(
            semantic_blocks or [], batch_index=int(options.get("batch_index") or 0))
        if duration is not None:
            duration *= speed
        else:
            bounds = {key: float(value) * speed for key, value in bounds.items()}
    return duration, bounds, speed


def _should_search_full_story_dialogue(options: dict, job: dict | None,
                                       source_info: dict, dialogue: list[dict] | None,
                                       *, full_story_search: bool = False) -> bool:
    """Decide whether Story content analysis needs the canonical source speech.

    Output audio and caption policy are deliberately absent from this gate.
    ``music_only`` suppresses original sound in the render, but it does not
    make the source semantically silent.
    """
    return bool(options.get("edit_mode") == "cinematic_story"
                and not _is_active_speaker_vertical_story(options)
                and source_info.get("has_audio")
                and (full_story_search or not dialogue))


def _local_story_fallback(ai_notes: dict | None) -> dict:
    """Keep the AI outcome while explicitly switching the planner to LOCAL_PLAN."""
    failure = dict(ai_notes) if isinstance(ai_notes, dict) else {
        "status": "blocked", "error": "AI Director did not return a usable response."
    }
    result = dict(failure)
    result.update({
        "status": "available",
        "plan_source": "LOCAL_PLAN",
        "director_response_status": "LOCAL_PLAN",
        "usable_edit_plan_status": "LOCAL_PLAN",
        "ai_director_usable": False,
        "ai_failure_or_unavailable": failure,
        "paid_ai_calls": 0,
        "new_paid_ai_calls": 0,
        "new_paid_ai_calls_usd": 0.0,
        "cost_note": "Local plan selected; no additional provider request was made.",
    })
    return result


def _generation_status(finish_reason) -> str:
    """Normalize provider completion metadata before response validation."""
    return "TRUNCATED" if str(finish_reason or "").strip().lower() in {
        "length", "max_tokens", "incomplete"
    } else "COMPLETE"


def _local_character_identity_proof(options: dict | None, ai_notes: dict | None = None) -> bool:
    """Require indexed multi-view target evidence before a Character fallback."""
    options = options if isinstance(options, dict) else {}
    notes = ai_notes if isinstance(ai_notes, dict) else {}
    reference = notes.get("target_subject_reference") or options.get("_cached_target_subject_reference")
    discovery = notes.get("global_discovery") or options.get("_cached_global_discovery")
    if not isinstance(reference, dict) or not isinstance(discovery, dict):
        return False
    reference_shots = {str(value) for value in reference.get("source_shot_ids") or [] if str(value)}
    candidate_shots = {str(value) for value in discovery.get("candidate_shot_ids") or [] if str(value)}
    try:
        confirmed_count = int(discovery.get("confirmed_candidate_count") or 0)
    except (TypeError, ValueError):
        confirmed_count = 0
    return bool(
        str(discovery.get("status") or "").lower() in {"ready", "available"}
        and len(reference_shots) >= 3
        and len(candidate_shots) >= 3
        and confirmed_count >= 3
        and notes.get("identity_track_evidence", True)
    )


def _local_story_fallback_allowed(options: dict, ai_notes: dict | None = None) -> bool:
    """Return true when the mode has a safe local planner and AI is optional."""
    if not isinstance(options, dict) or _is_active_speaker_vertical_story(options):
        return False
    if options.get("semantic_director_only") or options.get("ai_director_required"):
        return False
    mode = str(options.get("edit_mode") or "")
    if mode in {"cinematic_story", "action_edit", "emotional_edit", "phonk_aura"}:
        return True
    if mode in {"character_edit", "narrative_character_edit"}:
        return _local_character_identity_proof(options, ai_notes)
    return False


def _active_short_draft(plan: dict | None) -> bool:
    return bool(isinstance(plan, dict) and plan.get("active_speaker_vertical_required") and
                plan.get("allow_short_active_draft"))


def _target_identity_required(options: dict | None, semantic_notes: dict | None = None,
                             target_character: str = "") -> bool:
    """Keep detector-heavy identity evidence on the planning path only when it is needed."""
    if _is_active_speaker_vertical_story(options):
        return True
    if _is_character_edit(options):
        return True
    if str(target_character or "").strip():
        return True
    if isinstance(semantic_notes, dict):
        return bool(semantic_notes.get("target_subject_reference") or
                    semantic_notes.get("global_discovery") or
                    semantic_notes.get("target_character"))
    return False


def _prepare_planning_inputs(scenes: list[dict], events: list[dict], options: dict,
                             semantic_notes: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Release detector payloads before ordinary story planning.

    The complete source analysis remains persisted on disk.  Strict character
    planning still receives the detector evidence it needs; ordinary story
    planning does not need to retain hundreds of megabytes of face-track
    observations while building a source-bound timeline.
    """
    target_character = str(options.get("target_character") or options.get("edit_focus_text") or "")
    if _target_identity_required(options, semantic_notes, target_character):
        return scenes, events
    for row in events or []:
        if isinstance(row, dict):
            row.pop("subject_tracks", None)
    for row in scenes or []:
        if isinstance(row, dict):
            row.pop("subject_detections", None)
            row.pop("target_subject_evidence", None)
    return scenes, events


# Narrative Character Edit deliberately has a separate, proposed contract.  It
# must never lower the established Strict Character Montage 80% threshold.
NARRATIVE_PROPOSED_CONTRACT_VERSION = "narrative-character-edit-6f2-proposed"
NARRATIVE_PROPOSED_TARGET_SHARE = 0.60
NARRATIVE_PROPOSED_CONTEXT_SHARE = 0.40

MUSIC_DIR = config.DATA_DIR / "music"
MUSIC_FILES = MUSIC_DIR / "tracks"
MUSIC_ANALYSIS = MUSIC_DIR / "analysis"
MUSIC_INDEX = MUSIC_DIR / "library.json"
TEMP_MUSIC = config.TMP_DIR / "cinematic-music"
FACE_MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"
FACE_RECOGNITION_MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_recognition_sface_2021dec.onnx"
for _d in (MUSIC_DIR, MUSIC_FILES, MUSIC_ANALYSIS, TEMP_MUSIC):
    _d.mkdir(parents=True, exist_ok=True)

_lock = threading.RLock()
_jobs: dict[str, dict] = {}
_queue: queue.Queue[str] = queue.Queue()
_started = False
_yunet_lock = threading.Lock()
_yunet = None
_sface_lock = threading.Lock()
_sface = None


class Cancelled(RuntimeError):
    pass


class MusicRequired(RuntimeError):
    """The requested Auto edit cannot start without a confirmed music track."""

    pass


class InsufficientSuitableFootage(RuntimeError):
    """The approved, content-compatible source pool cannot satisfy the requested duration."""

    def __init__(self, message: str, diagnostics: dict | None = None):
        super().__init__(message)
        self.diagnostics = diagnostics if isinstance(diagnostics, dict) else {}


def _transition_from_segment(segment: dict, index: int) -> float:
    """Return the incoming overlap owned by a segment in the saved timeline."""
    if index <= 0:
        return 0.0
    try:
        return max(0.0, float((segment.get("transition") or {}).get("duration") or 0.0))
    except (AttributeError, TypeError, ValueError):
        return 0.0


def _timeline_duration(segments: list[dict]) -> float:
    """Measure visible timeline duration using the same overlap definition everywhere."""
    total = 0.0
    for index, segment in enumerate(segments or []):
        try:
            span = max(0.0, float(segment["timeline_out"]) - float(segment["timeline_in"]))
        except (KeyError, TypeError, ValueError):
            continue
        total += span - _transition_from_segment(segment, index)
    return max(0.0, total)


def _duration_fields(plan: dict) -> tuple[float, float, float]:
    requested = float(plan.get("requested_duration") or plan.get("total_duration") or 0)
    planned = float(plan.get("total_duration") or 0)
    timeline = _timeline_duration(plan.get("segments") or [])
    return requested, planned, timeline


def _now() -> float:
    return time.time()


def _json_write(path: Path, value: object):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def _json_read(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return default


def _clean_name(value: str, default: str = "file") -> str:
    name = Path(str(value or default)).name
    return _SAFE.sub("_", name)[:140] or default


def _id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{6,80}", str(value or "")):
        raise ValueError("Unknown cinematic item.")
    return str(value)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


SOURCE_STORE = ".sources"
_source_lock = threading.RLock()


def _source_store(uid: str) -> Path:
    return config.user_dir(uid) / "cinematic" / SOURCE_STORE


def _file_id(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return int(stat.st_dev), int(stat.st_ino)


def _same_file(left: Path, right: Path) -> bool:
    try:
        return os.path.samefile(left, right)
    except (FileNotFoundError, OSError):
        try:
            return _file_id(left) == _file_id(right)
        except OSError:
            return False


def _source_records(uid: str | None = None):
    users = [config.user_dir(uid)] if uid else [x for x in config.USERS_DIR.iterdir() if x.is_dir()]
    for user_dir in users:
        root = user_dir / "cinematic"
        if not root.is_dir():
            continue
        for job_file in root.glob("*/job.json"):
            data = _json_read(job_file, {})
            if not isinstance(data, dict) or not data.get("id"):
                continue
            source = Path(str(data.get("source_path") or ""))
            try:
                if not source.is_file() or source.parent.resolve() != job_file.parent.resolve():
                    continue
            except OSError:
                continue
            yield {"uid": user_dir.name, "job_file": job_file, "job": data, "path": source}


def _find_canonical(uid: str, digest: str, size: int) -> Path | None:
    store = _source_store(uid)
    if not store.is_dir():
        return None
    for candidate in sorted(store.glob(digest + ".*")):
        try:
            if candidate.is_file() and candidate.stat().st_size == size and _sha256(candidate) == digest:
                return candidate
        except OSError:
            continue
    return None


def _atomic_hardlink_replace(target: Path, source: Path):
    """Replace one path with a verified hard link without exposing a partial path."""
    temp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.linktmp")
    try:
        os.link(source, temp)
        if not _same_file(temp, source):
            raise OSError("NTFS file ID verification failed for the new hard link")
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def _new_canonical(uid: str, digest: str, suffix: str, anchor: Path) -> Path:
    store = _source_store(uid)
    store.mkdir(parents=True, exist_ok=True)
    existing = _find_canonical(uid, digest, anchor.stat().st_size)
    if existing:
        return existing
    canonical = store / f"{digest}{suffix.lower()}"
    temp = store / f".{digest}.{uuid.uuid4().hex}.linktmp"
    try:
        os.link(anchor, temp)
        if not _same_file(temp, anchor):
            raise OSError("NTFS file ID verification failed for the canonical source")
        os.replace(temp, canonical)
        return canonical
    finally:
        temp.unlink(missing_ok=True)


def _legacy_match(uid: str, digest: str, size: int, incoming: Path) -> Path | None:
    for row in _source_records(uid):
        candidate = row["path"]
        try:
            if _same_file(candidate, incoming):
                continue
            if candidate.stat().st_size == size and _sha256(candidate) == digest:
                return candidate
        except OSError:
            continue
    return None


def _store_source_link(uid: str, incoming: Path, destination: Path) -> tuple[str, Path]:
    """Put an upload into the per-user source store and link the job path to it."""
    incoming = Path(incoming)
    destination = Path(destination)
    digest = _sha256(incoming)
    size = incoming.stat().st_size
    suffix = incoming.suffix.lower() or ".bin"
    canonical = _find_canonical(uid, digest, size)
    created_canonical = False
    moved_to_store = False
    try:
        if canonical is None:
            legacy = _legacy_match(uid, digest, size, incoming)
            if legacy is not None:
                canonical = _new_canonical(uid, digest, legacy.suffix, legacy)
                created_canonical = True
            else:
                store = _source_store(uid)
                store.mkdir(parents=True, exist_ok=True)
                canonical = store / f"{digest}{suffix}"
                staged = store / f".{digest}.{uuid.uuid4().hex}.incoming"
                os.replace(incoming, staged)
                moved_to_store = True
                if _sha256(staged) != digest or staged.stat().st_size != size:
                    raise OSError("Source fingerprint changed while it was being stored")
                os.replace(staged, canonical)
                created_canonical = True
        elif _sha256(canonical) != digest or canonical.stat().st_size != size:
            raise OSError("The saved source failed SHA-256 verification")
        _atomic_hardlink_replace(destination, canonical)
        if incoming.exists() and not _same_file(incoming, canonical):
            incoming.unlink()
        return digest, canonical
    except Exception:
        if destination.is_file() and canonical and _same_file(destination, canonical):
            destination.unlink(missing_ok=True)
        if created_canonical and canonical and canonical.is_file():
            try:
                if canonical.stat().st_nlink <= 1:
                    if moved_to_store and not incoming.exists():
                        os.replace(canonical, incoming)
                    else:
                        canonical.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def source_dedup_plan(uid: str | None = None) -> dict:
    """Hash job sources and report only byte-confirmed duplicate physical files."""
    groups = {}
    for row in _source_records(uid):
        path = row["path"]
        try:
            size = path.stat().st_size
            digest = _sha256(path)
            key = (row["uid"], digest, size)
            groups.setdefault(key, []).append({"uid": row["uid"], "job_file": str(row["job_file"]),
                                               "job_id": str(row["job"].get("id") or ""), "path": str(path),
                                               "file_id": _file_id(path)})
        except OSError:
            continue
    rows = []
    duplicate_count = 0
    potential_bytes = 0
    for (uid_value, digest, size), paths in sorted(groups.items()):
        unique = {item["file_id"] for item in paths}
        extra = max(0, len(unique) - 1)
        duplicate_count += extra
        potential_bytes += extra * size
        rows.append({"uid": uid_value, "sha256": digest, "bytes": size, "paths": [{**item, "file_id": list(item["file_id"])} for item in paths],
                     "physical_copies": len(unique), "duplicate_count": extra})
    return {"version": 1, "uid": uid or "all", "groups": rows, "source_count": sum(len(x["paths"]) for x in rows),
            "duplicate_count": duplicate_count, "potential_bytes": potential_bytes,
            "potential_gb": round(potential_bytes / 1e9, 3)}


def _prune_source_store(uid: str):
    store = _source_store(uid)
    if not store.is_dir():
        return
    managed_sources = []
    for row in _source_records(uid):
        path = row.get("path")
        if isinstance(path, Path) and path.is_file():
            managed_sources.append(path)
    for path in store.iterdir():
        try:
            # Link counts also include an original outside PeakCut.  Remove
            # only the managed canonical entry when no PeakCut job references
            # its file ID; never remove that outside original.
            referenced = any(_same_file(path, source) for source in managed_sources)
            if path.is_file() and not referenced:
                path.unlink()
        except OSError:
            pass
    try:
        store.rmdir()
    except OSError:
        pass


def deduplicate_sources(dry_run: bool = True, uid: str | None = None) -> dict:
    """Migrate legacy cinematic sources to verified hard links; dry-run is the default."""
    with _source_lock:
        plan = source_dedup_plan(uid)
        result = {**plan, "dry_run": bool(dry_run), "changed": 0, "canonical_created": 0}
        if dry_run:
            return result
        for group in plan["groups"]:
            paths = [Path(item["path"]) for item in group["paths"]]
            anchor = next((path for path in paths if path.is_file()), None)
            if anchor is None:
                continue
            canonical = _find_canonical(group["paths"][0]["uid"], group["sha256"], group["bytes"])
            if canonical is None:
                canonical = _new_canonical(group["paths"][0]["uid"], group["sha256"], anchor.suffix, anchor)
                result["canonical_created"] += 1
                result["changed"] += 1
            for item in group["paths"]:
                path = Path(item["path"])
                if not path.is_file() or _sha256(path) != group["sha256"]:
                    raise OSError(f"Source changed during deduplication: {path}")
                if not _same_file(path, canonical):
                    _atomic_hardlink_replace(path, canonical)
                    result["changed"] += 1
                job_file = Path(item["job_file"])
                data = _json_read(job_file, {})
                if isinstance(data, dict):
                    data["source_sha256"] = group["sha256"]
                    _json_write(job_file, data)
                    loaded = _jobs.get(str(data.get("id") or item["job_id"]))
                    if loaded:
                        loaded["source_sha256"] = group["sha256"]
        return result


def source_storage_stats(uid: str | None = None) -> dict:
    users = [config.user_dir(uid)] if uid else [x for x in config.USERS_DIR.iterdir() if x.is_dir()]
    canonical_bytes = logical_bytes = duplicate_bytes = duplicate_count = refs = 0
    canonical_count = 0
    for user_dir in users:
        store = user_dir / "cinematic" / SOURCE_STORE
        if not store.is_dir():
            continue
        for path in store.iterdir():
            try:
                if not path.is_file():
                    continue
                size = path.stat().st_size
                count = max(0, int(path.stat().st_nlink) - 1)
                canonical_count += 1
                canonical_bytes += size
                refs += count
                logical_bytes += size * count
                duplicate_count += max(0, count - 1)
                duplicate_bytes += size * max(0, count - 1)
            except OSError:
                pass
    return {"canonical_count": canonical_count, "source_physical_bytes": canonical_bytes,
            "source_logical_bytes": logical_bytes, "source_reference_count": refs,
            "duplicate_count": duplicate_count, "duplicate_bytes": duplicate_bytes,
            "duplicate_gb": round(duplicate_bytes / 1e9, 3)}


def _probe(path: Path) -> dict:
    try:
        raw = media.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)], timeout=120)
        data = json.loads(raw)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"FFprobe could not read this file: {str(e)[:180]}") from e
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    audio = audio_streams[0] if audio_streams else None
    try:
        duration = float((data.get("format") or {}).get("duration") or video and video.get("duration") or 0)
    except (TypeError, ValueError):
        duration = 0.0
    if duration <= 0:
        raise ValueError("This file has no usable duration.")
    tracks = []
    for ordinal, stream in enumerate(audio_streams):
        tags = stream.get("tags") or {}
        tracks.append({"audio_ordinal": ordinal, "index": stream.get("index"),
                       "language": str(tags.get("language") or "").lower(),
                       "title": str(tags.get("title") or tags.get("handler_name") or "")[:160],
                       "channels": int(stream.get("channels") or 0),
                       "codec": str(stream.get("codec_name") or ""),
                       "duration": cinematic_contract.stream_duration(stream),
                       "start_time": stream.get("start_time"),
                       "disposition": dict(stream.get("disposition") or {})})
    return {"duration": duration, "has_video": bool(video), "has_audio": bool(audio),
            "width": int(video.get("width") or 0) if video else 0,
            "height": int(video.get("height") or 0) if video else 0,
            "video_frames": int(video.get("nb_frames") or 0) if video else 0,
            "audio_codec": audio.get("codec_name", "") if audio else "",
            "video_duration": cinematic_contract.stream_duration(video),
            "audio_duration": cinematic_contract.stream_duration(audio),
            "sample_aspect_ratio": video.get("sample_aspect_ratio") if video else None,
            "audio_streams": tracks}


def story_product_options(options: dict | None) -> dict:
    """Single public Story profile; historical jobs retain their settings."""
    raw = options if isinstance(options, dict) else {}
    preset = str(raw.get("visual_preset") or "natural_cinematic")
    if preset not in STORY_PRODUCT_PRESETS:
        preset = "natural_cinematic"
    choice = {key: raw[key] for key in ("duration", "duration_mode", "music_track_id", "director_budget_usd",
                                        "director_budget_permission", "ai_mode", "batch_count",
                                        "batch_id", "batch_index", "batch_total",
                                        "batch_excluded_source_intervals", "batch_shared_ledger_path",
                                        "caption_style", "caption_color", "caption_highlight_color",
                                        "caption_display_policy",
                                        "caption_size", "caption_position", "effects_intensity_percent",
                                        "audio_mode", "audio_track_index", "speech_volume_db", "music_volume_db",
                                        "ducking_depth_db", "ducking_attack_ms", "ducking_release_ms")
              if key in raw}
    requested_budget = raw["director_budget_usd"] if "director_budget_usd" in raw else 0.20
    # Historical callers that did not expose a budget still get the public
    # Story+AI profile.  The current UI sends the budget explicitly, so its
    # $0.00 local-only choice is preserved.
    requested_ai_mode = raw.get("ai_mode") if "director_budget_usd" in raw else None
    choice.update({
        "product_profile": STORY_PRODUCT_PROFILE, "mirror_video": True,
        "duration_mode": str(raw.get("duration_mode") or "adaptive").strip().lower(),
        "duration_min_seconds": STORY_MIN_DURATION_SECONDS,
        "duration_max_seconds": STORY_MAX_DURATION_SECONDS,
        "edit_mode": "cinematic_story", "planning_mode": "stage6c5",
        "semantic_director_v3": False, "semantic_director_only": False,
        "ai_director_required": False, "ai_mode": requested_ai_mode or "enabled", "ai_scene_selector": True,
        # Preserve an explicitly entered amount, including 0.00.  The old
        # literal here silently discarded every UI value except the default.
        "director_budget_usd": requested_budget,
        "director_budget_permission": raw.get("director_budget_permission") is True,
        "director_retry_attempts": 1, "edit_focus": "auto", "edit_focus_text": "",
        "ai_director_output_token_limit": raw.get("ai_director_output_token_limit", 4096),
        "narrative_context_policy": "allow_dialogue_context",
        # Existing neutral internal scoring profile. The conversation and AI
        # choose content; the user does not choose a theme.
        "atmosphere": "dramatic", "music_source": "library", "music_genre": "",
        "music_start_offset": 0.0, "music_upload_id": "",
        "visual_preset": preset, "beat_sync": True, "dynamic_zoom": True,
        "color_grading": True, "smart_reframe": True, "smooth_transitions": True,
        "transition_style": "auto", "speed_ramp": False,
        "keep_original_dialogue": True, "audio_ducking": True,
        "audio_mode": "dialogue_music", "audio_language": "ru", "audio_track_index": -1,
        "speech_volume_db": raw.get("speech_volume_db", 0.0),
        "music_volume_db": raw.get("music_volume_db", -5.5),
        "ducking_depth_db": raw.get("ducking_depth_db", 6.0),
        "ducking_attack_ms": raw.get("ducking_attack_ms", 80),
        "ducking_release_ms": raw.get("ducking_release_ms", 350),
        "caption_mode": "all_dialogue", "caption_language": "ru",
        "caption_display_policy": str(raw.get("caption_display_policy") or "story_preserve_profanity").strip().lower(),
        "caption_render_policy": str(raw.get("caption_render_policy") or signature_captions_v21.VERSION).strip().lower(),
        "profile_editing_policy": str(raw.get("profile_editing_policy") or editing_profile.PACING_POLICY).strip().lower(),
        "visual_editing_policy": str(raw.get("visual_editing_policy") or visual_finishing.POLICY).strip().lower(),
        "publication_metadata": {**(raw.get("publication_metadata") if isinstance(raw.get("publication_metadata"), dict) else {}),
                                 "enabled": (raw.get("publication_metadata") or {}).get("enabled", True)
                                 if isinstance(raw.get("publication_metadata"), dict) else True},
        "export_metadata": {"language": "ru"},
    })
    for key in cinematic_finishing.EFFECT_KEYS.values():
        if key in raw:
            choice[key] = raw[key]
    return choice


def normalize_options(options: dict | None) -> dict:
    raw = options if isinstance(options, dict) else {}
    if raw.get("product_profile") == STORY_PRODUCT_PROFILE:
        # A persisted pre-adaptive job has no mode marker. Keep it fixed when
        # it is loaded again; new public callers receive the adaptive marker
        # from story_product_options() before they reach this branch.
        legacy_story = "duration_mode" not in raw
        ordinal = raw.get("audio_track_index", -1)
        # A historical persisted Story record has no policy marker.  Keep its
        # old display behavior; new public callers arrive through
        # story_product_options() with the explicit preserve marker.
        policy = raw.get("caption_display_policy") or "legacy_censored"
        raw = story_product_options({**raw, "duration_mode": "fixed" if legacy_story else raw.get("duration_mode"),
                                     "caption_display_policy": policy,
                                     "caption_render_policy": raw.get("caption_render_policy") or signature_captions.LEGACY,
                                     "profile_editing_policy": raw.get("profile_editing_policy") or editing_profile.LEGACY_POLICY,
                                     "visual_editing_policy": raw.get("visual_editing_policy") or visual_editing.LEGACY})
        raw["audio_track_index"] = ordinal
    out = dict(DEFAULT_OPTIONS)
    out.update({k: raw[k] for k in DEFAULT_OPTIONS if k in raw})
    if out["music_source"] not in ("auto", "library", "upload", "original_audio"):
        raise ValueError("Music source is not available.")
    if out["atmosphere"] not in ALLOWED_ATMOSPHERES:
        raise ValueError("Choose a supported atmosphere.")
    if out["effects_intensity"] not in ALLOWED_INTENSITY:
        raise ValueError("Choose Light, Medium or Strong effects.")
    out["duration_mode"] = str(out.get("duration_mode") or "fixed").strip().lower()
    if out["duration_mode"] not in {"fixed", "adaptive"}:
        raise ValueError("Choose a supported duration mode.")
    try:
        parsed_duration = int(out["duration"])
    except (TypeError, ValueError):
        raise ValueError("Duration must be 15, 30, 45 or 60 seconds.")
    if out["duration_mode"] == "adaptive":
        if out.get("product_profile") != STORY_PRODUCT_PROFILE or out.get("edit_mode") not in {"cinematic_story", None}:
            raise ValueError("Adaptive duration is available only for Cinematic Story.")
        out["duration"] = 0
        out["duration_min_seconds"] = STORY_MIN_DURATION_SECONDS
        out["duration_max_seconds"] = STORY_MAX_DURATION_SECONDS
    else:
        if parsed_duration not in (15, 30, 45, 60):
            raise ValueError("Duration must be 15, 30, 45 or 60 seconds.")
        out["duration"] = parsed_duration
    try:
        out["duration_min_seconds"] = float(out.get("duration_min_seconds") or STORY_MIN_DURATION_SECONDS)
        out["duration_max_seconds"] = float(out.get("duration_max_seconds") or STORY_MAX_DURATION_SECONDS)
    except (TypeError, ValueError):
        raise ValueError("Duration bounds must be numeric.")
    if not (0 < out["duration_min_seconds"] <= out["duration_max_seconds"]):
        raise ValueError("Duration bounds are invalid.")
    try:
        out["music_start_offset"] = max(0.0, float(out["music_start_offset"]))
    except (TypeError, ValueError):
        raise ValueError("Music start offset is not valid.")
    for k in ("beat_sync", "dynamic_zoom", "color_grading", "smart_reframe", "smooth_transitions", "speed_ramp",
              "keep_original_dialogue", "audio_ducking", "ai_scene_selector", "semantic_director_v3",
              "semantic_director_only", "ai_director_required"):
        out[k] = bool(out[k])
    requested_semantic_mode = bool(raw.get("semantic_director_v3") or raw.get("semantic_director_only"))
    # The experimental automatic Narrative profile is opt-in through the
    # explicit planning_mode sent by the ordinary UI.  A bare saved/legacy
    # edit_mode must retain the Stage 6C.5 planner contract.
    out["planning_mode"] = str(raw.get("planning_mode") or
                                ("semantic_director" if requested_semantic_mode else "stage6c5")).lower()
    if out["planning_mode"] not in {"stage6c5", "semantic_director"}:
        raise ValueError("Choose a supported cinematic planning mode.")
    if out["planning_mode"] == "semantic_director":
        out["semantic_director_v3"] = True
        out["semantic_director_only"] = bool(raw.get("semantic_director_only", True))
    else:
        out["semantic_director_v3"] = False
        out["semantic_director_only"] = False
    requested_ai_mode = raw.get("ai_mode")
    if requested_ai_mode is None:
        requested_ai_mode = "enabled" if (raw.get("ai_scene_selector") or requested_semantic_mode or
                                           out["planning_mode"] == "semantic_director") else "disabled"
    out["ai_mode"] = str(requested_ai_mode or "disabled").strip().lower()
    if out["ai_mode"] not in {"disabled", "enabled", "cached"}:
        raise ValueError("Choose AI Disabled, AI Enabled or Cached AI.")
    if out["ai_mode"] == "disabled":
        out["planning_mode"] = "stage6c5"
        out["semantic_director_v3"] = False
        out["semantic_director_only"] = False
        out["ai_scene_selector"] = False
    elif out["ai_mode"] == "enabled":
        out["ai_scene_selector"] = True
    elif out["ai_mode"] == "cached" and out["planning_mode"] == "stage6c5":
        out["ai_scene_selector"] = False
    out["edit_focus"] = str(out.get("edit_focus") or "auto").lower()
    if out["edit_focus"] not in EDIT_FOCUS:
        raise ValueError("Choose a supported Edit Focus.")
    out["edit_focus_text"] = str(out.get("edit_focus_text") or "").strip()[:240]
    out["edit_mode"] = str(out.get("edit_mode") or "cinematic_story").lower()
    # Keep the Stage 6A option spelling usable for saved jobs while exposing
    # the five explicit director modes in new jobs.
    out["edit_mode"] = {"cinematic": "cinematic_story", "character": "character_edit",
                        "action": "action_edit", "emotional": "emotional_edit",
                        "phonk": "phonk_aura"}.get(out["edit_mode"], out["edit_mode"])
    if out["edit_mode"] not in EDIT_MODES:
        raise ValueError("Choose a supported cinematic edit mode.")
    visual_input = dict(out)
    if "visual_preset" in raw:
        for key in cinematic_finishing.EFFECT_KEYS.values():
            if key not in raw:
                visual_input.pop(key, None)
    if "effects_intensity_percent" not in raw and "effects_intensity" in raw:
        visual_input["effects_intensity_percent"] = raw.get("effects_intensity")
    visual = cinematic_finishing.normalize_visual_options(visual_input)
    out.update(visual)
    out["narrative_context_policy"] = str(out.get("narrative_context_policy") or "strict_target_only").lower()
    if out["narrative_context_policy"] not in {"strict_target_only", "allow_dialogue_context"}:
        raise ValueError("Choose a supported Narrative Character context policy.")
    if _is_narrative_character_edit(out) and "narrative_context_policy" not in raw:
        out["narrative_context_policy"] = "allow_dialogue_context"
    out["export_metadata"] = cinematic_finishing.normalize_export_metadata(out.get("export_metadata"))
    out["publication_metadata"] = dict(out.get("publication_metadata") or {}) if isinstance(out.get("publication_metadata"), dict) else {}
    for key, fallback in (("ai_model", DEFAULT_OPTIONS["ai_model"]), ("discovery_model", DEFAULT_OPTIONS["discovery_model"]),
                          ("director_model", DEFAULT_OPTIONS["director_model"])):
        model = str(out.get(key) or fallback).strip()
        if not re.fullmatch(r"[A-Za-z0-9._/-]{3,140}", model):
            raise ValueError("The cinematic AI model name is not valid.")
        out[key] = model
    try:
        out["director_budget_usd"] = ai_budget.parse_budget_usd(
            out.get("director_budget_usd") if out.get("director_budget_usd") is not None else 0.0,
            field="Director budget")
    except ValueError:
        raise
    out["director_budget_permission"] = bool(out.get("director_budget_permission"))
    try:
        out["batch_count"] = max(1, min(10, int(out.get("batch_count") or 1)))
        out["batch_index"] = max(0, int(out.get("batch_index") or 0))
        out["batch_total"] = max(1, min(10, int(out.get("batch_total") or out["batch_count"] or 1)))
    except (TypeError, ValueError):
        raise ValueError("The number of Cinematic Stories must be a whole number from 1 to 10.")
    out["batch_id"] = str(out.get("batch_id") or "")[:80]
    out["batch_shared_ledger_path"] = str(out.get("batch_shared_ledger_path") or "")[:400]
    if not isinstance(out.get("batch_excluded_source_intervals"), list):
        out["batch_excluded_source_intervals"] = []
    try:
        out["director_retry_attempts"] = max(1, min(3, int(out.get("director_retry_attempts") or 3)))
        legacy_limit = max(256, min(4096, int(out.get("ai_output_token_limit") or 2048)))
        out["ai_director_output_token_limit"] = max(
            512, min(4096, int(out.get("ai_director_output_token_limit") or legacy_limit)))
        out["ai_discovery_output_token_limit"] = max(
            512, min(2048, int(out.get("ai_discovery_output_token_limit") or min(1024, legacy_limit))))
        # Keep the historical key as the Director fallback for saved jobs and
        # reports that predate the stage-specific limits.
        out["ai_output_token_limit"] = out["ai_director_output_token_limit"]
    except (TypeError, ValueError):
        raise ValueError("Director budget limits must be whole numbers.")
    if out["ai_model"] != DEFAULT_OPTIONS["ai_model"] and "discovery_model" not in raw:
        out["discovery_model"] = out["ai_model"]
    out["caption_mode"] = str(out.get("caption_mode") or "off").lower()
    if out["caption_mode"] not in CAPTION_MODES:
        raise ValueError("Choose a supported cinematic caption mode.")
    out["caption_render_policy"] = str(out.get("caption_render_policy") or signature_captions.LEGACY).strip().lower()
    if out["caption_render_policy"] not in {signature_captions.LEGACY, signature_captions.VERSION, signature_captions_v2.VERSION, signature_captions_v21.VERSION}:
        raise ValueError("Choose a supported caption rendering policy.")
    out["profile_editing_policy"] = str(out.get("profile_editing_policy") or editing_profile.LEGACY_POLICY).strip().lower()
    if out["profile_editing_policy"] not in {editing_profile.LEGACY_POLICY, editing_profile.AUTO_POLICY, editing_profile.PACING_POLICY}:
        raise ValueError("Choose a supported profile editing policy.")
    out["visual_editing_policy"] = str(out.get("visual_editing_policy") or visual_editing.LEGACY).strip().lower()
    if out["visual_editing_policy"] not in {visual_editing.LEGACY, visual_editing.VERSION, visual_finishing.POLICY}:
        raise ValueError("Choose a supported visual editing policy.")
    out["caption_display_policy"] = str(out.get("caption_display_policy") or "legacy_censored").strip().lower()
    if out["caption_display_policy"] not in {"legacy_censored", "story_preserve_profanity"}:
        raise ValueError("Choose a supported caption display policy.")
    out["caption_style"] = str(out.get("caption_style") or "cinematic").lower()
    if out["caption_style"] not in CAPTION_STYLES:
        raise ValueError("Choose a supported cinematic caption style.")
    out["caption_language"] = str(out.get("caption_language") or "en").lower()
    if out["caption_language"] not in CAPTION_LANGUAGES:
        raise ValueError("This caption language is not supported by the local ASR registry.")
    try:
        out["caption_size"] = int(out.get("caption_size") or 104)
    except (TypeError, ValueError):
        raise ValueError("Caption size must be a whole number.")
    out["caption_size"] = max(60, min(140, out["caption_size"]))
    out["caption_position"] = str(out.get("caption_position") or "bottom").lower()
    if out["caption_position"] not in CAPTION_POSITIONS:
        raise ValueError("Choose a supported caption position.")
    for key, fallback in (("caption_color", "FFF8EE"), ("caption_highlight_color", "FFD27A")):
        value = str(out.get(key) or fallback).lstrip("#").upper()
        if not _HEX.fullmatch(value):
            raise ValueError("Caption colours must be six-digit hexadecimal values.")
        out[key] = value
    out["audio_mode"] = str(out.get("audio_mode") or "music_only").lower()
    out["audio_mode"] = {"dialogue_plus_music": "dialogue_music", "dialogue_music": "dialogue_music"}.get(out["audio_mode"], out["audio_mode"])
    if out["audio_mode"] not in AUDIO_MODES:
        raise ValueError("Choose a supported cinematic audio mode.")
    if out["keep_original_dialogue"] and out["audio_mode"] == "music_only":
        out["audio_mode"] = "music_key_dialogue"
    if out["music_source"] == "original_audio":
        out["audio_mode"] = "original_audio"
    if out["audio_mode"] == "original_audio":
        out["music_source"] = "original_audio"
        out["keep_original_dialogue"] = True
    out["audio_language"] = str(out.get("audio_language") or "").strip().lower()[:12]
    out["speech_activity_mode"] = str(out.get("speech_activity_mode") or "legacy_energy").lower()
    if out["speech_activity_mode"] not in {"legacy_energy", "speech_specific"}:
        raise ValueError("Choose a supported speech activity mode.")
    try:
        out["audio_track_index"] = int(out.get("audio_track_index", -1))
    except (TypeError, ValueError):
        raise ValueError("Audio track must be an integer or Auto.")
    if out["audio_track_index"] < -1 or out["audio_track_index"] > 32:
        raise ValueError("Audio track is outside the supported range.")
    for key, default, low, high in (("speech_volume_db", 0.0, -12.0, 6.0), ("music_volume_db", -8.0, -30.0, 6.0),
                                     ("ducking_depth_db", 6.0, 0.0, 12.0)):
        try:
            out[key] = max(low, min(high, float(out.get(key, default))))
        except (TypeError, ValueError):
            raise ValueError("Audio volume controls must be numeric.")
    if _is_character_edit(out) and "music_volume_db" not in raw:
        # The music branch is loudness-normalized to -16 LUFS before this
        # control. With the balanced 6 dB envelope this base trim keeps both
        # the decoded music and dialogue inside the audibility target.
        out["music_volume_db"] = -6.0
    for key, default, low, high in (("ducking_attack_ms", 80, 20, 250), ("ducking_release_ms", 350, 100, 1000)):
        try:
            out[key] = max(low, min(high, int(out.get(key, default))))
        except (TypeError, ValueError):
            raise ValueError("Ducking timing controls must be numeric.")
    out["target_character"] = str(out.get("target_character") or "").strip()[:160]
    if _is_character_edit(out) and not out["target_character"]:
        out["target_character"] = str(out.get("edit_focus_text") or "").strip()[:160]
    for key, maximum in (("target_reference_times", 12), ("target_reference_shot_ids", 24)):
        raw_values = out.get(key) if isinstance(out.get(key), list) else []
        values = []
        for value in raw_values[:maximum]:
            try:
                parsed = float(value) if key.endswith("times") else str(value).strip()[:80]
            except (TypeError, ValueError):
                continue
            if key.endswith("times") and (not math.isfinite(parsed) or parsed < 0):
                continue
            if parsed not in values:
                values.append(parsed)
        out[key] = values
    # A reference frame is an identity constraint, not a generic story hint.
    # Keep it available for Strict Character and Narrative Character only;
    # ordinary Story/Action jobs must not inherit a face filter from an old UI
    # selection or from a copied job record.
    if not _is_character_edit(out):
        out["target_reference_times"] = []
        out["target_reference_shot_ids"] = []
    out["transition_style"] = str(out.get("transition_style") or "auto").lower()
    if out["transition_style"] not in TRANSITION_STYLES:
        raise ValueError("Choose a supported transition style.")
    out["music_track_id"] = str(out.get("music_track_id") or "")[:80]
    out["music_upload_id"] = str(out.get("music_upload_id") or "")[:80]
    out["music_genre"] = _SAFE.sub("", str(out.get("music_genre") or "").lower())[:40]
    out["target_platform"] = _SAFE.sub("", str(out.get("target_platform") or "local").lower())[:30] or "local"
    return out


def _ai_cache_key(options: dict | None) -> str:
    value = options if isinstance(options, dict) else {}
    payload = {
        "prompt_version": AI_DIRECTOR_PROMPT_VERSION,
        "audience_discovery_version": audience_discovery.VERSION,
        "analyzer_version": ANALYZER_VERSION,
        "semantic_version": SEMANTIC_VERSION,
        "speech_index_version": getattr(speech_index, "INDEX_VERSION", ""),
        "speech_provenance_version": getattr(cinematic_stage6e, "PROVENANCE_VERSION", ""),
        "edit_mode": value.get("edit_mode"), "planning_mode": value.get("planning_mode"),
        "edit_focus": value.get("edit_focus"), "edit_focus_text": value.get("edit_focus_text"),
        "target_character": value.get("target_character"),
        "duration": value.get("duration"), "duration_mode": value.get("duration_mode"),
        "duration_min_seconds": value.get("duration_min_seconds"),
        "duration_max_seconds": value.get("duration_max_seconds"), "atmosphere": value.get("atmosphere"),
        "discovery_model": value.get("discovery_model"), "director_model": value.get("director_model"),
        "ai_director_required": bool(value.get("ai_director_required")),
        "audio_mode": value.get("audio_mode"), "audio_language": value.get("audio_language"),
        "audio_track_index": value.get("audio_track_index"), "speech_activity_mode": value.get("speech_activity_mode"),
        "music_source": value.get("music_source"), "music_track_id": value.get("music_track_id"),
        "music_start_offset": value.get("music_start_offset"),
        "caption_display_policy": value.get("caption_display_policy"),
    }
    if value.get("product_profile") == STORY_PRODUCT_PROFILE:
        payload["product_profile"] = STORY_PRODUCT_PROFILE
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _library() -> list[dict]:
    data = _json_read(MUSIC_INDEX, [])
    return data if isinstance(data, list) else []


def _save_library(items: list[dict]):
    _json_write(MUSIC_INDEX, items)


def _track_path(track: dict) -> Path:
    rel = Path(str(track.get("file") or ""))
    path = (MUSIC_DIR / rel).resolve()
    if MUSIC_DIR.resolve() not in path.parents or not path.is_file():
        raise FileNotFoundError("The music file is no longer in the PeakCut music library.")
    return path


def _public_track(track: dict) -> dict:
    out = {k: v for k, v in track.items() if k not in ("file", "analysis_file")}
    out["file_name"] = Path(str(track.get("file") or "")).name
    return out


def list_music(filters: dict | None = None) -> list[dict]:
    filters = filters if isinstance(filters, dict) else {}
    genre = str(filters.get("genre") or "").lower()
    mood = str(filters.get("mood") or "").lower()
    favorite = filters.get("favorite")
    query = str(filters.get("q") or "").lower()
    try:
        min_bpm = float(filters.get("min_bpm")) if filters.get("min_bpm") not in (None, "") else None
        max_bpm = float(filters.get("max_bpm")) if filters.get("max_bpm") not in (None, "") else None
        min_duration = float(filters.get("min_duration")) if filters.get("min_duration") not in (None, "") else None
        max_duration = float(filters.get("max_duration")) if filters.get("max_duration") not in (None, "") else None
    except (TypeError, ValueError):
        raise ValueError("Music filters must contain numeric BPM and duration values.")
    out = []
    for track in _library():
        tags = {str(x).lower() for x in (track.get("genres") or []) + (track.get("moods") or [])}
        if genre and genre not in tags:
            continue
        if mood and mood not in tags:
            continue
        if favorite is True and not track.get("favorite"):
            continue
        if query and query not in " ".join(str(track.get(k) or "") for k in ("title", "artist", "file_name", "source_url")).lower():
            continue
        analysis = track.get("analysis") or {}
        bpm = float(analysis.get("bpm_estimate") or 0)
        duration = float(track.get("duration") or analysis.get("duration") or 0)
        if min_bpm is not None and bpm < min_bpm:
            continue
        if max_bpm is not None and bpm > max_bpm:
            continue
        if min_duration is not None and duration < min_duration:
            continue
        if max_duration is not None and duration > max_duration:
            continue
        out.append(_public_track(track))
    return sorted(out, key=lambda x: (not x.get("favorite", False), str(x.get("title") or "").lower()))


def validate_music(path: Path) -> dict:
    if path.suffix.lower() not in MUSIC_EXTS:
        raise ValueError("Music must be MP3, WAV, M4A, FLAC or OGG.")
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError("The music file is empty or missing.")
    info = _probe(path)
    if not info["has_audio"]:
        raise ValueError("This file has no audio stream.")
    return info


def verify_music_decode(path: Path, cancel=None) -> dict:
    """Decode the selected track before rendering and return its probe metadata."""
    info = validate_music(path)
    _ffmpeg_cancel(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-f", "null", "-"], cancel=cancel)
    return {**info, "sha256": _sha256(path)}


def validate_video(path: Path) -> dict:
    if path.suffix.lower() not in VIDEO_EXTS:
        raise ValueError("Source video must be MP4, MKV or MOV.")
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError("The source video is empty or missing.")
    info = _probe(path)
    if not info["has_video"]:
        raise ValueError("This file has no video stream.")
    return info


def _selected_audio_stream(source_info: dict, options: dict) -> dict | None:
    if options.get("product_profile") == STORY_PRODUCT_PROFILE:
        streams = source_info.get("audio_streams") or []
        # ISO-639-2 'rus' is common in MKV. Never silently choose the first
        # English/unknown track when Russian was requested.
        russian = [row for row in streams if isinstance(row, dict) and
                   (str(row.get("language") or "").lower().split("-")[0] in {"ru", "rus", "russian"} or
                    (str(row.get("language") or "").lower() in {"", "und", "unknown"} and
                     re.search(r"русск|\brussian\b|\brus\b",
                               str(row.get("title") or ""), re.IGNORECASE)))]
        if not russian:
            raise ValueError("Russian audio track not found. Import a source with Russian audio or correct its track metadata.")
        return dict(russian[0])
    return cinematic_stage6c.select_audio_stream(source_info.get("audio_streams") or [],
                                                  options.get("audio_track_index", -1),
                                                  options.get("audio_language", ""))


def _audio_input_ref(input_index: int, audio_ordinal: int) -> str:
    return f"[{input_index}:a:{max(0, int(audio_ordinal))}]"


def _license(meta: dict) -> dict:
    platforms = meta.get("allowed_platforms", [])
    if isinstance(platforms, str):
        platforms = [x.strip().lower() for x in platforms.split(",") if x.strip()]
    if not isinstance(platforms, list):
        platforms = []
    confirmed = bool(meta.get("license_confirmed", False))
    return {"status": "confirmed" if confirmed else "unknown", "confirmed_by_user": confirmed,
            "type": str(meta.get("license_type") or "")[:160], "source_url": str(meta.get("source_url") or "")[:500],
            "license_url": str(meta.get("license_url") or "")[:500], "text": str(meta.get("license_text") or "")[:5000],
            "attribution": str(meta.get("attribution") or "")[:1000], "allowed_platforms": [str(x).lower()[:30] for x in platforms[:20]],
            "content_id": str(meta.get("content_id_status") or "unknown") if meta.get("content_id_status") in ("known", "unknown", "registered") else "unknown"}


def import_music(path: Path, metadata: dict | None = None) -> dict:
    metadata = metadata if isinstance(metadata, dict) else {}
    info = validate_music(path)
    digest = _sha256(path)
    items = _library()
    duplicate = next((x for x in items if x.get("sha256") == digest), None)
    if duplicate:
        return _public_track(duplicate)
    tid = "trk-" + uuid.uuid4().hex[:14]
    ext = path.suffix.lower()
    dest = MUSIC_FILES / f"{tid}{ext}"
    shutil.copy2(path, dest)
    genres = metadata.get("genres", metadata.get("genre", []))
    moods = metadata.get("moods", metadata.get("mood", []))
    if isinstance(genres, str):
        genres = [x.strip().lower() for x in genres.split(",") if x.strip()]
    if isinstance(moods, str):
        moods = [x.strip().lower() for x in moods.split(",") if x.strip()]
    track = {"id": tid, "title": str(metadata.get("title") or path.stem)[:200], "artist": str(metadata.get("artist") or "")[:160],
             "genres": [str(x).lower()[:40] for x in (genres or [])[:20]], "moods": [str(x).lower()[:40] for x in (moods or [])[:20]],
             "file": str(dest.relative_to(MUSIC_DIR)).replace("\\", "/"), "sha256": digest,
             "imported_at": _now(), "favorite": False, "use_count": 0, "last_used": 0,
             "license": _license(metadata), "analysis": None}
    track["duration"] = round(info["duration"], 3)
    track["analysis"] = analyze_audio(dest, digest=digest)
    _save_library(items + [track])
    return _public_track(track)


def update_music(tid: str, changes: dict) -> dict:
    tid = _id(tid)
    items = _library()
    for track in items:
        if track.get("id") != tid:
            continue
        changes = changes if isinstance(changes, dict) else {}
        for key in ("title", "artist"):
            if key in changes:
                track[key] = str(changes[key] or "")[:200 if key == "title" else 160]
        for key in ("genres", "moods"):
            if key in changes:
                value = changes[key]
                value = value.split(",") if isinstance(value, str) else value
                track[key] = [str(x).strip().lower()[:40] for x in (value or []) if str(x).strip()][:20]
        if "favorite" in changes:
            track["favorite"] = bool(changes["favorite"])
        if "license" in changes and isinstance(changes["license"], dict):
            old = track.get("license") or {}
            new = dict(old)
            new.update(_license(changes["license"]))
            track["license"] = new
        _save_library(items)
        return _public_track(track)
    raise FileNotFoundError("Track not found.")


def reanalyze_music(tid: str) -> dict:
    tid = _id(tid)
    items = _library()
    for track in items:
        if track.get("id") == tid:
            path = _track_path(track)
            track["analysis"] = analyze_audio(path, digest=track["sha256"])
            track["duration"] = track["analysis"]["duration"]
            _save_library(items)
            return _public_track(track)
    raise FileNotFoundError("Track not found.")


def delete_music(tid: str, confirmed: bool = False) -> dict:
    tid = _id(tid)
    if not confirmed:
        raise PermissionError("Confirm removal of this composition.")
    for job in _all_jobs():
        if (job.get("selected_music") or {}).get("track_id") == tid:
            raise PermissionError("This composition is used by a saved cinematic edit. Keep it or remove that edit first.")
    items = _library()
    for track in items:
        if track.get("id") == tid:
            try:
                _track_path(track).unlink(missing_ok=True)
            except (OSError, FileNotFoundError):
                pass
            _save_library([x for x in items if x.get("id") != tid])
            return {"ok": True}
    raise FileNotFoundError("Track not found.")


def temp_music(path: Path) -> dict:
    info = validate_music(path)
    uid = "upl-" + uuid.uuid4().hex[:14]
    dest = TEMP_MUSIC / f"{uid}{path.suffix.lower()}"
    shutil.copy2(path, dest)
    return {"id": uid, "path": str(dest), "name": _clean_name(path.name), "duration": info["duration"]}


def _temp_music_path(upload_id: str) -> Path:
    upload_id = _id(upload_id)
    matches = list(TEMP_MUSIC.glob(upload_id + ".*"))
    if len(matches) != 1 or matches[0].suffix.lower() not in MUSIC_EXTS:
        raise FileNotFoundError("The music upload has expired. Upload it again.")
    return matches[0]


def _saliency_center(path: Path) -> tuple[float, float, str]:
    """Small local saliency heuristic used for crop bias; never presented as face tracking."""
    try:
        from PIL import Image
        image = np.asarray(Image.open(path).convert("L").resize((96, 54)), dtype=np.float32) / 255.0
        gx = np.abs(np.diff(image, axis=1, prepend=image[:, :1]))
        gy = np.abs(np.diff(image, axis=0, prepend=image[:1, :]))
        weights = 0.35 * image + 0.65 * np.sqrt(gx * gx + gy * gy) + 0.02
        yy, xx = np.mgrid[0:weights.shape[0], 0:weights.shape[1]]
        total = float(weights.sum()) or 1.0
        cx = float((weights * xx).sum() / total / max(1, weights.shape[1] - 1))
        cy = float((weights * yy).sum() / total / max(1, weights.shape[0] - 1))
        return round(max(0.2, min(0.8, cx)), 4), round(max(0.2, min(0.8, cy)), 4), "saliency_heuristic"
    except Exception:  # noqa: BLE001 - centered crop is the explicit safe fallback
        return 0.5, 0.5, "center_fallback"


def _focus_center(path: Path) -> tuple[float, float, str, bool, dict | None]:
    """Use local YuNet first, then Haar only as a compatibility fallback."""
    saliency_x, saliency_y, saliency_mode = _saliency_center(path)
    try:
        import cv2
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is not None:
            boxes = _detect_face_boxes(image)
            if boxes:
                face = max(boxes, key=lambda x: float(x.get("confidence") or 0) * float(x.get("w") or 0) * float(x.get("h") or 0))
                return (round(float(face["x"]) + float(face["w"]) / 2, 4), round(float(face["y"]) + float(face["h"]) / 2, 4),
                        "face_yunet", True, {k: face[k] for k in ("x", "y", "w", "h")})
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            cascade = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(18, 18))
            if len(faces):
                face = max(faces, key=lambda x: int(x[2]) * int(x[3]))
                x, y, w, h = [int(v) for v in face]
                width, height = max(1, image.shape[1]), max(1, image.shape[0])
                return (round((x + w / 2) / width, 4), round((y + h / 2) / height, 4),
                        "face_haar", True, {"x": round(x / width, 4), "y": round(y / height, 4),
                                             "w": round(w / width, 4), "h": round(h / height, 4)})
    except Exception:  # noqa: BLE001 - optional local detector, never a hard dependency
        pass
    return saliency_x, saliency_y, saliency_mode, False, None


def _detection_color_cues(image, x, y, w, h) -> dict:
    """Return coarse clothing/context cues for a named visual reference.

    This is not face recognition.  It is a fail-closed cue used alongside
    temporal association so a description such as "blue shirt" cannot be
    silently replaced by a similarly lit arbitrary face.
    """
    import cv2
    if image is None or image.size == 0:
        return {}
    height, width = image.shape[:2]
    left = max(0, int((float(x) - 0.8 * float(w)) * width))
    top = max(0, int((float(y) + 0.8 * float(h)) * height))
    right = min(width, int((float(x) + 1.8 * float(w)) * width))
    bottom = min(height, int((float(y) + 4.0 * float(h)) * height))
    if right <= left or bottom <= top:
        return {}
    hsv = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    pixels = max(1, hsv.shape[0] * hsv.shape[1])
    blue = ((hsv[:, :, 0] > 90) & (hsv[:, :, 0] < 130) &
            (hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 50))
    beige = ((hsv[:, :, 0] > 10) & (hsv[:, :, 0] < 35) &
             (hsv[:, :, 1] > 20) & (hsv[:, :, 1] < 160) & (hsv[:, :, 2] > 80))
    return {"blue_fraction": round(float(blue.mean()), 4),
            "beige_fraction": round(float(beige.mean()), 4),
            "mean_saturation": round(float(hsv[:, :, 1].mean() / 255.0), 4),
            "mean_value": round(float(hsv[:, :, 2].mean() / 255.0), 4)}


def _face_identity_descriptor(image, x, y, w, h) -> list[float]:
    """Build a small lighting-normalised descriptor for multi-view retrieval.

    This is a local retrieval feature, not face recognition.  It deliberately
    combines equalised grayscale structure and edge energy instead of using a
    shirt colour or the legacy 8x8 RGB thumbnail as identity proof.
    """
    import cv2
    if image is None or image.size == 0:
        return []
    height, width = image.shape[:2]
    left = max(0, int((float(x) - 0.30 * float(w)) * width))
    top = max(0, int((float(y) - 0.28 * float(h)) * height))
    right = min(width, int((float(x) + 1.30 * float(w)) * width))
    bottom = min(height, int((float(y) + 1.65 * float(h)) * height))
    if right <= left or bottom <= top:
        return []
    crop = image[top:bottom, left:right]
    if crop.size == 0:
        return []
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    gray = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    gray = (gray - float(gray.mean())) / max(float(gray.std()), 0.05)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx * gx + gy * gy)
    magnitude = (magnitude - float(magnitude.mean())) / max(float(magnitude.std()), 0.05)
    vector = np.concatenate([gray.reshape(-1), magnitude.reshape(-1)]).astype(np.float32)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-6:
        return []
    return [round(float(value / norm), 6) for value in vector]


def _face_embedding(image, x, y, w, h, landmarks=None) -> list[float]:
    """Return an optional OpenCV SFace embedding for local retrieval.

    SFace is a compact local face-embedding model, not an LLM or a named-face
    classifier.  YuNet still supplies the detection, and callers retain the
    multi-view/ambiguity gates before treating the embedding as evidence.
    """
    global _sface
    if image is None or image.size == 0 or not FACE_RECOGNITION_MODEL_PATH.is_file():
        return []
    import cv2
    height, width = image.shape[:2]
    box = [float(x) * width, float(y) * height, float(w) * width, float(h) * height]
    if isinstance(landmarks, (list, tuple)) and len(landmarks) == 10:
        box.extend(float(value) * (width if index % 2 == 0 else height)
                   for index, value in enumerate(landmarks))
    box = np.asarray(box, dtype=np.float32)
    try:
        with _sface_lock:
            if _sface is None:
                _sface = cv2.FaceRecognizerSF.create(str(FACE_RECOGNITION_MODEL_PATH), "")
            aligned = _sface.alignCrop(image, box)
            feature = _sface.feature(aligned)
        vector = np.asarray(feature, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-6:
            return []
        return [round(float(value / norm), 6) for value in vector]
    except Exception:  # noqa: BLE001 - retrieval remains available without the optional model
        return []


def _detect_face_boxes(image) -> list[dict]:
    """Detect faces with the bundled MIT-licensed YuNet model."""
    global _yunet
    import cv2
    if image is None or not FACE_MODEL_PATH.is_file():
        return []
    height, width = image.shape[:2]
    try:
        with _yunet_lock:
            if _yunet is None:
                _yunet = cv2.FaceDetectorYN.create(str(FACE_MODEL_PATH), "", (320, 320), 0.55, 0.3, 5000)
            _yunet.setInputSize((int(width), int(height)))
            _result = _yunet.detect(image)[1]
        if _result is None:
            return []
        out = []
        for row in _result:
            values = [float(v) for v in row]
            x, y, w, h = values[:4]
            score = values[-1]
            if w <= 0 or h <= 0 or score < 0.55:
                continue
            left, top = max(0, int(x)), max(0, int(y))
            right, bottom = min(width, int(x + w)), min(height, int(y + h))
            crop = image[top:bottom, left:right]
            appearance = []
            if crop.size:
                thumb = cv2.resize(crop, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
                thumb = thumb / max(1.0, float(np.linalg.norm(thumb)))
                appearance = [round(float(value), 5) for value in thumb.reshape(-1)]
            normalized_box = (x / width, y / height, w / width, h / height)
            identity_descriptor = _face_identity_descriptor(image, *normalized_box)
            landmarks = [float(value) / (width if index % 2 == 0 else height)
                         for index, value in enumerate(values[4:14])] if len(values) >= 14 else []
            face_embedding = _face_embedding(image, *normalized_box, landmarks=landmarks)
            out.append({"x": round(max(0.0, min(1.0, x / width)), 4), "y": round(max(0.0, min(1.0, y / height)), 4),
                        "w": round(max(0.0, min(1.0, w / width)), 4), "h": round(max(0.0, min(1.0, h / height)), 4),
                        "confidence": round(score, 4), "appearance": appearance,
                        "identity_descriptor": identity_descriptor, "descriptor_version": "gray-gradient-1",
                        "face_embedding": face_embedding, "embedding_version": "opencv-sface-2021dec",
                        "color_cues": _detection_color_cues(image, x / width, y / height, w / width, h / height)})
        return out
    except Exception:  # noqa: BLE001 - the Haar/saliency fallback remains explicit
        return []


def _frame_features(path: Path, out_dir: Path, cancel=None, progress=None) -> list[dict]:
    info = validate_video(path)
    duration = info["duration"]
    started = time.monotonic()
    frame_size = 320 * 180 * 3
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-an", "-sn", "-vf", "fps=2,scale=320:180:flags=bilinear,format=rgb24",
                             "-f", "rawvideo", "pipe:1"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
    records, previous, index = [], None, 0
    try:
        while True:
            if cancel and cancel():
                proc.terminate()
                raise Cancelled()
            elapsed = time.monotonic() - started
            if elapsed > config.CINEMATIC_ANALYSIS_TIMEOUT_SECONDS:
                proc.terminate()
                raise TimeoutError("Cinematic scene analysis exceeded its configured time limit.")
            raw = proc.stdout.read(frame_size)
            if len(raw) != frame_size:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(180, 320, 3)
            gray = frame.mean(axis=2)
            diff = float(np.mean(np.abs(frame.astype(np.float32) - previous.astype(np.float32))) / 255.0) if previous is not None else 0.0
            gx = np.diff(gray, axis=1)
            gy = np.diff(gray, axis=0)
            sharp = float((gx[:, :-1] ** 2).mean() + (gy[:-1, :] ** 2).mean())
            records.append({"t": round(index / 2.0, 3), "motion": round(diff, 6), "sharpness": round(sharp, 4),
                            "brightness": round(float(gray.mean() / 255.0), 6), "black_ratio": round(float((gray < 8).mean()), 6)})
            if progress and index % 120 == 0:
                progress(min(0.82, float(records[-1]["t"]) / max(1.0, duration) * 0.82),
                         "scene_features", index, max(1, int(duration * 2)), elapsed)
            previous, index = frame, index + 1
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    if not records:
        raise RuntimeError("FFmpeg did not return any video frames.")
    out_dir.mkdir(parents=True, exist_ok=True)
    cuts = []
    last = 0.0
    for row in records[1:]:
        if row["motion"] >= 0.18 and row["t"] - last >= 0.75 and row["t"] < duration - 0.4:
            cuts.append(row["t"])
            last = row["t"]
    points = [0.0] + cuts + [duration]
    scenes = []
    frame_dir = out_dir / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    for n, (a, b) in enumerate(zip(points, points[1:]), 1):
        if time.monotonic() - started > config.CINEMATIC_ANALYSIS_TIMEOUT_SECONDS:
            raise TimeoutError("Cinematic scene analysis exceeded its configured time limit.")
        rows = [x for x in records if a <= x["t"] < b] or [min(records, key=lambda x: abs(x["t"] - (a + b) / 2))]
        black = float(np.mean([x["black_ratio"] for x in rows]))
        excluded = black >= 0.94 or b - a < 0.65
        mid = max(0.0, min(duration - 0.05, (a + b) / 2))
        frame_name = f"scene-{n:04d}.jpg"
        if not excluded:
            try:
                media.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{mid:.3f}", "-i", str(path), "-frames:v", "1",
                           "-vf", "scale=320:-2", "-q:v", "5", str(frame_dir / frame_name)], timeout=30)
            except Exception:
                frame_name = ""
        reframe_x, reframe_y, reframe_mode, face_detected, face_box = _focus_center(frame_dir / frame_name) if frame_name else (0.5, 0.5, "center_fallback", False, None)
        subject_detections = []
        if frame_name:
            try:
                import cv2
                subject_detections = _detect_face_boxes(cv2.imread(str(frame_dir / frame_name), cv2.IMREAD_COLOR))
            except Exception:  # noqa: BLE001
                subject_detections = []
        scenes.append({"id": f"scene-{n:04d}", "start": round(a, 3), "end": round(b, 3), "duration": round(b - a, 3),
                       "representative_frame": str((Path("frames") / frame_name).as_posix()) if frame_name else "",
                       "motion_intensity": round(float(np.mean([x["motion"] for x in rows])), 6),
                       "sharpness": round(float(np.mean([x["sharpness"] for x in rows])), 4),
                       "brightness": round(float(np.mean([x["brightness"] for x in rows])), 6),
                       "reframe_center_x": reframe_x, "reframe_center_y": reframe_y, "reframe_mode": reframe_mode,
                       "focus_mode": reframe_mode, "face_detected": face_detected, "face_box": face_box,
                       "subject_detections": subject_detections, "subject_detector": "yunet" if subject_detections else "none",
                       "black_frame": black >= 0.94, "excluded": excluded,
                       "exclusion_reason": "black-frame" if black >= 0.94 else "too-short" if b - a < 0.65 else ""})
        if progress and n % 32 == 0:
            progress(0.82 + 0.18 * n / max(1, len(points) - 1),
                     "scene_representatives", n, max(1, len(points) - 1), time.monotonic() - started)
    return scenes


def _visual_signature(path: Path) -> np.ndarray | None:
    """Small appearance descriptor for grouping, never treated as identity."""
    try:
        from PIL import Image
        image = np.asarray(Image.open(path).convert("RGB").resize((16, 10)), dtype=np.float32) / 255.0
        vector = image.reshape(-1)
        vector -= vector.mean()
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm > 1e-6 else None
    except Exception:  # noqa: BLE001 - grouping is an optional discovery hint
        return None


def _assign_visual_groups(scenes: list[dict], output_dir: Path) -> list[dict]:
    """Group visually similar anchors to improve focus retention without naming people."""
    centroids: list[np.ndarray] = []
    counts: list[int] = []
    for scene in scenes:
        relative = str(scene.get("representative_frame") or "")
        frame = (output_dir / relative).resolve() if relative else None
        signature = _visual_signature(frame) if frame and output_dir.resolve() in frame.parents and frame.is_file() else None
        group = None
        if signature is not None and centroids:
            similarities = [float(np.dot(signature, centroid)) for centroid in centroids]
            best = max(range(len(similarities)), key=similarities.__getitem__)
            if similarities[best] >= 0.82:
                group = best
                count = counts[best]
                centroids[best] = (centroids[best] * count + signature) / (count + 1)
                norm = float(np.linalg.norm(centroids[best])) or 1.0
                centroids[best] /= norm
                counts[best] += 1
        if group is None:
            group = len(centroids)
            if signature is not None:
                centroids.append(signature)
                counts.append(1)
        scene["visual_group_id"] = f"visual-group-{group + 1:02d}"
        scene["visual_group_method"] = "appearance_anchor_heuristic" if signature is not None else "unavailable"
    return scenes


def analyze_scenes(path: Path, output_dir: Path, cancel=None, progress=None) -> list[dict]:
    scenes = _frame_features(path, output_dir, cancel=cancel, progress=progress)
    scenes = _assign_visual_groups(scenes, output_dir)
    _json_write(output_dir / "scene-analysis.json", {"version": "cinematic-scenes-1", "source": path.name, "scenes": scenes})
    return scenes


def _speech_job_context(job: dict, source: Path | None = None, options: dict | None = None,
                        need_hash: bool = False) -> tuple[dict, dict, str, dict] | None:
    """Resolve source, selected track, language and canonical ASR provenance."""
    root = Path(job.get("dir") or "")
    saved = _json_read(root / "job.json", {})
    saved = saved if isinstance(saved, dict) else {}
    effective = options if isinstance(options, dict) else (job.get("effective_options") or job.get("options") or
                                                            saved.get("effective_options") or saved.get("options") or {})
    source = source or Path(str(job.get("source_path") or saved.get("source_path") or ""))
    if not source.is_file():
        return None
    try:
        source_info = _probe(source)
    except Exception:
        return None
    track = job.get("audio_track") or saved.get("audio_track") or _selected_audio_stream(source_info, effective)
    language = str(effective.get("audio_language") or effective.get("caption_language") or
                   job.get("audio_language") or saved.get("options", {}).get("audio_language") or "en").lower()
    from . import transcribe
    source_sha = str(job.get("_speech_index_sha256") or job.get("source_sha256") or saved.get("source_sha256") or "")
    if not source_sha and need_hash:
        source_sha = speech_index.source_sha256(source)
        job["_speech_index_sha256"] = source_sha
    metadata = speech_index.cache_metadata(source_sha, track, language, transcribe.model_provenance(language)) if source_sha else {}
    return source_info, track or {}, language, metadata


def _canonical_words(rows: list[dict] | None) -> list[dict]:
    out = []
    for row in speech_index.normalise_words(rows):
        out.append({"start": row["s"], "end": row["e"], "text": row["w"], "w": row["w"],
                    "s": row["s"], "e": row["e"], "word_id": str(row.get("word_id") or ""),
                    "context_end_proven": bool(row.get("context_end_proven")),
                    "context_end": row.get("context_end"),
                    **({"hypothesis_ids": row["hypothesis_ids"]} if row.get("hypothesis_ids") else {}),
                    **({"conflicting_alternatives": row["conflicting_alternatives"]}
                       if row.get("conflicting_alternatives") else {})})
    return out


def _speech_index_reference(index_path: Path, index_data: dict, search_scope: str = "") -> dict:
    """Bind the exact canonical source index used by downstream local stages."""
    metadata = index_data.get("metadata") if isinstance(index_data, dict) else {}
    metadata = metadata if isinstance(metadata, dict) else {}
    source = index_data.get("source") if isinstance(index_data, dict) else {}
    source = source if isinstance(source, dict) else {}
    words = index_data.get("words") if isinstance(index_data, dict) else []
    intervals = index_data.get("intervals") if isinstance(index_data, dict) else []
    scope = str(search_scope or (index_data.get("search_scope") if isinstance(index_data, dict) else "") or "")
    return {
        "path": str(Path(index_path).resolve()),
        "version": index_data.get("version") if isinstance(index_data, dict) else "",
        "metadata": metadata,
        "stats": (index_data.get("stats") or {}) if isinstance(index_data, dict) else {},
        "word_count": len(words) if isinstance(words, list) else 0,
        "interval_count": len(intervals) if isinstance(intervals, list) else 0,
        "word_fingerprint": cinematic_stage6e.fingerprint(words if isinstance(words, list) else []),
        "source_duration_seconds": float(source.get("duration") or 0),
        "speech_search_scope": scope,
        "full_source_search": scope in {"full_audio", "full_source", "full_source_vad"},
        "scene_index_version": "cinematic-scenes-6c",
    }


def _legacy_hypotheses(rows: list[dict], prefix: str) -> list[dict]:
    words = speech_index.normalise_words(rows)
    if not words:
        return []
    groups, current = [], []
    for word in words:
        if current and float(word["s"]) - float(current[-1]["e"]) > 1.0:
            groups.append(current)
            current = []
        current.append(word)
    if current:
        groups.append(current)
    return [{"window_id": f"{prefix}:{index:04d}", "source_start": group[0]["s"],
             "source_end": group[-1]["e"], "words": group, "status": "speech_detected"}
            for index, group in enumerate(groups, 1)]


def _cache_hypotheses(entries: dict, prefix: str = "legacy-cache") -> list[dict]:
    hypotheses = []
    for key, rows in (entries or {}).items():
        if not isinstance(rows, list):
            continue
        parts = str(key).split(":")
        try:
            start, end = float(parts[-2]), float(parts[-1])
        except (TypeError, ValueError):
            normalized = speech_index.normalise_words(rows)
            if not normalized:
                continue
            start, end = normalized[0]["s"], normalized[-1]["e"]
        hypotheses.append({"window_id": f"{prefix}:{key}", "source_start": round(start, 3),
                           "source_end": round(end, 3), "words": speech_index.normalise_words(rows),
                           "status": "speech_detected" if rows else "unverified"})
    return hypotheses


def _merge_story_asr_ranges(ranges: list[tuple[float, float]], merge_gap: float = 3.0,
                            max_span: float = 180.0) -> list[tuple[float, float]]:
    """Group nearby visual ranges into bounded source-audio ASR windows.

    A visual cut is not a speech boundary. Story recovery therefore gives
    the recognizer enough neighbouring audio to decode one continuous line,
    while the maximum span keeps the local refresh bounded to the approved
    source reserve.
    """
    normalized = []
    for left, right in ranges or []:
        try:
            left, right = float(left), float(right)
        except (TypeError, ValueError):
            continue
        if math.isfinite(left) and math.isfinite(right) and right > left:
            normalized.append((max(0.0, left), right))
    normalized.sort()
    if not normalized:
        return []
    gap_limit = max(0.0, float(merge_gap))
    span_limit = max(0.1, float(max_span))
    merged = []
    left, right = normalized[0]
    for next_left, next_right in normalized[1:]:
        if next_left <= right + gap_limit and next_right - left <= span_limit:
            right = max(right, next_right)
            continue
        merged.append((left, right))
        left, right = next_left, next_right
    merged.append((left, right))
    return merged


def _clip_story_words_to_ranges(words: list[dict], ranges: list[tuple[float, float]]) -> list[dict]:
    """Keep refreshed words inside the saved Story reserve, in source order."""
    out = []
    for word in words or []:
        try:
            left = float(word.get("s", word.get("start")))
            right = float(word.get("e", word.get("end", left)))
        except (AttributeError, TypeError, ValueError):
            continue
        if right > left and any(right > start and left < end for start, end in ranges):
            out.append(word)
    return out


def _story_bounded_asr_metadata(metadata: dict, ranges: list[tuple[float, float]]) -> dict:
    """Bind Story-only overlapping ASR to the exact approved source reserve."""
    payload = dict(metadata or {})
    payload["algorithm_version"] = STORY_BOUNDED_ASR_ALGORITHM_VERSION
    payload["selected_source_ranges"] = [[round(float(left), 3), round(float(right), 3)]
                                         for left, right in ranges if float(right) > float(left)]
    payload.pop("cache_key", None)
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["cache_key"] = hashlib.sha256(encoded).hexdigest()
    return payload


def _read_existing_dialogue(job: dict) -> list[dict]:
    """Read one canonical source-time index, migrating old windows in memory only."""
    root = Path(job.get("dir") or "")
    effective_options = job.get("effective_options") if isinstance(job.get("effective_options"), dict) else {}
    job_options = job.get("options") if isinstance(job.get("options"), dict) else {}
    story_mode = (effective_options.get("edit_mode") == "cinematic_story" or
                  job_options.get("edit_mode") == "cinematic_story")
    context = _speech_job_context(job, need_hash=False)
    if context is not None and list(root.rglob(f"{speech_index.INDEX_FILE_PREFIX}*.json")):
        # A cache file is trusted only after its full source/track/language/model
        # key matches.  Computing the source digest is intentionally lazy.
        source_info, track, language, _ = context
        context = _speech_job_context(job, source=Path(str(job.get("source_path") or "")), need_hash=True)
        if context is not None:
            _source_info, track, language, metadata = context
            found = speech_index.load_full_source_index(
                root, metadata=metadata,
                coverage_report=_json_read(root / "dialogue-search.json", {}))
            if found:
                return _canonical_words(found[1].get("words"))

    # A legacy bounded caption cache is not a source-wide speech index.  Story
    # recovery must refresh its saved source reserve locally instead of using
    # those words to choose a different conversation arc.
    if story_mode:
        return []

    named_hypotheses = []
    for name in ("dialogue-search.json", "words.json", "transcript.json", "captions.json"):
        data = _json_read(root / name, None)
        rows = data.get("words") if isinstance(data, dict) else data
        if isinstance(data, dict) and not isinstance(rows, list):
            rows = data.get("segments")
        if isinstance(rows, list):
            named_hypotheses.extend(_legacy_hypotheses(rows, f"legacy:{name}"))
    cache = _json_read(root / "caption-asr-cache.json", None)
    cache_hypotheses = []
    if isinstance(cache, dict) and isinstance(cache.get("entries"), dict):
        source_path = Path(str(job.get("source_path") or ""))
        source_stat = source_path.stat() if source_path.is_file() else None
        meta = cache.get("_meta") if isinstance(cache.get("_meta"), dict) else {}
        provenance_ok = (source_stat is None or
                         (int(meta.get("source_size") or -1) == int(source_stat.st_size) and
                          int(meta.get("source_mtime_ns") or -1) == int(source_stat.st_mtime_ns)))
        if provenance_ok:
            cache_hypotheses = _cache_hypotheses(cache["entries"])
    reconciled = speech_index.reconcile_intervals(named_hypotheses + cache_hypotheses)
    return _canonical_words(reconciled.get("words"))


def _dialogue_between(words: list[dict], start: float, end: float) -> str:
    return " ".join(str(x.get("text") or "") for x in words if float(x.get("end") or 0) >= start and float(x.get("start") or 0) <= end).strip()[:600]


def analyze_events(scenes: list[dict], output_dir: Path, dialogue: list[dict] | None = None, cancel=None, progress=None) -> list[dict]:
    """Group adjacent detected shots into bounded events with several frame anchors."""
    # Upgrade older cached scene analysis in place with the bundled YuNet
    # detector. Cache reuse remains bounded, but a legacy Haar flag is never
    # treated as a named-character identity signal.
    try:
        import cv2
        root = Path(output_dir).resolve()
        for index, scene in enumerate(scenes, 1):
            if cancel and cancel():
                raise Cancelled()
            # analyze_scenes already ran the same detector on every retained
            # representative frame.  Reuse that bounded result instead of
            # decoding and detecting every frame a second time after ASR.
            if "subject_detections" in scene and str(scene.get("subject_detector") or "") in {"yunet", "none"}:
                if progress and index % 64 == 0:
                    progress(index / max(1, len(scenes)) * 0.35, "event_features", index, len(scenes), 0)
                continue
            rel = str(scene.get("representative_frame") or "")
            frame = (root / rel).resolve() if rel else None
            if not frame or root not in frame.parents or not frame.is_file():
                continue
            image = cv2.imread(str(frame), cv2.IMREAD_COLOR)
            detections = _detect_face_boxes(image)
            scene["subject_detections"] = detections
            scene["subject_detector"] = "yunet" if detections else "none"
            if detections:
                best = max(detections, key=lambda x: float(x.get("confidence") or 0) * float(x.get("w") or 0) * float(x.get("h") or 0))
                scene["face_detected"] = True
                scene["focus_mode"] = "face_yunet"
                scene["reframe_mode"] = "face_yunet"
                scene["reframe_center_x"] = round(float(best.get("x") or 0) + float(best.get("w") or 0) / 2, 4)
                scene["reframe_center_y"] = round(float(best.get("y") or 0) + float(best.get("h") or 0) / 2, 4)
            if progress and index % 64 == 0:
                progress(index / max(1, len(scenes)) * 0.35, "event_features", index, len(scenes), 0)
    except Cancelled:
        raise
    except Exception:
        pass
    usable = [s for s in scenes if not s.get("excluded") and float(s.get("duration") or 0) >= 0.65]
    events, current = [], []

    def flush():
        if not current:
            return
        shots = list(current)
        start, end = float(shots[0]["start"]), float(shots[-1]["end"])
        picks = [shots[0], shots[len(shots) // 2], shots[-1]]
        frames, frame_times = [], []
        for shot in picks:
            frame = str(shot.get("representative_frame") or "")
            if frame and frame not in frames:
                frames.append(frame)
                frame_times.append(round((float(shot["start"]) + float(shot["end"])) / 2, 3))
        brightness = np.asarray([float(x.get("brightness") or 0) for x in shots], dtype=np.float32)
        motion = np.asarray([float(x.get("motion_intensity") or 0) for x in shots], dtype=np.float32)
        dialogue_text = _dialogue_between(dialogue or [], start, end)
        event_dialogue_words = [word for word in (dialogue or []) if float(word.get("e") or 0) > start and
                                float(word.get("s") or 0) < end]
        dialogue_phrases = cinematic_stage6c.merge_dialogue_phrases(event_dialogue_words)
        complete_dialogue_phrases = [phrase for phrase in dialogue_phrases if len(phrase.get("words") or []) >= 2 and
                                     str((phrase.get("words") or [])[-1].get("w") or "").rstrip().endswith(tuple(".?!。！？…"))]
        complete_dialogue_words = sum(len(phrase.get("words") or []) for phrase in complete_dialogue_phrases)
        dialogue_shots = []
        complete_dialogue_shots = []
        dialogue_seconds = 0.0
        dialogue_word_count = 0
        for shot in shots:
            shot_start, shot_end = float(shot["start"]), float(shot["end"])
            overlaps = [word for word in (dialogue or []) if float(word.get("e") or 0) > shot_start and
                        float(word.get("s") or 0) < shot_end]
            overlap = sum(max(0.0, min(shot_end, float(word.get("e") or 0)) -
                           max(shot_start, float(word.get("s") or 0))) for word in overlaps)
            shot["dialogue_overlap_seconds"] = round(overlap, 3)
            shot["dialogue_word_count"] = len(overlaps)
            complete_overlap = sum(max(0.0, min(shot_end, float(word.get("e") or 0)) -
                                   max(shot_start, float(word.get("s") or 0)))
                                for phrase in complete_dialogue_phrases
                                for word in (phrase.get("words") or [])
                                if float(word.get("e") or 0) > shot_start and float(word.get("s") or 0) < shot_end)
            shot["dialogue_complete_overlap_seconds"] = round(complete_overlap, 3)
            if overlap > 0:
                dialogue_shots.append(shot)
                dialogue_seconds += overlap
                dialogue_word_count += len(overlaps)
            if complete_overlap > 0:
                complete_dialogue_shots.append(shot)
        focus_x = [float(x["reframe_center_x"]) for x in shots if x.get("reframe_center_x") is not None]
        focus_y = [float(x["reframe_center_y"]) for x in shots if x.get("reframe_center_y") is not None]
        face_count = sum(1 for x in shots if x.get("focus_mode") in {"face_haar", "face_yunet"})
        subject_frames = [{"time": round((float(x["start"]) + float(x["end"])) / 2, 3),
                           "shot_id": str(x.get("id") or ""),
                           "detections": x.get("subject_detections") or []} for x in shots if x.get("subject_detections")]
        subject_tracks = cinematic_stage6c.assign_subject_tracks(subject_frames)
        shot_track_ids = {str(x.get("id")): [] for x in shots}
        for track in subject_tracks:
            for observation in track.get("observations") or []:
                shot_id = str(observation.get("shot_id") or "")
                if shot_id and shot_id in shot_track_ids and track["id"] not in shot_track_ids[shot_id]:
                    shot_track_ids[shot_id].append(track["id"])
                    shot = next((row for row in shots if str(row.get("id")) == shot_id), None)
                    if shot:
                        # Preserve the association between a concrete
                        # event-local track and the representative detection.
                        # The numeric subject ID alone is never identity proof;
                        # target_shot_evidence also requires appearance match.
                        for detection in shot.get("subject_detections") or []:
                            if cinematic_stage6c._iou(observation.get("box") or {}, detection) >= 0.98:
                                detection["track_id"] = track["id"]
                                break
        for shot in shots:
            shot["subject_track_ids"] = shot_track_ids.get(str(shot.get("id")), [])
        group_ids = [str(x.get("visual_group_id") or "") for x in shots if x.get("visual_group_id")]
        group_counts = {group: group_ids.count(group) for group in set(group_ids)}
        dominant_group = max(group_counts, key=group_counts.get) if group_counts else ""
        boxes = [x.get("face_box") for x in shots if isinstance(x.get("face_box"), dict)]
        # This is only a bounded local discovery hint. It is deliberately not
        # described as semantic understanding; AI or the explicit focus text
        # supplies that layer when available.
        variation = min(1.0, float(np.std(brightness)) * 4 + float(np.std(motion)) * 6) if len(shots) > 1 else 0.0
        local_score = min(1.0, (0.45 if dialogue_text else 0.0) + 0.25 * variation + 0.2 * min(1.0, face_count / max(1, len(shots))) + 0.1 * min(1.0, len(shots) / 5))
        event_id = f"event-{len(events) + 1:04d}"
        for track in subject_tracks:
            track["event_id"] = event_id
        events.append({"id": event_id, "start": round(start, 3), "end": round(end, 3),
                       "duration": round(end - start, 3), "shot_ids": [str(x["id"]) for x in shots],
                       "representative_frames": frames[:3], "representative_frame_times": frame_times[:3],
                       "dialogue": dialogue_text, "dialogue_shot_count": len(dialogue_shots),
                       "dialogue_overlap_seconds": round(dialogue_seconds, 3),
                       "dialogue_word_count": dialogue_word_count,
                       "complete_dialogue_phrase_count": len(complete_dialogue_phrases),
                       "complete_dialogue_word_count": complete_dialogue_words,
                       "complete_dialogue_shot_count": len(complete_dialogue_shots),
                       "face_shot_count": face_count,
                       "reframe_center_x": round(float(np.median(focus_x)) if focus_x else 0.5, 4),
                       "reframe_center_y": round(float(np.median(focus_y)) if focus_y else 0.5, 4),
                       "face_box": boxes[len(boxes) // 2] if boxes else None,
                       "focus_mode": "face_or_subject_track" if face_count else "saliency_or_center",
                       "subject_tracks": subject_tracks, "subject_track_count": len(subject_tracks),
                       "visual_group_ids": sorted(group_counts), "dominant_visual_group": dominant_group,
                       "local_discovery_score": round(local_score, 6), "shot_count": len(shots)})
        current.clear()

    started = time.monotonic()
    for index, shot in enumerate(usable, 1):
        if cancel and cancel():
            raise Cancelled()
        if time.monotonic() - started > config.CINEMATIC_ANALYSIS_TIMEOUT_SECONDS:
            raise TimeoutError("Cinematic event analysis exceeded its configured time limit.")
        if current and (float(shot["end"]) - float(current[0]["start"]) > 11.0 or len(current) >= 6):
            flush()
        current.append(shot)
        if progress and index % 64 == 0:
            progress(0.35 + index / max(1, len(usable)) * 0.65,
                     "event_grouping", index, len(usable), time.monotonic() - started)
    flush()
    result = {"version": SEMANTIC_VERSION, "dialogue_source": "existing-local-files-only" if dialogue else "not_available",
              "events": events}
    _json_write(output_dir / "event-analysis.json", result)
    return events


def _cached_event_analysis_is_current(payload: dict | None, job: dict | None = None) -> bool:
    """Accept only a complete event index from the current semantic schema."""
    if not (isinstance(payload, dict) and payload.get("version") == SEMANTIC_VERSION and
            isinstance(payload.get("events"), list) and bool(payload.get("events"))):
        return False
    provenance = _json_read(_job_file(job, "analysis-provenance.json"), {}) if isinstance(job, dict) else {}
    expected = str((job or {}).get("source_sha256") or "") if isinstance(job, dict) else ""
    recorded = str(provenance.get("source_sha256") or "") if isinstance(provenance, dict) else ""
    return not recorded or not expected or recorded == expected


def _write_analysis_provenance(job: dict, scenes: list[dict], events: list[dict], dialogue: list[dict]) -> None:
    source = Path(str(job.get("source_path") or ""))
    try:
        stat = source.stat()
        source_size, source_mtime = int(stat.st_size), int(stat.st_mtime_ns)
    except OSError:
        source_size, source_mtime = None, None
    _json_write(_job_file(job, "analysis-provenance.json"), {
        "version": "peakcut-analysis-provenance-1",
        "source_sha256": str(job.get("source_sha256") or ""), "source_size": source_size,
        "source_mtime_ns": source_mtime, "scene_analysis_version": "cinematic-scenes-6c",
        "event_analysis_version": SEMANTIC_VERSION, "scene_count": len(scenes or []),
        "event_count": len(events or []), "dialogue_word_count": len(dialogue or []),
        "source_time_space": "canonical_source_seconds", "reused_ai": False})
    _json_write(_job_file(job, "analysis-profile.json"), {
        "version": "peakcut-analysis-profile-1",
        "status": "MEASURED_STAGE_TRANSITIONS" if job.get("stage_profile") else "PARTIAL_NO_STAGE_TIMERS_IN_SOURCE_JOB",
        "stages": list(job.get("stage_profile") or []),
        "scene_count": len(scenes or []), "event_count": len(events or []),
        "dialogue_word_count": len(dialogue or []),
        "cache_reuse": {"scene_analysis": bool(job.get("reuse_cached_scene_analysis")),
                        "event_analysis": bool(job.get("reuse_cached_event_analysis")),
                        "dialogue": bool(job.get("reuse_cached_dialogue"))},
        "note": "Stage timers are recorded on future runs; an incident job without persisted timers is not assigned invented durations."})


def _discover_full_source_dialogue(source: Path, output_dir: Path, source_info: dict, options: dict,
                                   existing: list[dict] | None = None, cancel=None, progress=None) -> list[dict]:
    """Search the whole source before the bounded AI payload is constructed."""
    from . import transcribe

    duration = float(source_info["duration"])
    language = str(options.get("audio_language") or options.get("caption_language") or "en").lower()
    track = _selected_audio_stream(source_info, options)
    if not track:
        return list(existing or [])
    cache_path = output_dir / "dialogue-search.json"
    try:
        source_sha = speech_index.source_sha256(source, cancel=cancel)
    except InterruptedError:
        raise Cancelled()
    metadata = speech_index.cache_metadata(source_sha, track, language, transcribe.model_provenance(language))
    cached = _json_read(cache_path, {})
    full_found = speech_index.load_full_source_index(
        output_dir, metadata=metadata, coverage_report=cached)
    if full_found:
        options["_speech_index_reference"] = _speech_index_reference(
            full_found[0], full_found[1], full_found[1].get("search_scope") or "full_source")
        return _canonical_words(full_found[1].get("words"))
    found = speech_index.load_matching_index(output_dir, metadata)
    previous = found[1] if found else None
    if (previous and isinstance(cached, dict) and cached.get("version") == "cinematic-dialogue-search-2"
            and cached.get("metadata") == metadata and cached.get("status") == "complete"):
        ranges = [tuple(row) for row in cached.get("search_ranges") or []]
        if ranges and speech_index.search_coverage(
                speech_index.window_ranges(ranges, duration), previous, duration)["complete"]:
            options["_speech_index_reference"] = _speech_index_reference(
                found[0], previous, cached.get("search_scope") or "full_source")
            return _canonical_words(previous.get("words"))

    started = time.monotonic()
    def stopped():
        return bool(cancel and cancel()) or time.monotonic() - started > config.CINEMATIC_ANALYSIS_TIMEOUT_SECONDS

    vad = None
    vad_error = ""
    model_path = config.MODELS_DIR / speech_vad.MODEL_FILENAME
    if model_path.is_file():
        try:
            vad = speech_vad.infer_source(source, int(track["audio_ordinal"]), duration, model_path,
                                          cancel=stopped)
        except (OSError, RuntimeError, ValueError) as exc:
            vad_error = str(exc)[:240]
    else:
        vad_error = "Local neural VAD model unavailable; searching continuous source audio."
    if cancel and cancel():
        raise Cancelled()
    if stopped():
        raise TimeoutError("Cinematic full-source dialogue discovery exceeded its configured time limit.")

    ranges, scope = speech_index.full_source_search_ranges(duration, vad, (previous or {}).get("words"))
    if not ranges:
        return list(existing or [])

    def decode(start, end):
        wav = config.TMP_DIR / f"cinematic-dialogue-search-{uuid.uuid4().hex}.wav"
        try:
            media.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{end-start:.3f}",
                       "-i", str(source), "-map", f"0:a:{int(track['audio_ordinal'])}", "-vn",
                       "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)], timeout=300)
            return media.load_audio(wav)
        finally:
            wav.unlink(missing_ok=True)

    def report_progress(current, total, start, end, state):
        if progress:
            progress(current / max(1, total), "dialogue_search", current, total, time.monotonic() - started)

    result = speech_index.build_from_audio(
        metadata, source.name, duration, ranges, decode,
        lambda pcm, lang: transcribe.transcribe(pcm, lang=lang), language,
        existing_index=previous, cancel=stopped, progress=report_progress,
        output_path=speech_index.index_path(output_dir, metadata["cache_key"]))
    index_path = speech_index.index_path(output_dir, metadata["cache_key"])
    result["search_scope"] = scope
    speech_index.atomic_write(index_path, result)
    coverage = speech_index.search_coverage(speech_index.window_ranges(ranges, duration), result, duration)
    words = _canonical_words(result.get("words"))
    status = "complete" if coverage["complete"] and result.get("status") == "complete" else "partial"
    _json_write(cache_path, {"version": "cinematic-dialogue-search-2", "status": status,
                             "metadata": metadata, "language": language, "audio_track": track,
                             "source_duration_seconds": duration, "search_scope": scope,
                             "search_ranges": ranges, "vad_checked_seconds": (vad or {}).get("checked_seconds", 0.0),
                             "vad_error": vad_error, "coverage": coverage,
                             "failures": result.get("build", {}).get("failures") or [],
                             "words": words, "phrases": cinematic_stage6c.merge_dialogue_phrases(words)})
    if cancel and cancel():
        raise Cancelled()
    if result.get("status") == "cancelled":
        raise TimeoutError("Cinematic full-source dialogue discovery exceeded its configured time limit.")
    options["_speech_index_reference"] = _speech_index_reference(index_path, result, scope)
    return words or list(existing or [])


def _discover_dialogue(source: Path, output_dir: Path, source_info: dict, events: list[dict], options: dict,
                       existing: list[dict] | None = None, cancel=None, progress=None) -> list[dict]:
    """Compatibility wrapper for source-wide canonical dialogue discovery.

    The former event-capped implementation is intentionally gone: local
    speech evidence must not inherit the bounded Discovery/Director pool.
    """
    return _discover_full_source_dialogue(source, output_dir, source_info, options,
                                          existing=existing, cancel=cancel, progress=progress)


def _event_candidates(events: list[dict], limit: int = 32) -> list[dict]:
    """Return a bounded but timeline-diverse view of the full event index."""
    if limit is None or len(events) <= limit:
        return list(events)
    limit = max(1, int(limit))
    selected, seen = [], set()
    # Coverage is intentional: the AI sees the whole film's possible themes,
    # not only the sharpest or fastest frames.  The local index still scans
    # every event; this is only the bounded multimodal request payload.
    coverage_slots = min(32, max(1, (limit + 1) // 2))
    for n in range(coverage_slots):
        index = min(len(events) - 1, round((len(events) - 1) * n / max(1, coverage_slots - 1)))
        event = events[int(index)]
        if event["id"] not in seen:
            selected.append(event)
            seen.add(event["id"])
    # Reserve a bounded part of the shortlist for ordered audience cues while
    # retaining a later visual/speech reserve.  Missing ASR therefore remains
    # eligible through the coverage and legacy-score paths.
    audience_target = min(limit, len(selected) + max(0, (limit - len(selected)) // 2))
    for event in sorted(events, key=audience_discovery.event_rank, reverse=True):
        if len(selected) >= audience_target:
            break
        if event["id"] not in seen:
            selected.append(event)
            seen.add(event["id"])
    ranked = sorted(events, key=lambda x: (float(x.get("local_discovery_score") or 0), bool(x.get("dialogue"))), reverse=True)
    for event in ranked:
        if len(selected) >= limit:
            break
        if event["id"] not in seen:
            selected.append(event)
            seen.add(event["id"])
    return sorted(selected, key=lambda x: float(x["start"]))


def _event_recommendation_validation(notes: dict | None, events: list[dict], *,
                                     allowed_event_ids=None, max_items: int = 16,
                                     allow_legacy_source_id: bool = True,
                                     require_reason: bool = False) -> dict:
    """Validate the complete recommendation list, failing closed on one bad row."""
    if not isinstance(notes, dict) or notes.get("status") != "available":
        return {"status": "FAIL", "errors": ["response_not_available"], "recommendations": [],
                "partial_recommendations": [], "recommendation_count": 0,
                "valid_recommendation_count": 0}
    known = {str(x.get("id")) for x in events if isinstance(x, dict) and x.get("id")}
    allowed = known if allowed_event_ids is None else {str(value) for value in allowed_event_ids}
    rows = notes.get("recommendations")
    errors = []
    if not isinstance(rows, list):
        errors.append("recommendations_missing_or_not_array")
        rows = []
    if not rows:
        errors.append("recommendations_empty")
    if len(rows) > max_items:
        errors.append("recommendations_count_exceeded")
    out, seen = {}, set()
    for rank, item in enumerate(rows):
        if not isinstance(item, dict):
            errors.append(f"recommendation_{rank}:not_object")
            continue
        event_value = item.get("event_id")
        if not event_value and allow_legacy_source_id:
            event_value = item.get("source_id")
        event_id = str(event_value or "")
        if not event_id:
            errors.append(f"recommendation_{rank}:event_id_required")
            continue
        if event_id not in known:
            errors.append(f"recommendation_{rank}:unknown_event_id:{event_id}")
            continue
        if event_id not in allowed:
            errors.append(f"recommendation_{rank}:event_id_not_in_request:{event_id}")
            continue
        if event_id in seen:
            errors.append(f"recommendation_{rank}:duplicate_event_id:{event_id}")
            continue
        score_value = item.get("score")
        if isinstance(score_value, bool) or not isinstance(score_value, (int, float)):
            errors.append(f"recommendation_{rank}:score_not_number")
            continue
        try:
            score = float(score_value)
        except (TypeError, ValueError, OverflowError):
            errors.append(f"recommendation_{rank}:score_not_number")
            continue
        if not math.isfinite(score) or not 0 <= score <= 100:
            errors.append(f"recommendation_{rank}:score_out_of_range")
            continue
        reason = str(item.get("reason") or "").strip()
        if require_reason and not reason:
            errors.append(f"recommendation_{rank}:reason_required")
            continue
        row = {"event_id": event_id, "score": score, "rank": rank, "phase": str(item.get("phase") or "")[:40],
               "reason": reason[:240]}
        row_valid = True
        for key in ("story_score", "visual_score"):
            if key in item:
                value = item.get(key)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    errors.append(f"recommendation_{rank}:{key}_not_number")
                    row_valid = False
                    continue
                try:
                    value = float(value)
                except (TypeError, ValueError, OverflowError):
                    errors.append(f"recommendation_{rank}:{key}_not_number")
                    row_valid = False
                    continue
                if not math.isfinite(value) or not 0 <= value <= 100:
                    errors.append(f"recommendation_{rank}:{key}_out_of_range")
                    row_valid = False
                    continue
                row[key] = value
        if row_valid:
            out[event_id] = row
            seen.add(event_id)
    partial = list(out.values())
    if errors:
        return {"status": "FAIL", "errors": errors[:40], "recommendations": [],
                "partial_recommendations": partial, "recommendation_count": len(rows),
                "valid_recommendation_count": len(out)}
    return {"status": "PASS", "errors": [], "recommendations": out,
            "partial_recommendations": partial,
            "recommendation_count": len(rows), "valid_recommendation_count": len(out)}


def _validated_event_recommendations(notes: dict | None, events: list[dict], *,
                                     allowed_event_ids=None, strict_event_id: bool = False) -> dict[str, dict]:
    validation = _event_recommendation_validation(
        notes, events, allowed_event_ids=allowed_event_ids,
        allow_legacy_source_id=not strict_event_id, require_reason=strict_event_id)
    return validation["recommendations"] if validation["status"] == "PASS" else {}


def _compact_director_response_validation(notes: dict | None, director_rows: list[dict],
                                          options: dict | None = None) -> dict:
    """Fail closed when a Final Director references anything outside its payload."""
    if not isinstance(notes, dict):
        return {"status": "FAIL", "errors": ["director_response_not_object"]}
    options = options if isinstance(options, dict) else {}
    errors, seen = [], set()
    for key in ("theme", "concept", "emotional_direction", "opening_hook", "build_up",
                "climax", "resolution", "caption_intent"):
        if not isinstance(notes.get(key), str) or not notes.get(key).strip():
            errors.append(f"{key}_missing")
    allowed_events = {str(row.get("event_id")) for row in director_rows if row.get("event_id")}
    allowed_blocks = {str((row.get("semantic_anchor") or {}).get("block_id"))
                     for row in director_rows if (row.get("semantic_anchor") or {}).get("block_id")}
    allowed_units = {str(unit_id) for row in director_rows
                     for unit_id in ((row.get("semantic_anchor") or {}).get("dialogue_unit_ids") or [])}
    allowed_shots = {str(shot_id) for row in director_rows for shot_id in (row.get("source_shot_ids") or [])}

    scene_order = notes.get("scene_order")
    if not isinstance(scene_order, list):
        errors.append("scene_order_missing_or_not_array")
    else:
        for value in scene_order:
            value = str(value or "")
            if value not in allowed_events:
                errors.append(f"unknown_scene_order_event_id:{value}")
            elif value in seen:
                errors.append(f"duplicate_scene_order_event_id:{value}")
            seen.add(value)

    sequence = notes.get("sequence")
    if not isinstance(sequence, list):
        errors.append("sequence_missing_or_not_array")
    else:
        sequence_seen = set()
        for index, item in enumerate(sequence):
            if not isinstance(item, dict):
                errors.append(f"sequence_{index}:not_object")
                continue
            block_id = str(item.get("block_id") or "")
            if block_id not in allowed_blocks:
                errors.append(f"unknown_sequence_block_id:{block_id}")
            elif block_id in sequence_seen:
                errors.append(f"duplicate_sequence_block_id:{block_id}")
            sequence_seen.add(block_id)
            if not str(item.get("phase") or "").strip():
                errors.append(f"sequence_{index}:phase_missing")
            if item.get("visual_role") is not None and cinematic_stage6d.normalize_visual_role(item.get("visual_role"), "") != str(item.get("visual_role") or "").strip().lower():
                errors.append(f"sequence_{index}:visual_role_invalid")
            if not str(item.get("reason") or "").strip():
                errors.append(f"sequence_{index}:reason_missing")
            if index > 0 and not str(item.get("transition_reason") or "").strip():
                errors.append(f"sequence_{index}:transition_reason_missing")
            required_units = item.get("required_dialogue_unit_ids")
            if not isinstance(required_units, list):
                errors.append(f"sequence_{index}:required_dialogue_unit_ids_missing_or_not_array")
                required_units = []
            for unit_id in required_units:
                if str(unit_id) not in allowed_units:
                    errors.append(f"unknown_sequence_dialogue_unit_id:{unit_id}")

    shot_keys = ["approved_shot_ids"]
    if _is_character_edit(options):
        shot_keys.extend(["target_shot_ids", "context_shot_ids"])
    for key in shot_keys:
        values = notes.get(key)
        if not isinstance(values, list):
            errors.append(f"{key}_missing_or_not_array")
            continue
        values_seen = set()
        for value in values:
            value = str(value or "")
            if value not in allowed_shots:
                errors.append(f"unknown_{key}:{value}")
            elif value in values_seen:
                errors.append(f"duplicate_{key}:{value}")
            values_seen.add(value)
    target_ids = {str(value) for value in notes.get("target_shot_ids") or []}
    context_ids = {str(value) for value in notes.get("context_shot_ids") or []}
    if target_ids & context_ids:
        errors.append("target_context_shot_overlap")
    errors = list(dict.fromkeys(errors))
    return {"status": "PASS" if not errors else "FAIL", "errors": errors,
            "allowed_event_count": len(allowed_events), "allowed_block_count": len(allowed_blocks),
            "allowed_shot_count": len(allowed_shots)}


def _normalize_director_transport_response(notes: dict | None, director_rows: list[dict],
                                            semantic_blocks: list[dict], discovery_recommendations: dict,
                                            options: dict | None = None) -> tuple[dict, dict]:
    """Rebind the small provider answer to the strict local Director contract.

    Sequence block IDs are the only ordering decision sent by the provider.
    Event order, approved shots and Discovery scores are source-bound local
    indexes, so they are restored deterministically and never invented from
    missing provider fields.
    """
    raw = notes if isinstance(notes, dict) else {}
    blocks_by_id = {str(row.get("id")): row for row in semantic_blocks or []
                    if isinstance(row, dict) and row.get("id")}
    rows_by_block = {}
    for row in director_rows or []:
        if not isinstance(row, dict):
            continue
        block_id = str((row.get("semantic_anchor") or {}).get("block_id") or "")
        if block_id:
            rows_by_block.setdefault(block_id, []).append(row)
    sequence = raw.get("sequence")
    scene_order, approved_shots = [], []
    for item in sequence if isinstance(sequence, list) else []:
        if not isinstance(item, dict):
            continue
        block_id = str(item.get("block_id") or "")
        block = blocks_by_id.get(block_id) or {}
        event_id = str(block.get("source_event_id") or "")
        if event_id and event_id not in scene_order:
            scene_order.append(event_id)
        for row in rows_by_block.get(block_id) or []:
            for shot_id in row.get("source_shot_ids") or []:
                shot_id = str(shot_id)
                if shot_id not in approved_shots:
                    approved_shots.append(shot_id)
    if isinstance(discovery_recommendations, dict):
        recommendations = []
        for event_id, row in discovery_recommendations.items():
            if isinstance(row, dict):
                value = dict(row)
                value.setdefault("event_id", str(event_id))
                recommendations.append(value)
    elif isinstance(discovery_recommendations, list):
        recommendations = [dict(row) for row in discovery_recommendations if isinstance(row, dict)]
    else:
        recommendations = []
    normalized = {key: raw.get(key) for key in (
        "theme", "concept", "emotional_direction", "opening_hook", "build_up", "climax",
        "resolution", "caption_intent", "target_character", "target_character_present",
        "target_subject_id", "sequence") if key in raw}
    normalized.update({"scene_order": scene_order, "approved_shot_ids": approved_shots,
                       "target_shot_ids": raw.get("target_shot_ids", []),
                       "context_shot_ids": raw.get("context_shot_ids", []),
                       "recommendations": recommendations})
    validation = _compact_director_response_validation(normalized, director_rows, options)
    return normalized, validation


def _validated_director_shot_ids(notes: dict | None, scenes: list[dict]) -> list[str]:
    if not isinstance(notes, dict) or notes.get("status") != "available":
        return []
    known = {str(x.get("id")) for x in scenes}
    raw = notes.get("approved_shot_ids") or notes.get("shot_ids") or []
    if not isinstance(raw, list):
        return []
    out = []
    for value in raw:
        shot_id = str(value or "")
        if shot_id in known and shot_id not in out:
            out.append(shot_id)
    return out


def _validated_narrative_shot_ids(notes: dict | None, scenes: list[dict], key: str) -> list[str]:
    """Return source shot IDs from the explicit Narrative Director split.

    ``approved_shot_ids`` remains the backwards-compatible target list for
    older cached Director responses.  New Narrative responses should provide
    ``target_shot_ids`` and ``context_shot_ids`` separately so contextual
    faces can never be credited as target identity.
    """
    if not isinstance(notes, dict) or notes.get("status") != "available":
        return []
    known = {str(x.get("id")) for x in scenes or [] if isinstance(x, dict)}
    raw = notes.get(key)
    if not isinstance(raw, list):
        return []
    return list(dict.fromkeys(str(value) for value in raw if str(value) in known))


def _narrative_target_shot_ids(notes: dict | None, scenes: list[dict]) -> list[str]:
    explicit = _validated_narrative_shot_ids(notes, scenes, "target_shot_ids")
    return explicit or _validated_director_shot_ids(notes, scenes)


def _narrative_context_shot_ids(notes: dict | None, scenes: list[dict]) -> list[str]:
    target = set(_narrative_target_shot_ids(notes, scenes))
    return [shot_id for shot_id in _validated_narrative_shot_ids(notes, scenes, "context_shot_ids")
            if shot_id not in target]


def _semantic_blocks(notes: dict | None, events: list[dict], scenes: list[dict], words: list[dict] | None = None,
                     provenance: dict | None = None) -> list[dict]:
    """Return blocks only when their ASR/VAD/scene/source provenance is current."""
    cached = notes.get("semantic_blocks") if isinstance(notes, dict) else None
    cached_provenance = notes.get("semantic_provenance") if isinstance(notes, dict) else None
    if (isinstance(cached, list) and cached and
            (provenance is None or cinematic_stage6e.provenance_matches(cached_provenance, provenance))):
        scene_ids = {str(row.get("id")) for row in scenes or [] if isinstance(row, dict)}
        refreshed = []
        for block in cached:
            if not isinstance(block, dict) or not block.get("id"):
                continue
            item = dict(block)
            intervals = item.get("source_intervals") or []
            item["source_connected"] = bool(intervals) and all(
                str(row.get("source_id")) in scene_ids and
                float(row.get("end") or 0) > float(row.get("start") or 0) for row in intervals)
            refreshed.append(item)
        return refreshed
    return cinematic_stage6d.build_semantic_blocks(events, scenes, words or [])


def _story_complete_units(blocks: list[dict]) -> list[dict]:
    """Return canonical complete units once, in source order."""
    out, seen = [], set()
    for block in sorted(blocks or [], key=lambda row: float(row.get("source_start") or 0)):
        for unit in sorted(block.get("dialogue_units") or [], key=lambda row: float(row.get("start") or 0)):
            unit_id = str(unit.get("id") or "")
            if not unit_id or not unit.get("complete") or unit_id in seen:
                continue
            seen.add(unit_id)
            out.append(unit)
    return out


def _full_source_semantic_cache_is_valid(payload: dict | None, source_sha256: str = "",
                                         source_dir: Path | None = None) -> bool:
    """Accept only an explicitly source-wide semantic artifact.

    ``semantic-blocks.json`` is also used for a selected plan, so its block
    count alone cannot prove source-wide coverage.  The dedicated artifact
    carries scope, source provenance and a reference to a completed full
    speech index; a partial/legacy plan cache fails closed here.
    """
    if not isinstance(payload, dict) or payload.get("semantic_scope") != FULL_SOURCE_SEMANTIC_SCOPE:
        return False
    expected = str(source_sha256 or "").lower()
    recorded = str(payload.get("source_sha256") or "").lower()
    if expected and recorded != expected:
        return False
    blocks = payload.get("blocks")
    provenance = payload.get("semantic_provenance")
    speech_ref = payload.get("speech_index_reference")
    try:
        event_count = int(payload.get("event_count") or 0)
        scene_count = int(payload.get("scene_count") or 0)
        complete_unit_count = int(payload.get("complete_unit_count") or 0)
    except (TypeError, ValueError):
        return False
    if (not isinstance(blocks, list) or not blocks or
            not isinstance(provenance, dict) or provenance.get("source_sha256") != recorded or
            not isinstance(speech_ref, dict) or speech_ref.get("full_source_search") is not True or
            event_count <= 0 or scene_count <= 0 or complete_unit_count <= 0):
        return False
    if source_dir is None:
        return True
    metadata = speech_ref.get("metadata") if isinstance(speech_ref.get("metadata"), dict) else None
    if not metadata:
        return False
    found = speech_index.load_full_source_index(
        source_dir, metadata=metadata,
        coverage_report=_json_read(source_dir / "dialogue-search.json", {}))
    return bool(found)


def _write_full_source_semantic_cache(job: dict, source_info: dict, scenes: list[dict],
                                     events: list[dict], blocks: list[dict], dialogue: list[dict],
                                     options: dict) -> dict:
    """Persist source-wide semantic coverage separately from the selected plan."""
    reference = options.get("_speech_index_reference") if isinstance(options, dict) else None
    reference = reference if isinstance(reference, dict) else {}
    index_path = Path(str(reference.get("path") or "")) if reference.get("path") else None
    index_data = _json_read(index_path, {}) if index_path and index_path.is_file() else {}
    metadata = reference.get("metadata") if isinstance(reference.get("metadata"), dict) else None
    coverage_root = index_path.parent if index_path else Path(str(job.get("dir") or ""))
    if not speech_index.full_source_index_proof(
            index_data, expected_metadata=metadata,
            coverage_report=_json_read(coverage_root / "dialogue-search.json", {})):
        return {"status": "NOT_AVAILABLE", "reason": "complete_full_source_speech_index_required"}
    source_sha = str((metadata or {}).get("source_sha256") or job.get("source_sha256") or "").lower()
    provenance = cinematic_stage6e.semantic_provenance(
        source_sha256=source_sha, asr_reference=reference,
        vad_reference=options.get("_speech_activity_map_reference"), scenes=scenes, events=events)
    units = _story_complete_units(blocks)
    speech_reference = {key: reference.get(key) for key in (
        "version", "metadata", "word_count", "word_fingerprint", "source_duration_seconds",
        "speech_search_scope", "full_source_search", "scene_index_version") if reference.get(key) is not None}
    payload = {
        "version": f"{SEMANTIC_VERSION}-source-cache-1",
        "semantic_scope": FULL_SOURCE_SEMANTIC_SCOPE,
        "source_sha256": source_sha,
        "source_duration_seconds": round(float(source_info.get("duration") or 0), 3),
        "scene_count": len(scenes or []), "event_count": len(events or []),
        "dialogue_word_count": len(dialogue or []), "complete_unit_count": len(units),
        "block_count": len(blocks or []), "speech_index_reference": speech_reference,
        "semantic_provenance": provenance, "blocks": blocks or [],
        "dialogue_units": units,
    }
    _json_write(_job_file(job, FULL_SOURCE_SEMANTIC_CACHE_FILE), payload)
    return {"status": "PASS", "semantic_scope": FULL_SOURCE_SEMANTIC_SCOPE,
            "source_sha256": source_sha, "scene_count": len(scenes or []),
            "event_count": len(events or []), "complete_unit_count": len(units),
            "artifact": FULL_SOURCE_SEMANTIC_CACHE_FILE}


_STORY_DIALOGUE_CUES = {
    "question": (re.compile(r"[?？]"), 0.55),
    "surprise": (re.compile(r"[!！]|\b(?:ого|ой|вау|wow|не думал|не ожидал|серьезно|правда)\b", re.I), 0.45),
    "conflict": (re.compile(r"\b(?:но|зато|нет|ошиб\w*|подвел\w*|не выигр\w*|не смож\w*|опасн\w*|против|не так|хотя|but|however)\b", re.I), 0.85),
    "humor": (re.compile(r"\b(?:смешн\w*|шут\w*|сарказ\w*|прикол\w*|придур\w*|бред\w*|глуп\w*|идиот\w*|haha|lol)\b", re.I), 0.95),
    "number_or_candidate": (re.compile(r"\b(?:\d+|один|два|три|четыре|пять|шесть|семь|восемь|девять|десять|перв\w*|втор\w*|трет\w*|четверт\w*|пят\w*|шест\w*|седьм\w*|восьм\w*|девят\w*|десят\w*)\b", re.I), 0.5),
    "resolution": (re.compile(r"\b(?:решил\w*|решили\w*|получил\w*|получилось|в итоге|поэтому|удач\w*|побед\w*|готов\w*|все|закончил\w*|финал\w*|ответ\w*)\b", re.I), 0.6),
}


def _story_block_dialogue_text(block: dict) -> str:
    """Use source-bound readable dialogue when canonical word text is lossy.

    The canonical index remains the timestamp authority.  Some persisted
    indexes contain replacement characters in ``dialogue_units.text`` while
    Stage 6D's source-bound ``full_original_dialogue`` and context are still
    readable.  This helper is for local editorial ranking only; it never
    changes the words, timestamps, or caption source.
    """
    if not isinstance(block, dict):
        return ""
    original = [str(value) for value in (block.get("full_original_dialogue") or []) if value]
    if original:
        return " ".join(original)
    units = [str(unit.get("text") or "") for unit in block.get("dialogue_units") or []
             if isinstance(unit, dict) and unit.get("text")]
    if units:
        return " ".join(units)
    context = []
    for row in block.get("dialogue_context") or []:
        if not isinstance(row, dict):
            continue
        context.extend([str(row.get("before") or ""), str(row.get("after") or "")])
    return " ".join(value for value in context if value)


def _story_conversation_content(blocks: list[dict], unit_block_ids: list[str], block_by_id: dict | None = None) -> dict:
    block_by_id = block_by_id or {str(row.get("id")): row for row in blocks or [] if isinstance(row, dict)}
    texts = []
    for block_id in dict.fromkeys(str(value) for value in unit_block_ids if value):
        block = block_by_id.get(block_id) or {}
        text = _story_block_dialogue_text(block)
        if text:
            texts.append(text)
    text = " ".join(texts)
    counts = {name: min(8, len(pattern.findall(text))) for name, (pattern, _weight) in _STORY_DIALOGUE_CUES.items()}
    active = [name for name, count in counts.items() if count]
    score = sum(min(count, 4) * weight for name, count in counts.items()
                for _pattern, weight in [_STORY_DIALOGUE_CUES[name]])
    score += min(2.0, len(active) * 0.45)
    replacement_count = text.count("\ufffd")
    readable_ratio = ((len(text) - replacement_count) / len(text)) if text else 0.0
    # Do not let punctuation in a lossy transcript outrank a readable,
    # source-bound turn.  This is only an editorial ranking signal; the
    # canonical word list and its provenance remain unchanged.
    score -= min(3.0, replacement_count * 0.35)
    if not text:
        score -= 1.5
    return {"score": round(score, 4), "features": counts,
            "feature_types": active, "source": "canonical_complete_dialogue_text",
            "text_length": len(text), "replacement_count": replacement_count,
            "readable_ratio": round(readable_ratio, 4),
            "text_quality": "readable" if text and replacement_count == 0 else
            ("lossy" if text else "missing")}


def _story_conversation_arc_candidates(events: list[dict], blocks: list[dict], duration: float | None,
                                       limit: int | None = 12, excluded_intervals=None,
                                       min_duration: float | None = None,
                                       max_duration: float | None = None) -> list[tuple[list[dict], dict]]:
    """Rank bounded contiguous conversations for the existing Stage 6D solver.

    This is a local editorial search, not a second semantic solver.  It ranks
    source-bound windows made from complete canonical units.  The caller may
    try a few already-ranked windows when the first one cannot reach the exact
    requested frame count after visual/caption boundary constraints.
    """
    events = [event for event in events or [] if isinstance(event, dict) and event.get("id")]
    units_by_event = _story_complete_units_by_event(blocks)
    block_by_id = {str(row.get("id")): row for row in blocks or [] if isinstance(row, dict) and row.get("id")}
    unit_owner_by_id = {str(unit.get("id")): str(block.get("id") or "")
                        for block in blocks or []
                        for unit in block.get("dialogue_units") or []
                        if unit.get("complete") and unit.get("id")}
    ranked = {}
    adaptive = duration is None
    target = max(1.0, float(duration or 0))
    lower_bound = max(1.0, float(min_duration or STORY_MIN_DURATION_SECONDS))
    upper_bound = max(lower_bound, float(max_duration or STORY_MAX_DURATION_SECONDS))
    excluded = []
    for row in excluded_intervals or []:
        if not isinstance(row, dict):
            continue
        try:
            left, right = float(row.get("start")), float(row.get("end"))
        except (TypeError, ValueError):
            continue
        if right > left:
            excluded.append((left, right))
    for left in range(len(events)):
        units_by_id = {}
        for right in range(left, min(len(events), left + 24)):
            event = events[right]
            if not adaptive and excluded and any(float(event.get("end") or 0) > start and float(event.get("start") or 0) < end
                                for start, end in excluded):
                # Do not let a candidate that starts before an already used
                # interval bridge through it into a later story.  The source
                # interval exclusion is an editorial boundary, not merely a
                # penalty applied after the candidate has been built.
                break
            for unit in units_by_event.get(str(event.get("id")), []):
                units_by_id[str(unit["id"])] = unit
            units = sorted(units_by_id.values(), key=lambda row: float(row.get("start") or 0))
            if len(units) < 3:
                continue
            unit_gaps = [max(0.0, float(following.get("start") or 0) -
                             float(current.get("end") or 0))
                         for current, following in zip(units, units[1:])]
            max_dialogue_gap = max(unit_gaps or [0.0])
            if max_dialogue_gap > STORY_MAX_UNPROVEN_DIALOGUE_GAP_SECONDS:
                # A long unanalysed/speech-free interval is not a story
                # connection.  Start a later candidate from the next event
                # instead of bridging it merely to reach 30--60 seconds.
                break
            first = float(units[0].get("start") or 0)
            last = max(float(unit.get("end") or first) for unit in units)
            if adaptive and story_ranking.overlaps_consumed(first, last, excluded):
                # The event envelope may cover a distinct unused story.
                # Only canonical story bounds are evidence of consumption.
                break
            speech = sum(max(0.0, float(unit.get("end") or 0) - float(unit.get("start") or 0))
                         for unit in units)
            span = max(0.0, last - first)
            if adaptive:
                # Adaptive Story is bounded by complete source units.  There
                # is deliberately no midpoint target: a shorter complete
                # conversation wins over padding an already finished story.
                if span < lower_bound - (1.0 / FPS) or span > upper_bound + (1.0 / FPS):
                    continue
            elif span < target * 0.72:
                continue
            if not adaptive and span > target + 45.0 and speech >= target * 0.75:
                # A very long sparse window is a montage reservoir, not a
                # compact conversation.  A moderately longer window is still
                # useful when it contains a complete question/answer/turn and
                # gives the Stage 6D solver enough source-bound alternatives.
                continue
            unit_block_ids = [unit_owner_by_id.get(str(unit_id), "") for unit_id in units_by_id]
            content = _story_conversation_content(blocks, unit_block_ids, block_by_id)
            active_event_indexes = [index for index in range(left, right + 1)
                                    if units_by_event.get(str(events[index].get("id")))]
            if not active_event_indexes:
                continue
            active_right = max(active_event_indexes)
            selected_events = events[left:active_right + 1]
            audience = audience_discovery.diagnostics(
                (unit.get("text") for unit in units),
                event_ids=[event.get("id") for event in selected_events],
                source_start=first,
                source_end=last,
            )
            # A complete conversation near the requested length still wins,
            # but content cues now reward an actual turn, surprise, conflict,
            # humor, numbers/candidates and a response instead of only speech
            # seconds and unit count.  All cues come from the canonical,
            # source-bound transcript; no dramatic phases are invented here.
            if adaptive:
                speech_density = speech / max(0.001, span)
                score = min(3.0, speech_density * 3.0)
                score += min(1.5, len(units) * 0.08)
                # Transcript regexes are weak local evidence.  Cap their
                # contribution and give the ordered setup/payoff proxy an
                # equal bounded reserve so repeated questions, profanity or
                # cue-heavy text cannot dominate the source-bound ranking.
                content_contribution = min(2.5, max(0.0, content["score"] * 0.15))
                audience_contribution = min(2.5, max(0.0, audience["score"]))
                score += content_contribution
                score += audience_contribution
                score -= max(0.0, span - lower_bound) * 0.012
            else:
                score = (min(speech, target) / target) * 4.0
                score -= abs(speech - target) / target * 2.2
                score -= max(0.0, span - target) / target * 1.5
                score += min(1.5, len(units) * 0.08)
                content_contribution = min(3.0, max(-3.0, content["score"] * 0.25))
                audience_contribution = min(2.5, max(0.0, audience["score"] * 0.5))
                score += content_contribution
                score += audience_contribution
                score -= max(0, right - left - 12) * 0.015
            key = (round(score, 6), round(content["score"], 6), round(min(speech, target), 6),
                   round(audience["score"], 6), -round(span, 6), -left)
            content["audience"] = audience
            ranked[(left, active_right)] = (key, left, active_right, units, speech, span,
                                             content, max_dialogue_gap,
                                             content_contribution, audience_contribution)
            if ((not adaptive and span >= target + 45.0 and speech >= target * 0.75) or
                    (adaptive and span >= upper_bound)):
                break
    candidates = []
    ordered_ranked = sorted(ranked.values(), key=lambda row: row[0], reverse=True)
    if limit is not None:
        ordered_ranked = ordered_ranked[:max(1, int(limit or 1))]
    for _key, left, right, units, speech, span, content, max_dialogue_gap, content_contribution, audience_contribution in ordered_ranked:
        selected = events[left:right + 1]
        unit_intervals = [{"unit_id": str(unit.get("id")),
                           "start": round(float(unit.get("start") or 0), 3),
                           "end": round(float(unit.get("end") or 0), 3),
                           "kind": "complete_canonical_dialogue_unit"}
                          for unit in units]
        story_start = min((row["start"] for row in unit_intervals), default=0.0)
        story_end = max((row["end"] for row in unit_intervals), default=story_start)
        technical_start = min((float(row.get("start") or 0) for row in selected), default=story_start)
        technical_end = max((float(row.get("end") or 0) for row in selected), default=story_end)
        audience = content["audience"]
        source_text = " ".join(str(unit.get("text") or "").strip() for unit in units).strip()
        candidates.append((selected, {
            "status": "PASS", "event_ids": [str(row.get("id")) for row in selected],
            # source_start/source_end are canonical story bounds.  The event
            # envelope is retained separately as technical reserve and must
            # not participate in deduplication or editorial claims.
            "source_start": round(story_start, 3), "source_end": round(story_end, 3),
            "story_start": round(story_start, 3), "story_end": round(story_end, 3),
            "complete_unit_ids": [str(unit.get("id")) for unit in units],
            "complete_unit_count": len(units),
            "speech_seconds": round(speech, 3), "source_span_seconds": round(span, 3),
            "required_dialogue_unit_intervals": unit_intervals,
            "selected_source_intervals": [dict(row) for row in unit_intervals],
            "necessary_context": {"status": "NOT_INFERRED", "source_intervals": []},
            "technical_event_reserve": {
                "status": "TECHNICAL_ONLY", "start": round(technical_start, 3),
                "end": round(technical_end, 3),
                "event_ids": [str(row.get("id")) for row in selected],
                "reason": "event grouping and canonical-unit membership; not story evidence",
            },
            "planned_natural_duration_seconds": round(span, 3),
            "content_score": content["score"], "content_features": content["features"],
            "content_feature_types": content["feature_types"],
            "content_contribution": round(content_contribution, 4),
            "audience_score": audience.get("score", 0.0),
            "audience_score_origin": audience.get("evidence_type") or "local_heuristic",
            "audience_contribution": round(audience_contribution, 4),
            "rank_score": round(float(_key[0]), 4),
            "audience_discovery": audience,
            "hook": list(audience.get("hook_evidence") or []),
            "setup_payoff": list(audience.get("patterns") or []),
            "category": list(audience.get("categories") or []),
            "content_summary": source_text[:600],
            "missing_context": audience.get("missing_context") or "not_inferred_by_local_heuristic",
            "evidence_limitations": [
                "audience_score_is_local_heuristic",
                "artistic_acceptance_requires_independent_review",
            ],
            "max_dialogue_gap_seconds": round(max_dialogue_gap, 3),
            "method": ("contiguous_event_window_complete_canonical_units_content_ranked_adaptive_natural_bounds"
                        if adaptive else
                        "contiguous_event_window_complete_canonical_units_content_ranked")}))
    return candidates


def _select_diverse_story_arcs(arcs: list[tuple[list[dict], dict]], limit: int = 12) -> list[tuple[list[dict], dict]]:
    """Keep high-scoring complete conversations while suppressing one local cluster.

    The score remains the primary order.  A candidate is admitted only when it
    contributes a non-overlapping source interval and event run.  If the source
    genuinely contains fewer usable conversations, return fewer candidates
    instead of presenting overlapping windows as different story moments.
    """
    # Callers already bound the candidate pool.  Scan that bounded pool in
    # score order so one strong local cluster cannot hide later source arcs.
    ordered = list(arcs or [])
    selected = []

    def story_interval(report: dict) -> tuple[float, float]:
        try:
            start = float(report.get("story_start", report.get("source_start")) or 0)
            end = float(report.get("story_end", report.get("source_end", start)) or start)
        except (TypeError, ValueError):
            return 0.0, 0.0
        return start, max(start, end)

    for candidate in ordered:
        _events, report = candidate
        start, end = story_interval(report)
        unit_ids = {str(value) for value in (report.get("complete_unit_ids") or []) if value}
        overlaps = False
        for _chosen_events, chosen_report in selected:
            chosen_start, chosen_end = story_interval(chosen_report)
            overlap = max(0.0, min(end, chosen_end) - max(start, chosen_start))
            chosen_units = {str(value) for value in (chosen_report.get("complete_unit_ids") or []) if value}
            if overlap > 0.001 or (unit_ids and chosen_units and unit_ids & chosen_units):
                overlaps = True
                break
        if overlaps:
            continue
        else:
            selected.append(candidate)
        if len(selected) >= max(1, int(limit or 1)):
            break
    return selected


def _batch_discovery_shared_path(job: dict, options: dict) -> Path | None:
    """Return the immutable batch-level Discovery checkpoint, when configured."""
    if int(options.get("batch_total") or 1) <= 1:
        return None
    raw = str(options.get("batch_shared_ledger_path") or "").strip()
    return Path(raw).with_name("ai-discovery-shared.json") if raw else None


def _batch_discovery_scope_options(options: dict) -> dict:
    """Build the one source-wide Discovery scope shared by all batch children."""
    scoped = dict(options)
    scoped["batch_index"] = 0
    scoped["batch_excluded_source_intervals"] = []
    return scoped


def _load_batch_discovery_shared(job: dict, options: dict, payload: dict, events: list[dict]) -> dict | None:
    """Reuse only a validated, paid, source-bound Discovery response from child 0."""
    path = _batch_discovery_shared_path(job, options)
    if not path or int(options.get("batch_index") or 0) <= 0 or not path.is_file():
        return None
    cached = _json_read(path, {})
    if not isinstance(cached, dict) or cached.get("source_sha256") != job.get("source_sha256"):
        return None
    if cached.get("model") != options.get("discovery_model") or cached.get("paid_call_made") is not True:
        return None
    current_ids = [str(row.get("event_id")) for row in payload.get("discovery_rows") or []]
    if cached.get("candidate_event_ids") != current_ids:
        return None
    expected_payload = cached.get("payload") if isinstance(cached.get("payload"), dict) else {}
    current_payload = cinematic_ai.payload_manifest(payload.get("discovery_prompt") or "",
                                                   payload.get("discovery_images") or [])
    if (expected_payload.get("prompt_sha256") != current_payload.get("prompt_sha256") or
            expected_payload.get("images") != current_payload.get("images")):
        return None
    response = cached.get("response")
    validation = _event_recommendation_validation(
        {"status": "available", "recommendations": (response or {}).get("recommendations")
         if isinstance(response, dict) else []}, events, allowed_event_ids=current_ids,
        max_items=14, allow_legacy_source_id=False, require_reason=False)
    return cached if validation.get("status") == "PASS" else None


def _write_batch_discovery_shared(job: dict, options: dict, payload: dict, response: dict,
                                  model: str, audit: dict, generation_status: str):
    """Persist a minimal source-bound Discovery checkpoint after validation."""
    path = _batch_discovery_shared_path(job, options)
    if not path or int(options.get("batch_index") or 0) != 0:
        return
    manifest = _json_read(_job_file(job, "ai-request-discovery.json"), {})
    if not isinstance(manifest, dict) or manifest.get("paid_call_made") is not True:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    _json_write(path, {
        "version": "cinematic-batch-discovery-1",
        "source_sha256": job.get("source_sha256"),
        "model": model,
        "paid_call_made": True,
        "candidate_event_ids": [str(row.get("event_id")) for row in payload.get("discovery_rows") or []],
        "payload": cinematic_ai.payload_manifest(payload.get("discovery_prompt") or "",
                                                  payload.get("discovery_images") or []),
        "response": response,
        "response_hash": ai_budget.response_hash(response),
        "generation_status": generation_status,
        "provider_usage": {key: audit.get(key) for key in (
            "input_tokens", "output_tokens", "provider_cost_usd", "provider_request_id",
            "provider_name", "finish_reason", "reasoning_tokens", "structured_output_mode",
            "raw_response_sha256") if audit.get(key) is not None},
    })


def _story_conversation_arc(events: list[dict], blocks: list[dict], duration: float,
                            options: dict | None = None) -> tuple[list[dict], dict]:
    options = options if isinstance(options, dict) else {}
    candidate_duration, candidate_bounds = _story_candidate_search_args(options)
    candidates = _story_conversation_arc_candidates(
        events, blocks, candidate_duration if _is_adaptive_story(options) else duration, limit=24,
        excluded_intervals=options.get("batch_excluded_source_intervals") or [],
        **candidate_bounds)
    candidates = _select_diverse_story_arcs(candidates, limit=24)
    ordinal = story_ranking.batch_ordinal(options) if _is_adaptive_story(options) else max(0, int(options.get("batch_index") or 0))
    if ordinal and len(candidates) <= ordinal:
        return [], {"status": "NOT_FOUND", "reason": "no unused compact complete dialogue window",
                    "requested_batch_index": ordinal, "available_distinct_arcs": len(candidates)}
    candidates = candidates[ordinal:ordinal + 1] if ordinal else candidates[:1]
    if not candidates:
        return [], {"status": "NOT_FOUND", "reason": "no compact complete dialogue window"}
    return candidates[0]


def _story_solver_blocks(blocks: list[dict], events: list[dict], scenes: list[dict], arc: list[dict]) -> list[dict]:
    """Build non-overlapping source-bound solver blocks from canonical units.

    The canonical index remains unchanged.  Each local block owns the complete
    units of one source event and only the scene partitions spanning those unit
    boundaries, which prevents overlapping event envelopes from looking like
    duplicate montage capacity.
    """
    by_event = _semantic_block_by_event(blocks)
    blocks_by_event = _story_blocks_by_event(blocks)
    scenes = [row for row in scenes or [] if isinstance(row, dict) and not row.get("excluded")]
    out, seen, seen_units = [], set(), set()
    previous_right = float("-inf")
    for event in arc or []:
        event_id = str(event.get("id") or "")
        preferred_block_id = str(event.get("_story_block_id") or "")
        original = next((row for row in blocks or []
                         if str(row.get("id") or "") == preferred_block_id), None)
        if original is None:
            candidates = blocks_by_event.get(event_id) or []
            if len(candidates) > 1:
                original = dict(candidates[0])
                original["id"] = f"story-aggregate::{event_id}"
                units, intervals, seen_unit_ids, seen_intervals = [], [], set(), set()
                for candidate in candidates:
                    for unit in candidate.get("dialogue_units") or []:
                        unit_id = str(unit.get("id") or "")
                        if unit_id and unit_id not in seen_unit_ids:
                            units.append(dict(unit))
                            seen_unit_ids.add(unit_id)
                    for interval in candidate.get("source_intervals") or []:
                        signature = (str(interval.get("source_id") or ""),
                                     round(float(interval.get("start") or 0), 3),
                                     round(float(interval.get("end") or 0), 3))
                        if signature not in seen_intervals:
                            intervals.append(dict(interval))
                            seen_intervals.add(signature)
                units.sort(key=lambda unit: (float(unit.get("start") or 0), str(unit.get("id") or "")))
                intervals.sort(key=lambda interval: (float(interval.get("start") or 0),
                                                     float(interval.get("end") or 0)))
                original["dialogue_units"] = units
                original["source_intervals"] = intervals
                if intervals:
                    original["source_start"] = min(float(row.get("start") or 0) for row in intervals)
                    original["source_end"] = max(float(row.get("end") or 0) for row in intervals)
            elif candidates:
                original = candidates[0]
        original = original or by_event.get(event_id) or {}
        block_id = str(original.get("id") or "")
        if not block_id or block_id in seen:
            continue
        selected_unit_ids = {str(value) for value in (event.get("_story_unit_ids") or []) if value}
        selected_unit_starts = [
            _story_unit_bounds(unit)[0] for unit in (original.get("dialogue_units") or [])
            if str(unit.get("id") or "") in selected_unit_ids and _story_unit_bounds(unit)[1] > 0
        ]
        selected_unit_floor = min(selected_unit_starts) if selected_unit_starts else None
        units = [dict(unit) for unit in (original.get("dialogue_units") or [])
                 if unit.get("complete") and str(unit.get("id") or "") not in seen_units and
                 (not selected_unit_ids or selected_unit_floor is None or
                  _story_unit_bounds(unit)[0] >= selected_unit_floor - 0.001)]
        if not units:
            continue
        seen_units.update(str(unit.get("id") or "") for unit in units if unit.get("id"))
        unit_bounds = [(left, right) for left, right in
                       (_story_unit_bounds(unit) for unit in units)
                       if right > left + 0.001]
        if not unit_bounds:
            continue
        unit_left = min(left for left, right in unit_bounds)
        unit_right = max(right for left, right in unit_bounds)
        # Overlapping event envelopes are common around a visual cut. Their
        # lead/tail cannot partition a Story sequence because that would either
        # duplicate a source interval or cut a unit owned by the next event.
        # Partition by complete units; source pauses inside that range remain
        # available as natural audio context.
        left, right = unit_left, unit_right
        left = max(left, previous_right)
        if left > unit_left + 0.001:
            left = unit_left
        if right <= left + 0.001:
            continue
        intervals = []
        for scene in scenes:
            scene_left = float(scene.get("start") or 0)
            scene_right = float(scene.get("end") or scene_left)
            clipped_left = max(left, scene_left)
            clipped_right = min(right, scene_right)
            if clipped_right <= clipped_left + 0.001:
                continue
            intervals.append({"source_id": str(scene.get("id")), "start": round(clipped_left, 3),
                              "end": round(clipped_right, 3)})
        if not intervals:
            continue
        # Scene analysis is frame-quantized while canonical word boundaries
        # are retained in source seconds.  Preserve a tiny trailing source
        # remainder when it is only a frame-boundary rounding difference;
        # otherwise the last canonical word would be cut at a shot boundary.
        trailing_gap = right - float(intervals[-1].get("end") or right)
        if 0.0 < trailing_gap <= (2.0 / FPS) + 0.001:
            intervals[-1]["end"] = round(right, 3)
            intervals[-1]["source_boundary_extension"] = {
                "status": "PASS", "seconds": round(trailing_gap, 6),
                "reason": "canonical_complete_unit_end_within_scene_frame_rounding_tolerance",
            }
        item = dict(original)
        item.update({"source_event_id": event_id, "source_event_ids": [event_id],
                     "source_start": round(left, 3), "source_end": round(right, 3),
                     "duration": round(right - left, 3), "source_intervals": intervals,
                     "source_connected": True,
                     "dialogue_units": units,
                     "allowed_edit_boundaries": sorted(set(
                         [round(left, 3), round(right, 3)] +
                         [round(float(unit.get("start") or 0), 3) for unit in units] +
                         [round(float(unit.get("end") or 0), 3) for unit in units]))})
        out.append(item)
        seen.add(block_id)
        previous_right = right
    return out


def _story_unit_bounds(unit: dict) -> tuple[float, float]:
    word_starts, word_ends = [], []
    for word in unit.get("words") or []:
        try:
            word_starts.append(float(word.get("s", word.get("source_s"))))
            word_ends.append(float(word.get("e", word.get("source_e"))))
        except (AttributeError, TypeError, ValueError):
            continue
    if word_starts and word_ends:
        left, right = min(word_starts), max(word_ends)
        return left, max(left, right)
    starts, ends = [], []
    for key, values in (("start", starts), ("end", ends)):
        try:
            value = float(unit.get(key))
        except (AttributeError, TypeError, ValueError):
            continue
        values.append(value)
    if not starts or not ends:
        return 0.0, 0.0
    left, right = min(starts), max(ends)
    return left, max(left, right)


def _story_reconcile_unit_word_bounds(blocks: list[dict], canonical_words: list[dict] | None) -> None:
    """Align complete-unit boundaries with the current source ASR words."""
    canonical = [word for word in canonical_words or [] if isinstance(word, dict)]
    if not canonical:
        return
    for block in blocks or []:
        for unit in block.get("dialogue_units") or []:
            if not unit.get("complete"):
                continue
            for word in unit.get("words") or []:
                try:
                    start = float(word.get("s", word.get("source_s")))
                    end = float(word.get("e", word.get("source_e")))
                except (AttributeError, TypeError, ValueError):
                    continue
                text = speech_index.normalised_text(word.get("w"))
                matches = []
                for candidate in canonical:
                    try:
                        candidate_start = float(candidate.get("s", candidate.get("source_s")))
                        candidate_end = float(candidate.get("e", candidate.get("source_e")))
                    except (AttributeError, TypeError, ValueError):
                        continue
                    if speech_index.normalised_text(candidate.get("w")) != text:
                        continue
                    overlap = min(end, candidate_end) - max(start, candidate_start)
                    if overlap > 0.02 or (abs(start - candidate_start) <= 0.12 and
                                          abs(end - candidate_end) <= 0.20):
                        matches.append((max(0.0, overlap), abs(start - candidate_start), candidate))
                if not matches:
                    continue
                candidate = max(matches, key=lambda row: (row[0], -row[1]))[2]
                # The current source-bound index is authoritative for the
                # word's duration.  Unioning an older bound with it can carry
                # a trailing word through a real pause and make remapping
                # appear to lose the next caption event.
                word["s"], word["e"] = round(float(candidate.get("s", candidate.get("source_s"))), 3), \
                    round(float(candidate.get("e", candidate.get("source_e"))), 3)
                word["source_s"], word["source_e"] = word["s"], word["e"]
            bounds = [_story_unit_bounds(unit)]
            if bounds[0][1] > bounds[0][0]:
                unit["start"], unit["end"] = bounds[0]


def _story_atomic_dialogue_blocks(blocks: list[dict], scenes: list[dict]) -> list[dict]:
    """Split a local Story reserve at complete dialogue-unit boundaries."""
    by_id = {str(scene.get("id")): scene for scene in scenes or [] if isinstance(scene, dict)}
    atomic = []
    for block in blocks or []:
        parent_id = str(block.get("id") or "")
        units = sorted((dict(unit) for unit in block.get("dialogue_units") or [] if unit.get("complete")),
                       key=lambda unit: (_story_unit_bounds(unit)[0], str(unit.get("id") or "")))
        for unit in units:
            left, right = _story_unit_bounds(unit)
            if right <= left + 0.001:
                continue
            intervals = []
            for interval in block.get("source_intervals") or []:
                interval_left = max(left, float(interval.get("start") or 0))
                interval_right = min(right, float(interval.get("end") or interval_left))
                if interval_right <= interval_left + 0.001:
                    continue
                interval_row = {"source_id": str(interval.get("source_id") or ""),
                                "start": round(interval_left, 3), "end": round(interval_right, 3),
                                "source_interval_kind": "complete_dialogue_unit"}
                if interval.get("dialogue_boundary_evidence"):
                    interval_row["dialogue_boundary_evidence"] = interval["dialogue_boundary_evidence"]
                intervals.append(interval_row)
            if not intervals:
                continue
            atomic.append({
                "id": f"{parent_id}::unit-{str(unit.get('id') or len(atomic))}",
                "source_event_id": str(block.get("source_event_id") or ""),
                "source_event_ids": [str(value) for value in block.get("source_event_ids") or
                                     [block.get("source_event_id")] if value],
                "source_start": round(left, 3), "source_end": round(right, 3),
                "duration": round(right - left, 3), "source_intervals": intervals,
                "source_connected": True, "dialogue_units": [unit],
                "required_dialogue_unit_ids": [str(unit.get("id"))],
                "block_type": "dialogue_unit", "action_or_emotion": block.get("action_or_emotion"),
                "dramaturgical_function": block.get("dramaturgical_function"),
                "parent_semantic_block_id": parent_id,
            })
    return atomic


def _story_safe_gap_blocks(source: Path | None, source_info: dict | None, scenes: list[dict],
                           selected_blocks: list[dict], all_blocks: list[dict], options: dict) -> list[dict]:
    """Create optional blocks only for measured pauses between atomic units."""
    if not source or not isinstance(source_info, dict):
        return []
    ordered = sorted((row for row in selected_blocks or [] if row.get("dialogue_units")),
                     key=lambda row: (float(row.get("source_start") or 0), str(row.get("id") or "")))
    all_units = [unit for block in all_blocks or [] for unit in block.get("dialogue_units") or []]
    scene_rows = sorted((scene for scene in scenes or [] if isinstance(scene, dict) and not scene.get("excluded")),
                        key=lambda row: (float(row.get("start") or 0), str(row.get("id") or "")))
    gaps = []
    for current, following in zip(ordered, ordered[1:]):
        left = float(current.get("source_end") or 0)
        right = float(following.get("source_start") or left)
        if right > left + 1.0 / FPS:
            gaps.append((left, right))
    if ordered:
        left = float(ordered[-1].get("source_end") or 0)
        following_units = sorted((_story_unit_bounds(unit) for unit in all_units if _story_unit_bounds(unit)[0] > left + 0.001),
                                 key=lambda bounds: bounds[0])
        right = following_units[0][0] if following_units else left
        if right > left + 1.0 / FPS:
            gaps.append((left, right))
    output = []
    for gap_index, (gap_left, gap_right) in enumerate(gaps):
        for scene in scene_rows:
            scene_left = max(gap_left, float(scene.get("start") or gap_left))
            scene_right = min(gap_right, float(scene.get("end") or gap_right))
            if scene_right <= scene_left + 1.0 / FPS:
                continue
            safe_ranges, evidence = _safe_visual_intervals_from_vad(
                source, source_info, scene_left, scene_right, options=options)
            for range_index, (safe_left, safe_right) in enumerate(safe_ranges or [], 1):
                safe_left, safe_right = float(safe_left), float(safe_right)
                if safe_right <= safe_left + 1.0 / FPS or any(
                        safe_right > float(unit.get("start") or 0) and
                        safe_left < float(unit.get("end") or unit.get("start") or 0)
                        for unit in all_units):
                    continue
                interval_evidence = dict(evidence or {})
                interval_evidence["safe_intervals"] = [{"start": round(safe_left, 3),
                                                         "end": round(safe_right, 3)}]
                block_id = f"story-vad-gap-{gap_index:03d}-{str(scene.get('id') or 'scene')}-{range_index:02d}"
                output.append({
                    "id": block_id, "source_event_id": block_id, "source_event_ids": [block_id],
                    "source_start": round(safe_left, 3), "source_end": round(safe_right, 3),
                    "duration": round(safe_right - safe_left, 3), "source_connected": True,
                    "source_intervals": [{"source_id": str(scene.get("id")), "start": round(safe_left, 3),
                                          "end": round(safe_right, 3),
                                          "source_interval_kind": "vad_safe_visual_subinterval",
                                          "dialogue_boundary_evidence": interval_evidence}],
                    "dialogue_units": [], "required_dialogue_unit_ids": [],
                    "block_type": "visual_interlude", "action_or_emotion": "measured source pause",
                    "dramaturgical_function": "source-backed pause between complete dialogue units",
                    "safe_interlude_evidence": interval_evidence,
                })
    return sorted(output, key=lambda row: (float(row.get("source_start") or 0), str(row.get("id") or "")))


def _story_safe_interlude_blocks(source: Path | None, source_info: dict | None,
                                 scenes: list[dict], selected_blocks: list[dict],
                                 all_blocks: list[dict], options: dict) -> list[dict]:
    """Expose only an explicitly measured source pause after a Story reserve.

    A local Story plan may need a few frames beyond its complete dialogue
    units.  The extension must come from the next source scene and an explicit
    speech-free VAD interval; missing evidence never creates capacity here.
    """
    if not source or not isinstance(source_info, dict) or not selected_blocks:
        return []
    last_end = max(float(block.get("source_end") or 0) for block in selected_blocks)
    if last_end <= 0:
        return []
    dialogue_units = [unit for block in all_blocks or []
                      for unit in block.get("dialogue_units") or []]
    ordered_scenes = sorted((scene for scene in scenes or []
                             if isinstance(scene, dict) and not scene.get("excluded")),
                            key=lambda row: (float(row.get("start") or 0), str(row.get("id") or "")))
    candidates = [scene for scene in ordered_scenes
                  if float(scene.get("end") or 0) > last_end + 0.001 and
                  float(scene.get("start") or 0) <= last_end + 0.5]
    for scene in candidates[:3]:
        scene_start = max(last_end, float(scene.get("start") or last_end))
        scene_end = min(float(scene.get("end") or scene_start), scene_start + 3.0)
        if scene_end <= scene_start + 1.0 / FPS:
            continue
        safe_ranges, evidence = _safe_visual_intervals_from_vad(
            source, source_info, scene_start, scene_end, options=options)
        if not isinstance(evidence, dict) or not safe_ranges:
            continue
        safe_rows = []
        for safe_start, safe_end in safe_ranges:
            safe_start, safe_end = float(safe_start), float(safe_end)
            if safe_end <= safe_start + 1.0 / FPS:
                continue
            if any(safe_end > float(unit.get("start") or 0) and
                   safe_start < float(unit.get("end") or unit.get("start") or 0)
                   for unit in dialogue_units):
                continue
            safe_rows.append((safe_start, safe_end))
        if not safe_rows:
            continue
        rows = []
        for index, (safe_start, safe_end) in enumerate(safe_rows, 1):
            interval_evidence = dict(evidence)
            interval_evidence["safe_intervals"] = [{"start": round(safe_start, 3),
                                                     "end": round(safe_end, 3)}]
            rows.append({
                "source_id": str(scene.get("id")), "start": round(safe_start, 3),
                "end": round(safe_end, 3), "source_interval_kind": "vad_safe_visual_subinterval",
                "dialogue_boundary_evidence": interval_evidence,
                "safe_interlude_ordinal": index,
            })
        return [{
            "id": f"story-vad-interlude-{str(scene.get('id') or 'scene')}",
            "source_event_id": f"story-vad-interlude-{str(scene.get('id') or 'scene')}",
            "source_event_ids": [f"story-vad-interlude-{str(scene.get('id') or 'scene')}"],
            "source_start": round(rows[0]["start"], 3),
            "source_end": round(rows[-1]["end"], 3),
            "duration": round(sum(row["end"] - row["start"] for row in rows), 3),
            "source_intervals": rows,
            "source_connected": True,
            "dialogue_units": [], "required_dialogue_unit_ids": [],
            "block_type": "visual_interlude", "action_or_emotion": "measured source pause",
            "dramaturgical_function": "source-backed pause after complete dialogue",
            "safe_interlude_evidence": evidence,
        }]
    return []


def _story_scene_visual_quality(scene: dict) -> dict:
    face_box = _story_box(scene.get("face_box"))
    face_area = (face_box["w"] * face_box["h"]) if face_box else 0.0
    sharpness = max(0.0, float(scene.get("sharpness") or 0.0))
    # This is a ranking hint for source-backed variants, not an identity or
    # artistic acceptance gate.  A visible, reasonably sharp face gets a
    # preference; a reaction/context shot remains eligible when it is the
    # only source-backed option.
    score = (2.5 if face_box else 0.0) + min(1.0, face_area * 8.0)
    score += min(0.8, sharpness / 260.0)
    score += min(0.35, len(scene.get("subject_detections") or []) * 0.12)
    return {"score": round(score, 4), "face_present": bool(face_box),
            "face_area": round(face_area, 6), "sharpness": round(sharpness, 3),
            "subject_count": len(scene.get("subject_detections") or []),
            "source": "scene_face_sharpness_subject_selection"}


def _story_solver_candidates(blocks: list[dict], scenes: list[dict]) -> list[dict]:
    by_id = {str(row.get("id")): row for row in scenes or [] if isinstance(row, dict)}
    candidates = []
    for block in blocks or []:
        block_id = str(block.get("id") or "")
        for index, interval in enumerate(block.get("source_intervals") or []):
            scene = by_id.get(str(interval.get("source_id")))
            if not scene:
                continue
            left = float(interval.get("start") or scene.get("start") or 0)
            right = float(interval.get("end") or scene.get("end") or left)
            if right <= left:
                continue
            item = dict(scene)
            item.update({"id": f"{scene.get('id')}::story-{block_id}-{index}",
                         "start": round(left, 3), "end": round(right, 3),
                         "duration": round(right - left, 3), "source_in": round(left, 3),
                         "source_out": round(right, 3),
                         "source_interval_kind": interval.get("source_interval_kind"),
                         "_semantic_block_id": block_id,
                         "semantic_block_id": block_id, "_semantic_event_id": block.get("source_event_id"),
                         "anchor_class": "story_visual_subject",
                         "identity_evidence": {"status": "not_confirmed", "identity_credited": False,
                                                "source": "cinematic_story_visual_role"},
                         "crop_evidence": {"status": "not_required", "source": "existing_reframe_center"},
                         "dialogue_boundary_evidence": interval.get("dialogue_boundary_evidence") or
                                                       {"status": "not_checked", "source": "canonical_complete_units"},
                         "crop_anchor": {"anchor_class": "story_visual_subject",
                                         "actual_safe_vertical": False,
                                         "crop_anchor_center": [float(scene.get("reframe_center_x") or 0.5),
                                                                 float(scene.get("reframe_center_y") or 0.5)],
                                         "trajectory": [], "identity_status": "NOT_CONFIRMED",
                                         "composition_status": "NOT_PROVEN",
                                         "source": "existing_reframe_center_not_safe_proof"},
                         "story_visual_quality": _story_scene_visual_quality(scene)})
            candidates.append(item)
    return candidates


def _story_variant_preserves_complete_units(variant: dict, block: dict) -> bool:
    """Reject local Story variants that clip a canonical complete unit.

    Stage 6D normally tolerates a small timestamp discrepancy at cached shot
    boundaries.  That tolerance is useful for legacy plans, but a local
    Cinematic Story replay must not turn it into a clipped spoken word.
    """
    intervals = [(float(row.get("source_in") or 0), float(row.get("source_out") or 0))
                 for row in variant.get("source_intervals") or []]
    for unit in block.get("dialogue_units") or []:
        if not unit.get("complete"):
            continue
        start = float(unit.get("start") or 0)
        end = float(unit.get("end") or start)
        overlaps = [(left, right) for left, right in intervals if right > start and left < end]
        # A local Story variant that merely sits before or after a required
        # utterance is not a valid representative of that block. Requiring
        # the complete unit here keeps source audio and captions aligned.
        if not overlaps or not cinematic_stage6d._union_covers(overlaps, start, end, tolerance=0.0001):
            return False
    return True


def _story_local_sequence(blocks: list[dict], duration: float) -> dict:
    phases = [("hook", 0.0), ("build", 0.25), ("escalation", 0.5), ("climax", 0.75), ("resolution", 0.9)]
    rows = []
    ordered_blocks = sorted(
        (block for block in blocks or [] if isinstance(block, dict)),
        key=lambda block: (float(block.get("source_start") or 0), str(block.get("id") or "")),
    )
    for index, block in enumerate(ordered_blocks):
        phase = next((name for name, threshold in reversed(phases)
                      if index / max(1, len(ordered_blocks) - 1) >= threshold), "build")
        unit_ids = [str(unit.get("id")) for unit in block.get("dialogue_units") or []
                    if unit.get("complete") and unit.get("id")]
        rows.append({"block_id": str(block.get("id")),
                     "reason": "Local source-bound complete dialogue unit in one contiguous conversation.",
                     "transition_reason": "Continue the same source conversation in chronological order.",
                     "phase": phase, "visual_role": phase, "required_dialogue_unit_ids": unit_ids,
                     "required": bool(unit_ids), "director_required": bool(unit_ids),
                     "source": "local_conversation" if unit_ids else "measured_source_pause"})
    return {"status": "LOCAL_CONVERSATION", "block_ids": [str(row.get("block_id")) for row in rows],
            "rows": rows, "transition_reasons": [str(row.get("transition_reason")) for row in rows],
            "errors": [], "source": "local_conversation_complete_units",
            "requested_duration": round(float(duration or 0), 3)}


def _story_saved_arc_fits_target(arc: list[dict], target_duration: float) -> bool:
    """Keep a saved Story reserve only when its complete speech fits this run."""
    units = [unit for event in arc or []
             for unit in (event.get("_story_units") or [])
             if unit.get("complete")]
    if not units:
        # Recovery callers normally attach the owning units before reaching
        # this check.  Do not admit an unmeasured reserve as a fallback.
        return False
    bounds = [_story_unit_bounds(unit) for unit in units]
    bounds = [(left, right) for left, right in bounds if right > left + 0.001]
    if not bounds:
        return False
    speech = sum(right - left for left, right in bounds)
    span = max(right for _left, right in bounds) - min(left for left, _right in bounds)
    tolerance = 1.0 / FPS
    return speech <= float(target_duration or 0) + tolerance and span >= float(target_duration or 0) - tolerance


def _story_saved_arc_fits_range(arc: list[dict], minimum: float, maximum: float) -> bool:
    """Admit a saved reserve only when complete units fit adaptive bounds."""
    units = [unit for event in arc or []
             for unit in (event.get("_story_units") or [])
             if unit.get("complete")]
    bounds = [_story_unit_bounds(unit) for unit in units]
    bounds = [(left, right) for left, right in bounds if right > left + 0.001]
    if not bounds:
        return False
    span = max(right for _left, right in bounds) - min(left for left, _right in bounds)
    tolerance = 1.0 / FPS
    return float(minimum) - tolerance <= span <= float(maximum) + tolerance


def _story_active_speaker_evidence(active_index: dict | None, start: float, end: float) -> list[dict]:
    if not isinstance(active_index, dict):
        return []
    rows = []
    for row in active_index.get("eligible_intervals") or []:
        if not isinstance(row, dict) or row.get("status") != "ELIGIBLE":
            continue
        left, right = float(row.get("source_start") or 0), float(row.get("source_end") or 0)
        if right > start + 0.001 and left < end - 0.001:
            rows.append(dict(row))
    return rows


def _story_box(value) -> dict | None:
    if isinstance(value, dict):
        try:
            box = {key: float(value[key]) for key in ("x", "y", "w", "h")}
        except (KeyError, TypeError, ValueError):
            return None
    elif isinstance(value, (list, tuple)) and len(value) >= 4:
        try:
            box = {key: float(item) for key, item in zip(("x", "y", "w", "h"), value[:4])}
        except (TypeError, ValueError):
            return None
    else:
        return None
    if not all(math.isfinite(value) for value in box.values()) or box["w"] <= 0 or box["h"] <= 0:
        return None
    return box


def _story_box_iou(left: dict | None, right: dict | None) -> float:
    left = _story_box(left)
    right = _story_box(right)
    if not left or not right:
        return 0.0
    x1 = max(left["x"], right["x"])
    y1 = max(left["y"], right["y"])
    x2 = min(left["x"] + left["w"], right["x"] + right["w"])
    y2 = min(left["y"] + left["h"], right["y"] + right["h"])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = left["w"] * left["h"] + right["w"] * right["h"] - intersection
    return intersection / union if union > 0 else 0.0


def _story_box_center(box: dict | None) -> tuple[float, float] | None:
    box = _story_box(box)
    if not box:
        return None
    return box["x"] + box["w"] / 2.0, box["y"] + box["h"] / 2.0


def _story_trajectory_points(row: dict, start: float, end: float) -> list[dict]:
    trajectory = row.get("crop_trajectory") or {}
    points = trajectory.get("points") if isinstance(trajectory, dict) else None
    if not isinstance(points, list):
        return []
    selected = []
    for point in points:
        if not isinstance(point, dict):
            continue
        box = _story_box(point.get("box"))
        if not box:
            continue
        try:
            point_time = float(point.get("time"))
        except (TypeError, ValueError):
            point_time = None
        if point_time is not None and not (point_time >= start - 0.001 and point_time <= end + 0.001):
            continue
        item = dict(point)
        item["box"] = box
        center = _story_box_center(box)
        if center:
            item.setdefault("center_x", center[0])
            item.setdefault("center_y", center[1])
        selected.append(item)
    return selected


def _story_subject_candidates(shot: dict) -> list[dict]:
    rows = []
    for index, detection in enumerate(shot.get("subject_detections") or []):
        box = _story_box(detection)
        if not box:
            continue
        rows.append({"id": str(detection.get("track_id") or f"subject-detection-{index}"),
                     "box": box, "source": "subject_detections"})
    if not rows:
        box = _story_box(shot.get("face_box"))
        if box:
            rows.append({"id": "scene-face", "box": box, "source": "scene_face_box"})
    return rows


def _story_match_active_subject(shot: dict, start: float, end: float, asd: list[dict]) -> dict:
    candidates = _story_subject_candidates(shot)
    if not candidates or not asd:
        return {"status": "NOT_CONFIRMED", "reason": "no_unique_subject_candidate"}
    matches = []
    for row in asd:
        points = _story_trajectory_points(row, start, end)
        if not points:
            continue
        best = None
        for candidate in candidates:
            scores = [_story_box_iou(point.get("box"), candidate["box"]) for point in points]
            iou = max(scores, default=0.0)
            center = _story_box_center(points[len(points) // 2].get("box"))
            candidate_center = _story_box_center(candidate["box"])
            distance = (math.hypot(center[0] - candidate_center[0], center[1] - candidate_center[1])
                        if center and candidate_center else 1.0)
            score = iou * 0.75 + max(0.0, 1.0 - min(1.0, distance / 0.5)) * 0.25
            if best is None or score > best["score"]:
                best = {"candidate": candidate, "score": score, "iou": iou, "points": points}
        if best and (best["iou"] >= 0.20 or best["score"] >= 0.68):
            matches.append({"row": row, **best})
    by_subject = {}
    for match in matches:
        subject_id = match["candidate"]["id"]
        previous = by_subject.get(subject_id)
        if previous is None or match["score"] > previous["score"]:
            by_subject[subject_id] = match
    if len(by_subject) != 1:
        return {"status": "NOT_CONFIRMED", "reason": "asd_subject_match_not_unique",
                "matched_subject_count": len(by_subject),
                "candidate_count": len(candidates),
                "face_track_ids": sorted({str(row.get("face_track_id") or "") for row in asd if row.get("face_track_id")})}
    match = next(iter(by_subject.values()))
    trajectory = match["points"]
    centers = [_story_box_center(point.get("box")) for point in trajectory]
    centers = [center for center in centers if center]
    center_x = sum(center[0] for center in centers) / len(centers) if centers else _story_box_center(match["candidate"]["box"])[0]
    center_y = sum(center[1] for center in centers) / len(centers) if centers else _story_box_center(match["candidate"]["box"])[1]
    crop = match["row"].get("crop_trajectory") or {}
    composition_proven = bool(isinstance(crop, dict) and crop.get("actual_safe_vertical") is True and trajectory)
    evidence = {"status": "CONFIRMED", "source": "active_speaker_index_subject_match",
                "interval_count": len(asd),
                "face_track_ids": sorted({str(row.get("face_track_id") or "") for row in asd if row.get("face_track_id")}),
                "matched_subject_id": match["candidate"]["id"],
                "matched_subject_source": match["candidate"]["source"],
                "matched_iou": round(match["iou"], 4),
                "composition_status": "PASS" if composition_proven else "NOT_PROVEN",
                "selected_face_box": dict(match["candidate"]["box"]),
                "crop_center": [round(center_x, 6), round(center_y, 6)],
                "crop_anchor": {"anchor_class": "story_visual_subject",
                                "actual_safe_vertical": composition_proven,
                                "crop_anchor_center": [round(center_x, 6), round(center_y, 6)],
                                "trajectory": trajectory,
                                "identity_status": "CONFIRMED",
                                "composition_status": "PASS" if composition_proven else "NOT_PROVEN",
                                "source": "matched_asd_face_track_to_selected_subject"}}
    return evidence


def _story_visual_subject_role(shot: dict, start: float, end: float, dialogue_active: bool,
                               active_index: dict | None = None) -> tuple[str, dict]:
    asd = _story_active_speaker_evidence(active_index, start, end)
    if asd:
        evidence = _story_match_active_subject(shot, start, end, asd)
        if evidence.get("status") == "CONFIRMED":
            return "speaking_subject", evidence
    if shot.get("face_detected") or shot.get("face_box") or shot.get("subject_detections"):
        return "listener_reaction", {"status": "NOT_CONFIRMED", "source": "scene_visual_evidence_only",
                                      "dialogue_active": bool(dialogue_active),
                                      "asd_match_status": evidence.get("reason") if asd else "not_checked"}
    if dialogue_active:
        return "narrative_context", {"status": "NOT_CONFIRMED", "source": "scene_context_without_face",
                                      "dialogue_active": True}
    return "action_or_object", {"status": "NOT_CONFIRMED", "source": "scene_motion_or_object_context",
                                 "dialogue_active": False}


def _semantic_notes_for_current_inputs(notes: dict | None, blocks: list[dict], provenance: dict,
                                       candidate_report: dict, options: dict,
                                       director_package: dict | None = None) -> dict:
    """Rebind or invalidate Director decisions after an evidence change."""
    cached = notes if isinstance(notes, dict) else {}
    if cinematic_stage6e.provenance_matches(cached.get("semantic_provenance"), provenance):
        if _is_narrative_character_edit(options) and isinstance(director_package, dict):
            validation = _validate_narrative_director_response(cached, director_package, provenance, blocks)
            if validation.get("status") != "PASS":
                return {"status": "BLOCKED", "semantic_blocks": blocks,
                        "semantic_provenance": provenance, "director_sequence": {
                            "status": "NOT_AVAILABLE", "block_ids": [], "rows": [],
                            "transition_reasons": [], "errors": validation.get("errors") or ["director_response_not_source_bound"]},
                        "director_response_status": "INVALID_SOURCE_BOUND_RESPONSE",
                        "director_validation": validation, "paid_ai_calls": 0,
                        "new_paid_ai_calls": 0, "new_paid_ai_calls_usd": 0.0}
        rebound = dict(cached)
        rebound.pop("stale_director_decisions", None)
        rebound["semantic_blocks"] = blocks
        rebound["semantic_provenance"] = provenance
        rebound["director_sequence"] = _director_block_sequence(rebound, blocks)
        rebound["director_version"] = str(rebound.get("director_version") or "cached-source-bound")
        rebound["director_response_status"] = "REUSED_SOURCE_BOUND"
        if _is_narrative_character_edit(options) and isinstance(director_package, dict):
            rebound["director_validation"] = _validate_narrative_director_response(
                cached, director_package, provenance, blocks)
        return rebound

    # Identity/discovery evidence can remain useful for the same source, but
    # old dialogue-tied Director approvals cannot cross an ASR/VAD update.
    preserved = {key: cached[key] for key in (
        "target_subject_reference", "target_subject_id", "target_character",
        "global_discovery", "global_candidate_shot_ids", "global_candidate_event_ids",
        "identity_track_evidence", "target_character_present") if key in cached}
    if _is_narrative_character_edit(options):
        # Do not silently replace a stale Narrative response with the old
        # local chronological/template Director.  A changed ASR/VAD/scene
        # index requires a new source-bound response, which remains blocked
        # until an explicitly authorized provider call is available.
        return {**preserved, "status": "BLOCKED", "semantic_blocks": blocks,
                "semantic_provenance": provenance, "director_sequence": {
                    "status": "NOT_AVAILABLE", "block_ids": [], "rows": [],
                    "transition_reasons": [], "errors": ["cached_director_response_stale"]},
                "director_response_status": "STALE_INVALIDATED",
                "stale_director_decisions": {
                    "status": "INVALIDATED",
                    "reason": "ASR/VAD/scene/source provenance changed; Narrative Director response was not reused.",
                    "prior_input_fingerprint": cached.get("semantic_provenance", {}).get("input_fingerprint")
                    if isinstance(cached.get("semantic_provenance"), dict) else "",
                    "current_input_fingerprint": provenance.get("input_fingerprint", ""),
                }, "paid_ai_calls": 0, "new_paid_ai_calls": 0,
                "new_paid_ai_calls_usd": 0.0}
    local = cinematic_stage6e.narrative_director_v4(
        candidate_report.get("candidates") or [], blocks,
        target_character=str(options.get("target_character") or options.get("edit_focus_text") or ""),
        target_duration=float(options.get("duration") or 30.0),
        approved_intervals=[row for candidate in candidate_report.get("candidates") or []
                            for row in candidate.get("visual_candidates") or []])
    result = {**preserved, **local,
              "status": local.get("status") or "BLOCKED",
              "semantic_blocks": blocks,
              "semantic_provenance": provenance,
              "director_sequence": local.get("director_sequence") or local.get("sequence") or {},
              "stale_director_decisions": {
                  "status": "INVALIDATED",
                  "reason": "ASR/VAD/scene/source provenance changed; dialogue-bound Director approvals were not reused.",
                  "prior_input_fingerprint": cached.get("semantic_provenance", {}).get("input_fingerprint")
                  if isinstance(cached.get("semantic_provenance"), dict) else "",
                  "current_input_fingerprint": provenance.get("input_fingerprint", ""),
              },
              "paid_ai_calls": 0, "new_paid_ai_calls": 0}
    return result


def _director_block_sequence(notes: dict | None, blocks: list[dict]) -> dict:
    if not isinstance(notes, dict):
        return {"status": "NOT_AVAILABLE", "block_ids": [], "rows": [], "transition_reasons": [],
                "errors": ["director_sequence_missing"]}
    normalized = notes.get("director_sequence") if isinstance(notes.get("director_sequence"), dict) else None
    if normalized and isinstance(normalized.get("rows"), list):
        # Re-validate the stored Director result so local planning cannot
        # silently replace a non-chronological order with source chronology.
        sequence = cinematic_stage6d.director_sequence({"sequence": normalized.get("rows")}, blocks)
    else:
        sequence = cinematic_stage6d.director_sequence(notes, blocks)
    if sequence.get("status") == "NOT_AVAILABLE" and notes.get("scene_order"):
        by_event = {str(block.get("source_event_id")): block for block in blocks}
        ids = [str(by_event[event_id]["id"]) for event_id in notes.get("scene_order") or [] if event_id in by_event]
        if ids:
            sequence = {"status": "FALLBACK_LOCAL", "block_ids": ids,
                        "rows": [{"block_id": block_id, "reason": "legacy Director event order",
                                  "transition_reason": "Source-backed legacy event order retained."}
                                 for block_id in ids],
                        "transition_reasons": ["Source-backed legacy event order retained."] * len(ids),
                        "errors": ["director_sequence_legacy_fallback"]}
    return sequence


def _semantic_block_for_event(blocks: list[dict], event_id: str) -> dict:
    return _semantic_block_by_event(blocks).get(str(event_id), {})


def _semantic_block_by_event(blocks: list[dict]) -> dict[str, dict]:
    """Map every source event to its single semantic owner without overwrites.

    ``build_semantic_blocks`` keeps a dialogue unit in its earliest owner and
    lists later events in ``source_event_ids``.  Continuation blocks can still
    carry the same ``source_event_id`` in older cached artifacts, so choosing
    the last row in a dict silently loses the real owner.  A block that owns a
    dialogue unit wins over an empty continuation; otherwise the earliest
    source-backed block is deterministic.
    """
    by_event: dict[str, dict] = {}
    for block in blocks or []:
        if not isinstance(block, dict):
            continue
        event_ids = [str(value) for value in (block.get("source_event_ids") or
                                              [block.get("source_event_id")]) if value]
        for event_id in event_ids:
            current = by_event.get(event_id)
            if current is None:
                by_event[event_id] = block
                continue
            current_units = len(current.get("dialogue_units") or [])
            candidate_units = len(block.get("dialogue_units") or [])
            if candidate_units > current_units or (
                    candidate_units == current_units and
                    float(block.get("source_start") or 0) < float(current.get("source_start") or 0)):
                by_event[event_id] = block
    return by_event


def _story_blocks_by_event(blocks: list[dict]) -> dict[str, list[dict]]:
    """Return every source-backed Story block for an event.

    Older cached semantic indexes may split the complete units of one event
    across several blocks.  The general semantic owner map intentionally keeps
    one owner, but Story candidate and solver paths must retain all units.
    """
    by_event: dict[str, list[dict]] = {}
    seen_by_event: dict[str, set[str]] = {}
    for block in blocks or []:
        if not isinstance(block, dict):
            continue
        units = [unit for unit in block.get("dialogue_units") or []
                 if isinstance(unit, dict) and unit.get("complete") and unit.get("id")]
        if not units:
            continue
        event_ids = [str(value) for value in (block.get("source_event_ids") or
                                              [block.get("source_event_id")]) if value]
        block_id = str(block.get("id") or "")
        for event_id in event_ids:
            if block_id in seen_by_event.setdefault(event_id, set()):
                continue
            by_event.setdefault(event_id, []).append(block)
            seen_by_event[event_id].add(block_id)
    for rows in by_event.values():
        rows.sort(key=lambda row: (float(row.get("source_start") or 0), str(row.get("id") or "")))
    return by_event


def _story_complete_units_by_event(blocks: list[dict]) -> dict[str, list[dict]]:
    """Aggregate complete canonical units without changing their source IDs."""
    result: dict[str, list[dict]] = {}
    seen_by_event: dict[str, set[str]] = {}
    for event_id, rows in _story_blocks_by_event(blocks).items():
        for block in rows:
            for unit in block.get("dialogue_units") or []:
                unit_id = str(unit.get("id") or "")
                if not unit_id or unit_id in seen_by_event.setdefault(event_id, set()):
                    continue
                result.setdefault(event_id, []).append(unit)
                seen_by_event[event_id].add(unit_id)
        result[event_id].sort(key=lambda row: (float(row.get("start") or 0), str(row.get("id") or "")))
    return result


def _active_speaker_intervals_for_block(active_index: dict | None, block: dict) -> list[dict]:
    """Return confirmed intervals for every source event owned by a block."""
    if not isinstance(active_index, dict) or not isinstance(block, dict):
        return []
    event_ids = {str(value) for value in (block.get("source_event_ids") or
                                          [block.get("source_event_id")]) if value}
    scene_ids = {str(row.get("source_id")) for row in block.get("source_intervals") or []
                 if isinstance(row, dict) and row.get("source_id")}
    rows, seen = [], set()
    for interval in active_index.get("eligible_intervals") or []:
        if not isinstance(interval, dict) or interval.get("status") != "ELIGIBLE":
            continue
        interval_event_ids = {str(value) for value in (interval.get("source_event_ids") or
                                                        [interval.get("event_id")]) if value}
        interval_scene_ids = {str(value) for value in (interval.get("source_scene_ids") or
                                                        [interval.get("scene_id")]) if value}
        if not (interval_event_ids & event_ids or interval_scene_ids & scene_ids):
            continue
        key = (round(float(interval.get("source_start") or 0), 3),
               round(float(interval.get("source_end") or 0), 3),
               str(interval.get("face_track_id") or ""))
        if key in seen:
            continue
        seen.add(key)
        rows.append(dict(interval))
    return sorted(rows, key=lambda row: (float(row.get("source_start") or 0),
                                         float(row.get("source_end") or 0),
                                         str(row.get("face_track_id") or "")))


def _active_speaker_dialogue_coverage(active_index: dict | None, block: dict, unit: dict) -> dict:
    """Measure one complete unit against all of its source-event intervals."""
    interval = unit.get("source_interval") or {}
    start = float(interval.get("start", unit.get("start", 0.0)) or 0.0)
    end = float(interval.get("end", unit.get("end", start)) or start)
    selected = []
    ranges = []
    unit_scene_ids = {str(value) for value in (unit.get("source_shot_ids") or [])}
    for row in _active_speaker_intervals_for_block(active_index, block):
        row_scene_ids = {str(value) for value in (row.get("source_scene_ids") or
                                                  [row.get("scene_id")]) if value}
        # A unit may cross events, but a confirmed interval still has to be
        # in one of the unit's source shots when that evidence is available.
        # Do not let membership in the enclosing block turn an unrelated
        # event interval into dialogue coverage.
        if unit_scene_ids and row_scene_ids and not (row_scene_ids & unit_scene_ids):
            continue
        left = max(start, float(row.get("source_start") or 0))
        right = min(end, float(row.get("source_end") or 0))
        if right <= left + 0.001:
            continue
        selected.append(dict(row))
        ranges.append((left, right))
    return {"unit_id": str(unit.get("id") or ""), "source_start": round(start, 3),
            "source_end": round(end, 3), "intervals": selected,
            "covered": cinematic_stage6d._union_covers(ranges, start, end),
            "coverage_source": "dialogue_unit_source_events_and_confirmed_active_speaker_intervals"}


def _semantic_units_for_shot(blocks: list[dict], shot_id: str) -> list[dict]:
    units = []
    for block in blocks or []:
        for unit in block.get("dialogue_units") or []:
            if str(shot_id) in {str(value) for value in (unit.get("source_shot_ids") or [])} and unit not in units:
                units.append(unit)
    return units


def _shot_overlaps_unproven_dialogue(shot: dict, block: dict, accepted_ids: set[str] | None = None) -> bool:
    """Return whether a source interval would expose unsafe speech.

    A semantic block may contain both speech and a clean visual interlude. A
    block-level rejection would throw away the latter and can make a valid
    character edit artificially short. Speech-overlapping intervals remain
    atomic: incomplete units are never admitted, and complete units are only
    admitted when every source shot needed for the utterance is available.
    """
    shot_start = float(shot.get("start") or 0.0)
    shot_end = float(shot.get("end") or shot_start)
    if shot_end <= shot_start:
        return False
    accepted = {cinematic_stage6d._base_source_id(value) for value in (accepted_ids or set())}
    for unit in block.get("dialogue_units") or []:
        interval = unit.get("source_interval") or {}
        unit_start = float(interval.get("start", unit.get("start", 0.0)) or 0.0)
        unit_end = float(interval.get("end", unit.get("end", unit_start)) or unit_start)
        if min(shot_end, unit_end) - max(shot_start, unit_start) <= 0.02:
            continue
        if not unit.get("complete"):
            return True
        source_ids = {cinematic_stage6d._base_source_id(value) for value in (unit.get("source_shot_ids") or [])}
        if accepted and not source_ids.issubset(accepted):
            # Scene grouping can include an adjacent source row even when the
            # selected interval contains the complete utterance itself. The
            # interval containment is stronger evidence than that noisy list.
            if shot_start <= unit_start + 0.02 and shot_end >= unit_end - 0.02:
                continue
            return True
    return False


def _director_shot_key(row: dict, events: list[dict], blocks: list[dict], sequence: dict) -> tuple:
    shot_id = str(row.get("id") or "")
    event_id = str(row.get("_semantic_event_id") or "") or next(
        (str(event.get("id")) for event in events if shot_id in {str(x) for x in (event.get("shot_ids") or [])}), "")
    block_id = str(_semantic_block_for_event(blocks, event_id).get("id") or "")
    rank = next((index for index, value in enumerate(sequence.get("block_ids") or []) if str(value) == block_id), 999999)
    return rank, float(row.get("start") or 0)


def _vertical_composition_summary(scene: dict) -> dict:
    """Expose only explicit crop evidence; unknown is intentionally preserved."""
    scene = scene if isinstance(scene, dict) else {}
    crop = scene.get("crop_evidence") or {}
    crop_status = str(crop.get("status") or "").lower() if isinstance(crop, dict) else ""
    safe_crop = True if crop_status in {"confirmed", "pass", "accepted", "checked_accepted"} else None
    if crop_status in {"rejected", "fail", "blocked"}:
        safe_crop = False
    subject_count = scene.get("subject_track_count")
    if subject_count is None and isinstance(scene.get("subject_detections"), list):
        subject_count = len(scene.get("subject_detections") or [])
    try:
        multi_subject = bool(int(subject_count) > 1) if subject_count is not None else None
    except (TypeError, ValueError):
        multi_subject = None
    bars = scene.get("source_bars")
    if bars is None:
        bars = scene.get("source_letterbox_detected")
    source_bars = bool(bars) if isinstance(bars, (bool, int)) else None
    letterbox_required = True if safe_crop is False or source_bars is True else (False if safe_crop is True else None)
    return {"safe_crop": safe_crop, "multi_subject": multi_subject,
            "letterbox_required": letterbox_required, "source_bars": source_bars,
            "status": "confirmed" if safe_crop is True else "not_checked"}


def _director_pool_for_solver(notes: dict | None, blocks: list[dict], events: list[dict], scenes: list[dict]):
    """Build source-bound candidates and a capacity-aware extension sequence.

    The saved Director sequence is the required spine.  Recommendations can
    contribute source-backed capacity, but only as explicitly labelled local
    extensions inserted before the climax/resolution, never as a replacement
    for an original Director block.
    """
    sequence = _director_block_sequence(notes, blocks)
    original_rows = [dict(row) for row in sequence.get("rows") or []]
    original_ids = [str(value) for value in sequence.get("block_ids") or []]
    block_by_id = {str(block.get("id")): block for block in blocks or []}
    block_by_event = {}
    for block in blocks or []:
        for event_id in block.get("source_event_ids") or [block.get("source_event_id")]:
            if event_id:
                block_by_event[str(event_id)] = block
    event_by_id = {str(event.get("id")): event for event in events or []}
    scene_by_id = {str(scene.get("id")): scene for scene in scenes or []}
    approved_ids = set(_validated_director_shot_ids(notes, scenes))
    recommendations = _validated_event_recommendations(notes, events)
    candidates = []
    candidate_ids = set()
    fallback_events = []
    for event_id, recommendation in sorted(recommendations.items(),
                                           key=lambda item: (int(recommendation_rank(item[1])), item[0])):
        if event_id not in event_by_id or event_id in {str(block_by_id.get(block_id, {}).get("source_event_id"))
                                                       for block_id in original_ids}:
            continue
        fallback_events.append(event_by_id[event_id])
    # One ranked alternative is enough to close the observed capacity gap and
    # avoids turning a Director response into a new global retrieval pass.
    fallback_events = fallback_events[:4]
    fallback_block_ids = []

    def add_scene(scene, block_id, event_id, kind, left=None, right=None, allow_short=False):
        scene_id = str(scene.get("id") or "")
        left = float(scene.get("start") or 0) if left is None else float(left)
        right = float(scene.get("end") or left) if right is None else float(right)
        if right <= left:
            return
        candidate_id = scene_id if left == float(scene.get("start") or 0) and right == float(scene.get("end") or 0) else \
            f"{scene_id}::sub-{left:.3f}-{right:.3f}"
        if (not scene_id or candidate_id in candidate_ids or scene.get("excluded") or
                (not allow_short and float(scene.get("duration") or 0) < 0.65)):
            return
        item = dict(scene)
        item.update({"id": candidate_id, "_semantic_block_id": block_id, "_semantic_event_id": event_id,
                     "semantic_block_id": block_id, "source_in": float(scene.get("start") or 0),
                     "source_out": float(scene.get("end") or 0),
                     "identity_evidence": {"status": "not_required", "source": "ordinary_story_director_pool"},
                     "crop_evidence": scene.get("crop_evidence") or {"status": "not_checked", "source": "not_run"},
                     "dialogue_boundary_evidence": scene.get("dialogue_boundary_evidence") or {"status": "not_checked"},
                     "vertical_composition": _vertical_composition_summary(scene),
                     "director_pool_kind": kind})
        item["source_in"], item["source_out"] = round(left, 3), round(right, 3)
        item["start"], item["end"], item["duration"] = round(left, 3), round(right, 3), round(right - left, 3)
        candidates.append(item)
        candidate_ids.add(candidate_id)

    for block_id in original_ids:
        block = block_by_id.get(block_id) or {}
        source_interval_ids = {str(row.get("source_id")) for row in block.get("source_intervals") or []}
        # A required complete utterance owns every source interval needed to
        # cover its words, even when the compact Director approved-shot list
        # stopped one scene early. This is source-backed continuation, not a
        # new event or a replacement of Director intent.
        allowed = (source_interval_ids if block.get("required_dialogue_unit_ids") else
                   (approved_ids or source_interval_ids))
        complete_units = [unit for unit in block.get("dialogue_units") or []
                          if unit.get("complete") and str(unit.get("id")) in
                          {str(value) for value in block.get("required_dialogue_unit_ids") or []}]
        external_complete_units = [unit for other_block in blocks or [] if other_block is not block
                                   for unit in other_block.get("dialogue_units") or [] if unit.get("complete")]
        clip_units = [unit for unit in complete_units if any(
            set(str(value) for value in (unit.get("source_shot_ids") or [])) &
            set(str(value) for value in (other.get("source_shot_ids") or []))
            for other in external_complete_units)]
        if clip_units:
            for unit in clip_units:
                interval = unit.get("source_interval") or {"start": unit.get("start"), "end": unit.get("end")}
                unit_left, unit_right = float(interval.get("start") or 0), float(interval.get("end") or 0)
                for source_interval in block.get("source_intervals") or []:
                    scene = scene_by_id.get(str(source_interval.get("source_id")))
                    if not scene or str(scene.get("id")) not in allowed:
                        continue
                    left = max(unit_left, float(source_interval.get("start") or 0))
                    right = min(unit_right, float(source_interval.get("end") or 0))
                    add_scene(scene, block_id, str(block.get("source_event_id") or ""),
                              "director_approved_dialogue_continuation", left, right, allow_short=True)
        else:
            for interval in block.get("source_intervals") or []:
                scene = scene_by_id.get(str(interval.get("source_id")))
                if scene and str(scene.get("id")) in allowed:
                    add_scene(scene, block_id, str(block.get("source_event_id") or ""), "director_approved")
    for event in fallback_events:
        block = block_by_event.get(str(event.get("id"))) or {}
        block_id = str(block.get("id") or "")
        if not block_id or block_id in original_ids:
            continue
        fallback_block_ids.append(block_id)
        for shot_id in event.get("shot_ids") or []:
            scene = scene_by_id.get(str(shot_id))
            if scene:
                add_scene(scene, block_id, str(event.get("id")), "director_ranked_capacity_fallback")

    effective_rows = []
    for row in original_rows:
        item = dict(row)
        block = block_by_id.get(str(row.get("block_id"))) or {}
        complete_units = {str(value) for value in block.get("required_dialogue_unit_ids") or []}
        requested_units = [str(value) for value in row.get("required_dialogue_unit_ids") or []]
        unavailable_units = [value for value in requested_units if value not in complete_units]
        if unavailable_units:
            item["director_requested_required_dialogue_unit_ids"] = requested_units
            item["unavailable_required_dialogue_unit_ids"] = unavailable_units
            item["required_dialogue_unit_ids"] = [value for value in requested_units if value in complete_units]
        item.update({"required": True, "director_required": True, "capacity_fallback": False,
                     "visual_role": cinematic_stage6d.normalize_visual_role(row.get("visual_role"), row.get("phase"))})
        effective_rows.append(item)
    insert_at = next((index for index, row in enumerate(effective_rows)
                      if cinematic_stage6d.normalize_visual_role(row.get("visual_role"), row.get("phase"))
                      in {"climax", "payoff", "resolution"}), len(effective_rows))
    extension_rows = []
    for block_id in dict.fromkeys(fallback_block_ids):
        event_id = str((block_by_id.get(block_id) or {}).get("source_event_id") or "")
        recommendation = recommendations.get(event_id) or {}
        extension_rows.append({"block_id": block_id, "reason": str(recommendation.get("reason") or
                         "Director-ranked source-backed capacity extension"),
                         "transition_reason": "Use only as a source-backed escalation/continuation before the preserved climax; it does not replace a Director block.",
                         "phase": "capacity_extension", "visual_role": "escalation",
                         "required_dialogue_unit_ids": [], "required": False,
                         "director_required": False, "capacity_fallback": True,
                         "fallback_reason": "Director spine capacity was insufficient for the requested duration; ranked source event admitted locally."})
    effective_rows[insert_at:insert_at] = extension_rows
    effective = {**sequence, "status": "PASS" if effective_rows else sequence.get("status"),
                 "block_ids": [str(row.get("block_id")) for row in effective_rows],
                 "rows": effective_rows,
                 "transition_reasons": [str(row.get("transition_reason") or "") for row in effective_rows],
                 "source": "saved_director_sequence_plus_ranked_capacity_fallback" if extension_rows else sequence.get("source", "saved_director_sequence")}
    unavailable_required = {str(row.get("block_id")): row.get("unavailable_required_dialogue_unit_ids")
                            for row in effective_rows if row.get("unavailable_required_dialogue_unit_ids")}
    return candidates, effective, {"original_sequence": sequence, "extension_rows": extension_rows,
                                   "fallback_event_ids": [str(row.get("id") or "") for row in fallback_events],
                                   "unavailable_required_dialogue_unit_ids": unavailable_required,
                                   "candidate_count": len(candidates),
                                   "candidate_source_duration": round(sum(float(row.get("duration") or 0) for row in candidates), 3),
                                   "director_approved_candidate_count": sum(1 for row in candidates if row.get("director_pool_kind") == "director_approved"),
                                   "ranked_fallback_candidate_count": sum(1 for row in candidates if row.get("director_pool_kind") == "director_ranked_capacity_fallback"),
                                   "fallback_reason": "ranked Director recommendations only; no neighboring chronological expansion" if extension_rows else "not_needed"}


def recommendation_rank(row):
    try:
        return int(row.get("rank"))
    except (AttributeError, TypeError, ValueError):
        try:
            return -float(row.get("score") or 0)
        except (AttributeError, TypeError, ValueError):
            return 999999


def _sections(values: np.ndarray, timestamps: np.ndarray, predicate) -> list[list[float]]:
    if not len(values):
        return []
    yes = predicate(values)
    out, start = [], None
    for i, active in enumerate(yes):
        if active and start is None:
            start = float(timestamps[i])
        if start is not None and (not active or i == len(yes) - 1):
            end = float(timestamps[i] + (timestamps[1] - timestamps[0] if len(timestamps) > 1 else 1.0))
            if end - start >= 0.5:
                out.append([round(start, 3), round(end, 3)])
            start = None
    return out


def analyze_audio(path: Path, digest: str | None = None) -> dict:
    info = validate_music(path)
    digest = digest or _sha256(path)
    cached = MUSIC_ANALYSIS / f"{digest}-{ANALYZER_VERSION}.json"
    if cached.is_file():
        got = _json_read(cached, None)
        if isinstance(got, dict):
            return got
    wav = config.TMP_DIR / f"cinematic-analysis-{uuid.uuid4().hex}.wav"
    try:
        media.run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le", str(wav)], timeout=900)
        frame, hop, sr = 2048, 512, 22050
        window = np.hanning(frame).astype(np.float32)
        energies, flux = [], []
        previous = None
        carry = np.zeros(0, dtype=np.float32)
        with sf.SoundFile(str(wav)) as audio:
            while True:
                block = audio.read(65536, dtype="float32", always_2d=False)
                if len(block) == 0:
                    break
                if getattr(block, "ndim", 1) > 1:
                    block = block.mean(axis=1)
                samples = np.concatenate((carry, np.asarray(block, dtype=np.float32)))
                count = max(0, (len(samples) - frame) // hop + 1)
                for n in range(count):
                    x = samples[n * hop:n * hop + frame] * window
                    energies.append(float(np.sqrt(np.mean(x * x) + 1e-10)))
                    mag = np.abs(np.fft.rfft(x))
                    mag /= max(1e-6, float(mag.sum()))
                    flux.append(float(np.maximum(0, mag - previous).sum()) if previous is not None else 0.0)
                    previous = mag
                carry = samples[count * hop:]
        env = np.asarray(flux, dtype=np.float32)
        energy = np.asarray(energies, dtype=np.float32)
        step = hop / sr
        times = np.arange(len(env), dtype=np.float32) * step
        if len(env):
            baseline = float(np.percentile(env, 45))
            spread = float(np.std(env)) + 1e-7
            normalized = np.maximum(0, env - baseline)
            threshold = baseline + spread * 0.55
            gap = max(1, int(0.18 / step))
            peaks = [i for i in range(1, len(env) - 1) if env[i] >= env[i - 1] and env[i] >= env[i + 1] and env[i] >= threshold]
            onsets = []
            for i in peaks:
                if not onsets or i - onsets[-1] >= gap:
                    onsets.append(i)
                elif env[i] > env[onsets[-1]]:
                    onsets[-1] = i
            corr_scores = []
            for bpm in range(60, 181):
                lag = max(1, int(round((60.0 / bpm) / step)))
                if lag >= len(normalized):
                    continue
                a, b = normalized[:-lag], normalized[lag:]
                denom = float(np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
                corr_scores.append((float(np.dot(a, b) / denom), bpm))
            corr_scores.sort(reverse=True)
            confidence = max(0.0, min(1.0, ((corr_scores[0][0] - np.median([x[0] for x in corr_scores])) * 4) if corr_scores else 0.0))
            bpm = int(corr_scores[0][1]) if corr_scores and confidence >= 0.12 else None
            accents = [round(float(times[i]), 3) for i in sorted(onsets, key=lambda j: env[j], reverse=True)[:80]]
            accents.sort()
            quiet = _sections(energy, times, lambda x: x <= np.percentile(x, 25))
            high = _sections(energy, times, lambda x: x >= np.percentile(x, 75))
            build = []
            if len(energy) > 8:
                slope = np.convolve(energy, np.ones(8) / 8, mode="same")
                build = _sections(np.gradient(slope), times, lambda x: x >= max(0, np.percentile(x, 72)))
        else:
            bpm, confidence, accents, quiet, high, build = None, 0.0, [], [], [], []
        samples_rms = float(np.sqrt(np.mean(energy * energy) + 1e-10)) if len(energy) else 0.0
        lufs = 20 * math.log10(max(samples_rms, 1e-5)) - 0.691
        analysis = {"analyzer_version": ANALYZER_VERSION, "sha256": digest, "duration": round(info["duration"], 3),
                    "bpm_estimate": bpm, "beat_timestamps": ([round(float(x), 3) for x in np.arange(0, info["duration"], 60.0 / bpm)] if bpm else []),
                    "onset_timestamps": accents, "strong_accents": accents, "quiet_sections": quiet,
                    "build_up_sections": build, "high_energy_sections": high, "loudness_lufs_estimate": round(lufs, 2),
                    "true_peak_dbtp_estimate": round(20 * math.log10(max(float(np.max(np.abs(energy))) if len(energy) else 1e-5, 1e-5)), 2),
                    "rhythm_confidence": round(float(confidence), 3),
                    "rhythm_fallback": not bool(bpm),
                    "phrase_timestamps": [round(float(x), 3) for x in np.arange(0, info["duration"], 4.0)]}
        _json_write(cached, analysis)
        return analysis
    finally:
        wav.unlink(missing_ok=True)


def _library_track(tid: str) -> dict:
    for track in _library():
        if track.get("id") == tid:
            return track
    raise FileNotFoundError("Track not found.")


def music_path(tid: str) -> Path:
    return _track_path(_library_track(tid))


def choose_music(options: dict, duration: float, record_usage: bool = True) -> tuple[dict | None, str, list[str]]:
    source = options["music_source"]
    duration_requirement = (max(_story_duration_bounds(options))
                            if _is_adaptive_story(options) else float(duration or 0))
    warnings = []
    if source == "original_audio":
        return None, "Original Audio selected by the user.", warnings
    if source == "upload":
        path = _temp_music_path(options["music_upload_id"])
        analysis = analyze_audio(path)
        if options["music_start_offset"] >= analysis["duration"]:
            options["music_start_offset"] = 0.0
            warnings.append("Music start offset exceeded the uploaded track; it was reset to 0 seconds.")
        return {"track_id": "upload", "path": str(path), "title": path.stem, "license": {"status": "unknown"}, "analysis": analysis}, "User-uploaded music selected; licence status remains user responsibility.", warnings
    if source == "library":
        track = _library_track(options["music_track_id"])
        path = _track_path(track)
        if not track.get("analysis"):
            track["analysis"] = analyze_audio(path, digest=track.get("sha256"))
        if options["music_start_offset"] >= track["analysis"]["duration"]:
            options["music_start_offset"] = 0.0
            warnings.append("Music start offset exceeded the selected track; it was reset to 0 seconds.")
        if options.get("product_profile") == STORY_PRODUCT_PROFILE:
            if float(track["analysis"]["duration"]) + 0.05 < duration_requirement:
                raise ValueError("The selected library track is shorter than the edit duration.")
            if record_usage:
                items = _library()
                for item in items:
                    if item.get("id") == track["id"]:
                        item["use_count"] = int(item.get("use_count") or 0) + 1
                        item["last_used"] = _now()
                        item["analysis"] = track["analysis"]
                        break
                _save_library(items)
        return {"track_id": track["id"], "path": str(path), "title": track.get("title", path.stem), "license": track.get("license", {}),
                "analysis": track["analysis"]}, "Manually selected from the local music library.", warnings
    tags = ATMOSPHERE_TAGS.get(options["atmosphere"], set())
    requested_genre = options.get("music_genre")
    target = options.get("target_platform", "local")
    candidates = []
    items = _library()
    for track in items:
        lic = track.get("license") or {}
        allowed = set(lic.get("allowed_platforms") or [])
        if lic.get("status") != "confirmed" or not lic.get("confirmed_by_user"):
            continue
        if allowed and target not in allowed and "any" not in allowed and target != "local":
            continue
        path = _track_path(track)
        if not track.get("analysis"):
            track["analysis"] = analyze_audio(path, digest=track.get("sha256"))
        remaining = float(track["analysis"]["duration"]) - float(options.get("music_start_offset") or 0)
        if remaining + 0.25 < duration_requirement:
            continue
        all_tags = {str(x).lower() for x in (track.get("genres") or []) + (track.get("moods") or [])}
        tag_score = len(tags & all_tags) / max(1, len(tags))
        genre_score = 1.0 if requested_genre and requested_genre in all_tags else 0.0 if requested_genre else 0.5
        rhythm = float(track["analysis"].get("rhythm_confidence") or 0)
        history = 1.0 / (1 + int(track.get("use_count") or 0))
        score = tag_score * 0.50 + genre_score * 0.20 + rhythm * 0.15 + history * 0.15
        candidates.append((score, track))
    if not candidates:
        return None, "No confirmed, platform-compatible local track is long enough; choose Upload or Original Audio.", ["music_library_empty_or_not_eligible"]
    candidates.sort(key=lambda x: (-x[0], float(x[1].get("last_used") or 0)))
    score, track = candidates[0]
    if record_usage:
        track["use_count"] = int(track.get("use_count") or 0) + 1
        track["last_used"] = _now()
        _save_library(items)
    path = _track_path(track)
    if options["music_start_offset"] >= track["analysis"]["duration"]:
        options["music_start_offset"] = 0.0
        warnings.append("Music start offset exceeded the auto-selected track; it was reset to 0 seconds.")
    return {"track_id": track["id"], "path": str(path), "title": track.get("title", path.stem), "license": track.get("license", {}),
            "analysis": track["analysis"]}, f"Auto-selected '{track.get('title', path.stem)}': confirmed licence, atmosphere tags, rhythm confidence and usage history scored locally (score {score:.3f}).", warnings


def _scene_score(scene: dict, atmosphere: str, max_motion: float, max_sharp: float) -> float:
    if scene.get("excluded"):
        return -1.0
    motion = min(1.0, float(scene.get("motion_intensity") or 0) / max(0.03, max_motion))
    sharp = min(1.0, float(scene.get("sharpness") or 0) / max(1.0, max_sharp))
    bright = float(scene.get("brightness") or 0.5)
    light = 1.0 - abs(bright - (0.35 if atmosphere == "dark_cinematic" else 0.55))
    return round(sharp * 0.42 + motion * 0.34 + max(0.0, light) * 0.24, 6)


def _nearest_music_marker(analysis: dict | None, at: float, music_offset: float = 0.0,
                          beat_sync: bool = True) -> float | None:
    """Return the source-time marker nearest to a timeline position.

    The old planner used this value as decoration.  The new planner uses the
    same conversion when it creates the actual timeline boundary, so keeping
    the raw music timestamp in the plan makes the offset auditable.
    """
    if not beat_sync:
        return None
    if not analysis:
        return None
    confidence = float(analysis.get("rhythm_confidence") or 0.0)
    points = (analysis.get("beat_timestamps") if confidence >= 0.35 else None) or analysis.get("strong_accents") or analysis.get("phrase_timestamps") or []
    if not points:
        return None
    return min((float(x) for x in points), key=lambda x: abs(x - (at + music_offset)))


def _music_sync_profile(analysis: dict | None, offset: float, duration: float, intensity: str) -> dict:
    """Build bounded timeline markers without treating every onset as a cut."""
    if not analysis:
        return {"mode": "none", "confidence": 0.0, "markers": []}
    confidence = max(0.0, min(1.0, float(analysis.get("rhythm_confidence") or 0.0)))
    beats = [float(x) for x in (analysis.get("beat_timestamps") or [])]
    accents = [float(x) for x in (analysis.get("strong_accents") or [])]
    phrases = [float(x) for x in (analysis.get("phrase_timestamps") or [])]
    if confidence >= 0.35 and beats:
        base, mode = beats, "beats"
    elif accents:
        base, mode = accents, "accents-fallback"
    elif phrases:
        base, mode = phrases, "phrases-fallback"
    else:
        return {"mode": "natural-fallback", "confidence": confidence, "markers": []}
    # Strong accents select the expressive boundaries for strong edits.  For
    # other intensities they remain a secondary cue instead of forcing a cut
    # on every onset.
    preferred = accents if intensity == "strong" and accents else base
    markers = []
    for raw in sorted(set(round(x, 6) for x in preferred)):
        timeline = raw - float(offset)
        if 0.25 <= timeline <= duration - 0.25:
            markers.append({"timeline": round(timeline, 6), "music": round(raw, 6), "kind": "accent" if raw in accents else mode})
    return {"mode": mode, "confidence": round(confidence, 3), "markers": markers}


def _choose_boundaries(duration: float, count: int, profile: dict) -> tuple[list[float], list[dict | None]]:
    boundaries, references = [0.0], [None]
    used = set()
    markers = list(profile.get("markers") or [])
    for index in range(1, count):
        desired = duration * index / count
        remaining = count - index
        available = [m for m in markers if m["music"] not in used and
                     m["timeline"] > boundaries[-1] + 0.8 and
                     m["timeline"] < duration - remaining * 0.8]
        marker = min(available, key=lambda m: abs(m["timeline"] - desired), default=None)
        if marker is not None and abs(float(marker["timeline"]) - desired) <= 1.35:
            point = float(marker["timeline"])
            used.add(marker["music"])
        else:
            point, marker = desired, None
        boundaries.append(round(point, 6))
        references.append(marker)
    boundaries.append(round(duration, 6))
    references.append(None)
    return boundaries, references


def _validated_ai_recommendations(notes: dict | None, scenes: list[dict]) -> dict[str, dict]:
    if not isinstance(notes, dict) or notes.get("status") != "available":
        return {}
    known = {str(s.get("id")) for s in scenes}
    bounded = notes.get("candidate_ids")
    if isinstance(bounded, list):
        known &= {str(x) for x in bounded}
    out, seen = {}, set()
    recommendations = notes.get("recommendations")
    if not isinstance(recommendations, list):
        return {}
    for rank, item in enumerate(recommendations):
        if not isinstance(item, dict) or str(item.get("source_id")) not in known or str(item.get("source_id")) in seen:
            continue
        try:
            score = float(item.get("score"))
        except (TypeError, ValueError):
            continue
        if not 0.0 <= score <= 100.0:
            continue
        sid = str(item["source_id"])
        seen.add(sid)
        out[sid] = {"score": score, "rank": rank, "reason": str(item.get("reason") or "AI recommendation")[:240]}
    return out


def _music_phases(analysis: dict | None, duration: float) -> list[dict]:
    """Return an intentionally uneven montage rhythm, not one cut per beat."""
    if not analysis:
        return [{"name": "natural", "start": 0.0, "end": duration, "pace": 2.6}]
    return [{"name": "hook", "start": 0.0, "end": duration * 0.18, "pace": 1.8},
            {"name": "build_up", "start": duration * 0.18, "end": duration * 0.58, "pace": 2.8},
            {"name": "climax", "start": duration * 0.58, "end": duration * 0.84, "pace": 1.25},
            {"name": "resolution", "start": duration * 0.84, "end": duration, "pace": 2.8}]


def _phase_at(phases: list[dict], at: float) -> dict:
    return next((x for x in phases if float(x["start"]) <= at < float(x["end"])), phases[-1])


def _pacing_profile(options: dict) -> dict:
    return dict(PACING_PROFILES.get(str(options.get("edit_mode") or "cinematic_story"), PACING_PROFILES["cinematic_story"]))


def _transition_duration(options: dict, phase: str, incoming_index: int, shot_length: float) -> float:
    mode = str(options.get("edit_mode") or "cinematic_story")
    style = str(options.get("transition_style") or "auto")
    if style == "hard_cut" or mode in {"character_edit", "action_edit", "phonk_aura"}:
        return 0.0
    if style == "auto" and not options.get("smooth_transitions", True):
        return 0.0
    if incoming_index <= 0 or shot_length < 2.0:
        return 0.0
    # Crossfades are a phrase-level punctuation mark, not the default between
    # every selected shot. Keep them out of the climax and cap the overlap.
    if phase not in {"hook", "resolution", "natural"} and mode != "emotional_edit":
        return 0.0
    if mode == "emotional_edit" or phase in {"resolution", "natural"}:
        return round(min(0.28, shot_length / 4.0), 3)
    return round(min(0.18, shot_length / 5.0), 3)


def _shot_expressiveness(shot: dict, event: dict, options: dict, ai_score: float = 0.0) -> float:
    mode = str(options.get("edit_mode") or "cinematic_story")
    motion = min(1.0, float(shot.get("motion_intensity") or 0) * 4.0)
    sharp = min(1.0, float(shot.get("sharpness") or 0) / 300.0)
    face = 1.0 if shot.get("face_detected") or shot.get("focus_mode") == "face_haar" else 0.0
    dialogue = 1.0 if event.get("dialogue") else 0.0
    length = min(1.0, float(shot.get("duration") or 0) / 5.0)
    if mode == "emotional_edit":
        base = face * 0.34 + dialogue * 0.34 + length * 0.18 + sharp * 0.14 + ai_score * 0.2
    elif mode in {"action_edit", "phonk_aura"}:
        base = motion * 0.42 + sharp * 0.26 + face * 0.12 + ai_score * 0.2
    else:
        base = face * 0.3 + dialogue * 0.25 + sharp * 0.18 + length * 0.17 + ai_score * 0.2
    if mode == "character_edit":
        evidence = shot.get("target_subject_evidence") or {}
        similarity = min(1.0, max(0.0, float(evidence.get("similarity") or 0.0)))
        # Layout suitability is a tie-breaker after identity evidence, never an
        # identity signal.  A face box only says that a vertical crop may be
        # practical; the target evidence above remains mandatory.
        base += (0.08 if shot.get("face_box") else 0.0) + similarity * 0.08
        if options.get("audio_mode") in {"dialogue_music", "dialogue_intro_music", "music_key_dialogue"}:
            dialogue_overlap = min(1.0, float(shot.get("dialogue_overlap_seconds") or 0.0) /
                                  max(0.5, float(shot.get("duration") or 0.0)))
            complete_overlap = min(1.0, float(shot.get("dialogue_complete_overlap_seconds") or 0.0) /
                                   max(0.5, float(shot.get("duration") or 0.0)))
            base += complete_overlap * 0.30 + dialogue_overlap * 0.16
    return base


def _selection_capacity_details(shots: list[dict], options: dict, include_transitions: bool = True) -> dict:
    """Estimate capacity with the same minimum/maximum/speed rules as planning.

    This is intentionally a lower bound: strong speed variation uses its fastest
    permitted value and transition capacity uses the largest overlap allowed by
    the selected mode.  A lower bound may reject an edit that needs a different
    pool, but it must never promise a timeline the planner cannot render.
    """
    profile = _pacing_profile(options)
    speed = 1.04 if options.get("speed_ramp") and options.get("effects_intensity") == "strong" else 1.0
    minimum_segment = max(0.5, float(profile["min"]) * 0.45)
    usable, dropped = [], []
    for shot in shots or []:
        length = max(0.0, float(shot.get("duration") or 0))
        if length < max(0.65, minimum_segment):
            dropped.append({"id": str(shot.get("id") or ""), "duration": round(length, 3), "reason": "too_short"})
            continue
        usable.append(shot)
    transition_losses = []
    if include_transitions and len(usable) > 1:
        phases = ("hook", "build_up", "climax", "resolution", "natural")
        for index, shot in enumerate(usable[1:], 1):
            length = float(shot.get("duration") or 0)
            overlap = max(_transition_duration(options, phase, index, length) for phase in phases)
            transition_losses.append(overlap)
    source_capacity = sum(min(float(shot.get("duration") or 0), float(profile["max"])) / speed for shot in usable)
    transition_loss = sum(transition_losses)
    return {"capacity": max(0.0, source_capacity - transition_loss),
            "source_capacity": max(0.0, source_capacity),
            "transition_loss": round(transition_loss, 3),
            "usable_count": len(usable), "dropped_short_shots": dropped,
            "speed_for_estimate": speed}


def _selection_capacity(shots: list[dict], options: dict, include_transitions: bool = True) -> float:
    return float(_selection_capacity_details(shots, options, include_transitions)["capacity"])


def _character_capacity_report(shots: list[dict], events: list[dict], options: dict,
                               music_analysis: dict | None = None, requested_duration: float = 0.0) -> dict:
    """Report usable montage capacity, not raw source duration."""
    details = _selection_capacity_details(shots, options)
    event_by_shot = {str(shot_id): event for event in (events or [])
                     for shot_id in (event.get("shot_ids") or [])}
    episode_seconds = {}
    dialogue_seconds = 0.0
    vertical_seconds = 0.0
    for shot in shots or []:
        shot_id = str(shot.get("id") or "")
        length = min(float(shot.get("duration") or 0), float(_pacing_profile(options)["max"]))
        event = event_by_shot.get(shot_id) or {}
        event_id = str(event.get("id") or "unknown")
        episode_seconds[event_id] = round(episode_seconds.get(event_id, 0.0) + max(0.0, length), 3)
        if event.get("dialogue"):
            dialogue_seconds += max(0.0, length)
        if shot.get("face_box") or shot.get("face_detected") or shot.get("reframe_mode") in {"face_yunet", "face_haar"}:
            vertical_seconds += max(0.0, length)
    markers = [float(x) for x in (music_analysis or {}).get("strong_accents", []) if isinstance(x, (int, float))]
    beat_available = bool(markers)
    return {"version": "cinematic-character-capacity-1", "requested_duration_seconds": round(float(requested_duration or 0), 3),
            "source_candidate_seconds": round(sum(float(x.get("duration") or 0) for x in shots or []), 3),
            "pacing_capacity_seconds": round(details["capacity"], 3), "source_capacity_seconds": round(details["source_capacity"], 3),
            "transition_loss_seconds": details["transition_loss"], "dropped_short_shots": details["dropped_short_shots"],
            "speech_candidate_seconds": round(dialogue_seconds, 3), "vertical_crop_candidate_seconds": round(vertical_seconds, 3),
            "episode_count": len([key for key in episode_seconds if key != "unknown"]),
            "episode_distribution_seconds": episode_seconds, "music_accent_count": len(markers),
            "music_accent_alignment": "available_for_planning" if beat_available else "NOT_AVAILABLE",
            "target_reserve_seconds": [60, 90],
            "target_reserve_status": "PASS" if details["capacity"] >= 60 else "BLOCKED_SOURCE_OR_IDENTITY_CAPACITY",
            "requested_duration_supported": details["capacity"] >= float(requested_duration or 0) - DURATION_TOLERANCE,
            "method": "pacing-bounded-duration-plus-dialogue-crop-episode-music-diagnostics"}


def _related_event_expansion(events: list[dict], arc: list[dict]) -> list[dict]:
    """Return only nearby or visually related events for a bounded pool expansion."""
    selected_ids = {str(event.get("id")) for event in arc}
    positions = {str(event.get("id")): index for index, event in enumerate(events)}
    selected_positions = [positions[event_id] for event_id in selected_ids if event_id in positions]
    if not selected_positions:
        return []
    groups = {str(event.get("dominant_visual_group") or "") for event in arc}
    groups.discard("")
    dialogue = {bool(event.get("dialogue")) for event in arc}
    ranked = []
    for event in events:
        event_id = str(event.get("id"))
        if event_id in selected_ids or event_id not in positions:
            continue
        distance = min(abs(positions[event_id] - position) for position in selected_positions)
        same_group = bool(str(event.get("dominant_visual_group") or "") in groups)
        nearby = distance <= 6 and bool(event.get("dialogue")) in dialogue
        if not (same_group or nearby):
            continue
        ranked.append((0 if same_group else 1, distance, -float(event.get("local_discovery_score") or 0), event))
    ranked.sort(key=lambda item: item[:3])
    return [item[3] for item in ranked]


def _safe_visual_intervals_from_vad(source: Path, source_info: dict, start: float, end: float,
                                    options: dict | None = None) -> tuple[list[tuple[float, float]], dict]:
    """Return source gaps with explicit speech/non-speech evidence.

    ``legacy_energy`` remains the default for Stage 6C.5 compatibility.  The
    experimental ``speech_specific`` path never calls an RMS-active interval
    speech by itself: missing ASR or VAD evidence is recorded as uncertain.
    """
    if end <= start or not (source_info.get("audio_streams") or []):
        return [], {"status": "NOT_AVAILABLE", "reason": "selected source audio is missing"}
    try:
        selected_options = options if isinstance(options, dict) else {"audio_track_index": -1, "audio_language": ""}
        track = _selected_audio_stream(source_info, selected_options)
        if not track:
            return [], {"status": "NOT_AVAILABLE", "reason": "selected source audio is missing"}
        samples = _audio_samples(source, start, end - start, audio_ordinal=int(track.get("audio_ordinal") or 0))
        active = _energy_vad_windows(samples, origin=start)
        if selected_options.get("speech_activity_mode") == "speech_specific":
            def overlapping(rows):
                return [row for row in (rows or [])
                        if isinstance(row, dict) and
                        float(row.get("end") or 0) > start and
                        float(row.get("start") or 0) < end]

            states = speech_activity.classify_interval_states(
                start, end, energy_windows=active,
                speech_windows=overlapping(selected_options.get("_speech_vad_windows")),
                non_speech_windows=overlapping(selected_options.get("_non_speech_audio_windows")),
                asr_words=overlapping(selected_options.get("_speech_activity_words")),)
            safe = speech_activity.safe_visual_intervals(states)
            uncertain_seconds = sum(float(row["end"]) - float(row["start"]) for row in states
                                    if row.get("state") == speech_activity.UNCERTAIN)
            return safe, {
                "status": "MEASURED",
                "method": "speech_specific_activity_states",
                "audio_policy": "preserve_original",
                "speech_specific_vad": "MEASURED" if selected_options.get("_speech_vad_windows") else "NOT_AVAILABLE",
                "active_intervals": active,
                "activity_states": states,
                "safe_intervals": [{"start": round(a, 3), "end": round(b, 3)} for a, b in safe],
                "uncertain_seconds": round(uncertain_seconds, 3),
            }
        cursor = start
        safe = []
        for row in active:
            left = max(start, float(row.get("start") or start))
            right = min(end, float(row.get("end") or end))
            if left - cursor >= 0.65:
                safe.append((cursor, left))
            cursor = max(cursor, right)
        if end - cursor >= 0.65:
            safe.append((cursor, end))
        return safe, {"status": "PASS", "method": "energy_vad_complement", "audio_track": dict(track),
                      "active_intervals": active, "safe_intervals": [{"start": round(a, 3), "end": round(b, 3)} for a, b in safe]}
    except Exception as exc:  # noqa: BLE001 - no VAD proof means no silent gap claim
        return [], {"status": "NOT_AVAILABLE", "reason": str(exc)[:180]}


def _select_paced_shots(events: list[dict], scenes: list[dict], arc: list[dict], notes: dict | None,
                        options: dict, duration: float) -> list[dict]:
    """Select expressive approved shots while keeping complete semantic units atomic."""
    by_id = {str(x.get("id")): x for x in scenes}
    recommendations = _validated_event_recommendations(notes, events)
    director_shot_ids = _validated_director_shot_ids(notes, scenes)
    global_shot_ids = {str(x) for x in ((notes or {}).get("global_candidate_shot_ids") or [])}
    character_pool_ids = set(director_shot_ids) | global_shot_ids if _is_character_edit(options) else set(director_shot_ids)
    blocks = _semantic_blocks(notes, events, scenes)
    block_by_event = {str(block.get("source_event_id")): block for block in blocks}
    block_by_id = {str(block.get("id")): block for block in blocks}
    for event in events:
        mapped = block_by_id.get(str(event.get("semantic_block_id") or ""))
        if mapped:
            block_by_event[str(event.get("id"))] = mapped
    for block in blocks:
        if len(block.get("source_event_ids") or []) > 1:
            for event_id in block.get("source_event_ids") or []:
                block_by_event[str(event_id)] = block
    director_sequence = _director_block_sequence(notes, blocks)
    director_event_rank = {str(block_by_event[block_id].get("source_event_id")): rank
                           for rank, block_id in enumerate(director_sequence.get("block_ids") or [])
                           if block_id in block_by_event}
    strict_vertical_ids = {str(x) for x in (options.get("_strict_vertical_candidate_ids") or [])}
    director_rank = {shot_id: rank for rank, shot_id in enumerate(director_shot_ids)}
    target_only = _is_character_edit(options) and any(
        isinstance(scene, dict) and "target_subject_evidence" in scene for scene in scenes)
    dialogue_confirmed_ids = {
        str(scene.get("id")) for scene in scenes
        if (scene.get("target_subject_evidence") or {}).get("status") == "confirmed"
    }
    boundary_ids = strict_vertical_ids or dialogue_confirmed_ids
    candidates = []
    seen = set()
    for event in arc:
        event_block = block_by_event.get(str(event.get("id"))) or {}
        event_score = float(recommendations.get(str(event.get("id")), {}).get("score") or 0) / 100.0
        event_shots = []
        for shot_id in event.get("shot_ids") or []:
            shot = by_id.get(str(shot_id))
            if (not shot or shot.get("excluded") or
                    str(shot.get("id")) in {str(x) for x in (options.get("_dialogue_boundary_excluded_shot_ids") or [])} or
                    float(shot.get("duration") or 0) < 0.65 or shot["id"] in seen):
                continue
            if strict_vertical_ids and str(shot.get("id")) not in strict_vertical_ids:
                continue
            if target_only and (shot.get("target_subject_evidence") or {}).get("status") != "confirmed":
                continue
            if target_only and _shot_overlaps_unproven_dialogue(shot, event_block, boundary_ids):
                continue
            score = _shot_expressiveness(shot, event, options, event_score)
            event_shots.append((score, shot))
            seen.add(shot["id"])
        if event_shots:
            if character_pool_ids and not options.get("_allow_director_pool_expansion") and not strict_vertical_ids:
                approved = [item for item in event_shots if str(item[1].get("id")) in character_pool_ids]
                block = block_by_event.get(str(event.get("id"))) or {}
                required_ids = {str(value) for value in (block.get("required_dialogue_unit_ids") or [])}
                continuation = [item for item in event_shots if required_ids.intersection(
                    {str(unit.get("id")) for unit in _semantic_units_for_shot(blocks, str(item[1].get("id")))})]
                if approved or continuation:
                    event_shots = list(dict((str(item[1].get("id")), item)
                                            for item in approved + continuation).values())
                else:
                    event_shots = []
            if not event_shots:
                continue
            event_shots.sort(key=lambda x: (0 if x[1].get("id") in character_pool_ids else 1,
                                            director_rank.get(str(x[1].get("id")), 999999), -x[0],
                                            -float(x[1].get("dialogue_complete_overlap_seconds") or 0),
                                            -float(x[1].get("dialogue_overlap_seconds") or 0),
                                            -float(x[1].get("duration") or 0)))
            candidates.append((event, event_shots))
    if not candidates:
        return []
    profile = _pacing_profile(options)
    target_count = int(math.ceil(duration / float(profile["target"])))
    selected = []
    selected_ids = set()
    # One anchor per event first keeps a story/character edit visually varied.
    for event, ranked in candidates:
        block = block_by_event.get(str(event.get("id"))) or {}
        required_ids = {str(value) for value in (block.get("required_dialogue_unit_ids") or [])}
        required_shots = [shot for _score, shot in ranked
                          if required_ids.intersection({str(unit.get("id")) for unit in
                                                        _semantic_units_for_shot(blocks, str(shot.get("id")))})]
        for shot in required_shots:
            if str(shot.get("id")) not in selected_ids:
                selected.append((event, shot))
                selected_ids.add(str(shot.get("id")))
        if not required_shots and str(ranked[0][1].get("id")) not in selected_ids:
            selected.append((event, ranked[0][1]))
            selected_ids.add(str(ranked[0][1].get("id")))
    # Every mode may consume more approved expressive shots when the anchor
    # count cannot carry the requested duration.  Ranking stays local to the
    # selected event arc; no arbitrary neighbouring frames are injected.
    extras = [(score, event, shot) for event, ranked in candidates for score, shot in ranked[1:]]
    for _score, event, shot in sorted(extras, reverse=True, key=lambda x: x[0]):
        chosen = [item[1] for item in selected]
        if len(selected) >= target_count and _selection_capacity(chosen, options) >= duration - 2 / 30:
            break
        if str(shot.get("id")) not in selected_ids:
            selected.append((event, shot))
            selected_ids.add(str(shot.get("id")))
    if director_event_rank:
        # Stage 6D Director order is an editorial decision.  Chronological
        # source sorting is only a fallback when no semantic sequence exists.
        selected.sort(key=lambda x: (director_event_rank.get(str(x[0].get("id")), 999999),
                                     float(x[1].get("start") or 0)))
    else:
        selected.sort(key=lambda x: float(x[1].get("start") or 0))
    return [shot for _event, shot in selected]


def _select_event_arc(events: list[dict], notes: dict | None, duration: float, options: dict | None = None,
                      semantic_blocks: list[dict] | None = None) -> tuple[list[dict], str, str]:
    options = options if isinstance(options, dict) else {}
    if not events:
        return [], "", "fallback_local"
    recommendations = _validated_event_recommendations(notes, events)
    director_event_order = [str(x) for x in ((notes or {}).get("scene_order") or []) if str(x) in {str(e.get("id")) for e in events}]
    event_order_rank = {event_id: rank for rank, event_id in enumerate(director_event_order)}
    blocks = _semantic_blocks(notes, events, [], [])
    semantic_sequence = _director_block_sequence(notes, blocks)
    semantic_event_order = {}
    for rank, block_id in enumerate(semantic_sequence.get("block_ids") or []):
        block = next((row for row in blocks if str(row.get("id")) == str(block_id)), None)
        for event_id in (block or {}).get("source_event_ids") or [(block or {}).get("source_event_id")]:
            if event_id:
                semantic_event_order[str(event_id)] = rank
    mode = str(options.get("edit_mode") or "cinematic_story")
    if mode == "cinematic_story" and options.get("_cinematic_story_local_selection"):
        conversation, report = _story_conversation_arc(events, semantic_blocks or blocks, duration, options)
        if conversation:
            return conversation, "Contiguous complete conversation selected locally from canonical speech.", "local_conversation"
    if mode == "character_edit":
        max_target_events = 48 if options.get("_allow_local_semantic_capacity_extension") else 10
        target_events = max(3, min(max_target_events, int(math.ceil(duration / 4.0))))
        if options.get("_allow_local_semantic_capacity_extension") and semantic_event_order:
            target_events = min(max_target_events, max(target_events, len(semantic_event_order)))
        target_evidence_exists = any("target_subject_shot_count" in event for event in events)
        relevant_events = [event for event in events if (
            float(event.get("target_subject_shot_count") or 0) > 0 if target_evidence_exists else
            (float(event.get("face_shot_count") or 0) > 0 or float(event.get("subject_track_count") or 0) > 0 or bool(event.get("dialogue"))))]
        if target_evidence_exists and isinstance(notes, dict):
            director_event_ids = {str(x) for x in (notes.get("scene_order") or [])}
            director_event_ids.update(str(x.get("event_id") or x.get("source_id") or "")
                                      for x in (notes.get("recommendations") or []) if isinstance(x, dict))
            director_event_ids.update(str(x) for x in (notes.get("global_candidate_event_ids") or []))
            director_event_ids.update(str(x) for x in semantic_event_order)
            director_event_ids.discard("")
            if director_event_ids:
                relevant_events = [event for event in relevant_events if str(event.get("id")) in director_event_ids]
        event_pool = relevant_events if target_evidence_exists or len(relevant_events) >= 3 else events
        global_event_ids = {str(x) for x in ((notes or {}).get("global_candidate_event_ids") or [])}
        dialogue_mode = str(options.get("audio_mode") or "") in {"dialogue_music", "dialogue_intro_music", "music_key_dialogue"}
        if dialogue_mode:
            # A global visual ranking may otherwise fill every timeline band
            # with silent shots.  Retain at least one confirmed dialogue event
            # so the audio contract cannot fail only after planning.
            dialogue_events = [event for event in relevant_events if event.get("dialogue") and
                               (not target_evidence_exists or float(event.get("target_subject_shot_count") or 0) > 0)]
            for dialogue_event in dialogue_events:
                if dialogue_event not in event_pool:
                    event_pool.append(dialogue_event)
        if semantic_event_order:
            ranked = [event for event in event_pool if str(event.get("id")) in semantic_event_order]
            ranked.sort(key=lambda event: (semantic_event_order[str(event.get("id"))],
                                           float(event.get("start") or 0)))
            if not options.get("semantic_director_v3"):
                ranked.extend(event for event in event_pool if event not in ranked)
        elif global_event_ids and event_pool:
            # Global retrieval is a material search, not a replay of the old
            # four-event Director order.  Pick strong target-supported events
            # from separated source bands first, then fill by evidence.  This
            # keeps the final Director diverse without admitting unconfirmed
            # faces or expanding the candidate pool beyond the audit.
            ordered_pool = sorted(event_pool, key=lambda event: float(event.get("start") or 0))
            band_count = min(target_events, len(ordered_pool))
            ranked = []
            for band in range(band_count):
                left = int(len(ordered_pool) * band / band_count)
                right = int(len(ordered_pool) * (band + 1) / band_count)
                band_events = ordered_pool[left:max(left + 1, right)]
                best = max(band_events, key=lambda event: (
                    float(event.get("target_subject_vertical_candidate_ratio") or 0),
                    float(event.get("target_subject_shot_count") or 0),
                    float(event.get("duration") or 0),
                    float(recommendations.get(str(event.get("id")), {}).get("score") or 0),
                    float(event.get("local_discovery_score") or 0)))
                if best not in ranked:
                    ranked.append(best)
            ranked.extend(event for event in sorted(event_pool, key=lambda event: (
                -float(event.get("target_subject_vertical_candidate_ratio") or 0),
                -float(event.get("target_subject_shot_count") or 0),
                -float(event.get("duration") or 0),
                -float(recommendations.get(str(event.get("id")), {}).get("score") or 0),
                float(event.get("start") or 0))) if event not in ranked)
            if dialogue_mode:
                dialogue_events = sorted((event for event in event_pool if event.get("dialogue")), key=lambda event: (
                    -float(event.get("target_subject_complete_dialogue_seconds") or 0),
                    -float(event.get("target_subject_complete_dialogue_shot_count") or 0),
                    -float(event.get("complete_dialogue_word_count") or 0),
                    -float(event.get("complete_dialogue_phrase_count") or 0),
                    -float(event.get("dialogue_shot_count") or 0),
                    -float(event.get("dialogue_word_count") or 0),
                    -float(event.get("target_subject_shot_count") or 0),
                    -float(event.get("duration") or 0),
                    float(event.get("start") or 0)))
            if dialogue_events and not any(event.get("dialogue") for event in ranked[:target_events]) and not (
                    semantic_event_order and options.get("semantic_director_v3")):
                    dialogue_event = dialogue_events[0]
                    ranked = [event for event in ranked if event is not dialogue_event]
                    ranked.insert(min(target_events - 1, len(ranked)), dialogue_event)
        else:
            ranked = sorted(event_pool, key=lambda event: (
                0 if str(event.get("id")) in event_order_rank else 1,
                event_order_rank.get(str(event.get("id")), 999999),
                -float(recommendations.get(str(event.get("id")), {}).get("score") or 0),
                -float(event.get("face_shot_count") or 0),
                -float(event.get("local_discovery_score") or 0)))
        chosen = []
        groups = []
        for event in ranked:
            group = str(event.get("dominant_visual_group") or "")
            if group and group not in groups:
                groups.append(group)
            if len(chosen) >= target_events:
                break
            chosen.append(event)
        if dialogue_mode:
            dialogue_candidates = [event for event in events if event.get("dialogue") and
                                   (not target_evidence_exists or
                                    float(event.get("target_subject_shot_count") or 0) > 0 or
                                    str(event.get("id")) in global_event_ids)]
            if dialogue_candidates and not (semantic_event_order and options.get("semantic_director_v3")):
                dialogue_event = max(dialogue_candidates, key=lambda event: (
                    float(event.get("target_subject_complete_dialogue_seconds") or 0),
                    float(event.get("target_subject_complete_dialogue_shot_count") or 0),
                    float(event.get("complete_dialogue_word_count") or 0),
                    float(event.get("complete_dialogue_phrase_count") or 0),
                    float(event.get("dialogue_shot_count") or 0),
                    float(event.get("dialogue_word_count") or 0),
                    len(str(event.get("dialogue") or "")),
                    float(event.get("target_subject_shot_count") or 0),
                    -float(event.get("start") or 0)))
                chosen_dialogue = max((len(str(event.get("dialogue") or "")) for event in chosen), default=0)
                if dialogue_event not in chosen and len(str(dialogue_event.get("dialogue") or "")) > chosen_dialogue:
                    if len(chosen) >= target_events:
                        chosen[-1] = dialogue_event
                    else:
                        chosen.append(dialogue_event)
        if semantic_event_order:
            chosen = sorted(chosen, key=lambda event: semantic_event_order.get(str(event.get("id")), 999999))
        else:
            chosen = sorted(chosen, key=lambda event: float(event.get("start") or 0))
        concept = str((notes or {}).get("concept") or "Character Edit: visually related anchors across the source")[:300]
        return chosen, concept, "ai_character" if recommendations else "local_character"
    if recommendations:
        target = duration + 1.0
        positions = {str(event["id"]): index for index, event in enumerate(events)}
        recommendation_positions = sorted(positions[event_id] for event_id in recommendations)
        best = None
        for left in range(len(events)):
            total = 0.0
            for right in range(left, min(len(events), left + 40)):
                total += float(events[right]["duration"])
                if total < target:
                    continue
                window = events[left:right + 1]
                hits = sorted(positions[event_id] for event_id in recommendations if left <= positions[event_id] <= right)
                score = sum(float(recommendations[events[index]["id"]]["score"]) / 100.0 for index in hits)
                score += 0.22 * len(hits)
                # Prefer recommendations that form a compact, related run;
                # two distant high-scoring frames should not make a random
                # cross-film montage beat a nearby event sequence.
                for first, second in zip(hits, hits[1:]):
                    score += 0.45 * max(0.0, 1.0 - (second - first) / 24.0)
                score += 0.04 * sum(float(x.get("local_discovery_score") or 0) for x in window) / len(window)
                score -= 0.002 * max(0.0, total - target)
                key = (round(score, 6), len(hits), -left)
                if best is None or key > best[0]:
                    best = (key, window)
                future_recommendations = [position for position in recommendation_positions if position > right]
                close_future = future_recommendations and future_recommendations[0] <= right + 12
                if total >= target + 12.0 and not close_future:
                    break
        arc = best[1] if best else events[:]
        concept = str(notes.get("concept") or "Coherent event sequence")[:300]
        return arc, concept, "ai_semantic"
    target = duration + 1.0
    best = None
    for start in range(len(events)):
        total = 0.0
        for end in range(start, min(len(events), start + 18)):
            total += float(events[end]["duration"])
            if total >= target:
                window = events[start:end + 1]
                score = sum(float(x.get("local_discovery_score") or 0) for x in window) / len(window)
                score += 0.15 if any(x.get("dialogue") for x in window) else 0.0
                candidate = (score, window)
                if best is None or candidate[0] > best[0]:
                    best = candidate
                break
    arc = best[1] if best else events[:]
    return arc, "Local coherent event sequence; semantic AI review was not used.", "fallback_local"


def _strict_vertical_preflight(source: Path, source_info: dict, scenes: list[dict], events: list[dict],
                               current_shots: list[dict], notes: dict | None, target_reference: dict,
                               cancel=None, cached_vertical: dict | None = None,
                               boundary_excluded_shot_ids: list[str] | None = None,
                               boundary_speech_intervals: dict | None = None,
                               options: dict | None = None) -> tuple[list[dict], dict]:
    """Reject unsafe Character Edit shots before timeline construction.

    The reserve is limited to Director/global-index candidates with confirmed
    target evidence.  A crop that would need bars or an adaptive foreground
    is rejected here, before it can become a render fallback.
    """
    semantic_blocks = _semantic_blocks(notes, events, scenes)
    target_ids = set(_narrative_target_shot_ids(notes, scenes)) if _is_narrative_character_edit(options or {}) else set()
    context_ids = set(_narrative_context_shot_ids(notes, scenes)) if _is_narrative_character_edit(options or {}) else set()
    legacy_context_fallback = False
    if _is_narrative_character_edit(options or {}) and not target_ids and not context_ids:
        # Stage 6E.3 cached answers predate the explicit target/context split.
        # Keep the saved Director block order as target material and admit only
        # source-backed Global Discovery shots outside that order as context;
        # they remain non-target and are bounded later by the proposed 40%
        # context ceiling.
        sequence_ids = {str(row.get("block_id") or "") for row in
                        (notes or {}).get("director_sequence", {}).get("rows") or []
                        if isinstance(row, dict) and row.get("block_id")}
        for block in semantic_blocks:
            if str(block.get("id") or "") not in sequence_ids:
                continue
            for interval in block.get("source_intervals") or []:
                source_id = str(interval.get("source_id") or "")
                if source_id:
                    target_ids.add(source_id)
                    target_ids.add(cinematic_stage6d._base_source_id(source_id))
        global_ids = {str(value) for value in (notes or {}).get("global_candidate_shot_ids") or [] if value}
        context_ids = {value for value in global_ids if value not in target_ids and
                       cinematic_stage6d._base_source_id(value) not in target_ids}
        legacy_context_fallback = bool(context_ids)
    approved_ids = set(_validated_director_shot_ids(notes, scenes))
    if _is_narrative_character_edit(options or {}):
        approved_ids.update(target_ids)
        approved_ids.update(context_ids)
    # Semantic Director V4 receives Global Discovery as identity context, but
    # it may only widen the strict visual reserve through exact candidate
    # intervals that carry current crop proof.  The stable Stage 6D path keeps
    # its existing Global Discovery pool unchanged.
    if not (options or {}).get("semantic_director_v3"):
        approved_ids.update(str(x) for x in ((notes or {}).get("global_candidate_shot_ids") or []))
    semantic_completion_ids = {str(value) for value in (options or {}).get("_semantic_completion_source_ids", []) if value}
    approved_ids.update(semantic_completion_ids)
    # Stage 6E's experimental narrative-first pass starts from complete local
    # utterances and widens the visual pool only after source-backed retrieval.
    # Identity and crop are still checked by this preflight; these IDs are not
    # an approval or a bypass of the strict vertical gate.
    narrative_ids = {str(value) for value in (options or {}).get("_stage6e_narrative_candidate_ids", []) if value}
    approved_ids.update(narrative_ids)
    recovery_ids = {str(value) for value in (options or {}).get("_dialogue_boundary_recovery_candidate_ids", []) if value}
    approved_ids.update(recovery_ids)
    narrative_segments = {}
    for row in (options or {}).get("_stage6e_narrative_intervals") or []:
        if not isinstance(row, dict) or not row.get("source_id"):
            continue
        try:
            left, right = float(row.get("source_in")), float(row.get("source_out"))
        except (TypeError, ValueError):
            continue
        if right > left:
            narrative_segments[str(row["source_id"])] = {"source_in": left, "source_out": right}
    block_by_event = _semantic_block_by_event(semantic_blocks)
    by_id = {str(row.get("id")): row for row in scenes}
    event_by_shot = {str(shot_id): str(event.get("id")) for event in events
                     for shot_id in (event.get("shot_ids") or [])}
    approved_ids.update(str(row.get("id")) for row in current_shots if row.get("id"))
    cached_segments = {}
    cached_accepted_ids = set()
    cached_candidate_ids = set()
    cached_rejected = {}
    boundary_excluded = {str(value) for value in (boundary_excluded_shot_ids or [])}
    if (isinstance(cached_vertical, dict) and cached_vertical.get("source_reference_verified") and
            cached_vertical.get("technical_status", "PASS") == "PASS"):
        cached_accepted_ids = {str(value) for value in (cached_vertical.get("accepted_shot_ids") or [])}
        cached_candidate_ids = {str(value) for value in (cached_vertical.get("candidate_shot_ids") or [])}
        cached_rejected = {str(row.get("source_id")): row for row in (cached_vertical.get("rejected") or [])
                           if isinstance(row, dict) and row.get("source_id")}
        for segment in cached_vertical.get("segments") or []:
            if not isinstance(segment, dict) or not segment.get("source_id"):
                continue
            cached_segments[str(segment["source_id"])] = segment
    ordered_ids = []
    for row in current_shots:
        shot_id = str(row.get("id"))
        if shot_id not in ordered_ids:
            ordered_ids.append(shot_id)
    ordered_ids.extend(sorted((shot_id for shot_id in approved_ids if shot_id in by_id and shot_id not in ordered_ids),
                              key=lambda shot_id: (float(by_id[shot_id].get("start") or 0), shot_id)))
    ordered_ids.extend(sorted((shot_id for shot_id in narrative_segments if shot_id not in ordered_ids),
                              key=lambda shot_id: (float(narrative_segments[shot_id]["source_in"]), shot_id)))
    # A verified Stage 6C.5 plan is an immutable technical reserve for the
    # same source.  Keep those exact approved intervals eligible even when a
    # later semantic Director pool narrows the current candidate set.
    for shot_id in cached_segments.keys() | cached_accepted_ids | cached_candidate_ids:
        if shot_id in by_id and shot_id not in ordered_ids:
            ordered_ids.append(shot_id)
    reserve = [row for row in scenes if str(row.get("id")) in approved_ids and not row.get("excluded")
               and float(row.get("duration") or 0) >= 0.65]
    reserve.sort(key=lambda row: (float(row.get("start") or 0), str(row.get("id"))))
    for row in reserve:
        shot_id = str(row.get("id"))
        if shot_id not in ordered_ids:
            ordered_ids.append(shot_id)
    for shot_id in cached_segments:
        if shot_id not in ordered_ids and cinematic_stage6d._base_source_id(shot_id) in by_id:
            ordered_ids.append(shot_id)
    accepted, rejected, interval_audit = [], [], []
    for shot_id in ordered_ids:
        if cancel and cancel():
            raise Cancelled()
        shot = by_id.get(shot_id)
        if not shot and shot_id in narrative_segments:
            candidate_segment = narrative_segments[shot_id]
            parent_id = cinematic_stage6d._base_source_id(shot_id)
            parent = by_id.get(parent_id)
            if parent:
                shot = dict(parent)
                shot["id"] = shot_id
                shot["start"] = float(candidate_segment["source_in"])
                shot["end"] = float(candidate_segment["source_out"])
                shot["duration"] = max(0.0, shot["end"] - shot["start"])
        if not shot and shot_id in cached_segments:
            cached_segment = cached_segments[shot_id]
            parent_id = cinematic_stage6d._base_source_id(cached_segment.get("parent_shot_id") or shot_id)
            parent = by_id.get(parent_id)
            if parent:
                shot = dict(parent)
                shot["id"] = shot_id
                shot["start"] = float(cached_segment.get("source_in") or parent.get("start") or 0)
                shot["end"] = float(cached_segment.get("source_out") or parent.get("end") or shot["start"])
                shot["duration"] = max(0.0, shot["end"] - shot["start"])
        if not shot:
            continue
        event_id = str(shot.get("event_id") or event_by_shot.get(shot_id) or "")
        block = block_by_event.get(event_id) or {}
        block_id = str(block.get("id") or shot.get("semantic_block_id") or "")
        context_only = bool(shot_id in context_ids and shot_id not in target_ids)
        anchor_class = "context_face" if context_only else "target_character"
        available_duration = round(float(shot.get("end") or 0) - float(shot.get("start") or 0), 3)
        cached_segment = cached_segments.get(shot_id)
        crop_anchor_policy = "context_independent_v1" if context_only else "target_reference_v1"
        crop_cache_key = cinematic_stage6e.fingerprint({
            "source_id": shot_id,
            "source_in": round(float(shot.get("start") or 0), 6),
            "source_out": round(float(shot.get("end") or 0), 6),
            "reference": cinematic_stage6e.fingerprint(target_reference) if not context_only else "none",
            "anchor_policy": crop_anchor_policy,
            "crop_algorithm_version": "cinematic-strict-vertical-preflight-6f4",
        })
        if (shot_id in cached_rejected and shot_id not in cached_accepted_ids and shot_id not in boundary_excluded and
                not context_only and not shot.get("excluded") and float(shot.get("duration") or 0) >= 0.65):
            prior = dict(cached_rejected[shot_id])
            prior.update({"source_id": shot_id, "parent_shot_id": shot_id, "semantic_block_id": block_id,
                          "event_id": event_id, "available_duration": available_duration,
                          "source_in": round(float(shot.get("start") or 0), 3),
                          "source_out": round(float(shot.get("end") or 0), 3),
                          "status": "reused_cached", "stage": "cache_reuse_rejected",
                          "cache_original_status": "rejected",
                          "reason": str(prior.get("reason") or "rejected by prior immutable preflight")})
            rejected.append(dict(prior, status="rejected"))
            interval_audit.append(prior)
            continue
        if ((cached_segment or shot_id in cached_accepted_ids) and shot_id not in boundary_excluded and not shot.get("excluded") and
                float(shot.get("duration") or 0) >= 0.65 and
                (not context_only or str((cached_segment or {}).get("anchor_policy") or "") == "context_independent_v1") and
                (not cached_segment or
                 (float(cached_segment.get("source_in") or 0) >= float(shot.get("start") or 0) - 0.15 and
                  float(cached_segment.get("source_out") or 0) <= float(shot.get("end") or 0) + 0.15 and
                  float(cached_segment.get("source_out") or 0) > float(cached_segment.get("source_in") or 0)))):
            shot["_semantic_event_id"] = event_id
            shot["_semantic_block_id"] = block_id
            shot["cache_status"] = "reused_cached"
            shot["anchor_class"] = anchor_class
            shot["identity_evidence"] = ({"status": "not_applicable", "classification": "context_face",
                                           "identity_credited": False, "source": "narrative-context-policy"}
                                          if context_only else shot.get("target_subject_evidence") or {
                                              "status": "confirmed", "source": "stage6c5-cache"})
            shot["crop_evidence"] = {
                "status": "confirmed", "source": "stage6c5-cache",
                "source_reference": str((cached_vertical or {}).get("source_reference") or "")}
            cache_start = float((cached_segment or {}).get("source_in") or shot.get("start") or 0)
            cache_end = float((cached_segment or {}).get("source_out") or shot.get("end") or cache_start)
            try:
                _visual_ranges, cache_vad = _safe_visual_intervals_from_vad(
                    source, source_info, cache_start, cache_end, options=options)
            except Exception as exc:  # noqa: BLE001 - preserve unavailable evidence explicitly
                cache_vad = {"status": "NOT_AVAILABLE", "reason": str(exc)[:180]}
            shot["dialogue_boundary_evidence"] = cache_vad or {
                "status": "NOT_AVAILABLE", "source": "stage6d-current-run"}
            accepted.append(shot)
            interval_audit.append({"source_id": shot_id, "parent_shot_id": shot_id, "semantic_block_id": block_id,
                                   "event_id": event_id, "identity_evidence": {"status": "confirmed", "source": "stage6c5-cache"},
                                   "crop_evidence": {"status": "confirmed", "source": "stage6c5-cache"},
                                   "dialogue_boundary_evidence": {"status": "not_checked"},
                                   "theme_fit": {"status": "not_selected", "source": "director-sequence"},
                                   "source_in": round(float(shot.get("start") or 0), 3),
                                   "source_out": round(float(shot.get("end") or 0), 3),
                                   "available_duration": available_duration, "status": "reused_cached",
                                   "stage": "cache_reuse", "reason": "verified immutable Stage 6C.5 interval reused",
                                   "anchor_policy": crop_anchor_policy, "crop_cache_key": crop_cache_key,
                                   "crop_algorithm_version": "cinematic-strict-vertical-preflight-6f4"})
            continue
        segment = {"source_in": float(shot.get("start") or 0),
                   "source_out": float(shot.get("end") or 0)}
        try:
            center, reason, trajectory, details = _sample_segment_crop(
                source, segment, source_info, cancel=cancel,
                target_reference=None if context_only else target_reference,
                require_target=not context_only)
            safe = bool(center is not None and trajectory and
                        not details.get("source_letterbox_detected"))
        except Exception as exc:  # noqa: BLE001
            center, reason, trajectory, details = None, str(exc)[:180], [], {}
            safe = False
        if shot_id in boundary_excluded:
            safe = False
            reason = "dialogue boundary excluded; checking only safe sub-intervals"
        try:
            visual_ranges, vad_evidence = _safe_visual_intervals_from_vad(
                source, source_info, float(shot.get("start") or 0), float(shot.get("end") or 0), options=options)
        except Exception as exc:  # noqa: BLE001 - evidence records unavailable VAD rather than rejecting it
            visual_ranges, vad_evidence = [], {"status": "NOT_AVAILABLE", "reason": str(exc)[:180]}
        record = {"source_id": shot_id, "parent_shot_id": shot_id, "event_id": event_id,
                  "semantic_block_id": block_id,
                  "identity_evidence": ({"status": "not_applicable", "classification": "context_face",
                                         "identity_credited": False, "source": "narrative-context-policy"}
                                        if context_only else shot.get("target_subject_evidence") or {"status": "not_checked"}),
                  "anchor_class": anchor_class,
                  "crop_evidence": {"status": "confirmed" if safe else "rejected", "reason": reason,
                                    "trajectory_points": len(trajectory or []),
                                    "source_letterbox_detected": bool(details.get("source_letterbox_detected"))},
                  "dialogue_boundary_evidence": vad_evidence or {"status": "not_checked"},
                  "theme_fit": {"status": "not_selected", "reason": "technical reserve is separate from semantic selection"},
                  "source_in": round(float(shot.get("start") or 0), 3),
                  "source_out": round(float(shot.get("end") or 0), 3),
                  "available_duration": available_duration,
                  "status": "checked_accepted" if safe else "rejected", "stage": "crop_and_identity", "reason": reason,
                  "anchor_policy": crop_anchor_policy, "crop_cache_key": crop_cache_key,
                  "crop_algorithm_version": "cinematic-strict-vertical-preflight-6f4",
                  "coverage": details.get("coverage", 0.0),
                  "source_letterbox_detected": bool(details.get("source_letterbox_detected")),
                  "trajectory_points": len(trajectory or []),
                  "speech_exclusion_evidence": vad_evidence or {"status": "NOT_CHECKED"}}
        if safe:
            shot["_semantic_event_id"] = event_id
            shot["_semantic_block_id"] = block_id
            shot["anchor_class"] = anchor_class
            shot["reframe_center_x"], shot["reframe_center_y"] = center if center else (None, None)
            shot["crop_trajectory"] = trajectory or []
            shot["crop_anchor"] = {"anchor_class": anchor_class, "actual_safe_vertical": True,
                                    "crop_anchor_center": [center[0], center[1]] if center else [0.5, 0.5],
                                    "trajectory": trajectory or [],
                                    "target_identity_detection_coverage": details.get("coverage", 0.0),
                                    "identity_status": "NOT_APPLICABLE" if context_only else "CONFIRMED"}
            shot["identity_evidence"] = record["identity_evidence"]
            shot["crop_evidence"] = record["crop_evidence"]
            shot["dialogue_boundary_evidence"] = record["dialogue_boundary_evidence"]
            shot["cache_status"] = "fresh_checked"
            accepted.append(shot)
        else:
            if shot_id in boundary_excluded:
                record["speech_exclusion_evidence"] = vad_evidence or {"status": "NOT_AVAILABLE"}
            rejected.append(record)
            interval_audit.append(record)
            # A full scene can fail trajectory containment while a shorter
            # source interval inside the same approved event is safe. For a
            # dialogue-boundary rejection, only gaps outside the unproven
            # speech interval are eligible; never hide a bad cut by retaining
            # the whole source shot.
            if not details.get("source_letterbox_detected") and float(shot.get("duration") or 0) >= 1.5:
                event_id = str(shot.get("event_id") or next(
                    (event.get("id") for event in events if shot_id in {str(x) for x in (event.get("shot_ids") or [])}), ""))
                shot_start = float(shot.get("start") or 0)
                shot_end = float(shot.get("end") or shot_start)
                candidate_ranges = []
                if shot_id in boundary_excluded:
                    # ASR gaps are only search hints. A gap becomes a visual
                    # interval candidate after an independent source-audio VAD
                    # pass; missing words never prove silence.
                    candidate_ranges = [(float(row.get("start")), float(row.get("end")))
                                        for row in (vad_evidence or {}).get("safe_intervals") or []]
                else:
                    sub_length = min(1.0, float(shot.get("duration") or 0))
                    cursor = shot_start
                    while cursor + 0.65 <= shot_end + 0.001 and len(candidate_ranges) < 8:
                        sub_end = min(shot_end, cursor + sub_length)
                        if sub_end - cursor >= 0.65:
                            candidate_ranges.append((cursor, sub_end))
                        cursor += max(0.7, sub_length - 0.15)
                sub_count = 0
                for cursor, sub_end in candidate_ranges:
                    sub_segment = {"source_in": cursor, "source_out": sub_end}
                    try:
                        sub_center, sub_reason, sub_trajectory, sub_details = _sample_segment_crop(
                            source, sub_segment, source_info, cancel=cancel,
                            target_reference=None if context_only else target_reference,
                            require_target=not context_only)
                        sub_safe = bool(sub_center is not None and sub_trajectory and
                                        not sub_details.get("source_letterbox_detected"))
                    except Exception:  # noqa: BLE001
                        sub_center, sub_reason, sub_trajectory, sub_details, sub_safe = None, "sub-interval crop failed", [], {}, False
                    if sub_safe:
                        clone = dict(shot)
                        clone["id"] = f"{shot_id}::sub-{cursor:.3f}-{sub_end:.3f}"
                        clone["start"], clone["end"] = round(cursor, 3), round(sub_end, 3)
                        clone["duration"] = round(sub_end - cursor, 3)
                        clone["_semantic_event_id"] = event_id
                        clone["_semantic_block_id"] = block_id
                        clone["anchor_class"] = anchor_class
                        clone["reframe_center_x"], clone["reframe_center_y"] = sub_center
                        clone["strict_vertical_subsegment"] = True
                        clone["speech_exclusion_evidence"] = vad_evidence or {"status": "NOT_AVAILABLE"}
                        clone["identity_evidence"] = ({"status": "not_applicable", "classification": "context_face",
                                                        "identity_credited": False, "source": "narrative-context-policy"}
                                                       if context_only else {"status": "confirmed", "source": "strict_vertical_subinterval"})
                        clone["crop_evidence"] = {"status": "confirmed", "source": "strict_vertical_subinterval",
                                                   "trajectory_points": len(sub_trajectory or [])}
                        clone["crop_anchor"] = {"anchor_class": anchor_class, "actual_safe_vertical": True,
                                                 "crop_anchor_center": [sub_center[0], sub_center[1]],
                                                 "trajectory": sub_trajectory or [],
                                                 "target_identity_detection_coverage": sub_details.get("coverage", 0.0),
                                                 "identity_status": "NOT_APPLICABLE" if context_only else "CONFIRMED"}
                        clone["dialogue_boundary_evidence"] = vad_evidence or {"status": "not_checked"}
                        clone["cache_status"] = "fresh_checked"
                        accepted.append(clone)
                        interval_audit.append({"source_id": clone["id"], "parent_shot_id": shot_id,
                                               "semantic_block_id": block_id, "event_id": event_id,
                                               "identity_evidence": clone["identity_evidence"],
                                               "crop_evidence": clone["crop_evidence"],
                                               "dialogue_boundary_evidence": clone["dialogue_boundary_evidence"],
                                               "theme_fit": {"status": "not_selected", "reason": "technical reserve"},
                                               "source_in": clone["start"], "source_out": clone["end"],
                                               "available_duration": clone["duration"], "status": "checked_accepted",
                                               "stage": "safe_subinterval", "reason": "safe source-backed vertical sub-interval",
                                               "anchor_policy": crop_anchor_policy,
                                               "crop_cache_key": cinematic_stage6e.fingerprint({
                                                   "source_id": clone["id"], "source_in": clone["start"], "source_out": clone["end"],
                                                   "reference": cinematic_stage6e.fingerprint(target_reference) if not context_only else "none",
                                                   "anchor_policy": crop_anchor_policy,
                                                   "crop_algorithm_version": "cinematic-strict-vertical-preflight-6f4"}),
                                               "crop_algorithm_version": "cinematic-strict-vertical-preflight-6f4"})
                        sub_count += 1
        if safe:
            interval_audit.append(record)
    report = {"version": "cinematic-strict-vertical-preflight-1",
              "candidate_count": len(ordered_ids), "accepted_count": len(accepted),
              "rejected_count": len(rejected), "accepted_shot_ids": [str(x.get("id")) for x in accepted],
              "rejected": rejected,
              "interval_audit": interval_audit,
              "interval_status_counts": {"checked_accepted": sum(1 for row in interval_audit if row.get("status") == "checked_accepted"),
                                          "reused_cached": sum(1 for row in interval_audit if row.get("status") == "reused_cached"),
                                          "rejected": sum(1 for row in interval_audit if row.get("status") == "rejected"),
                                          "not_checked": sum(1 for row in interval_audit if row.get("status") == "not_checked")},
              "candidate_pool_provenance": {
                  "global_candidate_count": len({str(x) for x in ((notes or {}).get("global_candidate_shot_ids") or [])}),
                  "director_completion_source_count": len(semantic_completion_ids),
                  "director_completion_source_ids": sorted(semantic_completion_ids),
                  "global_candidates_are_not_narrowed_by_director_order": True,
                  "method": "global_discovery_reserve_plus_source_intervals_needed_to_verify_saved_director_block_boundaries",
                  "legacy_context_fallback": legacy_context_fallback,
                  "context_candidate_count": len(context_ids),
              },
              "crop_cache_policy": {
                  "version": "cinematic-crop-cache-policy-6f4",
                  "algorithm_version": "cinematic-strict-vertical-preflight-6f4",
                  "key_fields": ["exact_source_interval", "reference", "anchor_policy", "crop_algorithm_version"],
                  "context_reuses_target_rejections": False,
                  "parent_shot_promoted_from_subinterval": False,
              },
              "reused_cached_shot_ids": [shot_id for shot_id in ordered_ids if (shot_id in cached_segments or shot_id in cached_accepted_ids) and
                                         any(str(row.get("id")) == shot_id for row in accepted)],
              "method": "pre-render YuNet target trajectory, safe 9:16 crop containment and source-bar rejection; verified Stage 6C.5 crop evidence reused for immutable source intervals"}
    return accepted, report


def _active_speaker_index_input(options: dict) -> tuple[dict | list | None, Path | None]:
    """Resolve the complete source speech index without invoking ASR.

    Active Speaker must never silently consume a bounded Discovery/Director
    cache.  Fresh Story analysis binds the exact full-source index; replay
    artifacts carry the same scope in ``dialogue-search.json`` and the index
    itself.  If that proof is absent, fail closed and let the strict contract
    report unavailable speech evidence.
    """
    reference = options.get("_speech_index_reference") if isinstance(options.get("_speech_index_reference"), dict) else {}
    reference_path = Path(str(reference["path"])) if reference.get("path") else None
    root_value = str(options.get("_active_speaker_source_root") or "").strip()
    root = Path(root_value) if root_value else None
    search_report = _json_read(root / "dialogue-search.json", {}) if root is not None else {}
    expected_metadata = reference.get("metadata") if isinstance(reference.get("metadata"), dict) else None
    if expected_metadata is None and isinstance(search_report, dict) and isinstance(search_report.get("metadata"), dict):
        expected_metadata = search_report["metadata"]
    if root is not None and root.is_dir():
        found = speech_index.load_full_source_index(root, metadata=expected_metadata,
                                                    preferred_path=reference_path,
                                                    coverage_report=search_report)
        if found:
            return found[1], found[0]
    candidates = []
    if reference_path:
        candidates.append(reference_path)
    if root is not None and root.is_dir():
        candidates.extend(sorted(root.rglob("speech-index-stage6e1-*.json")))
    for path in candidates:
        data = _json_read(path, None)
        if speech_index.full_source_index_proof(data, expected_metadata=expected_metadata,
                                                coverage_report=search_report):
            return data, path
    explicit = options.get("_active_speaker_speech_index")
    if isinstance(explicit, dict) and speech_index.full_source_index_proof(explicit):
        return explicit, None
    return None, None


def _active_conversation_unit_slices(index, block, unit, source_info):
    """Partition overlapping evidence into an exact complete-unit source chain."""
    coverage = _active_speaker_dialogue_coverage(index, block, unit)
    start, end = coverage["source_start"], coverage["source_end"]
    if not unit.get("complete") or end <= start or not coverage["covered"]:
        return []
    width, height = int(source_info.get("width") or 0), int(source_info.get("height") or 0)
    scene_bounds = {str(item.get("source_id")): (float(item.get("start") or 0), float(item.get("end") or 0))
                    for item in block.get("source_intervals") or []}
    candidates = []
    for row in coverage["intervals"]:
        trajectory = row.get("crop_trajectory") or {}
        points = trajectory.get("points") or []
        if (trajectory.get("actual_safe_vertical") is not True or len(points) < 2 or
                (row.get("active_speaker_evidence") or {}).get("status") != "CONFIRMED"):
            continue
        left = max(start, float(row["source_start"]), min(float(p["time"]) for p in points))
        right = min(end, float(row["source_end"]), max(float(p["time"]) for p in points))
        scene_id = str(row.get("scene_id") or "")
        if scene_bounds:
            if scene_id not in scene_bounds:
                continue
            a, b = scene_bounds[scene_id]
            left, right = max(left, a), min(right, b)
        if right > left:
            candidates.append((round(left, 3), round(right, 3), row))
    cursor, slices = start, []
    while cursor < end - 0.0005:
        available = sorted((item for item in candidates if item[0] <= cursor and item[1] > cursor),
                           key=lambda item: (-item[1], item[0], str(item[2].get("face_track_id") or "")))
        selected = None
        for left, right, row in available:
            points = cinematic_active_speaker.crop_points_for_interval(row, cursor, right)
            if len(points) >= 2 and cinematic_contract.trajectory_crop_safe(points, width, height, 1080, 1920):
                selected = (right, row)
                break
        if selected is None:
            return []
        right, row = selected
        slices.append({"source_in": round(cursor, 3), "source_out": round(right, 3), "row": row})
        cursor = right
    return slices


def _active_conversation_variants(index, blocks, sequence, source_info):
    """Feed fixed whole-utterance variants into the existing semantic solver."""
    by_block = {str(block.get("id")): block for block in blocks}
    selected_blocks, approved_by_id, variants = [], {}, []
    for seq_row in sequence.get("rows") or []:
        block_id = str(seq_row.get("block_id") or "")
        block = by_block.get(block_id) or {}
        required = [str(value) for value in seq_row.get("required_dialogue_unit_ids") or []]
        by_unit = {str(unit.get("id")): unit for unit in block.get("dialogue_units") or []}
        if not required or any(value not in by_unit for value in required):
            raise InsufficientSuitableFootage("Conversation has an unknown or empty required dialogue unit.")
        units = [by_unit[value] for value in required]
        intervals = []
        for unit in units:
            slices = _active_conversation_unit_slices(index, block, unit, source_info)
            if not slices:
                raise InsufficientSuitableFootage("Conversation lost source-bound coverage for " + str(unit.get("id")))
            for item in slices:
                row = dict(item["row"])
                interval_id = "conversation-" + str(len(approved_by_id) + 1)
                row.update({"id": interval_id, "source_id": interval_id,
                            "parent_shot_id": str(row.get("scene_id") or interval_id),
                            "semantic_block_id": block_id})
                approved_by_id[interval_id] = row
                intervals.append({"source_id": interval_id, "parent_shot_id": row["parent_shot_id"],
                                  "source_in": item["source_in"], "source_out": item["source_out"],
                                  "anchor_class": "active_speaker"})
        duration = round(math.fsum(item["source_out"] - item["source_in"] for item in intervals), 3)
        selected_blocks.append({**block, "dialogue_units": units, "dialogue_unit_ids": required,
                                "required_dialogue_unit_ids": required})
        variants.append({"block_id": block_id, "required_dialogue_unit_ids": required,
                         "variants": [{"variant_id": block_id + ":conversation", "block_id": block_id,
                                       "source_intervals": intervals, "duration": duration,
                                       "duration_frames": int(round(duration * FPS)),
                                       "required_dialogue_unit_ids": required,
                                       "full_dialogue_text": [str(unit.get("text") or "") for unit in units],
                                       "variant_kind": "dialogue_block", "eligible": True,
                                       "anchor_classes": ["active_speaker"]}]})
    return selected_blocks, approved_by_id, variants


def _find_active_conversation(source, source_info, scenes, events, options, index,
                              music=None, music_analysis=None, cancel=None, allow_near=False):
    """Return local notes only after the actual production planner passes."""
    blocks = options.get("_active_speaker_semantic_blocks") or []
    target = float(options.get("duration") or 45.0)
    covered_ids = set()
    for block in blocks:
        if cancel and cancel():
            raise Cancelled()
        for unit in block.get("dialogue_units") or []:
            if unit.get("complete") and _active_conversation_unit_slices(index, block, unit, source_info):
                covered_ids.add(str(unit.get("id")))
    windows = cinematic_active_speaker.complete_conversation_windows(
        blocks, covered_ids, target, fps=FPS, near_seconds=3.0 if allow_near else 0.0)
    for window in windows:
        if cancel and cancel():
            raise Cancelled()
        rows = [{"block_id": block_id, "phase": "conversation", "reason": "Complete source dialogue",
                 "required_dialogue_unit_ids": window["required_by_block"][block_id],
                 "transition_reason": "Next complete utterance in the same source-time run"}
                for block_id in window["block_ids"]]
        notes = {"status": "fallback_local", "director_response_status": "LOCAL_SOURCE_BOUND_CONVERSATION",
                 "local_conversation_unit_ids": window["unit_ids"],
                 "director_sequence": {"status": "PASS", "block_ids": window["block_ids"], "rows": rows}}
        local_options = {**options, "_active_speaker_index": index, "_active_speaker_preflight": True,
                         "duration": window["estimated_frames"] / FPS, "ai_scene_selector": False}
        try:
            plan = _make_active_speaker_plan(source, source_info, scenes, events, local_options,
                                             music, music_analysis, "Local source-bound conversation", [], notes,
                                             cancel=cancel)
            required_words = [word for unit in plan.get("semantic_dialogue_units") or []
                              for word in unit.get("words") or []]
            remapped = remap_caption_words(required_words, plan)
            plan["retained_dialogue_timeline"] = {"words": remapped}
            if plan_only_gate(plan, float(source_info["duration"]))["status"] != "PASS":
                continue
            if validate_duration_contract(plan, float(music_analysis["duration"]) if music_analysis and
                                          music_analysis.get("duration") else None):
                continue
        except (InsufficientSuitableFootage, ValueError):
            continue
        return {"notes": notes, "unit_ids": window["unit_ids"], "block_ids": window["block_ids"],
                "source_start": window["source_start"], "source_end": window["source_end"],
                "requested_duration": target, "actual_duration": plan["total_duration"],
                "frames": plan["semantic_timeline"]["total_frames"],
                "exact": plan["semantic_timeline"]["total_frames"] == int(round(target * FPS)),
                "plan_gate": "PASS", "artistic_acceptance": "NOT_RUN"}
    return None


def _ensure_active_speaker_index(source: Path, source_info: dict, scenes: list[dict], events: list[dict],
                                  options: dict, cancel=None) -> dict:
    cached = options.get("_active_speaker_index")
    if isinstance(cached, dict) and options.get("_active_speaker_preflight"):
        return cached
    if (isinstance(cached, dict) and cached.get("version") == cinematic_active_speaker.VERSION and
            (cached.get("progressive_search") or {}).get("version") == cinematic_active_speaker.PROGRESSIVE_SEARCH_VERSION and
            float((cached.get("progressive_search") or {}).get("target_duration_seconds") or -1) == float(options.get("duration") or 45) and
            ((cached.get("progressive_search") or {}).get("status") in {
                "VERIFIED_CONVERSATION_READY", "EXHAUSTED_CANDIDATES_NO_VERIFIED_CONVERSATION"} or
             ((cached.get("progressive_search") or {}).get("status") == "NEAR_TARGET_CONVERSATION_READY" and
              options.get("_active_speaker_allow_near_draft")))):
        return cached
    speech_data, _speech_path = _active_speaker_index_input(options)
    cache_value = str(options.get("_active_speaker_index_path") or "").strip()
    cache_path = Path(cache_value) if cache_value else None
    if cache_path is None:
        root_value = str(options.get("_active_speaker_source_root") or "").strip()
        root = Path(root_value) if root_value else None
        cache_path = root / "active-speaker-index.json" if root is not None else None
    semantic_blocks = options.get("_active_speaker_semantic_blocks")
    progressive = bool(options.get("_active_speaker_progressive", True))
    if progressive and isinstance(semantic_blocks, list) and semantic_blocks:
        result = cinematic_active_speaker.analyze_progressive(
            source, source_info, scenes, events, speech_data, semantic_blocks=semantic_blocks,
            target_duration=float(options.get("duration") or 45.0),
            cache_path=cache_path if cache_path else None, cancel=cancel,
            conversation_probe=lambda index: _find_active_conversation(
                source, source_info, scenes, events, options, index, cancel=cancel,
                allow_near=bool(options.get("_active_speaker_allow_near_draft"))))
    else:
        result = cinematic_active_speaker.analyze(source, source_info, scenes, events, speech_data,
                                                  cache_path=cache_path if cache_path else None, cancel=cancel)
    options["_active_speaker_index"] = result
    return result


def _make_active_speaker_plan(source: Path, source_info: dict, scenes: list[dict], events: list[dict], options: dict,
                              music: dict | None, music_analysis: dict | None, reason: str, warnings: list[str],
                              semantic_notes: dict | None, cancel=None) -> dict:
    """Build a Director-selected semantic timeline from confirmed speaker intervals."""
    index = _ensure_active_speaker_index(source, source_info, scenes, events, options, cancel=cancel)
    eligible = [dict(row) for row in index.get("eligible_intervals") or []
                if row.get("status") == "ELIGIBLE"]
    index = dict(index)
    # The 0.50s value is a mechanical render diagnostic only.  It must not
    # remove short technical intervals before a complete dialogue unit is
    # assembled by the semantic solver.
    index["renderable_interval_minimum_seconds"] = ACTIVE_SPEAKER_MIN_RENDERABLE_INTERVAL
    requested = float(options["duration"])
    if not eligible:
        raise InsufficientSuitableFootage(
            "Active Speaker Montage is blocked: no source interval contains a confirmed speaking face with a safe fullscreen 9:16 crop.",
            diagnostics={"active_speaker_index": index, "active_speaker_capacity_seconds": 0.0})

    semantic_blocks = options.get("_active_speaker_semantic_blocks")
    if not isinstance(semantic_blocks, list) or not semantic_blocks:
        semantic_blocks = _semantic_blocks(semantic_notes, events, scenes)
    semantic_blocks = [dict(block) for block in semantic_blocks if isinstance(block, dict) and block.get("id")]
    sequence = _director_block_sequence(semantic_notes, semantic_blocks)
    local_conversation = bool(isinstance(semantic_notes, dict) and
                              semantic_notes.get("director_response_status") == "LOCAL_SOURCE_BOUND_CONVERSATION" and
                              semantic_notes.get("local_conversation_unit_ids"))
    if not sequence.get("block_ids") or sequence.get("status") not in {"PASS", "FALLBACK_LOCAL"}:
        raise InsufficientSuitableFootage(
            "Active Speaker Montage is blocked: the saved Director sequence is unavailable or invalid.",
            diagnostics={"active_speaker_index": index, "semantic_blocks": semantic_blocks,
                         "director_sequence": sequence})

    # A cached response is admissible only when it was produced for the
    # current Active Speaker semantic candidate set.  A legacy response may
    # have the same event IDs but never saw the vertical evidence and cannot
    # be rebound by assigning its roles to arbitrary intervals.
    if (isinstance(semantic_notes, dict) and semantic_notes.get("status") in {
            "available", "fallback_local"} and
            not semantic_notes.get("active_speaker_payload_fingerprint") and not local_conversation):
        raise InsufficientSuitableFootage(
            "Active Speaker Montage is blocked: the saved Director response predates the semantic vertical candidate payload.",
            diagnostics={"active_speaker_index": index, "semantic_blocks": semantic_blocks,
                         "director_sequence": sequence,
                         "director_response_status": semantic_notes.get("director_response_status"),
                         "required": "new_source_bound_active_speaker_director_response"})

    if local_conversation:
        selected_ids = [str(value) for value in semantic_notes["local_conversation_unit_ids"]]
        sequence_ids = [str(value) for row in sequence["rows"]
                        for value in row.get("required_dialogue_unit_ids") or []]
        if selected_ids != sequence_ids or len(set(selected_ids)) != len(selected_ids):
            raise InsufficientSuitableFootage("Local conversation sequence no longer matches its complete units.")
        solver_blocks, approved_by_id, block_variants = _active_conversation_variants(
            index, semantic_blocks, sequence, source_info)
        approved_intervals = list(approved_by_id.values())
        excluded = []
        search_budget = cinematic_stage6d.SearchBudget(limits=_semantic_search_limits(), cancel=cancel)
    else:
        block_by_event = _semantic_block_by_event(semantic_blocks)

        def block_for_active_interval(event_id, scene_id, start, end):
            """Bind an eligible interval to the block whose utterance it covers.

            A semantic block can aggregate adjacent events.  The global event map
            intentionally chooses one owner for generic editing, but that owner
            can be the preceding block when an Active Speaker interval belongs to
            a later, more specific utterance.  Active Speaker must use the
            source-time overlap as the final discriminator.
            """
            event_id = str(event_id or "")
            scene_id = str(scene_id or "")
            ranked = []
            for candidate in semantic_blocks:
                candidate_id = str(candidate.get("id") or "")
                source_event_ids = {str(value) for value in candidate.get("source_event_ids") or []}
                if event_id and (event_id in source_event_ids or
                                 event_id == str(candidate.get("source_event_id") or "")):
                    event_match = 0
                elif scene_id and scene_id in {str(value.get("source_id")) for value in
                                               candidate.get("source_intervals") or []}:
                    event_match = 1
                else:
                    continue
                overlap = 0.0
                for unit in candidate.get("dialogue_units") or []:
                    unit_interval = unit.get("source_interval") or {}
                    unit_start = float(unit_interval.get("start", unit.get("start", 0)) or 0)
                    unit_end = float(unit_interval.get("end", unit.get("end", unit_start)) or unit_start)
                    overlap = max(overlap, max(0.0, min(end, unit_end) - max(start, unit_start)))
                ranked.append((-overlap, event_match, float(candidate.get("source_start") or start), candidate_id,
                               candidate))
            if ranked:
                ranked.sort(key=lambda item: item[:4])
                return ranked[0][4]
            return block_by_event.get(event_id)

        approved_intervals, approved_by_id, excluded = [], {}, []
        for ordinal, row in enumerate(eligible, 1):
            try:
                start = float(row.get("source_start"))
                end = float(row.get("source_end"))
            except (TypeError, ValueError):
                excluded.append({**row, "reason": "invalid_source_bounds"})
                continue
            if end <= start + 0.001:
                excluded.append({**row, "reason": "empty_source_interval"})
                continue
            event_id = str(row.get("event_id") or "")
            block = block_for_active_interval(event_id, row.get("scene_id"), start, end)
            if not block:
                row_scene_id = str(row.get("scene_id") or "")
                block = next((candidate for candidate in semantic_blocks
                              if row_scene_id in {str(item.get("source_id")) for item in
                                                  candidate.get("source_intervals") or []}), None)
            if not block:
                excluded.append({**row, "reason": "no_source_backed_semantic_block"})
                continue
            trajectory = row.get("crop_trajectory") or {}
            crop_confirmed = trajectory.get("actual_safe_vertical") is True
            interval_id = f"active-speaker-{ordinal:05d}-{start:.3f}-{end:.3f}"
            approved = dict(row)
            approved.update({
                "id": interval_id, "source_id": interval_id, "parent_shot_id": str(row.get("scene_id") or interval_id),
                "start": round(start, 3), "end": round(end, 3),
                "source_in": round(start, 3), "source_out": round(end, 3),
                "semantic_block_id": str(block.get("id")),
                "_semantic_event_id": event_id, "anchor_class": "active_speaker",
                "semantic_dialogue_unit_ids": [str(unit.get("id")) for unit in block.get("dialogue_units") or []
                                                if unit.get("complete") and
                                                min(end, float((unit.get("source_interval") or {}).get("end", unit.get("end", 0)) or 0)) -
                                                max(start, float((unit.get("source_interval") or {}).get("start", unit.get("start", 0)) or 0)) > 0.001],
                "crop_evidence": {"status": "confirmed" if crop_confirmed else "blocked",
                                  "source": "active_speaker_index.crop_trajectory"},
                "identity_evidence": {"status": "confirmed",
                                      "source": "active_speaker_index.face_track"},
                "dialogue_boundary_evidence": {
                    "status": "confirmed", "source": "canonical_speech_index_and_dialogue_units"},
            })
            approved_intervals.append(approved)
            approved_by_id[interval_id] = approved

        if not approved_intervals:
            raise InsufficientSuitableFootage(
                "Active Speaker Montage is blocked: no confirmed interval belongs to a Director-selected semantic block.",
                diagnostics={"active_speaker_index": index, "semantic_blocks": semantic_blocks,
                             "director_sequence": sequence, "excluded_intervals": excluded})

        # The Director selects complete units, not necessarily every complete unit
        # inside an aggregated semantic block.  Keep the solver source-bound by
        # presenting only units covered by confirmed Active Speaker intervals.
        requested_units_by_block = {}
        for sequence_row in sequence.get("rows") or []:
            block_id = str(sequence_row.get("block_id") or "")
            requested_ids = sequence_row.get("required_dialogue_unit_ids")
            if block_id and isinstance(requested_ids, list) and requested_ids:
                requested_units_by_block.setdefault(block_id, set()).update(str(value) for value in requested_ids)
        selected_units_by_block = {}
        for row in approved_intervals:
            block_id = str(row.get("semantic_block_id") or "")
            covered = {str(value) for value in row.get("semantic_dialogue_unit_ids") or []}
            requested_ids = requested_units_by_block.get(block_id)
            selected_units_by_block.setdefault(block_id, set()).update(
                covered & requested_ids if requested_ids else covered)
        solver_blocks = []
        for block in semantic_blocks:
            block_id = str(block.get("id") or "")
            selected_unit_ids = selected_units_by_block.get(block_id)
            if not selected_unit_ids:
                solver_blocks.append(block)
                continue
            solver_block = dict(block)
            solver_block["dialogue_units"] = [dict(unit) for unit in block.get("dialogue_units") or []
                                               if str(unit.get("id")) in selected_unit_ids]
            solver_block["required_dialogue_unit_ids"] = [str(unit.get("id"))
                                                           for unit in solver_block["dialogue_units"]
                                                           if unit.get("complete")]
            solver_blocks.append(solver_block)

        search_budget = cinematic_stage6d.SearchBudget(limits=_semantic_search_limits(), cancel=cancel)
        block_variants = cinematic_stage6d.block_capacity_variants(
            solver_blocks, scenes, approved_intervals, fps=FPS, budget=search_budget,
            require_identity_evidence=False, require_crop_evidence=True,
            allow_visual_frame_trims=False)

    timeline = cinematic_stage6d.solve_semantic_timeline(
        block_variants, sequence, int(round(requested * FPS)), fps=FPS,
        beam_width=512, budget=search_budget)
    if timeline.get("status") != "PASS":
        diagnostics = {
            "active_speaker_index": index, "semantic_blocks": semantic_blocks,
            "director_sequence": sequence, "semantic_block_variants": block_variants,
            "semantic_timeline": timeline, "excluded_intervals": excluded,
            "requested_duration": requested,
            "method": "Director-selected semantic blocks -> complete dialogue units -> confirmed Active Speaker intervals",
        }
        raise InsufficientSuitableFootage(
            "Active Speaker semantic timeline is blocked: " +
            ", ".join(timeline.get("errors") or ["no exact source-backed semantic sequence"]),
            diagnostics=diagnostics)

    effective_rows = []
    actual_by_block = {str(value): [] for value in sequence.get("block_ids") or []}
    segments = []
    cursor_time = 0.0
    for interval in timeline.get("source_intervals") or []:
        interval_id = str(interval.get("source_id") or "")
        source_row = approved_by_id.get(interval_id)
        if not source_row:
            raise InsufficientSuitableFootage(
                "Active Speaker semantic timeline is blocked: solver returned an interval outside its approved index.",
                diagnostics={"semantic_timeline": timeline, "missing_source_id": interval_id})
        start = float(interval.get("source_in") or 0)
        end = float(interval.get("source_out") or 0)
        points = cinematic_active_speaker.crop_points_for_interval(source_row, start, end)
        if len(points) < 2 or not cinematic_contract.trajectory_crop_safe(
                points, int(source_info.get("width") or 0), int(source_info.get("height") or 0), 1080, 1920):
            raise InsufficientSuitableFootage(
                "Active Speaker semantic timeline is blocked: a selected interval lost its confirmed safe vertical crop.",
                diagnostics={"semantic_timeline": timeline, "source_id": interval_id})
        duration = round(max(0.0, end - start), 3)
        block_id = str(interval.get("semantic_block_id") or "")
        rank = list(sequence.get("block_ids") or []).index(block_id)
        sequence_row = next((row for row in sequence.get("rows") or []
                             if str(row.get("block_id")) == block_id), {})
        speaker_id = str(source_row.get("speaker_id") or "")
        center = points[len(points) // 2]
        anchor = {
            "anchor_class": "active_speaker", "speaker_id": speaker_id,
            "face_track_id": source_row.get("face_track_id"), "actual_safe_vertical": True,
            "identity_status": "ACTIVE_SPEAKER_ASSOCIATED",
            "crop_anchor_center": [round(float(center.get("center_x") or 0.5), 6),
                                   round(float(center.get("center_y") or 0.5), 6)],
            "trajectory": points, "active_speaker_evidence": source_row.get("active_speaker_evidence"),
            "source_bars": source_row.get("source_bars"),
        }
        segment = {
            "source_id": interval_id, "parent_shot_id": source_row.get("parent_shot_id") or interval_id,
            "event_id": str(source_row.get("event_id") or source_row.get("_semantic_event_id") or ""),
            "semantic_block_id": block_id, "director_sequence_rank": rank,
            "visual_role": str(sequence_row.get("visual_role") or cinematic_stage6d.normalize_visual_role(
                sequence_row.get("phase"), sequence_row.get("phase"))),
            "director_required": bool(sequence_row.get("required") or
                                      sequence_row.get("required_dialogue_unit_ids")),
            "capacity_fallback": False, "active_speaker_replacement": False,
            "source_in": round(start, 3), "source_out": round(end, 3),
            "approved_source_start": round(float(source_row.get("source_start") or start), 3),
            "approved_source_end": round(float(source_row.get("source_end") or end), 3),
            "timeline_in": round(cursor_time, 3), "timeline_out": round(cursor_time + duration, 3),
            "playback_speed": 1.0,
            "crop": {"mode": "speaker_vertical", "smart_reframe": True,
                     "reframe_limit": "confirmed active-speaker trajectory only",
                     "center_x": anchor["crop_anchor_center"][0], "center_y": anchor["crop_anchor_center"][1],
                     "zoom": 1.0, "anchor_class": "active_speaker", "identity_credited": True,
                     "speaker_id": speaker_id, "face_track_id": source_row.get("face_track_id"),
                     "crop_anchor": anchor, "active_speaker_evidence": source_row.get("active_speaker_evidence"),
                     "vertical_eligibility": source_row},
            "transition": {"type": "hard_cut", "duration": 0.0},
            "effects": {"color_grading": options["color_grading"], "intensity": options["effects_intensity"],
                        "dynamic_zoom": "off", "speed_ramp": "off"},
            "music_phase": str(sequence_row.get("phase") or "active_speaker"),
            "caption_window": {"start": round(cursor_time, 3), "end": round(cursor_time + duration, 3)},
            "selection_reason": "Director-selected complete semantic unit implemented by confirmed Active Speaker interval",
            "semantic_interval": dict(interval),
        }
        previous = segments[-1] if segments else None
        if (previous and previous.get("semantic_block_id") == block_id and
                previous.get("event_id") == segment.get("event_id") and
                previous.get("crop", {}).get("speaker_id") == speaker_id and
                previous.get("crop", {}).get("face_track_id") == source_row.get("face_track_id") and
                abs(start - float(previous.get("source_out") or 0)) <= 0.001 and not local_conversation):
            previous_points = list((previous.get("crop", {}).get("crop_anchor") or {}).get("trajectory") or [])
            combined_points = sorted(previous_points + points, key=lambda point: float(point.get("time") or 0))
            if cinematic_contract.trajectory_crop_safe(
                    combined_points, int(source_info.get("width") or 0), int(source_info.get("height") or 0), 1080, 1920):
                previous["source_out"] = round(end, 3)
                previous["approved_source_end"] = max(float(previous.get("approved_source_end") or end),
                                                       float(source_row.get("source_end") or end))
                previous["timeline_out"] = round(cursor_time + duration, 3)
                previous["caption_window"]["end"] = round(cursor_time + duration, 3)
                previous["crop"]["crop_anchor"]["trajectory"] = combined_points
                previous["semantic_interval"]["source_out"] = round(end, 3)
                previous["semantic_interval"].setdefault("merged_source_ids", []).append(interval_id)
                actual_by_block.setdefault(block_id, []).append(duration)
                cursor_time += duration
                continue
        segments.append(segment)
        actual_by_block.setdefault(block_id, []).append(duration)
        cursor_time += duration

    for row in sequence.get("rows") or []:
        block_id = str(row.get("block_id"))
        actual = round(sum(actual_by_block.get(block_id) or []), 3)
        effective_rows.append({**dict(row), "implementation_status": "IMPLEMENTED" if actual else "BLOCKED",
                               "actual_seconds": actual})

    total = round(cursor_time, 3)
    warnings.append(f"Active Speaker semantic timeline: planned {total:.3f}s of requested {requested:.3f}s.")
    diagnostics = {
        "timeline_version": TIMELINE_VERSION, "planning_mode": "active_speaker_semantic",
        "active_speaker_index_version": index.get("version"),
        "active_speaker_eligible_seconds": round(sum(float(row.get("available_duration") or 0) for row in eligible), 3),
        "semantic_director_required": True, "requested_duration": requested, "planned_duration": total,
        "director_blocks": effective_rows, "director_order_preserved": True,
        "excluded_intervals": excluded, "forbidden_fallbacks": [],
        "source_bound_capacity_repair": False, "technical_interval_minimum_not_used_for_selection": True,
    }
    director_applied = not local_conversation and bool(sequence.get("block_ids")) and (
        not isinstance(semantic_notes, dict) or
        bool(semantic_notes.get("active_speaker_payload_fingerprint") or
             semantic_notes.get("director_sequence") or sequence.get("status") == "PASS"))
    plan_semantic_blocks = solver_blocks
    plan = {
        "planner_version": PLANNER_VERSION, "semantic_version": SEMANTIC_VERSION, "source_name": source.name,
        "source_duration": round(float(source_info["duration"]), 3), "track_id": (music or {}).get("track_id", ""),
        "track_title": (music or {}).get("title", "Original Audio" if options["music_source"] == "original_audio" else ""),
        "music_source": options["music_source"], "music_offset": round(float(options["music_start_offset"]), 3),
        "music_duration": round(float((music_analysis or {}).get("duration") or 0), 3),
        "music_segment": {"start": round(float(options["music_start_offset"]), 3),
                          "end": round(float(options["music_start_offset"]) + total, 3)} if music else None,
        "atmosphere": options["atmosphere"], "intensity": options["effects_intensity"],
        "requested_duration": requested, "total_duration": total, "transition_overlap": 0.0,
        "selection_reason": reason, "timeline_version": TIMELINE_VERSION,
        "timeline_diagnostics": diagnostics, "edit_mode": "cinematic_story",
        "pacing_profile": PACING_PROFILES["cinematic_story"], "semantic_concept": (
            semantic_notes or {}).get("concept", "") if isinstance(semantic_notes, dict) else "",
        "semantic_blocks": plan_semantic_blocks,
        "semantic_dialogue_units": [dict(unit) for block in plan_semantic_blocks
                                    for unit in (block.get("dialogue_units") or [])],
        "director_sequence": {**dict(sequence), "rows": effective_rows,
                              "source": "local_source_bound_conversation" if local_conversation else
                              "validated_active_speaker_semantic_director"},
        "director_sequence_original": {**dict(sequence), "rows": [dict(row) for row in sequence.get("rows") or []]},
        "director_capacity_diagnostics": diagnostics,
        "semantic_block_variants": block_variants, "semantic_timeline": timeline,
        "director_sequence_active_speaker_required": True,
        "active_speaker_vertical_required": True, "strict_vertical_required": True,
        "allow_short_active_draft": False, "active_speaker_index": index,
        "active_speaker_diagnostics": diagnostics, "semantic_director_required": True,
        "target_identity_status": "not_applicable",
        "semantic_status": "local_conversation" if local_conversation else "ai_semantic",
        "warnings": warnings, "segments": segments, "beat_sync": False,
        "sync_mode": "off", "rhythm_confidence": 0.0,
        "ai_scene_selector": bool(options.get("ai_scene_selector")),
        "ai_recommendations_applied": director_applied,
        "semantic_planning_mode": "active_speaker_semantic",
        "capacity_audit": {
            "status": "PASS", "requested_seconds": requested,
            "confirmed_active_speaker_seconds": round(sum(float(row.get("available_duration") or 0)
                                                         for row in eligible), 3),
            "planned_seconds": total, "excluded_intervals": len(excluded),
            "method": "Director-selected semantic blocks and complete dialogue units; no global eligible fallback",
        },
    }
    plan["active_speaker_index_reference"] = {
        "version": index.get("version"), "model": index.get("model_provenance"),
        "eligible_seconds": index.get("eligible_seconds"), "diarization_status": index.get("diarization_status"),
    }
    return plan



def _semantic_output_budget(shots: list[dict], duration: float, story_playback_speed: float,
                            maximum_duration: float) -> dict:
    """Reconcile exact source spans with the solver's conservative frame floor.

    The semantic solver deliberately floors each accelerated variant so it
    never overstates available output capacity.  When the selected variants
    are expanded into render segments, their immutable source intervals still
    need their exact dialogue tail.  Optional visual gaps may absorb that
    rounding difference; if no gap remains, adaptive duration follows the
    complete source-bound dialogue; the separate frame report is ceil
    quantized so the encoded video cannot clip the final source frame.  No
    new source material is admitted and fixed-duration plans remain
    fail-closed.
    """
    raw_output = []
    visual_gap_indexes = []
    for index, shot in enumerate(shots):
        source_span = max(0.0, float(shot.get("end") or 0) - float(shot.get("start") or 0))
        output_seconds = source_span / max(0.01, float(story_playback_speed or 1.0))
        interval = shot.get("_semantic_interval") or {}
        unit_ids = [str(value) for value in interval.get("required_dialogue_unit_ids") or []]
        raw_output.append(output_seconds)
        if not unit_ids:
            visual_gap_indexes.append(index)
    raw_total_before_gap_reduction = math.fsum(raw_output)
    excess = max(0.0, raw_total_before_gap_reduction - float(duration))
    reduced_visual_gap_seconds = 0.0
    for index in visual_gap_indexes:
        if excess <= 1e-9:
            break
        reduction = min(raw_output[index], excess)
        raw_output[index] -= reduction
        reduced_visual_gap_seconds += reduction
        excess -= reduction
    source_bound_total = math.fsum(raw_output)
    reconciled_duration = float(duration)
    solver_frames = int(round(float(duration) * FPS))
    source_bound_frames = int(math.ceil(max(0.0, source_bound_total) * FPS - 1e-9))
    status = "UNCHANGED"
    if excess > 1e-4:
        natural_duration = source_bound_frames / float(FPS)
        if natural_duration <= float(maximum_duration) + DURATION_TOLERANCE:
            # Keep the exact source-bound duration in the plan.  The render
            # frame report is ceil-quantized separately; forcing the plan
            # duration to that frame boundary would borrow a few milliseconds
            # from an approved source interval and look like padding.
            reconciled_duration = round(source_bound_total, 6)
            status = "EXTENDED_FOR_COMPLETE_DIALOGUE_FRAME_RECONCILIATION"
        else:
            status = "BLOCKED_SOURCE_BOUND_DIALOGUE_EXCEEDS_MAXIMUM"
    return {
        "status": status,
        "duration": reconciled_duration,
        "raw_output": raw_output,
        "excess_seconds": round(excess, 6),
        "solver_frames": solver_frames,
        "source_bound_frames": source_bound_frames,
        "source_bound_total_seconds": round(source_bound_total, 6),
        "visual_gap_reduction_seconds": round(reduced_visual_gap_seconds, 6),
        "method": "exact_source_spans_with_safe_visual_gap_reduction_and_full_frame_ceiling",
    }


def _make_semantic_plan(source: Path, source_info: dict, scenes: list[dict], events: list[dict], options: dict,
                        music: dict | None, music_analysis: dict | None, reason: str, warnings: list[str],
                        semantic_notes: dict | None, _planning_diagnostics: dict | None = None,
                        cancel=None, progress=None, search_limits=None, job: dict | None = None) -> dict:
    adaptive_story = _is_adaptive_story(options)
    minimum_duration, maximum_duration = _story_duration_bounds(options)
    requested_duration = float(options["duration"] or minimum_duration)
    if _is_active_speaker_vertical_story(options):
        return _make_active_speaker_plan(source, source_info, scenes, events, options, music, music_analysis,
                                         reason, warnings, semantic_notes, cancel=cancel)
    search_budget = cinematic_stage6d.SearchBudget(
        limits=search_limits or _semantic_search_limits(), cancel=cancel, progress=progress)
    if not adaptive_story and float(source_info["duration"]) + 2 / 30 < requested_duration:
        raise InsufficientSuitableFootage(
            f"Insufficient suitable footage for a {int(requested_duration)} second edit: the source is only "
            f"{float(source_info['duration']):.1f} seconds long. Choose a shorter edit or change the edit focus."
        )
    duration = requested_duration if not adaptive_story else minimum_duration
    target_character = str(options.get("target_character") or options.get("edit_focus_text") or "").strip()
    semantic_blocks = (list(options.get("_cinematic_story_semantic_blocks") or [])
                       if options.get("edit_mode") == "cinematic_story" and
                       isinstance(options.get("_cinematic_story_semantic_blocks"), list)
                       else _semantic_blocks(semantic_notes, events, scenes))
    def check_absolute_memory():
        limit = int(getattr(search_budget, "absolute_memory_limit_bytes", 0) or 0)
        current = cinematic_stage6d._private_memory_bytes()
        if limit and current is not None and current > limit:
            search_budget._limit("absolute_memory_bytes")
            raise cinematic_stage6d.SearchCancelled()

    check_absolute_memory()
    has_source_bound_ai_notes = (isinstance(semantic_notes, dict) and
                                 semantic_notes.get("status") == "available" and
                                 semantic_notes.get("plan_source") != "LOCAL_PLAN" and
                                 bool(semantic_notes.get("recommendations") or
                                      semantic_notes.get("director_sequence") or
                                      semantic_notes.get("sequence")))
    product_story = options.get("product_profile") == STORY_PRODUCT_PROFILE
    local_story = (options.get("edit_mode") == "cinematic_story" and
                   not _is_active_speaker_vertical_story(options) and
                   (product_story or bool(options.get("_cinematic_story_local_selection")) or
                    (str(options.get("ai_mode") or "disabled").lower() == "disabled" and
                    not options.get("semantic_director_only") and
                    not has_source_bound_ai_notes)))
    story_playback_speed = (light_uniquization.choose_story_speed(
        semantic_blocks, batch_index=int(options.get("batch_index") or 0))
                            if product_story and local_story else 1.0)
    if adaptive_story and float(source_info["duration"]) + (2 / FPS) < minimum_duration * story_playback_speed:
        raise InsufficientSuitableFootage(
            f"Insufficient suitable footage for an adaptive {int(minimum_duration)}-{int(maximum_duration)} second edit: "
            f"the source is only {float(source_info['duration']):.1f} seconds long after the planned "
            f"{story_playback_speed:.2f}x dialogue-preserving speed."
        )
    story_source_target_duration = duration * story_playback_speed
    if local_story:
        _story_reconcile_unit_word_bounds(
            semantic_blocks, options.get("_cinematic_story_canonical_words"))
    local_visual_story = False
    conversation_report = dict(options.get("_story_conversation_report") or {})
    ai_ranking_applied = False
    conversation_candidates = []
    story_semantic_source_blocks = semantic_blocks
    if local_story:
        candidate_pool = _story_conversation_arc_candidates(
            events, semantic_blocks,
            None if adaptive_story else story_source_target_duration,
            # Build the source-wide pool before diversity admission.  The
            # final Top-N cap belongs after canonical interval deduplication.
            limit=None,
            excluded_intervals=options.get("batch_excluded_source_intervals") or [],
            min_duration=(minimum_duration * story_playback_speed if adaptive_story else None),
            max_duration=(maximum_duration * story_playback_speed if adaptive_story else None))
        # A local Story solver must retain every selected complete dialogue
        # unit.  Prefer candidate windows whose canonical speech already fits
        # inside the requested duration; an overlong window cannot become
        # valid by trimming a spoken unit and otherwise starves the exact
        # frame search of later source-bound stories.
        fitting_pool = ([candidate for candidate in candidate_pool
                         if float(candidate[1].get("speech_seconds") or 0) <= story_source_target_duration + (1.0 / FPS) and
                         float(candidate[1].get("source_span_seconds") or 0) >= story_source_target_duration - (1.0 / FPS)]
                        if not adaptive_story else
                        [candidate for candidate in candidate_pool
                         if minimum_duration * story_playback_speed - (1.0 / FPS) <=
                         float(candidate[1].get("source_span_seconds") or 0) <=
                         maximum_duration * story_playback_speed + (1.0 / FPS)])
        if len(fitting_pool) >= max(1, int(options.get("batch_total") or 1)):
            candidate_pool = fitting_pool
        catalog_candidates = _select_diverse_story_arcs(
            candidate_pool, limit=max(15, int(options.get("batch_total") or 1)))
        conversation_candidates = list(catalog_candidates)
        batch_index = max(0, int(options.get("batch_index") or 0))
        candidate_ordinal = story_ranking.batch_ordinal(options) if adaptive_story else batch_index
        if candidate_ordinal and len(conversation_candidates) > candidate_ordinal:
            # Keep the selected story first so the existing bounded solver
            # fallback can still try the remaining diverse candidates if its
            # exact frame target is not reachable.
            conversation_candidates = (
                conversation_candidates[candidate_ordinal:candidate_ordinal + 1] +
                conversation_candidates[:candidate_ordinal] +
                conversation_candidates[candidate_ordinal + 1:])
        if job and job.get("dir"):
            _json_write(_job_file(job, "story-candidate-catalog.json"), {
                "version": "cinematic-story-candidate-catalog-1",
                "status": "MEASURED",
                "scope": "top_ranked_bounded_source_conversations_before_solver",
                "source_duration_seconds": round(float(source_info.get("duration") or 0), 3),
                "requested_duration_seconds": duration,
                "ranked_candidate_count": len(candidate_pool),
                "fitting_candidate_count": len(fitting_pool),
                "distinct_candidate_count": len(catalog_candidates),
                "selected_candidate_count": len(catalog_candidates),
                "batch_index": batch_index,
                "batch_total": int(options.get("batch_total") or 1),
                "excluded_source_intervals": options.get("batch_excluded_source_intervals") or [],
                "selected": [
                    {key: report.get(key) for key in (
                        "event_ids", "source_start", "source_end", "story_start", "story_end",
                        "technical_event_reserve", "required_dialogue_unit_intervals",
                        "selected_source_intervals", "speech_seconds", "source_span_seconds",
                        "planned_natural_duration_seconds", "complete_unit_count", "content_score",
                        "content_contribution", "audience_score", "audience_score_origin",
                        "audience_contribution", "rank_score", "hook", "setup_payoff", "category",
                        "content_summary", "missing_context", "evidence_limitations", "method")}
                    for _events, report in catalog_candidates
                ],
            })
        saved_block_ids = [str(value) for value in (options.get("_saved_story_block_ids") or []) if value]
        if saved_block_ids:
            owner_by_event = _semantic_block_by_event(semantic_blocks)
            block_by_id = {str(block.get("id") or ""): block for block in semantic_blocks
                           if isinstance(block, dict) and block.get("id")}
            event_by_id = {str(event.get("id") or ""): event for event in events
                           if isinstance(event, dict) and event.get("id")}
            saved_arc = []
            saved_ranges = [(float(row.get("start") or 0), float(row.get("end") or 0))
                            for row in (options.get("_saved_story_source_ranges") or [])
                            if isinstance(row, dict) and float(row.get("end") or 0) > float(row.get("start") or 0)]
            recovery_extension = options.get("_story_recovery_extension_range") or {}
            extension_start = float(recovery_extension.get("start") or 0) if isinstance(recovery_extension, dict) else 0.0
            extension_end = float(recovery_extension.get("end") or 0) if isinstance(recovery_extension, dict) else 0.0
            for block_id in saved_block_ids:
                block = block_by_id.get(block_id) or {}
                if not block:
                    continue
                matched_units = [unit for unit in block.get("dialogue_units") or []
                                 if unit.get("complete") and (
                                     not saved_ranges or any(
                                         float(unit.get("end") or 0) > left and
                                         float(unit.get("start") or 0) < right
                                         for left, right in saved_ranges) or
                                     (extension_end > extension_start and
                                      float(unit.get("end") or 0) > extension_start and
                                      float(unit.get("start") or 0) < extension_end))]
                if not matched_units:
                    continue
                event_ids = [str(block.get("source_event_id") or "")] + [
                    str(value) for value in block.get("source_event_ids") or []]
                event = next((event_by_id[event_id] for event_id in event_ids if event_id in event_by_id), None)
                if event is not None:
                    marked = dict(event)
                    marked["_story_block_id"] = str(block.get("id") or block_id)
                    marked["_story_unit_ids"] = [str(unit.get("id")) for unit in matched_units]
                    marked["_story_units"] = [dict(unit) for unit in matched_units]
                    saved_arc.append(marked)
            if not saved_arc and saved_ranges:
                # Atomic ids from an older plan may not survive local ASR
                # unit renumbering. Rebind the saved source ranges by time.
                for block in semantic_blocks:
                    matched_units = [unit for unit in block.get("dialogue_units") or []
                                     if unit.get("complete") and any(
                                         float(unit.get("end") or 0) > left and
                                         float(unit.get("start") or 0) < right
                                         for left, right in saved_ranges)]
                    if not matched_units:
                        continue
                    event_ids = [str(block.get("source_event_id") or "")] + [
                        str(value) for value in block.get("source_event_ids") or []]
                    event = next((event_by_id[event_id] for event_id in event_ids if event_id in event_by_id), None)
                    if event is None:
                        continue
                    marked = dict(event)
                    marked["_story_block_id"] = str(block.get("id") or "")
                    marked["_story_unit_ids"] = [str(unit.get("id")) for unit in matched_units]
                    marked["_story_units"] = [dict(unit) for unit in matched_units]
                    saved_arc.append(marked)
            saved_arc.sort(key=lambda event: (float(event.get("start") or 0), str(event.get("id") or "")))
            saved_arc_fits = (_story_saved_arc_fits_range(
                saved_arc, minimum_duration * story_playback_speed, maximum_duration * story_playback_speed)
                              if adaptive_story else
                              _story_saved_arc_fits_target(saved_arc, story_source_target_duration))
            if len(saved_arc) >= 3 and saved_arc_fits:
                saved_units = [unit for event in saved_arc for unit in (event.get("_story_units") or [])
                               if unit.get("complete")]
                saved_bounds = [_story_unit_bounds(unit) for unit in saved_units]
                saved_bounds = [(left, right) for left, right in saved_bounds if right > left + 0.001]
                conversation_candidates.insert(0, (saved_arc, {
                    "status": "PASS", "event_ids": [str(event.get("id")) for event in saved_arc],
                    "source_start": round(float(saved_arc[0].get("start") or 0), 3),
                    "source_end": round(float(saved_arc[-1].get("end") or 0), 3),
                    "complete_unit_count": sum(
                        1 for event in saved_arc
                        for unit in (owner_by_event.get(str(event.get("id"))) or {}).get("dialogue_units") or []
                        if unit.get("complete")),
                    "source_span_seconds": round(max(right for _left, right in saved_bounds) -
                                                  min(left for left, _right in saved_bounds), 3) if saved_bounds else 0.0,
                    "speech_seconds": round(sum(right - left for left, right in saved_bounds), 3),
                    "method": "saved_source_bound_story_sequence_revalidated_with_current_dialogue"}))
        if product_story and _final_director_response_is_valid(semantic_notes, allow_cached=True):
            # Validated AI may rank entire source-bound conversations, but
            # never splice its disjoint recommendations into the timeline.
            ranked_event_ids = {
                str(row.get("event_id")) for row in semantic_notes.get("recommendations") or []
                if isinstance(row, dict) and row.get("event_id")
            }
            ranked_event_ids.update(str(value) for value in semantic_notes.get("director_candidate_event_ids") or []
                                    if value)
            validation = _event_recommendation_validation(
                semantic_notes, events, allowed_event_ids=sorted(ranked_event_ids),
                allow_legacy_source_id=False)
            if validation.get("status") == "PASS":
                scores = validation["recommendations"]
                director_event_ids = {str(value) for value in semantic_notes.get("director_candidate_event_ids") or []
                                      if value}
                if adaptive_story:
                    # Rank the fitting pool first: local diversity filtering
                    # must not discard a better AI-supported overlapping variant.
                    saved = [item for item in conversation_candidates
                             if item[1].get("method") == "saved_source_bound_story_sequence_revalidated_with_current_dialogue"]
                    ranked_pool = story_ranking.rank_arcs(
                        candidate_pool, scores, director_event_ids=director_event_ids)
                    # Re-apply canonical diversity across the saved sequence
                    # and the ranked pool so a recovered plan cannot be
                    # duplicated by an equivalent freshly ranked window.
                    conversation_candidates = _select_diverse_story_arcs(
                        saved + ranked_pool, limit=max(15, int(options.get("batch_total") or 1)))
                    if job and job.get("dir"):
                        _json_write(_job_file(job, "story-ranking.json"), {
                            "version": story_ranking.VERSION,
                            "origin": "validated_event_score_aggregation",
                            "pool_count": len(ranked_pool),
                            "selected": [report for _arc, report in conversation_candidates],
                        })
                    ai_ranking_applied = bool(conversation_candidates and any(
                        item[1].get("ai_scored_event_count") or item[1].get("ai_director_scope_exact_match")
                        for item in conversation_candidates))
                else:
                    for _arc, report in conversation_candidates:
                        ids = report.get("event_ids") or []
                        report["ai_conversation_score"] = round(sum(float(scores.get(value, {}).get("score", 0))
                                                                  for value in ids) / max(1, len(ids)), 4)
                        report["ai_director_sequence_match_count"] = len(
                            director_event_ids.intersection(str(value) for value in ids))
                    # Validated AI scores remain the primary editorial ranking;
                    # a feasible arc intersecting the validated Director sequence
                    # is preferred before the score tie-breakers. Local audience
                    # evidence never replaces source-bound duration or dialogue
                    # constraints.
                    conversation_candidates.sort(key=lambda item: (
                        -int(item[1].get("ai_director_sequence_match_count") or 0),
                        -float(item[1].get("ai_conversation_score") or 0),
                        -float((item[1].get("audience_discovery") or {}).get("score") or 0),
                        -float(item[1].get("content_score") or 0),
                        float(item[1].get("source_start") or 0),
                    ))
                    ai_ranking_applied = bool(conversation_candidates and
                                             any((float(item[1].get("ai_conversation_score") or 0) > 0 or
                                                  int(item[1].get("ai_director_sequence_match_count") or 0) > 0)
                                                 for item in conversation_candidates))
        if product_story and not conversation_candidates:
            raise InsufficientSuitableFootage("Cinematic Story requires a complete Russian dialogue context.",
                                              diagnostics={"reason": "no_complete_dialogue_conversation"})
        if not conversation_candidates:
            arc, conversation_report = [], {"status": "NOT_FOUND", "reason": "no compact complete dialogue window"}
            # A source with no objective speech is still eligible for a
            # source-bound visual Story.  Do not fabricate dialogue or fail
            # merely because the output audio policy requested Music Only.
            local_story = False
            local_visual_story = True
            planning_notes = dict(semantic_notes) if isinstance(semantic_notes, dict) else {}
            planning_notes.update({"status": "local_visual", "concept":
                                   "Connected visual sequence selected locally; source speech was not available.",
                                   "conversation_search": conversation_report})
            semantic_notes = planning_notes
            director_sequence = _director_block_sequence(semantic_notes, semantic_blocks)
            semantic_status = "local_visual"
            options["_story_conversation_report"] = conversation_report
        else:
            arc, conversation_report = conversation_candidates[0]
            if adaptive_story:
                natural_source_span = float(conversation_report.get("source_span_seconds") or 0)
                if natural_source_span <= 0:
                    raise InsufficientSuitableFootage(
                        "Adaptive Cinematic Story selected a conversation without a measurable source span.",
                        diagnostics={"conversation_search": conversation_report})
                preferred_frames = int(round((natural_source_span / story_playback_speed) * FPS))
                preferred_frames = max(STORY_MIN_FRAMES, min(STORY_MAX_FRAMES, preferred_frames))
                duration = preferred_frames / float(FPS)
                story_source_target_duration = duration * story_playback_speed
                conversation_report["duration_selection_reason"] = (
                    "Natural complete-dialogue source span mapped through Light Uniquization speed; "
                    "no fixed midpoint target or padding was applied.")
                conversation_report["planned_output_frames_before_solver"] = preferred_frames
                conversation_report["planned_output_duration_seconds"] = round(duration, 3)
            source_bound_blocks = _story_solver_blocks(semantic_blocks, events, scenes, arc)
            if not source_bound_blocks:
                raise InsufficientSuitableFootage(
                    "Cinematic Story local conversation search found no source-bound scene partitions.",
                    diagnostics={"conversation_search": conversation_report})
            semantic_blocks = _story_atomic_dialogue_blocks(source_bound_blocks, scenes)
            semantic_blocks.extend(_story_safe_gap_blocks(
                source, source_info, scenes, semantic_blocks, story_semantic_source_blocks, options))
            if not semantic_blocks:
                raise InsufficientSuitableFootage(
                    "Cinematic Story local conversation search found no complete source-bound dialogue units.",
                    diagnostics={"conversation_search": conversation_report})
            local_sequence = _story_local_sequence(semantic_blocks, duration)
            planning_notes = dict(semantic_notes) if isinstance(semantic_notes, dict) else {}
            planning_notes.update({"status": "local_conversation", "semantic_blocks": semantic_blocks,
                                   "director_sequence": local_sequence,
                                   "concept": "Contiguous complete conversation selected locally from canonical speech."})
            semantic_notes = planning_notes
            director_sequence = _director_block_sequence(semantic_notes, semantic_blocks)
            semantic_status = "local_conversation"
            options["_story_conversation_report"] = conversation_report
    else:
        director_sequence = _director_block_sequence(semantic_notes, semantic_blocks)
    block_by_event = {str(block.get("source_event_id")): block for block in semantic_blocks}
    for block in semantic_blocks:
        if len(block.get("source_event_ids") or []) > 1:
            for event_id in block.get("source_event_ids") or []:
                block_by_event[str(event_id)] = block
    for event in events:
        block = block_by_event.get(str(event.get("id")))
        if block:
            event["semantic_block_id"] = block.get("id")
    target_identity_required = _target_identity_required(options, semantic_notes, target_character)
    if target_identity_required:
        approved_director_shots = (_narrative_target_shot_ids(semantic_notes, scenes)
                                   if _is_narrative_character_edit(options)
                                   else _validated_director_shot_ids(semantic_notes, scenes))
        target_reference = (semantic_notes or {}).get("target_subject_reference") if isinstance(semantic_notes, dict) else None
        if not isinstance(target_reference, dict):
            target_reference = cinematic_stage6c.build_target_subject_reference(
                events, approved_director_shots, (semantic_notes or {}).get("target_subject_id", "") if isinstance(semantic_notes, dict) else "",
                (semantic_notes or {}).get("target_character", target_character) if isinstance(semantic_notes, dict) else target_character)
    else:
        # Ordinary story planning is source-bound by event/shot IDs and does
        # not require detector-heavy identity matching.  Keeping this branch
        # free of subject tracks prevents a cached analysis from exhausting
        # the worker before the timeline can be built.
        approved_director_shots = []
        target_reference = None
    target_confirmed_shots = 0
    target_ids = set(_narrative_target_shot_ids(semantic_notes, scenes)) if _is_narrative_character_edit(options) else set()
    if isinstance(target_reference, dict):
        for event_index, event in enumerate(events):
            if event_index % 16 == 0:
                check_absolute_memory()
            confirmed = 0
            for shot_id in event.get("shot_ids") or []:
                shot = next((row for row in scenes if str(row.get("id")) == str(shot_id)), None)
                if not shot:
                    continue
                evidence = cinematic_stage6c.target_shot_evidence(shot, event.get("id"), target_reference)
                shot["target_subject_evidence"] = evidence
                if evidence.get("status") == "confirmed":
                    confirmed += 1
            event["target_subject_shot_count"] = confirmed
            target_confirmed_shots += confirmed
    cached_vertical = options.get("_cached_strict_vertical_plan")
    if isinstance(cached_vertical, dict) and cached_vertical.get("source_reference_verified"):
        # Reuse exact source intervals already accepted by Stage 6C.5 only for
        # the same immutable source. This is provenance reuse, not a new
        # identity decision or a crop fallback.
        cached_ids = {str(segment.get("source_id")) for segment in cached_vertical.get("segments") or []
                      if segment.get("source_id")}
        for scene in scenes:
            if str(scene.get("id")) in cached_ids:
                current = scene.get("target_subject_evidence") or {}
                if current.get("status") != "confirmed":
                    scene["target_subject_evidence"] = {
                        "status": "confirmed", "reason": "Reused exact Stage 6C.5 source-backed vertical/identity evidence",
                        "source": "stage6c5-quality-gate", "prior_source_id": str(scene.get("id"))}
        cached_target_count = len(cached_ids & target_ids) if _is_narrative_character_edit(options) else len(cached_ids)
        target_confirmed_shots = max(target_confirmed_shots, cached_target_count)
    target_identity_available = bool(isinstance(target_reference, dict) and target_confirmed_shots >= 3)
    strict_character_request = _is_character_edit(options) and (
        options.get("ai_scene_selector") or (isinstance(semantic_notes, dict) and
                                               (semantic_notes.get("target_subject_reference") or semantic_notes.get("global_discovery"))))
    local_character_identity = bool(
        isinstance(semantic_notes, dict)
        and semantic_notes.get("plan_source") == "LOCAL_PLAN"
        and _local_character_identity_proof(options, semantic_notes)
    )
    if (strict_character_request and
            (not isinstance(semantic_notes, dict) or semantic_notes.get("status") != "available" or
             (semantic_notes.get("target_character_present") is not True and not local_character_identity) or
             not target_identity_available)):
        raise InsufficientSuitableFootage(
            f"The requested character could not be confirmed by the bounded visual director: {target_character or 'target character'}. "
            "Every selected shot needs a cross-event visual reference and a concrete temporal subject track; generic face detections are not accepted."
        )
    check_absolute_memory()
    if local_story:
        concept = "Contiguous complete conversation selected locally from canonical speech."
    else:
        arc, concept, semantic_status = _select_event_arc(events, semantic_notes, duration, options,
                                                          semantic_blocks=semantic_blocks)
        if local_visual_story:
            semantic_status = "local_visual"
            concept = "Connected visual sequence selected locally; source speech was not available."
    check_absolute_memory()
    # Promote every source event touched by a required utterance into the
    # owning Director block. Event grouping may split one sentence between
    # adjacent events; the continuation must follow its owner, not become an
    # unrelated chronological filler scene.
    event_by_id = {str(event.get("id")): event for event in events}
    shot_event_ids = {str(shot_id): str(event.get("id")) for event in events
                      for shot_id in (event.get("shot_ids") or [])}
    arc_ids = {str(event.get("id")) for event in arc}
    for event in list(arc):
        block = block_by_event.get(str(event.get("id")))
        if not block:
            continue
        for unit in block.get("dialogue_units") or []:
            if not unit.get("complete"):
                continue
            for shot_id in unit.get("source_shot_ids") or []:
                continuation_id = shot_event_ids.get(str(shot_id))
                continuation = event_by_id.get(continuation_id)
                if continuation and continuation_id not in arc_ids:
                    arc.append(continuation)
                    arc_ids.add(continuation_id)
    if director_sequence.get("block_ids"):
        rank_by_event = {}
        for rank, block_id in enumerate(director_sequence.get("block_ids") or []):
            block = next((row for row in semantic_blocks if str(row.get("id")) == str(block_id)), None)
            for event_id in (block or {}).get("source_event_ids") or [(block or {}).get("source_event_id")]:
                if event_id:
                    rank_by_event[str(event_id)] = rank
        arc.sort(key=lambda event: (rank_by_event.get(str(event.get("id")), 999999),
                                    float(event.get("start") or 0)))
    semantic_mode = False
    semantic_timeline = None
    director_pool_expanded = False
    director_sequence_original = {**director_sequence,
                                  "rows": [dict(row) for row in director_sequence.get("rows") or []],
                                  "block_ids": [str(value) for value in director_sequence.get("block_ids") or []]}
    director_capacity_diagnostics = None
    strict_vertical_preflight = None
    semantic_block_variants = []
    shots = []

    def prepare_local_story_variants(current_blocks: list[dict], current_candidates: list[dict]) -> list[dict]:
        pacing_context = narrative_pacing.build_context(
            current_blocks, options, audience_discovery.assess_dialogue, story_playback_speed
        ) if adaptive_story else {}
        variants = cinematic_stage6d.block_capacity_variants(
            current_blocks, scenes, current_candidates, fps=FPS, budget=search_budget,
            require_identity_evidence=False, require_crop_evidence=False,
            allow_visual_frame_trims=True,
            visual_trim_steps=None,
            allow_dialogue_terminal_frame_trims=True)
        for block_variants in variants:
            block = next((row for row in current_blocks
                          if str(row.get("id")) == str(block_variants.get("block_id"))), {})
            variants_before = len(block_variants.get("variants") or [])
            block_variants["variants"] = [variant for variant in block_variants.get("variants") or []
                                           if _story_variant_preserves_complete_units(variant, block)]
            block_variants["variants_after_pruning"] = len(block_variants["variants"])
            block_variants["local_complete_unit_filter"] = {
                "status": "PASS", "removed_variant_count": variants_before - len(block_variants["variants"]),
                "tolerance_seconds": 0.0001,
            }
            for variant in block_variants.get("variants") or []:
                # Prefer exact states retaining more complete canonical units
                # when multiple source-bound variants have the same frame
                # count.  This changes ranking only for local Story; the
                # existing solver and strict modes remain untouched.
                visual_quality = float((variant.get("story_visual_quality") or {}).get("score") or 0.0)
                variant["semantic_score"] = round(
                    len(variant.get("required_dialogue_unit_ids") or []) * 4.0 +
                    float(variant.get("duration") or 0) / max(1.0, duration) +
                    min(3.0, visual_quality) * 1.15, 6)
                preference = narrative_pacing.preference(
                    variant, block, pacing_context, cinematic_stage6d._speech_free_interval_proven)
                if preference is not None:
                    # Optional measured pauses only. The existing required-unit,
                    # frame, capacity and source-interval checks remain authoritative.
                    preference["previous_semantic_score"] = variant["semantic_score"]
                    variant["semantic_score"] = preference["score"]
                    variant["narrative_pacing"] = preference
        return variants

    def solve_story_timeline(variants: list[dict], sequence: dict) -> dict:
        nonlocal duration, story_source_target_duration
        preferred_frames = int(round(duration * FPS))
        timeline = cinematic_stage6d.solve_semantic_timeline(
            variants, sequence, preferred_frames, fps=FPS,
            beam_width=512, budget=search_budget,
            duration_scale=(1.0 / story_playback_speed if story_playback_speed > 1.0 else 1.0),
            preferred_target_frames=preferred_frames,
            min_target_frames=STORY_MIN_FRAMES if adaptive_story else None,
            max_target_frames=STORY_MAX_FRAMES if adaptive_story else None)
        if adaptive_story and timeline.get("status") == "PASS":
            duration = float(timeline.get("total_frames") or preferred_frames) / float(FPS)
            story_source_target_duration = duration * story_playback_speed
        timeline["automatic_playback_speed"] = round(story_playback_speed, 2)
        timeline["source_target_duration"] = round(story_source_target_duration, 3)
        if adaptive_story:
            timeline["duration_selection_reason"] = (options.get("_story_conversation_report") or {}).get(
                "duration_selection_reason", "Natural source-bound complete dialogue span.")
        return timeline

    strict_semantic_request = (_is_character_edit(options) and options.get("semantic_director_v3") and
                               target_identity_available and isinstance(target_reference, dict))
    if director_sequence.get("block_ids") and not strict_semantic_request:
        # Ordinary Cinematic Story now uses the same Director-first solver
        # contract as strict Character Edit.  The candidates remain local and
        # source-bound; only ranked Director recommendations may be admitted
        # as explicitly labelled capacity extensions.
        if local_story:
            solver_candidates = _story_solver_candidates(semantic_blocks, scenes)
            effective_sequence = director_sequence
            director_capacity_diagnostics = {
                "source": "local_conversation",
                "candidate_count": len(solver_candidates),
                "candidate_source_duration": round(sum(float(row.get("duration") or 0) for row in solver_candidates), 3),
                "extension_rows": [], "fallback_reason": "not_applicable",
            }
        else:
            solver_candidates, effective_sequence, director_capacity_diagnostics = _director_pool_for_solver(
                semantic_notes, semantic_blocks, events, scenes)
        director_sequence = effective_sequence
        if director_capacity_diagnostics.get("extension_rows"):
            warnings.append("Director sequence was preserved; ranked source-backed capacity extensions were inserted before climax/resolution.")
        if local_story:
            semantic_block_variants = prepare_local_story_variants(semantic_blocks, solver_candidates)
        else:
            semantic_block_variants = cinematic_stage6d.block_capacity_variants(
                semantic_blocks, scenes, solver_candidates, fps=FPS, budget=search_budget,
                require_identity_evidence=False, require_crop_evidence=False,
                allow_visual_frame_trims=True,
                visual_trim_steps=(1, 2, 4, 8, 16, 30, 60, 90))
        semantic_timeline = solve_story_timeline(semantic_block_variants, director_sequence)
        if semantic_timeline.get("status") != "PASS":
            # A high-scoring conversation can still be impossible to trim to
            # the exact target after complete-unit and scene-frame constraints
            # are applied.  Reuse only the bounded, already-ranked local
            # source candidates; this is not a new solver and never invokes
            # Discovery or a provider.
            for alternative_arc, alternative_report in conversation_candidates[1:]:
                alternative_blocks = _story_solver_blocks(story_semantic_source_blocks, events, scenes, alternative_arc)
                if not alternative_blocks:
                    continue
                alternative_blocks = _story_atomic_dialogue_blocks(alternative_blocks, scenes)
                alternative_blocks.extend(_story_safe_gap_blocks(
                    source, source_info, scenes, alternative_blocks, story_semantic_source_blocks, options))
                if adaptive_story:
                    natural_source_span = float(alternative_report.get("source_span_seconds") or 0)
                    if natural_source_span <= 0:
                        continue
                    preferred_frames = int(round((natural_source_span / story_playback_speed) * FPS))
                    preferred_frames = max(STORY_MIN_FRAMES, min(STORY_MAX_FRAMES, preferred_frames))
                    duration = preferred_frames / float(FPS)
                    story_source_target_duration = duration * story_playback_speed
                    alternative_report["duration_selection_reason"] = (
                        "Natural complete-dialogue source span mapped through Light Uniquization speed; "
                        "no fixed midpoint target or padding was applied.")
                    alternative_report["planned_output_frames_before_solver"] = preferred_frames
                    alternative_report["planned_output_duration_seconds"] = round(duration, 3)
                alternative_sequence = _story_local_sequence(alternative_blocks, duration)
                alternative_candidates = _story_solver_candidates(alternative_blocks, scenes)
                alternative_variants = prepare_local_story_variants(alternative_blocks, alternative_candidates)
                alternative_timeline = solve_story_timeline(alternative_variants, alternative_sequence)
                if alternative_timeline.get("status") != "PASS":
                    continue
                semantic_blocks = alternative_blocks
                solver_candidates = alternative_candidates
                semantic_block_variants = alternative_variants
                semantic_timeline = alternative_timeline
                arc = alternative_arc
                conversation_report = alternative_report
                director_sequence = alternative_sequence
                director_sequence_original = {
                    **alternative_sequence,
                    "rows": [dict(row) for row in alternative_sequence.get("rows") or []],
                    "block_ids": [str(value) for value in alternative_sequence.get("block_ids") or []],
                }
                director_capacity_diagnostics = {
                    "source": "local_conversation",
                    "candidate_count": len(solver_candidates),
                    "candidate_source_duration": round(sum(float(row.get("duration") or 0)
                                                            for row in solver_candidates), 3),
                    "extension_rows": [], "fallback_reason": "top_ranked_candidate_exact_target_unreachable",
                    "selected_conversation_rank": next(
                        (index for index, item in enumerate(conversation_candidates)
                         if item[1].get("event_ids") == alternative_report.get("event_ids")), 1),
                    "selected_conversation_event_ids": alternative_report.get("event_ids") or [],
                }
                if isinstance(semantic_notes, dict):
                    semantic_notes["semantic_blocks"] = semantic_blocks
                    semantic_notes["director_sequence"] = director_sequence
                    semantic_notes["conversation_search"] = conversation_report
                block_by_event = {str(block.get("source_event_id")): block for block in semantic_blocks}
                for block in semantic_blocks:
                    for event_id in block.get("source_event_ids") or []:
                        block_by_event[str(event_id)] = block
                break
        if semantic_timeline.get("status") != "PASS":
            diagnostics = {"semantic_block_variants": semantic_block_variants,
                           "semantic_timeline": semantic_timeline,
                           "director_sequence_original": director_sequence_original,
                           "director_capacity_diagnostics": director_capacity_diagnostics,
                           "requested_duration": duration,
                           "capacity_audit": cinematic_stage6d.capacity_audit(
                               scenes=scenes, blocks=semantic_blocks, notes=semantic_notes,
                               requested_duration=duration, semantic_timeline=semantic_timeline,
                               references=["current_planner_run", "director_sequence", "semantic_block_variants"])}
            raise InsufficientSuitableFootage(
                f"Director-driven semantic timeline is blocked: {', '.join(semantic_timeline.get('errors') or ['no exact source-backed sequence'])}.",
                diagnostics=diagnostics)
        accepted_by_id = {str(row.get("id")): row for row in solver_candidates}
        accepted_by_base = {cinematic_stage6d._base_source_id(row.get("id")): row for row in solver_candidates}
        for interval in semantic_timeline.get("source_intervals") or []:
            source_id = str(interval.get("source_id") or "")
            source_row = accepted_by_id.get(source_id) or accepted_by_base.get(
                cinematic_stage6d._base_source_id(interval.get("parent_shot_id") or source_id))
            if not source_row:
                continue
            shot = dict(source_row)
            shot["id"] = source_id or str(source_row.get("id"))
            shot["start"] = round(float(interval.get("source_in") or source_row.get("start") or 0), 3)
            shot["end"] = round(float(interval.get("source_out") or source_row.get("end") or 0), 3)
            shot["duration"] = round(max(0.0, shot["end"] - shot["start"]), 3)
            shot["_semantic_duration_frames"] = int(interval.get("output_duration_frames") or 0)
            shot["_semantic_source_duration_frames"] = int(
                interval.get("source_duration_frames") or round(shot["duration"] * FPS))
            shot["_semantic_block_id"] = str(interval.get("semantic_block_id") or "")
            shot["_semantic_variant_id"] = str(interval.get("variant_id") or "")
            shot["_semantic_interval"] = dict(interval)
            shot["_semantic_event_id"] = str(source_row.get("_semantic_event_id") or source_row.get("event_id") or "")
            shots.append(shot)
        # A complete utterance may cross a source visual cut by only a few
        # frames. Keep that audio run in one source-backed render segment so a
        # 150 ms tail is not independently rounded into a shorter audio clip.
        # The source video still contains its natural visual cut inside the
        # longer input; only the editorial boundary is removed.
        merged_shots = []
        for shot in shots:
            previous = merged_shots[-1] if merged_shots else None
            same_atomic_unit = (previous and
                                str(previous.get("_semantic_block_id") or "") == str(shot.get("_semantic_block_id") or "") and
                                str(previous.get("_semantic_variant_id") or "") == str(shot.get("_semantic_variant_id") or "") and
                                (previous.get("_semantic_interval") or {}).get("required_dialogue_unit_ids") ==
                                (shot.get("_semantic_interval") or {}).get("required_dialogue_unit_ids") and
                                product_story and
                                abs(float(shot.get("start") or 0) - float(previous.get("end") or 0)) <= 0.001)
            if same_atomic_unit:
                previous["end"] = max(float(previous.get("end") or 0), float(shot.get("end") or 0))
                previous["duration"] = round(float(previous["end"]) - float(previous.get("start") or 0), 3)
                previous["approved_source_end"] = max(float(previous.get("approved_source_end") or 0),
                                                       float(shot.get("approved_source_end") or shot.get("end") or 0))
                previous["_semantic_duration_frames"] = int(previous.get("_semantic_duration_frames") or 0) + int(shot.get("_semantic_duration_frames") or 0)
                previous["_semantic_source_duration_frames"] = int(previous.get("_semantic_source_duration_frames") or 0) + int(shot.get("_semantic_source_duration_frames") or 0)
                semantic_interval = previous.get("_semantic_interval") or {}
                semantic_interval["source_out"] = round(float(previous["end"]), 3)
                semantic_interval["output_duration_frames"] = previous["_semantic_duration_frames"]
                semantic_interval.setdefault("merged_source_ids", []).append(str(shot.get("id") or ""))
                previous["_semantic_interval"] = semantic_interval
                continue
            merged_shots.append(shot)
        shots = merged_shots
        semantic_mode = True
    elif strict_semantic_request:
        if not director_sequence.get("block_ids"):
            raise InsufficientSuitableFootage(
                "Semantic Director order is unavailable: no source-backed block sequence was provided.")
        director_block_ids = {str(value) for value in director_sequence.get("block_ids") or []}
        semantic_completion_source_ids = {str(interval.get("source_id"))
                                          for block in semantic_blocks
                                          if str(block.get("id") or "") in director_block_ids
                                          for interval in block.get("source_intervals") or []
                                          if interval.get("source_id")}
        # A semantic block can reference a whole event, while Stage 6E.3 may
        # have exact crop proof for only some of its intervals.  Keep the
        # solver handoff inside that proven reserve; the block remains useful
        # for dialogue continuity, but it cannot widen strict preflight to
        # unverified parent-shot material.
        proven_ids = {str(value) for value in (options.get("_stage6e_narrative_candidate_ids") or [])}
        cached_vertical = options.get("_cached_strict_vertical_plan")
        if isinstance(cached_vertical, dict):
            proven_ids.update(str(row.get("source_id")) for row in cached_vertical.get("segments") or []
                              if row.get("source_id"))
        semantic_completion_source_ids = sorted(semantic_completion_source_ids & proven_ids)
        options = {**options, "_semantic_completion_source_ids": semantic_completion_source_ids}
        accepted, strict_vertical_preflight = _strict_vertical_preflight(
            source, source_info, scenes, events, [], semantic_notes, target_reference,
            cached_vertical=options.get("_cached_strict_vertical_plan"),
            boundary_excluded_shot_ids=options.get("_dialogue_boundary_excluded_shot_ids"),
            boundary_speech_intervals=options.get("_dialogue_boundary_speech_intervals"), options=options)
        accepted_ids = {str(row.get("id")) for row in accepted}
        if not accepted_ids:
            diagnostics = {"strict_vertical_preflight": strict_vertical_preflight,
                           "semantic_block_variants": [], "requested_duration": duration,
                           "capacity_audit": cinematic_stage6d.capacity_audit(
                               scenes=scenes, blocks=semantic_blocks, notes=semantic_notes,
                               strict_vertical=strict_vertical_preflight, requested_duration=duration,
                               references=["current_planner_run", "strict_vertical_preflight"])}
            raise InsufficientSuitableFootage(
                "Strict vertical composition is unavailable: no Director/global-index target shot has a safe full-frame 9:16 crop.",
                diagnostics=diagnostics)
        options = {**options, "_strict_vertical_candidate_ids": sorted(accepted_ids)}
        semantic_block_variants = cinematic_stage6d.block_capacity_variants(
            semantic_blocks, scenes, accepted, fps=FPS, budget=search_budget)
        # Keep the saved Director order as the prefix, then admit only
        # source-backed visual blocks that the same Global Discovery reserve
        # and current crop/VAD checks verified.  These are explicit local
        # capacity extensions; they are not silently treated as AI-authored
        # story beats or as permission to add unrelated conversations.
        sequence_ids = [str(value) for value in director_sequence.get("block_ids") or []]
        sequence_rows = list(director_sequence.get("rows") or [])
        global_event_ids = {str(value) for value in (semantic_notes or {}).get("global_candidate_event_ids") or []}
        director_source_ids = {}
        for director_block in semantic_blocks:
            director_block_id = str(director_block.get("id") or "")
            if director_block_id not in sequence_ids:
                continue
            for interval in director_block.get("source_intervals") or []:
                source_id = str(interval.get("source_id") or "")
                if source_id:
                    director_source_ids.setdefault(source_id, []).append(director_block_id)
        added_capacity_rows = []
        variants_by_block = {str(row.get("block_id")): row for row in semantic_block_variants}
        for block in semantic_blocks:
            block_id = str(block.get("id") or "")
            if not block_id or block_id in sequence_ids:
                continue
            variants = (variants_by_block.get(block_id) or {}).get("variants") or []
            capacity_variants = [variant for variant in variants if variant.get("eligible") and
                                 (not (variant.get("required_dialogue_unit_ids") or []) or
                                  variant.get("complete_dialogue_atomic"))]
            event_ids = {str(value) for value in (block.get("source_event_ids") or [block.get("source_event_id")]) if value}
            continuation_parent_ids = sorted({parent_id
                                              for variant in capacity_variants
                                              for interval in variant.get("source_intervals") or []
                                              for parent_id in director_source_ids.get(
                                                  cinematic_stage6d._base_source_id(interval.get("source_id")), [])})
            global_relevance = bool(event_ids.intersection(global_event_ids))
            continuation_relevance = bool(continuation_parent_ids)
            if not capacity_variants or not (global_relevance or continuation_relevance):
                continue
            sequence_ids.append(block_id)
            has_dialogue = any(variant.get("required_dialogue_unit_ids") for variant in capacity_variants)
            if continuation_relevance and not global_relevance:
                reason = (f"Source-contiguous continuation of saved Director block(s) {', '.join(continuation_parent_ids)}; "
                          "the verified interval overlaps the preserved semantic scene and introduces no unrelated subject or dialogue.")
                transition_reason = (f"Use only as a source-contiguous continuation of Director block(s) {', '.join(continuation_parent_ids)}; "
                                     "retain the existing Director order and do not add a new dialogue unit.")
            elif has_dialogue:
                reason = "Global Discovery-confirmed target dialogue block is source-backed, complete, and semantically connected to the saved Guy journey concept."
                transition_reason = "Use as an optional complete source-backed dialogue block after the preserved Director order; the full utterance remains atomic."
            else:
                reason = "Global Discovery-confirmed target visual block is source-backed and semantically connected to the saved Guy journey concept."
                transition_reason = "Use as a distinct visual interlude after the preserved Director order; no new dialogue is introduced."
            added_capacity_rows.append({"block_id": block_id,
                                        "reason": reason,
                                        "transition_reason": transition_reason,
                                        "phase": "capacity_extension",
                                        "required_dialogue_unit_ids": [],
                                        "semantic_relevance_evidence": {"global_event": global_relevance,
                                                                          "source_continuation_of": continuation_parent_ids},
                                        "allowed_visual_interludes": [str(interval.get("source_id"))
                                                                        for variant in capacity_variants[:8]
                                                                        if not (variant.get("required_dialogue_unit_ids") or [])
                                                                        for interval in variant.get("source_intervals") or []],
                                        "allowed_source_intervals": [str(interval.get("source_id"))
                                                                      for variant in capacity_variants[:8]
                                                                      for interval in variant.get("source_intervals") or []]})
        if added_capacity_rows:
            sequence_rows.extend(added_capacity_rows)
            director_sequence = {**director_sequence, "status": "LOCAL_CAPACITY_EXTENSION",
                                 "block_ids": sequence_ids, "rows": sequence_rows,
                                 "transition_reasons": [str(row.get("transition_reason") or "") for row in sequence_rows],
                                 "errors": [], "source": "saved_director_order_plus_verified_visual_capacity"}
        semantic_context_limit = (int(round(duration * FPS * NARRATIVE_PROPOSED_CONTEXT_SHARE))
                                  if _is_narrative_character_edit(options) else None)
        semantic_timeline = cinematic_stage6d.solve_semantic_timeline(
            semantic_block_variants, director_sequence, int(round(duration * FPS)), fps=FPS,
            max_context_frames=semantic_context_limit, budget=search_budget)
        if semantic_timeline.get("status") != "PASS":
            diagnostics = {"strict_vertical_preflight": strict_vertical_preflight,
                           "semantic_block_variants": semantic_block_variants,
                           "semantic_timeline": semantic_timeline,
                           "requested_duration": duration,
                           "capacity_audit": cinematic_stage6d.capacity_audit(
                               scenes=scenes, blocks=semantic_blocks, notes=semantic_notes,
                               strict_vertical=strict_vertical_preflight, requested_duration=duration,
                               semantic_timeline=semantic_timeline,
                               references=["current_planner_run", "strict_vertical_preflight", "semantic_block_variants"])}
            raise InsufficientSuitableFootage(
                f"Semantic timeline is blocked: {', '.join(semantic_timeline.get('errors') or ['no exact block sequence'])}.",
                diagnostics=diagnostics)
        accepted_by_id = {str(row.get("id")): row for row in accepted}
        accepted_by_base = {cinematic_stage6d._base_source_id(row.get("id")): row for row in accepted}
        for interval in semantic_timeline.get("source_intervals") or []:
            source_id = str(interval.get("source_id") or "")
            source_row = accepted_by_id.get(source_id) or accepted_by_base.get(
                cinematic_stage6d._base_source_id(interval.get("parent_shot_id") or source_id))
            if not source_row:
                continue
            shot = dict(source_row)
            shot["id"] = source_id or str(source_row.get("id"))
            shot["start"] = round(float(interval.get("source_in") or source_row.get("start") or 0), 3)
            shot["end"] = round(float(interval.get("source_out") or source_row.get("end") or 0), 3)
            shot["duration"] = round(max(0.0, shot["end"] - shot["start"]), 3)
            shot["_semantic_source_duration_frames"] = int(
                interval.get("source_duration_frames") or round(shot["duration"] * FPS))
            shot["_semantic_block_id"] = str(interval.get("semantic_block_id") or "")
            shot["_semantic_variant_id"] = str(interval.get("variant_id") or "")
            shot["_semantic_interval"] = dict(interval)
            shot["_semantic_event_id"] = next(
                (str(value) for value, block in block_by_event.items()
                 if str(block.get("id") or "") == shot["_semantic_block_id"]),
                str(source_row.get("_semantic_event_id") or source_row.get("event_id") or ""))
            shots.append(shot)
        semantic_mode = True
        if strict_vertical_preflight.get("rejected_count"):
            warnings.append("Unsafe letterbox/adaptive candidates were rejected during strict vertical preflight; only safe target crops remain eligible.")
    else:
        shots = _select_paced_shots(events, scenes, arc, semantic_notes, options, duration)
        check_absolute_memory()
        if (_selection_capacity(shots, options) < duration - 2 / 30 and
                isinstance(semantic_notes, dict) and semantic_notes.get("status") == "available" and
                (_validated_director_shot_ids(semantic_notes, scenes) or semantic_notes.get("global_candidate_shot_ids"))):
            expanded_options = {**options, "_allow_director_pool_expansion": True}
            expanded_shots = _select_paced_shots(events, scenes, arc, semantic_notes, expanded_options, duration)
            check_absolute_memory()
            if _selection_capacity(expanded_shots, expanded_options) > _selection_capacity(shots, options):
                shots = expanded_shots
                director_pool_expanded = True
                warnings.append("The Director-approved shot pool was insufficient for the requested duration; a bounded expansion within Director-ranked events was used.")
        if (_selection_capacity(shots, options) < duration - 2 / 30 and
                _selection_capacity(shots, options, include_transitions=False) >= duration - 2 / 30):
            options = {**options, "smooth_transitions": False, "transition_style": "hard_cut"}
            warnings.append("Smooth transitions were disabled because their overlap would exceed the approved source capacity.")
        if _selection_capacity(shots, options) < duration - 2 / 30:
            expanded = []
            expansion_events = [] if _is_character_edit(options) and target_identity_available else _related_event_expansion(events, arc)
            for event in expansion_events:
                check_absolute_memory()
                arc.append(event)
                expanded.append(str(event.get("id")))
                shots = _select_paced_shots(events, scenes, arc, semantic_notes, options, duration)
                if _selection_capacity(shots, options) >= duration - 2 / 30:
                    warnings.append("Expanded the approved pool with nearby or visually related events to meet the requested duration.")
                    break
            if expanded and _selection_capacity(shots, options) < duration - 2 / 30:
                warnings.append("Approved related events were exhausted before the requested duration could be met.")
        if _is_character_edit(options) and target_identity_available and isinstance(target_reference, dict):
            accepted, strict_vertical_preflight = _strict_vertical_preflight(
                source, source_info, scenes, events, shots, semantic_notes, target_reference,
                cached_vertical=options.get("_cached_strict_vertical_plan"),
                boundary_excluded_shot_ids=options.get("_dialogue_boundary_excluded_shot_ids"),
                boundary_speech_intervals=options.get("_dialogue_boundary_speech_intervals"), options=options)
            accepted_ids = {str(row.get("id")) for row in accepted}
            if not accepted_ids:
                raise InsufficientSuitableFootage(
                    "Strict vertical composition is unavailable: no Director/global-index target shot has a safe full-frame 9:16 crop.")
            options = {**options, "_strict_vertical_candidate_ids": sorted(accepted_ids)}
            semantic_block_variants = cinematic_stage6d.block_capacity_variants(semantic_blocks, scenes, accepted, fps=FPS)
            selected_ids = {str(row.get("id")) for row in shots}
            for row in accepted:
                if (str(row.get("id")) not in selected_ids and
                        str(row.get("id")) not in {str(x) for x in (options.get("_dialogue_boundary_excluded_shot_ids") or [])}):
                    row_event_id = str(row.get("_semantic_event_id") or row.get("event_id") or shot_event_ids.get(str(row.get("id"))) or "")
                    row_block = block_by_event.get(row_event_id) or {}
                    if _shot_overlaps_unproven_dialogue(row, row_block, accepted_ids):
                        continue
                    shots.append(row)
                    if _selection_capacity(shots, options) >= duration - 2 / 30:
                        break
            if director_sequence.get("block_ids"):
                shots.sort(key=lambda row: _director_shot_key(row, events, semantic_blocks, director_sequence))
            else:
                shots.sort(key=lambda row: float(row.get("start") or 0))
            if strict_vertical_preflight.get("rejected_count"):
                warnings.append("Unsafe letterbox/adaptive candidates were rejected during strict vertical preflight; only safe target crops remain eligible.")
        if _selection_capacity(shots, options) < duration - 2 / 30:
            capacity = _selection_capacity(shots, options)
            raise InsufficientSuitableFootage(
                f"Insufficient suitable footage for a {int(requested_duration)} second edit: approved, content-compatible shots provide about {capacity:.1f} seconds. Choose a shorter edit or change the edit focus.")
    if not shots:
        raise InsufficientSuitableFootage(
            f"Insufficient suitable footage for a {int(requested_duration)} second edit: approved, content-compatible shots provide about 0.0 seconds after planning. Choose a shorter edit or change the edit focus.")
    profile = _pacing_profile(options)
    phases = _music_phases(music_analysis, duration)
    sync_profile = _music_sync_profile(music_analysis, float(options["music_start_offset"]), duration, options["effects_intensity"])
    if not options["beat_sync"]:
        sync_profile = {"mode": "off", "confidence": sync_profile.get("confidence", 0.0), "markers": []}
    markers = list(sync_profile.get("markers") or [])
    dialogue_mode = options.get("audio_mode") in {"dialogue_intro_music", "music_key_dialogue", "dialogue_music"}
    semantic_output_budget = {}
    if semantic_mode:
        # The semantic solver selects source-bound intervals, while this
        # layer owns their final timeline placement.  Use the exact source
        # spans for dialogue units so a frame-level reserve cannot truncate
        # the end of a complete utterance.  If the selected source spans are
        # longer than the requested output after speed-up, take the excess
        # only from safe visual gaps; never shorten a dialogue interval.  The
        # solver uses a conservative per-variant floor under speed-up, so an
        # adaptive plan may need a full-frame duration reconciliation for the
        # exact source spans after all optional gaps are removed.
        budget = _semantic_output_budget(shots, duration, story_playback_speed, maximum_duration)
        if budget["status"] == "BLOCKED_SOURCE_BOUND_DIALOGUE_EXCEEDS_MAXIMUM":
            raise InsufficientSuitableFootage(
                "Complete dialogue requires more source time than the requested accelerated timeline can contain.",
                diagnostics={"semantic_output_excess_seconds": budget["excess_seconds"],
                             "automatic_playback_speed": story_playback_speed,
                             "semantic_output_budget": budget})
        if (budget["status"] == "EXTENDED_FOR_COMPLETE_DIALOGUE_FRAME_RECONCILIATION" or
                budget["visual_gap_reduction_seconds"] > 0):
            if budget["status"] == "EXTENDED_FOR_COMPLETE_DIALOGUE_FRAME_RECONCILIATION":
                duration = float(budget["duration"])
                story_source_target_duration = duration * story_playback_speed
            previous_frames = int(semantic_timeline.get("total_frames") or round(duration * FPS))
            reconciled_frames = int(round(float(duration) * FPS))
            if budget["status"] == "EXTENDED_FOR_COMPLETE_DIALOGUE_FRAME_RECONCILIATION":
                semantic_timeline["solver_total_frames"] = previous_frames
                semantic_timeline["total_frames"] = reconciled_frames
                semantic_timeline["total_seconds"] = round(duration, 3)
                if "unfilled_target_frames" in semantic_timeline:
                    semantic_timeline["unfilled_target_frames"] = max(
                        0, int(semantic_timeline.get("preferred_target_frames") or 0) - reconciled_frames)
            cumulative_frames = 0.0
            previous_boundary = 0
            for index, shot in enumerate(shots):
                cumulative_frames += float(budget["raw_output"][index]) * FPS
                boundary = (reconciled_frames if index == len(shots) - 1 else
                            min(reconciled_frames, int(round(cumulative_frames))))
                allocated = max(0, boundary - previous_boundary)
                previous_boundary = boundary
                shot["_semantic_duration_frames"] = allocated
                interval = shot.get("_semantic_interval") or {}
                interval["output_duration_frames"] = allocated
                shot["_semantic_interval"] = interval
                for row in semantic_timeline.get("source_intervals") or []:
                    if (str(row.get("source_id") or "") == str(shot.get("id") or "") and
                            str(row.get("semantic_block_id") or "") == str(shot.get("_semantic_block_id") or "")):
                        row["output_duration_frames"] = allocated
                        break
        semantic_timeline["render_frame_reconciliation"] = budget
        semantic_output_budget = {index: value for index, value in enumerate(budget["raw_output"])
                                  if value > 1e-6}
    # First build visible timeline boundaries.  With Beat Sync enabled a
    # usable marker is the boundary itself; the following segment begins at
    # exactly that frame.  The preceding segment gets the crossfade overlap,
    # so validation and FFmpeg use the same definition of the sync moment.
    boundaries, boundary_refs, speeds, selected_shots, outgoing = [0.0], [None], [], [], []
    rendered = 0.0
    for shot_index, shot in enumerate(shots):
        if rendered >= duration - 0.02:
            break
        phase = _phase_at(phases, rendered)
        speed = story_playback_speed if semantic_mode and story_playback_speed > 1.0 else 1.0
        if not semantic_mode and options["speed_ramp"] and options["effects_intensity"] == "strong" and not (
                dialogue_mode and (float(shot.get("dialogue_complete_overlap_seconds") or 0) > 0 or
                                   float(shot.get("dialogue_overlap_seconds") or 0) > 0)):
            speed = 1.04 if phase["name"] == "climax" else 0.98
        semantic_duration_frames = int(shot.get("_semantic_duration_frames") or 0)
        semantic_source_duration_frames = int(shot.get("_semantic_source_duration_frames") or 0)
        source_length = (semantic_output_budget.get(shot_index, 0.0) * speed
                         if semantic_mode else float(shot["duration"]))
        if semantic_mode and source_length <= 1e-6:
            continue
        target_pace = source_length if semantic_mode else min(profile["max"], max(profile["min"], source_length))
        if not semantic_mode and phase["name"] == "climax" and options.get("edit_mode") in {"action_edit", "phonk_aura"}:
            target_pace = max(profile["min"], target_pace * 0.72)
        max_visible_end = rendered + source_length / speed
        target_end = min(duration, rendered + target_pace, max_visible_end)
        shot_units = [unit for block in semantic_blocks for unit in (block.get("dialogue_units") or [])
                      if unit.get("complete") and str(shot.get("id")) in {str(x) for x in (unit.get("source_shot_ids") or [])}]
        if shot_units:
            semantic_end = target_end
            for unit in shot_units:
                source_shots = [str(x) for x in (unit.get("source_shot_ids") or [])]
                required_source_end = (float(shot.get("end") or 0)
                                       if source_shots and str(shot.get("id")) != source_shots[-1]
                                       else float(unit.get("end") or shot.get("end") or 0))
                semantic_end = max(semantic_end, rendered + max(0.0, required_source_end - float(shot.get("start") or 0)) / speed)
            target_end = min(duration, semantic_end, max_visible_end)
        marker = None
        if not semantic_mode and options["beat_sync"] and markers:
            candidates = [x for x in markers if float(x["timeline"]) > rendered + 0.65 and
                          float(x["timeline"]) < duration - 0.15 and
                          float(x["timeline"]) <= max_visible_end + 0.02]
            if candidates:
                nearest = min(candidates, key=lambda x: abs(float(x["timeline"]) - target_end))
                if abs(float(nearest["timeline"]) - target_end) <= max(1.35, float(phase["pace"]) * 2.0):
                    target_end, marker = float(nearest["timeline"]), nearest
        if not semantic_mode and shot_units:
            semantic_end = target_end
            for unit in shot_units:
                source_shots = [str(x) for x in (unit.get("source_shot_ids") or [])]
                required_source_end = (float(shot.get("end") or 0)
                                       if source_shots and str(shot.get("id")) != source_shots[-1]
                                       else float(unit.get("end") or shot.get("end") or 0))
                semantic_end = max(semantic_end, rendered + max(0.0, required_source_end - float(shot.get("start") or 0)) / speed)
            target_end = semantic_end
        target_end = min(duration, target_end, max_visible_end)
        has_later_usable_shot = any(float(next_shot.get("duration") or 0) >= 0.65 for next_shot in shots[shot_index + 1:])
        minimum_segment = 0.0 if semantic_mode else max(0.5, profile["min"] * 0.45)
        if target_end - rendered < minimum_segment:
            # A beat marker may fall too close to the end of a short approved
            # shot.  Do not discard that shot and lose source capacity merely
            # to preserve an optional marker; keep the approved material and
            # let the cut land at its natural source boundary.
            if marker:
                marker = None
                target_end = min(duration, rendered + target_pace, max_visible_end)
            if target_end - rendered < minimum_segment:
                remaining = duration - rendered
                if not has_later_usable_shot and remaining >= 0.5:
                    target_end = duration
                else:
                    continue
        transition = (0.0 if semantic_mode else
                      (_transition_duration(options, _phase_at(phases, min(duration, target_end))["name"],
                                            len(selected_shots) + 1, source_length)
                       if has_later_usable_shot else 0.0))
        if semantic_mode or shot_units:
            transition = 0.0
        target_end = min(duration, target_end, max_visible_end - transition)
        if not semantic_mode and target_end - rendered < max(0.5, profile["min"] * 0.45):
            transition = 0.0
            target_end = min(duration, max_visible_end)
        boundaries.append(round(target_end, 6))
        boundary_refs.append(marker if marker and abs(float(marker["timeline"]) - target_end) <= 0.02 else None)
        speeds.append(speed)
        selected_shots.append(shot)
        outgoing.append(transition)
        rendered = target_end
    if not speeds:
        raise RuntimeError("No approved shot contained enough source material for the selected duration.")
    if not semantic_mode and rendered < duration - DURATION_TOLERANCE and options["beat_sync"]:
        # Musical boundaries are optional; the requested duration and
        # approved source boundaries are not.  Rebuild the same approved pool
        # without beat shortening when beat cuts would make the timeline fail
        # closed, instead of publishing a shorter edit.
        retry_warnings = list(warnings)
        retry_warnings.append("Beat Sync was disabled because music boundaries would reduce the approved material below the requested duration.")
        retry_diagnostics = dict(_planning_diagnostics or {})
        retry_diagnostics["beat_alignment_loss"] = round(max(0.0, _selection_capacity(shots, options, include_transitions=False) - rendered), 3)
        retry_diagnostics["beat_sync_attempt_duration"] = round(rendered, 3)
        return _make_semantic_plan(source, source_info, scenes, events, {**options, "beat_sync": False},
                                   music, music_analysis, reason, retry_warnings, semantic_notes, retry_diagnostics,
                                   job=job)
    segments, rendered = [], 0.0
    recommendations = _validated_event_recommendations(semantic_notes, events)
    for index, shot in enumerate(selected_shots):
        timeline_in = float(boundaries[index])
        visible_end = float(boundaries[index + 1])
        transition_in = float(outgoing[index - 1]) if index else 0.0
        transition_out = float(outgoing[index]) if index < len(outgoing) - 1 else 0.0
        timeline_out = visible_end + transition_out
        speed = speeds[index]
        phase = _phase_at(phases, timeline_in)
        source_in = float(shot["start"])
        source_out = min(float(shot["end"]), float(source_info["duration"]), source_in + (timeline_out - timeline_in) * speed)
        source_actual = (source_out - source_in) / speed
        # The semantic solver owns the output frame count. A source interval
        # can be a fraction of a frame longer or shorter after source-time
        # rounding; keeping the frame-quantized timeline prevents those small
        # errors from accumulating into a shorter final MP4.
        actual = ((timeline_out - timeline_in)
                  if semantic_mode and semantic_duration_frames > 0 else source_actual)
        # The pacing loop permits a final 0.5 s tail when that is the
        # remaining approved source window.  Do not discard it here and turn
        # an otherwise valid 30 s plan into a 29.5 s timeline.
        if actual <= 0.0 or (not semantic_mode and actual < 0.5):
            continue
        marker = boundary_refs[index]
        event_id = str(shot.get("_semantic_event_id") or next(
            (event["id"] for event in arc if shot["id"] in (event.get("shot_ids") or [])), ""))
        event = next((event for event in arc if event["id"] == event_id), {})
        semantic_block = next((block for block in semantic_blocks
                               if str(block.get("id") or "") == str(shot.get("_semantic_block_id") or "")), None)
        semantic_block = semantic_block or block_by_event.get(str(event_id)) or {}
        semantic_interval = shot.get("_semantic_interval") or {}
        semantic_unit_ids = [str(value) for value in ((shot.get("_semantic_interval") or {}).get("required_dialogue_unit_ids") or [])]
        if not semantic_unit_ids:
            semantic_unit_ids = [str(unit.get("id")) for unit in semantic_block.get("dialogue_units") or []
                                 if unit.get("complete") and str(shot.get("id")) in {str(x) for x in (unit.get("source_shot_ids") or [])}]
        sequence_rank = next((rank for rank, block_id in enumerate(director_sequence.get("block_ids") or [])
                              if str(block_id) == str(semantic_block.get("id"))), None)
        transition_reason = next((row.get("transition_reason") for row in director_sequence.get("rows") or []
                                  if str(row.get("block_id")) == str(semantic_block.get("id"))), "")
        semantic_interval_role = cinematic_stage6d.normalize_visual_role(
            semantic_interval.get("visual_role"), semantic_interval.get("phase"))
        sequence_row = next((row for row in director_sequence.get("rows") or []
                             if str(row.get("block_id")) == str(semantic_block.get("id"))), {})
        visual_role = semantic_interval_role or cinematic_stage6d.normalize_visual_role(
            sequence_row.get("visual_role"), sequence_row.get("phase"))
        # Never inherit the face position of a different shot in the event.
        focus_x = float(shot["reframe_center_x"]) if shot.get("reframe_center_x") is not None else 0.5
        focus_y = float(shot["reframe_center_y"]) if shot.get("reframe_center_y") is not None else 0.5
        face_box = shot.get("face_box")
        crop_anchor = shot.get("crop_anchor") or semantic_interval.get("crop_anchor") or {}
        story_mode = options.get("edit_mode") == "cinematic_story" and not _is_active_speaker_vertical_story(options)
        visual_subject_role, visual_subject_evidence = _story_visual_subject_role(
            shot, source_in, source_out, bool(semantic_unit_ids), options.get("_active_speaker_index"))
        if story_mode and isinstance(visual_subject_evidence, dict):
            selected_face_box = _story_box(visual_subject_evidence.get("selected_face_box"))
            selected_center = visual_subject_evidence.get("crop_center")
            if selected_face_box:
                # The crop subject is the matched ASD/scene subject, not the
                # first face box persisted on the scene.  This prevents a
                # speaking interval for the left subject from promoting an
                # unrelated right-side face.
                face_box = selected_face_box
            if isinstance(selected_center, (list, tuple)) and len(selected_center) >= 2:
                try:
                    focus_x, focus_y = float(selected_center[0]), float(selected_center[1])
                except (TypeError, ValueError):
                    pass
        anchor_class = (visual_subject_role if story_mode else
                        str(shot.get("anchor_class") or semantic_interval.get("anchor_class") or
                            ("context_face" if shot.get("identity_credited") is False else "target_character")))
        crop_evidence = shot.get("crop_evidence") or {}
        crop_proven = str(crop_evidence.get("status") or "").lower() in {"confirmed", "pass", "accepted", "checked_accepted"}
        if story_mode:
            matched_anchor = visual_subject_evidence.get("crop_anchor") if isinstance(visual_subject_evidence, dict) else None
            anchor = (dict(matched_anchor) if isinstance(matched_anchor, dict) and
                      matched_anchor.get("actual_safe_vertical") is True else {})
            anchor.update({"anchor_class": visual_subject_role,
                           "actual_safe_vertical": bool(anchor.get("actual_safe_vertical")),
                           "crop_anchor_center": anchor.get("crop_anchor_center") or [focus_x, focus_y],
                           "trajectory": anchor.get("trajectory") or [],
                           "identity_status": visual_subject_evidence.get("status"),
                           "composition_status": visual_subject_evidence.get("composition_status", "NOT_PROVEN"),
                           "source": anchor.get("source") or "existing_reframe_center_not_safe_proof"})
            crop_anchor = anchor
            crop_mode = "crop_dynamic" if anchor.get("actual_safe_vertical") and anchor.get("trajectory") else "crop_static"
        else:
            crop_mode = ("face_or_person" if (crop_proven and
                         (semantic_mode or (options["smart_reframe"] and (shot.get("face_detected") or face_box))))
                         else "letterbox_safe")
        ai_rec = recommendations.get(event_id, {}) if semantic_status in {"ai_semantic", "ai_character"} else {}
        target_evidence = shot.get("target_subject_evidence") or {}
        persisted_output_frames = int((semantic_interval or {}).get("output_duration_frames") or
                                      semantic_duration_frames or 0)
        segments.append({"source_id": shot["id"], "event_id": event_id, "semantic_block_id": semantic_block.get("id", ""),
                         "director_sequence_rank": sequence_rank, "required_dialogue_unit_ids": semantic_unit_ids,
                         "visual_role": visual_role, "visual_subject_role": visual_subject_role if story_mode else None,
                         "visual_subject_evidence": visual_subject_evidence if story_mode else None,
                         "director_required": bool(semantic_interval.get("director_required") or
                                                                                   sequence_row.get("director_required") or
                                                                                   sequence_row.get("required")),
                         "capacity_fallback": bool(semantic_interval.get("capacity_fallback") or sequence_row.get("capacity_fallback")),
                         "vertical_composition": shot.get("vertical_composition") or _vertical_composition_summary(shot),
                         "visual_group_id": shot.get("visual_group_id"),
                         "visual_source_features": visual_finishing.scene_features(shot),
                         "source_in": round(source_in, 3), "source_out": round(source_out, 3),
                         "output_duration_frames": persisted_output_frames or None,
                         "approved_source_start": round(float(shot["start"]), 3), "approved_source_end": round(float(shot["end"]), 3),
                         "timeline_in": round(timeline_in, 3), "timeline_out": round(timeline_out, 3), "playback_speed": speed,
                          "crop": {"mode": crop_mode, "smart_reframe": options["smart_reframe"],
                                    "reframe_limit": ("Existing YuNet/saliency reframe center; no speaker identity credit without ASD evidence"
                                                      if story_mode else
                                                      "Smoothed face anchor when available; letterbox fallback when a safe crop is not proven"),
                                   "center_x": round(max(0.12, min(0.88, focus_x)), 4), "center_y": round(max(0.12, min(0.88, focus_y)), 4),
                                   "face_box": face_box, "zoom": 1.05 if options["dynamic_zoom"] and crop_mode != "letterbox_safe" else 1.0,
                                    "target_subject": target_evidence, "anchor_class": anchor_class,
                                    "identity_credited": (visual_subject_role == "speaking_subject" and
                                                           visual_subject_evidence.get("status") == "CONFIRMED") if story_mode else anchor_class != "context_face",
                                    "crop_anchor": crop_anchor},
                         "transition": {"type": "crossfade" if transition_in else "hard_cut", "duration": round(transition_in, 3)},
                         "effects": {"color_grading": options["color_grading"], "intensity": options["effects_intensity"],
                                     "dynamic_zoom": "time-varying-scale" if options["dynamic_zoom"] else "off",
                                     "speed_ramp": "per-segment-speed-variation" if options["speed_ramp"] else "off"},
                         "music_phase": phase["name"], "music_beat_reference": marker.get("music") if marker else None,
                         "sync_point": round(timeline_in, 3) if marker else None,
                         "sync_point_type": "crossfade_start" if marker and transition_in else "hard_cut" if marker else "natural",
                         "sync_error_frames": round((timeline_in - float(marker["timeline"])) * 30, 3) if marker else None,
                         "caption_window": {"start": round(timeline_in + transition_in, 3), "end": round(min(visible_end, timeline_in + actual), 3)},
                         "transition_reason": transition_reason,
                         "selection_reason": f"{semantic_status}; mode={options.get('edit_mode')}; concept={concept}; event={event_id}; phase={phase['name']}; "
                                             f"ai={ai_rec.get('score')}; dialogue={bool(event.get('dialogue'))}; visual_group={shot.get('visual_group_id')}"})
        rendered += actual - transition_in
    # A final crossfade-capacity estimate can leave a few frames unused even
    # though the last approved shot still has source headroom.  Extend only
    # inside that shot; never borrow an unapproved neighbour to hit duration.
    if segments and rendered < duration - 0.001:
        deficit = duration - rendered
        last = segments[-1]
        spare = max(0.0, (float(last["approved_source_end"]) - float(last["source_out"])) / float(last["playback_speed"] or 1.0))
        if spare + 0.02 >= deficit:
            last["source_out"] = round(float(last["source_out"]) + deficit * float(last["playback_speed"] or 1.0), 3)
            last["timeline_out"] = round(float(last["timeline_out"]) + deficit, 3)
            rendered = duration
    timeline_duration = _timeline_duration(segments)
    if not semantic_mode and timeline_duration < duration - DURATION_TOLERANCE and options["beat_sync"]:
        retry_warnings = list(warnings)
        retry_warnings.append("Beat Sync was disabled because the aligned timeline could not preserve the requested duration inside approved shot boundaries.")
        retry_diagnostics = dict(_planning_diagnostics or {})
        retry_diagnostics["beat_alignment_loss"] = round(max(0.0, _selection_capacity(shots, options, include_transitions=False) - timeline_duration), 3)
        retry_diagnostics["beat_sync_attempt_duration"] = round(timeline_duration, 3)
        return _make_semantic_plan(source, source_info, scenes, events, {**options, "beat_sync": False},
                                   music, music_analysis, reason, retry_warnings, semantic_notes, retry_diagnostics,
                                   job=job)
    if timeline_duration < duration - DURATION_TOLERANCE:
        available = max(0.0, timeline_duration)
        raise InsufficientSuitableFootage(
            f"Insufficient suitable footage for a {int(requested_duration)} second edit: approved, content-compatible "
            f"shots provide about {available:.1f} seconds after pacing and music alignment. Choose a shorter edit or change the edit focus."
        )
    total = round(min(timeline_duration, duration), 3)
    transition_max = max((float((segment.get("transition") or {}).get("duration") or 0) for segment in segments), default=0.0)
    capacity_details = _selection_capacity_details(shots, options)
    character_capacity = _character_capacity_report(shots, events, options, music_analysis, requested_duration=duration) \
        if _is_character_edit(options) else None
    selected_source_duration = sum(max(0.0, float(x.get("source_out") or 0) - float(x.get("source_in") or 0))
                                   for x in segments)
    director_phase_seconds = {}
    director_block_seconds = {}
    for segment in segments:
        seconds = max(0.0, float(segment.get("timeline_out") or 0) - float(segment.get("timeline_in") or 0))
        block_id = str(segment.get("semantic_block_id") or "")
        role = str(segment.get("visual_role") or "") or "unassigned"
        director_block_seconds[block_id] = round(director_block_seconds.get(block_id, 0.0) + seconds, 3)
        director_phase_seconds[role] = round(director_phase_seconds.get(role, 0.0) + seconds, 3)
    selected_visual_groups = [str(segment.get("visual_group_id") or "") for segment in segments
                              if segment.get("visual_group_id")]
    adjacent_same_group_seconds = sum(
        max(0.0, float(current.get("timeline_out") or 0) - float(current.get("timeline_in") or 0))
        for previous, current in zip(segments, segments[1:])
        if previous.get("visual_group_id") and previous.get("visual_group_id") == current.get("visual_group_id"))
    director_diagnostics = {
        "original_block_ids": director_sequence_original.get("block_ids") or [],
        "effective_block_ids": director_sequence.get("block_ids") or [],
        "original_order_preserved": [str(value) for value in director_sequence_original.get("block_ids") or []
                                     if str(value) in {str(segment.get("semantic_block_id") or "") for segment in segments}] ==
                                    [str(value) for value in director_sequence_original.get("block_ids") or []],
        "phase_seconds": director_phase_seconds, "block_seconds": director_block_seconds,
        "capacity_fallback_segments": sum(1 for segment in segments if segment.get("capacity_fallback")),
        "approved_source_share": round(sum(1 for segment in segments if not segment.get("capacity_fallback")) /
                                       max(1, len(segments)), 4),
        "visual_diversity": {"unique_visual_groups": len(set(selected_visual_groups)),
                             "selected_visual_groups": selected_visual_groups,
                             "adjacent_same_group_seconds": round(adjacent_same_group_seconds, 3),
                             "status": "diagnostic_only"},
        "crop_fallback_segments": sum(1 for segment in segments
                                       if (segment.get("crop") or {}).get("mode") == "letterbox_safe"),
        "intent_status": ("PRESERVED_WITH_CAPACITY_FALLBACK" if director_capacity_diagnostics and
                           director_capacity_diagnostics.get("extension_rows") else "PRESERVED"),
    }
    timeline_diagnostics = {**(_planning_diagnostics or {}),
                            "timeline_version": TIMELINE_VERSION,
                            "approved_candidate_shots": capacity_details["usable_count"],
                            "approved_candidate_source_duration": round(sum(float(x.get("duration") or 0) for x in shots), 3),
                            "estimated_selection_capacity": total if semantic_mode else round(capacity_details["capacity"], 3),
                            "legacy_pacing_capacity": round(capacity_details["capacity"], 3),
                            "estimated_source_capacity": round(capacity_details["source_capacity"], 3),
                            "transition_loss": round(capacity_details["transition_loss"], 3),
                            "dropped_short_shots": capacity_details["dropped_short_shots"],
                            "selected_shots": len(segments),
                            "selected_source_duration": round(selected_source_duration, 3),
                            "selected_event_count": len({str(x.get("event_id") or "") for x in segments if x.get("event_id")}),
                            "selected_shot_count": len(segments),
                            "selected_event_concentration": round(max((sum(1 for x in segments if x.get("event_id") == event_id)
                                                                        for event_id in {str(x.get("event_id") or "") for x in segments}), default=0)
                                                                / max(1, len(segments)), 4),
                            "target_character_confirmation": semantic_notes.get("target_character_present") if isinstance(semantic_notes, dict) else None,
                            "character_capacity": character_capacity,
                            "strict_vertical_preflight": strict_vertical_preflight,
                            "semantic_block_capacity_variants": semantic_block_variants,
                            "semantic_timeline_solver": semantic_timeline,
                            "semantic_planning_mode": "block_first" if semantic_mode else "shot_legacy",
                            "director_pool_expanded": director_pool_expanded,
                            "director_intent": director_diagnostics,
                            "automatic_playback_speed": round(story_playback_speed, 2),
                            "source_target_duration": round(story_source_target_duration, 3),
                            "duration_mode": "adaptive" if adaptive_story else "fixed",
                            "duration_range": {"min_seconds": minimum_duration, "max_seconds": maximum_duration}
                            if adaptive_story else None,
                            "duration_selection_reason": (conversation_report.get("duration_selection_reason")
                                                          if adaptive_story else None),
                            "planned_duration": total,
                            "playback_speed": sorted({float(x.get("playback_speed") or 1.0) for x in segments})}
    plan = {"planner_version": PLANNER_VERSION, "semantic_version": SEMANTIC_VERSION, "source_name": source.name,
            "source_duration": round(source_info["duration"], 3), "track_id": (music or {}).get("track_id", ""),
            "track_title": (music or {}).get("title", "Original Audio" if options["music_source"] == "original_audio" else ""),
            "music_source": options["music_source"], "music_offset": round(float(options["music_start_offset"]), 3),
            "music_duration": round(float((music_analysis or {}).get("duration") or 0), 3),
            "music_segment": {"start": round(float(options["music_start_offset"]), 3), "end": round(float(options["music_start_offset"]) + total, 3)} if music else None,
            "atmosphere": options["atmosphere"], "intensity": options["effects_intensity"],
            "requested_duration": total if adaptive_story else options["duration"],
            "duration_mode": "adaptive" if adaptive_story else "fixed",
            "duration_min_seconds": minimum_duration if adaptive_story else None,
            "duration_max_seconds": maximum_duration if adaptive_story else None,
            "duration_range": {"min_seconds": minimum_duration, "max_seconds": maximum_duration}
            if adaptive_story else None,
            "duration_selection_reason": (conversation_report.get("duration_selection_reason")
                                           if adaptive_story else None),
            "total_duration": total, "transition_overlap": transition_max, "selection_reason": reason,
            "character_capacity": character_capacity,
            "strict_vertical_required": bool(_is_character_edit(options) and target_reference),
            "timeline_version": TIMELINE_VERSION, "timeline_diagnostics": timeline_diagnostics,
            "edit_mode": options.get("edit_mode"), "pacing_profile": profile,
            "product_profile": options.get("product_profile", ""),
            "conversation_ai_score": (conversation_report.get("ai_conversation_score")
                                      if product_story and local_story else None),
            "ai_conversation_ranking_used": bool(product_story and local_story and
                                                  (conversation_report.get("ai_scored_event_count") or
                                                   (conversation_report.get("ai_conversation_score") or 0) > 0)),
            "story_ranking_version": conversation_report.get("story_ranking_version"),
            "ai_story_score_origin": conversation_report.get("ai_story_score_origin"),
            "ai_score_coverage": conversation_report.get("ai_score_coverage"),
            "ai_recommendations_application": (
                "validated_director_sequence_and_scores_ranked_complete_source_bound_conversations"
                if ai_ranking_applied else "not_applied"),
            "semantic_concept": concept, "target_character": target_character or ((semantic_notes or {}).get("target_character", "") if isinstance(semantic_notes, dict) else ""),
            "semantic_provenance": (semantic_notes or {}).get("semantic_provenance") if isinstance(semantic_notes, dict) else None,
            "director_version": (semantic_notes or {}).get("director_version") if isinstance(semantic_notes, dict) else None,
            "target_character_present": (semantic_notes or {}).get("target_character_present") if isinstance(semantic_notes, dict) else None,
            "target_subject_id": (semantic_notes or {}).get("target_subject_id", "") if isinstance(semantic_notes, dict) else "",
            "target_subject_reference": target_reference,
            "narrative_edit_contract": ({"version": NARRATIVE_PROPOSED_CONTRACT_VERSION,
                                          "status": "EXPERIMENTAL_PROPOSED_NOT_USER_APPROVED",
                                          "target_identity_min_share": NARRATIVE_PROPOSED_TARGET_SHARE,
                                          "context_max_share": NARRATIVE_PROPOSED_CONTEXT_SHARE,
                                          "unknown_max_share": 0.0,
                                          "strict_fullscreen_vertical": True,
                                          "complete_utterances_required": True,
                                          "semantic_linkage_required": True,
                                          "context_identity_credit": 0.0,
                                          "threshold_policy": "proposed_evaluation_policy_only"}
                                     if _is_narrative_character_edit(options) else None),
            "director_response_source": (semantic_notes or {}).get("director_response_source") if isinstance(semantic_notes, dict) else "",
            "director_response_mode": (semantic_notes or {}).get("director_response_mode") if isinstance(semantic_notes, dict) else "",
            "narrative_target_shot_ids": _narrative_target_shot_ids(semantic_notes, scenes) if _is_narrative_character_edit(options) else [],
            "narrative_context_shot_ids": _narrative_context_shot_ids(semantic_notes, scenes) if _is_narrative_character_edit(options) else [],
            "semantic_blocks": semantic_blocks,
            "semantic_block_capacity_variants": semantic_block_variants,
            "semantic_dialogue_units": [dict(unit) for block in semantic_blocks for unit in (block.get("dialogue_units") or [])],
            "director_sequence": director_sequence,
            "director_sequence_original": director_sequence_original,
            "director_capacity_diagnostics": director_capacity_diagnostics,
            "semantic_director_required": bool(director_sequence.get("block_ids") or
                                                ((options.get("ai_scene_selector") or options.get("semantic_director_v3"))
                                                 and _is_character_edit(options))),
            "target_identity_status": "confirmed" if target_identity_available else "not_available",
            "approved_director_shot_ids": approved_director_shots,
            "director_scene_order": [str(x) for x in ((semantic_notes or {}).get("scene_order") or [])] if isinstance(semantic_notes, dict) else [],
            "semantic_status": semantic_status, "selected_event_ids": [x["id"] for x in arc],
            "warnings": warnings, "segments": segments, "beat_sync": bool(options["beat_sync"]),
            "playback_speed_policy": {"status": "AUTO_PLANNED" if story_playback_speed > 1.0 else "NOT_APPLICABLE",
                                      "speed": round(story_playback_speed, 2),
                                      "source_target_duration": round(story_source_target_duration, 3),
                                      "preserves_dialogue_boundaries": True},
            "sync_mode": sync_profile.get("mode", "none") if options["beat_sync"] else "off",
            "rhythm_confidence": sync_profile.get("confidence", 0.0),
            "crossfade_sync_definition": "beat-aligned at crossfade start; visual blend spans the following overlap" if transition_max else "not applicable",
            "ai_scene_selector": bool(options.get("ai_scene_selector")),
            "ai_recommendations_applied": bool(ai_ranking_applied or
                                               semantic_status in {"ai_semantic", "ai_character"}),
            "semantic_timeline": semantic_timeline,
            "semantic_planning_mode": "block_first" if semantic_mode else "shot_legacy"}
    plan["capacity_audit"] = cinematic_stage6d.capacity_audit(
        scenes=scenes, blocks=semantic_blocks, notes=semantic_notes,
        strict_vertical=strict_vertical_preflight, plan=plan,
        requested_duration=duration, references=["current_planner_run", "source_scene_analysis",
                                                  "strict_vertical_preflight", "semantic_block_variants",
                                                  "semantic_timeline_solver"])
    plan["capacity_audit"]["provenance"] = {"scope": "current_successful_planner_run",
                                              "source": "production_planner",
                                              "text_error_not_used_as_capacity": True}
    return plan


def make_plan(source: Path, source_info: dict, scenes: list[dict], options: dict, music: dict | None, music_analysis: dict | None,
              reason: str, warnings: list[str], ai_notes: dict | None = None, events: list[dict] | None = None,
              cancel=None, progress=None, search_limits=None, job: dict | None = None) -> dict:
    adaptive_story = _is_adaptive_story(options)
    minimum_duration, _maximum_duration = _story_duration_bounds(options)
    source_minimum = minimum_duration if adaptive_story else float(options["duration"])
    if not adaptive_story and float(source_info["duration"]) + 2 / 30 < source_minimum:
        raise InsufficientSuitableFootage(
            f"Insufficient suitable footage for a {int(source_minimum)} second edit: the source is only "
            f"{float(source_info['duration']):.1f} seconds long. Choose a shorter edit or change the edit focus."
        )
    if options.get("product_profile") == STORY_PRODUCT_PROFILE and not events:
        raise InsufficientSuitableFootage("Cinematic Story requires a source-bound dialogue event index.",
                                          diagnostics={"reason": "missing_event_index"})
    if events:
        plan = _make_semantic_plan(source, source_info, scenes, events, options, music, music_analysis, reason, warnings,
                                   ai_notes, cancel=cancel, progress=progress, search_limits=search_limits, job=job)
        # Freeze the finishing decisions only after the actual solver selection.
        profile = editing_profile.build_profile(plan, options, audience_discovery.assess_dialogue)
        if profile is not None:
            plan["editing_profile"] = profile
        if adaptive_story and options.get("caption_render_policy") in {signature_captions.VERSION, signature_captions_v2.VERSION, signature_captions_v21.VERSION}:
            plan["caption_render_policy"] = options["caption_render_policy"]
        if adaptive_story and options.get("profile_editing_policy") == editing_profile.PACING_POLICY:
            plan["narrative_pacing"] = narrative_pacing.report(plan)
        return plan
    duration = float(options["duration"])
    usable = [dict(s) for s in scenes if not s.get("excluded") and float(s.get("duration") or 0) >= 0.65]
    if not usable:
        raise RuntimeError("No usable scenes were found in this video.")
    max_motion = max(float(s.get("motion_intensity") or 0) for s in usable) or 1.0
    max_sharp = max(float(s.get("sharpness") or 0) for s in usable) or 1.0
    for scene in usable:
        scene["selection_score"] = _scene_score(scene, options["atmosphere"], max_motion, max_sharp)
    ai_map = _validated_ai_recommendations(ai_notes, usable)
    if ai_notes and ai_notes.get("status") == "available" and not ai_map:
        warnings.append("AI scene recommendations were invalid or referred to unknown scenes; local selection was used.")
    for scene in usable:
        rec = ai_map.get(str(scene.get("id")))
        scene["ai_score"] = round(float(rec["score"]), 3) if rec else None
        scene["ai_rank"] = rec["rank"] if rec else None
        scene["combined_selection_score"] = round(scene["selection_score"] * 0.4 + (float(rec["score"]) / 100.0) * 0.6, 6) if rec else scene["selection_score"] * 0.4
    usable.sort(key=lambda s: (float(s["combined_selection_score"]), float(s["selection_score"])), reverse=True)
    target_len = INTENSITY[options["effects_intensity"]]
    selected = []
    required_count = max(1, int(math.ceil(duration / target_len)))
    transition = 0.3 if options["smooth_transitions"] and len(usable) > 1 else 0.0
    for scene in usable:
        if any(not (scene["end"] <= x["start"] or scene["start"] >= x["end"]) for x in selected):
            continue
        selected.append(scene)
        estimated = sum(min(float(x["duration"]), target_len + transition) for x in selected) - transition * max(0, len(selected) - 1)
        if len(selected) >= required_count and estimated >= duration:
            break
    if not selected:
        selected = [usable[0]]
    if transition and sum(float(x["duration"]) for x in selected) - transition * (len(selected) - 1) < duration - 0.05:
        transition = 0.0
        warnings.append("Smooth transitions were disabled because their overlap would exceed the available source material.")
    if ai_map and sum(1 for s in selected if s.get("ai_rank") is not None) >= 2:
        selected.sort(key=lambda s: (s.get("ai_rank") if s.get("ai_rank") is not None else 9999, s["start"]))
    else:
        selected.sort(key=lambda s: s["start"])
    sync_profile = _music_sync_profile(music_analysis, float(options["music_start_offset"]), duration, options["effects_intensity"])
    sync_enabled = bool(options["beat_sync"] and music_analysis and sync_profile.get("markers"))
    if options["beat_sync"] and not sync_enabled:
        sync_profile["mode"] = "natural-fallback"
        warnings.append("Music rhythm confidence was too low for beat cuts; natural scene pacing was used.")
    boundaries, references = _choose_boundaries(duration, len(selected), sync_profile if sync_enabled else {"markers": []})
    segments = []
    previous_source_out = 0.0
    previous_scene_start = -1.0
    for index, scene in enumerate(selected):
        speed = 1.0
        if options["speed_ramp"] and options["effects_intensity"] == "strong":
            speed = 1.08 if index % 2 else 0.94
        visible_start, visible_end = boundaries[index], boundaries[index + 1]
        planned_output = (visible_end - visible_start) + (transition if index < len(selected) - 1 else 0.0)
        # A beat can fall slightly inside a detected scene.  Keep the scene
        # identity for selection, but let the source window end at the exact
        # planned boundary; this is what makes a hard cut frame-accurate.
        source_in = float(scene["start"])
        if index and float(scene["start"]) >= previous_scene_start:
            source_in = max(source_in, previous_source_out)
        source_out = min(float(scene["end"]), float(source_info["duration"]), source_in + planned_output * speed)
        output_len = (source_out - source_in) / speed
        if output_len + 0.08 < planned_output:
            warnings.append(f"Source material ended before segment {index + 1}; the edit is shorter than requested.")
        if not segments:
            timeline_in = 0.0
        else:
            previous_end = float(segments[-1]["timeline_out"])
            expected_in = max(0.0, previous_end - transition)
            timeline_in = visible_start if abs(expected_in - visible_start) <= 0.08 else expected_in
        timeline_out = timeline_in + output_len
        reference = references[index] if index > 0 and sync_enabled else None
        crop_center_x = float(scene.get("reframe_center_x") or 0.5)
        crop_center_y = float(scene.get("reframe_center_y") or 0.5)
        segments.append({"source_id": scene["id"], "source_in": round(source_in, 3), "source_out": round(source_out, 3),
                        "timeline_in": round(timeline_in, 3), "timeline_out": round(timeline_out, 3), "playback_speed": speed,
                        "crop": {"mode": "saliency_heuristic" if options["smart_reframe"] else "center",
                                 "smart_reframe": options["smart_reframe"], "reframe_limit": "No face/character detector; local visual-saliency center only",
                                 "center_x": round(crop_center_x, 4), "center_y": round(crop_center_y, 4),
                                 "zoom": 1.05 if options["dynamic_zoom"] else 1.0},
                        "transition": {"type": "crossfade" if transition and index else "hard_cut", "duration": transition if index else 0.0},
                        "effects": {"color_grading": options["color_grading"], "intensity": options["effects_intensity"],
                                    "dynamic_zoom": "time-varying-scale" if options["dynamic_zoom"] else "off",
                                    "speed_ramp": "per-segment-speed-variation" if options["speed_ramp"] else "off"},
                        "music_beat_reference": reference.get("music") if reference else None,
                        "sync_point": round(timeline_in, 3) if reference else None,
                        "sync_point_type": "crossfade_start" if reference and transition else "hard_cut" if reference else "natural",
                        "sync_error_frames": round((timeline_in - float(reference["timeline"])) * 30, 3) if reference else None,
                        "ai_score": scene.get("ai_score"),
                        "selection_reason": f"local={scene['selection_score']}; ai={scene.get('ai_score')}; motion={scene['motion_intensity']}; sharpness={scene['sharpness']}"})
        previous_source_out, previous_scene_start = source_out, float(scene["start"])
    rendered_duration = sum(float(seg["timeline_out"]) - float(seg["timeline_in"]) for seg in segments) - transition * max(0, len(segments) - 1)
    if rendered_duration < duration - 0.5:
        warnings.append("The source did not contain enough distinct usable scenes; the edit is shorter than requested.")
    timeline_duration = _timeline_duration(segments)
    if timeline_duration < duration - DURATION_TOLERANCE:
        capacity = _selection_capacity(selected, options)
        raise InsufficientSuitableFootage(
            f"Insufficient suitable footage for a {int(duration)} second edit: approved, content-compatible "
            f"shots provide about {capacity:.1f} seconds after pacing and music alignment. Choose a shorter edit or change the edit focus."
        )
    total = round(min(timeline_duration, duration), 3)
    capacity_details = _selection_capacity_details(selected, options)
    timeline_diagnostics = {"timeline_version": TIMELINE_VERSION,
                            "approved_candidate_shots": len(usable),
                            "approved_candidate_source_duration": round(sum(float(x.get("duration") or 0) for x in usable), 3),
                            "estimated_selection_capacity": round(capacity_details["capacity"], 3),
                            "estimated_source_capacity": round(capacity_details["source_capacity"], 3),
                            "transition_loss": round(capacity_details["transition_loss"], 3),
                            "dropped_short_shots": capacity_details["dropped_short_shots"],
                            "selected_shots": len(segments),
                            "selected_source_duration": round(sum(float(x.get("source_out") or 0) - float(x.get("source_in") or 0) for x in segments), 3),
                            "planned_duration": total,
                            "playback_speed": sorted({float(x.get("playback_speed") or 1.0) for x in segments})}
    return {"planner_version": PLANNER_VERSION, "source_name": source.name, "source_duration": round(source_info["duration"], 3),
            "track_id": (music or {}).get("track_id", ""), "music_offset": round(float(options["music_start_offset"]), 3),
            "track_title": (music or {}).get("title", "Original Audio" if options["music_source"] == "original_audio" else ""),
            "music_source": options["music_source"],
            "music_duration": round(float((music_analysis or {}).get("duration") or 0), 3), "atmosphere": options["atmosphere"],
            "intensity": options["effects_intensity"], "requested_duration": options["duration"], "total_duration": total,
            "music_segment": {"start": round(float(options["music_start_offset"]), 3), "end": round(float(options["music_start_offset"]) + total, 3)} if music else None,
            "transition_overlap": transition, "selection_reason": reason, "warnings": warnings, "segments": segments,
            "timeline_version": TIMELINE_VERSION, "timeline_diagnostics": timeline_diagnostics,
            "beat_sync": bool(options["beat_sync"]), "sync_mode": sync_profile.get("mode", "none") if options["beat_sync"] else "off",
            "rhythm_confidence": sync_profile.get("confidence", 0.0),
            "crossfade_sync_definition": "beat-aligned at crossfade start; visual blend spans the following overlap" if transition else "not applicable",
            "ai_scene_selector": bool(options.get("ai_scene_selector")),
            "ai_recommendations_applied": bool(ai_map)}


def validate_plan(plan: dict, source_duration: float) -> list[str]:
    if str(plan.get("planner_version", "")).startswith("cinematic-planner-"):
        errors, previous_out = [], 0.0
        segments = plan.get("segments") if isinstance(plan, dict) else None
        if not isinstance(segments, list) or not segments:
            return ["The edit plan has no segments."]
        for i, seg in enumerate(segments):
            try:
                a, b = float(seg["source_in"]), float(seg["source_out"])
                ti, to = float(seg["timeline_in"]), float(seg["timeline_out"])
                speed = float(seg.get("playback_speed") or 1.0)
                trans = _transition_from_segment(seg, i)
            except (KeyError, TypeError, ValueError):
                errors.append(f"Segment {i + 1} has invalid time values.")
                continue
            if not (0 <= a < b <= source_duration + 0.05) or speed <= 0:
                errors.append(f"Segment {i + 1} leaves the source boundaries.")
            approved_start = seg.get("approved_source_start")
            approved_end = seg.get("approved_source_end")
            if approved_start is not None and approved_end is not None:
                try:
                    if a < float(approved_start) - 0.02 or b > float(approved_end) + 0.02:
                        errors.append(f"Segment {i + 1} leaves its approved shot/event boundary.")
                except (TypeError, ValueError):
                    errors.append(f"Segment {i + 1} has invalid approved shot/event boundaries.")
            if to <= ti or ti < -0.01:
                errors.append(f"Segment {i + 1} has an invalid timeline range.")
            if trans > 0.3 + 0.001:
                errors.append(f"Segment {i + 1} has an unsupported transition overlap.")
            if i and ti > previous_out + 0.08:
                errors.append(f"Segment {i + 1} leaves a timeline gap.")
            if i and abs((previous_out - ti) - trans) > 0.08:
                errors.append(f"Segment {i + 1} transition overlap does not match its timeline.")
            span = to - ti
            if abs((b - a) / speed - span) > 0.12:
                errors.append(f"Segment {i + 1} source speed does not match its timeline span.")
            previous_out = to
        if abs(float(plan.get("total_duration") or 0) - _timeline_duration(segments)) > DURATION_TOLERANCE:
            errors.append("Plan duration does not match its rendered timeline after transition overlap.")
        if plan.get("semantic_director_required"):
            semantic_report = cinematic_stage6d.semantic_quality_report(plan)
            errors.extend(f"semantic_{error}" for error in semantic_report.get("errors") or [])
        return errors
    errors, last_out = [], 0.0
    segments = plan.get("segments") if isinstance(plan, dict) else None
    if not isinstance(segments, list) or not segments:
        return ["The edit plan has no segments."]
    for i, seg in enumerate(segments):
        try:
            a, b, ti, to = float(seg["source_in"]), float(seg["source_out"]), float(seg["timeline_in"]), float(seg["timeline_out"])
        except (KeyError, TypeError, ValueError):
            errors.append(f"Segment {i + 1} has invalid time values.")
            continue
        if not (0 <= a < b <= source_duration + 0.05):
            errors.append(f"Segment {i + 1} leaves the source boundaries.")
        if to <= ti or ti < -0.01:
            errors.append(f"Segment {i + 1} has an invalid timeline range.")
        if ti > last_out + 0.4:
            errors.append(f"Segment {i + 1} leaves a timeline gap.")
        last_out = max(last_out, to)
    if abs(float(plan.get("total_duration") or 0) - last_out) > 0.2:
        errors.append("Plan duration does not match its segments.")
    return errors


def validate_duration_contract(plan: dict, music_duration: float | None = None) -> list[str]:
    """Validate duration and music bounds before any FFmpeg process starts."""
    errors = []
    requested, planned, timeline = _duration_fields(plan)
    if abs(planned - timeline) > DURATION_TOLERANCE:
        errors.append("planned_duration_does_not_match_timeline")
    if "requested_duration" in plan and abs(requested - planned) > DURATION_TOLERANCE and not _active_short_draft(plan):
        errors.append("requested_duration_not_reached")
    if str(plan.get("duration_mode") or "fixed").lower() == "adaptive":
        duration_range = plan.get("duration_range") if isinstance(plan.get("duration_range"), dict) else {}
        minimum = float(duration_range.get("min_seconds") or plan.get("duration_min_seconds") or STORY_MIN_DURATION_SECONDS)
        maximum = float(duration_range.get("max_seconds") or plan.get("duration_max_seconds") or STORY_MAX_DURATION_SECONDS)
        if planned < minimum - DURATION_TOLERANCE or planned > maximum + DURATION_TOLERANCE:
            errors.append("adaptive_duration_out_of_range")
        if timeline < minimum - DURATION_TOLERANCE or timeline > maximum + DURATION_TOLERANCE:
            errors.append("adaptive_timeline_out_of_range")
    if music_duration is not None and plan.get("music_segment"):
        try:
            end = float((plan.get("music_segment") or {}).get("end") or 0)
            if end > float(music_duration) + DURATION_TOLERANCE:
                errors.append("music_segment_exceeds_available_duration")
        except (TypeError, ValueError):
            errors.append("music_segment_invalid")
    return errors


def _caption_style(options: dict) -> dict:
    presets = {
        "cinematic": {"anim": "fill", "font": "Poppins ExtraBold", "size": 94, "color": "FFF8EE", "hi": "FFD27A", "key": "FFD27A", "outline": 3, "shadow": True, "per": 4, "upper": False, "pop": 104},
        "aura_phonk": {"anim": "pop", "font": "Anton", "size": 112, "color": "FFFFFF", "hi": "FF4FD8", "key": "FFEF66", "outline": 6, "shadow": True, "per": 3, "upper": True, "pop": 110},
        "dynamic": {"anim": "pop", "font": "Poppins ExtraBold", "size": 98, "color": "FFFFFF", "hi": "61E7FF", "key": "61E7FF", "outline": 5, "shadow": True, "per": 3, "upper": False, "pop": 108},
        "movie_original": {"anim": "none", "font": "Poppins ExtraBold", "size": 78, "color": "FFFFFF", "hi": "FFFFFF", "key": "FFFFFF", "outline": 3, "shadow": True, "per": 5, "upper": False, "pop": 100},
    }
    style = dict(presets.get(options.get("caption_style"), presets["cinematic"]))
    style["size"] = int(options.get("caption_size") or style["size"])
    style["color"] = str(options.get("caption_color") or style["color"])
    style["hi"] = str(options.get("caption_highlight_color") or style["hi"])
    style["key"] = style["hi"]
    if options.get("caption_language") == "ru":
        style["upper"] = False
    return style


def _caption_y(position: str) -> int:
    return {"top": 360, "middle": 1010, "bottom": 1510}.get(position, 1510)


def _caption_render_metadata(plan: dict, options: dict) -> dict:
    policy = plan.get("caption_render_policy")
    if (policy in {signature_captions.VERSION, signature_captions_v2.VERSION, signature_captions_v21.VERSION} and
            options.get("caption_language") == "ru"):
        return {"style": policy, "position": "signature", "render_policy": policy}
    return {"style": options.get("caption_style"), "position": options.get("caption_position") or "bottom",
            "render_policy": signature_captions.LEGACY}


def _build_story_caption_ass(words: list[dict], plan: dict, options: dict) -> str:
    from . import render as caption_render
    caption_render.install_fonts()
    duration = float(plan.get("total_duration") or 0)
    policy = _caption_render_metadata(plan, options)["render_policy"]
    if policy == signature_captions_v21.VERSION:
        font = caption_render._Font.get(signature_captions_v21.FONT)
        return signature_captions_v21.build_ass(words, duration, font.hook_width)
    if policy == signature_captions_v2.VERSION:
        font = caption_render._Font.get(signature_captions_v2.FONT)
        return signature_captions_v2.build_ass(words, duration, font.hook_width)
    if policy == signature_captions.VERSION:
        font = caption_render._Font.get(signature_captions.FONT)
        return signature_captions.build_ass(words, duration, font.hook_width)
    return caption_render.build_ass(
        words, 0.0, duration, "", _caption_style(options),
        [x["w"] for x in words if len(str(x["w"])) >= 6][:3], 300,
        _caption_y(options.get("caption_position")), show_hook=False,
        script="ru" if options.get("caption_language") == "ru" else "")


def _normalise_words(rows: list[dict] | None) -> list[dict]:
    out = []
    for row in rows or []:
        try:
            start = float(row.get("s", row.get("start", row.get("start_time"))))
            end = float(row.get("e", row.get("end", row.get("end_time", start))))
        except (TypeError, ValueError):
            continue
        text = str(row.get("w", row.get("text", row.get("word", row.get("content", "")))) or "").strip()
        if text and end > start:
            item = {"w": text, "s": round(start, 3), "e": round(end, 3),
                    "word_id": str(row.get("word_id") or row.get("id") or ""),
                    "context_end_proven": bool(row.get("context_end_proven")),
                    "context_end": row.get("context_end")}
            for key in ("hypothesis_ids", "conflicting_alternatives"):
                if row.get(key):
                    item[key] = row[key]
            out.append(item)
    return sorted(out, key=lambda x: (x["s"], x["e"]))


def _normalise_timeline_words(rows: list[dict] | None) -> list[dict]:
    out = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        base = _normalise_words([row])
        if not base:
            continue
        item = base[0]
        for key in ("source_segment", "source_s", "source_e", "word_id", "context_end_proven", "context_end"):
            if key in row:
                item[key] = row[key]
        out.append(item)
    return sorted(out, key=lambda x: (x["s"], x["e"]))


def _apply_story_caption_recheck(words: list[dict], plan: dict, options: dict) -> tuple[list[dict], dict]:
    """Apply a bounded, source-bound ASR recheck to captions only.

    The immutable full-source index remains the timestamp and provenance
    authority for Story planning.  A local recheck may replace words inside
    explicitly bounded source ranges when it carries the same source hash,
    audio-track and local-model evidence.  It cannot add timestamps outside
    the selected plan or alter semantic blocks.
    """
    evidence = options.get("_story_caption_recheck")
    if not isinstance(evidence, dict):
        return words, {"status": "NOT_REQUESTED"}
    replacements = evidence.get("replacements") or []
    if not isinstance(replacements, list):
        return words, {"status": "REJECTED", "reason": "replacements_not_a_list"}
    segments = list(plan.get("segments") or [])
    output = []
    applied = []
    for replacement in replacements:
        if not isinstance(replacement, dict):
            continue
        try:
            left = float(replacement["source_start"])
            right = float(replacement["source_end"])
        except (KeyError, TypeError, ValueError):
            continue
        if right <= left:
            continue
        local_words = replacement.get("words") or []
        if not isinstance(local_words, list) or not local_words:
            continue
        kept = []
        for word in words:
            word_left = float(word.get("source_s", word.get("s") or 0))
            word_right = float(word.get("source_e", word.get("e") or 0))
            if word_right <= left or word_left >= right:
                kept.append(word)
        words = kept
        added = 0
        for index, row in enumerate(local_words, 1):
            if not isinstance(row, dict):
                continue
            try:
                word_left = float(row.get("source_s", row.get("s")))
                word_right = float(row.get("source_e", row.get("e")))
            except (TypeError, ValueError):
                continue
            text = str(row.get("w") or "").strip()
            if not text or word_right <= word_left or word_right <= left or word_left >= right:
                continue
            segment = next((segment for segment in segments
                            if float(segment.get("source_out") or 0) > word_left and
                            float(segment.get("source_in") or 0) < word_right), None)
            item = {"w": text, "s": round(word_left, 3), "e": round(word_right, 3),
                    "source_s": round(word_left, 3), "source_e": round(word_right, 3),
                    "word_id": str(row.get("word_id") or f"story-recheck:{left:.3f}:{index:04d}"),
                    "source_bound_recheck": True}
            if segment:
                item["source_segment"] = str(segment.get("source_id") or "")
            output.append(item)
            added += 1
        applied.append({"source_start": round(left, 3), "source_end": round(right, 3),
                        "word_count": added, "reason": replacement.get("reason") or "bounded_local_asr_recheck"})
    output.extend(words)
    output.sort(key=lambda word: (float(word.get("s") or 0), float(word.get("e") or 0), str(word.get("word_id") or "")))
    report = {"status": "APPLIED" if applied else "NOT_APPLIED", "replacements": applied,
              "evidence_version": evidence.get("version"),
              "model": evidence.get("model"), "source_sha256": evidence.get("source_sha256"),
              "canonical_index_sha256": evidence.get("canonical_index_sha256"),
              "paid_ai_calls": int(evidence.get("paid_ai_calls") or 0)}
    return output, report


def _extract_selected_words(source: Path, plan: dict, options: dict, job: dict, existing_words: list[dict], cancel=None) -> tuple[list[dict], str, list[str]]:
    warnings = []
    if options.get("audio_mode") == "music_only":
        return [], "disabled_for_music_only", warnings
    if options.get("caption_mode") == "off" and options.get("audio_mode") == "original_audio":
        return [], "disabled", warnings
    source_info = _probe(source)
    audio_track = _selected_audio_stream(source_info, options)
    # A replay may keep the immutable full-source index in the job's parent
    # analysis directory instead of duplicating it inside a render variant.
    # Honor that explicit provenance before looking for bounded caption caches
    # in the variant directory.
    reference = options.get("_speech_index_reference") if isinstance(options.get("_speech_index_reference"), dict) else {}
    reference_path = Path(str(reference.get("path") or "")) if reference.get("path") else None
    if reference_path and reference_path.is_file():
        reference_data = _json_read(reference_path, None)
        expected_metadata = reference.get("metadata") if isinstance(reference.get("metadata"), dict) else None
        if speech_index.full_source_index_proof(
                reference_data, expected_metadata=expected_metadata,
                coverage_report=_json_read(reference_path.parent / "dialogue-search.json", {})):
            return _canonical_words(reference_data.get("words") or []), "explicit_full_source_speech_index", warnings
    # A compatible complete source-wide index is immutable evidence.  It has
    # priority over the bounded caption cache and is never rebuilt in place.
    context = _speech_job_context(job, source=source, options=options, need_hash=True)
    if context is not None:
        _source_info, _track, _language, metadata = context
        full_found = speech_index.load_full_source_index(
            Path(job.get("dir") or ""), metadata=metadata,
            coverage_report=_json_read(_job_file(job, "dialogue-search.json"), {}))
        if full_found:
            index_path, index_data = full_found
            options["_speech_index_reference"] = _speech_index_reference(
                index_path, index_data, index_data.get("search_scope") or "full_source")
            return _canonical_words(index_data.get("words")), "cached_full_source_speech_index", warnings
    story_asr_ranges = options.get("_story_asr_ranges") if options.get("_force_local_asr_recheck") else None
    if (options.get("edit_mode") == "cinematic_story" and isinstance(story_asr_ranges, list)
            and story_asr_ranges and context is not None):
        try:
            from . import transcribe as transcribe_module
            source_info, audio_track, language, base_metadata = context
            bounded_ranges = []
            for row in story_asr_ranges:
                try:
                    if isinstance(row, dict):
                        left, right = float(row.get("start")), float(row.get("end"))
                    else:
                        left, right = float(row[0]), float(row[1])
                except (TypeError, ValueError, KeyError, IndexError):
                    continue
                if right > left:
                    bounded_ranges.append((max(0.0, left), right))
            bounded_metadata = _story_bounded_asr_metadata(base_metadata, bounded_ranges)
            root = Path(job.get("dir") or "")
            found = speech_index.load_matching_index(root, bounded_metadata)
            if found and found[1].get("status") == "complete":
                index_path, index_data = found
            else:
                existing_index = found[1] if found else None

                def decode(start, end):
                    wav = config.TMP_DIR / f"cinematic-story-asr-{uuid.uuid4().hex}.wav"
                    try:
                        media.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}",
                                   "-t", f"{max(0.1, end - start):.3f}", "-i", str(source),
                                   "-map", f"0:a:{int(audio_track['audio_ordinal'])}", "-vn",
                                   "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)], timeout=300)
                        return media.load_audio(wav)
                    finally:
                        wav.unlink(missing_ok=True)

                index_data = speech_index.build_from_audio(
                    bounded_metadata, source.name, source_info.get("duration", 0), bounded_ranges,
                    decode, lambda pcm, lang: transcribe_module.transcribe(pcm, lang=lang), language,
                    existing_index=existing_index, window_seconds=STORY_BOUNDED_ASR_WINDOW_SECONDS,
                    stride_seconds=STORY_BOUNDED_ASR_STRIDE_SECONDS, cancel=cancel)
                index_data["search_scope"] = "selected_context"
                index_path = speech_index.index_path(root, bounded_metadata["cache_key"])
                speech_index.atomic_write(index_path, index_data)
            if index_data.get("build", {}).get("status") == "complete" and index_data.get("status") == "complete":
                options["_speech_index_reference"] = _speech_index_reference(
                    index_path, index_data, "selected_context")
                return _canonical_words(index_data.get("words")), \
                    "bounded_story_overlap24_canonical_speech_index", warnings
            warnings.append("Bounded Story overlap ASR did not complete; the existing local evidence was retained.")
        except Exception as exc:  # noqa: BLE001 - preserve the local fallback diagnostics
            warnings.append(f"Bounded Story overlap ASR was unavailable: {str(exc)[:180]}")
    # A rebuild/resume with a source-bound speech index must not instantiate
    # the ASR model again merely because the current job did not carry the
    # in-memory reference from the original worker.  The persisted index is
    # immutable source-time evidence; reusing it is local and does not change
    # the AI budget or the ledger.
    if options.get("reuse_cached_dialogue") or job.get("reuse_cached_dialogue"):
        context = _speech_job_context(job, source=source, options=options, need_hash=True)
        if context is not None:
            _source_info, track, _language, metadata = context
            found = speech_index.load_full_source_index(
                Path(job.get("dir") or ""), metadata=metadata,
                coverage_report=_json_read(_job_file(job, "dialogue-search.json"), {}))
            if found:
                index_path, index_data = found
                options["_speech_index_reference"] = {
                    "path": str(index_path), "version": index_data.get("version"),
                    "metadata": index_data.get("metadata") or metadata,
                    "stats": index_data.get("stats") or {},
                    "word_count": len(index_data.get("words") or []),
                    "word_fingerprint": cinematic_stage6e.fingerprint(index_data.get("words") or []),
                    "scene_index_version": "cinematic-scenes-6c",
                }
                return _canonical_words(index_data.get("words")), "cached_canonical_source_speech_index", warnings
    cache_path = _job_file(job, "caption-asr-cache.json")
    cache = _json_read(cache_path, {})
    cache = cache if isinstance(cache, dict) else {}
    source_stat = source.stat()
    cache_meta = cache.get("_meta") if isinstance(cache.get("_meta"), dict) else {}
    cache_entries = cache.get("entries") if isinstance(cache.get("entries"), dict) else {}
    context_seconds = max(1.5, min(8.0, float(options.get("_dialogue_context_seconds") or 1.5)))
    transcribe = None
    asr_provenance = {}
    try:
        from . import transcribe as transcribe_module
        transcribe = transcribe_module
        asr_provenance = transcribe.model_provenance(
            options.get("audio_language") or options.get("caption_language") or "en")
    except Exception as e:  # noqa: BLE001 - the normal ASR error is reported below
        warnings.append(f"Local ASR provenance was unavailable: {str(e)[:160]}")
    language = options.get("audio_language") or options.get("caption_language") or "en"
    expected_meta = {"source_size": int(source_stat.st_size), "source_mtime_ns": int(source_stat.st_mtime_ns),
                     "audio_ordinal": int((audio_track or {}).get("audio_ordinal") or 0),
                     "language": language, "context_seconds": round(context_seconds, 3),
                     "model": asr_provenance, "cache_schema_version": "cinematic-caption-cache-2"}
    cache_valid = all(cache_meta.get(key) == value for key, value in expected_meta.items())
    if options.get("_force_local_asr_recheck"):
        cache_entries = {}
        cache_valid = False
        warnings.append("A non-source-wide Story cache was ignored; the saved source reserve was rechecked with local ASR.")
    if not cache_valid:
        cache_entries = {}
        warnings.append("The persisted ASR cache lacked matching source/track/language/context provenance; selected intervals were refreshed.")
    new_hypotheses = []
    try:
        for index, segment in enumerate(plan.get("segments") or []):
            if cancel and cancel():
                raise Cancelled()
            segment_start, segment_end = float(segment["source_in"]), float(segment["source_out"])
            a = max(0.0, segment_start - context_seconds)
            b = min(float(source_info.get("duration") or segment_end), segment_end + context_seconds)
            key = f"{expected_meta['language']}:{expected_meta['audio_ordinal']}:{a:.3f}:{b:.3f}"
            cached = _normalise_words(cache_entries.get(key)) if cache_valid else []
            if not cached and cache_valid:
                # A bounded cache window may cover several visual cuts. Reuse
                # it for a narrower selected interval only when the cached
                # source range covers the complete requested context window.
                covering = []
                for cached_key, cached_rows in cache_entries.items():
                    parts = str(cached_key).split(":")
                    try:
                        cached_start, cached_end = float(parts[-2]), float(parts[-1])
                    except (TypeError, ValueError):
                        continue
                    if cached_start <= a + 0.001 and cached_end >= b - 0.001:
                        covering.extend(_normalise_words(cached_rows))
                cached = [row for row in _normalise_words(covering)
                          if float(row.get("e") or 0) > a and float(row.get("s") or 0) < b]
            if cached:
                continue
            wav = config.TMP_DIR / f"cinematic-caption-{uuid.uuid4().hex}.wav"
            try:
                if not audio_track:
                    raise ValueError("No selected audio track is available for dialogue ASR.")
                media.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{a:.3f}", "-t", f"{max(0.1, b - a):.3f}",
                           "-i", str(source), "-map", f"0:a:{int(audio_track['audio_ordinal'])}", "-vn", "-ac", "1", "-ar", "16000",
                           "-c:a", "pcm_s16le", str(wav)], timeout=300)
                pcm = media.load_audio(wav)
                local = _normalise_words(transcribe.transcribe(pcm, lang=expected_meta["language"]))
                shifted = [{"w": x["w"], "s": round(a + x["s"], 3), "e": round(min(b, a + x["e"]), 3),
                            "word_id": f"{key}:{idx:04d}"}
                           for idx, x in enumerate(local, 1)
                           if a + x["e"] > a and a + x["s"] < b]
                if shifted and audio_track:
                    last = shifted[-1]
                    tail_start = float(last["e"])
                    tail_duration = max(0.0, b - tail_start)
                    if tail_duration >= 0.55:
                        try:
                            tail = _audio_samples(source, tail_start, tail_duration,
                                                  audio_ordinal=int(audio_track["audio_ordinal"]))
                            tail_vad = _energy_vad_windows(tail, origin=tail_start)
                            active_after = [row for row in tail_vad if float(row.get("end") or 0) > tail_start + 0.05]
                            if not active_after:
                                last["context_end_proven"] = True
                                last["context_end"] = round(b, 3)
                        except Exception:
                            pass
                cache_entries[key] = shifted
                new_hypotheses.append({"window_id": f"caption:{key}", "source_start": round(a, 3),
                                       "source_end": round(b, 3), "words": shifted,
                                       "status": "speech_detected" if shifted else "unverified"})
            except Exception as e:  # noqa: BLE001 - the evidence records an unavailable ASR refresh
                warnings.append(f"ASR was unavailable for selected context {index + 1}: {str(e)[:160]}")
            finally:
                wav.unlink(missing_ok=True)
        # Do not replace the legacy cache when context_seconds changes.  The
        # versioned canonical index below is the new resumable store; the old
        # caption-asr-cache.json remains immutable evidence for migration.
    except Cancelled:
        raise
    except Exception as e:  # noqa: BLE001
        warnings.append(f"Local ASR could not start: {str(e)[:160]}")
    # The legacy window cache remains untouched.  A new versioned index is
    # rebuilt from all provenance-valid windows, so a context expansion
    # replaces the canonical sequence through alignment instead of appending
    # another copy of the old words.
    if not cache_entries and not new_hypotheses:
        return _normalise_words(existing_words), "persisted_words_without_canonical_refresh", warnings
    context = _speech_job_context(job, source=source, options=options, need_hash=True)
    if context is not None:
        source_info, audio_track, language, metadata = context
        full_found = speech_index.load_full_source_index(
            Path(job.get("dir") or ""), metadata=metadata,
            coverage_report=_json_read(_job_file(job, "dialogue-search.json"), {}))
        if full_found:
            index_path, index_data = full_found
            options["_speech_index_reference"] = _speech_index_reference(
                index_path, index_data, index_data.get("search_scope") or "full_source")
            return _canonical_words(index_data.get("words")), "cached_full_source_speech_index", warnings
        hypotheses = _cache_hypotheses(cache_entries, prefix="selected-asr")
        has_new_words = any(hypothesis.get("words") for hypothesis in new_hypotheses)
        if not hypotheses and existing_words and not has_new_words:
            existing = _normalise_words(existing_words)
            if existing:
                hypotheses = [{"window_id": "persisted-canonical", "source_start": existing[0]["s"],
                               "source_end": existing[-1]["e"], "words": existing,
                               "status": "speech_detected"}]
        full_search = _json_read(_job_file(job, "dialogue-search.json"), {})
        if (isinstance(full_search, dict) and full_search.get("version") == "cinematic-dialogue-search-2"
                and full_search.get("metadata") == metadata):
            prior = speech_index.load_full_source_index(
                Path(job["dir"]), metadata=metadata,
                coverage_report=full_search)
            if prior:
                merged = {str(row["window_id"]): row for row in prior[1].get("hypotheses") or []
                          if isinstance(row, dict) and row.get("window_id")}
                merged.update({str(row["window_id"]): row for row in hypotheses if row.get("window_id")})
                hypotheses = list(merged.values())
        index_data = speech_index.build_index(metadata, source.name, source_info.get("duration", 0), hypotheses)
        # This index covers only the approved bounded reserve. It must never
        # be mistaken for source-wide proof on a later rebuild.
        index_data["search_scope"] = "selected_context"
        path = speech_index.index_path(Path(job["dir"]), metadata["cache_key"])
        speech_index.atomic_write(path, index_data)
        canonical = _canonical_words(index_data.get("words"))
        persisted = _normalise_words(existing_words)
        if persisted and not any(float(new_word["e"]) > float(old_word["s"])
                                 and float(old_word["e"]) > float(new_word["s"])
                                 for new_word in canonical for old_word in persisted):
            # A local refresh that produced no words in the requested source
            # span must not erase already supplied speech evidence.  Missing
            # ASR output is not proof of silence.
            return persisted, "persisted_words_preserved_after_unverified_refresh", warnings
        return canonical, "canonical_source_speech_index", warnings
    return _normalise_words(existing_words), "persisted_words_without_canonical_provenance", warnings


def remap_caption_words(words: list[dict], plan: dict) -> list[dict]:
    """Map source word stamps into the final timeline, excluding transition overlap."""
    remapped, seen = [], set()
    segments = list(plan.get("segments") or [])
    source_boundary_tolerance = max(0.01, 2.0 / FPS)
    def span_for(start, end):
        for first, segment in enumerate(segments):
            source_in = float(segment["source_in"])
            source_out = float(segment["source_out"])
            # Word timestamps may lead or trail a frame-quantized montage
            # boundary by a few hundredths.  Match on source overlap rather
            # than word start alone; complete-unit planning extends the source
            # interval to the canonical word bounds, while this keeps legacy
            # plans from dropping a boundary word.
            if end <= source_in + 0.001 or start >= source_out - 0.001:
                continue
            covered = source_out
            last = first
            while covered < end - source_boundary_tolerance and last + 1 < len(segments):
                following = segments[last + 1]
                following_in = float(following["source_in"])
                if following_in > covered + 0.02:
                    break
                last += 1
                covered = max(covered, float(following["source_out"]))
            if end <= covered + source_boundary_tolerance:
                return first, last
        return None

    def map_source_time(value, index):
        segment = segments[index]
        source_in = float(segment["source_in"])
        speed = max(0.01, float(segment.get("playback_speed") or 1.0))
        return float(segment["timeline_in"]) + (float(value) - source_in) / speed

    for word in words:
        start, end = float(word.get("s") or 0), float(word.get("e") or 0)
        text_value = str(word.get("w", word.get("text", "")) or "").strip()
        if not text_value or end <= start:
            continue
        span = span_for(start, end)
        if span is None:
            continue
        first, last = span
        first_segment, last_segment = segments[first], segments[last]
        incoming = float((first_segment.get("transition") or {}).get("duration") or 0.0) if first else 0.0
        outgoing = float((segments[last + 1].get("transition") or {}).get("duration") or 0.0) if last + 1 < len(segments) else 0.0
        lower = float(first_segment["timeline_in"]) + incoming
        upper = float(last_segment["timeline_out"]) - outgoing
        mapped_start = max(lower, map_source_time(start, first))
        mapped_end = min(upper, map_source_time(end, last))
        if mapped_end - mapped_start < 0.02:
            continue
        identity = (text_value.lower(), round(mapped_start, 2))
        if identity in seen:
            continue
        seen.add(identity)
        source_segments = [str(segments[index].get("source_id") or "") for index in range(first, last + 1)]
        remapped.append({"w": text_value, "s": round(mapped_start, 3), "e": round(mapped_end, 3),
                         "word_id": str(word.get("word_id") or ""),
                         "context_end_proven": bool(word.get("context_end_proven")),
                         "context_end": word.get("context_end"),
                         "source_segment": source_segments[0], "source_segments": source_segments,
                         "source_s": round(start, 3), "source_e": round(end, 3),
                         "source_bound_recheck": bool(word.get("source_bound_recheck"))})
    return sorted(remapped, key=lambda x: (x["s"], x["e"]))


def _caption_words_for_mode(words: list[dict], plan: dict, options: dict) -> list[dict]:
    if options.get("caption_mode") in {"off"} or options.get("audio_mode") == "music_only":
        return []
    if options.get("caption_mode") != "key_dialogue":
        return words
    segments = plan.get("segments") or []
    key_ids = {str(x.get("source_id")) for x in segments if x.get("music_phase") in {"hook", "climax", "resolution"}}
    return [word for word in words if str(word.get("source_segment")) in key_ids]


def _caption_display_preserves_profanity(options: dict | None) -> bool:
    value = options if isinstance(options, dict) else {}
    return bool(value.get("edit_mode") == "cinematic_story" and
                value.get("product_profile") == STORY_PRODUCT_PROFILE and
                value.get("caption_display_policy") == "story_preserve_profanity")


def _caption_display_version(options: dict | None) -> str:
    return caption_display.cache_version(
        preserve_profanity=_caption_display_preserves_profanity(options))


def _clean_caption_display_words(words: list[dict], options: dict | None) -> list[dict]:
    value = options if isinstance(options, dict) else {}
    return caption_display.clean_words(
        words,
        language=value.get("caption_language", ""),
        preserve_profanity=_caption_display_preserves_profanity(value),
    )


def _retained_dialogue_words(words: list[dict], plan: dict, options: dict) -> tuple[list[dict], str]:
    """Return the one speech selection shared by audio mixing and captions.

    The source words are already remapped to the final timeline and still carry
    their source segment/time.  That lets the mixer mute unselected source
    audio without making a second ASR decision or retaining deleted dialogue.
    """
    mode = options.get("audio_mode")
    if mode == "music_only":
        return [], "none"
    if mode == "original_audio":
        return list(words), "all_source_audio"
    if mode == "dialogue_music":
        # ASR/VAD decides captions and the music envelope only.  It is never
        # allowed to turn a selected source shot into silence.
        return list(words), "all_source_audio"
    segments = list(plan.get("segments") or [])
    if mode == "dialogue_intro_music":
        first_id = str(segments[0].get("source_id")) if segments else ""
        return [word for word in words if str(word.get("source_segment")) == first_id], "intro_segment_only"
    key_ids = {str(x.get("source_id")) for x in segments if x.get("music_phase") in {"hook", "climax", "resolution"}}
    return [word for word in words if str(word.get("source_segment")) in key_ids], "key_music_phases_only"


def _dialogue_timeline(words: list[dict], plan: dict, options: dict) -> dict:
    retained, selection = _retained_dialogue_words(words, plan, options)
    # Group on the final timeline, not per shot.  Shot boundaries are editing
    # decisions and must not turn one finished sentence into fragments merely
    # because its words happen to cross two approved source shots.
    valid = [word for word in retained if word.get("source_segment") and
             word.get("source_s") is not None and word.get("source_e") is not None]
    phrases = []
    windows = []
    # A montage can put unrelated source moments next to each other.  Keep
    # phrase continuity across a shot boundary only when the source audio is
    # also locally continuous; otherwise a final-timeline gap alone would
    # incorrectly join two different conversations.
    phrase_groups = []
    current_group = []
    for word in valid:
        if current_group:
            previous = current_group[-1]
            source_gap = float(word.get("source_s") or 0) - float(previous.get("source_e") or 0)
            source_changed = str(word.get("source_segment")) != str(previous.get("source_segment"))
            if source_changed and (source_gap < -0.05 or source_gap > SOURCE_DIALOGUE_CONTINUITY_GAP):
                phrase_groups.extend(cinematic_stage6d.build_dialogue_units(current_group, [], gap=0.55))
                current_group = []
        current_group.append(word)
    if current_group:
        phrase_groups.extend(cinematic_stage6d.build_dialogue_units(current_group, [], gap=0.55))
    accepted_word_keys = set()
    dropped_incomplete = 0
    for phrase in phrase_groups:
        phrase_words = list(phrase.get("words") or [])
        # A missing full stop, a short answer, or an ASR confidence issue is
        # not evidence that the source audio is not a real utterance.  Keep
        # every recovered word; ASR/VAD only informs caption grouping and
        # music ducking, never source-audio retention.
        if not phrase_words:
            dropped_incomplete += 1
            continue
        matches = []
        for normalized in phrase_words:
            match = next((word for word in valid
                          if str(word.get("w") or "") == str(normalized.get("w") or "") and
                          abs(float(word.get("s") or 0) - float(normalized.get("s") or 0)) < 0.002 and
                          abs(float(word.get("e") or 0) - float(normalized.get("e") or 0)) < 0.002), None)
            if match:
                matches.append(match)
                accepted_word_keys.add((str(match.get("source_segment") or ""),
                                        round(float(match.get("s") or 0), 3),
                                        round(float(match.get("e") or 0), 3),
                                        str(match.get("w") or "")))
        source_segments = []
        for word in matches:
            source_id = str(word.get("source_segment") or "")
            if source_id and source_id not in source_segments:
                source_segments.append(source_id)
        phrase["source_segments"] = source_segments
        phrase["source_segment"] = source_segments[0] if len(source_segments) == 1 else ""
        phrase["source_s"] = round(min((float(word.get("source_s")) for word in matches), default=phrase["start"]), 3)
        phrase["source_e"] = round(max((float(word.get("source_e")) for word in matches), default=phrase["end"]), 3)
        phrases.append(phrase)
        # The renderer needs source-local windows for each shot, while the
        # phrase/caption remains one canonical cross-shot interval.
        for source_segment in source_segments:
            segment_words = [word for word in matches if str(word.get("source_segment")) == source_segment]
            if not segment_words:
                continue
            windows.append({"start": round(min(float(word["s"]) for word in segment_words), 3),
                            "end": round(max(float(word["e"]) for word in segment_words), 3),
                            "source_segment": source_segment,
                            "source_s": round(min(float(word["source_s"]) for word in segment_words), 3),
                            "source_e": round(max(float(word["source_e"]) for word in segment_words), 3)})
    # The selected semantic variant already carries source-backed completion
    # proof.  Caption ASR is intentionally limited to selected intervals, so
    # rebuilding phrases from that bounded word list can make a complete unit
    # look unfinished merely because its following context was not selected.
    # Restore completion only when every source word is present and the
    # selected source intervals cover the complete semantic unit atomically.
    semantic_units = {str(unit.get("id")): unit for unit in plan.get("semantic_dialogue_units") or []
                      if unit.get("complete")}
    selected_unit_ids = {str(value) for segment in plan.get("segments") or []
                         for value in (segment.get("required_dialogue_unit_ids") or [])}
    selected_ranges = []
    for segment in plan.get("segments") or []:
        try:
            left, right = float(segment["source_in"]), float(segment["source_out"])
        except (KeyError, TypeError, ValueError):
            continue
        if right > left:
            selected_ranges.append((left, right))
    selected_ranges.sort()

    def source_word_key(word):
        try:
            start = float(word.get("source_s", word.get("s")))
            end = float(word.get("source_e", word.get("e")))
        except (AttributeError, TypeError, ValueError):
            return None
        return (str(word.get("w") or "").strip().lower(), round(start, 3), round(end, 3))

    available_word_keys = {key for key in (source_word_key(word) for word in valid) if key}

    def selected_covers(start, end):
        cursor = float(start)
        for left, right in selected_ranges:
            if right <= cursor + 0.001:
                continue
            if left > cursor + 0.05:
                break
            cursor = max(cursor, right)
            if cursor >= float(end) - 0.05:
                return True
        return cursor >= float(end) - 0.05

    for unit_id, unit in semantic_units.items():
        if selected_unit_ids and unit_id not in selected_unit_ids:
            continue
        unit_words = [word for word in unit.get("words") or [] if source_word_key(word)]
        if not unit_words or any(source_word_key(word) not in available_word_keys for word in unit_words):
            continue
        try:
            unit_start, unit_end = float(unit["start"]), float(unit["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if not selected_covers(unit_start, unit_end):
            continue
        candidates = [phrase for phrase in phrases
                      if min(float(phrase.get("source_e") or 0), unit_end) -
                      max(float(phrase.get("source_s") or 0), unit_start) > 0.05]
        if len(candidates) != 1:
            continue
        candidate = candidates[0]
        candidate["complete"] = True
        candidate["boundary_proof"] = "semantic_complete_source_interval"
    retained = [word for word in retained
                if (str(word.get("source_segment") or ""), round(float(word.get("s") or 0), 3),
                    round(float(word.get("e") or 0), 3), str(word.get("w") or "")) in accepted_word_keys]
    intro_end = max((float(word.get("e") or 0) for word in retained), default=0.0) if selection == "intro_segment_only" else 0.0
    return {"version": "cinematic-dialogue-2", "audio_mode": options.get("audio_mode"), "selection": selection,
            "all_source_audio": selection == "all_source_audio", "music_start_after_intro": round(intro_end + 0.12, 3) if intro_end else 0.0,
            "words": retained, "phrases": phrases, "windows": windows,
            "dropped_incomplete_phrases": dropped_incomplete,
            "ducking": cinematic_stage6c.ducking_profile(phrases, float(plan.get("total_duration") or 0),
                                                          options.get("ducking_depth_db", 6), options.get("ducking_attack_ms", 80),
                                                          options.get("ducking_release_ms", 350)) if phrases else {"windows": []}}


def _attach_vad_audio_windows(source: Path, plan: dict, options: dict, dialogue: dict) -> dict:
    """Expand retained ASR intervals to source-audio boundaries using VAD."""
    full_source_audio = options.get("audio_mode") in {"dialogue_music", "original_audio"}
    dialogue["source_audio_policy"] = "full_selected_segment" if full_source_audio else "selected_dialogue_windows"
    dialogue["immutable_source_intervals"] = [
        {"segment_index": index, "source_segment": str(segment.get("source_id") or ""),
         "source_s": round(float(segment.get("source_in") or 0), 3),
         "source_e": round(float(segment.get("source_out") or 0), 3),
         "start": round(float(segment.get("timeline_in") or 0), 3),
         "end": round(float(segment.get("timeline_out") or 0), 3),
         "policy": "full_selected_segment"}
        for index, segment in enumerate(plan.get("segments") or [])
    ] if full_source_audio else []
    source_info = _probe(source)
    selected = _selected_audio_stream(source_info, options)
    if not selected:
        dialogue["audio_windows"] = []
        dialogue["immutable_speech_intervals"] = []
        dialogue["source_audio_verification"] = {"status": "NOT_AVAILABLE", "reason": "selected audio track missing"}
        return dialogue
    ordinal = int(selected.get("audio_ordinal") or 0)
    segment_by_id = {str(row.get("source_id")): row for row in plan.get("segments") or []}
    audio_windows, evidence = [], []
    retained_windows = dialogue.get("audio_windows") or dialogue.get("windows") or []
    for window in retained_windows:
        segment = segment_by_id.get(str(window.get("source_segment") or ""))
        if not segment:
            continue
        source_in = float(segment.get("source_in") or 0)
        source_out = float(segment.get("source_out") or 0)
        focus_start = float(window.get("source_s") or source_in)
        focus_end = float(window.get("source_e") or focus_start)
        vad = _source_vad_window(source, ordinal, source_in, source_out, focus_start, focus_end)
        vad_start, vad_end = float(vad["source_s"]), float(vad["source_e"])
        # VAD is an activity boundary, not a transcription boundary.  Keep
        # every canonical source-time ASR word and union it with the measured
        # VAD interval; a short VAD result must never erase proven speech.
        asr_start = max(source_in, min(source_out, focus_start))
        asr_end = max(source_in, min(source_out, focus_end))
        speech_start = min(vad_start, asr_start)
        speech_end = max(vad_end, asr_end)
        speed = max(0.01, float(segment.get("playback_speed") or 1.0))
        timeline_start = float(segment.get("timeline_in") or 0) + (speech_start - source_in) / speed
        timeline_end = float(segment.get("timeline_in") or 0) + (speech_end - source_in) / speed
        item = {"start": round(max(float(segment.get("timeline_in") or 0), timeline_start), 3),
                "end": round(min(float(segment.get("timeline_out") or timeline_end), timeline_end), 3),
                "source_segment": str(window.get("source_segment") or ""),
                "source_s": round(speech_start, 3), "source_e": round(speech_end, 3),
                "asr_source_s": window.get("source_s"), "asr_source_e": window.get("source_e"),
                "vad": vad, "source_audio_bound": "union_vad_and_canonical_asr_interval"}
        if item["end"] > item["start"]:
            audio_windows.append(item)
            evidence.append(vad)
    dialogue["audio_windows"] = audio_windows
    # This copy is the acceptance contract.  No later AAC/ASR observation may
    # mutate or shrink the set of intervals being verified.
    dialogue["immutable_speech_intervals"] = [dict(item) for item in audio_windows]
    existing_ducking = dialogue.get("ducking") or {}
    dialogue["ducking"] = {
        **existing_ducking,
        "windows": [{"start": item["start"], "end": item["end"]} for item in audio_windows],
        "source": "retained-phrase-ASR-with-source-audio-VAD-boundaries",
    }
    dialogue["source_audio_verification"] = {
        "status": "PASS" if audio_windows else "BLOCKED",
        "track": selected,
        "windows": evidence,
        "method": "selected-source-audio energy VAD plus ASR phrase focus; ASR words do not define the retained interval alone",
    }
    return dialogue


def _story_caption_source_words(words: list[dict], plan: dict) -> list[dict]:
    """Use the same complete-unit ASR words that drove Story planning.

    Caption preparation may otherwise rebuild a bounded cache with a slightly
    different overlap winner.  For Story, the selected complete source units
    are the authoritative source-bound transcript; nearby current-index words
    are retained only when they occupy an otherwise uncovered time span.
    """
    if str(plan.get("semantic_status") or "") != "local_conversation":
        return words
    unit_by_id = {str(unit.get("id")): unit for unit in plan.get("semantic_dialogue_units") or []
                  if unit.get("complete") and unit.get("id")}
    selected_ids = {str(value) for value in (plan.get("semantic_timeline") or {}).get("required_dialogue_unit_ids") or []}
    if not selected_ids:
        selected_ids = {str(value) for segment in plan.get("segments") or []
                        for value in segment.get("required_dialogue_unit_ids") or []}
    selected_units = [unit_by_id[unit_id] for unit_id in selected_ids if unit_id in unit_by_id]
    if not selected_units:
        return words
    selected_words = []
    selected_ranges = []
    for unit in selected_units:
        unit_words = [dict(word) for word in unit.get("words") or [] if isinstance(word, dict)]
        selected_words.extend(unit_words)
        try:
            selected_ranges.append((float(unit.get("start")), float(unit.get("end"))))
        except (TypeError, ValueError):
            pass
    def bounds(word):
        try:
            return float(word.get("s", word.get("source_s"))), float(word.get("e", word.get("source_e")))
        except (AttributeError, TypeError, ValueError):
            return None
    extras = []
    for word in words or []:
        current = bounds(word)
        if not current:
            continue
        inside_unit = any(current[1] > left + 0.001 and current[0] < right - 0.001
                          for left, right in selected_ranges)
        if not inside_unit:
            extras.append(dict(word))
            continue
        overlaps_selected_word = any(
            bounds(selected) and min(current[1], bounds(selected)[1]) - max(current[0], bounds(selected)[0]) > 0.02
            for selected in selected_words)
        if not overlaps_selected_word:
            extras.append(dict(word))
    unique = {}
    for word in selected_words + extras:
        current = bounds(word)
        if not current:
            continue
        key = (speech_index.normalised_text(word.get("w")), round(current[0], 3), round(current[1], 3))
        unique[key] = word
    return sorted(unique.values(), key=lambda row: (float(row.get("s", row.get("source_s", 0)) or 0),
                                                     float(row.get("e", row.get("source_e", 0)) or 0)))


def _write_captions_srt(path: Path, words: list[dict], phrases: list[dict] | None = None):
    if phrases:
        def stamp(value):
            value = max(0.0, float(value))
            h, m, sec = int(value // 3600), int(value % 3600 // 60), value % 60
            return f"{h:02d}:{m:02d}:{sec:06.3f}".replace(".", ",")
        payload = []
        for index, phrase in enumerate(phrases, 1):
            text_value = str(phrase.get("text") or "").strip()
            if not text_value:
                continue
            payload.extend([str(index), f"{stamp(phrase.get('start', 0))} --> {stamp(phrase.get('end', 0))}",
                            text_value, ""])
        path.write_text("\n".join(payload), encoding="utf-8")
        return
    lines, current = [], []
    for word in words:
        if current and (float(word["s"]) - float(current[-1]["e"]) > 0.45 or len(current) >= 8 or str(current[-1]["w"]).endswith((".", "?", "!"))):
            lines.append(current)
            current = []
        current.append(word)
    if current:
        lines.append(current)
    def stamp(value):
        value = max(0.0, float(value))
        h, m, sec = int(value // 3600), int(value % 3600 // 60), value % 60
        return f"{h:02d}:{m:02d}:{sec:06.3f}".replace(".", ",")
    payload = []
    for index, group in enumerate(lines, 1):
        text_value = " ".join(str(x["w"]) for x in group)
        payload.extend([str(index), f"{stamp(group[0]['s'])} --> {stamp(group[-1]['e'])}", text_value, ""])
    path.write_text("\n".join(payload), encoding="utf-8")


def prepare_captions(job: dict, source: Path, plan: dict, options: dict, existing_words: list[dict] | None = None, cancel=None) -> dict:
    canonical_story_words = options.get("_cinematic_story_canonical_words")
    if (options.get("edit_mode") == "cinematic_story" and
            isinstance(canonical_story_words, list) and canonical_story_words):
        # Story planning and captions must consume the same refreshed,
        # source-bound index. Re-running ASR per final visual segment creates
        # short-window winners that can drop context words.
        words = _normalise_words(canonical_story_words)
        source_kind, warnings = "preplanned_canonical_story_speech_index", []
    else:
        words, source_kind, warnings = _extract_selected_words(source, plan, options, job, existing_words or [], cancel=cancel)
    words, recheck_report = _apply_story_caption_recheck(words, plan, options)
    if options.get("edit_mode") == "cinematic_story" and options.get("caption_mode") == "all_dialogue":
        story_words = _story_caption_source_words(words, plan)
        if len(story_words) != len(words) or any(
                str(left.get("w")) != str(right.get("w")) or
                abs(float(left.get("s") or 0) - float(right.get("s") or 0)) > 0.001
                for left, right in zip(story_words, words)):
            words = story_words
            source_kind = f"{source_kind}+selected_complete_story_units"
    if recheck_report.get("status") == "APPLIED":
        source_kind = f"{source_kind}+bounded_story_caption_recheck"
    plan["caption_source_bound_recheck"] = recheck_report
    source_words = remap_caption_words(words, plan)
    dialogue = _dialogue_timeline(source_words, plan, options)
    dialogue = _attach_vad_audio_windows(source, plan, options, dialogue)
    plan["retained_dialogue_timeline"] = dialogue
    raw_caption_words = _caption_words_for_mode(dialogue["words"], plan, options)
    remapped = _clean_caption_display_words(raw_caption_words, options)
    try:
        ass = _build_story_caption_ass(remapped, plan, options)
    except Exception as e:  # noqa: BLE001
        warnings.append(f"Caption ASS generation failed: {str(e)[:160]}")
        ass = ""
    _job_file(job, "captions.ass").write_text(ass, encoding="utf-8")
    _json_write(_job_file(job, "captions-timeline.json"), {"version": "cinematic-captions-3", "mode": options.get("caption_mode"),
                                                            **_caption_render_metadata(plan, options),
                                                            "language": options.get("caption_language"),
                                                            "audio_mode": options.get("audio_mode"), "source": source_kind,
                                                            "source_words": source_words, "words": remapped,
                                                            "display_filter_version": _caption_display_version(options),
                                                            "phrases": dialogue.get("phrases") or [],
                                                            "audio_windows": dialogue.get("audio_windows") or [],
                                                            "retained_dialogue": dialogue,
                                                            "source_bound_recheck": recheck_report,
                                                            "warnings": warnings})
    _json_write(_job_file(job, "captions-timeline-report.json"), {
        "version": "cinematic-captions-report-1",
        "phrase_count": len(dialogue.get("phrases") or []),
        "retained_word_count": len(dialogue.get("words") or []),
        "audio_window_count": len(dialogue.get("audio_windows") or []),
        "max_lines": 2,
        "punctuated_phrase_count": sum(1 for phrase in dialogue.get("phrases") or []
                                        if str(phrase.get("text") or "").rstrip().endswith(tuple(".?!…" "。！？"))),
        "short_fragment_count": sum(1 for phrase in dialogue.get("phrases") or []
                                     if len(str(phrase.get("text") or "").split()) <= 1),
        "speech_duration_seconds": round(sum(max(0.0, float(row.get("end") or 0) - float(row.get("start") or 0))
                                          for row in dialogue.get("audio_windows") or []), 3),
        "target_speech_duration_seconds": [6, 12] if float(plan.get("total_duration") or 0) == 30 else None,
        "source_audio_verification": dialogue.get("source_audio_verification", {}),
        "note": "Mechanical phrase/timing report; readability and human listening acceptance remain separate gates.",
    })
    _write_captions_srt(_job_file(job, "captions.srt"), remapped)
    return {"status": "ready" if remapped or (raw_caption_words and "[Events]" in ass) or options.get("caption_mode") == "off" else "not_available", "mode": options.get("caption_mode"),
            **_caption_render_metadata(plan, options), "language": options.get("caption_language"),
            "source": source_kind, "word_count": len(remapped), "retained_dialogue_words": len(dialogue["words"]), "warnings": warnings,
            "timeline_file": "captions-timeline.json", "ass_file": "captions.ass",
            "srt_file": "captions.srt"}


def _dialogue_boundary_parent_id(value) -> str:
    """Return the immutable scene id for a recovery sub-interval id."""
    return str(value or "").split("::", 1)[0]


def _dialogue_boundary_phrase_bounds(phrase: dict):
    starts, ends = [], []
    for key in ("source_s", "source_start"):
        if phrase.get(key) is not None:
            try:
                starts.append(float(phrase[key]))
            except (TypeError, ValueError):
                pass
    for key in ("source_e", "source_end"):
        if phrase.get(key) is not None:
            try:
                ends.append(float(phrase[key]))
            except (TypeError, ValueError):
                pass
    if starts and ends and max(ends) > min(starts):
        return min(starts), max(ends)
    for word in phrase.get("words") or phrase.get("source_words") or []:
        try:
            starts.append(float(word.get("source_s", word.get("s"))))
            ends.append(float(word.get("source_e", word.get("e"))))
        except (AttributeError, TypeError, ValueError):
            continue
    if starts and ends and max(ends) > min(starts):
        return min(starts), max(ends)
    return None


def _dialogue_boundary_phrase_records(plan: dict) -> list[dict]:
    records = []
    timeline = plan.get("retained_dialogue_timeline") or {}
    for phrase in timeline.get("phrases") or []:
        if phrase.get("complete") is not False:
            continue
        source_ids = [str(value) for value in (phrase.get("source_segments") or []) if value]
        if not source_ids and phrase.get("source_segment"):
            source_ids = [str(phrase.get("source_segment"))]
        bounds = _dialogue_boundary_phrase_bounds(phrase)
        if not source_ids or not bounds or bounds[1] <= bounds[0]:
            continue
        words = phrase.get("words") or phrase.get("source_words") or []
        records.append({"phrase": phrase, "source_ids": source_ids,
                        "start": round(float(bounds[0]), 3), "end": round(float(bounds[1]), 3),
                        "words": words,
                        "text": str(phrase.get("text") or "")[:600]})
    return records


def _dialogue_boundary_bounded_intervals(intervals: dict | None) -> dict:
    """Keep recovery evidence bounded while retaining exact source timestamps."""
    bounded = {}
    count = 0
    for source_id, rows in (intervals or {}).items():
        if count >= DIALOGUE_BOUNDARY_RECOVERY_MAX_DIAGNOSTIC_INTERVALS:
            break
        kept = []
        for row in rows or []:
            if count >= DIALOGUE_BOUNDARY_RECOVERY_MAX_DIAGNOSTIC_INTERVALS:
                break
            if not isinstance(row, dict) or row.get("start") is None or row.get("end") is None:
                continue
            try:
                start, end = float(row["start"]), float(row["end"])
            except (TypeError, ValueError):
                continue
            if end <= start:
                continue
            kept.append({"start": round(start, 3), "end": round(end, 3)})
            count += 1
        if kept:
            bounded[str(source_id)] = kept
    return bounded


def _dialogue_boundary_vad_proof(source: Path, source_info: dict, start: float, end: float,
                                 options: dict, cancel=None) -> dict | None:
    """Prove a local post-utterance pause without treating missing ASR as silence."""
    if end - start < 0.15 or not source.is_file():
        return None
    if cancel and cancel():
        raise Cancelled()
    try:
        safe, evidence = _safe_visual_intervals_from_vad(source, source_info, start, end, options=options)
    except Exception:
        return None
    for left, right in safe or []:
        if float(left) <= start + 0.08 and float(right) - start >= 0.15:
            return {"method": "independent_source_audio_vad",
                    "status": evidence.get("status", "MEASURED"),
                    "safe_interval": {"start": round(float(left), 3), "end": round(float(right), 3)},
                    "evidence": evidence}
    return None


def _dialogue_boundary_mark_vad_completed(plan: dict, source: Path, source_info: dict,
                                          options: dict, bad: list[str], cancel=None) -> list[dict]:
    """Accept only a phrase with an independently measured pause after its words."""
    records = _dialogue_boundary_phrase_records(plan)
    selected = list(plan.get("segments") or [])
    completed = []
    bad_parents = {_dialogue_boundary_parent_id(value) for value in bad}
    for record in records:
        if cancel and cancel():
            raise Cancelled()
        parents = {_dialogue_boundary_parent_id(value) for value in record["source_ids"]}
        # A phrase spanning adjacent shots remains atomic.  It may be
        # accepted only when the selected source intervals cover the complete
        # phrase and the pause is measured after the last shot; a pause in one
        # fragment must never certify the whole phrase.
        if not parents.intersection(bad_parents):
            continue
        coverage = []
        for segment in selected:
            if _dialogue_boundary_parent_id(segment.get("source_id")) not in parents:
                continue
            try:
                segment_start = float(segment["source_in"])
                segment_end = float(segment["source_out"])
            except (KeyError, TypeError, ValueError):
                continue
            if segment_end <= record["start"] + 0.001 or segment_start >= record["end"] - 0.001:
                continue
            coverage.append((max(record["start"], segment_start),
                             min(record["end"], segment_end), segment))
        coverage.sort(key=lambda row: (row[0], row[1]))
        cursor = record["start"]
        tail = None
        for left, right, segment in coverage:
            if left > cursor + 0.05:
                break
            if right > cursor:
                cursor = right
                tail = segment
        if tail is None or cursor < record["end"] - 0.05:
            continue
        try:
            approved_end = float(tail.get("approved_source_end") or tail["source_out"])
        except (KeyError, TypeError, ValueError):
            continue
        proof = _dialogue_boundary_vad_proof(source, source_info, record["end"],
                                             min(approved_end, float(source_info.get("duration") or approved_end)),
                                             options, cancel=cancel)
        if not proof:
            continue
        phrase = record["phrase"]
        phrase["complete"] = True
        phrase["boundary_proof"] = "recovery_vad_pause_after"
        phrase["recovery_boundary_evidence"] = proof
        completed.append({"source_ids": list(record["source_ids"]), "start": record["start"],
                          "end": record["end"], "proof": proof,
                          "coverage_source_ids": [str(row[2].get("source_id") or "") for row in coverage]})
    return completed


def _dialogue_boundary_subtract_intervals(left: float, right: float, blocked: list[dict]) -> list[tuple[float, float]]:
    pieces = [(float(left), float(right))]
    for row in blocked or []:
        try:
            block_left, block_right = float(row["start"]), float(row["end"])
        except (KeyError, TypeError, ValueError):
            continue
        remaining = []
        for piece_left, piece_right in pieces:
            if block_right <= piece_left + 0.001 or block_left >= piece_right - 0.001:
                remaining.append((piece_left, piece_right))
                continue
            if block_left - piece_left >= 0.001:
                remaining.append((piece_left, min(piece_right, block_left)))
            if piece_right - block_right >= 0.001:
                remaining.append((max(piece_left, block_right), piece_right))
        pieces = remaining
    return [(round(a, 3), round(b, 3)) for a, b in pieces if b - a >= 0.65]


def _dialogue_boundary_natural_candidates(source: Path, source_info: dict, plan: dict, options: dict,
                                          bad: list[str], speech_intervals: dict, cancel=None) -> tuple[list[dict], list[str]]:
    candidates, reasons = [], []
    records = _dialogue_boundary_phrase_records(plan)
    bad_parents = {_dialogue_boundary_parent_id(value) for value in bad}
    for segment in plan.get("segments") or []:
        if cancel and cancel():
            raise Cancelled()
        parent = _dialogue_boundary_parent_id(segment.get("source_id"))
        if parent not in bad_parents:
            continue
        try:
            current_start = float(segment["source_in"])
            current_end = float(segment["source_out"])
            approved_start = float(segment.get("approved_source_start") or current_start)
            approved_end = float(segment.get("approved_source_end") or current_end)
        except (KeyError, TypeError, ValueError):
            reasons.append(f"{parent}: selected interval has no bounded source coordinates")
            continue
        for record in records:
            if cancel and cancel():
                raise Cancelled()
            parents = {_dialogue_boundary_parent_id(value) for value in record["source_ids"]}
            if parents != {parent} or record["end"] <= current_end + 0.05:
                continue
            if record["start"] < approved_start - 0.05 or record["end"] > approved_end + 0.05:
                reasons.append(f"{parent}: natural boundary falls outside the approved source interval")
                continue
            proof = None
            if any(bool(word.get("context_end_proven")) for word in record["words"] if isinstance(word, dict)):
                proof = {"method": "persisted_asr_context_end", "status": "PROVEN"}
            else:
                proof = _dialogue_boundary_vad_proof(source, source_info, record["end"], approved_end,
                                                     options, cancel=cancel)
            if not proof:
                reasons.append(f"{parent}: ASR context boundary remains unproven")
                continue
            new_start = max(approved_start, min(current_start, record["start"]))
            new_end = min(approved_end, record["end"])
            if new_end - new_start <= current_end - current_start + 0.05:
                continue
            candidate_id = f"{parent}::boundary-{new_start:.3f}-{new_end:.3f}"
            candidates.append({"id": candidate_id, "parent_shot_id": parent,
                               "source_in": round(new_start, 3), "source_out": round(new_end, 3),
                               "reason": "extend_to_natural_dialogue_boundary", "proof": proof,
                               "complete_intervals": [{"source_ids": [parent], "start": record["start"],
                                                        "end": record["end"], "proof": proof}]})
    return candidates[:DIALOGUE_BOUNDARY_RECOVERY_MAX_CANDIDATES], reasons


def _dialogue_boundary_safe_candidates(source: Path, source_info: dict, plan: dict, options: dict,
                                       bad: list[str], speech_intervals: dict, cancel=None) -> tuple[list[dict], list[str]]:
    candidates, reasons = [], []
    bad_parents = {_dialogue_boundary_parent_id(value) for value in bad}
    for segment in plan.get("segments") or []:
        if cancel and cancel():
            raise Cancelled()
        parent = _dialogue_boundary_parent_id(segment.get("source_id"))
        if parent not in bad_parents:
            continue
        try:
            left = float(segment.get("approved_source_start", segment["source_in"]))
            right = float(segment.get("approved_source_end", segment["source_out"]))
        except (KeyError, TypeError, ValueError):
            reasons.append(f"{parent}: safe sub-interval has no bounded source coordinates")
            continue
        if not source.is_file():
            reasons.append(f"{parent}: source audio is unavailable for an independent safe-interval check")
            continue
        try:
            safe, evidence = _safe_visual_intervals_from_vad(source, source_info, left, right, options=options)
        except Exception as exc:  # noqa: BLE001 - unavailable evidence stays fail-closed
            reasons.append(f"{parent}: VAD check unavailable: {str(exc)[:120]}")
            continue
        blocked = list(speech_intervals.get(str(segment.get("source_id"))) or [])
        blocked.extend(speech_intervals.get(parent) or [])
        for safe_left, safe_right in _dialogue_boundary_subtract_intervals(left, right, blocked):
            if cancel and cancel():
                raise Cancelled()
            candidate_id = f"{parent}::sub-{safe_left:.3f}-{safe_right:.3f}"
            candidates.append({"id": candidate_id, "parent_shot_id": parent,
                               "source_in": safe_left, "source_out": safe_right,
                               "reason": "safe_vad_subinterval_outside_unproven_speech",
                               "proof": {"method": "independent_source_audio_vad", "evidence": evidence}})
    return candidates[:DIALOGUE_BOUNDARY_RECOVERY_MAX_CANDIDATES], reasons


def _dialogue_boundary_planning_inputs(scenes: list[dict], events: list[dict], candidate_rows: list[dict]):
    """Admit only bounded source clones; the original scene index stays immutable."""
    if not candidate_rows:
        return scenes, events, []
    by_id = {str(row.get("id")): row for row in scenes if isinstance(row, dict)}
    clones, additions, seen_ids = [], {}, set()
    for row in candidate_rows[:DIALOGUE_BOUNDARY_RECOVERY_MAX_CANDIDATES]:
        parent_id = str(row.get("parent_shot_id") or "")
        parent = by_id.get(parent_id)
        candidate_id = str(row.get("id") or "")
        if not parent or not candidate_id or candidate_id in by_id or candidate_id in seen_ids:
            continue
        seen_ids.add(candidate_id)
        clone = dict(parent)
        clone["id"] = candidate_id
        clone["start"] = float(row["source_in"])
        clone["end"] = float(row["source_out"])
        clone["duration"] = round(max(0.0, clone["end"] - clone["start"]), 3)
        clone["excluded"] = False
        clone["dialogue_boundary_recovery"] = {key: value for key, value in row.items() if key != "proof"}
        clone["dialogue_boundary_recovery_proof"] = row.get("proof") or {}
        clone["strict_vertical_subsegment"] = "::sub-" in clone["id"]
        clones.append(clone)
        additions.setdefault(parent_id, []).append(clone["id"])
    if not clones:
        return scenes, events, []
    planning_scenes = list(scenes) + clones
    planning_events = []
    for event in events:
        shot_ids = [str(value) for value in (event.get("shot_ids") or [])]
        extra = [clone_id for parent_id, clone_ids in additions.items() if parent_id in shot_ids for clone_id in clone_ids]
        if not extra:
            planning_events.append(event)
            continue
        copied = dict(event)
        copied["shot_ids"] = shot_ids + extra
        planning_events.append(copied)
    return planning_scenes, planning_events, [clone["id"] for clone in clones]


def _dialogue_boundary_plan_diagnostic(plan: dict, bad: list[str], speech_intervals: dict) -> dict:
    selected = []
    for segment in (plan.get("segments") or [])[:DIALOGUE_BOUNDARY_RECOVERY_MAX_DIAGNOSTIC_SEGMENTS]:
        row = {key: segment.get(key) for key in (
            "source_id", "event_id", "semantic_block_id", "required_dialogue_unit_ids",
            "source_in", "source_out", "approved_source_start", "approved_source_end",
            "timeline_in", "timeline_out", "playback_speed", "transition") if key in segment}
        crop = segment.get("crop")
        if isinstance(crop, dict):
            row["crop"] = {key: crop.get(key) for key in (
                "mode", "smart_reframe", "center_x", "center_y", "face_box", "anchor_class", "identity_credited")
                           if key in crop}
        selected.append(row)
    phrases = []
    for record in _dialogue_boundary_phrase_records(plan)[:DIALOGUE_BOUNDARY_RECOVERY_MAX_DIAGNOSTIC_PHRASES]:
        phrase = record["phrase"]
        phrases.append({"source_segments": record["source_ids"], "source_start": record["start"],
                        "source_end": record["end"], "text": record["text"],
                        "complete": phrase.get("complete"), "boundary_proof": phrase.get("boundary_proof"),
                        "word_intervals": [{"source_s": word.get("source_s"), "source_e": word.get("source_e")}
                                           for word in record["words"][:32] if isinstance(word, dict)]})
    requested = float(plan.get("requested_duration") or plan.get("total_duration") or 0)
    timeline = _timeline_duration(plan.get("segments") or [])
    return {"requested_duration": requested, "planned_duration": plan.get("total_duration"),
            "timeline_duration": round(timeline, 3),
            "exact_duration": abs(timeline - requested) <= DURATION_TOLERANCE,
            "strict_vertical_required": bool(plan.get("strict_vertical_required")),
            "source_intervals": selected, "incomplete_phrases": phrases,
            "boundary_intervals": _dialogue_boundary_bounded_intervals(speech_intervals),
            "rejected_source_ids": list(bad),
            "source_interval_count": len(plan.get("segments") or [])}


def _persist_dialogue_boundary_recovery(job: dict, artifact: dict, attempt: dict | None = None):
    try:
        _json_write(_job_file(job, "dialogue-boundary-recovery.json"), artifact)
        if attempt:
            number = int(attempt.get("attempt") or len(artifact.get("attempts") or []))
            _json_write(_job_file(job, f"dialogue-boundary-attempt-{number:02d}.json"), attempt)
    except (KeyError, OSError, TypeError, ValueError):
        # Recovery diagnostics must not turn a bounded planning failure into a
        # different failure, but the normal production job always has a dir.
        return


def _incomplete_dialogue_shot_ids(plan: dict) -> list[str]:
    """Return selected intervals that actually contain an unproven utterance.

    A source shot can contain more than one editorial interval.  Matching only
    the source-id used to make the whole shot look unsafe, even when the
    semantic variant selected a later silent or completed-utterance interval
    from that shot.  Boundary rejection therefore has to use the persisted
    source timestamps as well as the parent-shot identity.
    """
    timeline = plan.get("retained_dialogue_timeline") or {}
    # ``dialogue_music`` retains the complete source audio for every selected
    # interval.  An unproven ASR phrase may still affect caption grouping, but
    # it cannot be cut by the audio policy, so it is not a timeline-recovery
    # blocker.  The phrase remains persisted as incomplete evidence.
    if timeline.get("all_source_audio"):
        return []
    phrases = [phrase for phrase in timeline.get("phrases") or []
               if phrase.get("complete") is False]
    selected = list(plan.get("segments") or [])

    def parent_id(value) -> str:
        return str(value or "").split("::sub-", 1)[0]

    def phrase_bounds(phrase):
        starts, ends = [], []
        for key in ("source_s", "source_start"):
            if phrase.get(key) is not None:
                try:
                    starts.append(float(phrase[key]))
                except (TypeError, ValueError):
                    pass
        for key in ("source_e", "source_end"):
            if phrase.get(key) is not None:
                try:
                    ends.append(float(phrase[key]))
                except (TypeError, ValueError):
                    pass
        if starts and ends and max(ends) > min(starts):
            return min(starts), max(ends)
        words = phrase.get("words") or phrase.get("source_words") or []
        for word in words:
            try:
                starts.append(float(word.get("source_s")))
                ends.append(float(word.get("source_e")))
            except (AttributeError, TypeError, ValueError):
                continue
        if starts and ends and max(ends) > min(starts):
            return min(starts), max(ends)
        return None

    bad = set()
    for segment in selected:
        source_id = str(segment.get("source_id") or "")
        if not source_id:
            continue
        try:
            segment_start = float(segment["source_in"])
            segment_end = float(segment["source_out"])
        except (KeyError, TypeError, ValueError):
            continue
        for phrase in phrases:
            source_ids = phrase.get("source_segments") or []
            if not source_ids and phrase.get("source_segment"):
                source_ids = [phrase.get("source_segment")]
            if not any(parent_id(source_id) == parent_id(value) for value in source_ids if value):
                continue
            bounds = phrase_bounds(phrase)
            # Missing source timestamps are unsafe: retain the fail-closed
            # behaviour when the persisted ASR evidence cannot locate a phrase.
            if bounds is None or min(segment_end, bounds[1]) - max(segment_start, bounds[0]) > 0.05:
                bad.add(source_id)
                break
    return sorted(bad)


def _incomplete_dialogue_speech_intervals(plan: dict) -> dict[str, list[dict]]:
    """Map unproven phrases to source-time intervals that must not be cut."""
    timeline = plan.get("retained_dialogue_timeline") or {}
    intervals: dict[str, list[dict]] = {}
    for phrase in timeline.get("phrases") or []:
        if phrase.get("complete") is not False:
            continue
        source_ids = phrase.get("source_segments") or []
        if not source_ids and phrase.get("source_segment"):
            source_ids = [phrase.get("source_segment")]
        words = phrase.get("words") or phrase.get("source_words") or []
        for source_id in source_ids:
            local_words = [word for word in words if str(word.get("source_segment") or "") == str(source_id)]
            source_start = [float(word.get("source_s")) for word in local_words if word.get("source_s") is not None]
            source_end = [float(word.get("source_e")) for word in local_words if word.get("source_e") is not None]
            start = min(source_start) if source_start else phrase.get("source_start")
            end = max(source_end) if source_end else phrase.get("source_end")
            if start is None or end is None or float(end) <= float(start):
                continue
            intervals.setdefault(str(source_id), []).append({"start": round(float(start), 3),
                                                              "end": round(float(end), 3)})
    return intervals


def _make_plan_with_dialogue_boundaries(source: Path, source_info: dict, scenes: list[dict], options: dict,
                                        music: dict | None, music_analysis: dict | None, reason: str,
                                        warnings: list[str], ai_notes: dict | None, events: list[dict],
                                        job: dict, existing_words: list[dict], cancel=None, progress=None,
                                        search_limits=None) -> tuple[dict, dict]:
    """Build a plan and recover bounded dialogue boundaries before excluding material."""
    started = time.monotonic()
    max_attempts = min(DIALOGUE_BOUNDARY_RECOVERY_MAX_ATTEMPTS,
                       max(1, int(options.get("_dialogue_boundary_max_attempts") or
                                   DIALOGUE_BOUNDARY_RECOVERY_MAX_ATTEMPTS)))
    recovery_seconds = min(DIALOGUE_BOUNDARY_RECOVERY_MAX_SECONDS,
                           max(0.1, float(options.get("_dialogue_boundary_max_seconds") or
                                         DIALOGUE_BOUNDARY_RECOVERY_MAX_SECONDS)))
    # The initial planner has its own bounded SearchBudget.  Do not spend the
    # shorter dialogue-recovery budget while that first plan is still being
    # built; otherwise a large, cached production input can time out before
    # natural-boundary, sub-interval or replacement recovery gets a turn.
    deadline = float("inf")
    worker_memory_baseline = cinematic_stage6d._private_memory_bytes()
    initial_memory_baseline = cinematic_stage6d._private_memory_bytes()
    base_limits = dict(search_limits or _semantic_search_limits())
    memory_admission = load.planner_memory_limits(
        initial_memory_baseline, int(base_limits.get("max_memory_bytes") or config.CINEMATIC_SOLVER_MAX_MEMORY_BYTES))
    if options.get("_enforce_absolute_memory_guard"):
        # The ASR/VAD/model footprint is a resident worker baseline, not a
        # planner allocation.  The old fixed 1.5 GiB process limit compared
        # that baseline directly with the cap and rejected Bullet Train before
        # the first search state was built.  Keep the additional solver cap,
        # but derive the process limit from measured system headroom and the
        # active heavy-job count.
        additional_budget = max(1, int(memory_admission.get("planner_additional_memory_budget_bytes") or 1))
        base_limits["max_memory_bytes"] = min(int(base_limits.get("max_memory_bytes") or additional_budget),
                                               additional_budget)
        base_limits["absolute_memory_limit_bytes"] = memory_admission.get("absolute_process_memory_limit_bytes")
    else:
        base_limits.pop("absolute_memory_limit_bytes", None)
    initial_limits = dict(base_limits)
    initial_limits["memory_baseline_bytes"] = initial_memory_baseline
    recovery_limits = dict(base_limits)
    recovery_limits["wall_clock_seconds"] = recovery_seconds
    recovery_limits["max_memory_bytes"] = min(
        int(recovery_limits.get("max_memory_bytes") or DIALOGUE_BOUNDARY_RECOVERY_MAX_MEMORY_BYTES),
        DIALOGUE_BOUNDARY_RECOVERY_MAX_MEMORY_BYTES,
        max(1, int(memory_admission.get("planner_additional_memory_budget_bytes") or 1)))
    recovery_limits["memory_baseline_bytes"] = initial_memory_baseline
    recovery_memory_baseline = initial_memory_baseline
    resource_accounting = {
        "worker": {"baseline_private_bytes": worker_memory_baseline,
                   "peak_private_bytes": worker_memory_baseline, "delta_private_bytes": 0},
        "asr_vad": {
            "asr_cache_reused": bool(options.get("reuse_cached_dialogue") or options.get("_speech_index_reference")),
            "vad_cache_reused": bool(options.get("_speech_activity_map_reference")),
            "memory_bytes": None,
            "accounting": "resident ASR/VAD allocations are included in the process baseline; component bytes are not isolated",
        },
        "initial_planning": {"baseline_private_bytes": initial_memory_baseline},
        "recovery": {"baseline_private_bytes": initial_memory_baseline},
        "absolute_process_limit_bytes": base_limits.get("absolute_memory_limit_bytes"),
        "memory_admission": memory_admission,
    }
    artifact = {"version": DIALOGUE_BOUNDARY_RECOVERY_VERSION, "status": "RUNNING",
                "max_attempts": max_attempts, "max_seconds": round(recovery_seconds, 3),
                "max_memory_bytes": recovery_limits["max_memory_bytes"], "plan_attempts": 0, "attempts": [],
                "strategy_order": ["natural_boundary", "safe_subinterval", "replacement_scene", "rebuild_with_exclusions"],
                "paid_ai_calls": 0, "note": "Local planning recovery only; no provider request is made.",
                "initial_planning_limits": initial_limits,
                "recovery_limits": recovery_limits,
                "resource_accounting": resource_accounting}
    last_bad = []
    last_plan = None
    last_error = None
    seen_states = set()

    def user_cancelled():
        return bool(cancel and cancel())

    def timed_out():
        return time.monotonic() >= deadline

    def recovery_cancel():
        return user_cancelled() or timed_out()

    def check_resources():
        if user_cancelled():
            raise Cancelled()
        if timed_out():
            artifact.update(status="BLOCKED_RESOURCE_LIMIT", resource_status="DIALOGUE_BOUNDARY_WALL_CLOCK")
            _persist_dialogue_boundary_recovery(job, artifact)
            raise InsufficientSuitableFootage(
                "Dialogue boundary recovery stopped at its time limit before a safe plan was proven.",
                diagnostics={"dialogue_boundary_recovery": artifact, "resource_status": artifact["resource_status"]})
        current = cinematic_stage6d._private_memory_bytes()
        worker = resource_accounting["worker"]
        if current is not None:
            worker["peak_private_bytes"] = max(worker.get("peak_private_bytes") or current, current)
            worker["delta_private_bytes"] = (max(0, current - worker["baseline_private_bytes"])
                                              if worker.get("baseline_private_bytes") is not None else None)
        recovery = resource_accounting["recovery"]
        if current is not None and recovery.get("baseline_private_bytes") is not None:
            recovery["peak_private_bytes"] = max(recovery.get("peak_private_bytes") or current, current)
            recovery["delta_private_bytes"] = max(0, current - recovery["baseline_private_bytes"])
        absolute_limit = recovery_limits.get("absolute_memory_limit_bytes")
        if current is not None and absolute_limit and current > absolute_limit:
            artifact.update(status="BLOCKED_RESOURCE_LIMIT", resource_status="DIALOGUE_BOUNDARY_ABSOLUTE_MEMORY",
                            peak_private_bytes=current)
            _persist_dialogue_boundary_recovery(job, artifact)
            raise InsufficientSuitableFootage(
                "Dialogue boundary recovery stopped at the absolute process memory limit before a safe plan was proven.",
                diagnostics={"dialogue_boundary_recovery": artifact, "resource_status": artifact["resource_status"]})
        if (current is not None and recovery_memory_baseline is not None and
                current - recovery_memory_baseline > recovery_limits["max_memory_bytes"]):
            artifact.update(status="BLOCKED_RESOURCE_LIMIT", resource_status="DIALOGUE_BOUNDARY_MEMORY")
            artifact["peak_private_bytes"] = current
            _persist_dialogue_boundary_recovery(job, artifact)
            raise InsufficientSuitableFootage(
                "Dialogue boundary recovery stopped at its memory limit before a safe plan was proven.",
                diagnostics={"dialogue_boundary_recovery": artifact, "resource_status": artifact["resource_status"]})

    def persist_recovered_captions(plan):
        timeline_path = _job_file(job, "captions-timeline.json")
        timeline = _json_read(timeline_path, {})
        dialogue = plan.get("retained_dialogue_timeline")
        if not isinstance(timeline, dict) or not isinstance(dialogue, dict):
            return
        timeline["phrases"] = dialogue.get("phrases") or []
        timeline["retained_dialogue"] = dialogue
        _json_write(timeline_path, timeline)

    def record_attempt(strategy, status, plan=None, bad=None, speech_intervals=None, **extra):
        candidate_rows = extra.pop("candidate_rows", None)
        record = {"attempt": len(artifact["attempts"]) + 1, "strategy": strategy, "status": status,
                  "elapsed_seconds": round(time.monotonic() - started, 3),
                  "rejected_source_ids": list(bad or []),
                  "boundary_intervals": speech_intervals or {}, **extra}
        if isinstance(candidate_rows, list):
            record["candidate_rows"] = []
            for row in candidate_rows[:DIALOGUE_BOUNDARY_RECOVERY_MAX_CANDIDATES]:
                proof = row.get("proof") if isinstance(row.get("proof"), dict) else {}
                record["candidate_rows"].append({key: row.get(key) for key in (
                    "id", "parent_shot_id", "source_in", "source_out", "reason") if key in row} |
                    {"proof": {key: proof.get(key) for key in ("method", "status", "safe_interval") if key in proof}})
        if isinstance(plan, dict):
            record["plan"] = _dialogue_boundary_plan_diagnostic(plan, bad or [], speech_intervals or {})
        artifact["attempts"].append(record)
        _persist_dialogue_boundary_recovery(job, artifact, record)

    def call_planner(planning_scenes, planning_events, recovery_phase=True):
        nonlocal last_error
        planner_cancel = recovery_cancel if recovery_phase else user_cancelled
        if recovery_phase:
            check_resources()
        elif user_cancelled():
            raise Cancelled()
        artifact["plan_attempts"] += 1
        try:
            _prepare_planning_inputs(planning_scenes, planning_events, options, ai_notes)
            plan = make_plan(source, source_info, planning_scenes, options, music, music_analysis, reason, warnings,
                             ai_notes=ai_notes, events=planning_events, cancel=planner_cancel, progress=progress,
                             search_limits=recovery_limits if recovery_phase else initial_limits, job=job)
            caption_result = prepare_captions(job, source, plan, options, existing_words=existing_words,
                                              cancel=planner_cancel)
        except (cinematic_stage6d.SearchCancelled, Cancelled) as exc:
            if user_cancelled():
                raise Cancelled()
            if recovery_phase and timed_out():
                artifact.update(status="BLOCKED_RESOURCE_LIMIT", resource_status="DIALOGUE_BOUNDARY_WALL_CLOCK")
                _persist_dialogue_boundary_recovery(job, artifact)
                raise InsufficientSuitableFootage(
                    "Dialogue boundary recovery stopped at its time limit before a safe plan was proven.",
                    diagnostics={"dialogue_boundary_recovery": artifact,
                                 "resource_status": artifact["resource_status"]})
            if isinstance(exc, cinematic_stage6d.SearchCancelled):
                current = cinematic_stage6d._private_memory_bytes()
                absolute_limit = initial_limits.get("absolute_memory_limit_bytes")
                if current is not None and absolute_limit and current > absolute_limit:
                    resource_status = "DIALOGUE_BOUNDARY_ABSOLUTE_MEMORY"
                    message = "Dialogue boundary planning stopped at the measured process memory limit before a safe plan was proven."
                else:
                    resource_status = "DIALOGUE_BOUNDARY_SEARCH_LIMIT"
                    message = "Dialogue boundary planning stopped at its bounded search limit before a safe plan was proven."
                artifact.update(status="BLOCKED_RESOURCE_LIMIT", resource_status=resource_status,
                                peak_private_bytes=current)
                _persist_dialogue_boundary_recovery(job, artifact)
                raise InsufficientSuitableFootage(
                    message,
                    diagnostics={"dialogue_boundary_recovery": artifact,
                                 "resource_status": artifact["resource_status"]})
            raise
        except InsufficientSuitableFootage as exc:
            last_error = exc
            raise
        if recovery_phase:
            check_resources()
        elif user_cancelled():
            raise Cancelled()
        plan["captions"] = caption_result
        return plan, caption_result

    # Initial plan is deliberately outside the recovery exception path.  A
    # normal capacity failure here must remain a capacity failure, not become a
    # dialogue-boundary diagnosis.
    initial_started = time.monotonic()
    plan, caption_result = call_planner(scenes, events, recovery_phase=False)
    last_plan = plan
    initial_finished = time.monotonic()
    initial_memory_end = cinematic_stage6d._private_memory_bytes()
    initial_resource = resource_accounting["initial_planning"]
    initial_resource.update({
        "peak_private_bytes": max(initial_memory_baseline or 0, initial_memory_end or 0) if
        initial_memory_baseline is not None or initial_memory_end is not None else None,
        "end_private_bytes": initial_memory_end,
        "delta_private_bytes": (max(0, initial_memory_end - initial_memory_baseline)
                                if initial_memory_end is not None and initial_memory_baseline is not None else None),
        "elapsed_seconds": round(initial_finished - initial_started, 3),
    })
    worker = resource_accounting["worker"]
    for value in (initial_memory_baseline, initial_memory_end):
        if value is not None:
            worker["peak_private_bytes"] = max(worker.get("peak_private_bytes") or value, value)
    worker["delta_private_bytes"] = (max(0, worker["peak_private_bytes"] - worker["baseline_private_bytes"])
                                      if worker.get("peak_private_bytes") is not None and
                                      worker.get("baseline_private_bytes") is not None else None)
    gc_collected = gc.collect()
    # Keep the worker baseline stable across planning and recovery.  GC/model
    # lifetime changes are diagnostic facts; they must not turn resident ASR
    # allocations into a second planner budget.
    recovery_memory_baseline = initial_memory_baseline
    recovery_limits["memory_baseline_bytes"] = recovery_memory_baseline
    resource_accounting["recovery"].update({
        "baseline_private_bytes": recovery_memory_baseline,
        "gc_collected_objects": gc_collected,
        "started_at_elapsed_seconds": round(time.monotonic() - started, 3),
        "peak_private_bytes": recovery_memory_baseline,
        "delta_private_bytes": 0,
    })
    artifact["resource_accounting"] = resource_accounting
    artifact["recovery_memory_baseline_bytes"] = recovery_memory_baseline
    artifact["initial_plan_memory_baseline_bytes"] = initial_memory_baseline
    artifact["initial_plan_peak_private_bytes"] = initial_resource.get("peak_private_bytes")
    artifact["worker_memory_baseline_bytes"] = worker_memory_baseline
    deadline = time.monotonic() + recovery_seconds
    artifact["initial_plan_elapsed_seconds"] = round(time.monotonic() - started, 3)
    artifact["recovery_started_elapsed_seconds"] = round(deadline - recovery_seconds - started, 3)
    last_bad = _incomplete_dialogue_shot_ids(plan)
    initial_completed = []
    if last_bad:
        initial_completed = _dialogue_boundary_mark_vad_completed(
            plan, source, source_info, options, last_bad, cancel=recovery_cancel)
        if initial_completed:
            persist_recovered_captions(plan)
        last_bad = _incomplete_dialogue_shot_ids(plan)
    if not last_bad:
        artifact.update(status="RECOVERED" if initial_completed else "NOT_NEEDED",
                        elapsed_seconds=round(time.monotonic() - started, 3),
                        recovered_strategy="natural_boundary" if initial_completed else None,
                        completed_intervals=initial_completed,
                        peak_private_bytes=cinematic_stage6d._private_memory_bytes())
        _persist_dialogue_boundary_recovery(job, artifact)
        return plan, caption_result

    speech_intervals = _dialogue_boundary_bounded_intervals(
        options.get("_dialogue_boundary_speech_intervals") or {})
    for source_id, rows in _incomplete_dialogue_speech_intervals(plan).items():
        speech_intervals.setdefault(source_id, []).extend(rows)
    speech_intervals = _dialogue_boundary_bounded_intervals(speech_intervals)
    options["_dialogue_boundary_speech_intervals"] = speech_intervals
    record_attempt("initial_plan", "REJECTED", plan, last_bad, speech_intervals,
                   next_action="natural_boundary")
    warnings.append("Dialogue boundary proof rejected source shots " + ", ".join(last_bad) +
                    "; bounded local recovery will try a natural boundary, safe sub-interval, replacement scene and exclusions.")

    for strategy in ("natural_boundary", "safe_subinterval", "replacement_scene"):
        check_resources()
        if artifact["plan_attempts"] >= max_attempts:
            break
        if strategy == "natural_boundary":
            candidate_rows, reasons = _dialogue_boundary_natural_candidates(
                source, source_info, last_plan, options, last_bad, speech_intervals, cancel=recovery_cancel)
        elif strategy == "safe_subinterval":
            candidate_rows, reasons = _dialogue_boundary_safe_candidates(
                source, source_info, last_plan, options, last_bad, speech_intervals, cancel=recovery_cancel)
        else:
            candidate_rows, reasons = [], []
        if not candidate_rows and strategy != "replacement_scene":
            # A missing candidate is a diagnostic result, not a reason to run
            # the same plan again.  Continue to the next distinct strategy.
            record_attempt(strategy, "NOT_AVAILABLE", last_plan, last_bad, speech_intervals,
                           reasons=reasons, next_action="next_strategy", candidate_rows=candidate_rows)
            continue

        excluded = set(str(value) for value in (options.get("_dialogue_boundary_excluded_shot_ids") or []))
        excluded.update(str(value) for value in last_bad)
        excluded.update(_dialogue_boundary_parent_id(value) for value in last_bad)
        excluded.update(str(row.get("parent_shot_id")) for row in candidate_rows if row.get("parent_shot_id"))
        options["_dialogue_boundary_excluded_shot_ids"] = sorted(excluded)
        options["_dialogue_boundary_recovery_candidate_ids"] = [str(row["id"]) for row in candidate_rows]
        planning_scenes, planning_events, admitted_ids = _dialogue_boundary_planning_inputs(
            scenes, events, candidate_rows)
        options["_dialogue_boundary_recovery_candidate_ids"] = admitted_ids
        if strategy == "replacement_scene":
            options.pop("_dialogue_boundary_recovery_candidate_ids", None)
        state = (tuple(sorted(excluded)), tuple(sorted(admitted_ids)), tuple(sorted(last_bad)))
        if state in seen_states:
            record_attempt(strategy, "STOPPED_NO_PROGRESS", last_plan, last_bad, speech_intervals,
                           reasons=["the recovery state and rejected intervals did not change"])
            break
        seen_states.add(state)
        try:
            next_plan, next_caption_result = call_planner(planning_scenes, planning_events)
        except InsufficientSuitableFootage as exc:
            if str(artifact.get("resource_status") or "").startswith("DIALOGUE_BOUNDARY_"):
                raise
            record_attempt(strategy, "PLANNER_BLOCKED", last_plan, last_bad, speech_intervals,
                           reasons=reasons + [str(exc)[:240]], admitted_candidate_ids=admitted_ids,
                           next_action="next_strategy", candidate_rows=candidate_rows)
            continue
        next_bad = _incomplete_dialogue_shot_ids(next_plan)
        completed = []
        if next_bad:
            completed = _dialogue_boundary_mark_vad_completed(
                next_plan, source, source_info, options, next_bad, cancel=recovery_cancel)
            if completed:
                persist_recovered_captions(next_plan)
            next_bad = _incomplete_dialogue_shot_ids(next_plan)
        last_plan, last_bad, caption_result = next_plan, next_bad, next_caption_result
        if not next_bad:
            job["dialogue_boundary_rebuilds"] = len(artifact["attempts"])
            artifact.update(status="RECOVERED", elapsed_seconds=round(time.monotonic() - started, 3),
                            peak_private_bytes=cinematic_stage6d._private_memory_bytes(),
                            recovered_strategy=strategy, recovered_source_ids=admitted_ids,
                            completed_intervals=completed)
            _persist_dialogue_boundary_recovery(job, artifact)
            return next_plan, next_caption_result
        for source_id, rows in _incomplete_dialogue_speech_intervals(next_plan).items():
            speech_intervals.setdefault(source_id, []).extend(rows)
        speech_intervals = _dialogue_boundary_bounded_intervals(speech_intervals)
        options["_dialogue_boundary_speech_intervals"] = speech_intervals
        record_attempt(strategy, "REJECTED", next_plan, next_bad, speech_intervals,
                       reasons=reasons, admitted_candidate_ids=admitted_ids,
                       next_action="next_strategy", candidate_rows=candidate_rows)
        next_state = (tuple(sorted(options.get("_dialogue_boundary_excluded_shot_ids") or [])),
                      tuple(sorted(options.get("_dialogue_boundary_recovery_candidate_ids") or [])),
                      tuple(sorted(next_bad)))
        if next_state == state:
            record_attempt(strategy, "STOPPED_NO_PROGRESS", next_plan, next_bad, speech_intervals,
                           reasons=["the replanned result retained the same rejected intervals"])
            break

    artifact.update(status="BLOCKED", elapsed_seconds=round(time.monotonic() - started, 3),
                    peak_private_bytes=cinematic_stage6d._private_memory_bytes(),
                    final_rejected_source_ids=last_bad)
    _persist_dialogue_boundary_recovery(job, artifact)
    focus = "approved character material" if _is_character_edit(options) else "selected source material"
    message = ("Dialogue boundary integrity could not be proven for the remaining " + focus + ": " +
               ", ".join(last_bad or ["the selected intervals"]) +
               ". Automatic recovery exhausted its bounded local strategies; this is a speech-boundary blocker, "
               "not proof that the source lacks enough material.")
    if last_error and not last_bad:
        message = str(last_error)
    raise InsufficientSuitableFootage(message, diagnostics={
        "dialogue_boundary_recovery": artifact,
        "resource_status": "DIALOGUE_BOUNDARY_RECOVERY_BLOCKED",
    })


def _ensure_stage6e2_activity_map(source: Path, source_info: dict, track: dict, asr_metadata: dict,
                                  canonical_index: dict, options: dict, job: dict, cancel=None) -> tuple[Path, dict] | None:
    """Build/reuse the opt-in neural map before experimental narrative planning."""
    model_path = config.MODELS_DIR / speech_vad.MODEL_FILENAME
    if not model_path.is_file():
        return None
    try:
        vad_config = speech_vad._normalise_config(options.get("_speech_vad_config"))
        model = speech_vad.model_provenance(model_path, vad_config)
        metadata = {"source_sha256": asr_metadata.get("source_sha256", ""),
                    "audio_track_id": speech_index.audio_track_id(track),
                    "canonical_index_key": asr_metadata.get("cache_key", ""),
                    "model": model, "config": vad_config,
                    "algorithm_version": speech_vad.ALGORITHM_VERSION}
        key = speech_vad.cache_key(metadata["source_sha256"], track, metadata["canonical_index_key"], model, vad_config)
        metadata["cache_key"] = key
        root = Path(job.get("dir") or "")
        found = speech_vad.load_matching_map(root, metadata)
        if found and found[1].get("status") == "complete":
            return found
        output = speech_vad.map_path(root, key)
        last_reported = [-1]

        def progress(fraction, state, current, limit):
            mark = int(float(fraction) * 100)
            if mark == last_reported[0]:
                return
            last_reported[0] = mark
            _update(job, stage="Neural speech VAD: source audio", progress=round(0.34 + 0.06 * fraction, 4))

        inference = speech_vad.infer_source(source, int(track.get("audio_ordinal") or 0), source_info["duration"],
                                             model_path, vad_config, cancel=cancel, progress=progress)
        if inference.get("status") == "cancelled":
            raise Cancelled()
        activity_map = speech_vad.build_activity_map(metadata["source_sha256"], track, canonical_index,
                                                     source_info["duration"], inference, model, vad_config,
                                                     metadata["canonical_index_key"])
        activity_map["metadata"] = metadata
        speech_vad.atomic_write(output, activity_map)
        return output, activity_map
    except Cancelled:
        raise
    except (OSError, RuntimeError, ValueError):
        # Experimental evidence is fail-closed.  The caller keeps the
        # NOT_AVAILABLE status rather than silently switching back to RMS.
        return None


def _preplan_dialogue_context(source: Path, scenes: list[dict], options: dict, job: dict,
                              existing_words: list[dict], cancel=None) -> list[dict]:
    """Refresh bounded ASR context for the already-approved candidate reserve."""
    story_recovery = (options.get("edit_mode") == "cinematic_story" and
                      bool(_json_read(_job_file(job, "edit-plan.json"), {}).get("segments")))
    if not ((options.get("semantic_director_v3") and _is_character_edit(options)) or story_recovery):
        return existing_words
    # Never carry a map/index reference from a previous context expansion.
    # The final canonical index below is the only ASR authority for this run.
    for key in ("_speech_index_reference", "_speech_activity_map_reference", "_speech_vad_windows",
                "_non_speech_audio_windows", "_speech_activity_words", "_story_asr_ranges"):
        options.pop(key, None)
    by_id = {str(row.get("id")): row for row in scenes}
    if story_recovery:
        # A saved Story plan is the narrowest source-bound reserve available on
        # a rebuild. Merge contiguous selected ranges so local ASR sees
        # complete phrases crossing visual cuts without transcribing the film.
        saved = _json_read(_job_file(job, "edit-plan.json"), {})
        saved_block_ids = list(dict.fromkeys(
            str(segment.get("semantic_block_id"))
            for segment in saved.get("segments") or []
            if segment.get("semantic_block_id")))
        if saved_block_ids:
            options["_saved_story_block_ids"] = saved_block_ids
        ranges = []
        for segment in saved.get("segments") or []:
            try:
                left, right = float(segment["source_in"]), float(segment["source_out"])
            except (KeyError, TypeError, ValueError):
                continue
            if right > left:
                ranges.append((left, right))
        ranges.sort()
        merged_ranges = []
        for left, right in ranges:
            if merged_ranges and left <= merged_ranges[-1][1] + 0.05:
                merged_ranges[-1] = (merged_ranges[-1][0], max(merged_ranges[-1][1], right))
            else:
                merged_ranges.append((left, right))
        # Keep visual planning ranges for provenance, but feed the ASR a
        # bounded context tail and head so the first/last retained line is
        # not decoded as an isolated fragment.  The refreshed words are
        # clipped back to the original reserve below.
        reserve_context = max(8.0, float(options.get("_dialogue_context_seconds") or 0.0))
        asr_seed_ranges = list(merged_ranges)
        first_left, first_right = asr_seed_ranges[0]
        asr_seed_ranges[0] = (max(0.0, first_left - reserve_context), first_right)
        last_left, last_right = asr_seed_ranges[-1]
        asr_seed_ranges[-1] = (last_left, last_right + reserve_context)
        asr_ranges = _merge_story_asr_ranges(asr_seed_ranges, merge_gap=3.0, max_span=180.0)
        # A long single decoder window is more likely to lose Russian word
        # forms at visual boundaries.  Keep the approved reserve bounded, but
        # let the Story-only refresh use overlapping context windows below.
        options["_story_asr_ranges"] = [
            {"start": round(left, 3), "end": round(right, 3)}
            for left, right in asr_ranges
        ]
        options["_saved_story_source_ranges"] = [
            {"start": round(left, 3), "end": round(right, 3)}
            for left, right in merged_ranges
        ]
        candidates = [{"id": f"story-recovery-{index:03d}", "start": left, "end": right,
                       "duration": right - left, "excluded": False}
                      for index, (left, right) in enumerate(asr_ranges)]
    else:
        notes = job.get("cached_director_notes") if isinstance(job.get("cached_director_notes"), dict) else {}
        ids = set(str(value) for value in (notes.get("approved_shot_ids") or []))
        ids.update(str(value) for value in (notes.get("target_shot_ids") or []))
        ids.update(str(value) for value in (notes.get("context_shot_ids") or []))
        ids.update(str(value) for value in (notes.get("global_candidate_shot_ids") or []))
        ids.update(str(value) for value in (options.get("target_reference_shot_ids") or []))
        cached_vertical = options.get("_cached_strict_vertical_plan")
        if isinstance(cached_vertical, dict):
            ids.update(str(value) for value in (cached_vertical.get("accepted_shot_ids") or []))
            ids.update(str(row.get("source_id")) for row in cached_vertical.get("segments") or [] if row.get("source_id"))
        candidates = [by_id[shot_id] for shot_id in sorted(ids) if shot_id in by_id and not by_id[shot_id].get("excluded")]
    if not candidates:
        return existing_words
    # The cap is deliberately bounded: this is local ASR/VAD preparation for
    # the current technical reserve, never a full-film transcription request.
    # The reserve may include every global candidate plus source intervals
    # needed to prove a saved Director block; truncating it here can turn a
    # finished cross-shot utterance into a false context-boundary failure.
    candidates = candidates[:512]
    fake_plan = {"segments": [{"source_id": row["id"], "source_in": row["start"], "source_out": row["end"],
                                "timeline_in": 0.0, "timeline_out": row["duration"]}
                               for row in candidates]}
    # One bounded conversation window is intentionally given the recognizer's
    # maximum local context. Short visual cuts otherwise change the decoder's
    # result for the same Russian words.
    initial_context = max(8.0, float(options.get("_dialogue_context_seconds") or 1.5))
    refreshed = existing_words
    # A Stage 6E.1 index already represents the full-film/context-expanded
    # canonical source. Do not rebuild it from the older bounded caption cache,
    # which would silently discard most of the 8856-word index.
    context = _speech_job_context(job, source=source, options=options, need_hash=True)
    found_index = None
    if context is not None:
        _source_info, _track, _language, metadata = context
        found_index = speech_index.load_full_source_index(
            Path(job.get("dir") or ""), metadata=metadata,
            coverage_report=_json_read(_job_file(job, "dialogue-search.json"), {}))
    if found_index:
        index_path, canonical_index = found_index
        refreshed = _canonical_words(canonical_index.get("words"))
        metadata = canonical_index.get("metadata") or metadata
        options["_speech_index_reference"] = {
            "path": str(index_path), "version": canonical_index.get("version"),
            "metadata": metadata, "stats": canonical_index.get("stats") or {},
            "word_count": len(canonical_index.get("words") or []),
            "word_fingerprint": cinematic_stage6e.fingerprint(canonical_index.get("words") or []),
            "scene_index_version": "cinematic-scenes-6c",
        }
        if story_recovery:
            options["_story_dialogue_refreshed"] = True
    else:
        if story_recovery:
            options["_force_local_asr_recheck"] = True
        refresh_kinds = []
        for context_seconds in (initial_context,):
            context_options = {**options, "_dialogue_context_seconds": min(8.0, context_seconds)}
            refreshed, _source_kind, _warnings = _extract_selected_words(
                source, fake_plan, context_options, job, refreshed, cancel=cancel)
            refresh_kinds.append(_source_kind)
            units = cinematic_stage6d.build_dialogue_units(refreshed, scenes)
            candidate_ranges = [(float(row.get("start") or 0), float(row.get("end") or 0)) for row in candidates]
            unresolved = [unit for unit in units if not unit.get("complete") and any(
                min(float(unit.get("end") or 0), right) - max(float(unit.get("start") or 0), left) > 0.02
                for left, right in candidate_ranges)]
            if not unresolved or context_seconds >= 8.0:
                break
        if story_recovery and refresh_kinds:
            options["_story_dialogue_refreshed"] = True

    if story_recovery and merged_ranges:
        # A previous Story plan can end just before the next complete source
        # utterance. Do not let that damaged terminal reserve suppress a
        # source-bound continuation discovered in the bounded ASR context.
        # Admit only the first complete unit after the saved tail; unrelated
        # later speech remains outside the recovery reserve.
        reserve_ranges = list(merged_ranges)
        saved_right = max(right for _left, right in merged_ranges)
        refreshed_units = cinematic_stage6d.build_dialogue_units(refreshed, scenes)
        extension = next((unit for unit in refreshed_units
                          if unit.get("complete") and
                          float(unit.get("start") or 0) > saved_right + 0.001 and
                          float(unit.get("start") or 0) <= saved_right + reserve_context), None)
        if extension:
            extension_range = (float(extension.get("start") or 0), float(extension.get("end") or 0))
            if extension_range[1] > extension_range[0]:
                reserve_ranges.append(extension_range)
                options["_story_recovery_extension_range"] = {
                    "start": round(extension_range[0], 3), "end": round(extension_range[1], 3),
                    "text": str(extension.get("text") or ""),
                }
        options["_saved_story_source_ranges"] = [
            {"start": round(left, 3), "end": round(right, 3)}
            for left, right in reserve_ranges
        ]
        # Keep the bounded context words in the canonical analysis so the
        # final admitted unit has a proven boundary. The saved ranges and the
        # explicit extension below still control what can enter the montage;
        # trailing context is not silently treated as selected dialogue.

    # Build/reuse Silero only after the final canonical ASR index is known.
    # Exact metadata matching makes a context-expanded ASR/VAD mismatch fail
    # closed instead of reusing an old activity map.
    if context is not None:
        source_info, track, _language, metadata = context
        found_index = speech_index.load_full_source_index(
            Path(job.get("dir") or ""), metadata=metadata,
            coverage_report=_json_read(_job_file(job, "dialogue-search.json"), {}))
        if found_index:
            index_path, canonical_index = found_index
            options.setdefault("_speech_index_reference", {
                "path": str(index_path), "version": canonical_index.get("version"),
                "metadata": canonical_index.get("metadata") or metadata,
                "stats": canonical_index.get("stats") or {},
                "word_count": len(canonical_index.get("words") or []),
                "word_fingerprint": cinematic_stage6e.fingerprint(canonical_index.get("words") or []),
                "scene_index_version": "cinematic-scenes-6c",
            })
            found = _ensure_stage6e2_activity_map(source, source_info, track, metadata, canonical_index,
                                                   options, job, cancel=cancel)
            if found:
                map_path, activity_map = found
                vad_evidence = activity_map.get("neural_vad_evidence") or {}
                options["_speech_vad_windows"] = list(vad_evidence.get("padded_intervals") or [])
                options["_non_speech_audio_windows"] = [
                    {"start": row.get("start"), "end": row.get("end")}
                    for row in activity_map.get("intervals") or []
                    if row.get("state") == speech_activity.NON_SPEECH_AUDIO]
                options["_speech_activity_map_reference"] = {
                    "path": str(map_path), "version": activity_map.get("version"),
                    "metadata": activity_map.get("metadata") or {},
                    "status": activity_map.get("status"),
                    "map_sha256": speech_vad.sha256(map_path) if Path(map_path).is_file() else "",
                }
    return refreshed


def _prepare_stage6e_narrative_candidates(words: list[dict], scenes: list[dict], events: list[dict],
                                          options: dict, output_dir: Path) -> dict:
    """Persist opt-in narrative-first candidates and widen only the checked pool."""
    if not (options.get("semantic_director_v3") and _is_character_edit(options)):
        return {"status": "NOT_APPLICABLE", "method": "narrative_first_local_asr_saved_index"}
    cached_vertical = options.get("_cached_strict_vertical_plan")
    approved = cached_vertical.get("segments") if isinstance(cached_vertical, dict) else []
    # Stage 6C.5 stores accepted intervals as the immutable technical reserve;
    # the detailed identity/crop rows live in its preflight evidence.  Carry
    # that fact explicitly into the narrative candidate contract, one exact
    # interval at a time.  This is provenance reuse, not a new identity or
    # crop approval; ``segments`` also contains cache-rejected rows, so the
    # immutable accepted-shot list is the authoritative filter.
    if (isinstance(cached_vertical, dict) and cached_vertical.get("source_reference_verified")
            and cached_vertical.get("technical_status", "PASS") == "PASS"):
        accepted_ids = {str(value) for value in (cached_vertical.get("accepted_shot_ids") or [])}
        approved = []
        for row in cached_vertical.get("segments") or []:
            if (not isinstance(row, dict) or not row.get("source_id") or
                    str(row.get("source_id")) not in accepted_ids):
                continue
            item = dict(row)
            item.setdefault("identity_evidence", {
                "status": "confirmed", "source": "stage6c5-cache",
                "source_reference": str(cached_vertical.get("source_reference") or "")})
            item.setdefault("crop_evidence", {
                "status": "confirmed", "source": "stage6c5-cache",
                "source_reference": str(cached_vertical.get("source_reference") or "")})
            approved.append(item)
    report = cinematic_stage6e.narrative_first_candidates(
        words, scenes, events, approved_intervals=approved, context_seconds=8.0)
    activity_ref = options.get("_speech_activity_map_reference")
    if isinstance(activity_ref, dict) and activity_ref.get("path"):
        activity_map = _json_read(Path(str(activity_ref["path"])), {})
        if isinstance(activity_map, dict) and activity_map.get("version") == speech_vad.MAP_VERSION:
            report = cinematic_stage6e.speech_activity_candidate_pool(
                words, scenes, events, activity_map, approved_intervals=approved, context_seconds=8.0)
            report["speech_activity_map"] = {
                "path": str(activity_ref["path"]), "version": activity_map.get("version"),
                "metadata": activity_map.get("metadata") or {},
                "stats": activity_map.get("stats") or {},
            }
    asr_reference = options.get("_speech_index_reference") if isinstance(options.get("_speech_index_reference"), dict) else {}
    vad_reference = options.get("_speech_activity_map_reference") if isinstance(options.get("_speech_activity_map_reference"), dict) else {}
    if not vad_reference:
        vad_reference = {"status": "NOT_AVAILABLE", "version": speech_vad.MAP_VERSION}
    provenance = cinematic_stage6e.semantic_provenance(
        source_sha256=str((asr_reference.get("metadata") or {}).get("source_sha256") or ""),
        asr_reference=asr_reference, vad_reference=vad_reference, scenes=scenes, events=events)
    report["provenance"] = provenance
    options["_stage6e_semantic_provenance"] = provenance
    _json_write(output_dir / "stage6e-narrative-candidates.json", report)
    # Only exact intervals that already carry both strict identity and crop
    # proof may enter the preflight reserve.  The report still retains the
    # full source-backed visual context, but unconfirmed context must not turn
    # into hundreds of fresh ffmpeg crop checks or a Director approval.
    proven_visual = [
        row
        for candidate in report.get("candidates") or []
        for row in candidate.get("visual_candidates") or []
        if row.get("source_id")
        and row.get("identity_status") == "confirmed"
        and row.get("vertical_crop_status") == "confirmed"
    ]
    candidate_ids = sorted({str(row.get("source_id") or "") for row in proven_visual})
    options["_stage6e_narrative_candidate_ids"] = candidate_ids
    options["_stage6e_narrative_intervals"] = [
        {"source_id": str(row.get("source_id") or ""),
         "source_in": float(row.get("source_in") or 0),
         "source_out": float(row.get("source_out") or 0)}
        for row in proven_visual
        if row.get("source_id") and float(row.get("source_out") or 0) > float(row.get("source_in") or 0)
    ]
    if options.get("speech_activity_mode") == "speech_specific":
        # ASR is positive evidence only.  Missing words stay uncertain inside
        # _safe_visual_intervals_from_vad and cannot become silent capacity.
        options["_speech_activity_words"] = list(words or [])
    return report


def _ffmpeg_cancel(cmd: list[str], cancel=None):
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", creationflags=_NO_WINDOW)
    while proc.poll() is None:
        if cancel and cancel():
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise Cancelled()
        time.sleep(0.15)
    stderr = proc.stderr.read()[-3000:]
    if proc.stdout:
        proc.stdout.close()
    if proc.stderr:
        proc.stderr.close()
    if proc.returncode:
        raise RuntimeError(f"FFmpeg render failed: {stderr[-1200:]}")


def _ffmpeg_supports_filter_complex_script() -> bool:
    """Detect the graph-file option while keeping old local FFmpeg usable."""
    global _FILTER_COMPLEX_SCRIPT_SUPPORT
    if _FILTER_COMPLEX_SCRIPT_SUPPORT is not None:
        return bool(_FILTER_COMPLEX_SCRIPT_SUPPORT)
    try:
        completed = subprocess.run(["ffmpeg", "-hide_banner", "-h", "full"],
                                   capture_output=True, text=True, encoding="utf-8",
                                   errors="replace", timeout=20,
                                   creationflags=_NO_WINDOW, check=False)
        help_text = f"{completed.stdout}\n{completed.stderr}".lower()
        _FILTER_COMPLEX_SCRIPT_SUPPORT = "filter_complex_script" in help_text
    except (OSError, subprocess.SubprocessError):
        _FILTER_COMPLEX_SCRIPT_SUPPORT = False
    return bool(_FILTER_COMPLEX_SCRIPT_SUPPORT)


def _inline_filter_graph_fits(command: list[str], filter_graph: str, limit: int = 32767) -> bool:
    """Keep inline FFmpeg graphs below the Windows command-line ceiling.

    The graph is checked before the output codec/metadata arguments are
    appended.  Reserve space for that tail and Windows quoting so a command
    which looks safe at this point cannot fail later with WinError 206.
    """
    return sum(len(str(arg)) + 1 for arg in command) + len(filter_graph) + 1024 <= limit


def _segment_frame_counts(segments: list[dict], total_frames: int | None) -> list[int]:
    """Use saved frame accounting only when it agrees with the edit clock.

    Some persisted semantic plans contain a stale per-segment value while
    their source/timeline intervals and aggregate frame contract are valid.
    Falling back to the timeline preserves the saved intervals and avoids
    truncating an otherwise renderable Story during a compatibility replay.
    """
    expected = [max(1, int(round((float(row["timeline_out"]) - float(row["timeline_in"])) * FPS)))
                for row in segments]
    stored = []
    for row in segments:
        try:
            value = int(row.get("output_duration_frames") or 0)
        except (TypeError, ValueError, OverflowError):
            value = 0
        stored.append(value)
    if (total_frames and len(stored) == len(expected) and all(value >= 1 for value in stored)
            and sum(stored) == total_frames
            and all(abs(saved - clock) <= 1 for saved, clock in zip(stored, expected))):
        return stored
    return expected


_audio_samples = cinematic_audio.samples
_speed_adjusted_audio_samples = cinematic_audio.speed_adjusted_samples
_audio_stereo_samples = cinematic_audio.stereo_samples
_energy_vad_windows = cinematic_audio.energy_vad_windows


def _source_vad_window(source: Path, audio_ordinal: int, source_start: float, source_end: float,
                       focus_start: float, focus_end: float) -> dict:
    context = 0.75
    decode_start = max(source_start, focus_start - context)
    decode_end = min(source_end, focus_end + context)
    samples = _audio_samples(source, decode_start, max(0.05, decode_end - decode_start), audio_ordinal=audio_ordinal)
    candidates = _energy_vad_windows(samples, origin=decode_start)
    overlapping = [row for row in candidates if float(row["end"]) > focus_start - 0.05 and
                   float(row["start"]) < focus_end + 0.05]
    if overlapping:
        return {"status": "PASS", "method": "energy_vad_source_audio",
                "source_s": round(max(source_start, min(row["start"] for row in overlapping)), 3),
                "source_e": round(min(source_end, max(row["end"] for row in overlapping)), 3),
                "candidate_count": len(candidates), "selected_count": len(overlapping)}
    return {"status": "FALLBACK_ASR_INTERVAL", "method": "energy_vad_source_audio",
            "source_s": round(max(source_start, focus_start), 3),
            "source_e": round(min(source_end, focus_end), 3),
            "candidate_count": len(candidates), "selected_count": 0}


_audio_metrics = cinematic_audio.metrics
_true_peak_metrics = cinematic_audio.true_peak_metrics
_loudness_metrics = cinematic_audio.loudness_metrics
_audio_window_metrics = cinematic_audio.window_metrics
_signal_correlation = cinematic_audio.signal_correlation
_bounded_signal_alignment = cinematic_audio.bounded_signal_alignment


def _verify_source_audio_preservation(source: Path, dialogue_component: Path, plan: dict,
                                      options: dict, audio_ordinal: int,
                                      reference_component: Path | None = None) -> dict:
    """Compare each selected source segment with the processed speech component.

    This is a preservation check, not an intelligibility claim: the source
    interval is decoded on the selected MKV track, aligned to the corresponding
    component interval, and checked for signal and temporal similarity.
    """
    dialogue = plan.get("retained_dialogue_timeline") or {}
    if dialogue.get("source_audio_policy") != "full_selected_segment":
        return {"status": "NOT_APPLICABLE", "reason": "audio mode does not require full selected segments"}
    reference = reference_component or dialogue_component
    if not source.is_file() or not reference.is_file():
        return {"status": "NOT_AVAILABLE", "reason": "source or dialogue component is missing"}
    rows = []
    try:
        for index, segment in enumerate(plan.get("segments") or []):
            source_start = float(segment.get("source_in") or 0)
            source_duration = max(0.02, float(segment.get("source_out") or 0) - source_start)
            timeline_start = float(segment.get("timeline_in") or 0)
            timeline_duration = max(0.02, float(segment.get("timeline_out") or 0) - timeline_start)
            playback_speed = max(0.01, float(segment.get("playback_speed") or 1.0))
            raw_source_samples = _audio_samples(source, source_start, source_duration, audio_ordinal=audio_ordinal)
            source_samples = (_speed_adjusted_audio_samples(
                source, source_start, source_duration, playback_speed, audio_ordinal=audio_ordinal)
                if abs(playback_speed - 1.0) >= 1e-6 else raw_source_samples)
            processed_samples = _audio_samples(reference, timeline_start, timeline_duration)
            if min(len(source_samples), len(processed_samples)) < 160:
                rows.append({"segment_index": index, "source_segment": str(segment.get("source_id") or ""),
                             "status": "NOT_ENOUGH_SAMPLES", "source_samples": len(source_samples),
                             "processed_samples": len(processed_samples)})
                continue
            x = source_samples.astype(np.float64) - float(np.mean(source_samples))
            y = processed_samples.astype(np.float64) - float(np.mean(processed_samples))
            source_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
            raw_source_rms = float(np.sqrt(np.mean((raw_source_samples.astype(np.float64) -
                                                    float(np.mean(raw_source_samples))) ** 2) + 1e-12))
            processed_rms = float(np.sqrt(np.mean(y * y) + 1e-12))
            alignment = _bounded_signal_alignment(source_samples, processed_samples)
            source_silent = raw_source_rms < 1e-4
            overlap_ok = alignment["overlap_fraction"] >= 0.90
            correlation_ok = alignment["aligned_correlation"] >= 0.02
            sync_ok = alignment["sync_status"] == "PASS"
            preserved = source_silent or (processed_rms >= 1e-5 and overlap_ok and correlation_ok and sync_ok)
            reason = None
            if not preserved:
                reason = ("source_audio_sync_offset_exceeds_tolerance" if not sync_ok else
                          "source_audio_overlap_below_threshold" if not overlap_ok else
                          "source_audio_signal_correlation_below_threshold")
            rows.append({"segment_index": index, "source_segment": str(segment.get("source_id") or ""),
                         "source_s": round(source_start, 3), "source_e": round(source_start + source_duration, 3),
                         "timeline_s": round(timeline_start, 3),
                         "timeline_e": round(timeline_start + timeline_duration, 3),
                         "source_rms": round(raw_source_rms, 6),
                         "comparison_source_rms": round(source_rms, 6),
                         "processed_rms": round(processed_rms, 6),
                         "processed_to_source_rms": round(processed_rms / max(source_rms, 1e-9), 4),
                         "playback_speed": round(playback_speed, 5),
                         "source_time_scaled_for_comparison": abs(playback_speed - 1.0) >= 1e-6,
                         "comparison_source_duration": round(len(source_samples) / cinematic_audio.SAMPLE_RATE, 4),
                         "normalized_correlation": alignment["direct_correlation"],
                         "aligned_correlation": alignment["aligned_correlation"],
                         "alignment_lag_samples": alignment["alignment_lag_samples"],
                         "alignment_lag_ms": alignment["alignment_lag_ms"],
                         "alignment_applied": alignment["alignment_applied"],
                         "overlap_samples": alignment["overlap_samples"],
                         "overlap_fraction": alignment["overlap_fraction"],
                         "sync_status": alignment["sync_status"],
                         "source_silent": source_silent, "reason": reason,
                         "status": "PASS" if preserved else "FAIL"})
        measured = [row for row in rows if row.get("status") in {"PASS", "FAIL"}]
        return {"status": "PASS" if measured and all(row.get("status") == "PASS" for row in measured) else "FAIL",
                "method": "decoded-selected-MKV-track-vs-raw-selected-audio-component-bounded-alignment",
                "audio_ordinal": int(audio_ordinal), "expected_segments": len(plan.get("segments") or []),
                "checked_segments": len(measured), "segments": rows,
                "immutable_source_intervals": dialogue.get("immutable_source_intervals") or [],
                "reference_component": reference.name,
                "alignment_policy": {"max_shift_ms": 120.0, "sync_tolerance_ms": 20.0,
                                      "minimum_overlap_fraction": 0.90, "minimum_correlation": 0.02}}
    except Exception as exc:  # noqa: BLE001
        return {"status": "NOT_AVAILABLE", "method": "decoded-selected-MKV-track-vs-raw-selected-audio-component-bounded-alignment",
                "error": str(exc)[:240], "segments": rows}


def _verify_final_audio_presence(final_output: Path, dialogue_component: Path,
                                 windows: list[dict], asr_words: list[dict] | None = None,
                                 music_only_reference: Path | None = None) -> dict:
    """Verify dialogue in the decoded final mix against the rendered speech component.

    RMS, LUFS and an audio stream are deliberately insufficient here.  The
    component and final AAC are decoded at the same rate, then each retained
    timeline window is checked for normalized signal similarity and energy.
    When available, the graph also supplies a music-only reference passed
    through the same final normalizer.  The difference between that reference
    and the decoded AAC is additional evidence that the final program contains
    the speech contribution; it is never used to shorten the immutable window
    list.
    """
    if not final_output.is_file() or not dialogue_component.is_file():
        return {"status": "NOT_AVAILABLE", "reason": "final output or dialogue component is missing",
                "method": "decoded-final-vs-same-graph-dialogue-component"}
    if not windows:
        return {"status": "NOT_APPLICABLE", "reason": "no retained dialogue windows",
                "method": "decoded-final-vs-same-graph-dialogue-component"}
    try:
        final = _audio_stereo_samples(final_output)
        stem = _audio_stereo_samples(dialogue_component)
        reference = (_audio_stereo_samples(music_only_reference)
                     if music_only_reference and music_only_reference.is_file() else None)
        asr_words = asr_words or []
        rows = []
        for window in windows:
            start = max(0.0, float(window.get("start") or 0))
            end = max(start, float(window.get("end") or 0))
            a = int(round(start * 8000))
            b = int(round(end * 8000))
            count = min(len(final) - a, len(stem) - a,
                        len(reference) - a if reference is not None else len(final) - a)
            if count < 1600:
                rows.append({"start": round(start, 3), "end": round(end, 3), "status": "NOT_ENOUGH_SAMPLES"})
                continue
            x = stem[a:a + count].astype(np.float64).reshape(-1)
            y = final[a:a + count].astype(np.float64).reshape(-1)
            x -= float(np.mean(x))
            y -= float(np.mean(y))
            x_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
            y_rms = float(np.sqrt(np.mean(y * y) + 1e-12))
            denom = float(np.linalg.norm(x) * np.linalg.norm(y))
            correlation = float(np.dot(x, y) / denom) if denom > 1e-9 else 0.0
            asr_count = sum(1 for word in asr_words
                            if float(word.get("e") or 0) > start and float(word.get("s") or 0) < end)
            reference_rms = None
            final_minus_music_rms = None
            final_minus_music_ratio = None
            reference_signal = False
            if reference is not None:
                ref = reference[a:a + count].astype(np.float64).reshape(-1)
                ref -= float(np.mean(ref))
                reference_rms = float(np.sqrt(np.mean(ref * ref) + 1e-12))
                difference = y - ref
                final_minus_music_rms = float(np.sqrt(np.mean(difference * difference) + 1e-12))
                final_minus_music_ratio = final_minus_music_rms / max(reference_rms, 1e-6)
                # The reference uses the same music input and final normalizer;
                # a codec residual alone is not enough.  Require a material
                # difference relative to the decoded music-only reference.
                reference_signal = final_minus_music_rms >= max(0.006, x_rms * 0.12)
            signal_match = correlation >= 0.12
            status = "PASS" if x_rms >= 1e-4 and y_rms >= 1e-5 and (
                signal_match or asr_count > 0 or reference_signal) else "FAIL"
            rows.append({"start": round(start, 3), "end": round(end, 3),
                         "dialogue_rms": round(x_rms, 6), "final_rms": round(y_rms, 6),
                         "final_to_dialogue_rms": round(y_rms / max(x_rms, 1e-9), 4),
                         "normalized_correlation": round(correlation, 4),
                         "final_asr_word_count": asr_count,
                         "music_only_reference_rms": round(reference_rms, 6) if reference_rms is not None else None,
                         "final_minus_music_rms": round(final_minus_music_rms, 6) if final_minus_music_rms is not None else None,
                         "final_minus_music_ratio": round(final_minus_music_ratio, 4) if final_minus_music_ratio is not None else None,
                         "music_only_reference_signal": reference_signal,
                         "status": status})
        measured = [row for row in rows if row.get("status") in {"PASS", "FAIL"}]
        passed = [row for row in measured if row.get("status") == "PASS"]
        unsupported = [row for row in measured if row.get("final_asr_word_count", 0) <= 0]
        # Final ASR is supplementary timing evidence.  It must not decide
        # whether source speech is retained, because an ASR miss is not proof
        # that the decoded AAC signal is silent.
        minimum_passed = len(measured)
        status = "PASS" if measured and len(passed) == minimum_passed else "FAIL"
        return {"status": status, "method": "decoded-final-vs-same-graph-dialogue-component-plus-same-graph-music-reference-and-final-asr",
                "sample_rate": 8000, "windows": rows, "checked_windows": len(measured),
                "passed_windows": len(passed),
                "asr_word_count": len(asr_words),
                "minimum_passed_windows": minimum_passed,
                 "unsupported_windows": [row for row in measured if row.get("status") != "PASS"],
                 "asr_unconfirmed_windows": unsupported,
                 "asr_evidence": "supplementary_only",
                 "music_only_reference": str(music_only_reference.name) if music_only_reference and music_only_reference.is_file() else "NOT_AVAILABLE",
                 "note": "Signal comparison, same-graph music-only residual and local final-ASR timing are combined mechanical evidence; this is not a human listening judgement."}
    except Exception as exc:  # noqa: BLE001
        return {"status": "NOT_AVAILABLE", "method": "decoded-final-vs-same-graph-dialogue-component",
                "error": str(exc)[:240]}


def _final_audio_asr(path: Path, language: str) -> dict:
    """Run a supplementary local ASR pass over the decoded final audio."""
    if not path or not path.is_file() or not language:
        return {"status": "NOT_AVAILABLE", "reason": "final audio or language is missing",
                "method": "local-asr-on-decoded-final-audio"}
    wav = config.TMP_DIR / f"cinematic-final-asr-{uuid.uuid4().hex}.wav"
    try:
        from . import transcribe
        media.run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000",
                   "-c:a", "pcm_s16le", str(wav)], timeout=300)
        rows = _normalise_words(transcribe.transcribe(media.load_audio(wav), lang=language))
        return {"status": "MEASURED", "method": "local-asr-on-decoded-final-audio",
                "language": language, "word_count": len(rows), "words": rows[:200]}
    except Exception as exc:  # noqa: BLE001 - supplementary evidence must not replace signal verification
        return {"status": "NOT_AVAILABLE", "method": "local-asr-on-decoded-final-audio",
                "language": language, "error": str(exc)[:240]}
    finally:
        wav.unlink(missing_ok=True)


def _write_contact_sheet(video: Path, destination: Path, planned_duration: float) -> dict:
    """Create a small decoded-frame contact sheet for human visual review."""
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        media.run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-vf",
                   "fps=1/3,scale=270:-2:flags=lanczos,tile=5x2:padding=4:margin=4",
                   "-frames:v", "1", "-q:v", "3", str(destination)], timeout=180)
        return {"status": "MEASURED", "file": destination.name, "sample_interval_seconds": 3,
                "planned_duration": round(float(planned_duration), 3)}
    except Exception as exc:  # noqa: BLE001 - visual review remains an explicit gate
        destination.unlink(missing_ok=True)
        return {"status": "NOT_AVAILABLE", "error": str(exc)[:180]}


def _ordered_clip_expression(position: str, canvas: str, foreground: str) -> str:
    """Return an FFmpeg clip expression whose bounds are always ordered.

    FFmpeg's ``clip(value, low, high)`` is undefined for a reversed interval.
    Adaptive foregrounds deliberately allow either side of the canvas to be
    larger, so the lower and upper bounds must be derived from the same delta.
    """
    return f"clip({position},min(0,{canvas}-{foreground}),max(0,{canvas}-{foreground}))"


def _ordered_clip_position(position: float, canvas: float, foreground: float) -> float:
    """Apply the ordered clip contract numerically for diagnostics and tests."""
    low, high = sorted((0.0, float(canvas) - float(foreground)))
    return max(low, min(high, float(position)))


def _scaled_foreground_dimensions(source_width: int | float, source_height: int | float,
                                  max_width: int, max_height: int, divisible_by: int = 2) -> tuple[int, int]:
    """Mirror FFmpeg's aspect-preserving ``force_original_aspect_ratio=decrease``."""
    width, height = float(source_width or 0), float(source_height or 0)
    if width <= 0 or height <= 0:
        return 0, 0
    scale = min(float(max_width) / width, float(max_height) / height)
    unit = max(1, int(divisible_by))
    out_width = max(unit, int(width * scale) // unit * unit)
    out_height = max(unit, int(height * scale) // unit * unit)
    return out_width, out_height


def _adaptive_foreground_geometry(source_width: int | float, source_height: int | float,
                                  center_x: float, center_y: float,
                                  canvas_width: int = 1080, canvas_height: int = 1920,
                                  foreground_max_width: int = 1188, foreground_max_height: int = 1920) -> dict:
    """Describe the visible foreground rectangle and target position.

    This is geometry evidence only.  The final decoded pixel verification below
    is still required before the crop is accepted by Quality Gate.
    """
    foreground_width, foreground_height = _scaled_foreground_dimensions(
        source_width, source_height, foreground_max_width, foreground_max_height)
    raw_x = (canvas_width - foreground_width) / 2.0 + (0.5 - float(center_x)) * foreground_width
    raw_y = (canvas_height - foreground_height) / 2.0 + (0.5 - float(center_y)) * foreground_height
    overlay_x = _ordered_clip_position(raw_x, canvas_width, foreground_width)
    overlay_y = _ordered_clip_position(raw_y, canvas_height, foreground_height)
    visible_left = max(0.0, overlay_x)
    visible_top = max(0.0, overlay_y)
    visible_right = min(float(canvas_width), overlay_x + foreground_width)
    visible_bottom = min(float(canvas_height), overlay_y + foreground_height)
    visible_width = max(0.0, visible_right - visible_left)
    visible_height = max(0.0, visible_bottom - visible_top)
    subject_x = overlay_x + float(center_x) * foreground_width
    subject_y = overlay_y + float(center_y) * foreground_height
    return {"canvas_width": int(canvas_width), "canvas_height": int(canvas_height),
            "foreground_width": int(foreground_width), "foreground_height": int(foreground_height),
            "raw_overlay_x": round(raw_x, 3), "raw_overlay_y": round(raw_y, 3),
            "overlay_x": round(overlay_x, 3), "overlay_y": round(overlay_y, 3),
            "visible_rectangle": {"x": round(visible_left, 3), "y": round(visible_top, 3),
                                   "w": round(visible_width, 3), "h": round(visible_height, 3)},
            "visible_area_fraction": round((visible_width * visible_height) /
                                            max(1.0, float(canvas_width * canvas_height)), 6),
            "character_center": {"x": round(subject_x, 3), "y": round(subject_y, 3),
                                 "x_normalized": round(subject_x / max(1.0, canvas_width), 6),
                                 "y_normalized": round(subject_y / max(1.0, canvas_height), 6)},
            "character_position_status": ("VISIBLE" if 0.0 <= subject_x <= canvas_width and
                                           0.0 <= subject_y <= canvas_height else "OUTSIDE_CANVAS")}


def _foreground_pixel_verification(video: Path, plan: dict, crop_rows: list[dict], sample_fps: int = 2) -> dict:
    """Verify adaptive foreground visibility from decoded final-MP4 pixels.

    The adaptive foreground is sharp while the fill is intentionally blurred.
    A low-pass residual measured inside the expected visible rectangle detects
    the original failure without treating a geometry string as proof.  This is
    intentionally a conservative mechanical check, not a character identity
    or artistic acceptance decision.
    """
    segments = plan.get("segments") or []
    adaptive = []
    for index, row in enumerate(crop_rows or []):
        if str(row.get("mode") or "") != "adaptive_foreground":
            continue
        segment = segments[index] if index < len(segments) else {}
        item = {"segment_index": index, "source_id": row.get("source_id"),
                "event_id": row.get("event_id"), "timeline_in": float(segment.get("timeline_in") or 0),
                "timeline_out": float(segment.get("timeline_out") or 0),
                "geometry_visible_area_fraction": float(
                    ((row.get("foreground_geometry") or {}).get("visible_area_fraction") or 0)),
                "geometry": row.get("foreground_geometry") or {}}
        adaptive.append(item)
    if not adaptive:
        return {"version": "cinematic-foreground-pixels-1", "status": "NOT_APPLICABLE",
                "sample_fps": sample_fps, "adaptive_segments": 0, "segments": [],
                "blur_only_frame_count": 0,
                "note": "No adaptive foreground segments were rendered."}
    try:
        import cv2
        width, height = 540, 960
        frame_size = width * height
        command = ["ffmpeg", "-v", "error", "-i", str(video), "-an", "-sn",
                   "-vf", f"fps={int(sample_fps)},scale={width}:{height}:flags=bilinear,format=gray",
                   "-f", "rawvideo", "pipe:1"]
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
        frames = []
        try:
            while True:
                raw = proc.stdout.read(frame_size)
                if len(raw) != frame_size:
                    break
                frames.append(np.frombuffer(raw, dtype=np.uint8).reshape(height, width).copy())
        finally:
            stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            return_code = proc.wait(timeout=30)
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
        if return_code != 0 or not frames:
            raise RuntimeError(stderr[-240:] or "FFmpeg returned no decoded verification frames")
        per_segment = []
        total_blur_only = 0
        for item in adaptive:
            evidence = []
            samples = []
            geometry = item.get("geometry") or {}
            visible = geometry.get("visible_rectangle") or {}
            x0 = max(0, int(float(visible.get("x") or 0) / 1080.0 * width))
            y0 = max(0, int(float(visible.get("y") or 0) / 1920.0 * height))
            x1 = min(width, int((float(visible.get("x") or 0) + float(visible.get("w") or 0)) / 1080.0 * width))
            y1 = min(height, int((float(visible.get("y") or 0) + float(visible.get("h") or 0)) / 1920.0 * height))
            inset_x = max(1, int((x1 - x0) * 0.04))
            inset_y = max(1, int((y1 - y0) * 0.06))
            x0, x1 = min(width - 1, x0 + inset_x), max(1, x1 - inset_x)
            y0, y1 = min(height - 1, y0 + inset_y), max(1, y1 - inset_y)
            for frame_index, frame in enumerate(frames):
                timestamp = frame_index / max(1, int(sample_fps))
                if timestamp < item["timeline_in"] - 1e-6 or timestamp >= item["timeline_out"] - 1e-6:
                    continue
                blurred = cv2.GaussianBlur(frame, (0, 0), 4.0)
                roi = frame[y0:y1, x0:x1]
                low_roi = blurred[y0:y1, x0:x1]
                if not roi.size:
                    continue
                residual = np.abs(roi.astype(np.int16) - low_roi.astype(np.int16))
                fraction = float(np.mean(residual >= 8))
                row = {"time": round(timestamp, 3), "evidence_fraction": round(fraction, 6),
                       "residual_mean": round(float(residual.mean()), 4),
                       "blur_only": fraction < 0.001}
                samples.append(row)
                if row["blur_only"]:
                    total_blur_only += 1
                evidence.append(fraction)
            status = "PASS" if samples and not any(x["blur_only"] for x in samples) and item["geometry_visible_area_fraction"] > 0 else "FAIL"
            per_segment.append({**item, "sample_count": len(samples), "blur_only_frame_count": sum(1 for x in samples if x["blur_only"]),
                                "evidence_fraction_min": round(min(evidence), 6) if evidence else 0.0,
                                "evidence_fraction_median": round(float(np.median(evidence)), 6) if evidence else 0.0,
                                "evidence_fraction_max": round(max(evidence), 6) if evidence else 0.0,
                                "decoded_samples": samples, "status": status,
                                "note": "Decoded high-frequency residual inside the geometry-proven visible foreground rectangle."})
        overall = "PASS" if per_segment and all(x["status"] == "PASS" for x in per_segment) and total_blur_only == 0 else "FAIL"
        return {"version": "cinematic-foreground-pixels-1", "status": overall, "sample_fps": sample_fps,
                "decoded_frame_count": len(frames), "adaptive_segments": len(per_segment),
                "blur_only_frame_count": total_blur_only, "segments": per_segment,
                "threshold": {"residual_luma": 8, "minimum_evidence_fraction": 0.001},
                "note": "Mechanical decoded-pixel visibility check; it does not prove character identity or artistic acceptance."}
    except Exception as exc:  # noqa: BLE001 - Quality Gate must fail closed on unavailable evidence
        return {"version": "cinematic-foreground-pixels-1", "status": "NOT_AVAILABLE",
                "sample_fps": sample_fps, "adaptive_segments": len(adaptive), "segments": adaptive,
                "blur_only_frame_count": None, "error": str(exc)[:240],
                "note": "Foreground visibility evidence was unavailable; character-edit Quality Gate must reject it."}


def _verify_caption_pixels(output: Path, captions_timeline: Path | None, position: str = "bottom") -> dict:
    """Check decoded MP4 pixels at retained caption timestamps, not ASS text alone."""
    data = _json_read(captions_timeline, {}) if captions_timeline and captions_timeline.is_file() else {}
    words = data.get("words") if isinstance(data, dict) else []
    if not words:
        return {"status": "NOT_APPLICABLE", "checked_frames": 0}
    try:
        import cv2
        times = []
        for word in words:
            try:
                times.append((float(word.get("s") or 0) + float(word.get("e") or 0)) / 2)
            except (TypeError, ValueError):
                continue
        times = sorted({round(max(0.05, x), 3) for x in times})[:8]
        if not times:
            return {"status": "NOT_AVAILABLE", "checked_frames": 0}
        checked, detected, fractions = 0, 0, []
        with tempfile.TemporaryDirectory(prefix="caption-pixels-", dir=config.TMP_DIR) as tmp:
            for index, timestamp in enumerate(times):
                frame = Path(tmp) / f"{index}.jpg"
                media.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{timestamp:.3f}", "-i", str(output),
                           "-frames:v", "1", "-vf", "scale=540:-2", "-q:v", "3", str(frame)], timeout=30)
                image = cv2.imread(str(frame), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                height = image.shape[0]
                if position == "top":
                    roi = image[int(height * 0.08):int(height * 0.36)]
                elif position == "signature":
                    roi = image[int(height * 0.50):int(height * 0.64)]
                elif position == "middle":
                    roi = image[int(height * 0.38):int(height * 0.72)]
                else:
                    roi = image[int(height * 0.62):int(height * 0.96)]
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                mask = ((gray >= 190) & (hsv[:, :, 1] <= 100)) | ((gray >= 155) & (hsv[:, :, 1] > 100))
                fraction = float(np.mean(mask)) if mask.size else 0.0
                checked += 1
                fractions.append(fraction)
                if fraction >= 0.001:
                    detected += 1
        return {"status": "PASS" if checked and detected == checked else "FAIL", "checked_frames": checked,
                "detected_frames": detected, "pixel_fraction_min": round(min(fractions), 6) if fractions else 0.0,
                "pixel_fraction_max": round(max(fractions), 6) if fractions else 0.0,
                "note": "Pixel presence only; this does not establish caption readability or artistic acceptance."}
    except Exception as exc:  # noqa: BLE001
        return {"status": "NOT_AVAILABLE", "checked_frames": 0, "error": str(exc)[:180]}


def _compare_caption_frames(with_captions: Path, without_captions: Path | None,
                            captions_timeline: Path | None, position: str = "bottom") -> dict:
    """Compare decoded burned-in frames with the caption-free render at same times."""
    if not without_captions or not without_captions.is_file():
        return {"status": "NOT_AVAILABLE", "checked_frames": 0, "reason": "caption-free render was not retained"}
    data = _json_read(captions_timeline, {}) if captions_timeline and captions_timeline.is_file() else {}
    words = data.get("words") if isinstance(data, dict) else []
    if not words:
        return {"status": "NOT_APPLICABLE", "checked_frames": 0}
    try:
        import cv2
        times = sorted({round((float(word.get("s") or 0) + float(word.get("e") or 0)) / 2, 3) for word in words})[:8]
        if not times:
            return {"status": "NOT_AVAILABLE", "checked_frames": 0}
        rows = []
        with tempfile.TemporaryDirectory(prefix="caption-compare-", dir=config.TMP_DIR) as tmp:
            for index, timestamp in enumerate(times):
                paths = [Path(tmp) / f"with-{index}.jpg", Path(tmp) / f"without-{index}.jpg"]
                for video, frame in zip((with_captions, without_captions), paths):
                    media.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.05, timestamp):.3f}",
                               "-i", str(video), "-frames:v", "1", "-vf", "scale=540:-2", "-q:v", "3", str(frame)], timeout=30)
                first, second = cv2.imread(str(paths[0])), cv2.imread(str(paths[1]))
                if first is None or second is None:
                    continue
                height = first.shape[0]
                if position == "top":
                    roi = slice(int(height * 0.08), int(height * 0.36))
                elif position == "signature":
                    roi = slice(int(height * 0.50), int(height * 0.64))
                elif position == "middle":
                    roi = slice(int(height * 0.38), int(height * 0.72))
                else:
                    roi = slice(int(height * 0.62), int(height * 0.96))
                delta = cv2.absdiff(first[roi], second[roi])
                rows.append({"time": timestamp, "mean_abs_difference": round(float(delta.mean()), 4),
                             "changed_fraction": round(float(np.mean(np.max(delta, axis=2) >= 12)), 6)})
        changed = [row for row in rows if row["changed_fraction"] >= 0.001]
        return {"status": "PASS" if rows and len(changed) == len(rows) else "FAIL", "checked_frames": len(rows),
                "changed_frames": len(changed), "frames": rows,
                "note": "Each caption timestamp was compared against the same frame before ASS burn-in."}
    except Exception as exc:  # noqa: BLE001
        return {"status": "NOT_AVAILABLE", "checked_frames": 0, "error": str(exc)[:180]}


def verify_rendered_music(output: Path, music_path: Path, music_start: float, duration: float, rendered_start: float = 0.0) -> dict:
    """Confirm that the selected track's decoded spectrum is present in the result."""
    selected = _audio_samples(music_path, music_start, duration)
    rendered = _audio_samples(output, rendered_start, duration)
    sample_count = min(len(selected), len(rendered))
    if duration - sample_count / 8000 > 0.12:
        return {"status": "incomplete_audio", "selected_sha256": _sha256(music_path),
                "checked_seconds": round(sample_count / 8000, 3), "expected_seconds": round(duration, 3),
                "matched_fraction": 0.0}
    if sample_count < 8000:
        return {"status": "not_enough_audio", "selected_sha256": _sha256(music_path), "matched_fraction": 0.0}
    selected, rendered = selected[:sample_count], rendered[:sample_count]
    selected_rms = float(np.sqrt(np.mean(selected * selected) + 1e-12))
    if selected_rms < 1e-5:
        return {"status": "selected_track_is_silent", "selected_sha256": _sha256(music_path), "matched_fraction": 0.0}
    chunk = 4000
    similarities = []
    window = np.hanning(chunk).astype(np.float32)
    for start in range(0, sample_count - chunk + 1, chunk):
        a, b = selected[start:start + chunk] * window, rendered[start:start + chunk] * window
        fa, fb = np.abs(np.fft.rfft(a))[1:], np.abs(np.fft.rfft(b))[1:]
        denom = float(np.linalg.norm(fa) * np.linalg.norm(fb))
        if denom > 1e-8:
            similarities.append(float(np.dot(fa, fb) / denom))
    mean_similarity = float(np.mean(similarities)) if similarities else 0.0
    matched_fraction = float(np.mean(np.asarray(similarities) >= 0.35)) if similarities else 0.0
    return {"status": "present" if mean_similarity >= 0.35 and matched_fraction >= 0.5 else "not_confirmed",
            "selected_sha256": _sha256(music_path), "mean_spectral_similarity": round(mean_similarity, 4),
            "matched_fraction": round(matched_fraction, 4), "checked_seconds": round(sample_count / 8000, 3)}


def _segment_dialogue_windows(plan: dict, segment: dict, segment_index: int, speed: float) -> list[tuple[float, float]]:
    dialogue = plan.get("retained_dialogue_timeline") or {}
    if dialogue.get("all_source_audio"):
        return []
    source_in = float(segment["source_in"])
    source_out = float(segment["source_out"])
    duration = max(0.01, (source_out - source_in) / max(0.01, speed))
    source_id = str(segment.get("source_id") or "")
    out = []
    for window in dialogue.get("audio_windows") or dialogue.get("windows") or []:
        if str(window.get("source_segment") or "") != source_id:
            continue
        try:
            start = (float(window["source_s"]) - source_in) / speed
            end = (float(window["source_e"]) - source_in) / speed
        except (KeyError, TypeError, ValueError):
            continue
        start, end = max(0.0, start), min(duration, end)
        if end - start >= 0.02:
            out.append((start, end))
    return cinematic_contract.merge_speech_windows(out, duration)


def _ducking_volume_expression(plan: dict, options: dict) -> str:
    dialogue = plan.get("retained_dialogue_timeline") or {}
    if not options.get("audio_ducking"):
        return ""
    windows = (dialogue.get("ducking") or {}).get("windows") or []
    if not windows:
        return ""
    drop = max(0.0, min(12.0, float(options.get("ducking_depth_db") or 6.0)))
    gain = 10 ** (-drop / 20.0)
    attack = max(0.02, float(options.get("ducking_attack_ms") or 80) / 1000.0)
    release = max(0.1, float(options.get("ducking_release_ms") or 350) / 1000.0)
    # Union the windows before generating the expression.  One volume filter
    # must own the complete envelope; chaining one filter per phrase would
    # multiply gains in overlaps and silently over-duck the music.
    merged = []
    for window in sorted(windows, key=lambda row: (float(row.get("start") or 0), float(row.get("end") or 0))):
        start = max(0.0, float(window.get("start") or 0))
        end = max(start, float(window.get("end") or 0))
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    envelopes = []
    for start, end in merged:
        envelopes.append(
            f"if(lt(t,{start:.3f}),1,"
            f"if(lt(t,{start + attack:.3f}),1-(1-{gain:.8f})*(t-{start:.3f})/{attack:.3f},"
            f"if(lt(t,{end:.3f}),{gain:.8f},"
            f"if(lt(t,{end + release:.3f}),{gain:.8f}+(1-{gain:.8f})*(t-{end:.3f})/{release:.3f},1))))"
        )
    if not envelopes:
        return ""
    # FFmpeg's expression evaluator accepts two ``min`` operands.  Fold the
    # union as a binary tree instead of emitting a variadic call, which older
    # FFmpeg builds parse as a malformed filter and can leave a long render
    # waiting without producing an artifact.
    expression = envelopes[0]
    for envelope in envelopes[1:]:
        expression = f"min({expression},{envelope})"
    return f"volume='{expression}':eval=frame"


def _music_filter(plan: dict, options: dict, music_index: int, planned_duration: float) -> str:
    dialogue = plan.get("retained_dialogue_timeline") or {}
    delay = float(dialogue.get("music_start_after_intro") or 0.0) if options.get("audio_mode") == "dialogue_intro_music" else 0.0
    delay = max(0.0, min(planned_duration, delay))
    # The music contract already requires enough source samples. Do not pad
    # music to conceal missing content; only the planned intro delay is silence.
    content_duration = max(0.01, planned_duration - delay)
    chain = f"[{music_index}:a]{cinematic_contract.canonical_audio()},atrim=duration={content_duration:.3f}"
    ducking = _ducking_volume_expression(plan, options)
    fade_in, fade_out = editing_profile.music_fades(plan)
    chain += (f",afade=t=in:st=0:d={min(fade_in, content_duration):.3f},"
              f"afade=t=out:st={max(0.0, content_duration - fade_out):.3f}:d={min(fade_out, content_duration):.3f}"
              + (f",adelay={int(round(delay * 1000))}:all=1" if delay > 0.0 else "") +
              f",atrim=duration={planned_duration:.3f},"
              "aresample=192000,aformat=sample_fmts=dbl:sample_rates=192000:channel_layouts=stereo,"
              "loudnorm=I=-16:TP=-3:print_format=none,"
              f"volume={float(options.get('music_volume_db', -8.0)):.2f}dB," +
              (ducking + "," if ducking else "") +
              "aresample=48000,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[music]")
    return chain


def _filter_dialogue_after_final_asr(plan: dict, options: dict, verification: dict,
                                     captions_ass: Path | None, output_dir: Path) -> bool:
    """Keep the immutable source interval contract after final-AAC inspection.

    Final ASR is supplementary evidence.  It may report a decode problem, but
    it can never rewrite the selected dialogue, captions, or ducking windows.
    The caller must repair the graph or reject the result instead.
    """
    return False


def _render_dialogue_component(source: Path, plan: dict, options: dict, output: Path, cancel=None):
    """Render the retained dialogue path independently for auditable comparison."""
    source_info = _probe(source)
    audio_ordinal = int((_selected_audio_stream(source_info, options) or {}).get("audio_ordinal") or 0)
    segments = plan.get("segments") or []
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for segment in segments:
        cmd += ["-ss", f"{float(segment['source_in']):.3f}", "-t",
                f"{float(segment['source_out']) - float(segment['source_in']):.3f}", "-i", str(source)]
    filters, labels = [], []
    all_source_audio = bool((plan.get("retained_dialogue_timeline") or {}).get("all_source_audio"))
    for i, segment in enumerate(segments):
        clip_duration = max(0.02, float(segment["timeline_out"]) - float(segment["timeline_in"]))
        speed = float(segment.get("playback_speed") or 1.0)
        audio_format = cinematic_contract.canonical_audio()
        fit_segment = cinematic_contract.fit_audio_segment(clip_duration)
        windows = _segment_dialogue_windows(plan, segment, i, speed)
        audio_ref = _audio_input_ref(i, audio_ordinal)
        if windows and not all_source_audio:
            window_labels = []
            for wi, (start, end) in enumerate(windows):
                label = f"stem_dw{i}_{wi}"
                filters.append(f"{audio_ref}{audio_format},atempo={speed:.5f},asetpts=N/SR/TB,"
                               f"atrim=start={start:.3f}:end={end:.3f},asetpts=N/SR/TB,"
                               f"adelay={max(0, int(round(start * 1000)))}:all=1[{label}]")
                window_labels.append(label)
            mix = window_labels[0]
            if len(window_labels) > 1:
                mix = f"stem_dm{i}"
                filters.append("".join(f"[{label}]" for label in window_labels) +
                               f"amix=inputs={len(window_labels)}:duration=longest:dropout_transition=0:normalize=0[{mix}]")
            filters.append(f"[{mix}]{audio_format},{fit_segment}[stem_a{i}]")
        elif source_info.get("has_audio") and (all_source_audio or
                                                options.get("audio_mode") not in
                                                {"dialogue_intro_music", "music_key_dialogue", "dialogue_music"}):
            filters.append(f"{audio_ref}{audio_format},atempo={speed:.5f},asetpts=N/SR/TB,{fit_segment}[stem_a{i}]")
        else:
            # In dialogue modes, an unselected segment must not leak original
            # speech into the final mix without a retained, VAD-expanded
            # phrase/caption window.  Selected windows above preserve the
            # complete source utterance; this branch is only the non-dialogue
            # remainder of the montage.
            filters.append(f"anullsrc=r=48000:cl=stereo,{audio_format},{fit_segment}[stem_a{i}]")
        labels.append((f"stem_a{i}", clip_duration))
    current = labels[0][0]
    for i in range(1, len(labels)):
        trans = _transition_from_segment(segments[i], i)
        out = f"stem_ax{i}"
        if trans:
            filters.append(f"[{current}][{labels[i][0]}]acrossfade=d={trans:.3f}:c1=tri:c2=tri[{out}]")
        else:
            filters.append(f"[{current}][{labels[i][0]}]concat=n=2:v=0:a=1[{out}]")
        current = out
    final_audio = ("volume=" + f"{float(options.get('speech_volume_db', 0.0)):.2f}dB"
                   if options.get("_raw_source_audio_component") else
                   "volume=" + f"{float(options.get('speech_volume_db', 0.0)):.2f}dB," +
                   cinematic_contract.speech_audio())
    filters.append(f"[{current}]{final_audio}[stem_out]")
    cmd += ["-filter_complex", ";".join(filters), "-map", "[stem_out]", "-t", f"{float(plan.get('total_duration') or 0):.3f}",
            "-c:a", "pcm_s16le", str(output)]
    _ffmpeg_cancel(cmd, cancel=cancel)


def _render_music_component(music_path: Path, plan: dict, options: dict, output: Path, cancel=None):
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{float(plan.get('music_offset') or 0):.3f}", "-i", str(music_path),
           "-filter_complex", _music_filter(plan, options, 0, float(plan.get("total_duration") or 0)),
           "-map", "[music]", "-t", f"{float(plan.get('total_duration') or 0):.3f}", "-c:a", "pcm_s16le", str(output)]
    _ffmpeg_cancel(cmd, cancel=cancel)


def _source_has_cinematic_bars(image) -> bool:
    """Detect dominant black rows/columns so a crop never treats bars as content."""
    try:
        gray = image.mean(axis=2)
        row_black = np.mean(gray < 8, axis=1)
        col_black = np.mean(gray < 8, axis=0)
        rows = int(np.sum(row_black >= 0.96))
        cols = int(np.sum(col_black >= 0.96))
        return rows >= max(8, int(gray.shape[0] * 0.035)) or cols >= max(8, int(gray.shape[1] * 0.035))
    except Exception:
        return False


def _trajectory_for_render(points: list[dict], maximum: int = 4) -> list[dict]:
    """Keep a compact dynamic path in FFmpeg while preserving full diagnostics."""
    rows = list(points or [])
    if len(rows) <= maximum:
        return rows
    indices = sorted({int(round(value)) for value in np.linspace(0, len(rows) - 1, maximum)})
    return [rows[index] for index in indices]


def _story_reference_box_for_sampling(crop_meta: dict, story_visual_contract: bool,
                                      anchor_class: str) -> dict | None:
    """Do not pin a reaction/context shot to a stale scene face box."""
    if not story_visual_contract or anchor_class in {"listener_reaction", "context_face"}:
        return None
    face_box = crop_meta.get("face_box") if isinstance(crop_meta, dict) else None
    return face_box if isinstance(face_box, dict) else None


def _sample_segment_crop(source: Path, segment: dict, info: dict, cancel=None, target_reference: dict | None = None,
                         require_target: bool = False, reference_box: dict | None = None):
    """Build a frequent, smoothed YuNet trajectory tied to the target reference."""
    if info.get("sample_aspect_ratio") not in ("1:1", "0:1", None, "N/A"):
        return None, "non-square-pixel source", [], {"sample_count": 0, "matched_count": 0, "coverage": 0.0}
    try:
        import cv2
    except Exception:
        return None, "face detector unavailable", [], {"sample_count": 0, "matched_count": 0, "coverage": 0.0}
    a, b = float(segment["source_in"]), float(segment["source_out"])
    observations = []
    source_bars = False
    duration = max(0.25, b - a)
    sample_count = max(6, min(24, int(math.ceil(duration * 6.0))))
    with tempfile.TemporaryDirectory(prefix="ce-crop-", dir=config.TMP_DIR) as tmp:
        pattern = str(Path(tmp) / "frame-%03d.jpg")
        try:
            media.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{a:.6f}", "-t", f"{duration:.6f}",
                       "-i", str(source), "-vf", f"fps={min(8, max(6, int(math.ceil(sample_count / duration))) )},scale=640:-2",
                       "-q:v", "3", pattern], timeout=120)
            frames = sorted(Path(tmp).glob("frame-*.jpg"))
        except Exception:
            return None, "sampled face analysis failed", [], {"sample_count": sample_count, "matched_count": 0, "coverage": 0.0}
        if not frames:
            return None, "missing sampled frame", [], {"sample_count": sample_count, "matched_count": 0, "coverage": 0.0}
        for index, frame in enumerate(frames):
            if cancel and cancel():
                raise Cancelled()
            try:
                image = cv2.imread(str(frame), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                source_bars = source_bars or _source_has_cinematic_bars(image)
                detections = [detection for detection in _detect_face_boxes(image)
                              if isinstance(detection, dict) and
                              all(float(detection.get(key) or 0) >= 0 for key in ("x", "y", "w", "h")) and
                              float(detection.get("w") or 0) > 0 and float(detection.get("h") or 0) > 0 and
                              float(detection.get("x") or 0) + float(detection.get("w") or 0) <= 1.001 and
                              float(detection.get("y") or 0) + float(detection.get("h") or 0) <= 1.001]
                point_time = a + min(duration, (index + 0.5) / max(1.0, len(frames)) * duration)
                selected, reason = cinematic_stage6c.match_reference_detections(detections, target_reference)
                if target_reference:
                    if selected is not None:
                        observations.append({"time": round(point_time, 3), "detections": [selected], "match_reason": reason})
                elif reference_box and detections:
                    ranked = sorted(((
                        _story_box_iou(detection, reference_box), detection)
                        for detection in detections), key=lambda item: item[0], reverse=True)
                    if ranked and (ranked[0][0] >= 0.10 or len(ranked) == 1):
                        observations.append({"time": round(point_time, 3), "detections": [ranked[0][1]],
                                             "match_reason": "scene_face_box_reference"})
                else:
                    observations.append({"time": round(point_time, 3), "detections": detections})
            except Cancelled:
                raise
            except Exception:
                continue
    details = {"sample_count": len(frames), "matched_count": 0, "coverage": 0.0,
               "source_letterbox_detected": bool(source_bars), "target_reference_id": (target_reference or {}).get("id", "")}
    if not observations:
        details["reason"] = "target reference not detected" if target_reference else "no face detections"
        return None, details["reason"], [], details
    tracks = cinematic_stage6c.assign_subject_tracks(observations)
    if not tracks:
        return None, "no YuNet subject track", [], details
    if target_reference:
        selected_track = max(tracks, key=lambda x: (x.get("observation_count", 0), x.get("confidence", 0)))
        chosen_observations = selected_track.get("observations") or []
    else:
        tracks.sort(key=lambda x: (x.get("observation_count", 0), x.get("confidence", 0)), reverse=True)
        if len(tracks) > 1 and tracks[0]["observation_count"] == tracks[1]["observation_count"]:
            all_observations = [{"id": track["id"], "time": observation["time"], "box": observation["box"],
                                 "confidence": observation["confidence"]}
                                for track in tracks for observation in track.get("observations", [])]
            details.update(matched_count=len(all_observations), coverage=round(len(all_observations) / max(1, len(frames)), 4))
            if source_bars:
                return None, "source cinematic bars detected; preserve content-safe composition", all_observations, details
            composition = cinematic_contract.merge_tracking_boxes(all_observations)
            fitted_composition = cinematic_contract.fit_crop_trajectory(
                composition, info["width"], info["height"])
            if fitted_composition:
                composition = fitted_composition
            if composition:
                centers = [point["box"] for point in composition]
                center = cinematic_contract.safe_face_center(centers, info["width"], info["height"])
                if center is None and cinematic_contract.trajectory_crop_safe(composition, info["width"], info["height"]):
                    center = (round(float(np.median([x["center_x"] for x in composition])), 6),
                              round(float(np.median([x["center_y"] for x in composition])), 6))
                if center is not None:
                    details.update({"composition_mode": "all_visible_subjects",
                                    "composition_track_count": max(point["track_count"] for point in composition),
                                    "trajectory_points": len(composition),
                                    "smoothing": "union-of-simultaneous-yunet-tracks"})
                    return center, "YuNet multi-subject composition trajectory applied", composition, details
            # If a union of simultaneous faces is too wide for 9:16, keep the
            # strongest source-visible face track as a visual subject.  This
            # is deliberately not Active Speaker or identity credit.
            def track_weight(track):
                return sum(float(row.get("confidence") or 0) *
                           float((row.get("box") or {}).get("w") or 0) *
                           float((row.get("box") or {}).get("h") or 0)
                           for row in track.get("observations") or [])
            for candidate in sorted(tracks, key=track_weight, reverse=True):
                candidate_points = cinematic_stage6c.smooth_subject_trajectory([
                    {"time": row["time"], "box": row["box"], "confidence": row["confidence"]}
                    for row in candidate.get("observations") or []])
                candidate_points = cinematic_contract.fit_crop_trajectory(
                    candidate_points, info["width"], info["height"])
                if not candidate_points:
                    continue
                candidate_center = cinematic_contract.safe_face_center(
                    [point["box"] for point in candidate_points], info["width"], info["height"])
                if candidate_center is None:
                    candidate_center = (round(float(np.median([point["center_x"] for point in candidate_points])), 6),
                                        round(float(np.median([point["center_y"] for point in candidate_points])), 6))
                details.update({"composition_mode": "dominant_visual_subject",
                                "composition_track_id": candidate.get("id"),
                                "trajectory_points": len(candidate_points),
                                "smoothing": "moving-average-window-3-bounded-step-0.12"})
                return candidate_center, "YuNet visual-subject trajectory applied; identity not confirmed", candidate_points, details
            return None, "multiple subject tracks without identity confirmation", all_observations, details
        chosen_observations = tracks[0].get("observations") or []
    details["matched_count"] = len(chosen_observations)
    details["coverage"] = round(len(chosen_observations) / max(1, len(frames)), 4)
    trajectory = cinematic_stage6c.smooth_subject_trajectory([
        {"time": x["time"], "box": x["box"], "confidence": x["confidence"]} for x in chosen_observations])
    fitted_trajectory = cinematic_contract.fit_crop_trajectory(trajectory, info["width"], info["height"])
    if fitted_trajectory:
        trajectory = fitted_trajectory
        details["trajectory_fit"] = "bounded_per_frame_crop_center"
    details["trajectory_points"] = len(trajectory)
    details["smoothing"] = "moving-average-window-3-bounded-step-0.12"
    if target_reference and details["coverage"] < 0.70:
        return None, "target reference coverage below safe threshold", trajectory, details
    if source_bars:
        return None, "source cinematic bars detected; preserve content-safe composition", trajectory, details
    centers = [{"x": point["box"].get("x"), "y": point["box"].get("y"),
                "w": point["box"].get("w"), "h": point["box"].get("h")} for point in trajectory]
    center = cinematic_contract.safe_face_center(centers, info["width"], info["height"])
    if center is None and cinematic_contract.trajectory_crop_safe(trajectory, info["width"], info["height"]):
        center = (round(float(np.median([x.get("center_x", 0.5) for x in trajectory])), 6),
                  round(float(np.median([x.get("center_y", 0.5) for x in trajectory])), 6))
        crop_reason = "YuNet target trajectory applied with per-frame containment"
    return center, "YuNet target trajectory applied" if center else "subject trajectory exceeds safe crop", trajectory, details


def _intentional_empty_caption_display(plan: dict, options: dict, caption_data: dict, captions_ass: Path | None) -> bool:
    # Only the actual display filter may explain a missing ASS event; raw
    # ASR/dialogue evidence and all existing audio checks remain mandatory.
    if not isinstance(caption_data, dict) or caption_data.get("display_filter_version") != _caption_display_version(options):
        return False
    if caption_data.get("words") != [] or not captions_ass or not captions_ass.is_file():
        return False
    raw_words = _caption_words_for_mode((plan.get("retained_dialogue_timeline") or {}).get("words") or [],
                                        plan, options)
    return bool(raw_words and not _clean_caption_display_words(raw_words, options)
                and "[Events]" in captions_ass.read_text(encoding="utf-8")
                and not cinematic_contract.ass_dialogue_count(captions_ass))


def _require_dialogue_and_captions(plan: dict, options: dict, captions_ass: Path | None):
    mode = options.get("audio_mode")
    dialogue = plan.get("retained_dialogue_timeline") or {}
    if mode in {"dialogue_intro_music", "music_key_dialogue", "dialogue_music"} and (not dialogue.get("words") or not dialogue.get("windows")):
        raise ValueError("No retained dialogue was found. Choose another focus or explicitly select Music Only.")
    if mode != "music_only" and options.get("caption_mode") != "off":
        caption_data = _json_read(captions_ass.with_name("captions-timeline.json"), {}) if captions_ass else {}
        intentionally_empty = _intentional_empty_caption_display(plan, options, caption_data, captions_ass)
        if not dialogue.get("words") or (not cinematic_contract.ass_dialogue_count(captions_ass) and not intentionally_empty):
            raise ValueError("Requested subtitles are missing: no recognized dialogue or ASS Dialogue events.")


def _caption_covers_speech_window(window: dict, phrases: list[dict]) -> tuple[bool, str]:
    """Match captions to a retained VAD window without dropping source audio.

    A source VAD interval can end exactly where the first ASR word begins.
    That boundary is not evidence that the audio was silent, so accept only
    an exact source-segment adjacency to the persisted phrase; unrelated
    captions never satisfy the check.
    """
    start = float(window.get("start") or 0)
    end = float(window.get("end") or 0)
    source_segment = str(window.get("source_segment") or "")
    source_start = window.get("source_s")
    source_end = window.get("source_e")
    for phrase in phrases or []:
        if float(phrase.get("end") or 0) > start and float(phrase.get("start") or 0) < end:
            return True, "timeline_overlap"
        phrase_sources = [str(value) for value in (phrase.get("source_segments") or []) if value]
        if phrase.get("source_segment"):
            phrase_sources.append(str(phrase.get("source_segment")))
        if source_segment and source_segment not in phrase_sources:
            continue
        try:
            phrase_source_start = phrase.get("source_s", phrase.get("source_start"))
            phrase_source_end = phrase.get("source_e", phrase.get("source_end"))
            if source_start is not None and phrase_source_start is not None and abs(float(source_start) - float(phrase_source_end)) <= 0.01:
                return True, "source_boundary_adjacency"
            if source_end is not None and phrase_source_end is not None and abs(float(source_end) - float(phrase_source_start)) <= 0.01:
                return True, "source_boundary_adjacency"
        except (TypeError, ValueError):
            continue
    return False, "uncovered"


def _story_video_finish_filter(planned_duration: float, *, active_speaker_plan: bool = False,
                               cinematic_story_plan: bool = True, planned_frames: int | None = None) -> str:
    """Build the video tail while keeping Story endings source-natural.

    Legacy shot-only modes retain their historical one-second safety tail and
    fades. Cinematic Story has a frame-accounted timeline already, so neither
    tpad nor a fade may manufacture a start/end boundary.
    """
    tail = "" if active_speaker_plan or cinematic_story_plan else "tpad=stop_mode=clone:stop_duration=1,"
    if cinematic_story_plan:
        frame_count = max(1, int(planned_frames or round(float(planned_duration) * FPS)))
        finish = f"trim=end_frame={frame_count},setpts=PTS-STARTPTS"
    else:
        finish = "trim=duration={:.3f},setpts=PTS-STARTPTS".format(float(planned_duration))
    if not active_speaker_plan and not cinematic_story_plan:
        finish += f",fade=t=in:st=0:d=0.25,fade=t=out:st={max(0.0, float(planned_duration) - 0.25):.3f}:d=0.25"
    return tail + finish


def render_plan(source: Path, music_path: Path | None, plan: dict, options: dict, output: Path,
                captions_ass: Path | None = None, cancel=None) -> dict:
    errors = validate_plan(plan, float(plan.get("source_duration") or 0))
    if errors:
        raise ValueError("Invalid edit plan: " + " ".join(errors))
    music_duration = None
    if music_path:
        music_duration = float(validate_music(music_path)["duration"])
    duration_errors = validate_duration_contract(plan, music_duration)
    if duration_errors:
        raise ValueError("Invalid duration contract: " + " ".join(duration_errors))
    segments = plan["segments"]
    options = normalize_options(options)
    light_profile = light_uniquization.profile_for_plan(plan, force_mirror=options.get("mirror_video") is True)
    light_video = light_uniquization.video_filter(light_profile)
    options["export_metadata"] = cinematic_finishing.production_export_metadata(options.get("export_metadata"), plan)
    if options.get("audio_mode") == "original_audio":
        music_path = None
    source_info = _probe(source)
    source_has_audio = bool(source_info.get("has_audio"))
    selected_audio = _selected_audio_stream(source_info, options)
    audio_ordinal = int((selected_audio or {}).get("audio_ordinal") or 0)
    _require_dialogue_and_captions(plan, options, captions_ass)
    planned_duration = float(plan.get("total_duration") or 0)
    active_speaker_plan = bool(plan.get("active_speaker_vertical_required") or
                               _is_active_speaker_vertical_story(options))
    cinematic_story_plan = options.get("edit_mode") == "cinematic_story" and not active_speaker_plan
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for seg in segments:
        source_span = max(0.0, float(seg["source_out"]) - float(seg["source_in"]))
        input_margin = 0.25 if cinematic_story_plan else 0.0
        cmd += ["-ss", f"{float(seg['source_in']):.3f}", "-t", f"{source_span + input_margin:.3f}", "-i", str(source)]
    music_index = len(segments)
    if music_path:
        # A finite input plus explicit silence padding avoids silently looping
        # a short track.  The plan owns the effective output duration.
        cmd += ["-ss", f"{float(plan.get('music_offset') or 0):.3f}", "-i", str(music_path)]
    filters, video_labels, audio_labels = [], [], []
    voice_component_label = None
    original_audio_component_label = None
    music_component_label = None
    music_only_reference_label = None
    audio_filter_parts = []
    crop_diagnostics = []
    effects_rows = []
    filter_script_supported = _ffmpeg_supports_filter_complex_script()
    dynamic_crop_replacements = []
    optional_visual_replacements = []
    # Keep the legacy shot-only renderer compatible with persisted/test plans
    # that predate the source-bound Story visual contract.  New semantic Story
    # plans carry dialogue/role provenance and are held to the no-fallback
    # composition contract below.
    story_visual_contract = cinematic_story_plan and (
        options.get("product_profile") == STORY_PRODUCT_PROFILE or
        str(plan.get("semantic_status") or "") in {"local_conversation", "local_visual", "ai_semantic", "ai_character"} or
        any(bool(row.get("visual_subject_role")) for row in plan.get("segments") or []))
    story_segment_frames = (_segment_frame_counts(
        segments, int((plan.get("semantic_timeline") or {}).get("total_frames") or 0))
        if cinematic_story_plan else None)
    visual_profile = visual_editing.profile_for_plan(plan, options) if story_visual_contract else None
    finishing_v11 = bool(visual_profile and visual_profile["version"] == visual_finishing.POLICY)
    impact_index = visual_finishing.choose_impact(plan, visual_profile, options) if finishing_v11 else None
    if impact_index is not None:
        impact_segment = segments[impact_index]
        if ((plan.get("retained_dialogue_timeline") or {}).get("all_source_audio") or
                _segment_dialogue_windows(plan, impact_segment, impact_index,
                                          float(impact_segment.get("playback_speed") or 1.0))):
            impact_index = None
    external_plan = _is_narrative_character_edit(options) and bool(plan.get("external_director"))
    target_reference = plan.get("target_subject_reference") if _is_character_edit(options) else None
    require_target = _is_character_edit(options) and bool(target_reference)
    strict_vertical = active_speaker_plan or _is_narrative_character_edit(options) or require_target
    if strict_vertical and not options.get("smart_reframe"):
        raise ValueError("Strict vertical Character Edit requires smart reframe with target YuNet/SFace tracking.")
    grading = {"dramatic": (1.08, 0.94, -0.015), "dark_cinematic": (1.12, 0.82, -0.05), "emotional": (1.03, 0.92, 0.01),
               "epic": (1.10, 1.10, 0.0), "natural_film": (1.02, 1.0, 0.0), "phonk": (1.15, 1.16, -0.01)}[options["atmosphere"]]
    if "visual_preset" in options:
        visual_contrast, visual_saturation, visual_brightness = cinematic_finishing.visual_grade(options)
        grading = (visual_contrast, visual_saturation, visual_brightness)
    for i, seg in enumerate(segments):
        speed = float(seg.get("playback_speed") or 1.0)
        crop_meta = seg.get("crop") or {}
        external_anchor = seg.get("external_anchor") if external_plan else None
        saved_anchor = (external_anchor or crop_meta.get("crop_anchor") or {})
        anchor_class = str(saved_anchor.get("anchor_class") or crop_meta.get("anchor_class") or "")
        context_anchor = anchor_class == "context_face"
        crop_verified = bool(saved_anchor and saved_anchor.get("actual_safe_vertical"))
        zoom = float(crop_meta.get("zoom") or 1.0) if not external_anchor else 1.0
        if not crop_verified and (strict_vertical or story_visual_contract):
            zoom = 1.0
        if visual_profile is not None:
            # New policy owns punch-in; never stack an unproved pre-crop zoom.
            zoom = 1.0
        clip_duration = max(0.25, float(seg["timeline_out"]) - float(seg["timeline_in"]))
        audio_duration = max(0.02, float(seg["timeline_out"]) - float(seg["timeline_in"]))
        if zoom > 1:
            if options["dynamic_zoom"]:
                growth = f"(1+0.025*sin(2*PI*t/{clip_duration:.5f}))"
                scale = f"scale=w='1080*{zoom:.4f}*{growth}':h='1920*{zoom:.4f}*{growth}':eval=frame:force_original_aspect_ratio=increase:flags=lanczos"
            else:
                scale = f"scale=1080*{zoom:.4f}:1920*{zoom:.4f}:force_original_aspect_ratio=increase:flags=lanczos"
        else:
            scale = "scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos"
        if visual_profile is not None:
            scale = "scale=1080:1920:force_original_aspect_ratio=increase:force_divisible_by=2:flags=lanczos"
        center_x = float(crop_meta.get("center_x") or 0.5)
        center_y = float(crop_meta.get("center_y") or 0.5)
        if active_speaker_plan and str(crop_meta.get("mode") or "") in {"letterbox_safe", "adaptive_foreground"}:
            raise ValueError(f"Active Speaker Story rejected forbidden crop mode for segment {seg.get('source_id')}")
        if story_visual_contract and str(crop_meta.get("mode") or "") in {"letterbox_safe", "adaptive_foreground"}:
            raise ValueError(f"Cinematic Story rejected fallback crop mode for segment {seg.get('source_id')}")
        safe_letterbox = crop_meta.get("mode") == "letterbox_safe" and not strict_vertical
        crop_reason = "saved full-frame composition" if safe_letterbox else "manual crop"
        trajectory = []
        adaptive_foreground = False
        crop_details = {"sample_count": 0, "matched_count": 0, "coverage": 0.0,
                        "source_letterbox_detected": False, "target_reference_id": (target_reference or {}).get("id", "")}
        if saved_anchor and (external_anchor or crop_verified):
            saved_center = saved_anchor.get("crop_anchor_center") or [center_x, center_y]
            center_x, center_y = float(saved_center[0]), float(saved_center[1])
            trajectory = saved_anchor.get("trajectory") or []
            crop_reason = ("saved external Director strict-vertical trajectory" if external_anchor
                           else "saved source-backed active-speaker crop trajectory" if active_speaker_plan
                           else "saved source-backed Narrative crop anchor")
            crop_details = {"sample_count": len(trajectory), "matched_count": len(trajectory),
                            "coverage": float(saved_anchor.get("target_identity_detection_coverage") or 0)
                            if anchor_class == "target_character" else 0.0,
                            "source_letterbox_detected": False,
                            "target_reference_id": (target_reference or {}).get("id", "")}
        elif options["smart_reframe"] and (strict_vertical or not safe_letterbox):
            sampled_center, crop_reason, trajectory, crop_details = _sample_segment_crop(
                source, seg, source_info, cancel=cancel,
                target_reference=None if context_anchor else target_reference,
                require_target=require_target and not context_anchor,
                reference_box=_story_reference_box_for_sampling(crop_meta, story_visual_contract, anchor_class))
            if strict_vertical and sampled_center is None:
                raise ValueError(f"Strict vertical crop unavailable for segment {seg.get('source_id')}: {crop_reason}")
            safe_letterbox = sampled_center is None and not strict_vertical and not story_visual_contract
            if sampled_center is None and story_visual_contract:
                partial_trajectory = list(trajectory or [])
                static_center = None
                if not crop_details.get("source_letterbox_detected"):
                    # A failed full trajectory can still contain enough
                    # source-bound face evidence for one conservative crop.
                    # Use it only as a static anchor; never promote partial
                    # observations to a moving camera path.
                    static_center = cinematic_contract.safe_face_center(
                        [point.get("box") for point in partial_trajectory],
                        source_info["width"], source_info["height"])
                    if static_center is None and crop_meta.get("face_box"):
                        static_center = cinematic_contract.safe_face_center(
                            [crop_meta.get("face_box")], source_info["width"], source_info["height"])
                if static_center is not None:
                    center_x, center_y = static_center
                    crop_reason = "verified static face anchor; moving path not proven"
                    crop_details["composition_status"] = "STATIC_CONFIRMED"
                    crop_details["static_anchor_source"] = (
                        "partial_yunet_trajectory" if partial_trajectory else "saved_face_box")
                    trajectory = []
                else:
                    trajectory = []
                # Story remains a strict fullscreen 9:16 crop.  When the
                # local face pass cannot prove a stable trajectory, retain
                # the source scene's planned visual-subject center instead of
                # inventing a letterbox/blurred fallback.
                if static_center is None:
                    crop_reason = "source-backed visual subject center; local face refinement unavailable"
                    crop_details["composition_status"] = "NOT_PROVEN"
                # An unsuccessful sampler may still return partial detections.
                # They are diagnostic evidence only; never hand an unproven or
                # out-of-bounds trajectory to the Story renderer.
            if sampled_center is not None:
                center_x, center_y = sampled_center
                # The sampler has proved a named target track at frequent
                # points; the renderer must use that trajectory, not only its
                # first/middle/last static centre.
                scale = "scale=1080:1920:force_original_aspect_ratio=increase:force_divisible_by=2:flags=lanczos"
                if story_visual_contract and trajectory and not cinematic_contract.trajectory_crop_safe(
                        trajectory, source_info["width"], source_info["height"]):
                    # A proven static crop is safer than an unproven moving path.
                    static_center = cinematic_contract.safe_face_center(
                        [point.get("box") for point in trajectory], source_info["width"], source_info["height"])
                    if static_center is not None:
                        center_x, center_y = static_center
                        trajectory = []
                        crop_reason = "YuNet verified static face containment; unsafe moving path not applied"
            elif (require_target and trajectory and
                  not crop_details.get("source_letterbox_detected")):
                # A partial target trajectory is still useful for a restrained
                # foreground enlargement, but it is not promoted to a crop
                # unless the full containment proof passed.
                adaptive_foreground = True
        if strict_vertical and (safe_letterbox or adaptive_foreground):
            raise ValueError(f"Strict vertical composition rejected fallback for segment {seg.get('source_id')}")
        if story_visual_contract and (safe_letterbox or adaptive_foreground):
            raise ValueError(f"Cinematic Story rejected fallback composition for segment {seg.get('source_id')}")
        # Non-Story render modes do not build a crop trajectory, but the
        # diagnostics contract is shared by all modes.
        render_trajectory = []
        if safe_letterbox:
            scale = "scale=1080:1920:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos"
            crop = "pad=1080:1920:(ow-iw)/2:(oh-ih)/2:color=black"
        else:
            render_trajectory = (trajectory if story_visual_contract and len(trajectory) <= 24
                                 else _trajectory_for_render(trajectory))
            static_crop = cinematic_contract.crop_filter(center_x, center_y)
            crop = (cinematic_contract.crop_filter_trajectory(
                render_trajectory, source_in=float(seg.get("source_in") or 0), playback_speed=speed)
                    if render_trajectory else static_crop)
            if render_trajectory and not filter_script_supported:
                dynamic_crop_replacements.append((crop, static_crop, i))
        crop_mode = ("speaker_vertical" if active_speaker_plan else
                     "adaptive_foreground" if adaptive_foreground else
                     "letterbox_safe" if safe_letterbox else
                     "crop_dynamic" if trajectory else "crop_static")
        foreground_geometry = None
        if adaptive_foreground:
            foreground_geometry = _adaptive_foreground_geometry(
                source_info.get("width"), source_info.get("height"), center_x, center_y)
        crop_diagnostics.append({"source_id": seg.get("source_id"), "event_id": seg.get("event_id"),
                                 "mode": crop_mode,
                                 "timeline_in": round(float(seg.get("timeline_in") or 0), 6),
                                 "timeline_out": round(float(seg.get("timeline_out") or 0), 6),
                                 "reason": crop_reason, "center_x": center_x, "center_y": center_y,
                                 "trajectory": trajectory, "confidence": round(float(np.mean([x.get("confidence", 0) for x in trajectory])), 4) if trajectory else 0.0,
                                 "subject_coverage": crop_details.get("coverage", 0.0),
                                 "target_time_coverage": crop_details.get("coverage", 0.0),
                                 "sample_count": crop_details.get("sample_count", 0),
                                 "matched_count": crop_details.get("matched_count", 0),
                                 "inline_trajectory_points": crop_details.get("inline_trajectory_points"),
                                 "full_trajectory_points": crop_details.get("full_trajectory_points"),
                                 "inline_trajectory_reduced_for_command_line": bool(
                                     crop_details.get("inline_trajectory_reduced_for_command_line")),
                                 "inline_trajectory_render_mode": crop_details.get("inline_trajectory_render_mode"),
                                 "source_trajectory_points": len(trajectory),
                                 "source_letterbox_detected": bool(crop_details.get("source_letterbox_detected")),
                                 "target_reference_id": crop_details.get("target_reference_id", ""),
                                 "trajectory_applied": bool(render_trajectory),
                                 "fallback_reason": crop_reason if safe_letterbox else "none",
                                 "foreground_geometry": foreground_geometry,
                                 "target_subject": crop_meta.get("target_subject") or {},
                                 "anchor_class": anchor_class or "target_character",
                                 "identity_status": ((seg.get("visual_subject_evidence") or {}).get("status")
                                                     if cinematic_story_plan else
                                                     (external_anchor or {}).get("identity_status", "NOT_MEASURED")),
                                 "identity_credited": ((seg.get("visual_subject_role") == "speaking_subject" and
                                                        (seg.get("visual_subject_evidence") or {}).get("status") == "CONFIRMED")
                                                       if cinematic_story_plan else anchor_class != "context_face"),
                                  "active_speaker_required": active_speaker_plan,
                                  "visual_subject_role": seg.get("visual_subject_role"),
                                  "visual_subject_evidence": seg.get("visual_subject_evidence"),
                                  "speaker_id": crop_meta.get("speaker_id") or saved_anchor.get("speaker_id"),
                                 "face_track_id": crop_meta.get("face_track_id") or saved_anchor.get("face_track_id"),
                                 "active_speaker_evidence": crop_meta.get("active_speaker_evidence") or saved_anchor.get("active_speaker_evidence"),
                                 "source_bars": crop_meta.get("source_bars") or saved_anchor.get("source_bars")})
        eq = f"eq=contrast={grading[0]:.3f}:saturation={grading[1]:.3f}:brightness={grading[2]:.3f}" if options["color_grading"] and options.get("effect_color_grading", True) else "null"
        effect_options = dict(options)
        effect_options["effect_micro_zoom"] = bool(options.get("effect_micro_zoom") and
                                                   (crop_verified or crop_mode in STRICT_VERTICAL_MODES) and
                                                   crop_meta.get("zoom_safe", True))
        effect_graph, effect_row = cinematic_finishing.effect_filter(effect_options,
                                                                       crop_verified=crop_verified or crop_mode in STRICT_VERTICAL_MODES)
        if options.get("effect_micro_zoom") and not effect_options.get("effect_micro_zoom"):
            effect_row.setdefault("requested", {})["micro_zoom"] = True
            effect_row["micro_zoom"] = "BLOCKED_NO_COMPOSITION_RESERVE"
        if visual_profile is not None:
            segment_grade = visual_editing.segment_grade(visual_profile, options, seg)
            eq = (f"eq=contrast={segment_grade[0]:.3f}:saturation={segment_grade[1]:.3f}:brightness={segment_grade[2]:.3f}"
                  if segment_grade != (1.0, 1.0, 0.0) else "null")
            # Inline builds may fall back to the existing static anchor.
            # Check its centre too, independently of optional graph removal.
            reserve_trajectory = render_trajectory
            if render_trajectory and not filter_script_supported:
                reserve_trajectory = [*render_trajectory, {"center_x": center_x, "center_y": center_y}]
            new_graph, visual_row = visual_editing.segment_effects(
                visual_profile, plan, seg, options, trajectory=trajectory,
                render_trajectory=reserve_trajectory, width=source_info["width"], height=source_info["height"],
                fps=FPS, base_crop_safe=bool(render_trajectory and crop_meta.get("zoom_safe", True)
                    and not safe_letterbox and not adaptive_foreground
                    and not crop_details.get("source_letterbox_detected")
                    and cinematic_contract.trajectory_crop_safe(trajectory, source_info["width"], source_info["height"])),
                music_available=music_path is not None)
            if finishing_v11:
                finish_graph, finish_row = visual_finishing.finishing(
                    visual_profile, options, seg, segment_grade, index=i, impact_index=impact_index,
                    music_aligned=visual_editing._aligned_marker(plan, seg, music_path is not None))
                # All V1.1 finishing is optional and removed as a single unit
                # before changing the established crop/audio/caption contract.
                eq = "null"
                new_graph = ",".join(g for g in (finish_graph, new_graph) if g != "null") or "null"
                visual_row["finishing"] = finish_row
                visual_row["reference_evidence"] = visual_profile["reference_evidence"]
                visual_row["music_accents"] = finish_row["music_accents"]
            if visual_profile["enabled"]:
                effect_graph = ",".join(f for f in (effect_graph, new_graph) if f != "null") or "null"
                if new_graph != "null":
                    optional_visual_replacements.append((i, new_graph))
            else:
                effect_graph = "null"
                effect_row["applied"] = []
            effect_row["micro_zoom"] = visual_row["micro_zoom"]
            effect_row["music_accents"] = visual_row["music_accents"]
            effect_row["visual_editing"] = {**visual_row, "grade": list(segment_grade)}
            if eq == "null" and "bounded_color_grade" in effect_row["applied"]:
                effect_row["applied"].remove("bounded_color_grade")
        effect_row.update({"segment_index": i, "source_id": seg.get("source_id"), "anchor_class": anchor_class or "target_character"})
        effects_rows.append(effect_row)
        # Every video input and every transition result must share the same
        # frame clock.  Without an explicit timebase, concat can emit a
        # microsecond clock while a later source remains at 1/FPS, which
        # makes xfade fail before any frame is written.
        # Bound each decoded input before concat.  Input-side -t is only an
        # I/O bound and can decode an extra frame at a Matroska timestamp
        # boundary; without this filter concat can expose that tail at the
        # next timeline position.
        video_duration = max(0.0, float(seg["timeline_out"]) - float(seg["timeline_in"]))
        segment_frames = (story_segment_frames[i] if story_segment_frames is not None
                          else max(1, int(round(video_duration * FPS))))
        segment_trim = (f"trim=end_frame={segment_frames}" if cinematic_story_plan
                        else f"trim=duration={video_duration:.3f}")
        video_chain = (f"[{i}:v]setpts=PTS/{speed:.5f},fps={FPS},settb=1/{FPS},"
                       f"{segment_trim},setpts=N")
        if safe_letterbox:
            # Keep the source aspect ratio but replace dominant black bars by
            # a blurred, dimmed version of the same frame.
            foreground_scale = ("scale=1188:1920:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos"
                                if adaptive_foreground else
                                "scale=1080:1920:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos")
            overlay_x = (_ordered_clip_expression(f"(W-w)/2+(0.5-{center_x:.6f})*w", "W", "w")
                         if adaptive_foreground else "(W-w)/2")
            overlay_y = (_ordered_clip_expression(f"(H-h)/2+(0.5-{center_y:.6f})*h", "H", "h")
                         if adaptive_foreground else "(H-h)/2")
            filters.append(video_chain + f",split=2[bg{i}][fg{i}];[bg{i}]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=20:10,eq=brightness=-0.08[bgf{i}];[fg{i}]{foreground_scale},format=rgba[fgf{i}];[bgf{i}][fgf{i}]overlay=x='{overlay_x}':y='{overlay_y}',{eq},{light_video},setsar=1[v{i}]")
        else:
            # Mirror after source-space crop/tracking. Subtitles are burned
            # in a separate pass and must never be mirrored.
            filters.append(video_chain + f",{scale},{crop},{eq},{effect_graph},{light_video},setsar=1[v{i}]")
        video_labels.append((f"v{i}", float(seg["timeline_out"]) - float(seg["timeline_in"])))
        retain_audio = options.get("audio_mode") in {"dialogue_intro_music", "music_key_dialogue", "dialogue_music", "original_audio"} or options["keep_original_dialogue"]
        if retain_audio and source_has_audio:
            audio_format = cinematic_contract.canonical_audio()
            fit_segment = cinematic_contract.fit_audio_segment(audio_duration)
            intro_silence = ",volume=0" if options.get("audio_mode") == "dialogue_intro_music" and i > 0 else ""
            windows = _segment_dialogue_windows(plan, seg, i, speed)
            audio_ref = _audio_input_ref(i, audio_ordinal)
            if windows and not (plan.get("retained_dialogue_timeline") or {}).get("all_source_audio"):
                window_labels = []
                for wi, (start, end) in enumerate(windows):
                    label = f"dw{i}_{wi}"
                    delay_ms = max(0, int(round(start * 1000)))
                    filters.append(f"{audio_ref}{audio_format},atempo={speed:.5f},asetpts=N/SR/TB,"
                                  f"atrim=start={start:.3f}:end={end:.3f},"
                                  f"asetpts=N/SR/TB,adelay={delay_ms}:all=1[{label}]")
                    window_labels.append(label)
                mix = window_labels[0]
                if len(window_labels) > 1:
                    mix = f"dm{i}"
                    filters.append("".join(f"[{label}]" for label in window_labels) +
                                  f"amix=inputs={len(window_labels)}:duration=longest:dropout_transition=0:normalize=0[{mix}]")
                filters.append(f"[{mix}]{audio_format},{fit_segment}{intro_silence}[a{i}]")
            elif (plan.get("retained_dialogue_timeline") or {}).get("all_source_audio") or options.get("audio_mode") not in {
                    "dialogue_intro_music", "music_key_dialogue", "dialogue_music"}:
                filters.append(f"{audio_ref}{audio_format},atempo={speed:.5f},asetpts=N/SR/TB,{fit_segment}{intro_silence}[a{i}]")
            else:
                # Keep non-dialogue montage shots silent in dialogue modes so
                # uncaptioned source speech cannot survive into the final MP4.
                filters.append(f"anullsrc=r=48000:cl=stereo,{audio_format},{fit_segment}{intro_silence}[a{i}]")
            audio_labels.append((f"a{i}", float(seg["timeline_out"]) - float(seg["timeline_in"])))
    current = video_labels[0][0]
    accumulated = video_labels[0][1]
    for i in range(1, len(video_labels)):
        label, length = video_labels[i]
        trans = _transition_from_segment(segments[i], i)
        if trans:
            out = f"vx{i}"
            filters.append(f"[{current}][{label}]xfade=transition=fade:duration={trans:.3f}:offset={accumulated - trans:.3f},settb=1/{FPS},setpts=N[{out}]")
            current, accumulated = out, accumulated + length - trans
        else:
            out = f"vx{i}"
            filters.append(f"[{current}][{label}]concat=n=2:v=1:a=0,settb=1/{FPS},setpts=N[{out}]")
            current, accumulated = out, accumulated + length
    finish = _story_video_finish_filter(planned_duration,
                                         active_speaker_plan=active_speaker_plan,
                                         cinematic_story_plan=cinematic_story_plan,
                                         planned_frames=int((plan.get("semantic_timeline") or {}).get("total_frames") or
                                                            round(planned_duration * FPS)))
    filters.append(f"[{current}]{finish}[vout]")
    audio = None
    if audio_labels:
        audio = audio_labels[0][0]
        audio_accumulated = audio_labels[0][1]
        for i in range(1, len(audio_labels)):
            label, length = audio_labels[i]
            trans = _transition_from_segment(segments[i], i)
            out = f"ax{i}"
            if trans:
                filters.append(f"[{audio}][{label}]acrossfade=d={trans:.3f}:c1=tri:c2=tri[{out}]")
            else:
                filters.append(f"[{audio}][{label}]concat=n=2:v=0:a=1[{out}]")
            audio = out
            audio_accumulated = audio_accumulated + length - trans
        # The raw selected-audio component is rendered in a separate local
        # ffmpeg pass below.  Keep only one connected branch in the primary
        # graph; an unused asplit output makes ffmpeg reject the whole graph.
        filters.append(f"[{audio}]anull[audio_for_processing]")
        original_audio_component_label = "external_original_audio_component"
        audio = "audio_for_processing"
        if music_path:
            filters.append(_music_filter(plan, options, music_index, planned_duration))
            # The music component is also rendered separately from the same
            # source-bound plan.  Do not leave an unconnected stem in the
            # primary graph.
            filters.append("[music]anull[music_for_mix]")
            filters.append(f"[{audio}]volume={float(options.get('speech_volume_db', 0.0)):.2f}dB,"
                           + cinematic_contract.speech_audio() + "[voice_mixed]")
            filters.append("[voice_mixed]anull[voice_priority]")
            # The dialogue component is rendered separately from the same
            # source-bound plan.  Keep the primary graph single-branch so
            # ffmpeg does not reject an unmapped diagnostic stem.
            filters.append("[voice_priority]anull[voice_for_mix]")
            voice_component_label = "external_dialogue_component"
            music_component_label = "external_music_component"
            # One final mix policy owns loudness and true-peak headroom for
            # every edit mode.  The old Character branch used a second target
            # and a -4 dB limiter, which made the result quieter while still
            # leaving historical AAC results close to 0 dBTP.
            final_audio_normalizer = cinematic_contract.normalized_audio()
            music_mix = "music_for_mix"
            if options.get("audio_mode") == "dialogue_intro_music":
                pass
            elif options["audio_ducking"]:
                # The music input already carries the deterministic 0–12 dB
                # VAD/phrase envelope.  It is the same labelled stream used
                # by the final graph and by music-component.wav; an unrelated
                # sidechain reconstruction could pass stem-only checks while
                # leaving the AAC result speech-free.
                intro_delay = float((plan.get("retained_dialogue_timeline") or {}).get("music_start_after_intro") or 0.0)
                if options.get("audio_mode") == "dialogue_intro_music" and intro_delay > 0:
                    filters.append(f"[music_for_mix]volume=0:enable='lt(t,{intro_delay:.3f})'[ducked_music_gated]")
                    music_mix = "ducked_music_gated"
            # The music-only reference is rendered in a separate local pass;
            # retaining a second branch here would leave it unmapped after
            # the primary MP4-only invocation was simplified.
            filters.append(f"[{music_mix}]anull[music_for_program]")
            filters.append(f"[music_for_program][voice_for_mix]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0,{final_audio_normalizer}[aout]")
            music_only_reference_label = "external_music_only_reference"
            audio = "aout"
        else:
            filters.append(f"[{audio}]volume={float(options.get('speech_volume_db', 0.0)):.2f}dB,"
                           + cinematic_contract.speech_audio() + "[voice_normalized]")
            # The final program and the auditable speech component must use
            # distinct consumers of the same graph output. Mapping [aout]
            # The dialogue component is rendered in a separate local pass;
            # an unused asplit output makes the primary graph invalid.
            filters.append("[voice_normalized]anull[aout]")
            voice_component_label = "external_dialogue_component"
        audio = "aout"
    elif music_path:
        filters.append(_music_filter(plan, options, music_index, planned_duration).replace("[music]", "[aout]"))
        music_component_label = "aout"
        audio = "aout"
    if audio:
        filters.append(f"[{audio}]{light_uniquization.audio_filter(light_profile)}[light_program_audio]")
        audio = "light_program_audio"
    filter_graph = ";".join(filters)
    # On FFmpeg builds without the script option, reduce the existing
    # source-bound crop trajectory before dropping the new optional visual
    # unit.  A static anchor is already checked against the optional punch-in
    # reserve, so this preserves V1.1 finishing whenever the shorter graph
    # fits.  Only the optional unit is removed as a last resort.
    if (not filter_script_supported and dynamic_crop_replacements and
            not _inline_filter_graph_fits(cmd + ["-filter_complex"], filter_graph)):
        for dynamic_crop, static_crop, segment_index in dynamic_crop_replacements:
            filter_graph = filter_graph.replace(dynamic_crop, static_crop, 1)
            row = crop_diagnostics[segment_index]
            row["inline_trajectory_points"] = 0
            row["full_trajectory_points"] = len(row.get("trajectory") or [])
            row["inline_trajectory_reduced_for_command_line"] = True
            row["inline_trajectory_render_mode"] = "static_safe_anchor"
            row["trajectory_applied"] = False
        crop_diagnostics_note = "inline graph exceeded Windows command-line budget; static anchors retained"
    else:
        crop_diagnostics_note = "inline trajectory applied"
    if (not filter_script_supported and optional_visual_replacements and
            not _inline_filter_graph_fits(cmd + ["-filter_complex"], filter_graph)):
        filter_graph = visual_editing.drop_inline_effects(
            filter_graph, optional_visual_replacements, effects_rows, light_video)
    (output.parent / "render-filter-graph.txt").write_text(filter_graph, encoding="utf-8")
    # Keep the filter graph out of the Windows command line. Full-source
    # Active Speaker plans can contain hundreds of source-bound segments;
    # passing the graph inline then fails before FFmpeg starts with WinError
    # 206. The persisted graph is the exact same bytes used by FFmpeg.
    filter_graph_path = output.parent / "render-filter-graph.txt"
    if filter_script_supported:
        cmd += ["-filter_complex_script", str(filter_graph_path.resolve())]
    else:
        # Older system FFmpeg builds used by the local regression harness do
        # not expose the graph-file option. Their fixtures are intentionally
        # short enough for the inline graph; production full-source renders
        # run with a capability-checked FFmpeg that uses the file above.
        cmd += ["-filter_complex", filter_graph]
    cmd += ["-map", "[vout]"]
    if audio:
        cmd += ["-map", f"[{audio}]"]
    else:
        cmd += ["-an"]
    output.parent.mkdir(parents=True, exist_ok=True)
    render_contract = {"timeline_version": plan.get("timeline_version", TIMELINE_VERSION),
                       "fps": FPS, "planned_duration": round(planned_duration, 3),
                       "mirror_video": light_profile["mirror"],
                       "light_uniquization": {**light_profile, "audio_applied": bool(audio)},
                       "product_profile": options.get("product_profile", ""),
                       "transition_source": "edit-plan.json",
                       "crop_diagnostics_note": crop_diagnostics_note,
                       "strict_vertical_required": bool(strict_vertical),
                       "active_speaker_vertical_required": bool(active_speaker_plan),
                       "forbidden_render_modes": (["letterbox_safe", "adaptive_foreground", "blur_background", "pad", "horizontal_passthrough"]
                                                     if active_speaker_plan or cinematic_story_plan else []),
                       "visual_subject_roles": sorted(STORY_VISUAL_SUBJECT_ROLES) if story_visual_contract else [],
                       "output_trim": round(planned_duration, 3),
                       "crop_diagnostics": crop_diagnostics,
                       "audio_selection": selected_audio,
                       "audio_components": {"original": "original-audio-component.wav" if original_audio_component_label else "NOT_AVAILABLE",
                                            "dialogue": "dialogue-component.wav" if voice_component_label else "NOT_AVAILABLE"},
                       "ducking": (plan.get("retained_dialogue_timeline") or {}).get("ducking", {}),
                       "segments": [{"source_id": str(seg.get("source_id") or ""),
                                     "source_in": seg.get("source_in"), "source_out": seg.get("source_out"),
                                     "timeline_in": seg.get("timeline_in"), "timeline_out": seg.get("timeline_out"),
                                     "playback_speed": seg.get("playback_speed", 1.0),
                                     "transition_overlap": _transition_from_segment(seg, index)}
                                    for index, seg in enumerate(segments)]}
    _json_write(output.parent / "render-contract.json", render_contract)
    _json_write(output.parent / "crop-diagnostics.json", {"version": "cinematic-crop-6c1", "segments": crop_diagnostics,
                                                            "detector": "YuNet frequent sampling with cross-event target appearance matching",
                                                            "trajectory_renderer": "ffmpeg dynamic crop window from smoothed normalized centres",
                                                            "identity_note": "Every character-edit crop is tied to the Director-approved target reference; arbitrary face tracks are rejected."})
    _json_write(output.parent / "effects-report.json", {
        "version": "cinematic-effects-6f1", "preset": options.get("visual_preset", "natural_cinematic"),
        "intensity_percent": options.get("effects_intensity_percent", 25),
        "individual_effects": {key: bool(options.get(key)) for key in cinematic_finishing.EFFECT_KEYS.values()},
        "rows": effects_rows, "random_distortions": False, "subtitle_filter_isolated": True,
        "visual_editing_profile": visual_profile,
        "semantic_impact_segment_index": impact_index,
        "visual_editing_evidence": "PLANNED_FILTER_GRAPH_NOT_ARTISTIC_ACCEPTANCE" if visual_profile else "LEGACY",
        "light_uniquization": {**light_profile, "audio_applied": bool(audio)},
        "quality_policy": {"micro_zoom": "only_with_saved_or_measured_strict_crop",
                            "no_mirroring": not light_profile["mirror"],
                            "mirror_video": light_profile["mirror"],
                            "no_letterbox_or_blur_for_narrative_character": bool(strict_vertical)},
    })
    # Render into a unique candidate and publish only after the complete
    # encode, caption pass and music fingerprint check succeed.  A repeat
    # render must never destroy the last successful result while it is being
    # checked.
    candidate = output.with_name(f"{output.stem}.candidate-{uuid.uuid4().hex}{output.suffix}")
    caption_events = cinematic_contract.ass_dialogue_count(captions_ass) if options.get("caption_mode") != "off" and options.get("audio_mode") != "music_only" else 0
    render_output = candidate.with_name(candidate.stem + ".base.mp4") if caption_events else candidate
    graph_speech_stem = output.parent / "dialogue-component.wav"
    graph_original_audio = output.parent / "original-audio-component.wav"
    graph_music_stem = output.parent / "music-component.wav"
    graph_music_only_reference = output.parent / "music-only-reference.wav"
    planned_duration = planned_duration or accumulated
    story_planned_frames = int((plan.get("semantic_timeline") or {}).get("total_frames") or
                               round(planned_duration * FPS))
    output_time_limit = [] if cinematic_story_plan else ["-t", f"{planned_duration:.3f}"]
    cmd += output_time_limit + ["-c:v", "libx264", "-preset", "medium", "-crf", "19", "-r", "30", "-pix_fmt", "yuv420p",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"]
    if cinematic_story_plan:
        cmd += ["-frames:v", str(story_planned_frames)]
    if audio:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-ac", "2"]
    cmd += cinematic_finishing.ffmpeg_metadata_args(options.get("export_metadata") or {},
                                                     audio_language=options.get("audio_language") or options.get("caption_language") or "")
    cmd += ["-movflags", "+faststart", str(render_output)]
    # Keep the primary encode single-purpose.  Mapping the MP4 plus several
    # PCM/WAV outputs in one FFmpeg invocation made Windows builds fail while
    # opening one of the secondary audio encoders, leaving no primary output.
    # The auditable stems are rendered locally below from the same source-bound
    # plan, so this split does not change the selected media or any AI state.
    began = time.monotonic()
    try:
        try:
            _ffmpeg_cancel(cmd, cancel=cancel)
        except Cancelled:
            raise
        except RuntimeError as exc:
            # Retry once only for a filter-graph error, with the original
            # optional visual unit removed. Never retry cancellation, IO or
            # encoder errors as if they were artistic-filter failures.
            graph_error = any(marker in str(exc).lower() for marker in (
                "no such filter", "error initializing filter", "error configuring filter graph",
                "failed to configure output pad", "error reinitializing filters", "error applying option"))
            if not (finishing_v11 and graph_error and optional_visual_replacements):
                raise
            reduced = visual_editing.drop_inline_effects(
                filter_graph, optional_visual_replacements, effects_rows, light_video,
                reason="SKIPPED_OPTIONAL_FILTER_ERROR")
            if reduced == filter_graph:
                raise
            filter_graph = reduced
            filter_graph_path.write_text(filter_graph, encoding="utf-8")
            if not filter_script_supported:
                cmd[cmd.index("-filter_complex") + 1] = filter_graph
            report_path = output.parent / "effects-report.json"
            report = _json_read(report_path, {})
            report["rows"] = effects_rows
            report["optional_visual_fallback"] = "SKIPPED_OPTIONAL_FILTER_ERROR"
            _json_write(report_path, report)
            _ffmpeg_cancel(cmd, cancel=cancel)
        if original_audio_component_label:
            _render_dialogue_component(source, plan, {**options, "audio_mode": "original_audio",
                                                       "_raw_source_audio_component": True},
                                       graph_original_audio, cancel=cancel)
        if music_only_reference_label and music_path:
            _render_music_component(music_path, plan, options, graph_music_only_reference, cancel=cancel)
        if render_output != candidate:
            ass_file = str(captions_ass.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
            fonts_dir = str(config.FONTS_DIR.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
            subtitle_filter = f"ass=filename='{ass_file}':fontsdir='{fonts_dir}'"
            caption_cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(render_output), "-vf", subtitle_filter,
                           "-map", "0:v:0", "-map", "0:a?", "-c:v", "libx264", "-preset", "medium", "-crf", "19",
                           "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
                           "-r", str(FPS), "-fps_mode", "cfr",
                           "-c:a", "copy"]
            if not cinematic_story_plan:
                caption_cmd += ["-t", f"{planned_duration:.3f}"]
            if cinematic_story_plan:
                caption_cmd += ["-frames:v", str(story_planned_frames)]
            caption_cmd += cinematic_finishing.ffmpeg_metadata_args(options.get("export_metadata") or {},
                                                                      audio_language=options.get("audio_language") or options.get("caption_language") or "")
            caption_cmd += ["-movflags", "+faststart", str(candidate)]
            _ffmpeg_cancel(caption_cmd, cancel=cancel)
        caption_comparison = _compare_caption_frames(candidate, render_output if render_output != candidate else None,
                                                      output.parent / "captions-timeline.json",
                                                      str((plan.get("captions") or {}).get("position") or options.get("caption_position") or "bottom"))
        _json_write(output.parent / "caption-pixel-comparison.json", caption_comparison)
        audio_stems = {"status": "NOT_APPLICABLE", "speech_component": None, "music_component": None}
        stem_errors = []
        if voice_component_label:
            stem_path = graph_speech_stem
            try:
                _render_dialogue_component(source, plan, options, stem_path, cancel=cancel)
                audio_stems["speech_component"] = {"file": stem_path.name, "graph": "same-final-filter-graph", **_audio_metrics(stem_path)}
            except Exception as exc:  # noqa: BLE001
                stem_errors.append(f"speech_component: {str(exc)[:180]}")
        if music_component_label and music_path:
            stem_path = graph_music_stem
            try:
                _render_music_component(music_path, plan, options, stem_path, cancel=cancel)
                audio_stems["music_component"] = {"file": stem_path.name, "graph": "same-final-filter-graph", **_audio_metrics(stem_path)}
            except Exception as exc:  # noqa: BLE001
                stem_errors.append(f"music_component: {str(exc)[:180]}")
            audio_stems["status"] = "MEASURED" if not stem_errors else "PARTIAL"
            if stem_errors:
                audio_stems["errors"] = stem_errors
        if music_only_reference_label and graph_music_only_reference.is_file():
            audio_stems["music_only_reference"] = {
                "file": graph_music_only_reference.name,
                "graph": "same-final-filter-graph-same-final-normalizer",
                **_audio_metrics(graph_music_only_reference),
            }
        retained_dialogue = plan.get("retained_dialogue_timeline") or {}
        retained_windows = (retained_dialogue.get("immutable_speech_intervals") or
                            retained_dialogue.get("audio_windows") or retained_dialogue.get("windows") or [])
        speech_window_metrics = {"status": "NOT_APPLICABLE"}
        music_window_metrics = {"status": "NOT_APPLICABLE"}
        speech_stem = output.parent / "dialogue-component.wav"
        music_stem = output.parent / "music-component.wav"
        if speech_stem.is_file() and retained_windows:
            speech_window_metrics = _audio_window_metrics(speech_stem, retained_windows)
        if music_stem.is_file() and retained_windows:
            music_window_metrics = _audio_window_metrics(music_stem, retained_windows)
        balance = {"status": "NOT_APPLICABLE", "reason": "No confirmed background music was selected."}
        if music_path and speech_window_metrics.get("status") == "MEASURED" and music_window_metrics.get("status") == "MEASURED":
            speech_db = speech_window_metrics.get("speech_window_rms_dbfs")
            music_db = music_window_metrics.get("speech_window_rms_dbfs")
            if speech_db is not None and music_db is not None:
                difference = round(float(speech_db) - float(music_db), 3)
                balance = {"status": "MEASURED", "active_speech_minus_music_db": difference,
                           "target_db": [6, 10], "within_default_target": 6.0 <= difference <= 10.0,
                           "method": "decoded component WAV stems over immutable retained-dialogue windows"}
        final_mix_metrics = _audio_metrics(candidate)
        final_mix_metrics["true_peak"] = _true_peak_metrics(candidate)
        final_mix_metrics["loudness"] = _loudness_metrics(candidate)
        final_audio_asr = _final_audio_asr(candidate, str(options.get("audio_language") or options.get("caption_language") or "")) \
            if options.get("audio_mode") in {"dialogue_intro_music", "music_key_dialogue", "dialogue_music", "original_audio"} else {"status": "NOT_APPLICABLE"}
        final_audio_verification = _verify_final_audio_presence(
            candidate, speech_stem, retained_windows, final_audio_asr.get("words") or [],
            graph_music_only_reference) \
            if speech_stem.is_file() else {"status": "NOT_AVAILABLE", "reason": "dialogue component was not rendered"}
        source_audio_preservation = _verify_source_audio_preservation(
            source, graph_original_audio, plan, options, audio_ordinal) if graph_original_audio.is_file() else {
                "status": "NOT_AVAILABLE", "reason": "raw selected audio component was not rendered"}
        dialogue_component_alignment = _verify_source_audio_preservation(
            source, speech_stem, plan, options, audio_ordinal) if speech_stem.is_file() else {
                "status": "NOT_AVAILABLE", "reason": "dialogue component was not rendered"}
        final_mix_wav = output.parent / "final-mix.wav"
        try:
            media.run(["ffmpeg", "-y", "-v", "error", "-i", str(candidate), "-vn", "-ac", "2", "-ar", "48000",
                       "-c:a", "pcm_s16le", str(final_mix_wav)], timeout=180)
        except Exception as exc:  # noqa: BLE001
            stem_errors.append(f"final_mix: {str(exc)[:180]}")
        _json_write(output.parent / "audio-metrics.json", {"version": "cinematic-audio-6f1", "stems": audio_stems,
                                                             "final_mix": final_mix_metrics,
                                                             "final_mix_windows": _audio_window_metrics(candidate, retained_windows),
                                                             "speech_component_windows": speech_window_metrics,
                                                             "music_component_windows": music_window_metrics,
                                                             "source_audio_verification": retained_dialogue.get("source_audio_verification", {}),
                                                             "source_audio_preservation": source_audio_preservation,
                                                             "dialogue_component_alignment": dialogue_component_alignment,
                                                             "final_audio_verification": final_audio_verification,
                                                             "final_audio_asr": final_audio_asr,
                                                             "speech_music_balance": balance,
                                                             "gain_settings": {"speech_volume_db": options.get("speech_volume_db", 0.0),
                                                                               "music_volume_db": options.get("music_volume_db", -8.0),
                                                                               "ducking": bool(options.get("audio_ducking")),
                                                                               "ducking_depth_db": options.get("ducking_depth_db", 6),
                                                                               "attack_ms": options.get("ducking_attack_ms", 80),
                                                                               "release_ms": options.get("ducking_release_ms", 350)},
                                                             "speech_priority": {"target_speech_lufs": "-16..-18 approximate",
                                                                                  "music_below_speech_db": [6, 10],
                                                                                  "attack_ms": options.get("ducking_attack_ms", 80),
                                                                                  "release_ms": options.get("ducking_release_ms", 350),
                                                                                  "true_peak_limit": "-1 dBTP",
                                                                                  "intelligibility": "NOT_VERIFIED_BY_RMS"}})
        ducking_expression = _ducking_volume_expression(plan, options)
        ducking_windows = (retained_dialogue.get("ducking") or {}).get("windows") or []
        ducking_merged = []
        for row in sorted(ducking_windows, key=lambda item: (float(item.get("start") or 0), float(item.get("end") or 0))):
            start, end = float(row.get("start") or 0), float(row.get("end") or 0)
            if end <= start:
                continue
            if ducking_merged and start <= ducking_merged[-1][1]:
                ducking_merged[-1][1] = max(ducking_merged[-1][1], end)
            else:
                ducking_merged.append([start, end])
        _json_write(output.parent / "ducking-envelope-report.json", {
            "version": "cinematic-ducking-6c5", "profile": {
                "depth_db": options.get("ducking_depth_db", 6),
                "attack_ms": options.get("ducking_attack_ms", 80),
                "release_ms": options.get("ducking_release_ms", 350),
                "target_speech_music_db": [6, 10]},
            "input_windows": ducking_windows, "union_windows": [
                {"start": round(row[0], 3), "end": round(row[1], 3)} for row in ducking_merged],
            "single_envelope_filter": ducking_expression.count("volume=") == 1,
            "expression": ducking_expression,
            "overlap_policy": "union_minimum_gain_no_multiplication",
            "status": "PASS" if not ducking_windows or ducking_expression.count("volume=") == 1 else "FAIL"})
        caption_timeline = _json_read(output.parent / "captions-timeline.json", {})
        caption_phrases = caption_timeline.get("phrases") if isinstance(caption_timeline, dict) else []
        final_words = final_audio_asr.get("words") or []
        covered_final_words = sum(
            1 for word in final_words
            if any(float(phrase.get("end") or 0) > float(word.get("s") or 0) and
                   float(phrase.get("start") or 0) < float(word.get("e") or 0)
                   for phrase in caption_phrases or []))
        uncovered_intervals = []
        boundary_matches = []
        for row in retained_windows:
            covered, reason = _caption_covers_speech_window(row, caption_phrases or [])
            if not covered:
                uncovered_intervals.append(row)
            elif reason == "source_boundary_adjacency":
                boundary_matches.append({"source_segment": row.get("source_segment"),
                                         "source_s": row.get("source_s"),
                                         "source_e": row.get("source_e"),
                                         "reason": reason})
        caption_coverage = {"version": "cinematic-caption-coverage-6c5",
                            "status": "PASS" if not uncovered_intervals and (not retained_windows or caption_phrases) else "FAIL",
                            "speech_intervals": len(retained_windows), "caption_phrases": len(caption_phrases or []),
                            "uncovered_intervals": uncovered_intervals,
                            "source_boundary_matches": boundary_matches,
                            "final_asr_word_count": len(final_words), "final_asr_words_covered": covered_final_words,
                            "final_asr_coverage_fraction": round(covered_final_words / len(final_words), 4) if final_words else None,
                            "source": "decoded-final-AAC-ASR-plus-immutable-source-VAD-intervals"}
        _json_write(output.parent / "caption-coverage-report.json", caption_coverage)
        _json_write(output.parent / "speech-preservation-report.json", {
            "version": "cinematic-speech-preservation-6c5",
            "policy": retained_dialogue.get("source_audio_policy"),
            "immutable_source_intervals": retained_dialogue.get("immutable_source_intervals") or [],
            "immutable_speech_intervals": retained_windows,
            "source_audio_preservation": source_audio_preservation,
            "dialogue_component_alignment": dialogue_component_alignment,
            "same_graph_final_verification": final_audio_verification,
            "final_aac_asr": final_audio_asr,
            "status": "PASS" if source_audio_preservation.get("status") in {"PASS", "NOT_APPLICABLE"} and
                              final_audio_verification.get("status") in {"PASS", "NOT_APPLICABLE"} else "FAIL",
            "note": "Signal comparison is mechanical evidence; human listening remains a separate acceptance gate."})
        if final_audio_verification.get("status") == "FAIL":
            raise RuntimeError("Final AAC speech verification failed; immutable dialogue intervals were preserved and the mix was rejected.")
        if music_path:
            selected_duration = max(0.0, float(validate_music(music_path)["duration"]) - float(plan.get("music_offset") or 0))
            # A deliberately short explicit track may be followed by silence, but
            # it must never be looped.  Verify the exact selected bytes for the
            # portion that can actually be present in the output.
            music_delay = float((plan.get("retained_dialogue_timeline") or {}).get("music_start_after_intro") or 0) if options.get("audio_mode") == "dialogue_intro_music" else 0.0
            # Dialogue legitimately changes the final mix spectrum. Verify the
            # selected track against the independently decoded music component;
            # the component metrics and final mix duration prove inclusion in
            # the rendered program.
            verification_target = music_stem if music_stem.is_file() else candidate
            music_verification = verify_rendered_music(
                verification_target, music_path, float(plan.get("music_offset") or 0),
                min(max(0.0, planned_duration - music_delay), selected_duration),
                rendered_start=music_delay)
            music_verification["verification_target"] = verification_target.name
        else:
            music_verification = None
        if music_path and music_verification.get("status") != "present":
            raise RuntimeError("The selected music could not be confirmed in the rendered audio; the edit was not published as ready.")
        output_info = _probe(candidate)
        actual_duration = float(output_info.get("duration") or 0)
        expected_video_frames = int((plan.get("semantic_timeline") or {}).get("total_frames") or 0)
        actual_video_frames = int(output_info.get("video_frames") or 0)
        frame_accounted = (not cinematic_story_plan or not expected_video_frames or
                           actual_video_frames == expected_video_frames)
        video_duration_matches = cinematic_contract.duration_matches(
            output_info.get("video_duration"), planned_duration, DURATION_TOLERANCE)
        # FFmpeg stream timestamps can describe the final frame as N-1/N at
        # a boundary even when the encoded frame count is exact.  Story owns
        # an integer-frame timeline, so an exact saved frame count is the
        # authoritative duration evidence for this path.
        if cinematic_story_plan and expected_video_frames:
            if not frame_accounted:
                raise RuntimeError(
                    f"The video frame count does not match the edit timeline: "
                    f"actual={actual_video_frames}, expected={expected_video_frames}.")
        elif not video_duration_matches:
            raise RuntimeError("The video stream duration does not match the edit timeline.")
        if audio and not cinematic_contract.duration_matches(output_info.get("audio_duration"), planned_duration, DURATION_TOLERANCE):
            raise RuntimeError(f"The audio stream duration does not match the edit timeline: "
                               f"actual={output_info.get('audio_duration')!r}s, planned={planned_duration:.3f}s.")
        probe_raw = media.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(candidate)], timeout=120)
        probe_data = json.loads(probe_raw)
        probe_streams = probe_data.get("streams") or []
        format_tags = (probe_data.get("format") or {}).get("tags") or {}
        data_streams = [str(row.get("codec_type") or "") for row in probe_streams
                        if str(row.get("codec_type") or "") not in {"video", "audio"}]
        requested_metadata = options.get("export_metadata") or {}
        expected_language = cinematic_finishing.normalize_mp4_language(
            requested_metadata.get("language") or options.get("audio_language") or options.get("caption_language") or "")
        actual_streams = [{"index": row.get("index"), "codec_type": row.get("codec_type"),
                           "codec_name": row.get("codec_name"),
                           "language": (row.get("tags") or {}).get("language"),
                           "color_primaries": row.get("color_primaries"),
                           "color_transfer": row.get("color_transfer"),
                           "colorspace": row.get("color_space"),
                           "color_range": row.get("color_range")}
                          for row in probe_streams]
        actual_audio_languages = [row.get("language") for row in actual_streams if row.get("codec_type") == "audio"]
        actual_video_languages = [row.get("language") for row in actual_streams if row.get("codec_type") == "video"]
        metadata_ok = (not data_streams and len(probe_streams) == 2 and
                       {str(row.get("codec_type") or "") for row in probe_streams} == {"video", "audio"} and
                       (not expected_language or (actual_audio_languages and actual_audio_languages[0] == expected_language)))
        _json_write(output.parent / "metadata-report.json", {
            "version": "cinematic-metadata-6f1", "requested": requested_metadata,
            "actual_format_tags": {key: format_tags.get(key) for key in ("title", "description", "artist", "author", "comment", "language", "creation_time", "copyright") if format_tags.get(key)},
            "stream_types": [str(row.get("codec_type") or "") for row in probe_streams],
            "streams": actual_streams, "data_streams": data_streams, "chapters": "NOT_COPIED",
            "container_stream_language": {"expected_iso_639_2": expected_language,
                                           "video": actual_video_languages, "audio": actual_audio_languages},
            "encoder": format_tags.get("encoder"),
            "color_policy": "BT.709 video metadata is retained from the final post-subtitle pass.",
            "provenance_artifact": "source-provenance.json",
            "inherited_source_metadata": "CLEARED_EXPLICITLY", "status": "PASS" if metadata_ok else "BLOCKED",
            "policy": "Only explicitly supplied metadata and valid video/audio coding metadata are retained; author and rights are not inferred.",
        })
        _json_write(output.parent / "source-provenance.json", cinematic_finishing.source_provenance(
            source={**source_info, "name": source.name}, source_sha256=str(plan.get("source_sha256") or "NOT_RECORDED"),
            music={"track_id": plan.get("track_id") or options.get("music_track_id") or ""},
            license_data=plan.get("license") or {}, external_director=plan.get("external_director")))
        # New Story packages must be bound to the successfully promoted final
        # result, not a render candidate that may still fail the Quality Gate.
        if options.get("product_profile") != STORY_PRODUCT_PROFILE:
            _json_write(output.parent / "publication-metadata.json", cinematic_finishing.publication_package(
                metadata=requested_metadata, plan=plan, license_data=plan.get("license") or {}, output_name=output.name))
        foreground_pixels = _foreground_pixel_verification(candidate, plan, crop_diagnostics)
        for item in foreground_pixels.get("segments") or []:
            index = int(item.get("segment_index") or 0)
            if 0 <= index < len(crop_diagnostics):
                crop_diagnostics[index]["foreground_pixel_verification"] = item
        render_contract["crop_diagnostics"] = crop_diagnostics
        _json_write(output.parent / "render-contract.json", render_contract)
        _json_write(output.parent / "crop-diagnostics.json", {"version": "cinematic-crop-6c3",
                                                                  "segments": crop_diagnostics,
                                                                  "detector": "YuNet frequent sampling with cross-event target appearance matching",
                                                                  "trajectory_renderer": "ffmpeg dynamic crop window from smoothed normalized centres",
                                                                  "foreground_renderer": "ordered adaptive overlay bounds with decoded pixel verification",
                                                                  "identity_note": "Every character-edit crop is tied to the Director-approved target reference; arbitrary face tracks are rejected."})
        _json_write(output.parent / "foreground-pixel-verification.json", foreground_pixels)
        candidate.replace(output)
        contact_sheet = _write_contact_sheet(output, output.parent / "contact-sheet.jpg", planned_duration)
    finally:
        candidate.unlink(missing_ok=True)
        if render_output != candidate:
            render_output.unlink(missing_ok=True)
    return {"render_seconds": round(time.monotonic() - began, 3), "duration": round(planned_duration, 3),
            "planned_duration": round(planned_duration, 3), "actual_duration": round(actual_duration, 6),
            "width": 1080, "height": 1920,
            "fps": FPS, "audio": bool(audio), "music_verification": music_verification,
            "video_stream_duration": output_info.get("video_duration"), "audio_stream_duration": output_info.get("audio_duration"),
            "crop_diagnostics": crop_diagnostics, "caption_event_count": caption_events,
            "foreground_pixel_verification": foreground_pixels,
            "captions": bool(caption_events),
            "caption_file": str(captions_ass.name) if caption_events else "",
            "contact_sheet": contact_sheet if "contact_sheet" in locals() else {"status": "NOT_AVAILABLE"},
            "cpu_ram_vram": "NOT AVAILABLE: runtime metrics are not recorded"}


def _job_file(job: dict, name: str) -> Path:
    return Path(job["dir"]) / name


_LAZY_JOB_IDS: set[str] = set()


def _compact_loaded_job(data: dict) -> dict:
    """Keep list/recovery metadata resident; load worker caches on demand.

    Historical cinematic records can contain several megabytes of source-bound
    Director and discovery caches.  Retaining every decoded cache for every
    terminal job makes server startup scale with the archive rather than with
    the active queue.  The complete record remains on disk and is hydrated
    before a worker or a mutating operation needs it.
    """
    compact = {}
    for key, value in data.items():
        if key == "cached_director_notes" or str(key).startswith("_"):
            continue
        if key in {"options", "effective_options"} and isinstance(value, dict):
            compact[key] = {subkey: subvalue for subkey, subvalue in value.items()
                            if not str(subkey).startswith("_")}
        else:
            compact[key] = value
    return compact


def _hydrate_job(job: dict) -> dict:
    """Restore one lazy job record from its atomic on-disk snapshot."""
    jid = str(job.get("id") or "")
    if not jid or jid not in _LAZY_JOB_IDS:
        return job
    path = _job_file(job, "job.json")
    data = _json_read(path, None)
    if not isinstance(data, dict):
        data = _json_read(path.with_suffix(path.suffix + ".tmp"), None)
    if not isinstance(data, dict):
        raise ValueError(f"Saved cinematic job {jid} could not be loaded.")
    user = job.get("user")
    directory = job.get("dir") or str(path.parent)
    job.clear()
    job.update(data)
    job["user"] = user or str(job.get("user") or "")
    job["dir"] = directory
    _LAZY_JOB_IDS.discard(jid)
    return job


def _save_job(job: dict):
    _hydrate_job(job)
    _json_write(_job_file(job, "job.json"), {k: v for k, v in job.items() if k != "user"})
    ctx.bump(job.get("user"))


def _all_jobs() -> list[dict]:
    with _lock:
        return list(_jobs.values())


def _batch_completed_source_intervals(job: dict) -> list[dict]:
    """Return source-time unions already consumed by successful batch children."""
    options = job.get("effective_options") or job.get("options") or {}
    batch_id = str(options.get("batch_id") or "")
    if not batch_id:
        return []
    ranges = []
    for sibling in _all_jobs():
        if sibling.get("id") == job.get("id") or sibling.get("user") != job.get("user"):
            continue
        sibling_options = sibling.get("effective_options") or sibling.get("options") or {}
        if str(sibling_options.get("batch_id") or "") != batch_id or sibling.get("status") != "done":
            continue
        plan = _json_read(_job_file(sibling, "edit-plan.json"), {})
        for segment in plan.get("segments") or [] if isinstance(plan, dict) else []:
            if not isinstance(segment, dict):
                continue
            try:
                left = float(segment.get("source_in"))
                right = float(segment.get("source_out"))
            except (TypeError, ValueError):
                continue
            if right > left:
                ranges.append((left, right))
    merged = []
    for left, right in sorted(ranges):
        if merged and left <= merged[-1]["end"] + 0.001:
            merged[-1]["end"] = round(max(merged[-1]["end"], right), 3)
        else:
            merged.append({"start": round(left, 3), "end": round(right, 3),
                           "source": "completed_batch_child"})
    return merged


def _duration_summary(job: dict, plan: dict | None = None, gate: dict | None = None) -> dict:
    plan = plan if isinstance(plan, dict) else {}
    gate = gate if isinstance(gate, dict) else {}
    options = job.get("effective_options") or job.get("options") or {}
    adaptive = str(plan.get("duration_mode") or options.get("duration_mode") or "fixed").lower() == "adaptive"
    minimum_duration, maximum_duration = _story_duration_bounds({**options, **plan}) if adaptive else (None, None)
    requested = float(gate.get("requested_duration") or plan.get("requested_duration") or options.get("duration") or 0)
    planned = float(gate.get("planned_duration") or plan.get("total_duration") or 0)
    actual_value = gate.get("actual_duration")
    actual = float(actual_value) if actual_value is not None else None
    diagnostics = plan.get("timeline_diagnostics") or {}
    technical = set(str(x) for x in (gate.get("technical_errors") or []))
    status = str(job.get("status") or "")
    error_kind = str(job.get("resource_status") or "")
    error_text = str(job.get("error") or "").lower()
    if status in {"queued", "running"} and not plan:
        reason_key = "planning"
        recommendation_key = ""
    elif status in {"error", "failed"} and ("ai director" in error_text or
                                             "director response" in error_text or
                                             ("provider" in error_text and "response" in error_text)):
        reason_key = "ai_director_response"
        recommendation_key = "rebuild_local_plan"
    elif status in {"interrupted", "cancelled"}:
        reason_key = "interrupted" if status == "interrupted" else "cancelled"
        recommendation_key = "rebuild_timeline" if status == "interrupted" else ""
    elif error_kind == "SEARCH_LIMIT_REACHED":
        reason_key = "search_limit_reached"
        recommendation_key = "rebuild_timeline"
    elif "requested_vs_planned_duration" in technical or requested - planned > DURATION_TOLERANCE:
        reason_key = "insufficient_scenes"
        recommendation_key = "rebuild_timeline"
    elif "planned_actual_duration" in technical or "duration" in technical:
        reason_key = "render_duration_mismatch"
        recommendation_key = "rebuild_timeline"
    elif technical:
        reason_key = "quality_gate"
        recommendation_key = "inspect_diagnostics"
    else:
        reason_key = ""
        recommendation_key = ""
    available = float(diagnostics.get("estimated_selection_capacity") or planned)
    available_provenance = "plan.timeline_diagnostics" if diagnostics.get("estimated_selection_capacity") is not None else (
        "plan.total_duration" if plan.get("total_duration") is not None else "NOT_MEASURED")
    if reason_key in {"planning", "interrupted", "cancelled", "search_limit_reached"} and not plan:
        available = None
        available_provenance = "NOT_MEASURED"
    return {"requested": round(requested, 3), "planned": round(planned, 3),
            "adaptive": adaptive,
            "duration_mode": "adaptive" if adaptive else "fixed",
            "duration_range": {"min_seconds": minimum_duration, "max_seconds": maximum_duration}
            if adaptive else None,
            "duration_selection_reason": plan.get("duration_selection_reason") if adaptive else None,
            "actual": round(actual, 3) if actual is not None else None,
            "available": round(available, 3) if available is not None else None,
            "available_provenance": available_provenance,
            "candidate_shots": int(diagnostics.get("approved_candidate_shots") or 0),
            "selected_shots": int(diagnostics.get("selected_shots") or len(plan.get("segments") or [])),
            "transition_loss": round(float(diagnostics.get("transition_loss") or 0), 3),
            "beat_alignment_loss": round(float(diagnostics.get("beat_alignment_loss") or 0), 3),
            "dropped_short_shots": len(diagnostics.get("dropped_short_shots") or []),
            "reason_key": reason_key, "recommendation_key": recommendation_key,
            "technical_status": gate.get("technical_status") or "NOT_RUN",
            "status": status or "unknown"}


def _load_all():
    with _lock:
        _LAZY_JOB_IDS.clear()
        for user_dir in config.USERS_DIR.iterdir():
            root = user_dir / "cinematic"
            for f in root.glob("*/job.json") if root.is_dir() else []:
                data = _json_read(f, None)
                if not isinstance(data, dict):
                    # A process killed between the temporary write and the
                    # replace must not hide an otherwise recoverable job.
                    data = _json_read(f.with_suffix(f.suffix + ".tmp"), {})
                if not isinstance(data, dict) or not data.get("id"):
                    continue
                data["user"] = user_dir.name
                data["dir"] = str(f.parent)
                if data.get("status") == "running":
                    was_cancelling = bool(data.get("cancel_requested"))
                    data["status"] = "cancelled" if was_cancelling else "interrupted"
                    data["stage"] = "Cancelled after restart" if was_cancelling else "Interrupted after restart"
                    data["resource_status"] = "CANCELLED" if was_cancelling else "INTERRUPTED"
                    data["error"] = "Cancelled before restart." if was_cancelling else (
                        "The process stopped before this edit finished. Review it and start it again explicitly.")
                    data["recovery_required"] = not was_cancelling
                    data["cancel_requested"] = False
                    _json_write(f, {k: v for k, v in data.items() if k != "user"})
                elif data.get("status") == "queued" and data.get("cancel_requested"):
                    data["status"], data["stage"] = "cancelled", "Cancelled"
                    data["resource_status"] = "CANCELLED"
                    data["error"] = "Cancelled before the edit started."
                    data["cancel_requested"] = False
                    _json_write(f, {k: v for k, v in data.items() if k != "user"})
                jid = str(data["id"])
                _jobs[jid] = _compact_loaded_job(data)
                _LAZY_JOB_IDS.add(jid)


def public_job(job: dict) -> dict:
    out = {k: v for k, v in job.items() if k not in ("dir", "user", "source_path", "source_sha256", "source_store_path",
                                                      "ai_budget_ledger_path",
                                                      "cancel_requested", "selected_music", "cached_director_notes") and not str(k).startswith("_")}
    # Internal source indexes and target descriptors can be megabytes. They
    # remain in the job record for the worker, but must never be embedded in
    # the list response consumed by the ordinary UI.
    for key in ("options", "effective_options"):
        value = out.get(key)
        if isinstance(value, dict):
            out[key] = {k: v for k, v in value.items() if not str(k).startswith("_")}
    source_meta = job.get("source") or {}
    out["source"] = {"name": source_meta.get("name", ""), "duration": source_meta.get("duration", 0),
                      "audio_streams": source_meta.get("audio_streams") or []}
    selected = dict(job.get("selected_music") or {})
    selected.pop("path", None)
    out["selected_music"] = selected
    raw_effective = job.get("effective_options") or job.get("options") or {}
    out["effective_options"] = ({k: v for k, v in raw_effective.items() if not str(k).startswith("_")}
                                if isinstance(raw_effective, dict) else {})
    ledger_path = Path(str(job.get("ai_budget_ledger_path") or ""))
    if ledger_path.is_file():
        ledger = ai_budget.BudgetLedger(ledger_path, out["effective_options"].get("director_budget_usd") or 0.0,
                                        int(out["effective_options"].get("ai_director_output_token_limit") or 4096)).snapshot()
        out["ai_budget"] = {
            "budget_usd": ledger.get("budget_usd"), "spent_usd": ledger.get("spent_usd", 0.0),
            "reserved_usd": ledger.get("reserved_usd", 0.0),
            "remaining_usd": round(max(0.0, float(ledger.get("budget_usd") or 0) -
                                       float(ledger.get("spent_usd") or 0) - float(ledger.get("reserved_usd") or 0)), 8),
            "paid_calls": sum(1 for row in ledger.get("attempts") or []
                              if isinstance(row, dict) and row.get("status") in {"success", "rejected", "failed"}),
            "last_status": str((ledger.get("attempts") or [{}])[-1].get("status") or "NOT_RUN"),
        }
    else:
        # A local-only single Story is allowed to run without creating a
        # ledger file.  The UI still needs to show the explicit ceiling and
        # its available remainder instead of hiding budget state until the
        # first paid operation.
        budget = ai_budget.parse_budget_usd(
            out["effective_options"].get("director_budget_usd") or 0.0,
            field="Director budget")
        out["ai_budget"] = {
            "budget_usd": budget, "spent_usd": 0.0, "reserved_usd": 0.0,
            "remaining_usd": budget, "paid_calls": 0, "last_status": "NOT_RUN",
        }
    batch_count = int(out["effective_options"].get("batch_total") or out["effective_options"].get("batch_count") or 1)
    if batch_count > 1:
        out["batch"] = {"id": out["effective_options"].get("batch_id") or "",
                         "index": int(out["effective_options"].get("batch_index") or 0),
                         "count": batch_count}
    plan = {} if job.get("status") in {"queued", "running"} else _json_read(_job_file(job, "edit-plan.json"), {})
    gate = _json_read(_job_file(job, "quality-gate.json"), {})
    error_data = _json_read(_job_file(job, "error.json"), {})
    if not gate and isinstance(error_data, dict):
        gate = error_data.get("quality_gate") or {}
    if isinstance(plan, dict):
        out["edit_mode"] = plan.get("edit_mode") or out["effective_options"].get("edit_mode")
        out["edit_concept"] = plan.get("semantic_concept", "")
        out["target_character"] = plan.get("target_character", "")
        out["pacing_profile"] = plan.get("pacing_profile", {})
        if isinstance(plan.get("editing_profile"), dict):
            out["editing_profile"] = plan["editing_profile"]
        if plan.get("caption_render_policy") in {signature_captions.VERSION, signature_captions_v2.VERSION, signature_captions_v21.VERSION}:
            out["caption_render_policy"] = plan["caption_render_policy"]
        if isinstance(plan.get("narrative_pacing"), dict):
            out["narrative_pacing"] = plan["narrative_pacing"]
    cached_summary = error_data.get("duration_summary") if isinstance(error_data, dict) and isinstance(error_data.get("duration_summary"), dict) else None
    active_without_plan = job.get("status") in {"queued", "running", "interrupted", "cancelled"} and not plan
    out["duration_summary"] = _duration_summary(job, plan, gate) if active_without_plan or not cached_summary else cached_summary
    failure = error_data.get("ai_failure") if isinstance(error_data, dict) and isinstance(error_data.get("ai_failure"), dict) else {}
    budget = error_data.get("director_budget") if isinstance(error_data, dict) and isinstance(error_data.get("director_budget"), dict) else {}
    ai_selection = _json_read(_job_file(job, "ai-scene-selection.json"), {})
    local_failure = _json_read(_job_file(job, "ai-failure-report.json"), {})
    if isinstance(ai_selection, dict) and str(ai_selection.get("plan_source") or "").upper() == "LOCAL_PLAN":
        out["ai_plan_source"] = "LOCAL_PLAN"
        if not failure and isinstance(local_failure, dict):
            failure = local_failure.get("ai_failure") if isinstance(local_failure.get("ai_failure"), dict) else {}
        if not budget and isinstance(local_failure, dict):
            budget = local_failure.get("director_budget") if isinstance(local_failure.get("director_budget"), dict) else {}
    if failure or budget:
        out["ai_failure"] = {
            "kind": error_data.get("failure_kind") or failure.get("failure_kind") or budget.get("failure_kind") or "",
            "status": failure.get("director_response_status") or budget.get("status") or "",
            "error": str(error_data.get("error") or failure.get("error") or "")[:300],
            "provider": failure.get("provider") or "openrouter",
            "model": failure.get("model") or budget.get("director_model") or "",
            "discovery_model": budget.get("discovery_model") or failure.get("discovery_model") or "",
            "director_model": budget.get("director_model") or "",
            "http_status": error_data.get("http_status") if error_data.get("http_status") is not None else budget.get("http_status"),
            "actual_usage_status": budget.get("actual_usage_status") or "NOT_RUN",
            "actual_cost_usd": budget.get("new_paid_ai_calls_usd"),
            "ledger_remaining_usd": budget.get("ledger_remaining_usd"),
            "provider_usage": budget.get("provider_usage") or failure.get("provider_usage") or [],
            "retry_allowed": bool(job.get("status") == "error"),
        }
    if out.get("status") == "error":
        # Preserve the actionable provider/validation error.  A generic UI
        # sentence previously hid the exact failure and made Diagnosis look
        # like an unrelated planning problem.
        out["error"] = str(job.get("error") or error_data.get("error") or
                           ("Cinematic edit could not be prepared." if out["duration_summary"].get("reason_key")
                            else "Cinematic edit stopped."))[:500]
        out["progress"] = None
    out["music_status"] = "required" if job.get("status") == "music_required" else "selected" if selected.get("title") else "original_audio" if (job.get("options") or {}).get("music_source") == "original_audio" else "pending"
    out["files"] = {}
    for name, public_name in (("result.mp4", "video"), ("result.draft.mp4", "draft"),
                              ("draft-status.json", "draft_status"), ("edit-plan.json", "plan"), ("music-analysis.json", "music_analysis"),
                              ("scene-analysis.json", "scenes"), ("event-analysis.json", "events"), ("ai-scene-selection.json", "ai_scene_selection"),
                              ("license.json", "license"), ("metrics.json", "metrics"), ("captions-timeline.json", "captions_timeline"),
                              ("captions.ass", "captions_ass"), ("captions.srt", "captions_srt"), ("quality-gate.json", "quality_gate"),
                              ("error.json", "error"), ("render-contract.json", "render_contract"),
                              ("director-report.json", "director_report"), ("ai-failure-report.json", "ai_failure_report"),
                              ("crop-diagnostics.json", "crop_diagnostics"),
                              ("director-response.json", "director_response"), ("director-budget-report.json", "director_budget_report"),
                              ("ai-request-discovery.json", "ai_request_discovery"), ("ai-request-director.json", "ai_request_director"),
                              ("director-input-package.json", "director_input_package"), ("cache-reuse.json", "cache_reuse"),
                              ("analysis-profile.json", "analysis_profile"),
                              ("recovery-plan.json", "recovery_plan"),
                              ("stage6e-narrative-candidates.json", "narrative_candidates"),
                              ("semantic-timeline-report.json", "semantic_timeline_report"),
                              ("audio-metrics.json", "audio_metrics"), ("contact-sheet.jpg", "contact_sheet"),
                              ("effects-report.json", "effects_report"), ("metadata-report.json", "metadata_report"),
                              ("story-candidate-catalog.json", "story_candidate_catalog"),
                              ("source-provenance.json", "source_provenance"), ("publication-metadata.json", "publication_metadata"),
                              ("publication.txt", "publication_text"), ("publication-cover.jpg", "publication_cover"),
                              ("global-discovery.json", "global_discovery"), ("director-shot-report.json", "director_shot_report"),
                              ("selection-audit.json", "selection_audit"), ("target-material-blocker.json", "target_material_blocker"),
                              ("character-coverage.json", "character_coverage"), ("crop-trajectory.json", "crop_trajectory"),
                              ("foreground-pixel-verification.json", "foreground_pixel_verification"),
                              ("speech-music-balance.json", "speech_music_balance"), ("captions-timeline-report.json", "captions_timeline_report"),
                              ("speech-preservation-report.json", "speech_preservation_report"), ("caption-coverage-report.json", "caption_coverage_report"),
                              ("ducking-envelope-report.json", "ducking_envelope_report"),
                              ("render-metrics.json", "render_metrics"), ("artifact-hash.json", "artifact_hash"),
                              ("final-decode.json", "final_decode"), ("stage6c-comparison.json", "stage6c_comparison"),
                              ("stage6c3-comparison.json", "stage6c3_comparison"), ("stage6c3-regression.json", "stage6c3_regression"),
                              ("pixel-verification-report.json", "pixel_verification_report"),
                              ("comparative-contact-sheet.jpg", "comparative_contact_sheet"),
                              ("comparative-contact-sheet.json", "comparative_contact_sheet_meta"),
                              ("dialogue-component.wav", "dialogue_component"), ("original-audio-component.wav", "original_audio_component"),
                              ("music-component.wav", "music_component"), ("music-only-reference.wav", "music_only_reference"),
                              ("final-mix.wav", "final_mix"),
                              ("render-filter-graph.txt", "render_filter_graph"),
                              ("source-dialogue-excerpts.json", "source_dialogue_excerpts")):
        if public_name in {"publication_metadata", "publication_text", "publication_cover"} and job.get("status") != "done":
            continue
        if _job_file(job, name).is_file():
            out["files"][public_name] = f"/media/cinematic/{job['id']}/{name}"
    if job.get("status") == "done" and out["files"].get("publication_metadata"):
        package = _json_read(_job_file(job, "publication-metadata.json"), {})
        if package.get("version") == publishing_intelligence.VERSION:
            out["publication_draft"] = {key: package.get(key) for key in
                                        ("title", "description", "hashtags", "pinned_comment", "title_candidates",
                                         "proposed_thumbnail", "editorial_review")}
    return out


def get_job(uid: str, jid: str) -> dict | None:
    try:
        jid = _id(jid)
    except ValueError:
        return None
    job = _jobs.get(jid)
    if not job or job.get("user") != uid:
        return None
    return _hydrate_job(job)


def list_jobs(uid: str) -> list[dict]:
    return [public_job(x) for x in sorted(_all_jobs(), key=lambda j: -float(j.get("created") or 0)) if x.get("user") == uid]


def any_running() -> bool:
    return any(j.get("status") in ("queued", "running") for j in _all_jobs())


def create_job(uid: str, source_path: Path, filename: str, options: dict | None = None) -> dict:
    from . import storage
    # Admission and the pre-job sweep use the same storage policy as the
    # dashboard.  Active jobs are protected by storage.cleanup_temporary().
    storage.cleanup_temporary(automatic=True)
    storage.ensure_capacity(source_path)
    info = validate_video(source_path)
    opts = normalize_options(options)
    if opts.get("product_profile") == STORY_PRODUCT_PROFILE:
        _selected_audio_stream(info, opts)
        if not opts.get("music_track_id"):
            raise ValueError("Choose a track from the local music library first.")
    music, reason, warnings = choose_music(opts, opts["duration"])
    selected = {}
    music_required = False
    if music:
        verify_music_decode(Path(music["path"]))
    elif opts["music_source"] == "auto":
        music_required = True
        warnings.append("Music is required for Auto. Choose a confirmed library track or upload music; Original Audio requires an explicit choice.")
    jid = "cin-" + uuid.uuid4().hex[:14]
    root = config.user_dir(uid) / "cinematic" / jid
    root.mkdir(parents=True, exist_ok=False)
    dest = root / ("source" + source_path.suffix.lower())
    try:
        digest, canonical = _store_source_link(uid, source_path, dest)
        if music:
            selected = _snapshot_music(root, music)
        elif opts["music_source"] == "original_audio":
            selected = {"track_id": "", "title": "Original Audio", "source": "original_audio"}
        effective = _effective_options(opts, music)
        ledger_path = str(opts.get("batch_shared_ledger_path") or (root / "ai-budget-ledger.json"))
        job = {"id": jid, "user": uid, "dir": str(root), "created": _now(), "kind": "cinematic_edit", "status": "music_required" if music_required else "queued",
               "stage": "Music required" if music_required else "Waiting", "progress": 0.0, "error": "", "options": opts, "effective_options": effective,
               "source": {"name": _clean_name(filename, "source"), "duration": round(info["duration"], 3),
                          "audio_streams": info.get("audio_streams") or []}, "source_path": str(dest),
               "source_sha256": digest, "source_store_path": str(canonical),
               "warnings": warnings, "selection_reason": reason, "selected_music": selected, "repeat": False,
               "music_required": music_required, "ai_cache_key": _ai_cache_key(effective),
               "ai_budget_ledger_path": ledger_path,
               "storage_policy": storage.storage_policy()}
        if opts.get("batch_shared_ledger_path"):
            ai_budget.BudgetLedger(Path(ledger_path), opts.get("director_budget_usd") or 0.0,
                                   int(opts.get("ai_director_output_token_limit") or 4096)).ensure()
        if effective.get("ai_mode") == "enabled":
            # A new AI request may reuse source-bound analysis, but never a
            # prior editorial answer whose options/provenance may differ.
            _seed_source_analysis_cache(job)
        elif effective.get("ai_mode") == "disabled":
            # Local-only jobs still reuse exact same-source analysis and a
            # complete canonical speech index when one already exists.
            _seed_source_analysis_cache(job)
        elif _is_narrative_character_edit(effective) or effective.get("ai_mode") == "cached":
            # Seed only source-backed indexes/response.  The new job always
            # renders its own plan and MP4 through the regular worker.
            _seed_source_bound_cache(job)
    except Exception:
        shutil.rmtree(root, ignore_errors=True)
        raise
    with _lock:
        _jobs[jid] = job
    _save_job(job)
    if not music_required:
        _queue.put(jid)
    return public_job(job)


def update_budget(uid: str, jid: str, budget_usd, permission: bool | None = None) -> dict:
    """Update a job's consent ceiling while preserving its accounting history."""
    job = get_job(uid, jid)
    if not job:
        raise FileNotFoundError("Cinematic edit not found.")
    amount = ai_budget.parse_budget_usd(budget_usd, field="Director budget")
    options = dict(job.get("options") or {})
    effective = dict(job.get("effective_options") or options)
    ledger_path = Path(str(job.get("ai_budget_ledger_path") or (Path(job["dir"]) / "ai-budget-ledger.json")))
    ledger = ai_budget.BudgetLedger(ledger_path, options.get("director_budget_usd") or 0.0,
                                    int(options.get("ai_director_output_token_limit") or 4096))
    snapshot = ledger.set_budget(amount)
    options["director_budget_usd"] = amount
    effective["director_budget_usd"] = amount
    if permission is not None:
        options["director_budget_permission"] = bool(permission)
        effective["director_budget_permission"] = bool(permission)
    job.update(options=options, effective_options=effective, ai_budget_ledger_path=str(ledger_path),
               budget_updated_at=_now())
    _json_write(_job_file(job, "budget-change.json"), {
        "version": "cinematic-budget-change-1", "budget_usd": amount,
        "permission": effective.get("director_budget_permission") is True,
        "ledger_spent_usd": snapshot.get("spent_usd", 0.0),
        "ledger_reserved_usd": snapshot.get("reserved_usd", 0.0),
        "remaining_usd": round(max(0.0, amount - float(snapshot.get("spent_usd") or 0) -
                                   float(snapshot.get("reserved_usd") or 0)), 8),
        "history_preserved": True,
    })
    _save_job(job)
    return public_job(job)


def cancel_job(uid: str, jid: str) -> dict:
    job = get_job(uid, jid)
    if not job:
        raise FileNotFoundError("Cinematic edit not found.")
    if job.get("status") in ("done", "error", "failed", "interrupted", "cancelled", "music_required"):
        return public_job(job)
    if job.get("status") == "queued":
        job["cancel_requested"] = False
        _update(job, status="cancelled", stage="Cancelled", resource_status="CANCELLED",
                error="Cancelled before the edit started.", repeat=False)
        _storage_cleanup(job, "cancelled")
        return public_job(job)
    job["cancel_requested"] = True
    job["stage"] = "Cancelling"
    _save_job(job)
    return public_job(job)


def delete_job(uid: str, jid: str) -> dict:
    job = get_job(uid, jid)
    if not job:
        raise FileNotFoundError("Cinematic edit not found.")
    if job.get("status") in ("queued", "running"):
        raise ValueError("This cinematic edit is still running. Stop it or wait for it to finish first.")
    with _lock:
        _jobs.pop(job["id"], None)
    try:
        shutil.rmtree(job["dir"])
    except OSError:
        with _lock:
            _jobs[job["id"]] = job
        raise
    _prune_source_store(uid)
    ctx.bump(uid)
    return {"ok": True}


def _enqueue_saved_edit(job: dict, stage: str, *, repeat: bool, **flags):
    """Use one queue/checkpoint transition for rerender and rebuild paths."""
    job.update(status="queued", stage=stage, progress=0.0, error="", cancel_requested=False,
               repeat=repeat, **flags)
    _save_job(job)
    _queue.put(job["id"])


def rerender(uid: str, jid: str, changes: dict | None = None) -> dict:
    job = get_job(uid, jid)
    if not job:
        raise FileNotFoundError("Cinematic edit not found.")
    if not _job_file(job, "edit-plan.json").is_file():
        raise ValueError("There is no saved edit plan to render again.")
    if job.get("status") != "done":
        raise ValueError("This edit has no validated render to render again; use Rebuild edit instead.")
    if isinstance(changes, dict):
        old = normalize_options(job.get("effective_options") or job.get("options") or {})
        allowed = {key: changes[key] for key in ("caption_mode", "caption_style", "caption_language", "caption_size", "caption_position",
                                                   "caption_color", "caption_highlight_color", "audio_mode", "keep_original_dialogue",
                                                   "audio_ducking", "visual_preset", "effects_intensity_percent", "effect_color_grading",
                                                   "effect_micro_zoom", "effect_vignette", "effect_film_grain", "effect_music_accents",
                                                   "effect_transitions", "visual_editing_policy", "narrative_context_policy", "export_metadata", "publication_metadata") if key in changes}
        if allowed:
            updated = normalize_options({**old, **allowed})
            job["effective_options"] = updated
            timeline_path = _job_file(job, "captions-timeline.json")
            plan = _json_read(_job_file(job, "edit-plan.json"), {})
            timeline = _json_read(timeline_path, {})
            caption_active = updated.get("caption_mode") != "off" and updated.get("audio_mode") != "music_only"
            source_words = _normalise_timeline_words(timeline.get("source_words")) if isinstance(timeline, dict) else []
            if not source_words and isinstance(plan, dict):
                source_words = _normalise_timeline_words((plan.get("retained_dialogue_timeline") or {}).get("words"))
            rebuild_captions = bool(caption_active and (
                old.get("caption_language") != updated.get("caption_language") or
                old.get("caption_mode") == "off" or old.get("audio_mode") == "music_only" or
                not timeline_path.is_file() or
                (old.get("audio_mode") != updated.get("audio_mode") and not source_words)))
            job["rebuild_captions"] = rebuild_captions
            if not rebuild_captions and timeline_path.is_file() and isinstance(timeline, dict) and isinstance(plan, dict):
                if not source_words:
                    source_words = _normalise_timeline_words(timeline.get("words"))
                dialogue = _dialogue_timeline(source_words, plan, job["effective_options"])
                plan["retained_dialogue_timeline"] = dialogue
                timeline_words = _clean_caption_display_words(
                    _caption_words_for_mode(dialogue["words"], plan, job["effective_options"]),
                    job["effective_options"])
                ass = _build_story_caption_ass(timeline_words, plan, job["effective_options"])
                _job_file(job, "captions.ass").write_text(ass, encoding="utf-8")
                _write_captions_srt(_job_file(job, "captions.srt"), timeline_words)
                timeline["mode"] = job["effective_options"].get("caption_mode")
                timeline.update(_caption_render_metadata(plan, job["effective_options"]))
                timeline["language"] = job["effective_options"].get("caption_language")
                timeline["audio_mode"] = job["effective_options"].get("audio_mode")
                timeline["source_words"] = source_words
                timeline["words"] = timeline_words
                timeline["display_filter_version"] = _caption_display_version(job["effective_options"])
                timeline["phrases"] = dialogue.get("phrases") or []
                timeline["retained_dialogue"] = dialogue
                _json_write(timeline_path, timeline)
                plan.setdefault("captions", {}).update({"mode": timeline["mode"], **_caption_render_metadata(plan, job["effective_options"]),
                                                         "language": timeline["language"], "audio_mode": timeline["audio_mode"],
                                                         "word_count": len(timeline_words)})
                _json_write(_job_file(job, "edit-plan.json"), plan)
    _enqueue_saved_edit(job, "Waiting to render saved plan", repeat=True)
    return public_job(job)


def _preserve_recovery_snapshot(job: dict) -> str:
    return cinematic_recovery.preserve_snapshot(job, _json_write, _now)


def rebuild(uid: str, jid: str) -> dict:
    """Replan a failed edit from its persisted source, analyses and local caches."""
    job = get_job(uid, jid)
    if not job:
        raise FileNotFoundError("Cinematic edit not found.")
    if job.get("status") in ("queued", "running"):
        raise ValueError("This cinematic edit is still running.")
    if not Path(str(job.get("source_path") or "")).is_file():
        raise ValueError("The saved source video is no longer available; upload it again to rebuild the edit.")
    required = ("scene-analysis.json", "event-analysis.json", "music-analysis.json")
    missing = [name for name in required if not _job_file(job, name).is_file()]
    if missing:
        raise ValueError("Saved analysis is incomplete; upload the source again to rebuild the edit.")
    snapshot = _preserve_recovery_snapshot(job)
    saved_ai = _json_read(_job_file(job, "ai-scene-selection.json"), {})
    effective_options = job.get("effective_options") or job.get("options") or {}
    resume_ai = (str(effective_options.get("ai_mode") or "").lower() == "enabled" and
                 not _local_story_fallback_allowed(effective_options, saved_ai) and
                 not _final_director_response_is_valid(
                     saved_ai,
                     allow_cached=bool(job.get("reuse_cached_director_notes") or
                                       _is_narrative_character_edit(effective_options))))
    # Rebuild is a local action, not approval of a new provider charge.
    director_retry_only = False
    _enqueue_saved_edit(job, "Waiting to replay saved AI responses" if resume_ai else "Waiting to rebuild edit plan",
                        repeat=False, rebuild_plan=True, resume_from_ai_stage=bool(resume_ai),
                        reuse_cached_scene_analysis=True, reuse_cached_event_analysis=True,
                        reuse_cached_dialogue=True, director_retry_only=director_retry_only,
                        recovery_snapshot=snapshot, recovery_local_only=True)
    job.pop("_cached_discovery_notes", None)
    _json_write(_job_file(job, "recovery-plan.json"),
                cinematic_recovery.recovery_plan(job, snapshot, resume_ai=resume_ai,
                                                 director_retry_only=director_retry_only))
    return public_job(job)


def _resolve_target_reference_shot_ids(scenes: list[dict], options: dict) -> list[str]:
    """Resolve UI-selected source times to the nearest indexed scene IDs."""
    known = {str(row.get("id")): row for row in (scenes or []) if isinstance(row, dict)}
    selected = [str(value) for value in (options.get("target_reference_shot_ids") or []) if str(value) in known]
    for value in options.get("target_reference_times") or []:
        try:
            at = float(value)
        except (TypeError, ValueError):
            continue
        eligible = [row for row in known.values() if not row.get("excluded") and float(row.get("duration") or 0) >= 0.65]
        if not eligible:
            continue
        row = min(eligible, key=lambda item: abs((float(item.get("start") or 0) + float(item.get("end") or 0)) / 2 - at))
        shot_id = str(row.get("id") or "")
        if shot_id and shot_id not in selected:
            selected.append(shot_id)
    return selected[:24]


def global_character_discovery(events: list[dict], scenes: list[dict], reference: dict | None,
                               source_duration: float, output_dir: Path | None = None, cancel=None) -> dict:
    """Run or reuse the local full-timeline candidate retrieval contract."""
    report = cinematic_stage6c.discover_global_candidates(events, scenes, reference,
                                                          source_duration=source_duration, cancel=cancel)
    if output_dir:
        _json_write(Path(output_dir) / "global-discovery.json", report)
    return report


_ai_payload_manifest = cinematic_ai.payload_manifest
_write_ai_request_artifact = cinematic_ai.write_request_artifact
_replay_paid_ai_response = cinematic_ai.replay_paid_response
_ask_ai_with_budget = cinematic_ai.ask_with_budget


def _update(job: dict, **values):
    with _lock:
        now = time.time()
        new_stage = values.get("stage")
        old_stage = job.get("stage")
        if new_stage and new_stage != old_stage:
            started = job.get("_stage_started_at")
            profile = job.setdefault("stage_profile", [])
            if started is not None and old_stage:
                profile.append({"stage": str(old_stage), "elapsed_seconds": round(max(0.0, now - float(started)), 3)})
            values.setdefault("elapsed_seconds", round(max(0.0, now - float(job.get("created") or now)), 3))
            values["_stage_started_at"] = now
        job.update(values)
    _save_job(job)


def _storage_cleanup(job: dict, outcome: str):
    """Record best-effort lifecycle cleanup without turning a finished job into a failure."""
    try:
        from . import storage
        report = storage.cleanup_job_artifacts(job, outcome)
        _json_write(_job_file(job, "storage-cleanup.json"), {
            "version": "peakcut-storage-cleanup-1",
            "outcome": outcome,
            "completed_at": _now(),
            **report,
        })
    except Exception as exc:  # noqa: BLE001 - cleanup must not change render outcome
        print(f"[PeakCut] storage cleanup for {job.get('id', '')} was deferred: {exc}", flush=True)


def _source_bound_cache_job(job: dict) -> tuple[dict | None, str]:
    """Find an earlier job with the same immutable source and a Director answer.

    This deliberately excludes result.mp4.  Only source-backed indexes and
    the response can be reused by a new ordinary-UI job.
    """
    current_id = str(job.get("id") or "")
    source_sha = str(job.get("source_sha256") or "")
    source_path = Path(str(job.get("source_path") or ""))
    current_options = job.get("effective_options") or job.get("options") or {}
    current_mode = str(current_options.get("ai_mode") or "").lower()
    current_cache_key = str(job.get("ai_cache_key") or _ai_cache_key(current_options))
    found = []
    for candidate in _all_jobs():
        if str(candidate.get("id") or "") == current_id or candidate.get("user") != job.get("user"):
            continue
        if str(candidate.get("status") or "").lower() in {"queued", "running", "live"}:
            continue
        candidate_dir = Path(str(candidate.get("dir") or ""))
        response_path = candidate_dir / "ai-scene-selection.json"
        if not response_path.is_file():
            continue
        same = bool(source_sha and str(candidate.get("source_sha256") or "") == source_sha)
        if not same:
            other = Path(str(candidate.get("source_path") or ""))
            same = source_path.is_file() and other.is_file() and _same_file(source_path, other)
        if not same:
            continue
        if current_mode == "cached" and not _is_narrative_character_edit(current_options):
            candidate_key = str(candidate.get("ai_cache_key") or "")
            if not candidate_key:
                candidate_payload = _json_read(response_path, {})
                candidate_key = str(candidate_payload.get("ai_cache_key") or "") if isinstance(candidate_payload, dict) else ""
            if not candidate_key or candidate_key != current_cache_key:
                continue
        payload = _json_read(response_path, {})
        provenance = payload.get("semantic_provenance") if isinstance(payload, dict) else {}
        proven_sha = str((provenance or {}).get("source_sha256") or "")
        if source_sha and proven_sha and proven_sha != source_sha:
            continue
        if not _usable_narrative_response(payload):
            continue
        found.append((response_path.stat().st_mtime, candidate, str(response_path)))
    if not found:
        return None, ""
    _, selected, response_path = max(found, key=lambda row: row[0])
    return selected, response_path


def _compatible_source_speech_index(source_dir: Path, source_sha: str) -> Path | None:
    """Return a completed same-source canonical index, including legacy proof."""
    report = _json_read(source_dir / "dialogue-search.json", {})
    if not isinstance(report, dict) or str(report.get("status") or "").lower() != "complete":
        return None
    scope = str(report.get("search_scope") or "").lower()
    if scope not in {"full_source", "full_source_vad", "full_source_vad_asr"}:
        return None
    metadata = report.get("metadata") if isinstance(report.get("metadata"), dict) else None
    for path in sorted(source_dir.glob("speech-index-stage6e1-*.json")):
        index = _json_read(path, {})
        index_metadata = index.get("metadata") if isinstance(index, dict) else None
        if (isinstance(index, dict) and index.get("status") == "complete" and
                isinstance(index_metadata, dict) and index_metadata == metadata and
                str(index_metadata.get("source_sha256") or "") == str(source_sha or "")):
            return path
    return None


def _source_analysis_cache_job(job: dict) -> dict | None:
    """Find the newest same-source job with reusable local analysis only."""
    source_sha = str(job.get("source_sha256") or "")
    source_path = Path(str(job.get("source_path") or ""))
    found = []
    for candidate in _all_jobs():
        if str(candidate.get("id") or "") == str(job.get("id") or "") or candidate.get("user") != job.get("user"):
            continue
        if str(candidate.get("status") or "").lower() in {"queued", "running", "live"}:
            continue
        candidate_dir = Path(str(candidate.get("dir") or ""))
        if not (candidate_dir / "scene-analysis.json").is_file() or not (candidate_dir / "event-analysis.json").is_file():
            continue
        same = bool(source_sha and str(candidate.get("source_sha256") or "") == source_sha)
        if not same:
            other = Path(str(candidate.get("source_path") or ""))
            same = source_path.is_file() and other.is_file() and _same_file(source_path, other)
        if same:
            complete_speech = _compatible_source_speech_index(candidate_dir, source_sha) is not None
            # Prefer a complete source-wide canonical index over a newer job
            # that only has partial/in-progress speech evidence.  If no full
            # index exists, ordinary scene/event reuse remains available and
            # the worker will perform local analysis as needed.
            found.append((1 if complete_speech else 0, float(candidate.get("created") or 0), candidate))
    return max(found, key=lambda row: (row[0], row[1]))[2] if found else None


def _hardlink_or_copy(source: Path, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    # Analysis JSON is mutable job state.  Hard-linking it would let a later
    # rerender accidentally rewrite another job's source-bound evidence.
    if source.suffix.lower() == ".json":
        shutil.copy2(source, destination)
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _link_source_bound(source: Path, destination: Path):
    """Share an immutable source-bound artifact; job writes replace the link atomically."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _source_artifact_reference(source: Path, source_job: dict, name: str) -> dict:
    stat = source.stat()
    return {"artifact": name, "source_job_id": source_job.get("id"),
            "source_sha256": source_job.get("source_sha256") or "", "bytes": stat.st_size,
            "sha256": _sha256(source), "file_id": list(_file_id(source))}


def _usable_narrative_response(payload: dict) -> bool:
    value = payload.get("response") if isinstance(payload.get("response"), dict) else payload
    if not isinstance(value, dict):
        return False
    sequence = value.get("sequence") or value.get("director_sequence")
    if not isinstance(sequence, (list, dict)) or not sequence:
        return False
    status = str(value.get("status") or "").strip().lower()
    response_status = str(value.get("director_response_status") or "").strip().upper()
    if status in {"blocked", "error", "stale", "unavailable"}:
        return False
    if response_status in {"BLOCKED", "STALE_INVALIDATED", "ERROR"}:
        return False
    return True


def _seed_source_bound_cache(job: dict) -> tuple[dict | None, str]:
    source_job, response_path = _source_bound_cache_job(job)
    if not source_job:
        return None, ""
    source_dir = Path(str(source_job.get("dir") or ""))
    copied = []
    artifact_refs = []
    for name in ("scene-analysis.json", "event-analysis.json", "semantic-blocks.json", "dialogue-search.json",
                 "caption-asr-cache.json", "source-reference.json", "stage6e-narrative-candidates.json",
                 "strict-vertical-preflight.json", "global-discovery.json", "music-analysis.json"):
        source = source_dir / name
        if source.is_file():
            _link_source_bound(source, _job_file(job, name))
            copied.append(name)
            artifact_refs.append(_source_artifact_reference(source, source_job, name))
    for source in source_dir.glob("speech-index-stage6e1-*.json"):
        if source.is_file():
            _link_source_bound(source, _job_file(job, source.name))
            copied.append(source.name)
            artifact_refs.append(_source_artifact_reference(source, source_job, source.name))
    source_map = next(iter(source_dir.glob("speech-map-stage6e2-*.json")), None)
    if source_map and source_map.is_file():
        _link_source_bound(source_map, _job_file(job, source_map.name))
        copied.append(source_map.name)
        artifact_refs.append(_source_artifact_reference(source_map, source_job, source_map.name))
    frames = source_dir / "frames"
    if frames.is_dir():
        for source in frames.rglob("*"):
            if source.is_file():
                _link_source_bound(source, _job_file(job, str(source.relative_to(source_dir))))
        copied.append("frames/")
    response = _json_read(Path(response_path), {})
    if isinstance(response, dict):
        job["cached_director_notes"] = response
    job["reuse_cached_event_analysis"] = "event-analysis.json" in copied
    job["reuse_cached_director_notes"] = isinstance(job.get("cached_director_notes"), dict)
    old_options = source_job.get("effective_options") or source_job.get("options") or {}
    for key in ("_cached_target_subject_reference", "_cached_global_discovery", "_cached_discovery_notes",
                "_cached_strict_vertical_plan", "_dialogue_boundary_excluded_shot_ids",
                "_dialogue_boundary_speech_intervals", "_dialogue_context_seconds", "_speech_index_reference",
                "_speech_activity_words", "_speech_vad_windows", "_non_speech_audio_windows",
                "_speech_activity_map_reference", "_stage6e_narrative_candidate_ids",
                "_stage6e_narrative_intervals", "_stage6e_semantic_provenance"):
        if key in old_options:
            job[key] = old_options[key]
    source_hash = str(source_job.get("source_sha256") or "")
    if not source_hash:
        provenance = (response.get("semantic_provenance") if isinstance(response, dict) else {}) or {}
        source_hash = str(provenance.get("source_sha256") or "")
    job["source_cache"] = {"status": "REUSED", "source_job_id": source_job.get("id"),
                            "source_sha256": source_hash, "response_path": response_path,
                            "files": copied, "artifact_references": artifact_refs, "new_paid_ai_calls": 0}
    _json_write(_job_file(job, "cache-reuse.json"), job["source_cache"])
    _json_write(_job_file(job, "source-artifact-references.json"), {"version": 1, "source_sha256": source_hash,
                                                                       "artifacts": artifact_refs})
    return source_job, response_path


def _seed_source_analysis_cache(job: dict) -> dict | None:
    """Reuse same-source local indexes for a new AI job without reusing a plan."""
    source_job = _source_analysis_cache_job(job)
    if not source_job:
        return None
    source_dir = Path(str(source_job.get("dir") or ""))
    copied = []
    artifact_refs = []
    for name in ("scene-analysis.json", "event-analysis.json", "music-analysis.json",
                 "dialogue-search.json", "analysis-provenance.json"):
        source = source_dir / name
        if source.is_file():
            _link_source_bound(source, _job_file(job, name))
            copied.append(name)
            artifact_refs.append(_source_artifact_reference(source, source_job, name))
    semantic_source = source_dir / FULL_SOURCE_SEMANTIC_CACHE_FILE
    semantic_source_payload = _json_read(semantic_source, {})
    semantic_source_reused = _full_source_semantic_cache_is_valid(
        semantic_source_payload, str(job.get("source_sha256") or source_job.get("source_sha256") or ""),
        source_dir=source_dir)
    if semantic_source_reused:
        _link_source_bound(semantic_source, _job_file(job, FULL_SOURCE_SEMANTIC_CACHE_FILE))
        copied.append(FULL_SOURCE_SEMANTIC_CACHE_FILE)
        artifact_refs.append(_source_artifact_reference(semantic_source, source_job, FULL_SOURCE_SEMANTIC_CACHE_FILE))
    speech_index_copied = False
    source_speech_index = _compatible_source_speech_index(
        source_dir, str(job.get("source_sha256") or source_job.get("source_sha256") or ""))
    if source_speech_index:
        source = source_speech_index
        _link_source_bound(source, _job_file(job, source.name))
        copied.append(source.name)
        artifact_refs.append(_source_artifact_reference(source, source_job, source.name))
        speech_index_copied = True
    frames = source_dir / "frames"
    if frames.is_dir():
        for source in frames.rglob("*"):
            if source.is_file():
                _link_source_bound(source, _job_file(job, str(source.relative_to(source_dir))))
        copied.append("frames/")
    job["reuse_cached_scene_analysis"] = "scene-analysis.json" in copied
    job["reuse_cached_event_analysis"] = "event-analysis.json" in copied
    job["reuse_cached_dialogue"] = speech_index_copied
    source_hash = str(source_job.get("source_sha256") or job.get("source_sha256") or "")
    job["source_cache"] = {"status": "REUSED_ANALYSIS", "source_job_id": source_job.get("id"),
                            "source_sha256": source_hash, "files": copied, "new_paid_ai_calls": 0,
                            "response_reused": False, "artifact_references": artifact_refs,
                            "semantic_coverage": ("REUSED_FULL_SOURCE" if semantic_source_reused else
                                                   "NOT_REUSED_PARTIAL_OR_UNAVAILABLE")}
    _json_write(_job_file(job, "cache-reuse.json"), job["source_cache"])
    _json_write(_job_file(job, "source-artifact-references.json"), {"version": 1, "source_sha256": source_hash,
                                                                       "artifacts": artifact_refs})
    return source_job


def _director_budget_plan(job: dict, options: dict, package: dict | None = None,
                          request_previews: dict | None = None) -> dict:
    """Estimate both stages from their real request shape, never an empty package.

    ``request_previews`` is used by the live path before the first provider
    call.  Persisted manifests are the authoritative post-call evidence and
    are read by ``_director_budget_report``.
    """
    configured_retries = max(1, min(3, int(options.get("director_retry_attempts") or 3)))
    requests = {}
    previews = request_previews if isinstance(request_previews, dict) else {}
    stage_defaults = {
        "discovery": ("ai_discovery_output_token_limit", AI_DISCOVERY_MAX_TEXT_TOKENS),
        "director": ("ai_director_output_token_limit", AI_DIRECTOR_MAX_TEXT_TOKENS),
    }
    reuse_discovery = bool(options.get("_director_retry_only") or options.get("_shared_discovery_reused"))
    for key, model_key, purpose in (("discovery", "discovery_model", "Cinematic semantic montage"),
                                    ("director", "director_model", "Cinematic final semantic plan")):
        stage_limit_key, stage_input_limit = stage_defaults[key]
        output_limit = int(options.get(stage_limit_key) or options.get("ai_output_token_limit") or 2048)
        if key == "discovery" and reuse_discovery:
            requests[key] = {"status": "REUSED", "model": options.get(model_key) or DEFAULT_OPTIONS[model_key],
                             "output_tokens": output_limit, "retry_attempts": 0, "max_expected_usd": 0.0,
                             "attempt_policy": "source-bound Discovery already validated; no provider request"}
            continue
        preview = previews.get(key) if isinstance(previews.get(key), dict) else None
        if preview:
            images = preview.get("images") or []
            preview_prompt = str(preview.get("prompt") or "")
            structured_mode = str(preview.get("structured_mode") or "auto")
            if structured_mode == "json_object" and isinstance(preview.get("schema"), dict):
                from . import ai as ai_layer
                preview_prompt = ai_layer._json_object_prompt(preview_prompt, preview["schema"])
            estimate = ai_budget.estimate_request(
                preview.get("model") or options.get(model_key) or DEFAULT_OPTIONS[model_key],
                preview_prompt, output_limit,
                image_count=len(images), audio_count=1 if preview.get("audio") else 0,
                retry_attempts=1,
                image_tokens_per_image=ai_budget.IMAGE_TOKENS_PER_IMAGE if images else None,
                max_input_tokens=int(preview.get("max_input_tokens") or stage_input_limit))
            estimate["attempt_policy"] = "one_initial_attempt; retry reserved separately"
            estimate["transport_mode"] = structured_mode
            estimate["provider_schema_bytes"] = (len(json.dumps(preview["schema"], ensure_ascii=False,
                                                                   sort_keys=True).encode("utf-8"))
                                                  if isinstance(preview.get("schema"), dict) else 0)
            requests[key] = estimate
            continue
        package_text = json.dumps(package, ensure_ascii=False, sort_keys=True) if isinstance(package, dict) and package else ""
        if not package_text:
            requests[key] = {"status": "NOT_AVAILABLE", "reason": "request_manifest_or_preview_required",
                             "model": options.get(model_key) or DEFAULT_OPTIONS[model_key],
                             "output_tokens": output_limit, "retry_attempts": 1}
            continue
        model = options.get(model_key) or DEFAULT_OPTIONS[model_key]
        text = package_text if key == "discovery" else package_text + package_text[:len(package_text) // 4]
        requests[key] = ai_budget.estimate_request(model, text, output_limit, image_count=0, audio_count=0,
                                                   retry_attempts=1, max_input_tokens=stage_input_limit)
        requests[key]["attempt_policy"] = "one_initial_attempt; retry reserved separately"
    required = [key for key in ("discovery", "director") if requests.get(key, {}).get("status") != "REUSED"]
    total = sum(float(requests[key].get("max_expected_usd") or 0) for key in required) if all(
        requests.get(key, {}).get("status") == "AVAILABLE" for key in required) else None
    return {"status": "AVAILABLE" if total is not None else "NOT_AVAILABLE",
            "requests": requests, "configured_retry_attempts": configured_retries,
            "initial_attempts_per_request": 1, "retry_reservation": "separate_on_explicit_retry",
            "reused_stages": [key for key in ("discovery", "director") if requests.get(key, {}).get("status") == "REUSED"],
            "output_token_limits": {key: int((requests.get(key) or {}).get("output_tokens") or
                                               int(options.get(stage_defaults[key][0]) or options.get("ai_output_token_limit") or 2048))
                                     for key in ("discovery", "director")},
            "text_input_limits": {"discovery": AI_DISCOVERY_MAX_TEXT_TOKENS, "director": AI_DIRECTOR_MAX_TEXT_TOKENS},
            "max_expected_cost_usd": round(total, 8) if total is not None else None,
            "proposal_max_usd": round((float(options.get("director_budget_usd") or 0)
                                        if float(options.get("director_budget_usd") or 0) > 0 or
                                        options.get("product_profile") == STORY_PRODUCT_PROFILE or
                                        options.get("planning_mode") == "semantic_director" or
                                        options.get("ai_mode") == "disabled" else 0.20), 8),
            "multimodal_cost_policy": "every attached image uses the verified local token bound; unknown multimodal cost blocks",
            "unknown_cost_is_blocked": True}


def _narrative_candidate_source_seconds(candidate: dict) -> float:
    intervals = []
    for item in (candidate.get("visual_candidates") or []):
        if not isinstance(item, dict):
            continue
        identity = str(item.get("identity_status") or "").lower()
        crop = str(item.get("vertical_crop_status") or "").lower()
        if identity not in {"confirmed", "pass"} or crop not in {"confirmed", "pass"}:
            continue
        try:
            left, right = float(item.get("source_in")), float(item.get("source_out"))
        except (TypeError, ValueError):
            continue
        if right > left:
            intervals.append((str(item.get("source_id") or ""), left, right))
    # Candidate context windows can be much wider than the independently
    # crop-confirmed source intervals.  Count only the unique verified source
    # footprints when ranking package reserve; never sum surrounding context.
    merged = []
    by_parent = {}
    for source_id, left, right in intervals:
        parent = source_id.split("::sub-", 1)[0]
        by_parent.setdefault(parent, []).append((left, right))
    for rows in by_parent.values():
        for left, right in sorted(rows):
            if merged and left <= merged[-1][1] + 0.001:
                merged[-1] = (merged[-1][0], max(merged[-1][1], right))
            else:
                merged.append((left, right))
    return round(sum(right - left for left, right in merged), 3)


def _merge_narrative_candidates(candidates: list[dict]) -> tuple[list[dict], int]:
    """Deduplicate logical candidate IDs while retaining distinct variants."""
    merged = {}
    duplicate_count = 0
    list_fields = ("visual_candidates", "visual_intervals", "source_shot_ids", "event_ids", "characters")

    def unique_values(values):
        unique, seen = [], set()
        for value in values or []:
            marker = json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, dict) else str(value)
            if marker in seen:
                continue
            seen.add(marker)
            unique.append(value)
        return unique

    for row in candidates:
        if not isinstance(row, dict) or not row.get("candidate_id"):
            continue
        candidate_id = str(row.get("candidate_id"))
        if candidate_id not in merged:
            merged[candidate_id] = dict(row)
            for key in list_fields:
                merged[candidate_id][key] = unique_values(row.get(key) or [])
            continue
        duplicate_count += 1
        target = merged[candidate_id]
        for key in list_fields:
            target[key] = unique_values(list(target.get(key) or []) + list(row.get(key) or []))
        for key in ("complete_utterance", "boundary_proof", "dialogue_unit_id", "text", "source_timestamps",
                    "real_duration_seconds", "semantic_function", "audio_policy"):
            if target.get(key) in (None, "", [], {}) and row.get(key) not in (None, "", [], {}):
                target[key] = row.get(key)
    return list(merged.values()), duplicate_count


def _has_verified_visual_candidate(candidate: dict) -> bool:
    return any(isinstance(item, dict) and
               str(item.get("identity_status") or "").lower() in {"confirmed", "pass"} and
               str(item.get("vertical_crop_status") or "").lower() in {"confirmed", "pass"}
               for item in (candidate.get("visual_candidates") or []))


def _narrative_candidate_score(candidate: dict) -> tuple:
    visual = [item for item in (candidate.get("visual_candidates") or []) if isinstance(item, dict)]
    confirmed_identity = sum(1 for item in visual
                             if str(item.get("identity_status") or "").lower() in {"confirmed", "pass"}
                             or str((item.get("identity_evidence") or {}).get("status") or "").lower() == "confirmed")
    confirmed_crop = sum(1 for item in visual
                         if str(item.get("vertical_crop_status") or "").lower() in {"confirmed", "pass"}
                         or str((item.get("strict_vertical_crop_evidence") or {}).get("status") or "").lower() == "confirmed")
    technical = confirmed_identity + confirmed_crop
    event_diversity = len({str(value) for value in (candidate.get("event_ids") or []) if value})
    visual_diversity = len({str(item.get("visual_group") or item.get("source_id") or "")
                            for item in visual if item.get("visual_group") or item.get("source_id")})
    context_reserve = sum(1 for item in visual if str(item.get("kind") or "") == "visual_context")
    return (0 if candidate.get("complete_utterance") else 1,
            -technical, -event_diversity, -visual_diversity,
            -min(_narrative_candidate_source_seconds(candidate), 12.0), -context_reserve,
            str(candidate.get("candidate_id") or ""))


def _select_narrative_candidates(candidates: list[dict], options: dict, cached_notes: dict | None = None) -> tuple[list[dict], dict]:
    """Select a deterministic, source-backed Director subset without ID exceptions."""
    usable, duplicate_count = _merge_narrative_candidates(candidates)
    ranked = sorted(usable, key=_narrative_candidate_score)
    by_id = {str(row.get("candidate_id")): row for row in usable}
    cached_ids = []
    cached_scope_proven = isinstance(cached_notes, dict) and bool(
        cached_notes.get("director_scope_fingerprint") or cached_notes.get("package_scope_fingerprint"))
    if cached_scope_proven:
        cached_ids = list(dict.fromkeys(str(value) for value in cached_notes.get("candidate_ids") or []
                                       if str(value) in by_id))
    target_seconds = max(24.0, float(options.get("duration") or 30.0) * 1.6)
    max_count = min(len(ranked), max(48, min(128, int(math.ceil(target_seconds / 0.75)))) )
    selected, selected_ids, selected_events = [], set(), set()
    reserve_seconds = 0.0
    protected_speech = [row for row in ranked if row.get("complete_utterance") is True and
                        _has_verified_visual_candidate(row)]
    visual_only_reserve = [row for row in ranked
                           if row.get("candidate_kind") == "visual_interval_without_detected_speech" and
                           _has_verified_visual_candidate(row)]
    # Current complete speech with exact crop evidence and independently
    # verified visual-only intervals are both required Director inputs.  They
    # are reserved before any cached relevance so stale cache IDs cannot evict
    # source-backed material from the package.
    protected = []
    protected_ids = set()
    for row in protected_speech + visual_only_reserve:
        candidate_id = str(row.get("candidate_id"))
        if candidate_id in protected_ids:
            continue
        protected_ids.add(candidate_id)
        protected.append(row)
    max_count = max(max_count, len(protected))
    for row in protected:
        candidate_id = str(row.get("candidate_id"))
        if candidate_id in selected_ids:
            continue
        selected.append(row)
        selected_ids.add(candidate_id)
        selected_events.update(str(value) for value in row.get("event_ids") or [] if value)
        reserve_seconds += _narrative_candidate_source_seconds(row)
    # A cached source-bound response is a relevance signal only after an
    # explicit scope fingerprint is present; older cache entries fail closed.
    for candidate_id in cached_ids:
        if len(selected) >= max_count:
            break
        if candidate_id in selected_ids:
            continue
        row = by_id[candidate_id]
        selected.append(row)
        selected_ids.add(candidate_id)
        selected_events.update(str(value) for value in row.get("event_ids") or [] if value)
        reserve_seconds += _narrative_candidate_source_seconds(row)
    for row in ranked:
        candidate_id = str(row.get("candidate_id"))
        if candidate_id in selected_ids or len(selected) >= max_count:
            continue
        event_ids = {str(value) for value in row.get("event_ids") or [] if value}
        # Cover new source events before filling the remaining budget. This is
        # diversity, not a preference for the early part of the film.
        if event_ids and event_ids.isdisjoint(selected_events):
            selected.append(row)
            selected_ids.add(candidate_id)
            selected_events.update(event_ids)
            reserve_seconds += _narrative_candidate_source_seconds(row)
    for row in ranked:
        if len(selected) >= max_count or str(row.get("candidate_id")) in selected_ids:
            continue
        selected.append(row)
        selected_ids.add(str(row.get("candidate_id")))
        reserve_seconds += _narrative_candidate_source_seconds(row)
        if len(selected) >= 24 and reserve_seconds >= target_seconds:
            break
    return selected, {"method": "unique_complete_speech_plus_verified_visual_reserve_then_event_diversity",
                      "full_candidate_count": len(usable), "submitted_candidate_count": len(selected),
                      "submitted_unique_candidate_count": len({str(row.get("candidate_id")) for row in selected}),
                      "duplicate_candidate_count_removed": duplicate_count,
                      "cached_scope_proven": cached_scope_proven,
                      "protected_complete_speech_candidate_ids": [str(row.get("candidate_id")) for row in protected_speech],
                      "verified_visual_only_candidate_ids": [str(row.get("candidate_id")) for row in visual_only_reserve],
                      "submitted_candidate_ids": [str(row.get("candidate_id")) for row in selected],
                      "submitted_source_reserve_seconds": round(reserve_seconds, 3),
                      "target_source_reserve_seconds": round(target_seconds, 3),
                      "cached_relevance_ids": cached_ids}


def _narrative_director_prompt(package: dict) -> str:
    """Build the authoritative source-bound prompt used by the final Director."""
    return ("Create a bounded Narrative Character Edit decision from this authoritative source-bound input package. "
            "Use only IDs, dialogue, events, intervals and evidence present in the package. "
            "Choose one central theme, related episodes, an ordered sequence and emotional dynamics. "
            "Complete utterances are atomic; do not invent dialogue/events; preserve original audio; "
            "context must be tied to a supplied dialogue or semantic block and never earns target identity. "
            "Return semantic block IDs, event IDs, dialogue unit IDs and source shot IDs from this package only, "
            "and echo the exact director_scope.fingerprint as director_scope_fingerprint, "
            "plus target_shot_ids/context_shot_ids, transition_reason for each adjacent pair and the required narrative fields.\n"
            "AUTHORITATIVE_INPUT_PACKAGE_JSON:\n" + json.dumps(package, ensure_ascii=False, sort_keys=True))


def _narrative_director_request(job: dict, options: dict, package: dict, *, audit: dict | None = None):
    """Send the exact prepared package through the existing budget/provider path."""
    schema = {"type": "object", "properties": {
        "theme": {"type": "string"}, "concept": {"type": "string"},
        "emotional_direction": {"type": "string"}, "opening_hook": {"type": "string"},
        "build_up": {"type": "string"}, "climax": {"type": "string"}, "resolution": {"type": "string"},
        "target_character_present": {"type": "boolean"}, "target_subject_id": {"type": "string"},
        "sequence": {"type": "array"}, "recommendations": {"type": "array"},
        "approved_shot_ids": {"type": "array"}, "target_shot_ids": {"type": "array"},
        "context_shot_ids": {"type": "array"}, "caption_intent": {"type": "string"}}}
    schema["properties"]["director_scope_fingerprint"] = {"type": "string"}
    return _ask_ai_with_budget(
        job, options, _narrative_director_prompt(package), schema=schema,
        purpose="Narrative Character Edit Director", timeout=120, cheap=False,
        images=None, audit=audit, model=str(options.get("director_model") or DEFAULT_OPTIONS["director_model"]))


def _narrative_response_value(response: dict | None) -> dict:
    if not isinstance(response, dict):
        return {}
    value = response.get("response") if isinstance(response.get("response"), dict) else response
    return value if isinstance(value, dict) else {}


def _narrative_sequence_rows(response: dict) -> list[dict]:
    value = _narrative_response_value(response)
    sequence = value.get("director_sequence") or value.get("sequence")
    if isinstance(sequence, dict):
        sequence = sequence.get("rows") or []
    return [row for row in sequence or [] if isinstance(row, dict)]


def _validate_narrative_director_response(response: dict, package: dict, provenance: dict,
                                          blocks: list[dict] | None = None) -> dict:
    """Validate model references and exact semantic provenance locally."""
    value = _narrative_response_value(response)
    errors = []
    package_provenance = package.get("semantic_provenance") if isinstance(package, dict) else None
    response_provenance = value.get("semantic_provenance")
    if not cinematic_stage6e.provenance_matches(response_provenance, provenance):
        errors.append("semantic_provenance_mismatch")
    if isinstance(response_provenance, dict) and isinstance(provenance, dict):
        supplied = dict(response_provenance)
        supplied_fp = supplied.pop("input_fingerprint", "")
        if supplied_fp != cinematic_stage6e.fingerprint(supplied) or supplied != {k: v for k, v in provenance.items() if k != "input_fingerprint"}:
            errors.append("semantic_provenance_not_locally_verified")
    if isinstance(package_provenance, dict) and package_provenance != provenance:
        errors.append("package_provenance_mismatch")
    # A cached response is reusable only when it proves that it was produced
    # for the exact current candidate/block scope.  Older source-bound cache
    # files intentionally fail closed here; provenance alone cannot prove
    # that the candidate set and interval boundaries stayed unchanged.
    if str(value.get("director_response_mode") or "").lower() == "cached_source_bound":
        expected_scope = ((package.get("director_scope") or {}).get("fingerprint")
                          if isinstance(package, dict) else "")
        supplied_scope = str(value.get("director_scope_fingerprint") or
                             value.get("package_scope_fingerprint") or "")
        if not supplied_scope:
            errors.append("director_response_scope_unproven")
        elif not expected_scope or supplied_scope != str(expected_scope):
            errors.append("director_response_scope_mismatch")
    known_candidates = {str(row.get("candidate_id")) for row in package.get("candidates") or [] if row.get("candidate_id")}
    known_events = {str(event_id) for row in package.get("candidates") or [] for event_id in row.get("event_ids") or []}
    known_shots = {str(shot_id) for row in package.get("candidates") or []
                   for shot_id in row.get("allowed_context_shots") or []}
    known_shots.update(str(item.get("source_id")) for row in package.get("candidates") or []
                       for item in row.get("visual_candidates") or [] if item.get("source_id"))
    known_blocks = {str(row.get("id")) for row in package.get("semantic_blocks") or [] if row.get("id")}
    known_units = {str(unit_id) for row in package.get("semantic_blocks") or []
                   for unit_id in row.get("dialogue_unit_ids") or []}
    known_blocks.update(str(row.get("block_id")) for row in blocks or [] if row.get("block_id"))
    for row in _narrative_sequence_rows(value):
        block_id = str(row.get("block_id") or "")
        if block_id and block_id not in known_blocks:
            errors.append(f"unknown_block_id:{block_id}")
        for key in ("required_dialogue_unit_ids", "dialogue_unit_ids"):
            for unit_id in row.get(key) or []:
                if str(unit_id) not in known_units:
                    errors.append(f"unknown_dialogue_unit_id:{unit_id}")
        for shot_id in row.get("allowed_visual_interludes") or []:
            if str(shot_id) not in known_shots and str(shot_id) not in known_blocks:
                errors.append(f"unknown_visual_id:{shot_id}")
    for key, known in (("candidate_ids", known_candidates), ("approved_shot_ids", known_shots),
                       ("target_shot_ids", known_shots), ("context_shot_ids", known_shots)):
        for item in value.get(key) or []:
            if str(item) not in known:
                errors.append(f"unknown_{key}:{item}")
    for item in value.get("recommendations") or []:
        if isinstance(item, dict) and item.get("event_id") and str(item["event_id"]) not in known_events:
            errors.append(f"unknown_event_id:{item['event_id']}")
    errors = list(dict.fromkeys(errors))
    return {"status": "PASS" if not errors else "BLOCKED", "errors": errors,
            "checked_candidate_count": len(known_candidates), "checked_block_count": len(known_blocks),
            "checked_dialogue_unit_count": len(known_units), "source_bound": not errors}


def _build_narrative_director_input_package(job: dict, options: dict, narrative_report: dict,
                                            scenes: list[dict], events: list[dict]) -> dict:
    candidates = list((narrative_report or {}).get("candidates") or [])
    selected, selection = _select_narrative_candidates(
        candidates, options, job.get("cached_director_notes") if isinstance(job.get("cached_director_notes"), dict) else None)
    event_by_id = {str(x.get("id")): x for x in events if isinstance(x, dict)}
    compact = []
    for candidate in selected:
        visual = []
        for item in (candidate.get("visual_candidates") or []):
            visual.append({key: item.get(key) for key in (
                "source_id", "source_in", "source_out", "duration_seconds", "kind", "event_id",
                "visual_group", "identity_status", "vertical_crop_status", "identity_evidence",
                "strict_vertical_crop_evidence", "theme_fit_status", "original_audio_policy") if key in item})
        events_for_candidate = []
        for event_id in candidate.get("event_ids") or []:
            event = event_by_id.get(str(event_id))
            if event:
                events_for_candidate.append({key: event.get(key) for key in (
                    "id", "start", "end", "duration", "description", "dialogue", "focus_mode",
                    "shot_ids", "subject_track_count") if key in event})
        compact.append({"candidate_id": candidate.get("candidate_id"),
                        "dialogue_unit_id": candidate.get("dialogue_unit_id"),
                        "text": candidate.get("text"),
                        "complete_utterance": candidate.get("complete_utterance"),
                        "context_before": candidate.get("context_before"),
                        "context_after": candidate.get("context_after"),
                        "source_timestamps": candidate.get("source_timestamps"),
                        "real_duration_seconds": candidate.get("real_duration_seconds"),
                        "available_duration_variants": sorted({round(float(x), 3) for x in (
                            [candidate.get("real_duration_seconds") or 0] +
                            [item.get("duration_seconds") or 0 for item in visual]) if float(x or 0) > 0}),
                        "boundary_proof": candidate.get("boundary_proof"),
                        "dialogue_boundary_evidence": candidate.get("dialogue_boundary_evidence"),
                        "source_shot_ids": candidate.get("source_shot_ids") or [],
                        "event_ids": candidate.get("event_ids") or [],
                        "characters": candidate.get("characters") or [],
                        "semantic_function": candidate.get("semantic_function"),
                        "visual_candidates": visual,
                        "visual_intervals": candidate.get("visual_intervals") or [],
                        "identity_evidence": [item.get("identity_evidence") for item in visual],
                        "crop_evidence": [item.get("strict_vertical_crop_evidence") for item in visual],
                        "event_descriptions": events_for_candidate,
                        "allowed_context_shots": list(dict.fromkeys(candidate.get("source_shot_ids") or [])),
                        "audio_policy": candidate.get("audio_policy") or "preserve_original"})
    source = job.get("source") or {}
    semantic_provenance = (narrative_report or {}).get("provenance")
    semantic_rows = _semantic_blocks(job.get("cached_director_notes") if isinstance(job.get("cached_director_notes"), dict) else None,
                                     events, scenes, [], semantic_provenance)
    director_scope_payload = {
        "candidate_intervals": [{
            "candidate_id": row.get("candidate_id"),
            "source_timestamps": row.get("source_timestamps") or [],
            "visual_candidates": [{key: item.get(key) for key in ("source_id", "source_in", "source_out", "kind")}
                                  for item in row.get("visual_candidates") or [] if isinstance(item, dict)],
        } for row in compact if isinstance(row, dict)],
        "semantic_blocks": [{"id": row.get("id"), "source_intervals": row.get("source_intervals") or []}
                            for row in semantic_rows if isinstance(row, dict)],
    }
    package = {"version": "cinematic-director-input-package-6f4",
               "status": "READY_FOR_DIRECTOR_REVIEW", "source_sha256": job.get("source_sha256"),
               "source_name": source.get("name"), "source_duration_seconds": source.get("duration"),
               "target_character": options.get("target_character") or options.get("edit_focus_text"),
               "candidate_count": len(candidates), "included_candidate_count": len(compact),
               "selection": selection,
               "candidates": compact,
               "semantic_provenance": semantic_provenance,
               "director_scope": {
                   "fingerprint": cinematic_stage6e.fingerprint(director_scope_payload),
                   "candidate_count": len(director_scope_payload["candidate_intervals"]),
                   "semantic_block_count": len(director_scope_payload["semantic_blocks"]),
               },
               "semantic_blocks": [{key: row.get(key) for key in (
                   "id", "source_event_id", "source_event_ids", "source_intervals", "source_start", "source_end",
                   "block_type", "content", "full_original_dialogue", "dialogue_context", "dialogue_units",
                   "dialogue_unit_ids", "required_dialogue_unit_ids", "allowed_edit_boundaries") if key in row}
                                   for row in semantic_rows if isinstance(row, dict)],
               "index_summary": {"scene_count": len(scenes), "event_count": len(events),
                                 "narrative_provenance": (narrative_report or {}).get("provenance")},
               "director_requirements": {
                   "choose_central_theme": True, "choose_related_episodes": True,
                   "choose_sequence": True, "choose_emotional_dynamic": True,
                   "complete_utterances_are_atomic": True,
                   "do_not_invent_dialogue_or_events": True,
                   "source_timestamps_are_canonical": True,
                   "target_policy": "experimental_60_percent_target_up_to_40_percent_confirmed_context",
                   "unknown_and_remainder_are_not_credit": True,
                   "context_must_be_source_backed_dialogue_or_allowed_visual_context": True,
                   "preserve_original_audio": True, "no_random_padding": True,
                   "captions_max_lines": 2, "identity_and_crop_must_be_evidenced": True,
                   "theme_fit_and_director_approval": "NOT_CONFIRMED"},
               "existing_indexes": [name for name in (
                   "scene-analysis.json", "event-analysis.json", "stage6e-narrative-candidates.json",
                   "semantic-blocks.json", "speech-index-stage6e1-*.json", "speech-map-stage6e2-*.json")
                                    if (_job_file(job, name).is_file() or "*" in name)],
               "budget_plan": _director_budget_plan(job, options, {"candidates": compact})}
    _json_write(_job_file(job, "director-input-package.json"), package)
    return package


def _cached_narrative_director_response(job: dict) -> tuple[dict | None, str]:
    """Load a source-bound/test Director answer without contacting a provider.

    The ordinary UI can use a locally supplied response fixture while paid
    calls are disabled.  A response saved in the job directory is preferred;
    the environment path exists only for isolated integration tests and local
    operator-controlled experiments.
    """
    candidates = []
    inline = job.get("cached_director_notes")
    if isinstance(inline, dict):
        candidates.append((inline, "job.cached_director_notes"))
    job_dir = Path(str(job.get("dir") or ""))
    if job_dir:
        path = job_dir / "director-response.json"
        if path.is_file():
            candidates.append((_json_read(path, {}), "job/director-response.json"))
    fixture = str(os.getenv("PEAKCUT_CINEMATIC_DIRECTOR_RESPONSE_FILE") or "").strip()
    if fixture:
        path = Path(fixture).expanduser()
        if path.is_file():
            candidates.append((_json_read(path, {}), "PEAKCUT_CINEMATIC_DIRECTOR_RESPONSE_FILE"))
    # A new ordinary-UI job may not have a response in its own directory yet.
    # Reuse only a response attached to an identical source; never reuse an
    # old rendered MP4 or a response whose source provenance disagrees.
    source_job, response_path = _source_bound_cache_job(job)
    if source_job and response_path:
        candidates.append((_json_read(Path(response_path), {}),
                           f"cached_job:{source_job.get('id')}:{Path(response_path).name}"))
    for raw, source in candidates:
        if not isinstance(raw, dict):
            continue
        payload = raw.get("director_response") if isinstance(raw.get("director_response"), dict) else raw
        if isinstance(payload.get("response"), dict):
            payload = payload["response"]
        if not isinstance(payload, dict):
            continue
        if not _usable_narrative_response(payload):
            continue
        result = dict(payload)
        result.setdefault("status", "available")
        result["director_response_source"] = str(raw.get("source") or source)[:240]
        result["director_response_mode"] = "cached_source_bound" if source.startswith("cached_job:") else "cached_or_test"
        result["paid_ai_calls"] = 0
        result["new_paid_ai_calls"] = 0
        result["new_paid_ai_calls_usd"] = 0.0
        return result, source
    return None, ""


def _director_budget_report(job: dict, options: dict, *, status: str, source: str = "") -> dict:
    """Persistable first-live-call budget evidence; never authorizes a call."""
    discovery_model = str(options.get("discovery_model") or DEFAULT_OPTIONS["discovery_model"])
    director_model = str(options.get("director_model") or DEFAULT_OPTIONS["director_model"])
    limit = int(options.get("ai_output_token_limit") or 2048)
    ledger_path = Path(str(job.get("ai_budget_ledger_path") or (Path(job["dir"]) / "ai-budget-ledger.json")))
    remaining = None
    ledger_status = "NOT_CONFIGURED"
    if ledger_path.is_file():
        snapshot = ai_budget.BudgetLedger(ledger_path, float(options.get("ai_budget_usd") or 0), limit).snapshot()
        budget = snapshot.get("budget_usd")
        remaining = round(max(0.0, float(budget or 0) - float(snapshot.get("spent_usd") or 0) -
                             float(snapshot.get("reserved_usd") or 0)), 8) if budget is not None else None
        ledger_status = "READY"
    package = _json_read(_job_file(job, "director-input-package.json"), {})
    plan = package.get("budget_plan") if isinstance(package, dict) else None
    if not isinstance(plan, dict) and isinstance(job.get("_director_budget_preflight"), dict):
        plan = job.get("_director_budget_preflight")
    if not isinstance(plan, dict):
        plan = _director_budget_plan(job, options, package if isinstance(package, dict) else None)
    manifest_rows = {}
    for key, name in (("discovery", "ai-request-discovery.json"), ("director", "ai-request-director.json")):
        payload = _json_read(_job_file(job, name), {})
        if isinstance(payload, dict) and payload.get("status"):
            manifest_rows[key] = payload
    requests = dict(plan.get("requests") or {})
    paid_calls = 0
    paid_cost = 0.0
    usage_rows = []
    for key, manifest in manifest_rows.items():
        estimate = manifest.get("estimate") if isinstance(manifest.get("estimate"), dict) else {}
        row = {**estimate, "status": manifest.get("status"), "model": manifest.get("model"),
               "payload": manifest.get("payload") or {}, "paid_call_made": bool(manifest.get("paid_call_made")),
               "transport": manifest.get("transport") or {},
               "actual_cost_usd": manifest.get("actual_cost_usd"), "usage_status": manifest.get("usage_status"),
               "response_hash": manifest.get("response_hash"), "http_status": manifest.get("http_status"),
               "failure_kind": manifest.get("failure_kind")}
        requests[key] = row
        if manifest.get("paid_call_made"):
            paid_calls += 1
        if manifest.get("actual_cost_usd") is not None:
            paid_cost += max(0.0, float(manifest.get("actual_cost_usd") or 0))
        audit = manifest.get("audit") if isinstance(manifest.get("audit"), dict) else {}
        if audit:
            usage_rows.append({k: audit.get(k) for k in ("model", "input_tokens", "output_tokens", "tokens",
                                                          "provider_cost_usd", "provider_request_id", "provider_name",
                                                          "finish_reason", "structured_output_mode") if audit.get(k) is not None})
    if manifest_rows:
        plan = {**plan, "requests": requests,
                "manifest_source": "ai-request-*.json",
                "max_expected_cost_usd": round(sum(float((requests.get(key) or {}).get("one_attempt_usd") or 0)
                                                     for key in ("discovery", "director")
                                                     if (requests.get(key) or {}).get("status") == "AVAILABLE"), 8) or None,
                "cost_estimate_status": "AVAILABLE" if all((requests.get(key) or {}).get("status") == "AVAILABLE"
                                                             for key in ("discovery", "director")) else "PARTIAL_REQUESTS"}
    permission = "GRANTED" if options.get("director_budget_permission") and float(options.get("director_budget_usd") or 0) > 0 else "NOT_GRANTED"
    configured = round(float(options.get("director_budget_usd") or 0), 8)
    note = ("Cached source-bound response reused; no provider request was made." if status == "CACHED_RESPONSE_REUSED" else
            "No provider request was made; explicit permission and a positive budget are required." if permission == "NOT_GRANTED" else
            "Provider request may proceed only after the ledger reserves the full bounded maximum.")
    return {"version": "cinematic-director-budget-6f3",
            "status": status, "source": source, "discovery_model": discovery_model,
            "director_model": director_model, "preferred_first_live_model": director_model,
            "max_output_tokens": limit, "estimated_cost_usd": options.get("ai_request_estimated_cost_usd"),
            "configured_budget_usd": configured,
            "proposal_max_usd": (configured if configured > 0 or options.get("product_profile") == STORY_PRODUCT_PROFILE or
                                  options.get("planning_mode") == "semantic_director" or
                                  options.get("ai_mode") == "disabled" else 0.20),
            "max_expected_cost_usd": plan.get("max_expected_cost_usd"),
            "cost_estimate_status": plan.get("cost_estimate_status") or plan.get("status"), "requests": requests,
            "configured_retry_attempts": plan.get("configured_retry_attempts", int(options.get("director_retry_attempts") or 3)),
            "initial_attempts_per_request": plan.get("initial_attempts_per_request", 1),
            "retry_reservation": plan.get("retry_reservation", "separate_on_explicit_retry"),
            "pricing_source": "local OpenRouter price snapshot; live model availability/pricing recheck required before any paid request",
            "pricing": {model: ai_budget.model_pricing(model) for model in (discovery_model, director_model)},
            "historical_manifest_paid_calls": paid_calls,
            "historical_manifest_paid_cost_usd": round(paid_cost, 8),
            "new_paid_ai_calls": 0 if job.get("recovery_local_only") else paid_calls,
            "new_paid_ai_calls_usd": 0.0 if job.get("recovery_local_only") else round(paid_cost, 8),
            "ledger_status": ledger_status, "ledger_remaining_usd": remaining,
            "permission": permission, "note": note,
            "ledger_spent_usd": (snapshot.get("spent_usd") if ledger_path.is_file() else None),
            "ledger_reserved_usd": (snapshot.get("reserved_usd") if ledger_path.is_file() else None),
            "provider_usage": usage_rows,
            "actual_usage_status": ("PROVIDER_USAGE" if usage_rows and status not in {"REQUEST_FAILED", "RESPONSE_VALIDATION_FAILED"}
                                    else "RESPONSE_VALIDATION_FAILED" if usage_rows and status == "RESPONSE_VALIDATION_FAILED"
                                    else "FAILED" if status == "REQUEST_FAILED" and manifest_rows else
                                    "NOT_RUN" if not manifest_rows else "PENDING")}


def _director_budget_preflight(job: dict, options: dict, plan: dict) -> tuple[bool, str, float | None]:
    """Check both bounded stages before Discovery reserves or spends anything."""
    if plan.get("status") != "AVAILABLE" or plan.get("max_expected_cost_usd") is None:
        return False, "AI budget preflight is unavailable for one or more real request payloads.", None
    budget = options.get("ai_budget_usd")
    if budget is None:
        return True, "", None
    ledger_path = Path(str(job.get("ai_budget_ledger_path") or (Path(job["dir"]) / "ai-budget-ledger.json")))
    ledger = ai_budget.BudgetLedger(ledger_path, float(budget), int(options.get("ai_output_token_limit") or 2048))
    snapshot = ledger.snapshot()
    remaining = max(0.0, float(budget) - float(snapshot.get("spent_usd") or 0) - float(snapshot.get("reserved_usd") or 0))
    expected = float(plan.get("max_expected_cost_usd") or 0)
    if expected > remaining + 1e-9:
        return False, (f"AI budget preflight blocked both stages: bounded initial requests require ${expected:.8f}, "
                       f"but only ${remaining:.8f} remains."), remaining
    return True, "", remaining


def _ai_safe_source_text(value, limit=320) -> str:
    from . import brain
    return brain._safe(value, limit)


def _compact_ai_event(event: dict, scene_by_id: dict[str, dict], semantic_by_event: dict[str, dict], *,
                      image_labels=None, include_shot_ids=False,
                      dialogue_limit: int = 480, context_limit: int = 360) -> dict:
    event_id = str(event.get("id") or "")
    shots = [scene_by_id.get(str(shot_id)) for shot_id in (event.get("shot_ids") or [])]
    shots = [shot for shot in shots if isinstance(shot, dict)]
    numeric = {}
    for key in ("brightness", "motion_intensity", "sharpness"):
        values = [float(shot[key]) for shot in shots if isinstance(shot.get(key), (int, float))]
        if values:
            numeric[key] = round(sum(values) / len(values), 3)
    block = semantic_by_event.get(event_id) or {}
    context_parts = []
    for key in ("content", "dialogue_context", "action_or_emotion"):
        value = _ai_safe_source_text(block.get(key), 180)
        if value and value not in context_parts:
            context_parts.append(value)
    tags = [_ai_safe_source_text(value, 40) for value in (block.get("theme_tags") or [])[:5]]
    tags = [value for value in tags if value]
    if tags:
        context_parts.append("themes=" + ", ".join(tags))
    audience_hint = audience_discovery.diagnostics(
        [event.get("dialogue")],
        event_ids=[event_id],
        source_start=event.get("start"),
        source_end=event.get("end"),
    )
    characteristics = {
        "focus_mode": _ai_safe_source_text(event.get("focus_mode"), 60),
        "visual_group": _ai_safe_source_text(event.get("dominant_visual_group"), 60),
        "shot_count": int(event.get("shot_count") or len(shots)),
        "face_shot_count": int(event.get("face_shot_count") or 0),
        "local_score": round(float(event.get("local_discovery_score") or 0), 4),
        "audience_hint": {
            "score": audience_hint["score"],
            "status": audience_hint["status"],
            "cues": audience_hint["cues"],
            "patterns": audience_hint["patterns"],
            "provenance": audience_hint["provenance"],
        },
        **numeric,
    }
    row = {
        "event_id": event_id,
        "source_timestamps": {"start": round(float(event.get("start") or 0), 3),
                               "end": round(float(event.get("end") or 0), 3)},
        "duration": round(float(event.get("duration") or 0), 3),
        "local_characteristics": characteristics,
        "dialogue": _ai_safe_source_text(event.get("dialogue"), dialogue_limit),
        "context": _ai_safe_source_text(" | ".join(context_parts), context_limit),
        "image_labels": [str(value) for value in (image_labels or [])],
    }
    if include_shot_ids:
        row["source_shot_ids"] = [str(value) for value in (event.get("shot_ids") or [])[:32]]
        if block.get("id"):
            row["semantic_anchor"] = {
                "block_id": str(block.get("id")),
                "dialogue_unit_ids": [str(value) for value in (block.get("dialogue_unit_ids") or [])[:32]],
            }
    return row


def _ai_mode_context(options: dict, music_analysis: dict | None, music: dict | None,
                     semantic_blocks: list[dict] | None = None) -> dict:
    analysis = music_analysis or {}
    adaptive_story = _is_adaptive_story(options)
    minimum, maximum = _story_duration_bounds(options)
    _source_duration, source_bounds, speed = _story_ai_candidate_search_args(options, semantic_blocks)
    return {
        "edit_mode": str(options.get("edit_mode") or "cinematic_story"),
        "edit_focus": str(options.get("edit_focus") or "auto"),
        "edit_focus_text": _ai_safe_source_text(options.get("edit_focus_text"), 160),
        "atmosphere": str(options.get("atmosphere") or "dramatic"),
        # Adaptive Story has no hidden 45-second target.  Send the bounded
        # range and let the local solver select the natural source span.
        "duration_mode": str(options.get("duration_mode") or "fixed"),
        "target_duration_seconds": (None if adaptive_story else round(float(options.get("duration") or 0), 3)),
        "duration_range_seconds": ({"min": round(minimum, 3), "max": round(maximum, 3)}
                                    if adaptive_story else None),
        "light_uniquization_speed": round(speed, 3),
        "source_candidate_duration_range_seconds": (
            {"min": round(float(source_bounds["min_duration"]), 3),
             "max": round(float(source_bounds["max_duration"]), 3)}
            if adaptive_story else None),
        "candidate_scope": ("complete_source_bound_conversation_windows_with_natural_30_60_second_bounds"
                            if adaptive_story else "source_bound_candidates_for_legacy_fixed_duration"),
        "audio_mode": str(options.get("audio_mode") or "music_only"),
        "caption_language": str(options.get("caption_language") or "en"),
        "music": {
            "title": _ai_safe_source_text((music or {}).get("title") or "Original Audio", 120),
            "bpm": analysis.get("bpm_estimate"),
            "rhythm_confidence": analysis.get("rhythm_confidence"),
            "high_energy_sections": (analysis.get("high_energy_sections") or [])[:8],
            "build_up_sections": (analysis.get("build_up_sections") or [])[:8],
        },
    }


def _ai_frame_candidates(job_dir: Path, event: dict, *, max_frames=2) -> list[tuple[bytes, str, str]]:
    found = []
    for index, rel_value in enumerate(event.get("representative_frames") or []):
        frame = (job_dir / Path(str(rel_value))).resolve()
        if (job_dir not in frame.parents or not frame.is_file() or
                frame.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp")):
            continue
        try:
            raw = frame.read_bytes()
        except OSError:
            continue
        if 0 < len(raw) <= 512 * 1024:
            mime = "image/jpeg" if frame.suffix.lower() in (".jpg", ".jpeg") else "image/png"
            found.append((raw, mime, f"{event.get('id')}:frame-{index + 1}"))
        if len(found) >= max_frames:
            break
    return found


def _build_compact_ai_payloads(job: dict, events: list[dict], options: dict,
                               music_analysis: dict | None = None, music: dict | None = None,
                               semantic_blocks: list[dict] | None = None,
                               candidate_limit: int = AI_DISCOVERY_MAX_EVENTS,
                               selected_event_ids=None) -> dict:
    """Build the exact small text/image payload shape used by both AI stages."""
    job_dir = Path(job["dir"]).resolve()
    scene_data = _json_read(job_dir / "scene-analysis.json", {})
    scenes = scene_data.get("scenes") if isinstance(scene_data, dict) else []
    scene_by_id = {str(row.get("id")): row for row in scenes or [] if isinstance(row, dict) and row.get("id")}
    blocks = semantic_blocks if isinstance(semantic_blocks, list) else cinematic_stage6d.build_semantic_blocks(events, scenes, [])
    semantic_by_event = _semantic_block_by_event(blocks)
    candidates = _event_candidates(events, candidate_limit)
    if options.get("product_profile") == STORY_PRODUCT_PROFILE:
        candidate_duration, candidate_bounds, _speed = _story_ai_candidate_search_args(options, blocks)
        arcs = _story_conversation_arc_candidates(
            events, blocks, candidate_duration, limit=None,
            excluded_intervals=options.get("batch_excluded_source_intervals") or [], **candidate_bounds)
        arcs = _select_diverse_story_arcs(arcs, limit=12)
        chosen_ids = set()
        for arc, _report in arcs:
            ids = {str(event.get("id")) for event in arc}
            # Preserve a complete candidate window; do not chop it to a
            # transport limit and then present it as a connected conversation.
            if len(chosen_ids | ids) <= candidate_limit:
                chosen_ids.update(ids)
        if chosen_ids:
            candidates = [event for event in events if str(event.get("id")) in chosen_ids]
        elif int(options.get("batch_index") or 0) > 0:
            # A requested batch item with no unused complete conversation is
            # blocked later as an unavailable story, never padded with a
            # duplicate or unrelated event.
            candidates = []
    active_story = _is_active_speaker_vertical_story(options)
    active_index = options.get("_active_speaker_index") if active_story else None
    active_intervals_by_block = {}
    active_renderable_units = {}
    active_coverage_by_block = {}
    active_candidate_event_ids = set()
    active_verified_blocks_by_event = {}
    if active_story and isinstance(active_index, dict):
        for block in blocks:
            block_id = str(block.get("id") or "")
            intervals = _active_speaker_intervals_for_block(active_index, block)
            coverage_rows = []
            for unit in block.get("dialogue_units") or []:
                if not unit.get("complete"):
                    continue
                coverage_rows.append(_active_speaker_dialogue_coverage(active_index, block, unit))
            covered_ids = [row["unit_id"] for row in coverage_rows if row.get("covered")]
            active_intervals_by_block[block_id] = intervals
            active_renderable_units[block_id] = covered_ids
            active_coverage_by_block[block_id] = coverage_rows
            if covered_ids:
                for value in (block.get("source_event_ids") or [block.get("source_event_id")]):
                    if value:
                        event_id = str(value)
                        active_candidate_event_ids.add(event_id)
                        active_verified_blocks_by_event.setdefault(event_id, []).append(block)
        # Discovery/Director must review only material that can be rendered in
        # the mandatory vertical contract.  It still receives semantic units,
        # not the technical intervals as independent story candidates.
        if active_story:
            # The normal event shortlist is useful for generic cinematic AI,
            # but it can contain only one of several newly verified semantic
            # blocks.  For Active Speaker, the source-bound verified pool is
            # the admissible shortlist; keep all of it up to the transport
            # limit so Director can choose a coherent multi-block sequence.
            verified_events = [event for event in events if str(event.get("id")) in active_candidate_event_ids and
                               active_verified_blocks_by_event.get(str(event.get("id")))]
            candidates = _event_candidates(verified_events, candidate_limit)
    event_frames = {str(event.get("id")): _ai_frame_candidates(job_dir, event) for event in candidates}
    # Timeline anchors plus local-scoring coverage keep the source diverse;
    # image count is bounded independently of event count.
    image_event_ids = []
    if candidates:
        for index in range(min(AI_DISCOVERY_MAX_IMAGES, len(candidates))):
            position = min(len(candidates) - 1, round((len(candidates) - 1) * index /
                                                       max(1, min(AI_DISCOVERY_MAX_IMAGES, len(candidates)) - 1)))
            event_id = str(candidates[int(position)].get("id"))
            if event_id not in image_event_ids and event_frames.get(event_id):
                image_event_ids.append(event_id)
        for event in sorted(candidates, key=lambda row: float(row.get("local_discovery_score") or 0), reverse=True):
            event_id = str(event.get("id"))
            if len(image_event_ids) >= AI_DISCOVERY_MAX_IMAGES:
                break
            if event_id not in image_event_ids and event_frames.get(event_id):
                image_event_ids.append(event_id)
    discovery_images, discovery_labels = [], {}
    for event_id in image_event_ids[:AI_DISCOVERY_MAX_IMAGES]:
        frame = event_frames[event_id][0]
        discovery_images.append((frame[0], frame[1]))
        discovery_labels[event_id] = [frame[2]]
    discovery_rows = []
    for event in candidates:
        event_id = str(event.get("id"))
        row = _compact_ai_event(event, scene_by_id, semantic_by_event,
                                image_labels=discovery_labels.get(event_id, []),
                                dialogue_limit=300, context_limit=60)
        if active_story and isinstance(active_index, dict):
            row["context"] = _ai_safe_source_text(row.get("context"), 0)
            verified_blocks = active_verified_blocks_by_event.get(event_id) or []
            block = (max(verified_blocks, key=lambda item: (
                len(active_renderable_units.get(str(item.get("id") or "")) or []),
                -float(item.get("source_start") or 0))) if verified_blocks else
                     semantic_by_event.get(event_id) or {})
            block_id = str(block.get("id") or "")
            intervals = active_intervals_by_block.get(block_id) or []
            compact_coverage = [{
                "unit_id": str(item.get("unit_id") or ""),
                "source_start": float(item.get("source_start") or 0),
                "source_end": float(item.get("source_end") or 0),
                "covered": bool(item.get("covered")),
                "interval_count": len(item.get("intervals") or []),
            } for item in active_coverage_by_block.get(block_id, [])]
            row["semantic_story_candidate"] = {
                "semantic_block_id": block_id,
                "source_event_ids": [str(value) for value in block.get("source_event_ids") or [event_id]],
                "renderable_complete_dialogue_unit_ids": active_renderable_units.get(block_id, []),
                "vertical_capacity_status": "PASS" if (
                    active_renderable_units.get(block_id) or not (block.get("dialogue_units") or [])) else "BLOCKED",
                "dialogue_unit_coverage": [{
                    "unit_id": item["unit_id"], "source_start": item["source_start"],
                    "source_end": item["source_end"], "covered": item["covered"]
                } for item in compact_coverage],
                "dialogue_units": [{
                    "id": str(unit.get("id") or ""),
                    "source_timestamps": {"start": float(unit.get("start") or 0),
                                           "end": float(unit.get("end") or 0)},
                    "text": _ai_safe_source_text(unit.get("text"), 220),
                    "complete": bool(unit.get("complete")),
                    "context_before": _ai_safe_source_text(unit.get("context_before"), 160),
                    "context_after": _ai_safe_source_text(unit.get("context_after"), 160),
                } for unit in (block.get("dialogue_units") or [])[:12]],
                "available_vertical_seconds": round(sum(
                    float(item.get("available_duration") or 0) for item in intervals), 3),
                "active_speaker_interval_count": len(intervals),
                "continuity": {
                    "status": "PASS" if intervals else "BLOCKED",
                    "source": "same_semantic_block_and_canonical_dialogue_unit_across_source_events",
                    "speaker_ids": sorted({str(item.get("speaker_id") or "") for item in intervals if item.get("speaker_id")}),
                },
                "participants": [str(value)[:100] for value in (
                    event.get("characters") or event.get("target_characters") or [])[:8]],
            }
        discovery_rows.append(row)
    active_payload = None
    active_payload_fingerprint = ""
    if active_story and isinstance(active_index, dict):
        active_payload = {
            "version": "peakcut-active-speaker-semantic-payload-2-multi-event-av-sync",
            "index_version": active_index.get("version"),
            "index_status": active_index.get("status"),
            "index_scope": active_index.get("analysis_scope"),
            "speech_index_fingerprint": active_index.get("speech_index_fingerprint"),
            "candidate_event_ids": [str(row.get("event_id")) for row in discovery_rows],
            "verified_conversation": {key: value for key, value in
                                      ((active_index.get("progressive_search") or {}).get("verified_conversation") or {}).items()
                                      if key != "notes"},
            "candidates": [row.get("semantic_story_candidate") for row in discovery_rows],
        }
        active_payload_fingerprint = hashlib.sha256(json.dumps(
            active_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        options["_active_speaker_payload_fingerprint"] = active_payload_fingerprint
    mode_context = _ai_mode_context(options, music_analysis, music, semantic_blocks=blocks)
    discovery_prompt = (
        "You are Discovery AI for a source-backed cinematic edit. Evaluate the supplied events only. "
        "Return at most 14 compact recommendations. Each item must contain only event_id and numeric score 0-100. "
        "Do not include reasons, sub-scores, explanations, an edit plan, an order, invented dialogue, "
        "or IDs not in this request. Return JSON only. "
        "The event_id and source_timestamps are canonical source-space references.\n"
        + audience_discovery.DISCOVERY_INSTRUCTION + "\n"
        "Edit mode and constraints:\n" + json.dumps(mode_context, ensure_ascii=False, separators=(",", ":")) +
        "\nDiscovery candidates:\n" + json.dumps(discovery_rows, ensure_ascii=False, separators=(",", ":")) +
        ("\nLocally verified conversation (ordered complete unit IDs):\n" +
         json.dumps((active_payload or {}).get("verified_conversation") or {}, ensure_ascii=False, separators=(",", ":"))
         if active_story else ""))

    requested_ids = [str(value) for value in (selected_event_ids or [])]
    selected_scope = bool(requested_ids)
    if not requested_ids:
        ranked = sorted(candidates, key=lambda row: float(row.get("local_discovery_score") or 0), reverse=True)
        requested_ids = [str(row.get("id")) for row in ranked[:4]]
    # An explicitly supplied local candidate is already bounded by the Story
    # conversation/semantic-block search. Do not cut its complete dialogue
    # run back to the historical four-event Director cap.
    requested_ids = list(dict.fromkeys(requested_ids))
    if not selected_scope:
        requested_ids = requested_ids[:8]
    by_id = {str(event.get("id")): event for event in candidates}
    # A Director preview can be requested before Discovery has answered.  The
    # real path replaces this list with Discovery-approved IDs before calling.
    allowed_director_event_ids = {str(event.get("id")) for event in candidates}
    for event in events:
        if str(event.get("id")) in requested_ids and (
                not active_story or str(event.get("id")) in allowed_director_event_ids):
            by_id.setdefault(str(event.get("id")), event)
            event_frames.setdefault(str(event.get("id")), _ai_frame_candidates(job_dir, event))
    director_images, director_labels = [], {}
    for event_id in requested_ids:
        frames = event_frames.get(event_id) or []
        if not frames:
            continue
        frame = frames[1] if len(frames) > 1 else frames[0]
        if len(director_images) >= AI_DIRECTOR_MAX_IMAGES:
            break
        director_images.append((frame[0], frame[1]))
        director_labels[event_id] = [frame[2]]
    director_rows = [
        _compact_ai_event(by_id[event_id], scene_by_id, semantic_by_event,
                          image_labels=director_labels.get(event_id, []), include_shot_ids=True)
        for event_id in requested_ids if event_id in by_id
    ]
    if active_story:
        discovery_by_event = {str(row.get("event_id")): row for row in discovery_rows}
        for row in director_rows:
            story_candidate = discovery_by_event.get(str(row.get("event_id")), {}).get("semantic_story_candidate")
            if story_candidate:
                row["semantic_story_candidate"] = story_candidate
    vertical_contract = (" Select only source-backed intervals containing the currently speaking visible character "
                         "with confirmed fullscreen 9:16 reframing eligibility. Horizontal compositions, blurred "
                         "backgrounds, letterboxing and non-speaking reaction shots are prohibited."
                         if _is_active_speaker_vertical_story(options) else "")
    semantic_story_instruction = (
        "Create a coherent standalone story that the viewer can understand without watching the original film. "
        "Prefer one complete compelling conversation or a small number of causally connected scenes. "
        "Preserve question-answer relationships, speaker turns and complete thoughts. "
        "Never assemble unrelated dialogue merely to reach the requested duration.\n"
        if active_story or options.get("edit_mode") == "cinematic_story" else "")
    director_prompt = (
        "You are Final Director for a source-backed cinematic edit. Use only the selected event rows and "
        "their source-backed semantic anchors and active_speaker_intervals evidence. Decide the theme, hook, build-up, climax, resolution and ordered "
        "sequence. Preserve complete supplied dialogue lines; do not invent events, dialogue, shots or IDs. "
        "Keep the ordered source-backed blocks as the story spine; use the first ranked visual hook when safe, "
        "mark optional visual_role as hook, build, escalation, climax, payoff or resolution when useful, and "
        "reserve continuation slots for source-backed escalation without replacing climax or resolution. "
        "Return the compact Director transport object: the required creative fields plus sequence rows with only "
        "block_id, phase, optional visual_role, reason, transition_reason and required_dialogue_unit_ids. Do not return recommendations, "
        "scene_order, approved_shot_ids, dialogue_text or technical arrays; PeakCut restores those from the "
        "source-bound candidate index and validates them locally. For Character Edit modes, include the requested "
        "target_shot_ids and context_shot_ids only when you make that explicit identity split. "
        "Use only block_id and dialogue_unit_ids present in this request.\n" + vertical_contract + "\n" +
        semantic_story_instruction + "Edit mode and constraints:\n" + json.dumps(mode_context, ensure_ascii=False, separators=(",", ":")) +
        "\nSelected events:\n" + json.dumps(director_rows, ensure_ascii=False, separators=(",", ":")) +
        ("\nLocally verified conversation; preserve this whole ordered run if selecting it:\n" +
         json.dumps((active_payload or {}).get("verified_conversation") or {}, ensure_ascii=False, separators=(",", ":"))
         if active_story else "") +
        "\nDiscovery review is a preview placeholder; the live path replaces it with the validated Discovery response.")
    return {
        "candidates": candidates, "scene_by_id": scene_by_id, "semantic_blocks": blocks,
        "active_speaker_payload": active_payload,
        "active_speaker_payload_fingerprint": active_payload_fingerprint,
        "event_frames": event_frames, "discovery_rows": discovery_rows, "discovery_images": discovery_images,
        "discovery_prompt": discovery_prompt, "director_rows": director_rows,
        "director_images": director_images, "director_prompt": director_prompt,
        "director_event_ids": requested_ids, "mode_context": mode_context,
    }


def build_cinematic_ai_previews(job: dict, events: list[dict], options: dict,
                                music_analysis: dict | None = None, music: dict | None = None,
                                semantic_blocks: list[dict] | None = None) -> dict:
    """Return real no-call Discovery/Director payload previews for diagnostics."""
    payloads = _build_compact_ai_payloads(job, events, options, music_analysis, music,
                                          semantic_blocks=semantic_blocks)
    from . import brain, ai as ai_layer
    transport_prompt = payloads["director_prompt"]
    transport_schema_bytes = len(json.dumps(brain.CINEMATIC_DIRECTOR_TRANSPORT_SCHEMA,
                                             ensure_ascii=False, sort_keys=True).encode("utf-8"))
    transport_schema_sha256 = hashlib.sha256(json.dumps(
        brain.CINEMATIC_DIRECTOR_TRANSPORT_SCHEMA, ensure_ascii=False,
        sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return {
        "version": "peakcut-cinematic-ai-preview-2",
        "active_speaker_payload": payloads.get("active_speaker_payload"),
        "active_speaker_payload_fingerprint": payloads.get("active_speaker_payload_fingerprint"),
        "discovery": {"model": options.get("discovery_model") or DEFAULT_OPTIONS["discovery_model"],
                      "purpose": "Cinematic semantic montage", "prompt": payloads["discovery_prompt"],
                      "images": payloads["discovery_images"], "candidate_event_ids": [
                          row["event_id"] for row in payloads["discovery_rows"]]},
        "director": {"model": options.get("director_model") or DEFAULT_OPTIONS["director_model"],
                     "purpose": "Cinematic final semantic plan", "prompt": payloads["director_prompt"],
                     "images": payloads["director_images"], "candidate_event_ids": payloads["director_event_ids"],
                     "transport_mode": "json_schema", "transport_prompt_bytes": len(transport_prompt.encode("utf-8")),
                     "transport_schema_bytes": transport_schema_bytes,
                     "transport_schema_sha256": transport_schema_sha256},
    }


def _compact_cached_discovery_answer(notes: dict) -> dict:
    """Keep the source-bound Discovery signal, not the persisted report internals, in the Director prompt."""
    if not isinstance(notes, dict):
        return {}
    compact = {}
    for key in ("concept", "theme", "emotional_direction", "opening_hook", "build_up", "climax",
                "resolution", "caption_intent", "target_character", "target_subject_id"):
        value = notes.get(key)
        if isinstance(value, str) and value.strip():
            compact[key] = value[:300]
    for key in ("recommendations", "structure", "scene_order", "approved_shot_ids",
                "target_shot_ids", "context_shot_ids"):
        value = notes.get(key)
        if not isinstance(value, list):
            continue
        if key == "recommendations":
            rows = []
            for row in value[:AI_DISCOVERY_MAX_EVENTS]:
                if not isinstance(row, dict):
                    continue
                rows.append({field: row.get(field) for field in (
                    "event_id", "source_id", "score", "story_score", "visual_score", "reason", "rank")
                             if row.get(field) is not None})
            compact[key] = rows
        else:
            compact[key] = [item for item in value[:AI_DISCOVERY_MAX_EVENTS]
                            if isinstance(item, (str, int, float, bool))]
    return compact


def _cached_discovery_response_is_valid(job: dict, notes: dict | None, options: dict,
                                        events: list[dict]) -> bool:
    """Validate the persisted Discovery before a Director-only retry can reuse it."""
    if not isinstance(notes, dict) or str(notes.get("status") or "").lower() != "available":
        return False
    if str(notes.get("ai_cache_key") or "") != _ai_cache_key(options):
        return False
    attempts = notes.get("attempts")
    discovery_attempts = [row for row in attempts or []
                          if isinstance(row, dict) and str(row.get("stage") or "").lower() == "discovery"]
    if not discovery_attempts or str(discovery_attempts[-1].get("status") or "").lower() != "success":
        return False
    manifest = _json_read(_job_file(job, "ai-request-discovery.json"), {})
    if not isinstance(manifest, dict) or str(manifest.get("status") or "").upper() != "SUCCESS":
        return False
    if str(manifest.get("model") or "") != str(options.get("discovery_model") or ""):
        return False
    if manifest.get("paid_call_made") is not True or not manifest.get("response_hash"):
        return False
    provenance = _json_read(_job_file(job, "analysis-provenance.json"), {})
    source_sha = str((provenance or {}).get("source_sha256") or "") if isinstance(provenance, dict) else ""
    if source_sha and source_sha != str(job.get("source_sha256") or ""):
        return False
    allowed = notes.get("discovery_candidate_event_ids")
    validation = _event_recommendation_validation(
        notes, events, allowed_event_ids=allowed if isinstance(allowed, list) else None,
        allow_legacy_source_id=False, max_items=14, require_reason=False)
    return validation.get("status") == "PASS"


def _ai_scene_notes(job: dict, events: list[dict], options: dict, music_analysis: dict | None = None,
                    music: dict | None = None, dialogue: list[dict] | None = None, cancel=None) -> dict:
    primary_model = options.get("discovery_model") or options.get("ai_model") or "google/gemini-3.1-flash-lite"
    director_model = options.get("director_model") or os.getenv("PEAKCUT_CINEMATIC_FINAL_MODEL") or "google/gemini-3.1-pro-preview"
    job_dir = Path(job["dir"]).resolve()
    scene_data = _json_read(job_dir / "scene-analysis.json", {})
    scenes = scene_data.get("scenes") if isinstance(scene_data, dict) else []
    scenes = scenes if isinstance(scenes, list) else []
    semantic_blocks = options.get("_active_speaker_semantic_blocks") if (
        _is_active_speaker_vertical_story(options) and
        isinstance(options.get("_active_speaker_semantic_blocks"), list)) else None
    semantic_blocks = semantic_blocks or cinematic_stage6d.build_semantic_blocks(events, scenes, dialogue or [])
    target_character = str(options.get("target_character") or options.get("edit_focus_text") or "target character")[:160]
    if _is_narrative_character_edit(options):
        package = _json_read(job_dir / "director-input-package.json", {})
        if not isinstance(package, dict) or not package.get("candidates"):
            return {"status": "BLOCKED", "model": director_model, "calls": 0, "tokens": 0,
                    "estimated_cost_usd": None, "semantic": True,
                    "director_response_status": "INPUT_PACKAGE_REQUIRED",
                    "error": "Narrative Director request requires the current source-bound input package."}
        package_provenance = package.get("semantic_provenance")
        current_provenance = options.get("_stage6e_semantic_provenance")
        if not cinematic_stage6e.provenance_matches(package_provenance, current_provenance):
            return {"status": "BLOCKED", "model": director_model, "calls": 0, "tokens": 0,
                    "estimated_cost_usd": None, "semantic": True,
                    "director_response_status": "INPUT_PACKAGE_PROVENANCE_MISMATCH",
                    "error": "Narrative Director input package is not bound to the current semantic provenance."}
        audit = {}
        try:
            answer, model, spent = _narrative_director_request(job, options, package, audit=audit)
        except Exception as exc:  # noqa: BLE001 - provider/budget failure is fail-closed
            return {"status": "BLOCKED", "model": director_model, "calls": 1, "tokens": 0,
                    "estimated_cost_usd": None, "semantic": True,
                    "director_response_status": "REQUEST_FAILED", "error": str(exc)[:240],
                    "paid_ai_calls": 0, "new_paid_ai_calls": 0, "new_paid_ai_calls_usd": 0.0}
        answer = answer if isinstance(answer, dict) else {"sequence": answer}
        validation = _validate_narrative_director_response(answer, package, package_provenance, semantic_blocks)
        if validation.get("status") != "PASS":
            return {"status": "BLOCKED", "model": model, "calls": 1, "tokens": spent,
                    "estimated_cost_usd": None, "semantic": True,
                    "director_response_status": "INVALID_SOURCE_BOUND_RESPONSE",
                    "director_validation": validation, "semantic_provenance": package_provenance,
                    "semantic_blocks": semantic_blocks, "paid_ai_calls": 0,
                    "new_paid_ai_calls": 0, "new_paid_ai_calls_usd": 0.0}
        sequence = cinematic_stage6d.director_sequence(answer, semantic_blocks)
        if sequence.get("status") != "PASS":
            return {"status": "BLOCKED", "model": model, "calls": 1, "tokens": spent,
                    "estimated_cost_usd": None, "semantic": True,
                    "director_response_status": "INVALID_SEQUENCE", "director_validation": validation,
                    "director_sequence": sequence, "semantic_provenance": package_provenance,
                    "semantic_blocks": semantic_blocks, "paid_ai_calls": 0,
                    "new_paid_ai_calls": 0, "new_paid_ai_calls_usd": 0.0}
        return {**answer, "status": "available", "model": model, "calls": 1, "tokens": spent,
                "input_tokens": audit.get("input_tokens", 0), "output_tokens": audit.get("output_tokens", 0),
                "estimated_cost_usd": None, "semantic": True, "director_sequence": sequence,
                "semantic_blocks": semantic_blocks, "semantic_provenance": package_provenance,
                "director_validation": validation, "director_response_status": "LIVE_SOURCE_BOUND",
                "paid_ai_calls": 1, "new_paid_ai_calls": 1,
                "new_paid_ai_calls_usd": None}
    reference_shot_ids = ((options.get("_resolved_target_reference_shot_ids") or
                           _resolve_target_reference_shot_ids(scenes, options))
                          if _is_character_edit(options) else [])
    cached_reference = options.get("_cached_target_subject_reference") if _is_character_edit(options) else None
    user_reference = cached_reference if isinstance(cached_reference, dict) else (
        cinematic_stage6c.build_target_subject_reference(
            events, reference_shot_ids, "", target_character, confirmed_by="user", allow_global=True) if reference_shot_ids else None)
    global_report = None
    if user_reference:
        cached_global = options.get("_cached_global_discovery")
        if isinstance(cached_global, dict) and cached_global.get("status") in {"ready", "available"}:
            global_report = dict(cached_global)
        else:
            _update(job, stage="Global Character Discovery: indexing the full timeline", progress=0.37)
            global_report = global_character_discovery(events, scenes, user_reference,
                                                       float(job.get("source", {}).get("duration") or 0),
                                                       output_dir=job_dir, cancel=cancel)
    if not options.get("ai_scene_selector"):
        if _is_active_speaker_vertical_story(options):
            proof = ((options.get("_active_speaker_index") or {}).get("progressive_search") or {}).get("verified_conversation")
            if isinstance(proof, dict) and isinstance(proof.get("notes"), dict):
                return dict(proof["notes"])
        if _is_character_edit(options) and user_reference:
            return {"status": "available" if global_report.get("status") == "ready" else "fallback_local",
                    "model": "local-global-retrieval", "discovery_model": "local-global-retrieval",
                    "director_model": director_model, "calls": 0, "tokens": 0, "estimated_cost_usd": 0.0,
                    "cost_note": "No paid AI call was used; local retrieval only.", "attempts": [], "multimodal": False,
                    "discovery_candidate_event_ids": global_report.get("candidate_event_ids", []),
                    "director_candidate_event_ids": global_report.get("candidate_event_ids", [])[:12],
                    "candidate_event_ids": [str(x.get("id")) for x in events], "recommendations": [], "structure": [],
                    "scene_order": global_report.get("candidate_event_ids", [])[:12],
                    "semantic_blocks": semantic_blocks,
                    "approved_shot_ids": list(user_reference.get("source_shot_ids") or []),
                    "global_candidate_shot_ids": global_report.get("candidate_shot_ids", []),
                    "global_candidate_event_ids": global_report.get("confirmed_event_ids", []),
                    "global_discovery": global_report, "target_character_present": True, "target_subject_id": "",
                    "identity_track_evidence": global_report.get("status") == "ready", "target_subject_reference": user_reference,
                    "target_character": target_character, "concept": "Character Edit: global multi-view retrieval", "semantic": False,
                    "local_discovery": True}
        return {"status": "not_requested", "model": "", "discovery_model": primary_model, "director_model": director_model,
                "calls": 0, "estimated_cost_usd": None,
                "semantic": False}
    active_index = options.get("_active_speaker_index") or {}
    if (_is_active_speaker_vertical_story(options) and
            active_index.get("version") == cinematic_active_speaker.VERSION and
            not job.get("recovery_local_only")):
        proof = (active_index.get("progressive_search") or {}).get("verified_conversation")
        if not isinstance(proof, dict) or not proof.get("exact") or proof.get("plan_gate") != "PASS":
            return {"status": "blocked", "calls": 0, "tokens": 0, "semantic": True,
                    "failure_kind": "LOCAL_CONVERSATION_NOT_READY",
                    "error": "No exact-duration connected conversation has passed the production planner; no AI request was made."}
    candidate_duration, candidate_bounds, _speed = _story_ai_candidate_search_args(options, semantic_blocks)
    if options.get("product_profile") == STORY_PRODUCT_PROFILE and not _story_conversation_arc_candidates(
            events, semantic_blocks, candidate_duration, limit=1, **candidate_bounds):
        return {"status": "blocked", "calls": 0, "tokens": 0, "failure_kind": "NO_DIALOGUE_CONTEXT",
                "error": "No complete source-bound conversation was found; no AI request was made."}
    discovery_options = (_batch_discovery_scope_options(options)
                         if int(options.get("batch_total") or 1) > 1 else options)
    payloads = _build_compact_ai_payloads(job, events, discovery_options, music_analysis, music,
                                          semantic_blocks=semantic_blocks,
                                          candidate_limit=AI_DISCOVERY_MAX_EVENTS)
    candidates = payloads["candidates"]
    if not candidates:
        return {"status": "blocked", "model": primary_model, "calls": 0,
                "estimated_cost_usd": None, "semantic": False,
                "failure_kind": "LOCAL_INPUT_VALIDATION", "director_response_status": "INPUT_VALIDATION_FAILED",
                "error": "No grouped events for AI review."}
    if cancel and cancel():
        raise Cancelled()
    discovery_rows = payloads["discovery_rows"]
    discovery_images = payloads["discovery_images"]
    if not discovery_images:
        return {"status": "blocked", "model": primary_model, "calls": 0,
                "estimated_cost_usd": None, "semantic": False,
                "failure_kind": "LOCAL_INPUT_VALIDATION", "director_response_status": "INPUT_VALIDATION_FAILED",
                "error": "No representative image was available for the bounded AI request."}
    prompt = payloads["discovery_prompt"]
    director_preview_prompt = payloads["director_prompt"]
    from . import brain
    discovery_schema = brain.CINEMATIC_DISCOVERY_SCHEMA
    director_schema = brain.CINEMATIC_DIRECTOR_TRANSPORT_SCHEMA
    local_replay = bool(job.get("recovery_local_only"))
    shared_discovery = (None if local_replay else
                        _load_batch_discovery_shared(job, options, payloads, events))
    if shared_discovery:
        options["_shared_discovery_reused"] = True
    if not local_replay:
        preflight = _director_budget_plan(
            job, options,
            request_previews={"discovery": {"model": primary_model, "prompt": prompt, "images": discovery_images,
                                            "output_token_limit": options.get("ai_discovery_output_token_limit"),
                                            "max_input_tokens": AI_DISCOVERY_MAX_TEXT_TOKENS},
                              "director": {"model": director_model, "prompt": director_preview_prompt,
                                           "images": payloads["director_images"],
                                           "output_token_limit": options.get("ai_director_output_token_limit"),
                                           "max_input_tokens": AI_DIRECTOR_MAX_TEXT_TOKENS,
                                           "structured_mode": "json_schema", "schema": director_schema}})
        job["_director_budget_preflight"] = preflight
        allowed, reason, remaining = _director_budget_preflight(job, options, preflight)
        if not allowed:
            return {"status": "blocked", "model": primary_model, "director_model": director_model,
                    "calls": 0, "tokens": 0, "estimated_cost_usd": preflight.get("max_expected_cost_usd"),
                    "failure_kind": "BUDGET_PREFLIGHT", "director_response_status": "BUDGET_PREFLIGHT_FAILED",
                    "budget_preflight": {**preflight, "remaining_usd": remaining}, "error": reason}
    try:
        audit = {}
        discovery_generation_status = _generation_status(audit.get("finish_reason"))
        attempts = [{"stage": "discovery", "requested_model": primary_model, "input_event_ids": [x["event_id"] for x in discovery_rows],
                     "image_count": len(discovery_images), "status": "started"}]
        if shared_discovery:
            answer = shared_discovery.get("response")
            model, spent = str(shared_discovery.get("model") or primary_model), 0
            discovery_generation_status = str(shared_discovery.get("generation_status") or "COMPLETE")
            audit.update(replayed=True, input_tokens=0, output_tokens=0, tokens=0,
                         provider_cost_usd=0.0, shared_batch_discovery=True)
            attempts[-1].update(status="reused", used_model=model, input_tokens=0, output_tokens=0,
                                reused_from="batch-shared-discovery")
        elif not local_replay and (options.get("semantic_director_only") or options.get("_director_retry_only")):
            # Reuse the existing Discovery/index result; this run may spend
            # its bounded AI allowance only on the new semantic Director.
            cached_notes = options.get("_cached_discovery_notes")
            if not _cached_discovery_response_is_valid(job, cached_notes, options, events):
                return {"status": "blocked", "model": primary_model, "director_model": director_model,
                        "calls": 0, "tokens": 0, "estimated_cost_usd": None, "semantic": True,
                        "failure_kind": "DISCOVERY_PROVENANCE", "director_response_status": "DISCOVERY_REUSE_BLOCKED",
                        "error": "Saved Discovery is not valid for this source, analysis, or request options."}
            answer = _compact_cached_discovery_answer(cached_notes)
            model, spent = str(cached_notes.get("discovery_model") or primary_model), 0
            attempts[-1].update(status="reused", used_model=model, input_tokens=0, output_tokens=0)
        else:
            try:
                answer, model, spent = _ask_ai_with_budget(job, options, prompt, schema=discovery_schema,
                                                    purpose="Cinematic semantic montage", timeout=45, cheap=True,
                                                    images=discovery_images, audit=audit, model=primary_model,
                                                    output_token_limit=int(options.get("ai_discovery_output_token_limit") or 1024),
                                                    max_input_tokens=AI_DISCOVERY_MAX_TEXT_TOKENS)
                discovery_generation_status = _generation_status(audit.get("finish_reason"))
                attempts[-1].update(
                    status=("truncated" if discovery_generation_status == "TRUNCATED"
                            else "reused" if local_replay else "success"),
                    used_model=model, input_tokens=audit.get("input_tokens", 0),
                    output_tokens=audit.get("output_tokens", 0),
                    generation_status=discovery_generation_status,
                    finish_reason=audit.get("finish_reason"),
                )
            except Exception as exc:
                attempts[-1].update(status="failed", error=str(exc)[:240])
                raise
        if isinstance(answer, list):
            answer = {"concept": "", "recommendations": answer, "structure": []}
        discovery_validation = _event_recommendation_validation(
            {"status": "available", "recommendations": (answer or {}).get("recommendations")
             if isinstance(answer, dict) else []}, events,
            allowed_event_ids=[row["event_id"] for row in discovery_rows], max_items=14,
            allow_legacy_source_id=False, require_reason=False)
        recs = discovery_validation["recommendations"]
        provider_usage = {key: audit.get(key) for key in (
            "input_tokens", "output_tokens", "tokens", "provider_cost_usd", "provider_request_id",
            "provider_name", "finish_reason", "reasoning_tokens", "structured_output_mode",
            "raw_response_sha256") if audit.get(key) is not None}
        if discovery_generation_status == "TRUNCATED" or discovery_validation["status"] != "PASS":
                raw_recommendations = (answer or {}).get("recommendations") if isinstance(answer, dict) else None
                truncated = discovery_generation_status == "TRUNCATED"
                local_identity_status = bool(
                    _is_character_edit(options)
                    and _local_character_identity_proof(options, {
                        "target_subject_reference": user_reference,
                        "global_discovery": global_report,
                        "identity_track_evidence": bool(
                            isinstance(global_report, dict)
                            and str(global_report.get("status") or "").lower() in {"ready", "available"}),
                    })
                )
                return {"status": "blocked", "model": model, "calls": len(attempts), "tokens": spent,
                        "attempts": attempts, "discovery_candidate_event_ids": [x["event_id"] for x in discovery_rows],
                        "estimated_cost_usd": None, "semantic": False,
                        "failure_kind": "RESPONSE_TRUNCATED" if truncated else "RESPONSE_VALIDATION",
                        "director_response_status": "RESPONSE_TRUNCATED" if truncated else "RESPONSE_VALIDATION_FAILED",
                        "discovery_generation_status": discovery_generation_status,
                        "provider": str(options.get("ai_provider") or "openrouter"),
                        "provider_usage": provider_usage,
                        "target_subject_reference": user_reference,
                        "global_discovery": global_report,
                        "global_candidate_shot_ids": ((global_report or {}).get("candidate_shot_ids", [])
                                                       if isinstance(global_report, dict) else []),
                        "global_candidate_event_ids": ((global_report or {}).get("confirmed_event_ids", [])
                                                        if isinstance(global_report, dict) else []),
                        "target_character": target_character,
                        "identity_track_evidence": local_identity_status,
                        "identity_evidence_source": "local_global_discovery" if local_identity_status else "not_proven",
                        "source_bound_partial_recommendations": discovery_validation.get("partial_recommendations", []),
                        "partial_recommendation_policy": "NOT_APPLIED_TO_LOCAL_PLAN",
                        "response_summary": {"top_level_keys": sorted((answer or {}).keys()) if isinstance(answer, dict) else [],
                                             "recommendation_count": len(raw_recommendations) if isinstance(raw_recommendations, list) else 0,
                                             "valid_recommendation_count": discovery_validation["valid_recommendation_count"],
                                             "validation_errors": discovery_validation["errors"]},
                        "error": ("The AI Discovery response was truncated by the provider (finish_reason=length); "
                                  "no Director plan or partial score set was accepted." if truncated else
                                  "The AI response did not contain valid event IDs and scores.")}
        if not shared_discovery:
            _write_batch_discovery_shared(job, options, payloads, answer, model, audit,
                                          discovery_generation_status)
        prices = getattr(brain, "VIEWER_TOKEN_PRICES", {})
        discovery_used_model = model
        def cost(audit_data, model_name):
            rate = prices.get(model_name)
            return (audit_data.get("input_tokens", 0) * rate[0] + audit_data.get("output_tokens", 0) * rate[1]) if rate else 0.0
        estimated = cost(audit, model)
        concept = str((answer or {}).get("concept") or "").strip()[:300] if isinstance(answer, dict) else ""
        raw_discovery_shots = (answer or {}).get("approved_shot_ids", []) if isinstance(answer, dict) else []
        known_shots = {str(shot_id) for event in events for shot_id in (event.get("shot_ids") or [])}
        discovery_approved = ([str(value) for value in raw_discovery_shots if str(value) in known_shots]
                              if _is_character_edit(options) else [])
        reference_shot_ids = list(dict.fromkeys(reference_shot_ids + discovery_approved))
        target_reference = user_reference
        if _is_character_edit(options) and reference_shot_ids:
            target_reference = cinematic_stage6c.build_target_subject_reference(
                events, reference_shot_ids, (answer or {}).get("target_subject_id", "") if isinstance(answer, dict) else "",
                (answer or {}).get("target_character", target_character) if isinstance(answer, dict) else target_character,
                confirmed_by="user+director" if user_reference else "director", allow_global=True)
        if _is_character_edit(options) and target_reference and not (options.get("semantic_director_only") and isinstance(options.get("_cached_global_discovery"), dict)
                                     and options.get("_cached_global_discovery", {}).get("status") in {"ready", "available"}):
            _update(job, stage="Global Character Discovery: matching all indexed events", progress=0.41)
            global_report = global_character_discovery(events, scenes, target_reference,
                                                       float(job.get("source", {}).get("duration") or 0),
                                                       output_dir=job_dir, cancel=cancel)
        elif options.get("semantic_director_only") and isinstance(options.get("_cached_global_discovery"), dict):
            global_report = dict(options["_cached_global_discovery"])
        final_model = str(director_model or "").strip()
        director_used_model = ""
        final_error = ""
        director_response_status = "NOT_REQUESTED"
        final_validation = None
        final_source_validation = None
        director_provider_status = "NOT_REQUESTED"
        director_generation_status = "NOT_RUN"
        director_provider_usage = {}
        # Discovery and Director reservations are made independently by the
        # persistent ledger. This guard only bounds the second request; it
        # must never turn an unavailable estimate into a free call.
        ranked_recommendations = [event_id for event_id, _ in sorted(recs.items(), key=lambda item: (-float(item[1].get("score") or 0), item[1].get("rank", 0)))]
        retrieved_events = list((global_report or {}).get("confirmed_event_ids") or [])
        local_story_ids = []
        if options.get("edit_mode") == "cinematic_story" and not _is_active_speaker_vertical_story(options):
            if options.get("product_profile") == STORY_PRODUCT_PROFILE:
                candidate_duration, candidate_bounds, _speed = _story_ai_candidate_search_args(options, semantic_blocks)
                arcs = _story_conversation_arc_candidates(
                    events, semantic_blocks, candidate_duration, limit=None,
                    excluded_intervals=options.get("batch_excluded_source_intervals") or [], **candidate_bounds)
                if _is_adaptive_story(options):
                    arcs = _select_diverse_story_arcs(story_ranking.rank_arcs(arcs, recs), limit=15)
                    ordinal = story_ranking.batch_ordinal(options)
                else:
                    arcs = _select_diverse_story_arcs(arcs, limit=15)
                    arcs.sort(key=lambda item: -sum(float(recs.get(value, {}).get("score", 0))
                                                   for value in item[1].get("event_ids") or []) /
                              max(1, len(item[1].get("event_ids") or [])))
                    ordinal = max(0, int(options.get("batch_index") or 0))
                local_arc = arcs[ordinal][0] if ordinal < len(arcs) else []
            else:
                local_arc, _local_report = _story_conversation_arc(events, semantic_blocks,
                                                                   float(options.get("duration") or 30), options)
            local_story_ids = list(dict.fromkeys(str(row.get("id")) for row in local_arc
                                                 if row.get("id")))
        director_limit = 8 if (_is_character_edit(options) or _is_active_speaker_vertical_story(options)) else 4
        candidate_priority = (retrieved_events + ranked_recommendations
                              if _is_character_edit(options) and retrieved_events
                              else ranked_recommendations + retrieved_events)
        if local_story_ids:
            # The local conversation is the bounded, source-checked Director
            # candidate. Discovery may score it, but cannot replace parts of
            # the connected run with unrelated events from the film.
            director_ids = local_story_ids
        else:
            director_ids = list(dict.fromkeys(candidate_priority + [str(x["event_id"]) for x in discovery_rows]))[:director_limit]
            if not director_ids:
                director_ids = [str(x["event_id"]) for x in discovery_rows[:4]]
        director_payloads = _build_compact_ai_payloads(
            job, events, options, music_analysis, music, semantic_blocks=semantic_blocks,
            candidate_limit=AI_DISCOVERY_MAX_EVENTS, selected_event_ids=director_ids)
        director_rows = director_payloads["director_rows"]
        director_images = director_payloads["director_images"]
        payloads["director_rows"] = director_rows
        payloads["director_images"] = director_images
        payloads["director_prompt"] = director_payloads["director_prompt"]
        payloads["scene_by_id"] = director_payloads["scene_by_id"]
        configured_budget = options.get("ai_budget_usd")
        budget_guard = {"budget_usd": round(float(configured_budget), 8) if configured_budget is not None else None,
                        "estimated_before_director_usd": round(estimated, 8),
                        "director_call_allowed": bool(final_model and director_rows and
                                                       len(director_images) <= AI_DIRECTOR_MAX_IMAGES),
                        "image_billing_available": bool(director_images and
                                                         ai_budget.model_pricing(final_model or ""))}
        if budget_guard["director_call_allowed"]:
            if cancel and cancel():
                raise Cancelled()
            final_audit = {}
            attempts.append({"stage": "director", "requested_model": final_model, "input_event_ids": director_ids,
                             "image_count": len(director_images), "status": "started"})
            try:
                final_prompt = payloads["director_prompt"] + \
                               "\nValidated Discovery review (use only as candidate scores, not as the final order):\n" + \
                               json.dumps(answer, ensure_ascii=False, separators=(",", ":"))
                if not local_replay and options.get("_director_retry_only"):
                    retry_preflight = _director_budget_plan(
                        job, options,
                        request_previews={"director": {
                            "model": final_model, "prompt": final_prompt, "images": director_images,
                            "output_token_limit": options.get("ai_director_output_token_limit"),
                            "max_input_tokens": AI_DIRECTOR_MAX_TEXT_TOKENS}})
                    job["_director_budget_preflight"] = retry_preflight
                    retry_allowed, retry_reason, retry_remaining = _director_budget_preflight(
                        job, options, retry_preflight)
                    budget_guard["director_preflight"] = {
                        "status": retry_preflight.get("status"),
                        "max_expected_cost_usd": retry_preflight.get("max_expected_cost_usd"),
                        "remaining_usd": retry_remaining,
                        "prompt_bytes": len(final_prompt.encode("utf-8")),
                        "image_count": len(director_images),
                    }
                    if not retry_allowed:
                        raise ai_budget.BudgetBlocked(retry_reason)
                final_answer, final_used, final_spent = _ask_ai_with_budget(
                    job, options, final_prompt, schema=director_schema, purpose="Cinematic final semantic plan",
                    timeout=120, cheap=False, images=director_images, audit=final_audit, model=final_model,
                    output_token_limit=int(options.get("ai_director_output_token_limit") or 2048),
                    max_input_tokens=AI_DIRECTOR_MAX_TEXT_TOKENS, structured_mode="json_schema",
                    # The prior production request spent 1,962 of 2,034
                    # output tokens on reasoning.  Director only needs a
                    # compact source-bound ordering; cap hidden reasoning and
                    # exclude it from the visible answer.
                    reasoning={"effort": "low", "exclude": True})
                attempts[-1].update(status="reused" if local_replay else "success", used_model=final_used,
                                    input_tokens=final_audit.get("input_tokens", 0),
                                    output_tokens=final_audit.get("output_tokens", 0))
                director_used_model = final_used
                director_provider_status = "COMPLETED"
                director_provider_usage = {key: final_audit.get(key) for key in (
                    "input_tokens", "output_tokens", "tokens", "provider_cost_usd",
                    "provider_request_id", "provider_name", "finish_reason", "reasoning_tokens",
                    "structured_output_mode", "raw_response_sha256")
                    if final_audit.get(key) is not None}
                finish_reason = str(final_audit.get("finish_reason") or "").lower()
                director_generation_status = "TRUNCATED" if finish_reason in {"length", "max_tokens", "incomplete"} else "COMPLETE"
                if director_generation_status == "TRUNCATED":
                    attempts[-1].update(status="truncated", provider_request_status="COMPLETED",
                                        generation_status="TRUNCATED", finish_reason=finish_reason)
                final_answer, transport_validation = _normalize_director_transport_response(
                    final_answer, director_rows, semantic_blocks, recs, options)
                final_validation = _event_recommendation_validation(
                    {"status": "available", "recommendations": final_answer.get("recommendations")}, events,
                    # Scores are restored from validated Discovery, not emitted
                    # by the Final Director. Its sequence uses Director scope.
                    # Discovery's production contract deliberately returns only
                    # event_id + score, so do not invent or require rationale
                    # for those restored score rows; Director rationale is
                    # validated on the source-bound sequence above.
                    allowed_event_ids=[row["event_id"] for row in discovery_rows],
                    allow_legacy_source_id=False, require_reason=False)
                final_recs = final_validation["recommendations"]
                final_sequence = cinematic_stage6d.director_sequence(final_answer, semantic_blocks)
                final_source_validation = transport_validation
                if director_generation_status == "TRUNCATED":
                    final_source_validation = {**(final_source_validation or {}),
                                               "status": "FAIL",
                                               "errors": list(dict.fromkeys(
                                                   list((final_source_validation or {}).get("errors") or []) +
                                                   ["provider_generation_truncated"]))}
                    director_response_status = "RESPONSE_TRUNCATED"
                    final_error = "Final semantic model output was truncated by the provider (finish_reason=length); no usable Director plan was accepted."
                if (final_validation["status"] == "PASS" and final_sequence.get("status") == "PASS" and
                        final_source_validation.get("status") == "PASS" and
                        director_generation_status == "COMPLETE"):
                    director_response_status = "REUSED_SOURCE_BOUND" if local_replay else "LIVE_SOURCE_BOUND"
                    answer, recs, model, spent, concept = final_answer, final_recs, final_used, spent + final_spent, str(final_answer.get("concept") or concept)[:300]
                    estimated += cost(final_audit, final_used)
                else:
                    director_response_status = "RESPONSE_VALIDATION_FAILED"
                    final_error = "Final semantic model returned an invalid source-bound response: " + \
                        "; ".join(final_source_validation.get("errors") or final_validation.get("errors") or
                                  final_sequence.get("errors") or ["validation_failed"])
                    payloads["final_validation"] = {"recommendation": final_validation,
                                                     "sequence": final_sequence,
                                                     "source_bound": final_source_validation}
            except Exception as e:  # noqa: BLE001 - primary review remains usable
                director_response_status = "REQUEST_FAILED"
                director_provider_status = "FAILED"
                director_generation_status = "NOT_AVAILABLE"
                attempts[-1].update(status="failed", error=str(e)[:240])
                final_error = f"Final semantic model unavailable: {str(e)[:180]}"
        budget_guard["estimated_total_usd"] = round(estimated, 8)
        allowed_director_shots = {str(shot_id) for row in director_rows
                                  for shot_id in (row.get("source_shot_ids") or [])}
        raw_approved_shots = (answer or {}).get("approved_shot_ids", []) if isinstance(answer, dict) else []
        approved_shots = [str(x) for x in raw_approved_shots if str(x) in allowed_director_shots]
        raw_target_shots = (answer or {}).get("target_shot_ids", []) if isinstance(answer, dict) else []
        raw_context_shots = (answer or {}).get("context_shot_ids", []) if isinstance(answer, dict) else []
        target_shots = [str(x) for x in raw_target_shots if str(x) in allowed_director_shots]
        if _is_narrative_character_edit(options) and not target_shots:
            target_shots = list(approved_shots)
        context_shots = [str(x) for x in raw_context_shots if str(x) in allowed_director_shots and str(x) not in set(target_shots)]
        all_reference_shots = (list(dict.fromkeys(reference_shot_ids + (target_shots if _is_narrative_character_edit(options) else approved_shots)))
                               if _is_character_edit(options) else [])
        if _is_character_edit(options) and all_reference_shots and not (options.get("semantic_director_only") and isinstance(options.get("_cached_global_discovery"), dict)
                                       and options.get("_cached_global_discovery", {}).get("status") in {"ready", "available"}):
            target_reference = cinematic_stage6c.build_target_subject_reference(
                events, all_reference_shots, (answer or {}).get("target_subject_id") if isinstance(answer, dict) else "",
                (answer or {}).get("target_character", target_character) if isinstance(answer, dict) else target_character,
                confirmed_by="user+director" if user_reference else "director", allow_global=True)
            if target_reference:
                global_report = global_character_discovery(events, scenes, target_reference,
                                                           float(job.get("source", {}).get("duration") or 0),
                                                           output_dir=job_dir, cancel=cancel)
        full_scene_by_id = payloads.get("scene_by_id") or {}
        approved_rows = [full_scene_by_id[shot_id] for shot_id in approved_shots
                         if shot_id in full_scene_by_id]
        identity_track_evidence = bool(target_reference and approved_rows and
                                       all(shot.get("subject_track_ids") or shot.get("subject_detections") for shot in approved_rows))
        sequence = cinematic_stage6d.director_sequence(answer if isinstance(answer, dict) else {}, semantic_blocks)
        result = {"status": "available", "model": director_used_model or discovery_used_model,
                  "discovery_model": discovery_used_model, "director_model": director_used_model or final_model,
                  "calls": 0 if local_replay else len(attempts), "tokens": spent,
                  "local_replay": local_replay,
                  "input_tokens": audit.get("input_tokens", 0) + (final_audit.get("input_tokens", 0) if 'final_audit' in locals() else 0),
                  "output_tokens": audit.get("output_tokens", 0) + (final_audit.get("output_tokens", 0) if 'final_audit' in locals() else 0),
                  "estimated_cost_usd": round(estimated, 8),
                  "cost_note": "Provider usage is authoritative when persisted; local token pricing is preflight only.",
                  "budget_guard": budget_guard,
                  "attempts": attempts, "multimodal": bool(discovery_images),
                  "discovery_candidate_event_ids": [x["event_id"] for x in discovery_rows],
                  "director_candidate_event_ids": director_ids,
                  "candidate_event_ids": [x["id"] for x in candidates], "recommendations": (answer or {}).get("recommendations", []),
                  "structure": (answer or {}).get("structure", []), "scene_order": (answer or {}).get("scene_order", []),
                  "semantic_blocks": semantic_blocks, "director_sequence": sequence,
                  "approved_shot_ids": approved_shots,
                  "target_shot_ids": target_shots,
                  "context_shot_ids": context_shots,
                  "global_candidate_shot_ids": (global_report or {}).get("candidate_shot_ids", []),
                  "global_candidate_event_ids": (global_report or {}).get("confirmed_event_ids", []),
                  "global_discovery": global_report,
                  "director_response_status": director_response_status,
                  "director_provider_status": director_provider_status,
                  "director_generation_status": director_generation_status,
                  "director_provider_usage": director_provider_usage,
                  "usable_edit_plan_status": "PASS" if director_response_status in {"LIVE_SOURCE_BOUND", "REUSED_SOURCE_BOUND"} else "FAIL",
                  "director_validation": _director_plan_validation(final_validation, final_sequence,
                                                                    final_source_validation, final_error),
                  "director_recommendation_validation": final_validation,
                  "director_transport_validation": final_source_validation,
                  "director_transport_mode": "json_schema",
                  "director_transport_schema": {
                      "name": "CINEMATIC_DIRECTOR_TRANSPORT_SCHEMA",
                      "bytes": len(json.dumps(director_schema, ensure_ascii=False, sort_keys=True).encode("utf-8")),
                      "sha256": hashlib.sha256(json.dumps(director_schema, ensure_ascii=False,
                                                          sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
                  },
                   "target_character_present": (answer or {}).get("target_character_present") is True,
                   "target_subject_id": str((answer or {}).get("target_subject_id") or "")[:80],
                   "identity_track_evidence": bool(identity_track_evidence),
                  "target_subject_reference": target_reference,
                  "target_character": str((answer or {}).get("target_character") or "")[:160],
                  "theme": str((answer or {}).get("theme") or "")[:240],
                  "emotional_direction": str((answer or {}).get("emotional_direction") or "")[:240],
                  "opening_hook": str((answer or {}).get("hook") or (answer or {}).get("opening_hook") or "")[:240],
                  "build_up": str((answer or {}).get("build_up") or "")[:240],
                  "climax": str((answer or {}).get("climax") or "")[:240],
                  "resolution": str((answer or {}).get("outro") or (answer or {}).get("resolution") or "")[:240],
                  "caption_intent": str((answer or {}).get("caption_intent") or "")[:240],
                  "music_context": payloads.get("mode_context") or {}, "concept": concept, "semantic": True,
                  "active_speaker_payload_fingerprint": payloads.get("active_speaker_payload_fingerprint")}
        if final_error:
            result["final_model_note"] = final_error
        return result
    except Cancelled:
        raise

    except Exception as e:  # noqa: BLE001
        return {"status": "blocked", "model": primary_model, "calls": 0 if local_replay else 1, "attempts": [{"stage": "discovery", "requested_model": primary_model,
                                                                                              "status": "failed", "error": str(e)[:240]}],
                "failure_kind": "PROVIDER_REQUEST_FAILED" if getattr(e, "status_code", None) else "AI_PIPELINE_ERROR",
                "director_response_status": "REQUEST_FAILED", "http_status": getattr(e, "status_code", None),
                "error": str(e)[:240], "estimated_cost_usd": None, "semantic": False}


def _final_director_response_is_valid(ai_notes: dict | None, allow_cached=False) -> bool:
    """Return true only when the requested Final Director actually answered."""
    if not isinstance(ai_notes, dict) or str(ai_notes.get("status") or "").lower() != "available":
        return False
    if ai_notes.get("final_model_note"):
        return False
    response_status = str(ai_notes.get("director_response_status") or "").upper()
    if response_status not in {"LIVE_SOURCE_BOUND", "REUSED_SOURCE_BOUND"}:
        return False
    if str(ai_notes.get("director_generation_status") or "").upper() in {"TRUNCATED", "NOT_AVAILABLE", "NOT_RUN"}:
        return False
    provider_usage = ai_notes.get("director_provider_usage")
    if isinstance(provider_usage, dict) and str(provider_usage.get("finish_reason") or "").lower() in {
            "length", "max_tokens", "incomplete"}:
        return False
    if str(ai_notes.get("plan_source") or "").upper() == "LOCAL_PLAN":
        return False
    if ai_notes.get("local_replay") and response_status == "REUSED_SOURCE_BOUND":
        return all(isinstance(ai_notes.get(key), dict) and ai_notes[key].get("status") == "PASS"
                   for key in ("director_validation", "director_transport_validation", "director_sequence"))
    if allow_cached and response_status in {"LIVE_SOURCE_BOUND", "REUSED_SOURCE_BOUND"}:
        validation = ai_notes.get("director_validation")
        sequence = ai_notes.get("director_sequence")
        return ((not isinstance(validation, dict) or validation.get("status") in {None, "PASS"}) and
                (not isinstance(sequence, dict) or sequence.get("status") in {None, "PASS"}))
    attempts = ai_notes.get("attempts")
    if not isinstance(attempts, list):
        return False
    director_attempts = [row for row in attempts
                         if isinstance(row, dict) and str(row.get("stage") or "").lower() == "director"]
    return bool(director_attempts and
                str(director_attempts[-1].get("status") or "").lower() == "success" and
                str(ai_notes.get("director_model") or "").strip())


def _director_plan_validation(recommendation: dict | None, sequence: dict | None,
                              transport: dict | None, final_error: str = "") -> dict:
    """Combine final Director checks into one truthful usable-plan status."""
    errors = []
    statuses = []
    for row in (recommendation, sequence, transport):
        if not isinstance(row, dict):
            continue
        statuses.append(str(row.get("status") or ""))
        errors.extend(str(value) for value in (row.get("errors") or []) if value)
    if final_error:
        errors.append(str(final_error)[:300])
    status = "PASS" if statuses and all(value == "PASS" for value in statuses) and not final_error else "FAIL"
    return {"status": status, "errors": list(dict.fromkeys(errors)),
            "checks": {"recommendation": recommendation or {}, "sequence": sequence or {},
                       "transport": transport or {}, "usable_edit_plan": status == "PASS"}}


def _snapshot_music(root: Path, music: dict) -> dict:
    """Keep the exact selected bytes beside the plan so repeat render is deterministic."""
    source = Path(str(music.get("path") or "")).resolve()
    verify_music_decode(source)
    destination = root / f"music-source{source.suffix.lower()}"
    shutil.copy2(source, destination)
    out = {k: v for k, v in music.items() if k not in ("path", "analysis")}
    out["path"] = str(destination)
    out["sha256"] = _sha256(destination)
    out["duration"] = round(float((music.get("analysis") or {}).get("duration") or music.get("duration") or 0), 3)
    return out


def _effective_options(options: dict, music: dict | None) -> dict:
    out = normalize_options(options)
    if music:
        out["music_track_id"] = str(music.get("track_id") or "")
        out["music_upload_id"] = ""
        out["music_source"] = "upload" if music.get("track_id") == "upload" else "library"
        out["music_title"] = str(music.get("title") or "Selected music")[:200]
    elif out["music_source"] == "original_audio":
        out["music_title"] = "Original Audio"
    return out


def character_coverage_report(plan: dict, crop_rows: list[dict] | None) -> dict:
    """Measure decoded target and vertical composition time for Character Edit."""
    segments = plan.get("segments") or []
    rows = crop_rows if isinstance(crop_rows, list) else []
    total = sum(max(0.0, float(row.get("timeline_out") or 0) - float(row.get("timeline_in") or 0))
                 for row in segments)
    target_seconds = 0.0
    context_seconds = 0.0
    unknown_seconds = 0.0
    remaining_seconds = 0.0
    mode_seconds = {}
    fallback_rows = 0
    adaptive_seconds = 0.0
    adaptive_verified_seconds = 0.0
    adaptive_area_equivalent_seconds = 0.0
    for segment, crop in zip(segments, rows):
        length = max(0.0, float(segment.get("timeline_out") or 0) - float(segment.get("timeline_in") or 0))
        mode = str(crop.get("mode") or "unknown")
        mode_seconds[mode] = round(mode_seconds.get(mode, 0.0) + length, 3)
        anchor_class = str(crop.get("anchor_class") or "")
        if anchor_class == "context_face":
            context_seconds += length
        elif anchor_class == "unknown":
            unknown_seconds += length
        else:
            target_coverage = max(0.0, min(1.0, float(crop.get("target_time_coverage") or 0)))
            target_seconds += length * target_coverage
            remaining_seconds += length * (1.0 - target_coverage)
        if mode not in {"crop_dynamic", "crop_static"}:
            fallback_rows += 1
        if mode == "adaptive_foreground":
            adaptive_seconds += length
            pixel_verified = (crop.get("foreground_pixel_verification") or {}).get("status") == "PASS"
            visible_area = float((crop.get("foreground_geometry") or {}).get("visible_area_fraction") or 0)
            if pixel_verified:
                adaptive_verified_seconds += length
                adaptive_area_equivalent_seconds += length * max(0.0, min(1.0, visible_area))
    # A missing crop row is not silently treated as target identity.  It is an
    # explicitly classified unproven remainder of the actual timeline.
    measured_seconds = target_seconds + context_seconds + unknown_seconds + remaining_seconds
    if measured_seconds < total:
        remaining_seconds += total - measured_seconds
    # Adaptive foreground and letterbox are never equivalent to a strict,
    # sharp 9:16 crop.  The latter must be the only credited composition in a
    # Character Edit, even if a foreground-pixel diagnostic passes.
    base_vertical_seconds = sum(seconds for mode, seconds in mode_seconds.items() if mode in STRICT_VERTICAL_MODES)
    vertical_seconds = base_vertical_seconds
    denominator = max(total, 0.001)
    foreground_status = ("NOT_APPLICABLE" if not adaptive_seconds else
                         "PASS" if adaptive_verified_seconds >= adaptive_seconds else "BLOCKED")
    accounting_sum = target_seconds + context_seconds + unknown_seconds + remaining_seconds
    proposed_target_share = target_seconds / denominator
    proposed_context_share = context_seconds / denominator
    return {"version": "cinematic-character-coverage-6c4", "accounting_version": "cinematic-character-accounting-6f2",
            "total_edit_seconds": round(total, 3),
            "target_presence_seconds": round(target_seconds, 3),
            "target_presence_share": round(target_seconds / denominator, 4), "target_presence_target": 0.80,
            "target_presence_status": "PASS" if target_seconds / denominator >= 0.80 else "BLOCKED",
            "narrative_proposed_target_target": NARRATIVE_PROPOSED_TARGET_SHARE,
            "narrative_proposed_target_status": "PASS" if proposed_target_share >= NARRATIVE_PROPOSED_TARGET_SHARE else "BLOCKED",
            "context_frame_seconds": round(context_seconds, 3),
            "context_frame_share": round(context_seconds / denominator, 4),
            "narrative_proposed_context_max": NARRATIVE_PROPOSED_CONTEXT_SHARE,
            "narrative_proposed_context_status": "PASS" if proposed_context_share <= NARRATIVE_PROPOSED_CONTEXT_SHARE + 1e-6 else "BLOCKED",
            "context_frames_identity_credit": 0.0,
            "unknown_frame_seconds": round(unknown_seconds, 3),
            "unknown_frame_share": round(unknown_seconds / denominator, 4),
            "unknown_frames_identity_credit": 0.0,
            "remaining_frame_seconds": round(remaining_seconds, 3),
            "remaining_frame_share": round(remaining_seconds / denominator, 4),
            "remaining_frame_classification": "unproven_or_unclassified_time",
            "accounting_sum_seconds": round(accounting_sum, 3),
            "accounting_sum_share": round(accounting_sum / denominator, 4),
            "accounting_status": "PASS" if abs(accounting_sum - total) <= DURATION_TOLERANCE else "BLOCKED",
            "vertical_composition_seconds": round(vertical_seconds, 3),
            "vertical_composition_share": round(vertical_seconds / denominator, 4),
            "vertical_composition_target": 1.0,
            "vertical_composition_status": "PASS" if vertical_seconds / denominator >= 1.0 - 1e-6 else "BLOCKED",
            "adaptive_foreground_seconds": round(adaptive_seconds, 3),
            "adaptive_foreground_verified_seconds": round(adaptive_verified_seconds, 3),
            "adaptive_foreground_full_frame_seconds": 0.0,
            "vertical_composition_equivalent_seconds": round(base_vertical_seconds + adaptive_area_equivalent_seconds, 3),
            "vertical_composition_equivalent_share": round((base_vertical_seconds + adaptive_area_equivalent_seconds) / denominator, 4),
            "adaptive_foreground_visibility_status": foreground_status,
            "composition_modes_seconds": mode_seconds, "sampled_shot_count": len(rows),
            "fallback_rows": fallback_rows,
            "measurement": "decoded crop diagnostics and final-MP4 foreground pixels tied to multi-view reference; adaptive foreground is not full vertical composition and this is not a human identity judgement"}


def _crop_trajectory_valid(rows: list[dict] | None) -> bool:
    """Validate only geometry that the renderer actually uses as a crop.

    ``letterbox_safe`` preserves the complete source frame, so detector boxes
    that touch or slightly cross the source edge cannot make that composition
    technically invalid.  ``adaptive_foreground`` has its own decoded-pixel
    gate.  Moving crop modes still require every tracked box to be contained.
    """
    if not isinstance(rows, list) or not rows:
        return False
    for row in rows:
        try:
            center_ok = 0.0 <= float(row.get("center_x")) <= 1.0 and 0.0 <= float(row.get("center_y")) <= 1.0
            if not center_ok:
                return False
            if str(row.get("mode") or "") in {"letterbox_safe", "adaptive_foreground"}:
                continue
            trajectory = row.get("trajectory") or []
            for point in trajectory:
                box = point["box"]
                if not (0.0 <= float(box.get("x")) <= 1.0 and 0.0 <= float(box.get("y")) <= 1.0 and
                        0.0 < float(box.get("w")) <= 1.0 and 0.0 < float(box.get("h")) <= 1.0 and
                        float(box.get("x")) + float(box.get("w")) <= 1.001 and
                        float(box.get("y")) + float(box.get("h")) <= 1.001):
                    return False
        except (TypeError, ValueError, KeyError):
            return False
    return True


def _adaptive_music_balance_retry(job: dict, options: dict, gate: dict) -> dict | None:
    """Return one measured music-gain adjustment for an otherwise valid render.

    This is deliberately narrow: it never changes the source/dialogue plan,
    never bypasses the quality gate, and runs at most once when the only
    mechanical failure is the existing 6--10 dB speech/music check.
    """
    if job.get("speech_music_balance_retry"):
        return None
    if list(gate.get("technical_errors") or []) != ["speech_music_balance"]:
        return None
    metrics = _json_read(_job_file(job, "audio-metrics.json"), {})
    balance = metrics.get("speech_music_balance") if isinstance(metrics, dict) else None
    try:
        difference = float(balance.get("active_speech_minus_music_db"))
        current = float(options.get("music_volume_db", -5.5))
    except (AttributeError, TypeError, ValueError):
        return None
    if not math.isfinite(difference) or not math.isfinite(current):
        return None
    target = 8.0
    # A positive correction raises the music stem and brings an over-wide
    # measured speech/music gap back toward the unchanged gate target.
    adjusted = max(-30.0, min(6.0, round(current + difference - target, 2)))
    if abs(adjusted - current) < 0.25:
        return None
    options["music_volume_db"] = adjusted
    job["speech_music_balance_retry"] = {
        "status": "REQUESTED", "before_music_volume_db": current,
        "after_music_volume_db": adjusted, "measured_difference_db": round(difference, 3),
        "target_db": [6, 10], "target_midpoint_db": target,
        "source": "decoded_component_audio_metrics", "attempts": 1,
    }
    _json_write(_job_file(job, "speech-music-balance-retry.json"), job["speech_music_balance_retry"])
    job["effective_options"] = options
    _save_job(job)
    return job["speech_music_balance_retry"]


def quality_gate(plan: dict, output: Path, captions_timeline: Path | None = None, captions_ass: Path | None = None) -> dict:
    """Mechanical final checks; it deliberately does not claim artistic acceptance."""
    checks = {}
    technical_errors = []
    non_blocking_diagnostics = []
    narrative_edit = _is_narrative_character_edit(plan)
    requested_duration = float(plan.get("requested_duration") or plan.get("total_duration") or 0)
    planned_duration = float(plan.get("total_duration") or 0)
    active_speaker_required = bool(plan.get("active_speaker_vertical_required"))
    actual_duration = None
    timeline_duration = _timeline_duration(plan.get("segments") or [])
    checks["requested_planned_duration"] = (abs(requested_duration - planned_duration) <= DURATION_TOLERANCE or
                                             _active_short_draft(plan))
    if not checks["requested_planned_duration"]:
        technical_errors.append("requested_vs_planned_duration")
    if str(plan.get("duration_mode") or "fixed").lower() == "adaptive":
        duration_range = plan.get("duration_range") if isinstance(plan.get("duration_range"), dict) else {}
        minimum = float(duration_range.get("min_seconds") or STORY_MIN_DURATION_SECONDS)
        maximum = float(duration_range.get("max_seconds") or STORY_MAX_DURATION_SECONDS)
        checks["adaptive_duration_range"] = (minimum - DURATION_TOLERANCE <= planned_duration <=
                                               maximum + DURATION_TOLERANCE)
        if not checks["adaptive_duration_range"]:
            technical_errors.append("adaptive_duration_out_of_range")
    if active_speaker_required and planned_duration < requested_duration - DURATION_TOLERANCE:
        non_blocking_diagnostics.append("strict_active_speaker_short_draft_below_requested_duration")
    checks["planned_timeline_duration"] = abs(planned_duration - timeline_duration) <= DURATION_TOLERANCE
    if not checks["planned_timeline_duration"]:
        technical_errors.append("planned_timeline_duration")
    try:
        probe = _probe(output)
        checks["mp4_bytes"] = output.is_file() and output.stat().st_size > 0
        checks["vertical_geometry"] = probe.get("width") == 1080 and probe.get("height") == 1920
        checks["audio_presence"] = bool(probe.get("has_audio"))
        checks["video_stream_duration"] = cinematic_contract.duration_matches(probe.get("video_duration"), planned_duration, DURATION_TOLERANCE)
        checks["audio_stream_duration"] = cinematic_contract.duration_matches(probe.get("audio_duration"), planned_duration, DURATION_TOLERANCE)
        actual_duration = float(probe.get("duration") or 0)
        checks["planned_actual_duration"] = abs(actual_duration - planned_duration) <= DURATION_TOLERANCE
        checks["duration"] = checks["planned_actual_duration"]
    except Exception as e:  # noqa: BLE001
        checks.update(mp4_bytes=False, vertical_geometry=False, audio_presence=False, planned_actual_duration=False, duration=False)
        technical_errors.append(str(e)[:180])
    segments = plan.get("segments") or []
    ids = [str(x.get("source_id")) for x in segments]
    checks["duplicate_shots"] = len(ids) == len(set(ids))
    checks["source_boundaries"] = not validate_plan(plan, float(plan.get("source_duration") or 0))
    checks["transition_overlap"] = all(float((x.get("transition") or {}).get("duration") or 0) <= 0.3 for x in segments)
    checks["beat_alignment"] = all(x.get("sync_error_frames") is None or abs(float(x["sync_error_frames"])) <= 1.5 for x in segments)
    semantic_report = cinematic_stage6d.semantic_quality_report(plan) if plan.get("semantic_director_required") else {"status": "NOT_APPLICABLE", "checks": {}, "errors": []}
    for name, value in (semantic_report.get("checks") or {}).items():
        checks[f"semantic_{name}"] = bool(value)
    music_segment = plan.get("music_segment") or {}
    music_duration = float(plan.get("music_duration") or 0)
    checks["music_duration"] = not music_segment or not music_duration or float(music_segment.get("end") or 0) <= music_duration + DURATION_TOLERANCE
    caption_meta = plan.get("captions") or {}
    has_timeline = bool(captions_timeline and captions_timeline.is_file())
    has_ass = bool(captions_ass and captions_ass.is_file())
    captions_disabled = (caption_meta.get("mode") in {None, "off"} and not has_timeline and not has_ass) or \
                        caption_meta.get("mode") == "off" or caption_meta.get("audio_mode") == "music_only"
    caption_data = _json_read(captions_timeline, {}) if has_timeline else {}
    intentionally_empty = _intentional_empty_caption_display(plan, {"caption_mode": caption_meta.get("mode"),
        "audio_mode": caption_meta.get("audio_mode") or plan.get("audio_mode"),
        "caption_language": caption_meta.get("language")}, caption_data, captions_ass)
    checks["caption_artifacts"] = captions_disabled or intentionally_empty or bool(has_timeline and has_ass and
        isinstance(caption_data, dict) and caption_data.get("words") and cinematic_contract.ass_dialogue_count(captions_ass))
    render_contract = _json_read(output.parent / "render-contract.json", {}) if output else {}
    crop_rows = render_contract.get("crop_diagnostics") if isinstance(render_contract, dict) else None
    crop_valid = _crop_trajectory_valid(crop_rows)
    checks["crop_trajectory"] = crop_valid
    story_contract = (str(plan.get("edit_mode") or "") == "cinematic_story" and not active_speaker_required and
                      (plan.get("product_profile") == STORY_PRODUCT_PROFILE or
                       str(plan.get("semantic_status") or "") in {"local_conversation", "local_visual", "ai_semantic", "ai_character"} or
                       any(bool(row.get("visual_subject_role")) for row in plan.get("segments") or [])))
    if story_contract:
        modes = [str(row.get("mode") or "") for row in (crop_rows or [])]
        forbidden_modes = {"letterbox_safe", "adaptive_foreground", "blur_background", "pad", "horizontal_passthrough"}
        roles = [str(row.get("visual_subject_role") or "") for row in (crop_rows or [])]
        checks["cinematic_story_crop_modes"] = bool(crop_rows) and not any(mode in forbidden_modes for mode in modes)
        checks["cinematic_story_visual_roles"] = bool(roles) and all(role in STORY_VISUAL_SUBJECT_ROLES for role in roles)
        filter_path = output.parent / "render-filter-graph.txt" if output else None
        filter_graph = filter_path.read_text(encoding="utf-8", errors="replace") if filter_path and filter_path.is_file() else ""
        forbidden_video_pad = bool(re.search(r"(?<![A-Za-z])pad=", filter_graph))
        checks["cinematic_story_filter_graph"] = not forbidden_video_pad and not any(
            token in filter_graph for token in ("boxblur", "force_original_aspect_ratio=decrease", "split=2"))
        if not checks["cinematic_story_crop_modes"]:
            technical_errors.append("cinematic_story_forbidden_crop_mode")
        if not checks["cinematic_story_visual_roles"]:
            technical_errors.append("cinematic_story_visual_subject_role")
        if not checks["cinematic_story_filter_graph"]:
            technical_errors.append("cinematic_story_forbidden_filter_graph")
        if plan.get("product_profile") == STORY_PRODUCT_PROFILE:
            checks["cinematic_story_mirror"] = (render_contract.get("mirror_video") is True and
                len(re.findall(r"(?<![A-Za-z])hflip(?=[,;\[])", filter_graph)) == len(plan.get("segments") or []))
            if not checks["cinematic_story_mirror"]:
                technical_errors.append("cinematic_story_mirror_not_applied")
    coverage = character_coverage_report(plan, crop_rows)
    if active_speaker_required:
        modes = [str(row.get("mode") or "") for row in (crop_rows or [])]
        forbidden_modes = {"letterbox_safe", "adaptive_foreground", "blur_background", "pad", "horizontal_passthrough"}
        checks["active_speaker_crop_modes"] = bool(crop_rows) and not any(mode in forbidden_modes for mode in modes) and all(
            str(row.get("mode") or "") == "speaker_vertical" and bool(row.get("active_speaker_required")) and
            bool(row.get("trajectory_applied")) and bool(row.get("active_speaker_evidence")) and
            str(row.get("source_bars", {}).get("status") if isinstance(row.get("source_bars"), dict) else "") != "DETECTED"
            for row in (crop_rows or []))
        filter_graph = ""
        filter_path = output.parent / "render-filter-graph.txt" if output else None
        if filter_path and filter_path.is_file():
            filter_graph = filter_path.read_text(encoding="utf-8", errors="replace")
        forbidden_tokens = ["boxblur", "overlay", "force_original_aspect_ratio=decrease", "split=2"]
        # ``apad`` is an allowed audio tail filter.  Match video ``pad`` only
        # so the strict visual contract is not confused by audio processing.
        forbidden_video_pad = bool(re.search(r"(?<!a)pad=", filter_graph))
        checks["active_speaker_filter_graph"] = not forbidden_video_pad and not any(
            token in filter_graph for token in forbidden_tokens)
        checks["active_speaker_plan_contract"] = bool(plan.get("strict_vertical_required")) and not bool(
            (plan.get("timeline_diagnostics") or {}).get("forbidden_fallbacks"))
        decoded_path = output.parent / "active-speaker-decoded-verification.json" if output else None
        decoded = _json_read(decoded_path, {}) if decoded_path else {}
        if not decoded and output and output.is_file():
            try:
                decoded = cinematic_active_speaker.verify_decoded_output(output, plan, crop_rows or [])
                _json_write(decoded_path, decoded)
            except Exception as exc:  # noqa: BLE001
                decoded = {"status": "BLOCKED", "reason": str(exc)[:240]}
                _json_write(decoded_path, decoded)
        checks["active_speaker_decoded_frames"] = decoded.get("status") == "PASS"
        checks["active_speaker_association"] = bool(crop_rows) and all(
            (str((row.get("active_speaker_evidence") or {}).get("model") or "") == "Light-ASD" or
             "Light-ASD" in str(((row.get("active_speaker_evidence") or {}).get("model") or {}).get("model_id") or "")) and
            bool(row.get("speaker_id")) and bool(row.get("face_track_id"))
            for row in (crop_rows or []))
        coverage["active_speaker_seconds"] = round(sum(float(row.get("timeline_out") or 0) - float(row.get("timeline_in") or 0)
                                                      for row in (crop_rows or [])), 3)
        coverage["active_speaker_contract"] = "FULLSCREEN_9_16_SPEAKING_FACE"
    character_edit = _is_character_edit(plan) and (bool(plan.get("target_subject_reference")) or
                                                    bool(plan.get("external_director")))
    if character_edit:
        checks["character_presence_target"] = coverage["target_presence_status"] == "PASS"
        checks["vertical_composition_target"] = coverage["vertical_composition_status"] == "PASS"
        adaptive_rows = [row for row in (crop_rows or []) if str(row.get("mode") or "") == "adaptive_foreground"]
        forbidden_rows = [row for row in (crop_rows or [])
                          if str(row.get("mode") or "") not in STRICT_VERTICAL_MODES]
        checks["strict_fullscreen_vertical"] = bool(crop_rows) and not forbidden_rows and all(
            not bool(row.get("source_letterbox_detected")) for row in (crop_rows or []))
        foreground_pixels = _json_read(output.parent / "foreground-pixel-verification.json", {}) if output else {}
        checks["foreground_pixel_verification"] = not adaptive_rows or foreground_pixels.get("status") == "PASS"
        if adaptive_rows and foreground_pixels.get("status") != "PASS":
            coverage["adaptive_foreground_visibility_status"] = "BLOCKED"
        if _is_narrative_character_edit(plan):
            contract = plan.get("narrative_edit_contract") or {}
            checks["narrative_contract_declared"] = contract.get("version") in {
                "narrative-character-edit-6f1-proposed", NARRATIVE_PROPOSED_CONTRACT_VERSION}
            checks["narrative_target_proposed_policy"] = coverage.get("narrative_proposed_target_status") == "PASS"
            checks["narrative_context_limit"] = coverage.get("narrative_proposed_context_status") == "PASS"
            checks["narrative_unknown_coverage"] = float(coverage.get("unknown_frame_seconds") or 0) <= DURATION_TOLERANCE
            checks["narrative_remaining_coverage"] = float(coverage.get("remaining_frame_seconds") or 0) <= DURATION_TOLERANCE
            checks["narrative_accounting"] = coverage.get("accounting_status") == "PASS"
            checks["narrative_context_identity_credit"] = float(coverage.get("context_frames_identity_credit") or 0) == 0.0
    audio_metrics_path = output.parent / "audio-metrics.json" if output else None
    audio_metrics = _json_read(audio_metrics_path, {}) if audio_metrics_path else {}
    checks["audio_component_diagnostics"] = isinstance(audio_metrics, dict) and audio_metrics.get("version") in {"cinematic-audio-6c", "cinematic-audio-6c1", "cinematic-audio-6c4", "cinematic-audio-6c5", "cinematic-audio-6f1"}
    true_peak = ((audio_metrics.get("final_mix") or {}).get("true_peak") or {}) if isinstance(audio_metrics, dict) else {}
    checks["true_peak_measured"] = true_peak.get("status") == "MEASURED"
    balance = audio_metrics.get("speech_music_balance") if isinstance(audio_metrics, dict) else None
    checks["speech_music_balance"] = ((balance or {}).get("status") in {"MEASURED", "NOT_APPLICABLE"} and
                                       (balance or {}).get("within_default_target", True) and
                                       ((balance or {}).get("target_db") in ([6, 10], [6.0, 10.0]) or
                                        (balance or {}).get("status") == "NOT_APPLICABLE"))
    dialogue_mode = str(((plan.get("captions") or {}).get("audio_mode") or
                         ((plan.get("retained_dialogue_timeline") or {}).get("audio_mode") or "")))
    if dialogue_mode in {"dialogue_intro_music", "music_key_dialogue", "dialogue_music"}:
        final_audio_verification = audio_metrics.get("final_audio_verification") if isinstance(audio_metrics, dict) else None
        checks["final_mix_speech_presence"] = isinstance(final_audio_verification, dict) and final_audio_verification.get("status") == "PASS"
        preservation = audio_metrics.get("source_audio_preservation") if isinstance(audio_metrics, dict) else None
        if dialogue_mode == "dialogue_music":
            checks["source_audio_preservation"] = isinstance(preservation, dict) and preservation.get("status") == "PASS" and \
                int(preservation.get("checked_segments") or 0) == int(preservation.get("expected_segments") or 0)
        else:
            checks["source_audio_preservation"] = True
        if caption_meta.get("mode") not in {None, "off"}:
            phrases = caption_data.get("phrases") if isinstance(caption_data, dict) else []
            verified_windows = (final_audio_verification or {}).get("windows") if isinstance(final_audio_verification, dict) else []
            checks["caption_audio_alignment"] = bool(phrases) and all(
                any(float(row.get("end") or 0) > float(phrase.get("start") or 0) and
                    float(row.get("start") or 0) < float(phrase.get("end") or 0)
                    for row in verified_windows)
                for phrase in phrases)
        else:
            checks["caption_audio_alignment"] = True
        coverage_report = _json_read(output.parent / "caption-coverage-report.json", {}) if output else {}
        checks["caption_coverage"] = caption_meta.get("mode") in {None, "off"} or coverage_report.get("status") == "PASS"
        ducking_report = _json_read(output.parent / "ducking-envelope-report.json", {}) if output else {}
        checks["ducking_envelope"] = not bool(plan.get("track_id")) or ducking_report.get("status") == "PASS"
    else:
        checks["final_mix_speech_presence"] = True
        checks["caption_audio_alignment"] = True
    loudness = ((audio_metrics.get("final_mix") or {}).get("loudness") or {}) if isinstance(audio_metrics, dict) else {}
    if character_edit and plan.get("track_id"):
        integrated = loudness.get("integrated_lufs")
        short_term = loudness.get("short_term_lufs")
        peak = true_peak.get("dbtp")
        checks["integrated_loudness_target"] = (loudness.get("status") == "MEASURED" and integrated is not None and -16.0 <= float(integrated) <= -14.0)
        checks["short_term_loudness_measured"] = isinstance(short_term, dict) and int(short_term.get("samples") or 0) > 0
        checks["true_peak_target"] = true_peak.get("status") == "MEASURED" and peak is not None and float(peak) <= -1.0
    if _is_narrative_character_edit(plan):
        effects_report = _json_read(output.parent / "effects-report.json", {}) if output else {}
        metadata_report = _json_read(output.parent / "metadata-report.json", {}) if output else {}
        checks["effects_report"] = isinstance(effects_report, dict) and effects_report.get("version") == "cinematic-effects-6f1"
        checks["metadata_report"] = isinstance(metadata_report, dict) and metadata_report.get("status") == "PASS"
        checks["strict_narrative_context_policy"] = plan.get("narrative_context_policy") == "allow_dialogue_context"
        checks["context_not_identity_credit"] = all(
            str(row.get("anchor_class") or "") != "context_face" or not bool(row.get("identity_credited"))
            for row in (crop_rows or []))
    caption_pixel_check = {"status": "NOT_APPLICABLE", "checked_frames": 0}
    if not captions_disabled:
        caption_pixel_check = _verify_caption_pixels(output, captions_timeline, str(caption_meta.get("position") or "bottom"))
    checks["caption_burned_pixels"] = caption_pixel_check.get("status") in {"PASS", "NOT_APPLICABLE"}
    caption_comparison = _json_read(output.parent / "caption-pixel-comparison.json", {}) if output else {}
    checks["caption_frame_comparison"] = captions_disabled or intentionally_empty or caption_comparison.get("status") == "PASS"
    try:
        media.run(["ffmpeg", "-v", "error", "-i", str(output), "-f", "null", "-"], timeout=180)
        checks["full_decode"] = True
    except Exception:
        checks["full_decode"] = False
    diagnostics = plan.get("timeline_diagnostics") or {}
    artistic_diagnostics = {
        "character_consistency": ("MEASURED_WITH_CROSS_EVENT_TARGET_REFERENCE" if plan.get("target_identity_status") == "confirmed"
                                  else "MEASURED_WITH_AI_AND_TEMPORAL_TRACK" if plan.get("target_character_present") is True else "NOT_RUN"),
        "episode_diversity": {"status": "MEASURED", "selected_event_count": diagnostics.get("selected_event_count", 0)},
        "montage_pacing": {"status": "MEASURED", "selected_shot_count": diagnostics.get("selected_shot_count", 0)},
        "subject_visibility": {"status": "MEASURED", "crop_modes": sorted({str(x.get("mode") or "") for x in (crop_rows or [])}),
                               "target_time_coverage": coverage["target_presence_share"]},
        "character_coverage": coverage if character_edit else None,
        "vertical_frame_utilization": "MEASURED_FROM_FREQUENT_CROP_TRAJECTORY",
        "concept_coherence": "AI_REPORTED" if plan.get("semantic_concept") else "NOT_RUN",
        "acceptance": "NOT_RUN",
    }
    if narrative_edit and not checks.get("character_presence_target", True):
        non_blocking_diagnostics.append("character_presence_target_below_strict_80_reference")
    for key, value in checks.items():
        # Beat alignment is an editorial preference, not a media-integrity
        # condition. Keep the failed measurement visible without blocking
        # delivery. Explicit semantic contracts remain independently enforced.
        if key == "beat_alignment" and not value:
            non_blocking_diagnostics.append("beat_alignment_outside_target")
            continue
        # Narrative Character Edit has a separate target/context/unknown
        # contract. Its strict-montage 80% target measurement remains visible
        # and unlowered, but contextual interlocutor frames are explicitly
        # allowed by that contract and must not turn the whole mechanical gate
        # into a false failure. Strict Character Montage still blocks here.
        if narrative_edit and key == "character_presence_target":
            continue
        if not value and key not in technical_errors:
            technical_errors.append(key)
    artistic_warnings = [str(x)[:240] for x in (plan.get("warnings") or []) if str(x).strip()]
    narrative_target_identity = None
    if narrative_edit:
        target_share = float(coverage.get("target_presence_share") or 0.0)
        narrative_target_identity = {
            "status": "PASS_PROPOSED_POLICY" if target_share >= NARRATIVE_PROPOSED_TARGET_SHARE else "BLOCKED_BELOW_PROPOSED_POLICY",
            "share": round(target_share, 4), "strict_reference": 0.80,
            "proposed_target": NARRATIVE_PROPOSED_TARGET_SHARE,
            "context_share": coverage.get("context_frame_share"),
            "proposed_context_max": NARRATIVE_PROPOSED_CONTEXT_SHARE,
            "unknown_share": coverage.get("unknown_frame_share"),
            "remaining_share": coverage.get("remaining_frame_share"),
            "context_identity_credit": coverage.get("context_frames_identity_credit"),
            "unknown_identity_credit": coverage.get("unknown_frames_identity_credit"),
            "note": "The 80% strict-montage reference is not lowered; 60%/40% is an experimental proposed policy only, and context, unknown and explicitly classified remainder stay separate.",
        }
        if target_share < 0.80:
            artistic_warnings.append("Narrative target identity is below the strict 80% reference; context frames are not credited and separate owner/director acceptance remains required.")
    if not plan.get("semantic_concept"):
        artistic_warnings.append("No AI edit concept was recorded; mechanical validation does not establish artistic coherence.")
    active_contract_keys = ("active_speaker_crop_modes", "active_speaker_filter_graph",
                            "active_speaker_plan_contract", "active_speaker_decoded_frames",
                            "active_speaker_association")
    active_contract_status = ("PASS" if active_speaker_required and all(checks.get(key) is True
                                                                         for key in active_contract_keys)
                              else "NOT_APPLICABLE" if not active_speaker_required else "BLOCKED")
    return {"technical_status": "PASS" if not technical_errors else "FAIL", "checks": checks,
            "requested_duration": requested_duration, "planned_duration": planned_duration,
            "timeline_duration": timeline_duration,
            "actual_duration": actual_duration, "character_coverage": coverage if character_edit else None,
            "technical_errors": technical_errors, "technical_non_blocking_diagnostics": non_blocking_diagnostics,
            "active_speaker_contract_status": active_contract_status,
            "active_speaker_contract_checks": {key: checks.get(key) for key in active_contract_keys},
            "narrative_target_identity": narrative_target_identity, "artistic_warnings": artistic_warnings,
            "caption_pixel_check": caption_pixel_check, "artistic_diagnostics": artistic_diagnostics,
            "semantic_review": semantic_report,
            "errors": technical_errors,
            "artistic_acceptance": "NOT_RUN", "listening_acceptance": "NOT_RUN", "rights_acceptance": "SEPARATE_LICENSE_GATE",
            "note": "Mechanical media and plan checks only; a contact sheet or decoded MP4 does not establish artistic, listening, owner or publication acceptance.",
            "music_acceptance": "BLOCKED_NO_CONFIRMED_MUSIC" if not plan.get("track_id") else "LICENSE_AND_MIX_MEASURED_HUMAN_LISTENING_REQUIRED"}


def _retain_playable_draft(job: dict, candidate: Path, gate: dict) -> dict | None:
    """Preserve only independently decoded candidates, never as result.mp4."""
    checks = gate.get("checks") or {}
    required = ("mp4_bytes", "vertical_geometry", "audio_presence", "full_decode")
    if (gate.get("technical_status") != "FAIL" or not all(checks.get(key) is True for key in required)
            or not candidate.is_file() or candidate.stat().st_size <= 0):
        return None
    destination = _job_file(job, "result.draft.mp4")
    report = {"version": "cinematic-draft-1", "status": "PLAYABLE_DRAFT",
              "publication_ready": False, "technical_status": gate.get("technical_status"),
              "technical_errors": gate.get("technical_errors") or gate.get("errors") or [],
              "actual_duration": gate.get("actual_duration"), "file": destination.name,
              "bytes": candidate.stat().st_size, "created_at": _now()}
    cinematic_recovery.publish_render(candidate, destination)
    _json_write(_job_file(job, "draft-status.json"), report)
    return report


def _ensure_renderable_plan(plan: dict, source_duration: float, music_path: Path | None = None):
    plan_errors = validate_plan(plan, source_duration)
    if plan_errors:
        raise ValueError("Invalid edit plan: " + " ".join(plan_errors))
    music_duration = float(validate_music(music_path)["duration"]) if music_path else None
    duration_errors = validate_duration_contract(plan, music_duration)
    if not duration_errors:
        return
    requested, planned, _timeline = _duration_fields(plan)
    if "requested_duration_not_reached" in duration_errors:
        available = float((plan.get("timeline_diagnostics") or {}).get("estimated_selection_capacity") or planned)
        raise InsufficientSuitableFootage(
            f"Insufficient suitable footage for a {int(requested)} second edit: approved, content-compatible "
            f"shots provide about {available:.1f} seconds. Choose a shorter edit or change the edit focus."
        )
    raise ValueError("Invalid duration contract: " + " ".join(duration_errors))


def plan_only_gate(plan: dict, source_duration: float) -> dict:
    """Validate the complete montage contract before any FFmpeg render."""
    errors = []
    # Persisted legacy plans may predate the explicit requested_duration field;
    # their validated timeline duration is the only available contract value.
    requested = float(plan.get("requested_duration") or plan.get("total_duration") or 0)
    timeline = _timeline_duration(plan.get("segments") or [])
    if not isinstance(plan.get("segments"), list) or not plan.get("segments"):
        errors.append("segments_missing")
    errors.extend(validate_plan(plan, float(source_duration)))
    if abs(timeline - requested) > DURATION_TOLERANCE and not _active_short_draft(plan):
        errors.append("duration")
    solver = plan.get("semantic_timeline") if isinstance(plan.get("semantic_timeline"), dict) else None
    if solver:
        expected_frames = int(round(requested * FPS))
        adaptive = str(plan.get("duration_mode") or "fixed").lower() == "adaptive"
        duration_range = plan.get("duration_range") if isinstance(plan.get("duration_range"), dict) else {}
        minimum_frames = int(round(float(duration_range.get("min_seconds") or STORY_MIN_DURATION_SECONDS) * FPS))
        maximum_frames = int(round(float(duration_range.get("max_seconds") or STORY_MAX_DURATION_SECONDS) * FPS))
        if solver.get("status") != "PASS":
            errors.extend(str(value) for value in solver.get("errors") or ["semantic_solver_blocked"])
        solver_frames = int(solver.get("total_frames") or 0)
        if (adaptive and not (minimum_frames <= solver_frames <= maximum_frames)):
            errors.append("semantic_target_frames_out_of_range")
        if ((not adaptive and int(solver.get("target_frames") or 0) != expected_frames) or
                solver_frames != expected_frames):
            errors.append("semantic_target_frames")
        keys = []
        for interval in solver.get("source_intervals") or []:
            key = (str(interval.get("parent_shot_id") or interval.get("source_id")),
                   round(float(interval.get("source_in") or 0), 3), round(float(interval.get("source_out") or 0), 3))
            if key in keys:
                errors.append("duplicate_source_interval")
            keys.append(key)
    semantic_report = (cinematic_stage6d.semantic_quality_report(plan)
                       if plan.get("semantic_director_required") else
                       {"status": "NOT_APPLICABLE", "errors": []})
    errors.extend(f"semantic_{value}" for value in semantic_report.get("errors") or [])
    return {"version": "cinematic-plan-only-gate-1", "status": "PASS" if not errors else "BLOCKED",
            "requested_duration": requested, "timeline_duration": round(timeline, 3),
            "target_frames": int(round(requested * FPS)), "errors": list(dict.fromkeys(errors)),
            "semantic_review": semantic_report, "full_sequence": plan.get("semantic_timeline") or {},
            "source_intervals": (plan.get("semantic_timeline") or {}).get("source_intervals") or [],
            "dialogue_text": (plan.get("semantic_timeline") or {}).get("full_dialogue_text") or [],
            "note": "Plan-only mechanical gate; no FFmpeg render is permitted until PASS."}


def _persist_plan_only_reports(job: dict, plan: dict, source_duration: float) -> dict:
    """Persist the current plan evidence before allowing the renderer to run."""
    gate = plan_only_gate(plan, source_duration)
    _json_write(_job_file(job, "plan-only-gate.json"), gate)
    solver = plan.get("semantic_timeline") if isinstance(plan.get("semantic_timeline"), dict) else None
    if solver is not None:
        _json_write(_job_file(job, "semantic-timeline-report.json"), {
            **solver, "semantic_provenance": plan.get("semantic_provenance"),
            "director_version": plan.get("director_version"),
        })
    audit = plan.get("capacity_audit") if isinstance(plan.get("capacity_audit"), dict) else None
    if audit is not None:
        _json_write(_job_file(job, "capacity-audit.json"), audit)
    if gate.get("status") != "PASS":
        raise InsufficientSuitableFootage(
            "Plan-only gate blocked the render: " + ", ".join(gate.get("errors") or ["unknown plan constraint"]),
            diagnostics={"plan_only_gate": gate, "capacity_audit": audit or {}, "semantic_timeline": solver or {}})
    return gate


def _prepare_story_publication(job: dict, plan: dict, options: dict, gate: dict):
    """Publication sidecars are optional and cannot fail a validated render."""
    if options.get("product_profile") != STORY_PRODUCT_PROFILE:
        return
    names = (publishing_intelligence.PACKAGE, publishing_intelligence.TEXT, publishing_intelligence.COVER)
    try:
        # A previous package is not evidence about the newly promoted asset.
        for name in names:
            _job_file(job, name).unlink(missing_ok=True)
        if (options.get("publication_metadata") or {}).get("enabled") is False:
            job["publication_status"] = "DISABLED"
            return
        rights = (_json_read(_job_file(job, "license.json"), {}) or {}).get("license") or {}
        publication = publishing_intelligence.prepare(
            Path(job["dir"]), plan, options, job, gate, license_data=rights)
        job["publication_status"] = publication["status"]
    except Exception as exc:  # noqa: BLE001 - publication preparation is not a render gate
        job["publication_status"] = "NOT_AVAILABLE"
        for name in names:
            try:
                _job_file(job, name).unlink(missing_ok=True)
            except OSError:
                pass
        print(f"[PeakCut] publication preparation deferred for {job.get('id', '')}: {type(exc).__name__}", flush=True)


def _run_job(job: dict):
    uid = job["user"]
    source = Path(job["source_path"])
    options = normalize_options(job.get("effective_options") or job.get("options"))
    if int(options.get("batch_total") or 1) > 1:
        exclusions = list(options.get("batch_excluded_source_intervals") or [])
        exclusions.extend(_batch_completed_source_intervals(job))
        options["batch_excluded_source_intervals"] = exclusions
        job["effective_options"] = options
        _save_job(job)
    # Batch children are queued together, so creation-time cache seeding may
    # happen before child 0 has finished.  At worker time the queue is serial;
    # reuse the completed sibling's source analysis now instead of rescanning
    # ASR/VAD/scene/event indexes for every story.
    if (int(options.get("batch_index") or 0) > 0 and
            options.get("batch_id") and not job.get("reuse_cached_event_analysis")):
        _seed_source_analysis_cache(job)
    job.setdefault("stage_profile", [])
    job["_stage_started_at"] = time.time()
    ai_mode = str(options.get("ai_mode") or "disabled").lower()
    # A recovery explicitly marked local-only cannot make a provider call.
    # Do not apply the paid-AI resident-model guard to that bounded replay:
    # the local ASR/cache and parsed source analysis already account for their
    # own bounded solver delta, while the public AI options remain unchanged.
    options["_enforce_absolute_memory_guard"] = (ai_mode == "enabled" and
                                                   not bool(job.get("recovery_local_only")))
    if ai_mode == "enabled":
        # A missing checkbox is a hard no-call state.  Keeping a zero ledger
        # here lets the worker prepare the exact request estimate and artifact
        # without contacting a provider.
        options["ai_budget_usd"] = (float(options.get("director_budget_usd") or 0)
                                    if options.get("director_budget_permission") else 0.0)
    elif ai_mode == "cached":
        options.pop("ai_budget_usd", None)
    narrative_response_source = ""
    director_package = None
    if _is_narrative_character_edit(options):
        cached_response, narrative_response_source = _cached_narrative_director_response(job)
        if cached_response is not None:
            job["cached_director_notes"] = cached_response
            _json_write(_job_file(job, "director-response.json"), {
                "version": "cinematic-director-response-cache-6f2",
                "source": narrative_response_source, "mode": "cached_or_test",
                "response": cached_response})
            _json_write(_job_file(job, "director-budget-report.json"),
                        _director_budget_report(job, options, status="CACHED_RESPONSE_REUSED",
                                                source=narrative_response_source))
        elif not job.get("repeat"):
            # Do not stop before source validation/index reuse.  The normal
            # pipeline will build the source-backed Director package first,
            # then either stop here or enter the explicitly permitted live
            # request path.
            job["director_response_pending"] = True
    # Internal Stage 6D replay controls are supplied by the bounded production
    # runner, never by the public options form.  They allow an existing
    # source-backed Discovery/index to be reused without weakening normal
    # option validation.
    for key in ("_cached_target_subject_reference", "_cached_global_discovery", "_cached_discovery_notes",
                "_allow_local_semantic_capacity_extension", "_cached_strict_vertical_plan",
                "_dialogue_boundary_excluded_shot_ids", "_dialogue_boundary_speech_intervals",
                "_dialogue_context_seconds", "_speech_index_reference", "_speech_activity_words", "_speech_vad_windows",
                "_non_speech_audio_windows", "_speech_activity_map_reference", "_stage6e_narrative_candidate_ids",
                "_stage6e_narrative_intervals", "_stage6e_semantic_provenance"):
        if isinstance(job.get(key), dict):
            options[key] = job[key]
        elif isinstance(job.get(key), list):
            options[key] = list(job[key])
        elif key == "_dialogue_context_seconds" and job.get(key) is not None:
            options[key] = job[key]
        elif job.get(key) is True:
            options[key] = True
    if job.get("director_retry_only") is True:
        options["_director_retry_only"] = True
    if (_is_narrative_character_edit(options) and job.get("director_response_pending") and
            not source.is_file()):
        report = _director_budget_report(job, options, status="BLOCKED_PENDING_PERMISSION")
        _json_write(_job_file(job, "director-budget-report.json"), report)
        message = "Narrative Director is blocked: the saved source is unavailable; no provider request was made."
        _json_write(_job_file(job, "error.json"), {"kind": "director_response_required", "error": message,
                                                     "director_budget": report})
        _update(job, status="error", stage="Director response required", progress=0.95,
                error=message, repeat=False, finished_at=_now())
        _storage_cleanup(job, "error")
        return
    if ai_mode == "cached" and not job.get("reuse_cached_director_notes"):
        report = _director_budget_report(job, options, status="BLOCKED_CACHE_MISS", source="cache-reuse-required")
        report["new_paid_ai_calls"] = 0
        report["new_paid_ai_calls_usd"] = 0.0
        report["note"] = "Cached AI was selected, but no compatible source-bound Director result was found."
        _json_write(_job_file(job, "director-budget-report.json"), report)
        message = "Cached AI is blocked: no compatible source-bound analysis and Director response were found."
        _json_write(_job_file(job, "error.json"), {"kind": "cached_ai_miss", "error": message,
                                                     "director_budget": report})
        _update(job, status="error", stage="Cached AI response unavailable", progress=0.95,
                error=message, repeat=False, finished_at=_now())
        _storage_cleanup(job, "error")
        return
    render_candidate = None
    def cancelled():
        return bool(job.get("cancel_requested"))

    def planning_progress(phase, fraction, metrics):
        labels = {
            "variant_generation": "Generating semantic variants",
            "conflict_index": "Indexing source conflicts",
            "variant_frontier": "Pruning bounded variant frontier",
            "solver_search": "Searching bounded semantic timeline",
        }
        _update(job, stage=labels.get(phase, "Planning semantic timeline"),
                progress=round(0.48 + 0.14 * max(0.0, min(1.0, float(fraction))), 4),
                planning_progress={"phase": phase, "fraction": round(float(fraction), 4),
                                   "metrics": metrics})

    analysis_started = time.monotonic()
    def analysis_progress(fraction, phase, current, total, elapsed=0):
        labels = {"scene_features": "Analyzing source frames", "scene_representatives": "Saving representative frames",
                  "event_features": "Analyzing visual events", "event_grouping": "Grouping visual events",
                  "dialogue_search": "Searching source dialogue windows"}
        base = 0.24 if phase.startswith("scene") else 0.32 if phase.startswith("event") else 0.34
        span = 0.08 if phase.startswith("scene") else 0.04
        value = max(0.0, min(1.0, float(fraction or 0)))
        _update(job, stage=labels.get(phase, "Analyzing source"),
                progress=round(base + span * value, 4),
                analysis_progress={"phase": phase, "current": int(current or 0), "total": int(total or 0),
                                  "elapsed_seconds": round(float(time.monotonic() - analysis_started), 3),
                                  "time_limit_seconds": float(config.CINEMATIC_ANALYSIS_TIMEOUT_SECONDS)})

    try:
        if cancelled():
            raise Cancelled()
        source_info = validate_video(source)
        if _is_active_speaker_vertical_story(options):
            # The strict Story analysis is local and source-bound.  Its cache
            # lives beside the job artifacts and never changes paid AI files.
            options["_active_speaker_source_root"] = str(Path(job["dir"]).resolve())
            options["_active_speaker_index_path"] = str(_job_file(job, "active-speaker-index.json"))
        audio_track = _selected_audio_stream(source_info, options)
        # Track selection serves semantic speech analysis as well as output
        # audio. Music Only changes the final mix, not the source index.
        if not audio_track and source_info.get("has_audio"):
            raise ValueError("The requested audio language/track was not found in the source.")
        if audio_track:
            options["audio_track_index"] = int(audio_track["audio_ordinal"])
            options["audio_track_title"] = audio_track.get("title", "")
            options["audio_track_language"] = audio_track.get("language", "")
            _update(job, audio_track=audio_track, effective_options=dict(options))
        fallback_original = options["music_source"] == "original_audio"
        options["keep_original_dialogue"] = (options["keep_original_dialogue"] or fallback_original) and source_info["has_audio"]
        saved_plan_path = _job_file(job, "edit-plan.json")
        saved_plan = _json_read(saved_plan_path, {}) if job.get("repeat") and saved_plan_path.is_file() else {}
        # A failed AI job is marked for a plan rebuild so the persisted source
        # analysis can be reused.  When the saved AI response is missing or
        # invalid, keep the normal AI branch: its reuse flags prevent a full
        # scan while the local replay gate verifies the original paid checkpoints.
        rebuild_requested = bool(job.pop("rebuild_plan", False)) and not bool(job.get("resume_from_ai_stage"))
        # A current planner may still produce a deliberately invalid plan in
        # tests or after an interrupted edit; let Quality Gate reject that
        # plan.  Only plans from an older planner need automatic rebuilding.
        saved_plan_compatible = bool(saved_plan.get("planner_version") == PLANNER_VERSION)
        if rebuild_requested:
            _update(job, status="running", stage="Rebuilding edit plan from saved analysis", progress=0.18)
            selected = job.get("selected_music") or {}
            music = None
            music_path = None
            if options["music_source"] != "original_audio":
                music_path = Path(str(selected.get("path") or ""))
                if music_path and not music_path.is_file() and selected.get("track_id") not in ("", "upload"):
                    music_path = _track_path(_library_track(selected["track_id"]))
                if not selected or not music_path.is_file():
                    raise MusicRequired("Music is required for Auto, Library or Upload. The saved job has no selected music.")
                decoded = verify_music_decode(music_path, cancel=cancelled)
                music_analysis = _json_read(_job_file(job, "music-analysis.json"), {})
                if not isinstance(music_analysis, dict) or not music_analysis.get("duration"):
                    music_analysis = analyze_audio(music_path)
                music = {**selected, "path": str(music_path), "analysis": music_analysis, "sha256": decoded["sha256"]}
            else:
                music_analysis = None
            scenes_data = _json_read(_job_file(job, "scene-analysis.json"), {})
            events_data = _json_read(_job_file(job, "event-analysis.json"), {})
            scenes = scenes_data.get("scenes") if isinstance(scenes_data, dict) else None
            events = events_data.get("events") if isinstance(events_data, dict) else None
            if not isinstance(scenes, list) or not isinstance(events, list) or not scenes or not events:
                raise ValueError("Saved scene analysis is incomplete; the source must be analyzed again before rebuilding.")
            ai_notes = _json_read(_job_file(job, "ai-scene-selection.json"), {"status": "not_requested"})
            if not isinstance(ai_notes, dict):
                ai_notes = {"status": "not_requested"}
            if _is_narrative_character_edit(options) and isinstance(job.get("cached_director_notes"), dict):
                ai_notes = dict(job["cached_director_notes"])
            narrative_report = {"status": "NOT_APPLICABLE", "candidates": []}
            dialogue = _read_existing_dialogue(job)
            dialogue = _preplan_dialogue_context(source, scenes, options, job, dialogue, cancel=cancelled)
            if options.get("edit_mode") == "cinematic_story":
                options["_cinematic_story_canonical_words"] = [dict(word) for word in dialogue if isinstance(word, dict)]
            if options.pop("_story_dialogue_refreshed", False):
                events = analyze_events(scenes, Path(job["dir"]), dialogue=dialogue, cancel=cancelled,
                                        progress=analysis_progress)
            if _should_search_full_story_dialogue(options, job, source_info, dialogue):
                _update(job, stage="Finding complete dialogue", progress=0.34)
                dialogue = _discover_full_source_dialogue(
                    source, Path(job["dir"]), source_info, options, existing=dialogue,
                    cancel=cancelled, progress=analysis_progress)
                if options.get("edit_mode") == "cinematic_story":
                    options["_cinematic_story_canonical_words"] = [dict(word) for word in dialogue if isinstance(word, dict)]
                # Cached event analysis may have been produced before the
                # canonical speech index existed; rebind events now.
                events = analyze_events(scenes, Path(job["dir"]), dialogue=dialogue, cancel=cancelled,
                                        progress=analysis_progress)
            if _is_character_edit(options):
                if not (job.get("reuse_cached_event_analysis") and _cached_event_analysis_is_current(events_data, job)):
                    events = analyze_events(scenes, Path(job["dir"]), dialogue=dialogue, cancel=cancelled,
                                            progress=analysis_progress)
                narrative_report = _prepare_stage6e_narrative_candidates(dialogue, scenes, events, options, Path(job["dir"]))
                options["_resolved_target_reference_shot_ids"] = _resolve_target_reference_shot_ids(scenes, options)
                saved_reference = ai_notes.get("target_subject_reference") if isinstance(ai_notes.get("target_subject_reference"), dict) else None
                if saved_reference:
                    _update(job, stage="Global Character Discovery: reusing indexed reference", progress=0.31)
                    rebuilt_discovery = global_character_discovery(events, scenes, saved_reference,
                                                                   float(job.get("source", {}).get("duration") or source_info.get("duration") or 0),
                                                                   output_dir=Path(job["dir"]), cancel=cancelled)
                    ai_notes["global_discovery"] = rebuilt_discovery
                    ai_notes["global_candidate_shot_ids"] = rebuilt_discovery.get("candidate_shot_ids", [])
                    ai_notes["global_candidate_event_ids"] = rebuilt_discovery.get("confirmed_event_ids", [])
            if (ai_mode == "enabled" and _local_story_fallback_allowed(options, ai_notes) and
                    (str(ai_notes.get("status") or "").lower() != "available" or
                     not _final_director_response_is_valid(
                         ai_notes, allow_cached=bool(job.get("reuse_cached_director_notes") or
                                                    _is_narrative_character_edit(options))))):
                original_ai_notes = dict(ai_notes)
                ai_notes = _local_story_fallback(original_ai_notes)
                if options.get("edit_mode") == "cinematic_story":
                    options["_cinematic_story_local_selection"] = True
                report = _director_budget_report(job, options,
                                                 status="LOCAL_PLAN_AFTER_REBUILD",
                                                 source="ai-scene-selection")
                report["usable_edit_plan_status"] = "LOCAL_PLAN"
                report["director_validation_status"] = "FAIL"
                report["fallback_paid_ai_calls"] = report.get("new_paid_ai_calls", 0)
                report["fallback_paid_ai_cost_usd"] = report.get("new_paid_ai_calls_usd", 0.0)
                _json_write(_job_file(job, "director-budget-report.json"), report)
                _json_write(_job_file(job, "ai-scene-selection.json"), ai_notes)
                _json_write(_job_file(job, "ai-failure-report.json"), {
                    "version": "cinematic-ai-failure-local-plan-1",
                    "plan_source": "LOCAL_PLAN", "ai_failure": original_ai_notes,
                    "director_budget": report,
                    "note": "The saved provider response remains authoritative evidence; the local production planner continued without another request.",
                })
            # Keep the canonical index returned by _preplan_dialogue_context;
            # rereading the older bounded caption cache here would silently
            # discard the current Stage 6E.1 word set during a rebuild.
            dialogue = dialogue if (_is_character_edit(options) or
                                   _is_active_speaker_vertical_story(options) or
                                   options.get("edit_mode") == "cinematic_story") else []
            semantic_blocks = cinematic_stage6d.build_semantic_blocks(events, scenes, dialogue)
            if options.get("edit_mode") == "cinematic_story" and not _is_active_speaker_vertical_story(options):
                options["_cinematic_story_semantic_blocks"] = semantic_blocks
                if ai_mode == "disabled" or not _director_block_sequence(ai_notes, semantic_blocks).get("block_ids"):
                    options["_cinematic_story_local_selection"] = True
            if _is_active_speaker_vertical_story(options):
                options["_active_speaker_semantic_blocks"] = semantic_blocks
                options["_active_speaker_index"] = _ensure_active_speaker_index(
                    source, source_info, scenes, events, options, cancel=cancelled)
            if options.get("semantic_director_v3"):
                if _is_narrative_character_edit(options):
                    director_package = _build_narrative_director_input_package(
                        job, options, narrative_report, scenes, events)
                provenance = options.get("_stage6e_semantic_provenance") or cinematic_stage6e.semantic_provenance(
                    source_sha256=str((options.get("_speech_index_reference") or {}).get("metadata", {}).get("source_sha256") or ""),
                    asr_reference=options.get("_speech_index_reference"),
                    vad_reference=options.get("_speech_activity_map_reference"), scenes=scenes, events=events)
                ai_notes = _semantic_notes_for_current_inputs(ai_notes, semantic_blocks, provenance,
                                                              narrative_report, options, director_package)
            else:
                # Stable mode keeps its Stage 6C.5 Director policy, but its
                # dependent semantic blocks must still reflect the current
                # event/ASR input rather than a stale cached list.
                ai_notes["semantic_blocks"] = semantic_blocks
            full_source_semantic_cache = _write_full_source_semantic_cache(
                job, source_info, scenes, events, semantic_blocks, dialogue, options)
            _json_write(_job_file(job, "semantic-blocks.json"), {"version": cinematic_stage6d.SEMANTIC_VERSION,
                                                                  "semantic_scope": "selected_director_or_plan",
                                                                  "source_semantic_cache": full_source_semantic_cache,
                                                                  "blocks": ai_notes.get("semantic_blocks") or semantic_blocks,
                                                                  "dialogue_units": [unit for block in (ai_notes.get("semantic_blocks") or semantic_blocks)
                                                                                     for unit in (block.get("dialogue_units") or [])],
                                                                  "semantic_provenance": ai_notes.get("semantic_provenance")})
            _json_write(_job_file(job, "director-report.json"), {"version": "cinematic-director-6d", **ai_notes})
            reason = job.get("selection_reason") or "Saved local music and scene analysis reused."
            warnings = [x for x in (job.get("warnings") or [])
                        if "selected event sequence ended" not in str(x).lower()]
            plan, caption_result = _make_plan_with_dialogue_boundaries(
                source, source_info, scenes, options, music, music_analysis, reason, warnings,
                ai_notes, events, job, dialogue, cancel=cancelled, progress=planning_progress)
            if music:
                selected_with_segment = dict(music)
                selected_with_segment["segment"] = plan.get("music_segment")
                _update(job, selected_music={k: v for k, v in selected_with_segment.items() if k != "analysis"})
            _update(job, stage="Validating semantic plan", progress=0.63)
            _persist_plan_only_reports(job, plan, source_info["duration"])
            _ensure_renderable_plan(plan, source_info["duration"], music_path)
            _json_write(_job_file(job, "edit-plan.json"), plan)
            if options.get("edit_mode") == "cinematic_story" and isinstance(plan.get("semantic_blocks"), list):
                _json_write(_job_file(job, "semantic-blocks.json"), {
                    "version": cinematic_stage6d.SEMANTIC_VERSION,
                    "semantic_scope": "selected_plan",
                    "blocks": plan.get("semantic_blocks") or [],
                    "dialogue_units": [unit for block in (plan.get("semantic_blocks") or [])
                                       for unit in (block.get("dialogue_units") or [])],
                    "semantic_provenance": plan.get("semantic_provenance"),
                })
            license_meta = (music or {}).get("license") if music else {"status": "not_applicable", "reason": "Original Audio"}
            _json_write(_job_file(job, "license.json"), {"track_id": (music or {}).get("track_id", ""), "license": license_meta,
                                                             "attribution": (license_meta or {}).get("attribution", "")})
            _update(job, stage="Rendering rebuilt MP4", progress=0.68, warnings=warnings, selection_reason=reason)
            render_candidate = _job_file(job, f"result.candidate-{uuid.uuid4().hex}.mp4")
            metrics = render_plan(source, music_path, plan, options, render_candidate,
                                  captions_ass=_job_file(job, "captions.ass"), cancel=cancelled)
        elif job.get("repeat") and saved_plan_path.is_file() and saved_plan_compatible:
            _update(job, status="running", stage="Rendering saved edit plan", progress=0.55)
            plan = saved_plan
            caption_data = _json_read(_job_file(job, "captions-timeline.json"), {})
            stale_display = (options.get("caption_mode") != "off" and options.get("audio_mode") != "music_only" and
                             (not isinstance(caption_data, dict) or
                              caption_data.get("display_filter_version") != _caption_display_version(options) or
                              caption_data.get("render_policy", signature_captions.LEGACY) !=
                              _caption_render_metadata(plan, options)["render_policy"]))
            rebuild_captions = job.pop("rebuild_captions", False)
            saved_dialogue = plan.get("retained_dialogue_timeline") or {}
            if stale_display and not rebuild_captions and isinstance(caption_data, dict) and saved_dialogue.get("words"):
                # Refresh the display from the immutable saved words, not ASR.
                display_words = _clean_caption_display_words(
                    _caption_words_for_mode(saved_dialogue["words"], plan, options), options)
                ass = _build_story_caption_ass(display_words, plan, options)
                _job_file(job, "captions.ass").write_text(ass, encoding="utf-8")
                _write_captions_srt(_job_file(job, "captions.srt"), display_words)
                caption_data.update(words=display_words, display_filter_version=_caption_display_version(options),
                                    **_caption_render_metadata(plan, options))
                _json_write(_job_file(job, "captions-timeline.json"), caption_data)
                plan.setdefault("captions", {}).update(word_count=len(display_words),
                                                       **_caption_render_metadata(plan, options))
                _json_write(_job_file(job, "edit-plan.json"), plan)
            elif rebuild_captions or stale_display:
                _update(job, stage="Preparing captions", progress=0.60)
                caption_result = prepare_captions(job, source, plan, options, existing_words=[], cancel=cancelled)
                plan["captions"] = caption_result
                _json_write(_job_file(job, "edit-plan.json"), plan)
            selected = job.get("selected_music") or {}
            music_path = Path(selected["path"]) if selected.get("path") else None
            if music_path and not music_path.is_file() and selected.get("track_id") not in ("", "upload"):
                track = _library_track(selected["track_id"])
                music_path = _track_path(track)
            if music_path:
                verify_music_decode(music_path, cancel=cancelled)
            elif options["music_source"] != "original_audio":
                raise MusicRequired("Music is required for Auto, Library or Upload. The saved job has no selected music.")
            _persist_plan_only_reports(job, plan, source_info["duration"])
            _ensure_renderable_plan(plan, source_info["duration"], music_path)
            render_candidate = _job_file(job, f"result.candidate-{uuid.uuid4().hex}.mp4")
            metrics = render_plan(source, music_path, plan, options, render_candidate,
                                  captions_ass=_job_file(job, "captions.ass"), cancel=cancelled)
        else:
            if job.get("repeat") and saved_plan_path.is_file() and not saved_plan_compatible:
                _update(job, status="running", stage="Rebuilding outdated edit plan", progress=0.18,
                        warnings=["The saved plan was created by an older duration planner and was rebuilt before rendering."])
            # Music-first contract: the selected bytes and analyzed segment
            # exist before event interpretation or the director prompt.
            _update(job, status="running", stage="Selecting and analyzing music", progress=0.08)
            selected = job.get("selected_music") or {}
            music = None
            reason = job.get("selection_reason") or ""
            warnings = list(job.get("warnings") or [])
            if options["music_source"] != "original_audio":
                music_path = Path(str(selected.get("path") or ""))
                if not selected or not music_path.is_file():
                    raise MusicRequired("Music is required for Auto, Library or Upload. Choose a confirmed local track or upload music.")
                decoded = verify_music_decode(music_path, cancel=cancelled)
                music = {**selected, "path": str(music_path), "analysis": None, "sha256": decoded["sha256"]}
            music_analysis = (music or {}).get("analysis")
            if music and not music_analysis:
                cached_music = _json_read(_job_file(job, "music-analysis.json"), {})
                if isinstance(cached_music, dict) and cached_music.get("duration"):
                    music_analysis = cached_music
                else:
                    music_analysis = analyze_audio(Path(music["path"]))
                music["analysis"] = music_analysis
            if music_analysis:
                _json_write(_job_file(job, "music-analysis.json"), {"track_id": music.get("track_id"), **music_analysis})
            else:
                _json_write(_job_file(job, "music-analysis.json"), {"source": "original_audio", "reason": reason, "analysis": "NOT APPLICABLE"})
            _update(job, stage="Discovering bounded scenes", progress=0.24, warnings=warnings, selection_reason=reason,
                    selected_music={k: v for k, v in (music or selected or {}).items() if k != "analysis"})
            cached_scene_data = _json_read(_job_file(job, "scene-analysis.json"), {})
            cached_scenes = cached_scene_data.get("scenes") if isinstance(cached_scene_data, dict) else None
            cached_frames_ok = isinstance(cached_scenes, list) and bool(cached_scenes) and all(
                not scene.get("representative_frame") or (_job_file(job, str(scene["representative_frame"])).is_file()) or bool(scene.get("excluded"))
                for scene in cached_scenes)
            if cached_frames_ok:
                scenes = cached_scenes
                _update(job, stage="Reusing cached bounded scene analysis", progress=0.28)
            else:
                scenes = analyze_scenes(source, Path(job["dir"]), cancel=cancelled, progress=analysis_progress)
            dialogue = _read_existing_dialogue(job)
            dialogue = _preplan_dialogue_context(source, scenes, options, job, dialogue, cancel=cancelled)
            if options.get("edit_mode") == "cinematic_story":
                options["_cinematic_story_canonical_words"] = [dict(word) for word in dialogue if isinstance(word, dict)]
            story_dialogue_refreshed = options.pop("_story_dialogue_refreshed", False)
            if story_dialogue_refreshed:
                events = analyze_events(scenes, Path(job["dir"]), dialogue=dialogue, cancel=cancelled,
                                        progress=analysis_progress)
            cached_events_data = _json_read(_job_file(job, "event-analysis.json"), {})
            cached_events = cached_events_data.get("events") if isinstance(cached_events_data, dict) else None
            if (not story_dialogue_refreshed and job.get("reuse_cached_event_analysis") and
                    _cached_event_analysis_is_current(cached_events_data, job)):
                events = cached_events
                _update(job, stage="Reusing cached YuNet/event analysis", progress=0.34)
            else:
                events = analyze_events(scenes, Path(job["dir"]), dialogue=dialogue, cancel=cancelled,
                                        progress=analysis_progress)
            # Fresh Story jobs must search source speech before the AI candidate cap.
            # Do not silently change the request inputs of an already paid replay.
            full_story_search = (
                options.get("edit_mode") == "cinematic_story"
                and not any(job.get(key) for key in ("repeat", "recovery_local_only", "reuse_cached_dialogue",
                                                     "reuse_cached_director_notes", "resume_from_ai_stage",
                                                     "director_retry_only"))
                and ai_mode != "cached"
                and not any(_job_file(job, name).is_file()
                            for name in ("ai-request-discovery.json", "ai-request-director.json")))
            if _should_search_full_story_dialogue(options, job, source_info, dialogue,
                                                  full_story_search=full_story_search):
                _update(job, stage="Finding complete dialogue", progress=0.34)
                dialogue = _discover_full_source_dialogue(
                    source, Path(job["dir"]), source_info, options, existing=dialogue,
                    cancel=cancelled, progress=analysis_progress)
                if options.get("edit_mode") == "cinematic_story":
                    options["_cinematic_story_canonical_words"] = [dict(word) for word in dialogue if isinstance(word, dict)]
                events = analyze_events(scenes, Path(job["dir"]), dialogue=dialogue, cancel=cancelled,
                                        progress=analysis_progress)
            _write_analysis_provenance(job, scenes, events, dialogue)
            narrative_report = _prepare_stage6e_narrative_candidates(dialogue, scenes, events, options, Path(job["dir"]))
            options["_resolved_target_reference_shot_ids"] = _resolve_target_reference_shot_ids(scenes, options)
            if _is_character_edit(options) and options.get("_resolved_target_reference_shot_ids"):
                _update(job, stage="Global Character Discovery: preparing reference frames", progress=0.36)
            semantic_blocks = cinematic_stage6d.build_semantic_blocks(events, scenes, dialogue)
            if options.get("edit_mode") == "cinematic_story" and not _is_active_speaker_vertical_story(options):
                options["_cinematic_story_semantic_blocks"] = semantic_blocks
                if ai_mode == "disabled":
                    options["_cinematic_story_local_selection"] = True
            if _is_active_speaker_vertical_story(options):
                options["_active_speaker_semantic_blocks"] = semantic_blocks
                options["_active_speaker_index"] = _ensure_active_speaker_index(
                    source, source_info, scenes, events, options, cancel=cancelled)
            full_source_semantic_cache = _write_full_source_semantic_cache(
                job, source_info, scenes, events, semantic_blocks, dialogue, options)
            _json_write(_job_file(job, "semantic-blocks.json"), {"version": cinematic_stage6d.SEMANTIC_VERSION,
                                                                  "semantic_scope": (FULL_SOURCE_SEMANTIC_SCOPE
                                                                                     if full_source_semantic_cache.get("status") == "PASS"
                                                                                     else "unverified_plan_input"),
                                                                  "blocks": semantic_blocks,
                                                                  "dialogue_units": [unit for block in semantic_blocks
                                                                                     for unit in (block.get("dialogue_units") or [])]})
            _json_write(_job_file(job, "scene-analysis.json"), {"version": "cinematic-scenes-6c", "source": source.name, "scenes": scenes})
            if options.get("semantic_director_v3"):
                base_notes = job.get("cached_director_notes") if isinstance(job.get("cached_director_notes"), dict) else {}
                if _is_narrative_character_edit(options):
                    director_package = _build_narrative_director_input_package(job, options, narrative_report, scenes, events)
                    if base_notes:
                        _json_write(_job_file(job, "director-budget-report.json"),
                                    _director_budget_report(job, options, status="CACHED_RESPONSE_REUSED",
                                                             source=narrative_response_source or "source-bound-cache"))
                    if not base_notes:
                        allowed = bool(options.get("director_budget_permission") and
                                       float(options.get("director_budget_usd") or 0) > 0)
                        if not allowed:
                            report = _director_budget_report(job, options, status="BLOCKED_PENDING_PERMISSION")
                            _json_write(_job_file(job, "director-budget-report.json"), report)
                            message = (
                                "Narrative Director is blocked: no source-bound response is available and paid AI calls are disabled. "
                                "The source-backed Director input package and budget report were prepared; no provider request was made."
                            )
                            _json_write(_job_file(job, "error.json"), {
                                "kind": "director_response_required", "error": message,
                                "director_budget": report, "director_input_package": "director-input-package.json"})
                            _update(job, status="error", stage="Director response required", progress=0.95,
                                    error=message, repeat=False, finished_at=_now())
                            return
                        report = _director_budget_report(job, options, status="BLOCKED_BUDGET_CAPACITY")
                        configured_budget = float(options.get("director_budget_usd") or 0)
                        expected_max = report.get("max_expected_cost_usd")
                        if report.get("cost_estimate_status") != "AVAILABLE" or expected_max is None or float(expected_max) > configured_budget + 1e-9:
                            report["status"] = "BLOCKED_BUDGET_CAPACITY"
                            report["actual_usage_status"] = "NOT_RUN"
                            report["note"] = "No provider request was made; the full bounded maximum must fit the explicit budget before reservation."
                            _json_write(_job_file(job, "director-budget-report.json"), report)
                            message = (
                                "Narrative Director is blocked: the full bounded maximum does not fit the explicit budget. "
                                "No provider request was made. Increase the separately approved limit or use a cached response."
                            )
                            _json_write(_job_file(job, "error.json"), {
                                "kind": "director_budget_insufficient", "error": message,
                                "director_budget": report, "director_input_package": "director-input-package.json"})
                            _update(job, status="error", stage="Director budget insufficient", progress=0.95,
                                    error=message, repeat=False, finished_at=_now())
                            return
                        options["ai_budget_usd"] = float(options.get("director_budget_usd") or 0)
                        options["ai_image_billing_available"] = True
                        _json_write(_job_file(job, "director-budget-report.json"),
                                    _director_budget_report(job, options, status="LIVE_REQUEST_REQUESTED"))
                if (not base_notes and not isinstance(options.get("_cached_target_subject_reference"), dict)
                        and not isinstance(options.get("_cached_global_discovery"), dict)):
                    # Preserve the ordinary UI path for a fresh experimental
                    # job.  Existing budget/provider gates remain authoritative;
                    # the Stage 6E.3 evidence runner supplies cached notes and
                    # therefore never enters this branch.
                    base_notes = _ai_scene_notes(job, events, options, music_analysis=music_analysis,
                                                 music=music, dialogue=dialogue, cancel=cancelled)
                provenance = options.get("_stage6e_semantic_provenance") or cinematic_stage6e.semantic_provenance(
                    source_sha256=str((options.get("_speech_index_reference") or {}).get("metadata", {}).get("source_sha256") or ""),
                    asr_reference=options.get("_speech_index_reference"),
                    vad_reference=options.get("_speech_activity_map_reference"), scenes=scenes, events=events)
                ai_notes = _semantic_notes_for_current_inputs(base_notes, semantic_blocks, provenance,
                                                              narrative_report, options, director_package)
            elif job.get("reuse_cached_director_notes") and isinstance(job.get("cached_director_notes"), dict):
                ai_notes = dict(job["cached_director_notes"])
                # Rebind the cached Director order to the current source-backed
                # blocks after any event/ASR cache refresh; no new paid call is
                # made during a deterministic rerender.
                ai_notes["semantic_blocks"] = semantic_blocks
                ai_notes["director_sequence"] = _director_block_sequence(ai_notes, semantic_blocks)
            else:
                ai_notes = _ai_scene_notes(job, events, options, music_analysis=music_analysis, music=music,
                                           dialogue=dialogue, cancel=cancelled)
            local_plan_selected = False
            if ai_mode == "enabled" and _local_story_fallback_allowed(options, ai_notes) and (
                    str(ai_notes.get("status") or "").lower() != "available" or
                    not _final_director_response_is_valid(
                        ai_notes, allow_cached=bool(job.get("reuse_cached_director_notes") or
                                                   _is_narrative_character_edit(options)))):
                original_ai_notes = dict(ai_notes)
                if str(original_ai_notes.get("status") or "").lower() == "available":
                    original_ai_notes.setdefault("failure_kind", "FINAL_DIRECTOR_REQUIRED")
                    original_ai_notes.setdefault("error", "Final Director did not return a valid source-bound response; Discovery cannot replace it.")
                ai_notes = _local_story_fallback(original_ai_notes)
                if options.get("edit_mode") == "cinematic_story":
                    options["_cinematic_story_local_selection"] = True
                local_plan_selected = True
                report = _director_budget_report(job, options,
                                                 status="LOCAL_PLAN_AFTER_DIRECTOR_FAILURE",
                                                 source="ai-scene-selection")
                report["usable_edit_plan_status"] = "LOCAL_PLAN"
                report["director_validation_status"] = "FAIL"
                report["fallback_paid_ai_calls"] = report.get("new_paid_ai_calls", 0)
                report["fallback_paid_ai_cost_usd"] = report.get("new_paid_ai_calls_usd", 0.0)
                _json_write(_job_file(job, "director-budget-report.json"), report)
                _json_write(_job_file(job, "ai-failure-report.json"), {
                    "version": "cinematic-ai-failure-local-plan-1",
                    "plan_source": "LOCAL_PLAN", "ai_failure": original_ai_notes,
                    "director_budget": report,
                    "note": "The saved provider response remains authoritative evidence; the local production planner continued without another request.",
                })
            if (ai_mode == "enabled" and not local_plan_selected and str(ai_notes.get("status") or "").lower() != "available"
                    and _is_active_speaker_vertical_story(options)):
                proof = ((options.get("_active_speaker_index") or {}).get("progressive_search") or {}).get("verified_conversation")
                if isinstance(proof, dict) and proof.get("exact") and isinstance(proof.get("notes"), dict):
                    # An already-proven local conversation remains usable if
                    # the provider fails. Preserve actual AI outcome separately.
                    ai_notes = {**proof["notes"], "ai_failure_or_unavailable": ai_notes}
            if (ai_mode == "enabled" and not local_plan_selected and str(ai_notes.get("status") or "").lower() != "available"
                    and ai_notes.get("director_response_status") != "LOCAL_SOURCE_BOUND_CONVERSATION"):
                error_text = str(ai_notes.get("error") or "AI Director did not return a usable source-bound plan.")[:300]
                failure_kind = str(ai_notes.get("failure_kind") or "").upper()
                response_status = str(ai_notes.get("director_response_status") or "").upper()
                block_status = ("BLOCKED_PENDING_PERMISSION" if not options.get("director_budget_permission") else
                                "BLOCKED_BUDGET_CAPACITY" if "budget" in error_text.lower() else
                                "RESPONSE_VALIDATION_FAILED" if failure_kind in {"RESPONSE_VALIDATION", "RESPONSE_TRUNCATED"} or
                                response_status == "RESPONSE_VALIDATION_FAILED" else
                                "FINAL_DIRECTOR_REQUIRED" if failure_kind == "FINAL_DIRECTOR_REQUIRED" else "REQUEST_FAILED")
                _json_write(_job_file(job, "ai-scene-selection.json"), ai_notes)
                report = _director_budget_report(job, options, status=block_status, source="ai-scene-selection")
                request_artifacts = [name for name in ("ai-request-discovery.json", "ai-request-director.json")
                                     if _job_file(job, name).is_file()]
                report["request_artifacts"] = request_artifacts
                report["failure_kind"] = failure_kind or ("PROVIDER_REQUEST_FAILED" if block_status == "REQUEST_FAILED" else "")
                report["http_status"] = next(((_json_read(_job_file(job, name), {}) or {}).get("http_status")
                                               for name in request_artifacts
                                               if (_json_read(_job_file(job, name), {}) or {}).get("http_status") is not None), None)
                report["response_validation"] = ai_notes.get("response_summary") or {}
                _json_write(_job_file(job, "director-budget-report.json"), report)
                _json_write(_job_file(job, "director-report.json"), {"version": "cinematic-director-6d", **ai_notes})
                message = f"AI Director blocked: {error_text}"
                _json_write(_job_file(job, "error.json"), {"kind": "ai_director_blocked", "error": message,
                                                             "failure_kind": report["failure_kind"],
                                                             "http_status": report["http_status"],
                                                             "ai_failure": ai_notes, "director_budget": report})
                _update(job, status="error", stage="AI Director blocked", progress=None,
                        error=message, repeat=False, finished_at=_now())
                return
            if isinstance(ai_notes, dict) and ai_notes.get("status") == "available":
                ai_notes["ai_cache_key"] = _ai_cache_key(options)
            _json_write(_job_file(job, "ai-scene-selection.json"), ai_notes)
            if options.get("semantic_director_v3"):
                _json_write(_job_file(job, "semantic-blocks.json"), {
                    "version": cinematic_stage6d.SEMANTIC_VERSION,
                    "semantic_scope": "selected_director_or_plan",
                    "blocks": ai_notes.get("semantic_blocks") or semantic_blocks,
                    "dialogue_units": [unit for block in (ai_notes.get("semantic_blocks") or semantic_blocks)
                                       for unit in (block.get("dialogue_units") or [])],
                    "semantic_provenance": ai_notes.get("semantic_provenance"),
                })
            _json_write(_job_file(job, "director-report.json"), {"version": "cinematic-director-6d", **ai_notes})
            _update(job, stage="Building music-aligned edit plan", progress=0.48)
            plan, caption_result = _make_plan_with_dialogue_boundaries(
                source, source_info, scenes, options, music, music_analysis, reason, warnings,
                ai_notes, events, job, dialogue, cancel=cancelled, progress=planning_progress)
            if music:
                selected_with_segment = dict(music)
                selected_with_segment["segment"] = plan.get("music_segment")
                _update(job, selected_music={k: v for k, v in selected_with_segment.items() if k != "analysis"})
            _update(job, stage="Validating semantic plan", progress=0.63)
            _persist_plan_only_reports(job, plan, source_info["duration"])
            _ensure_renderable_plan(plan, source_info["duration"], Path(music["path"]) if music else None)
            _json_write(_job_file(job, "edit-plan.json"), plan)
            if options.get("edit_mode") == "cinematic_story" and isinstance(plan.get("semantic_blocks"), list):
                _json_write(_job_file(job, "semantic-blocks.json"), {
                    "version": cinematic_stage6d.SEMANTIC_VERSION,
                    "semantic_scope": "selected_plan",
                    "blocks": plan.get("semantic_blocks") or [],
                    "dialogue_units": [unit for block in (plan.get("semantic_blocks") or [])
                                       for unit in (block.get("dialogue_units") or [])],
                    "semantic_provenance": plan.get("semantic_provenance"),
                })
            license_meta = (music or {}).get("license") if music else {"status": "not_applicable", "reason": "Original Audio"}
            _json_write(_job_file(job, "license.json"), {"track_id": (music or {}).get("track_id", ""), "license": license_meta,
                                                             "attribution": (license_meta or {}).get("attribution", "")})
            _update(job, stage="Rendering MP4", progress=0.68)
            render_candidate = _job_file(job, f"result.candidate-{uuid.uuid4().hex}.mp4")
            metrics = render_plan(source, Path(music["path"]) if music else None, plan, options, render_candidate,
                                  captions_ass=_job_file(job, "captions.ass"), cancel=cancelled)
        _update(job, stage="Verifying decoded crop and foreground pixels", progress=0.84)
        gate = quality_gate(plan, render_candidate, _job_file(job, "captions-timeline.json"), _job_file(job, "captions.ass"))
        _json_write(_job_file(job, "quality-gate.json"), gate)
        _json_write(_job_file(job, "metrics.json"), {**metrics, "ai_usage": _json_read(_job_file(job, "ai-scene-selection.json"), {"status": "not_requested"}),
                                                        "quality_gate": gate})
        balance_retry = _adaptive_music_balance_retry(job, options, gate)
        if balance_retry:
            render_candidate.unlink(missing_ok=True)
            _update(job, stage="Rebalancing measured dialogue/music mix", progress=0.78)
            render_candidate = _job_file(job, f"result.candidate-{uuid.uuid4().hex}.mp4")
            metrics = render_plan(source, Path(music["path"]) if music else None, plan, options, render_candidate,
                                  captions_ass=_job_file(job, "captions.ass"), cancel=cancelled)
            _update(job, stage="Verifying decoded crop and foreground pixels", progress=0.84)
            gate = quality_gate(plan, render_candidate, _job_file(job, "captions-timeline.json"), _job_file(job, "captions.ass"))
            balance_retry["status"] = "PASS" if gate.get("technical_status") == "PASS" else "FAILED_QUALITY_GATE"
            _json_write(_job_file(job, "speech-music-balance-retry.json"), balance_retry)
            _json_write(_job_file(job, "quality-gate.json"), gate)
            _json_write(_job_file(job, "metrics.json"), {**metrics, "ai_usage": _json_read(_job_file(job, "ai-scene-selection.json"), {"status": "not_requested"}),
                                                            "quality_gate": gate})
        if gate.get("technical_status") != "PASS":
            reasons = ", ".join(gate.get("technical_errors") or gate.get("errors") or ["unknown mechanical failure"])
            message = f"Quality Gate failed: {reasons}"
            draft = _retain_playable_draft(job, render_candidate, gate)
            _json_write(_job_file(job, "error.json"), {"kind": "mechanical_quality_gate", "error": message,
                                                         "technical_errors": gate.get("technical_errors", []),
                                                         "artistic_warnings": gate.get("artistic_warnings", []),
                                                         "quality_gate": gate, "draft": draft})
            _update(job, status="error", stage="Quality gate failed", progress=0.95, error=message,
                    repeat=False, finished_at=_now())
            if not draft:
                render_candidate.unlink(missing_ok=True)
            render_candidate = None
            _storage_cleanup(job, "error")
            return
        previous_render = cinematic_recovery.publish_render(render_candidate, _job_file(job, "result.mp4"))
        if previous_render is not None:
            job["previous_render_path"] = previous_render.relative_to(Path(job["dir"])).as_posix()
        render_candidate = None
        _prepare_story_publication(job, plan, options, gate)
        _update(job, status="done", stage="Ready", progress=1.0, error="", repeat=False, finished_at=_now())
        _storage_cleanup(job, "success")
    except cinematic_stage6d.SearchCancelled:
        if render_candidate:
            render_candidate.unlink(missing_ok=True)
        _update(job, status="cancelled", stage="Cancelled", resource_status="CANCELLED",
                progress=job.get("progress", 0), error="Cancelled by you.", repeat=False,
                finished_at=_now())
        _storage_cleanup(job, "cancelled")
    except InsufficientSuitableFootage as e:
        if render_candidate:
            render_candidate.unlink(missing_ok=True)
        message = str(e)
        job["error"] = message
        diagnostics = e.diagnostics if isinstance(e.diagnostics, dict) else {}
        if isinstance(diagnostics.get("capacity_audit"), dict) and diagnostics.get("capacity_audit"):
            diagnostics["capacity_audit"]["provenance"] = {"scope": "current_failed_planner_run",
                                                             "source": "production_planner",
                                                             "text_error_not_used_as_capacity": True}
            _json_write(_job_file(job, "capacity-audit.json"), diagnostics["capacity_audit"])
        if isinstance(diagnostics.get("strict_vertical_preflight"), dict):
            _json_write(_job_file(job, "strict-vertical-preflight.json"), diagnostics["strict_vertical_preflight"])
        if isinstance(diagnostics.get("semantic_block_variants"), list):
            _json_write(_job_file(job, "semantic-block-capacity.json"), {
                "version": "stage6d-semantic-block-capacity-1",
                "variants": diagnostics["semantic_block_variants"],
                "source": "current_failed_planner_run"})
        if isinstance(diagnostics.get("plan_only_gate"), dict) and diagnostics.get("plan_only_gate"):
            _json_write(_job_file(job, "plan-only-gate.json"), diagnostics["plan_only_gate"])
        if isinstance(diagnostics.get("semantic_timeline"), dict) and diagnostics.get("semantic_timeline"):
            semantic_report = diagnostics["semantic_timeline"]
            _json_write(_job_file(job, "semantic-timeline-report.json"), semantic_report)
            if not isinstance(diagnostics.get("plan_only_gate"), dict):
                _json_write(_job_file(job, "plan-only-gate.json"), {
                    "version": "stage6d-plan-only-gate-1",
                    "status": "BLOCKED",
                    "errors": ["semantic_timeline_blocked"] + [str(value) for value in semantic_report.get("errors") or []],
                    "target_frames": semantic_report.get("target_frames"),
                    "total_frames": semantic_report.get("total_frames"),
                    "source_intervals": semantic_report.get("source_intervals") or [],
                    "full_dialogue_text": semantic_report.get("full_dialogue_text") or [],
                    "note": "FFmpeg render was not started because the semantic timeline did not pass.",
                })
        semantic_report = diagnostics.get("semantic_timeline") if isinstance(diagnostics.get("semantic_timeline"), dict) else {}
        search_limited = semantic_report.get("reachability_status") == "SEARCH_LIMIT_REACHED"
        recovery_report = diagnostics.get("dialogue_boundary_recovery") if isinstance(
            diagnostics.get("dialogue_boundary_recovery"), dict) else {}
        recovery_status = str(diagnostics.get("resource_status") or recovery_report.get("resource_status") or "")
        resource_status = "SEARCH_LIMIT_REACHED" if search_limited else recovery_status or "NOT_APPLICABLE"
        if resource_status != "NOT_APPLICABLE":
            job["resource_status"] = resource_status
        summary = _duration_summary(job, locals().get("plan") if isinstance(locals().get("plan"), dict) else {}, {})
        if not search_limited:
            summary["reason_key"] = "insufficient_scenes"
            summary["recommendation_key"] = "rebuild_timeline"
        error_payload = {"kind": ("search_limit_reached" if search_limited else
                                   "dialogue_boundary_recovery_blocked" if recovery_report else
                                   "insufficient_suitable_footage"), "error": message,
                                                     "requested_duration": options.get("duration"),
                                                     "duration_summary": summary,
                                                     "resource_status": resource_status,
                                                     "suggestion": "Choose a shorter edit or change the edit focus."}
        if recovery_report:
            error_payload["dialogue_boundary_recovery"] = recovery_report
        _json_write(_job_file(job, "error.json"), error_payload)
        _update(job, status="error", stage="Search limit reached" if search_limited else "Insufficient suitable footage", progress=0.95, error=message,
                repeat=False, finished_at=_now())
        _storage_cleanup(job, "error")
    except MusicRequired as e:
        if render_candidate:
            render_candidate.unlink(missing_ok=True)
        _update(job, status="music_required", stage="Music required", progress=0.0, error=str(e), repeat=False)
        _storage_cleanup(job, "error")
    except Cancelled:
        if render_candidate:
            render_candidate.unlink(missing_ok=True)
        _update(job, status="cancelled", stage="Cancelled", progress=job.get("progress", 0), error="Cancelled by you.", repeat=False)
        _storage_cleanup(job, "cancelled")
    except Exception as e:  # noqa: BLE001
        if render_candidate:
            render_candidate.unlink(missing_ok=True)
        _json_write(_job_file(job, "error.json"), {"error": str(e)[:1000]})
        _update(job, status="error", stage="Stopped", error=str(e)[:500], repeat=False)
        _storage_cleanup(job, "error")


def _worker():
    while True:
        jid = _queue.get()
        job = None
        try:
            job = _jobs.get(jid)
            if job and job.get("status") in {"queued", "running"}:
                with load.resource_scope(cancel=lambda: bool(job.get("cancel_requested"))) as admitted:
                    if admitted:
                        _hydrate_job(job)
                        with ctx.as_user(job["user"]):
                            _run_job(job)
                    elif job.get("status") == "queued":
                        _update(job, status="cancelled", stage="Cancelled", resource_status="CANCELLED",
                                error="Cancelled before the edit started.", repeat=False)
                        _storage_cleanup(job, "cancelled")
        except Exception as exc:  # noqa: BLE001
            if job:
                try:
                    message = str(exc)[:500]
                    _json_write(_job_file(job, "error.json"), {"kind": "worker_failure", "error": message})
                    _update(job, status="failed", stage="Failed", error=message, repeat=False, finished_at=_now())
                    _storage_cleanup(job, "error")
                except Exception:
                    pass
        finally:
            _queue.task_done()


def start():
    global _started
    if _started:
        return
    _started = True
    _load_all()
    threading.Thread(target=_worker, daemon=True, name="cinematic-edit-worker").start()
    # Acceptance/recovery hosts may inspect persisted jobs without resuming
    # every interrupted historical render. The default keeps the established
    # recovery behavior; the explicit local flag is fail-safe for a bounded
    # UI acceptance run and leaves those jobs queued on disk.
    if config.env("PEAKCUT_SKIP_CINEMATIC_RECOVERY") != "1":
        raw_ids = config.env("PEAKCUT_CINEMATIC_RECOVERY_IDS")
        recovery_ids = {item.strip() for item in raw_ids.split(",") if item.strip()} if raw_ids else set()
        for job in _all_jobs():
            if job.get("status") == "queued" and (not recovery_ids or job.get("id") in recovery_ids):
                _queue.put(job["id"])
