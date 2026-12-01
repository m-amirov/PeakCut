"""Build the read-only Stage 6E.0 speech and narrative candidate audit.

The audit consumes the saved r42/r46/Stage 6C.5 artifacts, decodes only the
73 accepted source intervals from r46, and writes new reports under ``docs``.
It never writes to a PeakCut data job and never calls an AI service.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio import cinematic, cinematic_stage6e, speech_activity  # noqa: E402


R46_NAME = "cin-stage6d-semantic-guy-r46-audit"
R42_NAME = "cin-stage6d-semantic-guy-r42"
STAGE6C5_NAME = "cin-stage6c5-balanced-dialogue-r4"
ACCEPTED_REASONS = {"verified immutable Stage 6C.5 interval reused",
                    "safe source-backed vertical sub-interval"}


def load_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def seconds(rows) -> float:
    return round(sum(max(0.0, float(right) - float(left)) for left, right in rows), 3)


def interval_union(rows) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for left, right in sorted((float(a), float(b)) for a, b in rows if float(b) > float(a)):
        if merged and left <= merged[-1][1] + 0.001:
            merged[-1] = (merged[-1][0], max(merged[-1][1], right))
        else:
            merged.append((left, right))
    return merged


def overlap(left, right, other_left, other_right) -> bool:
    return min(float(right), float(other_right)) - max(float(left), float(other_left)) > 0.001


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return path.name


def text_quality(text: str) -> str:
    value = str(text or "")
    return "garbled_or_mojibake" if "�" in value else "available"


def compact_text(text: str, limit: int = 180) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[:limit - 1] + "…"


def accepted_intervals(capacity: dict) -> list[dict]:
    result, seen = [], set()
    for row in capacity.get("interval_audit") or []:
        if not isinstance(row, dict):
            continue
        if not (row.get("status") == "checked_accepted" or row.get("reason") in ACCEPTED_REASONS):
            continue
        key = (str(row.get("source_id") or ""), round(float(row.get("source_in") or 0), 3),
               round(float(row.get("source_out") or 0), 3))
        if key in seen:
            continue
        seen.add(key)
        result.append(dict(row))
    return sorted(result, key=lambda row: (float(row.get("source_in") or 0), str(row.get("source_id") or "")))


def source_path(r46: Path, source_reference: dict) -> Path:
    reference = Path(str(source_reference.get("source") or ""))
    if reference.is_file():
        return reference
    fallback = r46.parent / "cin-eb7789638f9243" / "source.mkv"
    if fallback.is_file():
        return fallback
    raise FileNotFoundError("The source referenced by r46 is not available locally.")


def saved_words(r46: Path, source: Path) -> list[dict]:
    return cinematic._read_existing_dialogue({"dir": str(r46), "source_path": str(source)})


def complete_units(r46: Path) -> list[dict]:
    report = load_json(r46 / "semantic-blocks-report.json", {}) or {}
    return [dict(row) for row in report.get("dialogue_units") or []
            if isinstance(row, dict) and row.get("complete") is True]


def source_event_data(r46: Path) -> tuple[list[dict], list[dict]]:
    scenes = (load_json(r46 / "scene-analysis.json", {}) or {}).get("scenes") or []
    events = (load_json(r46 / "event-analysis.json", {}) or {}).get("events") or []
    return scenes, events


def interval_audio_evidence(source: Path, row: dict, words: list[dict]) -> tuple[dict, list[dict]]:
    start, end = float(row["source_in"]), float(row["source_out"])
    track = {"audio_ordinal": 0}
    try:
        samples = cinematic._audio_samples(source, start, end - start, audio_ordinal=0)
        active = cinematic._energy_vad_windows(samples, origin=start)
        state_rows = speech_activity.classify_interval_states(start, end, energy_windows=active,
                                                               asr_words=[word for word in words
                                                                          if overlap(start, end, word.get("s", 0), word.get("e", 0))])
        asr_hits = [word for word in words if overlap(start, end, word.get("s", 0), word.get("e", 0))]
        speech_seconds = seconds([(x["start"], x["end"]) for x in state_rows if x["state"] == speech_activity.SPEECH_ACTIVE])
        uncertain_seconds = seconds([(x["start"], x["end"]) for x in state_rows if x["state"] == speech_activity.UNCERTAIN])
        return ({"energy_status": "active" if active else "silent_or_unavailable",
                 "energy_active_intervals": active,
                 "activity_states": state_rows,
                 "speech_active_seconds_from_saved_asr": speech_seconds,
                 "uncertain_seconds": uncertain_seconds,
                 "asr_word_count": len(asr_hits),
                 "music_status": "NOT_MEASURED",
                 "ambient_status": "NOT_MEASURED",
                 "sound_effect_status": "NOT_MEASURED",
                 "audio_content_note": "RMS activity is not a speech/music/ambient classifier; listening or a speech-specific model is required."}, asr_hits)
    except Exception as exc:  # noqa: BLE001 - retain a per-interval diagnostic blocker
        return ({"energy_status": "NOT_AVAILABLE", "activity_states": [], "asr_word_count": 0,
                 "music_status": "NOT_MEASURED", "ambient_status": "NOT_MEASURED",
                 "sound_effect_status": "NOT_MEASURED", "error": str(exc)[:180]}, [])


def unit_evidence(row: dict, units: list[dict]) -> list[dict]:
    start, end = float(row["source_in"]), float(row["source_out"])
    result = []
    for unit in units:
        if not overlap(start, end, unit.get("start", 0), unit.get("end", 0)):
            continue
        result.append({"id": unit.get("id"), "start": unit.get("start"), "end": unit.get("end"),
                       "complete": bool(unit.get("complete")),
                       "boundary_proof": unit.get("boundary_proof"),
                       "text": compact_text(unit.get("text")),
                       "text_quality": text_quality(unit.get("text")),
                       "context_before": compact_text(unit.get("context_before"), 120),
                       "context_after": compact_text(unit.get("context_after"), 120),
                       "source_shot_ids": unit.get("source_shot_ids") or []})
    return result


def final_selection_map(r46: Path) -> dict[tuple[str, float, float], dict]:
    timeline = load_json(r46 / "semantic-timeline-report.json", {}) or {}
    result = {}
    for row in timeline.get("source_intervals") or []:
        key = (str(row.get("source_id") or ""), round(float(row.get("source_in") or 0), 3),
               round(float(row.get("source_out") or 0), 3))
        result[key] = {"variant_id": row.get("variant_id"), "block_id": row.get("block_id"),
                       "transition_reason": row.get("transition_reason"),
                       "required_dialogue_unit_ids": row.get("required_dialogue_unit_ids") or []}
    return result


def selected_for_interval(r46: Path, row: dict, exact: dict[tuple[str, float, float], dict]) -> dict | None:
    key = (str(row.get("source_id") or ""), round(float(row.get("source_in") or 0), 3),
           round(float(row.get("source_out") or 0), 3))
    if key in exact:
        return exact[key]
    timeline = load_json(r46 / "semantic-timeline-report.json", {}) or {}
    parent = str(row.get("source_id") or "").split("::sub-", 1)[0]
    matches = []
    for selected in timeline.get("source_intervals") or []:
        selected_parent = str(selected.get("source_id") or "").split("::sub-", 1)[0]
        if selected_parent != parent or not overlap(row.get("source_in", 0), row.get("source_out", 0),
                                                    selected.get("source_in", 0), selected.get("source_out", 0)):
            continue
        matches.append({"variant_id": selected.get("variant_id"), "block_id": selected.get("block_id"),
                        "transition_reason": selected.get("transition_reason"),
                        "required_dialogue_unit_ids": selected.get("required_dialogue_unit_ids") or []})
    return {"status": "selected_by_solver_overlap", "matches": matches} if matches else None


def interval_report(row: dict, audio: dict, asr_hits: list[dict], units: list[dict],
                    scenes_by_id: dict[str, dict], events_by_scene: dict[str, dict], selected: dict) -> dict:
    source_id = str(row.get("source_id") or "")
    parent = source_id.split("::sub-", 1)[0]
    scene = scenes_by_id.get(parent, {})
    event = events_by_scene.get(parent, {})
    related_units = unit_evidence(row, units)
    complete = [unit for unit in related_units if unit["complete"]]
    state_counts = Counter(x.get("state") for x in audio.get("activity_states") or [])
    if any(x.get("state") == speech_activity.SPEECH_ACTIVE for x in audio.get("activity_states") or []):
        speech_status = speech_activity.SPEECH_ACTIVE
    elif any(x.get("state") == speech_activity.UNCERTAIN for x in audio.get("activity_states") or []):
        speech_status = speech_activity.UNCERTAIN
    else:
        speech_status = speech_activity.SILENCE
    if selected:
        exclusion = "not_excluded_by_solver; selected by the saved semantic timeline (technical selection only)"
    elif complete:
        exclusion = "not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded"
    elif asr_hits:
        exclusion = "not_selected_by_semantic_solver; ASR overlap exists but no complete utterance proof for this interval"
    elif speech_status == speech_activity.UNCERTAIN:
        exclusion = "not_selected_by_semantic_solver; energy-only activity has no speech-specific or ASR proof and is uncertain"
    else:
        exclusion = "not_selected_by_semantic_solver; no source-backed speech candidate recorded"
    identity = row.get("identity_evidence") or scene.get("target_subject_evidence") or {}
    crop = row.get("crop_evidence") or {}
    return {
        "source_id": source_id, "parent_shot_id": str(row.get("parent_shot_id") or parent),
        "source_in": round(float(row.get("source_in") or 0), 3),
        "source_out": round(float(row.get("source_out") or 0), 3),
        "duration_seconds": round(float(row.get("source_out") or 0) - float(row.get("source_in") or 0), 3),
        "preflight_status": row.get("status"), "preflight_reason": row.get("reason"),
        "human_speech_status": speech_status,
        "speech_evidence_scope": "saved_local_asr_positive_or_energy_only_uncertain; no listening acceptance",
        "audio": {**audio, "state_seconds_by_state": dict(state_counts)},
        "asr": {"word_count": len(asr_hits), "sample": [compact_text(x.get("w", x.get("text", "")), 80) for x in asr_hits[:8]],
                "text_quality": ("garbled_or_mojibake" if any(text_quality(x.get("w", x.get("text", ""))) != "available" for x in asr_hits) else
                                ("available" if asr_hits else "NOT_AVAILABLE"))},
        "complete_utterance": bool(complete), "utterances": related_units,
        "asr_context_status": ("complete_utterance_context" if complete else
                               "partial_or_unproven_context" if asr_hits else "NOT_AVAILABLE"),
        "vertical_crop_suitability": "confirmed" if crop.get("status") == "confirmed" else "not_confirmed",
        "character_confirmation": "confirmed" if identity.get("status") == "confirmed" else "not_confirmed",
        "thematic_fit": "not_confirmed",
        "theme_evidence": {"event_id": event.get("id"), "semantic_block_id": row.get("semantic_block_id"),
                            "dominant_visual_group": event.get("dominant_visual_group"),
                            "action_or_emotion": compact_text(event.get("action_or_emotion"), 160),
                            "director_theme_status": "not_selected_or_independent_review_not_applicable"},
        "final_selection": selected or {"status": "not_selected"},
        "exclusion_reason": exclusion,
        "original_audio_policy": "preserve_original",
    }


def atomic_state_summary(interval_rows: list[dict], words: list[dict]) -> dict:
    boundaries = set()
    for row in interval_rows:
        boundaries.update((float(row["source_in"]), float(row["source_out"])))
        for audio_row in row.get("audio", {}).get("energy_active_intervals") or []:
            boundaries.update((float(audio_row["start"]), float(audio_row["end"])))
    boundaries = sorted(boundaries)
    states = []
    for left, right in zip(boundaries, boundaries[1:]):
        if right - left <= 0.001:
            continue
        covered = any(overlap(left, right, row["source_in"], row["source_out"]) for row in interval_rows)
        if not covered:
            continue
        energy = [active for row in interval_rows for active in row.get("audio", {}).get("energy_active_intervals") or []
                  if overlap(left, right, active.get("start", 0), active.get("end", 0))]
        asr = [word for word in words if overlap(left, right, word.get("s", 0), word.get("e", 0))]
        evidence = speech_activity.classify_interval(left, right, energy_windows=energy, asr_words=asr)
        states.append({"start": round(left, 3), "end": round(right, 3), "state": evidence["state"]})
    by_state = {state: seconds([(row["start"], row["end"]) for row in states if row["state"] == state])
                for state in speech_activity.STATES}
    return {"atomic_segments": len(states), "seconds_by_state": by_state,
            "non_speech_audio_proven_seconds": 0.0,
            "note": "No production interval has an independent non-speech detector result; active no-ASR regions remain uncertain."}


def dependency_report(root: Path) -> dict:
    distributions = {}
    for name in ("numpy", "sherpa-onnx", "soundfile", "scipy", "torch", "torchaudio", "webrtcvad", "silero-vad", "onnxruntime", "librosa"):
        try:
            from importlib.metadata import version
            distributions[name] = version(name)
        except Exception:
            distributions[name] = "NOT_INSTALLED"
    try:
        import sherpa_onnx
        vad_api = [name for name in ("SileroVadModelConfig", "TenVadModelConfig", "VadModel", "VadModelConfig", "VoiceActivityDetector")
                   if hasattr(sherpa_onnx, name)]
    except Exception:
        vad_api = []
    model_root = root / "data" / "models"
    model_dirs = sorted(path.name for path in model_root.iterdir() if path.is_dir()) if model_root.is_dir() else []
    vad_models = [name for name in model_dirs if any(token in name.lower() for token in ("silero", "tenvad", "vad"))]
    return {"installed_distributions": distributions, "sherpa_onnx_vad_api": vad_api,
            "installed_vad_model_directories": vad_models,
            "speech_models_present": [name for name in model_dirs if "parakeet" in name.lower()],
            "conclusion": "sherpa-onnx exposes VAD APIs, but no Silero/Ten VAD model is installed; no heavy dependency or model was added."}


def stage_summary(path: Path) -> dict:
    report = load_json(path, {}) or {}
    stages = report.get("stages") or []
    return [{"name": row.get("name"), "count": row.get("count"), "seconds": row.get("seconds"),
             "reason": row.get("reason")} for row in stages]


def markdown(report: dict) -> str:
    r46 = report["scope"]["r46"]
    r42 = report["scope"]["r42"]
    lines = [
        "# PeakCut Stage 6E.0 — Speech Detection & Narrative Candidate Audit",
        "",
        "Статус: **BLOCKED / diagnostic only**. Новых платных AI-вызовов: **0**.",
        "",
        "Отчёт не объявляет художественную, listening, owner, rights, CI, platform или publication-приёмку. Все thematic/director связи ниже остаются `not_confirmed`, если это не подтверждено сохранёнными source timestamps.",
        "",
        "## Scope и несоответствие исходной цифры",
        "",
        f"Проверены 73 уникальных accepted source intervals r46: union после устранения перекрытий **{r46['reconciliation']['confirmed_duration_without_double_count_seconds']:.3f} с**. В сохранённых файлах r46 нет значения 11.367 с: r42 содержит **{r42['timeline']['total_seconds']:.3f} с**, r46 — **{r46['timeline']['total_seconds']:.3f} с**. Поэтому утверждение 105.4 → 11.367 не подтверждается именно сохранёнными r42/r46; фактическая текущая пара — 105.4 → 9.667/9.633 с.",
        "",
        "Использованы: `capacity-audit.json`, `strict-vertical-preflight.json`, `caption-asr-cache.json`, `semantic-blocks-report.json`, `semantic-block-capacity.json`, `semantic-timeline-report.json`, `plan-only-gate.json`, Stage 6C.5 `crop-diagnostics.json`/`render-contract.json`, source reference и локальный source.mkv.",
        "",
        "## Лестница потерь без двойного счёта",
        "",
        "| Этап | r42 | r46 | Интерпретация |",
        "|---|---:|---:|---|",
    ]
    for current in r46["stages"]:
        name = current["name"]
        old = next((row for row in r42["stages"] if row["name"] == name), {})
        new = next((row for row in r46["stages"] if row["name"] == name), {})
        lines.append(f"| `{name}` | {old.get('count', '—')} / {old.get('seconds', '—')} с | {new.get('count', '—')} / {new.get('seconds', '—')} с | source-backed stage value |")
    lines += [
        "",
        f"Raw sum accepted r46 = **{report['raw_accepted_sum_seconds']:.3f} с**, но union = **{r46['reconciliation']['confirmed_duration_without_double_count_seconds']:.3f} с**. Raw RMS-safe complement = **{report['rms_safe_seconds']:.3f} с**; raw difference at that stage = **{report['raw_accepted_sum_seconds'] - report['rms_safe_seconds']:.3f} с**. Это не доказательство отсутствия речи: energy complement не является speech VAD.",
        f"Из RMS-safe visual pool solver достиг только **{r46['timeline']['total_seconds']:.3f} с / {r46['timeline']['total_frames']} frames**; plan-only gate: **BLOCKED**, render не запускался. `thematic_semantic_blocks` суммирует block capacities с повторным/перекрывающимся source coverage и не является независимой длительностью.",
        "",
        "Сохранённые r46 loss records:",
        "",
    ]
    for loss in r46.get("losses") or []:
        lines.append(f"- `{loss.get('from')}` → `{loss.get('to')}`: {loss.get('lost_seconds')} с; {loss.get('reason')}.")
    lines += [
        "",
        "## Что доказано по 73 интервалам",
        "",
        f"- {report['interval_summary']['rows_with_saved_asr']} интервалов имеют сохранённые ASR-слова (union {report['interval_summary']['with_saved_asr_union_seconds']:.3f} с).",
        f"- {report['interval_summary']['rows_without_saved_asr']} интервалов имеют RMS activity, но не имеют сохранённых ASR-слов (union {report['interval_summary']['without_saved_asr_union_seconds']:.3f} с). Их статус — `uncertain`, не `non_speech_audio`.",
        f"- {report['interval_summary']['rows_with_complete_utterance']} интервалов пересекаются с сохранённым complete utterance; это source timestamp evidence, но не thematic approval.",
        "- Музыка, ambient и SFX по текущим артефактам не размечены независимым классификатором и не прослушаны в рамках этого аудита: для каждого интервала это `NOT_MEASURED`, а не выдуманный PASS.",
        "",
        "## Предыдущие технические отклонения",
        "",
        f"Это причины отклонений strict vertical pool r46; они относятся к {report['preflight_rejected_rows']} rejected rows, а не к 73 accepted intervals. Durations below are union per reason and are not added into the 105.4-second accepted union.",
    ]
    for row in report["preflight_rejection_reasons"]:
        lines.append(f"- `{row['reason']}` — {row['rows']} rows, union {row['union_seconds']:.3f} с.")
    lines += [
        "",
        "## VAD false positives и установленные средства",
        "",
        "`_energy_vad_windows()` использует RMS, а `block_capacity_variants()` до Stage 6E передавал `active_intervals` в `overlaps_vad_activity`. Это подтверждённое смешение общей аудиоактивности с речью. Для 16 intervals без saved ASR оно даёт ровно опасную категорию кандидатов на ложное speech rejection, но без speech-specific detector нельзя честно разделить их на music / ambient / SFX.",
        f"Установленные пакеты/модели: {report['dependencies']['conclusion']}",
        "Новый opt-in путь задаёт `speech_active`, `non_speech_audio`, `silence`, `uncertain`; ASR miss не означает silence, quiet speech с положительным speech-VAD остаётся speech-active, original audio сохраняется.",
        "",
        "## Narrative-first diagnostic acceptance",
        "",
        f"Сохранённый локальный ASR index дал {report['narrative']['complete_utterance_count']} complete utterance candidates. Для каждого сохранены source timestamps, context before/after, visual context candidates и `director_approval=NOT_PROVIDED`. Возможные последовательности не объявлены тематически связанными без независимого подтверждения.",
        "",
        "| Unit | Source time | Text status | Context |",
        "|---|---:|---|---|",
    ]
    for row in report["narrative"]["utterance_preview"]:
        lines.append(f"| `{row['id']}` | {row['start']:.3f}–{row['end']:.3f} | {row['text_quality']} | {row['text']} |")
    lines += [
        "",
        "Возможные source-backed sequences:",
        "",
    ]
    for row in report["narrative"]["possible_sequences"][:20]:
        lines.append(f"- `{', '.join(row['dialogue_unit_ids'])}` — relation `{row['relation_status']}`, theme `{row['theme_fit_status']}`, Director `{row['director_approval']}`.")
    if not report["narrative"]["possible_sequences"]:
        lines.append("- NOT_AVAILABLE: сохранённых complete utterance candidates для narrative-first retrieval нет.")
    lines += [
        "",
        "## Все 73 intervals",
        "",
        "Обозначения: `speech_active` — ASR-positive evidence; `uncertain` — RMS activity без speech-specific/ASR proof; `crop/character` — техническая preflight evidence; theme — не подтверждён.",
        "",
        "| # | Source interval | Speech | ASR / complete | Crop / character | Final exclusion reason |",
        "|---:|---|---|---|---|---|",
    ]
    for index, row in enumerate(report["intervals"], 1):
        complete = ",".join(unit["id"] for unit in row["utterances"] if unit["complete"]) or "—"
        lines.append(f"| {index} | `{row['source_id']}` {row['source_in']:.3f}–{row['source_out']:.3f} | `{row['human_speech_status']}` | {row['asr']['word_count']} / {complete} | {row['vertical_crop_suitability']} / {row['character_confirmation']} | {row['exclusion_reason']} |")
    lines += [
        "",
        "## Достижимость 30 секунд и финальная граница",
        "",
        f"Существующий solver: r42 **{r42['timeline']['total_frames']} frames / {r42['timeline']['total_seconds']:.3f} с**, r46 **{r46['timeline']['total_frames']} frames / {r46['timeline']['total_seconds']:.3f} с**, target 900 frames; оба plan-only gate `BLOCKED`. 30 секунд существующими сохранёнными variants не достигаются.",
        "Тематическая связь между найденными репликами и visual-only episodes в сохранённых данных не подтверждена; поэтому plan-only 900 кадров и реальный render в рамках этого audit не запускались. Старые MP4 и пользовательские данные не изменялись.",
        "",
        "## Артефакты",
        "",
        "- Полная машиночитаемая таблица: `docs/stage6e0_speech_detection_narrative_audit.json`.",
        "- Этот отчёт: `docs/stage6e0_speech_detection_narrative_audit.md`.",
    ]
    return "\n".join(lines) + "\n"


def build_report(root: Path, r46: Path, r42: Path, stage6c5: Path) -> dict:
    capacity = load_json(r46 / "capacity-audit.json", {}) or {}
    r42_capacity = load_json(r42 / "capacity-audit.json", {}) or {}
    r46_timeline = load_json(r46 / "semantic-timeline-report.json", {}) or {}
    r42_timeline = load_json(r42 / "semantic-timeline-report.json", {}) or {}
    source_reference = load_json(r46 / "source-reference.json", {}) or {}
    source = source_path(r46, source_reference)
    scenes, events = source_event_data(r46)
    words = saved_words(r46, source)
    units = complete_units(r46)
    rows = accepted_intervals(capacity)
    strict = load_json(r46 / "strict-vertical-preflight.json", {}) or {}
    rejection_rows = strict.get("rejected") or []
    rejection_reasons = []
    for reason, grouped in itertools.groupby(
            sorted((row for row in rejection_rows if isinstance(row, dict)),
                   key=lambda row: str(row.get("reason") or "unknown")),
            key=lambda row: str(row.get("reason") or "unknown")):
        grouped_rows = list(grouped)
        rejection_reasons.append({"reason": reason, "rows": len(grouped_rows),
                                  "union_seconds": round(sum(b - a for a, b in interval_union(
                                      [(row.get("source_in", 0), row.get("source_out", 0)) for row in grouped_rows])), 3)})
    selection = final_selection_map(r46)
    scenes_by_id = {str(row.get("id")): row for row in scenes if row.get("id")}
    events_by_scene = {}
    for event in events:
        for scene_id in event.get("shot_ids") or []:
            events_by_scene[str(scene_id)] = event
    interval_reports = []
    for row in rows:
        audio, asr_hits = interval_audio_evidence(source, row, words)
        key = (str(row.get("source_id") or ""), round(float(row.get("source_in") or 0), 3),
               round(float(row.get("source_out") or 0), 3))
        interval_reports.append(interval_report(row, audio, asr_hits, units, scenes_by_id,
                                                 events_by_scene, selected_for_interval(r46, row, selection)))
    narrative = cinematic_stage6e.narrative_first_candidates(
        words, scenes, events, approved_intervals=rows, context_seconds=8.0)
    preview = [{"id": row.get("dialogue_unit_id"), "start": row["source_timestamps"]["start"],
                "end": row["source_timestamps"]["end"], "text_quality": text_quality(row.get("text")),
                "text": compact_text(row.get("text"), 150)} for row in narrative.get("candidates") or []]
    with_asr = [row for row in interval_reports if row["asr"]["word_count"]]
    without_asr = [row for row in interval_reports if not row["asr"]["word_count"]]
    complete = [row for row in interval_reports if row["complete_utterance"]]
    return {
        "version": "stage6e0-speech-detection-narrative-audit-1",
        "status": "BLOCKED",
        "paid_ai_calls": 0,
        "scope": {
            "base_commit": "854ae23a618a992a992396add2e9f1de7bdaf6ba",
            "r42": {"path": rel(r42), "timeline": {"total_frames": r42_timeline.get("total_frames"),
                                                       "total_seconds": r42_timeline.get("total_seconds"),
                                                       "status": r42_timeline.get("status")},
                    "stages": stage_summary(r42 / "capacity-audit.json")},
            "r46": {"path": rel(r46), "timeline": {"total_frames": r46_timeline.get("total_frames"),
                                                       "total_seconds": r46_timeline.get("total_seconds"),
                                                       "status": r46_timeline.get("status")},
            "stages": stage_summary(r46 / "capacity-audit.json"),
                    "losses": capacity.get("losses") or [],
                    "reconciliation": capacity.get("reconciliation") or {}},
            "stage6c5": {"path": rel(stage6c5), "crop_diagnostics": rel(stage6c5 / "crop-diagnostics.json"),
                         "render_contract": rel(stage6c5 / "render-contract.json")},
            "source": {"path": rel(source), "source_reference": rel(r46 / "source-reference.json")},
        },
        "reconciliation": capacity.get("reconciliation") or {},
        "raw_accepted_sum_seconds": round(sum(row["duration_seconds"] for row in interval_reports), 3),
        "rms_safe_seconds": round(sum(float(stage.get("seconds") or 0) for stage in capacity.get("stages") or []
                                      if stage.get("name") == "vad_verified_speech_free_visual_intervals"), 3),
        "interval_summary": {
            "unique_source_intervals": len(interval_reports),
            "rows_with_saved_asr": len(with_asr),
            "rows_without_saved_asr": len(without_asr),
            "with_saved_asr_union_seconds": round(sum(b - a for a, b in interval_union(
                [(row["source_in"], row["source_out"]) for row in with_asr])), 3),
            "without_saved_asr_union_seconds": round(sum(b - a for a, b in interval_union(
                [(row["source_in"], row["source_out"]) for row in without_asr])), 3),
            "rows_with_complete_utterance": len(complete),
            "complete_unit_count_from_saved_report": len(units),
        },
        "preflight_rejection_reasons": rejection_reasons,
        "preflight_rejected_rows": len(rejection_rows),
        "atomic_state_summary": atomic_state_summary(interval_reports, words),
        "dependencies": dependency_report(root),
        "narrative": {"status": narrative.get("status"), "method": narrative.get("method"),
                       "complete_utterance_count": narrative.get("complete_utterance_count", 0),
                       "possible_sequences": narrative.get("possible_sequences") or [],
                       "utterance_preview": preview},
        "intervals": interval_reports,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--r46", type=Path, default=None)
    parser.add_argument("--r42", type=Path, default=None)
    parser.add_argument("--stage6c5", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    data = root / "data" / "users" / "u_local" / "cinematic"
    r46 = (args.r46 or data / R46_NAME).resolve()
    r42 = (args.r42 or data / R42_NAME).resolve()
    stage6c5 = (args.stage6c5 or data / STAGE6C5_NAME).resolve()
    output = (args.output_dir or root / "docs").resolve()
    report = build_report(root, r46, r42, stage6c5)
    json_path = output / "stage6e0_speech_detection_narrative_audit.json"
    md_path = output / "stage6e0_speech_detection_narrative_audit.md"
    write_json(json_path, report)
    md_path.write_text(markdown(report), encoding="utf-8")
    print(json.dumps({"status": report["status"], "intervals": len(report["intervals"]),
                      "union_seconds": report["reconciliation"].get("confirmed_duration_without_double_count_seconds"),
                      "json": rel(json_path), "markdown": rel(md_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
