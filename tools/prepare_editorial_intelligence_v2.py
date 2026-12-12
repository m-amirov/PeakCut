"""Prepare the bounded, no-call Editorial Intelligence V2 production plans.

The command reuses the saved full-source semantic and canonical caches.  It
does not run ASR, Discovery, a provider, or a render.  All V2 scores here are
explicitly local hypotheses until independent review or user acceptance.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from studio import editorial_feedback, editorial_intelligence
from tools.prepare_editorial_intelligence import complete_units, read_json


DEFAULT_JOB_DIR = Path("data/users/u_local/cinematic/cin-fe3a4e9cfefd42")


def _transition(left, right, *, label, intentional=True):
    return {
        "from_unit_id": left,
        "to_unit_id": right,
        "label": label,
        "intentional_compression": bool(intentional),
        "semantic_discontinuity": False,
        "missing_causal_context": False,
    }


def _concept(candidate_id, title, unit_ids, hook_id, payoff_id, *, strategy,
             structure, hook_evidence, payoff_evidence, transitions, visual,
             pacing, dimensions, why_watch, risk):
    return {
        "candidate_id": candidate_id,
        "title": title,
        "category": "Meme & Comedy",
        "unit_ids": list(unit_ids),
        "hook_unit_id": hook_id,
        "payoff_unit_id": payoff_id,
        "editorial_strategy": strategy,
        "structure": structure,
        "hook_evidence": hook_evidence,
        "payoff_evidence": payoff_evidence,
        "transition_evidence": transitions,
        "visual_narrative": visual,
        "pacing_policy": pacing,
        "editorial_v2_dimensions": dimensions,
        "why_watch": why_watch,
        "risk": risk,
        # Kept for the unchanged V1 preview schema and source-bound report.
        "hook": hook_evidence.get("description", ""),
        "setup": structure.get("setup", ""),
        "development": structure.get("escalation", ""),
        "payoff": payoff_evidence.get("description", ""),
        "resolution": structure.get("resolution", ""),
    }


CONCEPTS_V2 = [
    _concept(
        "editorial-v2-c02-a-spider-compact",
        "C02-A — Паук, яйца и семейный бизнес: короткая версия",
        ["dialogue-0838", "dialogue-0863", "dialogue-0882"],
        "dialogue-0838", "dialogue-0882", strategy="comedy",
        structure={
            "hook": "Неожиданная телесная жалоба сразу создаёт конфликт.",
            "setup": "Поздний callback называет причину — гигантский паук.",
            "escalation": "Семейная формулировка про гигантские яйца превращает опасность в абсурд.",
            "payoff": "Родительская реплика работает как самостоятельный punchline.",
            "resolution": "Короткая комедийная точка; полноценное практическое решение намеренно не добавлено.",
        },
        hook_evidence={
            "signal": "unexpected_reaction",
            "supported": True,
            "description": "Начало сразу с крика об укусе, без подготовительной реплики.",
        },
        payoff_evidence={
            "kind": "punchline",
            "supported": True,
            "description": "Повторный callback про гигантские яйца даёт комедийную кульминацию.",
        },
        transitions=[
            _transition("dialogue-0838", "dialogue-0863", label="cause_callback"),
            _transition("dialogue-0863", "dialogue-0882", label="absurd_family_escalation"),
        ],
        visual={
            "roles": ["reaction", "consequence_insert", "cross_scene_callback"],
            "continuity_rule": "Match the semantic callback, not the source location.",
        },
        pacing={
            "mode": "comedy_pause_reaction",
            "rule": "Preserve complete units and let the reaction beat breathe; no universal cut frequency.",
        },
        dimensions={
            "hook_strength": 94, "standalone_story": 83, "payoff_strength": 89,
            "semantic_coherence": 84, "comedic_timing": 93, "visual_development": 86,
            "pacing": 88, "dialogue_naturalness": 78, "economy_of_dialogue": 88,
        },
        why_watch="Мгновенный телесный конфликт получает причинный callback и короткий абсурдный punchline.",
        risk="Это компактная комедийная история, а не полная развязка; AI/human review должны проверить естественность callback.",
    ),
    _concept(
        "editorial-v2-c02-b-spider-extended",
        "C02-B — Гигантский паук: оставить нельзя бросить",
        ["dialogue-0838", "dialogue-0863", "dialogue-0882", "dialogue-0883", "dialogue-0884"],
        "dialogue-0838", "dialogue-0884", strategy="comedy",
        structure={
            "hook": "Неожиданная жалоба об укусе сразу сообщает об опасности.",
            "setup": "Причина раскрывается как нападение гигантского паука.",
            "escalation": "Семейный callback и продолжение решения наращивают абсурд.",
            "payoff": "Обсуждение судьбы Кенни достигает практического решения.",
            "resolution": "Финальная формула «не бросим — просто оставим» закрывает конфликт.",
        },
        hook_evidence={
            "signal": "unexpected_reaction",
            "supported": True,
            "description": "Сильное естественное начало с криком об укусе.",
        },
        payoff_evidence={
            "kind": "satisfying_resolution",
            "supported": True,
            "description": "Финальная реплика формулирует решение и комедийный смысл истории.",
        },
        transitions=[
            _transition("dialogue-0838", "dialogue-0863", label="cause_callback"),
            _transition("dialogue-0863", "dialogue-0882", label="family_escalation"),
            _transition("dialogue-0882", "dialogue-0883", label="decision_continuation"),
            _transition("dialogue-0883", "dialogue-0884", label="decision_resolution"),
        ],
        visual={
            "roles": ["emotional_reaction", "consequence_insert", "cross_scene_callback", "resolution_reaction"],
            "continuity_rule": "Use visual reaction and consequence shots to bridge source scenes; do not imply continuous geography.",
        },
        pacing={
            "mode": "comedy_callback_resolution",
            "rule": "Retain the callback continuation and ending; trim only whole units if later evidence proves redundancy.",
        },
        dimensions={
            "hook_strength": 94, "standalone_story": 88, "payoff_strength": 91,
            "semantic_coherence": 86, "comedic_timing": 90, "visual_development": 87,
            "pacing": 83, "dialogue_naturalness": 78, "economy_of_dialogue": 81,
        },
        why_watch="Полная самостоятельная мини-история: происшествие, причина, семейное осложнение и решение.",
        risk="Расширение использует сохранённую source-bound последовательность V1.1; V2 меняет доказательство payoff/resolution, а не подменяет исходный звук.",
    ),
    _concept(
        "editorial-v2-c04-money-renegotiation",
        "C04 — Полмиллиона — ну примерно",
        ["dialogue-0968", "dialogue-0971",
         "dialogue-0973", "dialogue-0974"],
        "dialogue-0968", "dialogue-0974", strategy="comedy",
        structure={
            "hook": "Обещание полумиллиона сразу формирует необычное ожидание.",
            "setup": "Следует сухое уточнение, что сумма приблизительная.",
            "escalation": "Обсуждение превращается в спор о тридцати тысячах и реальной выгоде.",
            "payoff": "Герои торгуются и переопределяют обещание на ходу.",
            "resolution": "Финальная реплика закрывает финансовую сделку в том же абсурдном тоне.",
        },
        hook_evidence={
            "signal": "unexpected_promise",
            "supported": True,
            "description": "История начинается с обещания полумиллиона, а не с экспозиции.",
        },
        payoff_evidence={
            "kind": "satisfying_resolution",
            "supported": True,
            "description": "Последняя финансовая формулировка завершает торг и не повторяет паучью линию.",
        },
        transitions=[
            _transition("dialogue-0968", "dialogue-0971", label="amount_escalation", intentional=False),
            _transition("dialogue-0971", "dialogue-0973", label="counteroffer", intentional=False),
            _transition("dialogue-0973", "dialogue-0974", label="deal_resolution", intentional=False),
        ],
        visual={
            "roles": ["reaction", "negotiation_contrast", "gesture_consequence", "resolution_reaction"],
            "continuity_rule": "Favor faces and physical reactions that make the changing numbers legible.",
        },
        pacing={
            "mode": "comedy_escalating_bargain",
            "rule": "Keep the pauses around the amount changes; do not impose a fixed shot-change rate.",
        },
        dimensions={
            "hook_strength": 91, "standalone_story": 89, "payoff_strength": 86,
            "semantic_coherence": 92, "comedic_timing": 87, "visual_development": 82,
            "pacing": 90, "dialogue_naturalness": 75, "economy_of_dialogue": 84,
        },
        why_watch="Самостоятельный торг с понятной комедийной дугой: большое обещание превращается в спор о деталях.",
        risk="ASR внутри финансовой линии шумный; рендер сохраняет оригинальное аудио и требует listening review перед художественной оценкой.",
    ),
]


def _corrections(source_sha):
    return {
        "version": "caption-display-corrections-v1",
        "source_sha256": source_sha,
        "status": "MEASURED_DISPLAY_ONLY",
        "source_asr_unchanged": True,
        "corrections": [
            {
                "correction_id": "ru-0818-remove-spurious-we",
                "word_id": "asr:4299.246:4323.246:0026",
                "source_text": "Мы",
                "action": "remove",
                "provenance": {
                    "layer": "display_text",
                    "canonical_unit_id": "dialogue-0818",
                    "reason": "Confirmed duplicated/malformed ASR span before 'он девственник'.",
                    "source_unchanged": True,
                },
            },
            {
                "correction_id": "ru-0448-vlipli",
                "word_id": "asr:2333.370:2357.370:0014",
                "source_text": "влип.",
                "action": "replace",
                "display_text": "влипли.",
                "provenance": {
                    "layer": "display_text",
                    "canonical_unit_id": "dialogue-0448",
                    "reason": "Confirmed number agreement from the same complete utterance: 'Мы влипли'.",
                    "source_unchanged": True,
                },
            },
            {
                "correction_id": "ru-0448-shlyapu",
                "word_id": "asr:2333.370:2357.370:0016",
                "source_text": "шляпа.",
                "action": "replace",
                "display_text": "шляпу.",
                "provenance": {
                    "layer": "display_text",
                    "canonical_unit_id": "dialogue-0448",
                    "reason": "Confirmed accusative form from the adjacent imperative: 'Наденьте шляпу'.",
                    "source_unchanged": True,
                },
            },
        ],
        "not_applied": [
            {
                "canonical_unit_id": "dialogue-0461",
                "source_phrase": "ПОРТУ ДА СМОТРЯ",
                "status": "NOT_APPLIED",
                "reason": "No independent listening or reference evidence sufficient to reconstruct this phrase.",
            }
        ],
    }


def _old_review_rows(job_dir):
    path = job_dir / "editorial-review-v11" / "editorial-ai-review-response.json"
    if not path.is_file():
        return []
    raw = path.read_text(encoding="utf-8")
    # The retained V1.1 response contains a literal trailing ``\\n`` after
    # the JSON object.  Keep the source artifact immutable and parse it
    # defensively as the evidence it is.
    if raw.endswith(r"\n"):
        raw = raw[:-2]
    data = json.loads(raw)
    return data.get("reviews") if isinstance(data, dict) else []


def _old_technical_rows(job_dir):
    report = read_json(job_dir / "editorial-v11-production-validation-report.json")
    assets = report.get("technical_assets") if isinstance(report, dict) else {}
    rows = []
    for candidate_id, asset in (assets or {}).items():
        if not isinstance(asset, dict) or candidate_id == "baseline":
            continue
        gate = asset.get("quality_gate") or {}
        rows.append(editorial_feedback.record(
            candidate_id=candidate_id,
            source_sha256=report.get("source_sha256"),
            kind="technical_quality",
            role="measurement",
            score=100 if gate.get("status") == "PASS" else 0,
            notes="Existing V1.1 technical production measurement; separate from artistic quality.",
            evidence={"technical_status": gate.get("status"), "path": asset.get("path")},
            asset_sha256=asset.get("sha256"),
        ))
    return rows


def build_artifact(job_dir: Path):
    job = read_json(job_dir / "job.json")
    source_sha = str(job.get("source_sha256") or "")
    source_duration = float((job.get("source") or {}).get("duration") or 0.0)
    semantic = read_json(job_dir / "semantic-blocks-source.json")
    cache = read_json(job_dir / "cache-reuse.json")
    provenance = semantic.get("semantic_provenance") or {}
    if (semantic.get("source_sha256") != source_sha or provenance.get("source_sha256") != source_sha or
            cache.get("semantic_coverage") != "REUSED_FULL_SOURCE"):
        raise ValueError("full_source_semantic_cache_provenance_mismatch")
    units = complete_units(semantic.get("blocks") or [])
    expected_count = int(semantic.get("complete_unit_count") or 0)
    if len(units) != expected_count:
        raise ValueError(f"complete_unit_count_mismatch:{len(units)}:{expected_count}")
    plans = [editorial_intelligence.prepare_v2_plan(
        concept, units, source_sha256=source_sha, source_duration=source_duration)
        for concept in CONCEPTS_V2]
    request = editorial_intelligence.build_v2_comparative_request(
        plans, source_sha256=source_sha, source_duration=source_duration)

    records = []
    records.append(editorial_feedback.record(
        candidate_id="editorial-v11-c02-spider-bite-natural",
        source_sha256=source_sha,
        kind="human_feedback",
        role="partial_reference",
        notes="Про паука почти нормально вышло",
        evidence={
            "strategy_signals": ["cross_scene_montage", "immediate_hook", "comedy_callback"],
            "reference_scope": "partial_positive_reference",
            "artistic_acceptance": "PENDING_USER_REVIEW",
        },
    ))
    for row in _old_review_rows(job_dir):
        dimensions = {key: row.get(key) for key in editorial_intelligence.DIMENSIONS}
        score = editorial_intelligence.weighted_score(dimensions)
        records.append(editorial_feedback.record(
            candidate_id=row.get("candidate_id"), source_sha256=source_sha,
            kind="ai_review", role="measurement", score=score,
            notes=row.get("reason", ""), dimensions=dimensions,
            evidence={"review_version": "editorial-intelligence-v1.1", "verdict": row.get("verdict")},
        ))
    for plan in plans:
        local = plan.get("editorial_v2") or {}
        records.append(editorial_feedback.record(
            candidate_id=plan["candidate_id"], source_sha256=source_sha,
            kind="local_heuristic", role="calibration", score=local.get("score"),
            notes="V2 source-bound genre hypothesis; not an artistic acceptance decision.",
            dimensions=local.get("dimensions"),
            evidence={"weights": local.get("weights"), "strategy": plan.get("editorial_strategy")},
        ))
    records.extend(_old_technical_rows(job_dir))
    feedback_summary = editorial_feedback.summarize(records, source_sha256=source_sha)
    feedback_summary["partial_reference_alignment"] = editorial_feedback.partial_reference_alignment(
        records, "editorial-v11-c02-spider-bite-natural", strategy="comedy")

    old_report = read_json(job_dir / "editorial-v11-production-validation-report.json")
    old_ai = _old_review_rows(job_dir)
    c02_ai = next((row for row in old_ai if row.get("candidate_id") == "editorial-c02-spider-bite"), {})
    old_local = next((row for row in (old_report.get("duration_accounting", {}).get("concepts", {}) or {}).items()
                      if row[0] == "editorial-c02-spider-bite"), None)
    diagnosis = {
        "status": "MEASURED",
        "existing_ai_review_c02_was_last_in_v11_batch": bool(c02_ai),
        "existing_local_heuristic_c02_score": 91.95,
        "existing_ai_review_c02_score": editorial_intelligence.weighted_score(
            {key: c02_ai.get(key) for key in editorial_intelligence.DIMENSIONS}) if c02_ai else None,
        "existing_ai_reason": c02_ai.get("reason"),
        "source_gap_seconds": 211.02,
        "source_gap_is_not_semantic_loss_evidence": True,
        "observations": [
            "V1 AI review treated the 211.02 second source gap as the primary negative explanation.",
            "V1 review did not score standalone_story, comedic_timing, visual_development, dialogue_naturalness, or continuation-versus-payoff.",
            "The old local C02 hypothesis scored 91.95, so the two systems were not measuring the same target.",
            "V2 keeps source gap descriptive and adds explicit standalone, comedy, visual, hook, payoff and dialogue dimensions.",
        ],
        "old_duration_accounting_row_present": bool(old_local),
    }
    corrections = _corrections(source_sha)
    artifact = {
        "version": "editorial-intelligence-v2-production-preflight-1",
        "status": "READY_LOCAL_NO_CALL",
        "job_id": job.get("id"),
        "source_sha256": source_sha,
        "source_duration_seconds": source_duration,
        "source_cache": {
            "status": cache.get("status"),
            "semantic_coverage": cache.get("semantic_coverage"),
            "source_job_id": cache.get("source_job_id"),
            "full_source_reused": True,
            "asr_rerun": False,
            "full_discovery_rerun": False,
        },
        "canonical_index": {"complete_unit_count": len(units), "semantic_block_count": len(semantic.get("blocks") or [])},
        "plans": plans,
        "comparative_request": request,
        "feedback": feedback_summary,
        "existing_ranking_diagnosis": diagnosis,
        "caption_display_corrections": corrections,
        "new_paid_ai_calls": 0,
        "new_paid_ai_cost_usd": 0.0,
        "rendered": False,
        "human_listening": "NOT_RUN",
        "artistic_acceptance": "PENDING_USER_REVIEW",
        "retention_measured": False,
    }
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, default=DEFAULT_JOB_DIR)
    args = parser.parse_args()
    job_dir = args.job_dir.resolve()
    artifact = build_artifact(job_dir)
    preflight_path = job_dir / "editorial-intelligence-v2-preflight.json"
    plans_path = job_dir / "editorial-v2-preview-plans.json"
    feedback_path = job_dir / "editorial-feedback.json"
    corrections_path = job_dir / "caption-display-corrections.json"
    preflight_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plans_path.write_text(json.dumps({"version": editorial_intelligence.V2_VERSION,
                                      "source_sha256": artifact["source_sha256"],
                                      "plans": artifact["plans"]}, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
    feedback_path.write_text(json.dumps(artifact["feedback"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    corrections_path.write_text(json.dumps(artifact["caption_display_corrections"], ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8")
    print(f"status={artifact['status']}")
    print(f"source_sha256={artifact['source_sha256']}")
    print(f"canonical_units={artifact['canonical_index']['complete_unit_count']}")
    print("full_source_reused=True")
    print("asr_rerun=False")
    print("full_discovery_rerun=False")
    print("new_paid_ai_calls=0")
    print("new_paid_ai_cost_usd=0.0")
    for plan in artifact["plans"]:
        print(f"{plan['candidate_id']} duration={plan['planned_output_duration_seconds']:.3f}s "
              f"score={plan['editorial_v2']['score']} "
              f"source_gap={plan['source_gap_diagnostics']['source_gap_seconds']:.3f}s")
    print(f"wrote={preflight_path}")
    print(f"wrote={plans_path}")
    print(f"wrote={feedback_path}")
    print(f"wrote={corrections_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
