"""Prepare the PeakCut Editorial Intelligence V1 Millers pilot.

This command only reads existing source-bound caches and writes local preview
artifacts. It never runs ASR, renders media, reserves a budget, or calls AI.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio import ai_budget, cinematic_ai, editorial_intelligence


DEFAULT_JOB_DIR = Path("data/users/u_local/cinematic/cin-fe3a4e9cfefd42")
MODEL = "google/gemini-3.1-flash-lite"
OUTPUT_TOKENS = 768


CONCEPTS = [
    {
        "candidate_id": "editorial-c01-fake-family-confession",
        "title": "Семья, которой нет",
        "category": "Meme & Comedy",
        "unit_ids": ["dialogue-0815", "dialogue-0816", "dialogue-0817", "dialogue-0818", "dialogue-0819"],
        "hook_unit_id": "dialogue-0815",
        "payoff_unit_id": "dialogue-0818",
        "hook": "«Вы все умрёте» — мгновенная опасность, тут же перевёрнутая фразой «но вместе, как семья».",
        "setup": "Группа прячется после встречи с Пабло и пытается объяснить, кто они друг другу.",
        "development": "Дэвид сначала признаёт, что они не родственники и что он мелкий наркоторговец.",
        "payoff": "Он перечисляет абсурдные «семейные» роли: бездомная панк-дочь, сын-ботаник-девственник и жена-стриптизёрша.",
        "resolution": "Короткая сухая реакция «Спасибо, Дэвид. Класс. Мы никому не расскажем» закрывает сцену.",
        "why_watch": "Зритель сразу понимает опасность и остаётся ради нарастающего самоуничтожения легенды; панчлайн находится в последней крупной реплике, а не в середине.",
        "risk": "Русский ASR в отдельных словах шумный; перед рендером нужна визуальная и listening-проверка именно этих пяти единиц.",
        "editorial_hypothesis": {
            "hook_strength": 95, "payoff_strength": 95, "entertainment_value": 96,
            "narrative_clarity": 92, "pacing": 91, "economy_of_dialogue": 92,
        },
    },
    {
        "candidate_id": "editorial-c02-spider-bite",
        "title": "Гигантский паук и семейный бизнес",
        "category": "Meme & Comedy",
        "unit_ids": ["dialogue-0838", "dialogue-0863", "dialogue-0882", "dialogue-0883", "dialogue-0884"],
        "hook_unit_id": "dialogue-0838",
        "payoff_unit_id": "dialogue-0882",
        "hook": "«Он укусил меня за яйца!» — конфликт и реакция возникают в первой реплике.",
        "setup": "Семья пытается понять, почему Кенни кричит и почему им приходится останавливаться.",
        "development": "Позже Дэвид объясняет по телефону, что причиной стал гигантский паук, а не обычная задержка.",
        "payoff": "Отец раздражённо требует принести сына вместе с его «гигантскими яйцами», после чего обсуждает, оставить ли его в больнице.",
        "resolution": "Практическое решение превращается в абсурдный спор: «мы его не бросим — просто оставим здесь».",
        "why_watch": "Сильнейший мгновенный hook и повторный комический callback; монтаж держится на одной причинной линии, но требует аккуратного темпа из-за длинного source gap.",
        "risk": "Между исходным укуcом и callback большой разрыв источника; его нельзя выдавать за непрерывную сцену и нужно проверить, не ощущается ли монтаж рваным.",
        "editorial_hypothesis": {
            "hook_strength": 99, "payoff_strength": 94, "entertainment_value": 96,
            "narrative_clarity": 84, "pacing": 78, "economy_of_dialogue": 82,
        },
    },
    {
        "candidate_id": "editorial-c03-border-secondary-line",
        "title": "Улыбайтесь: вторичная проверка",
        "category": "Conflict & Unexpectedness",
        "unit_ids": ["dialogue-0448", "dialogue-0451", "dialogue-0455", "dialogue-0459", "dialogue-0460", "dialogue-0461"],
        "hook_unit_id": "dialogue-0448",
        "payoff_unit_id": "dialogue-0460",
        "hook": "«На вторую линию! Мы влипли» — проблема объявлена до объяснений и без искусственного вступления.",
        "setup": "Дэвид заставляет всех надеть шляпы, улыбаться и изображать обычную семью.",
        "development": "Пограничник задаёт прямой вопрос о контрабанде, а легенда начинает распадаться.",
        "payoff": "Инспектор требует запустить двигатель и вывести всех из фургона, включая ребёнка.",
        "resolution": "Попытка сохранить семейный фасад заканчивается приказом убрать ребёнка и выйти из машины.",
        "why_watch": "Это самый ясный конфликтный вариант: зритель видит план, проверку и немедленное осложнение без длинной экспозиции.",
        "risk": "Развязка — ситуация, а не punchline; комический эффект зависит от фактических лиц, реакции и звука, которые preview-план не доказывает.",
        "editorial_hypothesis": {
            "hook_strength": 92, "payoff_strength": 78, "entertainment_value": 84,
            "narrative_clarity": 94, "pacing": 88, "economy_of_dialogue": 91,
        },
    },
]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def complete_units(blocks):
    result = {}
    for block in blocks:
        if not isinstance(block, dict):
            continue
        event_id, block_id = block.get("source_event_id"), block.get("id")
        for unit in block.get("dialogue_units") or []:
            if not isinstance(unit, dict) or unit.get("complete") is not True or not unit.get("id"):
                continue
            row = {"id": unit["id"], "event_id": event_id, "block_id": block_id,
                   "start": unit.get("start"), "end": unit.get("end"),
                   "text": unit.get("text"), "complete": True,
                   "source_shot_ids": list(unit.get("source_shot_ids") or [])}
            previous = result.get(unit["id"])
            if previous is not None and previous != row:
                raise ValueError(f"conflicting canonical unit: {unit['id']}")
            result[unit["id"]] = row
    return result


def ledger_snapshot(job: dict, job_dir: Path):
    path = Path(str(job.get("ai_budget_ledger_path") or job_dir / "ai-budget-ledger.json"))
    ledger = read_json(path) if path.is_file() else {}
    budget = float(ledger.get("budget_usd") or job.get("options", {}).get("director_budget_usd") or 0.0)
    spent = float(ledger.get("spent_usd") or 0.0)
    reserved = float(ledger.get("reserved_usd") or 0.0)
    return {"path": str(path), "budget_usd": budget, "spent_usd": spent,
            "reserved_usd": reserved, "remaining_usd": round(budget - spent - reserved, 8),
            "attempt_count": len(ledger.get("attempts") or [])}


def build_artifact(job_dir: Path):
    job = read_json(job_dir / "job.json")
    source_sha = str(job.get("source_sha256") or "")
    source = job.get("source") or {}
    source_duration = float(source.get("duration") or 0.0)
    semantic = read_json(job_dir / "semantic-blocks-source.json")
    provenance = semantic.get("semantic_provenance") or {}
    cache = read_json(job_dir / "cache-reuse.json")
    if (semantic.get("source_sha256") != source_sha or not isinstance(provenance, dict) or
            provenance.get("source_sha256") != source_sha or
            cache.get("semantic_coverage") != "REUSED_FULL_SOURCE"):
        raise ValueError("full-source semantic cache provenance mismatch")
    units = complete_units(semantic.get("blocks") or [])
    expected_count = int(semantic.get("complete_unit_count") or 0)
    if len(units) != expected_count:
        raise ValueError(f"complete unit count mismatch: {len(units)} != {expected_count}")
    plans = [editorial_intelligence.prepare_preview_plan(spec, units,
                                                         source_sha256=source_sha,
                                                         source_duration=source_duration)
             for spec in CONCEPTS]
    request = editorial_intelligence.build_comparative_request(
        plans, source_sha256=source_sha, source_duration=source_duration, max_candidates=3)
    schema = request["schema"]
    prompt = request["prompt"]
    provider_prompt = ai_budget.transport_prompt(prompt, schema, "json_object")
    estimate = ai_budget.estimate_request(
        MODEL, prompt, OUTPUT_TOKENS, schema=schema, structured_mode="json_object",
        provider="openrouter")
    manifest = cinematic_ai.payload_manifest(provider_prompt)
    purpose = request["purpose"]
    request_key = ai_budget.BudgetLedger.request_key(provider_prompt, MODEL, purpose, multimodal=False)
    ledger = ledger_snapshot(job, job_dir)
    estimated = estimate.get("max_expected_usd")
    enough_budget = (estimate.get("status") == "AVAILABLE" and estimated is not None and
                     float(estimated) <= ledger["remaining_usd"] + 1e-9)
    artifact = {
        "version": editorial_intelligence.VERSION + "-pilot-preflight-1",
        "status": "READY_NOT_SENT" if enough_budget else "BLOCKED_BUDGET",
        "source_sha256": source_sha, "source_duration_seconds": source_duration,
        "job_id": job.get("id"), "job_dir_relative": "data/users/u_local/cinematic/" + job_dir.name,
        "source_cache": {"status": cache.get("status"), "semantic_coverage": cache.get("semantic_coverage"),
                         "source_job_id": cache.get("source_job_id"), "new_paid_ai_calls": 0},
        "canonical_index": {"status": "FULL_SOURCE_CANONICAL_DIALOGUE", "complete_unit_count": len(units),
                            "semantic_block_count": len(semantic.get("blocks") or []),
                            "asr_rerun": False},
        "plans": plans,
        "comparative_request": {
            "purpose": purpose, "model": MODEL, "output_token_limit": OUTPUT_TOKENS,
            "attempts": 1, "permission": "NOT_GRANTED", "requires_explicit_user_authorization": True,
            "paid_call_made": False, "provider_request_sent": False,
            "request_key": request_key, "prompt": prompt, "prompt_manifest": manifest,
            "schema": schema, "schema_sha256": request["schema_sha256"],
            "request_digest": request["request_digest"], "estimate": estimate,
        },
        "ledger": {**ledger, "budget_sufficient_for_one_attempt": enough_budget},
        "new_paid_ai_calls": 0, "new_paid_ai_cost_usd": 0.0,
        "rendered": False, "human_listening": "NOT_RUN", "artistic_acceptance": "NOT_RUN",
        "retention_measured": False,
    }
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, default=DEFAULT_JOB_DIR)
    args = parser.parse_args()
    job_dir = args.job_dir.resolve()
    artifact = build_artifact(job_dir)
    output = job_dir / "editorial-intelligence-preflight.json"
    output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plans_output = job_dir / "editorial-preview-plans.json"
    plans_output.write_text(json.dumps({"version": editorial_intelligence.VERSION,
                                        "source_sha256": artifact["source_sha256"],
                                        "plans": artifact["plans"]}, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    print(f"status={artifact['status']}")
    print(f"source_sha256={artifact['source_sha256']}")
    print(f"canonical_units={artifact['canonical_index']['complete_unit_count']}")
    print(f"comparative_prompt_bytes={artifact['comparative_request']['prompt_manifest']['prompt_bytes']}")
    print(f"comparative_serialized_bytes={artifact['comparative_request']['estimate'].get('serialized_request_bytes')}")
    print(f"comparative_max_expected_usd={artifact['comparative_request']['estimate'].get('max_expected_usd')}")
    print(f"new_paid_ai_calls={artifact['new_paid_ai_calls']}")
    for plan in artifact["plans"]:
        hypothesis = plan["editorial_hypothesis"]
        print(f"{plan['candidate_id']} duration={plan['planned_output_duration_seconds']:.3f}s "
              f"score={hypothesis.get('score')} hook_offset={plan['hook_offset_seconds']:.3f}s "
              f"payoff_offset={plan['payoff_offset_seconds']:.3f}s")
    print(f"wrote={output}")
    print(f"wrote={plans_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
