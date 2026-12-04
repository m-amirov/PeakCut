"""AI request, billing and local replay boundary for Cinematic jobs.

This module deliberately owns no planning or rendering.  It records the
request manifest, reserves/settles the existing ledger, and can replay only a
source-bound settled response during local recovery.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import ai_budget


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


def _artifact_path(job: dict, purpose: str) -> Path:
    label = str(purpose or "request").lower()
    if "discovery" in label or "semantic montage" in label:
        name = "ai-request-discovery.json"
    elif "director" in label or "semantic plan" in label:
        name = "ai-request-director.json"
    else:
        name = "ai-request.json"
    return Path(job["dir"]) / name


def payload_manifest(prompt: str, images=None, audio=None) -> dict:
    image_rows = []
    for index, item in enumerate(images or []):
        try:
            raw, mime = item
            data = bytes(raw)
        except (TypeError, ValueError):
            continue
        image_rows.append({"index": index, "sha256": hashlib.sha256(data).hexdigest(),
                           "bytes": len(data), "mime_type": str(mime or "")})
    audio_row = None
    if audio:
        try:
            raw, mime = audio
            data = bytes(raw)
            audio_row = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                         "mime_type": str(mime or "")}
        except (TypeError, ValueError):
            audio_row = {"status": "UNREADABLE"}
    encoded = str(prompt).encode("utf-8")
    return {"prompt_sha256": hashlib.sha256(encoded).hexdigest(), "prompt_bytes": len(encoded),
            "image_count": len(image_rows), "images": image_rows, "audio": audio_row}


def write_request_artifact(job: dict, purpose: str, payload: dict):
    try:
        _json_write(_artifact_path(job, purpose), payload)
    except OSError:
        # Diagnostics must not turn a bounded request into an unaccounted call.
        pass


def replay_paid_response(job: dict, prompt: str, *, purpose: str, model: str,
                         schema=None, images=None, audio=None, audit=None,
                         structured_mode: str = "auto"):
    """Read an already settled response without a reservation or provider call."""
    from . import ai as ai_layer

    provider_prompt = str(prompt)
    if str(structured_mode or "auto") == "json_object":
        provider_prompt = ai_layer._json_object_prompt(provider_prompt, schema or {})
    payload = payload_manifest(provider_prompt, images, audio)
    schema_hash = hashlib.sha256(json.dumps(schema or {}, ensure_ascii=False,
                                               sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    ledger_path = Path(str(job.get("ai_budget_ledger_path") or (Path(job["dir"]) / "ai-budget-ledger.json")))
    ledger = _json_read(ledger_path, {})
    ledger_attempts = ledger.get("attempts", []) if isinstance(ledger, dict) else []
    current = _artifact_path(job, purpose)
    history = current.parent / "recovery-history"
    paths = [current, *sorted(history.glob("*/" + current.name), reverse=True)]
    for path in paths:
        manifest = _json_read(path, {})
        if not isinstance(manifest, dict):
            continue
        if (manifest.get("status") != "SUCCESS" or manifest.get("paid_call_made") is not True
                or manifest.get("purpose") != purpose or manifest.get("model") != model
                or manifest.get("payload") != payload):
            continue
        if manifest.get("source_sha256") and manifest.get("source_sha256") != job.get("source_sha256"):
            continue
        transport = manifest.get("transport") or {}
        if (not isinstance(transport, dict) or transport.get("mode") != str(structured_mode or "auto")
                or transport.get("schema_sha256") != schema_hash):
            continue
        digest = manifest.get("response_hash")
        request_key = ai_budget.BudgetLedger.request_key(
            provider_prompt, model, manifest.get("ledger_purpose") or purpose, multimodal=bool(images or audio))
        if not digest or manifest.get("request_key") != request_key or not manifest.get("reservation_id"):
            continue
        if not any(isinstance(row, dict) and row.get("status") == "success"
                   and row.get("reservation_id") == manifest.get("reservation_id")
                   and row.get("request_key") == request_key and row.get("model") == model
                   and row.get("response_hash") == digest for row in ledger_attempts):
            continue
        response = manifest.get("response")
        if "response" not in manifest:
            saved_audit = manifest.get("audit") or {}
            if not isinstance(saved_audit, dict):
                continue
            raw = saved_audit.get("raw_response_text")
            if (not isinstance(raw, str) or not raw
                    or hashlib.sha256(raw.encode("utf-8")).hexdigest() != saved_audit.get("raw_response_sha256")):
                continue
            try:
                response = json.loads(raw)
            except ValueError:
                response = None
            if ai_budget.response_hash(response) != digest:
                try:
                    response = ai_layer._parse(raw)
                except (ValueError, ai_layer.AIError):
                    continue
        if ai_budget.response_hash(response) != digest:
            continue
        if audit is not None:
            audit.update(replayed=True, input_tokens=0, output_tokens=0, tokens=0,
                         response_hash=digest, provider_cost_usd=0.0,
                         checkpoint=str(path.relative_to(current.parent)))
        return response, model, 0
    raise ai_budget.BudgetBlocked(
        "Local recovery: no matching settled AI response checkpoint for " + purpose +
        "; no provider request was made.")


def ask_with_budget(job: dict, options: dict, prompt: str, *, purpose: str,
                    model: str, schema: dict | None = None, images=None,
                    audio=None, timeout=None, temperature=0.4, cheap=False,
                    audit=None, estimated_cost_usd: float | None = None,
                    attempts: int = 1, output_token_limit: int | None = None,
                    max_input_tokens: int | None = None,
                    structured_mode: str = "auto"):
    """Replay local recovery, or call the provider after a persistent reservation."""
    if job.get("recovery_local_only"):
        return replay_paid_response(job, prompt, purpose=purpose, model=model, schema=schema,
                                    images=images, audio=audio, audit=audit,
                                    structured_mode=structured_mode)
    from . import brain
    budget = options.get("ai_budget_usd")
    if budget is None:
        return brain.ask_ai(prompt, schema, purpose=purpose, timeout=timeout, audio=audio,
                            temperature=temperature, cheap=cheap, images=images, audit=audit,
                            model_override=model, structured_mode=structured_mode)
    limit = int(output_token_limit or options.get("ai_output_token_limit") or 2048)
    multimodal = bool(images or audio)
    ledger_purpose = purpose
    if job.get("resume_from_ai_stage"):
        ledger_purpose = f"{purpose} retry-{int(job.get('recovery_attempt') or 1)}"
    from . import ai as ai_layer
    provider_prompt = str(prompt)
    if str(structured_mode or "auto") == "json_object":
        provider_prompt = ai_layer._json_object_prompt(provider_prompt, schema or {})
    key = ai_budget.BudgetLedger.request_key(provider_prompt, model, ledger_purpose, multimodal=multimodal)
    ledger_path = Path(str(job.get("ai_budget_ledger_path") or (Path(job["dir"]) / "ai-budget-ledger.json")))
    ledger = ai_budget.BudgetLedger(ledger_path, float(budget), limit)
    image_bound = ai_budget.IMAGE_TOKENS_PER_IMAGE if images else None
    estimate = ai_budget.estimate_request(model, provider_prompt, limit,
                                          image_count=len(images or []), audio_count=1 if audio else 0,
                                          retry_attempts=max(1, int(attempts or 1)),
                                          image_tokens_per_image=image_bound,
                                          max_input_tokens=max_input_tokens)
    if estimated_cost_usd is not None:
        estimate["max_expected_usd"] = float(estimated_cost_usd)
    schema_json = json.dumps(schema or {}, ensure_ascii=False, sort_keys=True)
    transport = {"mode": str(structured_mode or "auto"), "schema_bytes": len(schema_json.encode("utf-8")),
                 "schema_sha256": hashlib.sha256(json.dumps(schema or {}, ensure_ascii=False,
                                                              sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()}
    try:
        transport.update({"provider": ai_layer.provider(), "base_url": ai_layer.base_url()})
    except Exception:  # provider diagnostics must not block a request manifest
        transport.update({"provider": "UNKNOWN", "base_url": "UNKNOWN"})
    artifact = {"version": "peakcut-ai-request-1", "purpose": purpose, "ledger_purpose": ledger_purpose,
                "attempt_kind": "explicit_retry" if job.get("resume_from_ai_stage") else "initial",
                "model": model, "budget_usd": round(float(budget), 8), "output_token_limit": limit,
                "payload": payload_manifest(provider_prompt, images, audio), "transport": transport,
                "estimate": estimate, "status": "PENDING_RESERVATION", "paid_call_made": False}
    write_request_artifact(job, purpose, artifact)
    if estimate.get("status") != "AVAILABLE":
        artifact.update(status="BLOCKED", block_reason=estimate.get("reason", "cost_estimate_unavailable"))
        write_request_artifact(job, purpose, artifact)
        ledger.reserve(request_key=key, purpose=ledger_purpose, model=model, estimated_cost_usd=None,
                       input_tokens=estimate.get("input_tokens"), output_tokens=limit, multimodal=multimodal,
                       image_billing_available=False)
    try:
        reservation = ledger.reserve(request_key=key, purpose=ledger_purpose, model=model,
                                     estimated_cost_usd=estimate.get("max_expected_usd"),
                                     input_tokens=estimate.get("input_tokens"), output_tokens=limit,
                                     multimodal=multimodal,
                                     image_billing_available=bool(not multimodal or estimate.get("status") == "AVAILABLE"))
    except Exception as exc:
        artifact.update(status="BLOCKED", block_reason=str(exc)[:240])
        write_request_artifact(job, purpose, artifact)
        raise
    if reservation.get("status") == "cached":
        artifact.update(status="CACHED", paid_call_made=False)
        write_request_artifact(job, purpose, artifact)
        raise ai_budget.BudgetBlocked("AI request is already accounted for in the persistent ledger")
    artifact.update(status="RESERVED", reservation_id=reservation.get("reservation_id"),
                    request_key=key, paid_call_made=True)
    write_request_artifact(job, purpose, artifact)
    try:
        result = brain.ask_ai(prompt, schema, purpose=purpose, timeout=timeout, audio=audio,
                              temperature=temperature, cheap=cheap, images=images, audit=audit,
                              model_override=model, max_output_tokens=limit,
                              max_attempts=max(1, int(attempts or 1)), structured_mode=structured_mode)
    except Exception as exc:
        provider_metadata = dict((audit or {}))
        try:
            provider_metadata.update(ai_layer.last_usage())
        except AttributeError:
            pass
        failure_kind = (getattr(exc, "error_kind", None) or provider_metadata.get("error_kind") or
                        ("PROVIDER_ERROR" if getattr(exc, "status_code", None) else "REQUEST_ERROR"))
        ledger.settle(reservation["reservation_id"], status="failed", error=str(exc),
                      usage_status="PROVIDER_ERROR" if getattr(exc, "status_code", None) else "REQUEST_ERROR")
        artifact.update(status="FAILED", error=str(exc)[:240], paid_call_made=True,
                        failure_kind=failure_kind, http_status=getattr(exc, "status_code", None),
                        audit=provider_metadata, provider_metadata=provider_metadata)
        write_request_artifact(job, purpose, artifact)
        raise
    usage_status = "PROVIDER_USAGE" if isinstance(audit, dict) and audit.get("input_tokens") is not None and audit.get("output_tokens") is not None else "ESTIMATE_USED"
    provider_cost = (audit or {}).get("provider_cost_usd")
    actual = (float(provider_cost) if provider_cost is not None else
              ai_budget.actual_cost(model, (audit or {}).get("input_tokens"), (audit or {}).get("output_tokens"),
                                    image_tokens=int((audit or {}).get("image_tokens") or 0),
                                    audio_tokens=int((audit or {}).get("audio_tokens") or 0)))
    response = result[0] if isinstance(result, tuple) else result
    response_hash = ai_budget.response_hash(response)
    ledger.settle(reservation["reservation_id"], status="success", actual_cost_usd=actual,
                  usage_status=usage_status, response_hash=response_hash)
    artifact.update(status="SUCCESS", paid_call_made=True, audit=audit or {}, actual_cost_usd=actual,
                    usage_status=usage_status, source_sha256=job.get("source_sha256"),
                    response=response, response_hash=response_hash)
    write_request_artifact(job, purpose, artifact)
    return result
