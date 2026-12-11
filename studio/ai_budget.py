"""Persistent, fail-closed accounting for bounded AI work.

The ledger is deliberately independent of a single acceptance runner.  A new
job may reuse cached answers, but it cannot erase attempts, reservations or
successful answers that were later rejected by a quality gate.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
import base64
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path


# OpenRouter model prices verified against the provider catalog on 2026-12-03.
# Keep this table explicit: an unknown model or an unbounded multimodal input
# must block before a provider request rather than being treated as free.
OPENROUTER_MODEL_PRICING = {
    "google/gemini-3.1-flash-lite": {
        "prompt": 0.00000025, "completion": 0.0000015,
        "image": 0.00000025, "audio": 0.00000025,
        "pricing_url": "https://openrouter.ai/google/gemini-3.1-flash-lite/pricing",
        "context_window": 1048576, "multimodal": True,
    },
    "google/gemini-3.1-pro-preview": {
        "prompt": 0.000002, "completion": 0.000012,
        "image": 0.000002, "audio": 0.000002,
        "pricing_url": "https://openrouter.ai/google/gemini-3.1-pro-preview/pricing",
        "context_window": 1048576, "multimodal": True,
    },
    "google/gemini-3-flash-preview": {
        "prompt": 0.0000005, "completion": 0.000003,
        "image": 0.0000005, "audio": 0.0000005,
        "pricing_url": "https://openrouter.ai/google/gemini-3-flash-preview/pricing",
        "context_window": 1048576, "multimodal": True,
    },
    "google/gemini-3.5-flash": {
        "prompt": 0.0000015, "completion": 0.000009,
        "image": 0.0000015, "audio": 0.0000015,
        "pricing_url": "https://openrouter.ai/google/gemini-3.5-flash/pricing",
        "context_window": 1048576, "multimodal": True,
    },
    "google/gemini-2.5-flash-lite": {
        "prompt": 0.0000001, "completion": 0.0000004,
        "image": 0.0000001, "audio": 0.0000003,
        "pricing_url": "https://openrouter.ai/google/gemini-2.5-flash-lite/pricing",
    },
    "google/gemini-2.5-flash": {
        "prompt": 0.0000003, "completion": 0.0000025,
        "image": 0.0000003, "audio": 0.0000010,
        "pricing_url": "https://openrouter.ai/google/gemini-2.5-flash/pricing",
    },
}

# The cinematic input builder keeps each source frame <=512 KiB and sends no
# more than one representative frame per grouped event to Discovery/Director.
# Reserve against this explicit local upper bound; if a future route needs a
# different billing rule it must add a verified bound instead of falling back
# to zero-cost accounting.
IMAGE_TOKENS_PER_IMAGE = 4096


def parse_budget_usd(value, *, field: str = "AI budget") -> float:
    """Parse a finite, non-negative USD amount with deterministic precision."""
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a finite non-negative number.")
    try:
        amount = Decimal(str(value).strip())
    except (InvalidOperation, ValueError, TypeError):
        raise ValueError(f"{field} must be a finite non-negative number.")
    if not amount.is_finite() or amount < 0:
        raise ValueError(f"{field} must be a finite non-negative number.")
    return float(amount.quantize(Decimal("0.00000001"), rounding=ROUND_HALF_UP))


def model_pricing(model: str) -> dict | None:
    value = OPENROUTER_MODEL_PRICING.get(str(model or "").strip())
    return dict(value) if value else None


def estimate_text_tokens(value: str) -> int:
    """Conservative UTF-8 token upper bound for a pre-request reservation."""
    raw = str(value or "").encode("utf-8")
    return max(1, (len(raw) + 2) // 3)


def _lower_schema_types(value):
    """Keep the provider prompt spelling in one place for budget/transport code."""
    if isinstance(value, dict):
        return {key: (str(child).lower() if key == "type" and isinstance(child, str)
                      else _lower_schema_types(child)) for key, child in value.items()}
    if isinstance(value, list):
        return [_lower_schema_types(child) for child in value]
    return value


def transport_prompt(prompt: str, schema: dict | None = None, structured_mode: str = "auto") -> str:
    """Return the exact text placed in the provider request by the chat adapters."""
    prompt = str(prompt or "")
    schema = schema or {}
    mode = str(structured_mode or "auto").lower()
    if mode == "json_object":
        return (prompt + "\n\nReturn one JSON object only, with no code fences or wrapper key. "
                "The object must follow this local contract; all IDs are checked locally against the supplied source rows:\n" +
                json.dumps(_lower_schema_types(schema), ensure_ascii=False, separators=(",", ":")))
    return (prompt + "\n\nAnswer with JSON only, no other text and no code fences: one object with a single key "
            "\"items\", whose value follows this JSON Schema:\n" +
            json.dumps(_lower_schema_types(schema)))


def _schema_name(schema: dict | None) -> str | None:
    if not isinstance(schema, dict) or str(schema.get("type") or "").lower() != "object":
        return None
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return None
    if "sequence" in properties and "theme" in properties:
        return "peakcut_final_director_response"
    if "recommendations" in properties:
        return "peakcut_discovery_response"
    return None


def measure_transport_request(prompt: str, schema: dict | None = None, *, images=None, audio=None,
                              structured_mode: str = "auto", provider: str = "openrouter",
                              model: str = "", output_tokens: int = 0, temperature: float = 0.4,
                              reasoning: dict | None = None) -> dict:
    """Measure the logical request sent by the active adapter.

    The measurement intentionally includes the schema contract, JSON envelope,
    base64 media and any provider-side structured-output fields.  It is also
    used by the provider adapter immediately before transport so preflight and
    the request share one estimator.
    """
    mode = str(structured_mode or "auto").lower()
    schema = schema or {}
    provider = str(provider or "openrouter").lower()
    text = transport_prompt(prompt, schema, mode)
    image_rows = []
    for item in (images or []):
        try:
            raw, mime = item
            data = bytes(raw)
        except (TypeError, ValueError):
            continue
        encoded = base64.b64encode(data).decode("ascii")
        image_rows.append((data, str(mime or "application/octet-stream"), encoded))
    audio_row = None
    if audio:
        raw, mime = audio
        data = bytes(raw)
        audio_row = (data, str(mime or "application/octet-stream"), base64.b64encode(data).decode("ascii"))
    effective_schema = (_schema_name(schema) and (mode in {"auto", "json_schema"}))
    if provider == "gemini":
        parts = [{"inlineData": {"mimeType": mime, "data": encoded}}
                 for _data, mime, encoded in image_rows]
        if audio_row:
            parts.append({"inlineData": {"mimeType": audio_row[1], "data": audio_row[2]}})
        parts.append({"text": (transport_prompt(prompt, schema, "json_object")
                                 if mode == "json_object" else str(prompt or ""))})
        generation = {"temperature": temperature, "responseMimeType": "application/json"}
        if effective_schema:
            generation["responseSchema"] = schema
        body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": generation}
        measured_text = parts[-1]["text"]
    else:
        content = [{"type": "text", "text": text}]
        content.extend({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}
                       for _data, mime, encoded in image_rows)
        body = {"model": model, "messages": [{"role": "user", "content": content}], "stream": False}
        if output_tokens:
            body["max_completion_tokens" if provider == "openrouter" else "max_tokens"] = int(output_tokens)
        if isinstance(reasoning, dict) and provider == "openrouter":
            body["reasoning"] = {key: value for key, value in reasoning.items()
                                  if key in {"effort", "max_tokens", "exclude"}}
        if mode == "json_object":
            body["temperature"] = temperature
            body["response_format"] = {"type": "json_object"}
        elif effective_schema:
            body["temperature"] = temperature
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": _schema_name(schema), "strict": True, "schema": schema}}
            if provider == "openrouter":
                body["provider"] = {"require_parameters": True}
        measured_text = text
    serialized = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    schema_bytes = len(json.dumps(schema, ensure_ascii=False, sort_keys=True,
                                 separators=(",", ":")).encode("utf-8"))
    image_bytes = sum(len(row[0]) for row in image_rows)
    image_b64_bytes = sum(len(row[2].encode("ascii")) for row in image_rows)
    audio_bytes = len(audio_row[0]) if audio_row else 0
    return {
        "provider": provider, "model": str(model), "structured_mode": mode,
        "response_format": ({"type": "json_object"} if mode == "json_object" else
                            {"type": "json_schema", "strict": True} if effective_schema else
                            {"type": "prompt_json"}),
        "prompt_bytes": len(str(prompt or "").encode("utf-8")),
        "transport_text_bytes": len(measured_text.encode("utf-8")),
        "transport_text_tokens": estimate_text_tokens(measured_text),
        "schema_bytes": schema_bytes,
        "system_instruction_bytes": 0,
        "image_bytes": image_bytes, "image_base64_bytes": image_b64_bytes,
        "audio_bytes": audio_bytes,
        "image_count": len(image_rows), "audio_count": 1 if audio_row else 0,
        "serialized_request_bytes": len(serialized),
        "serialized_request_sha256": hashlib.sha256(serialized).hexdigest(),
        "serialized_request_tokens": estimate_text_tokens(serialized.decode("utf-8")),
    }


def estimate_request(model: str, prompt: str, output_tokens: int, *, image_count: int = 0,
                     audio_count: int = 0, retry_attempts: int = 1,
                     image_tokens_per_image: int | None = None,
                     audio_tokens_per_attachment: int | None = None,
                     max_input_tokens: int | None = None, schema: dict | None = None,
                     structured_mode: str = "auto", images=None, audio=None,
                     provider: str = "openrouter", temperature: float = 0.4,
                     reasoning: dict | None = None) -> dict:
    pricing = model_pricing(model)
    if not pricing:
        return {"status": "NOT_AVAILABLE", "reason": "unknown_model_pricing", "model": str(model)}
    prompt_text = str(prompt or "")
    transport = measure_transport_request(
        prompt_text, schema, images=images, audio=audio, structured_mode=structured_mode,
        provider=provider, model=model, output_tokens=output_tokens, temperature=temperature,
        reasoning=reasoning) if schema is not None or images is not None or audio is not None else None
    input_bytes = len(prompt_text.encode("utf-8"))
    input_tokens = (transport["transport_text_tokens"] if transport else estimate_text_tokens(prompt_text))
    if max_input_tokens is not None and input_tokens > int(max_input_tokens):
        result = {"status": "NOT_AVAILABLE", "reason": "text_input_limit_exceeded", "model": str(model),
                "input_tokens": input_tokens, "input_bytes": input_bytes,
                "max_input_tokens": int(max_input_tokens), "output_tokens": int(output_tokens or 0),
                "image_count": max(0, int(image_count or 0)), "audio_count": max(0, int(audio_count or 0)),
                "pricing": pricing}
        if transport:
            result.update(transport)
        return result
    # Gemini multimodal billing is token based. The provider does not expose a
    # guaranteed maximum per image/audio attachment before the request, so a
    # caller must supply a separately verified bound. Never turn an unknown
    # multimodal payload into a zero-cost estimate.
    image_count = max(0, int(image_count or 0))
    audio_count = max(0, int(audio_count or 0))
    if image_count and image_tokens_per_image is None:
        result = {"status": "NOT_AVAILABLE", "reason": "image_token_bound_unverified",
                "model": str(model), "input_tokens": input_tokens, "input_bytes": input_bytes,
                "output_tokens": int(output_tokens or 0),
                "image_count": image_count, "audio_count": audio_count, "pricing": pricing}
        if transport:
            result.update(transport)
        return result
    if audio_count and audio_tokens_per_attachment is None:
        result = {"status": "NOT_AVAILABLE", "reason": "audio_token_bound_unverified",
                "model": str(model), "input_tokens": input_tokens, "input_bytes": input_bytes,
                "output_tokens": int(output_tokens or 0),
                "image_count": image_count, "audio_count": audio_count, "pricing": pricing}
        if transport:
            result.update(transport)
        return result
    image_tokens = image_count * max(0, int(image_tokens_per_image or 0))
    audio_tokens = audio_count * max(0, int(audio_tokens_per_attachment or 0))
    attempts = max(1, int(retry_attempts or 1))
    one = (input_tokens * pricing["prompt"] +
           int(output_tokens or 0) * pricing["completion"] +
           image_tokens * pricing["image"] + audio_tokens * pricing["audio"])
    result = {"status": "AVAILABLE", "model": str(model), "input_tokens": input_tokens,
            "input_bytes": input_bytes, "max_input_tokens": int(max_input_tokens) if max_input_tokens is not None else None,
            "output_tokens": int(output_tokens or 0), "image_tokens": image_tokens,
            "audio_tokens": audio_tokens, "retry_attempts": attempts,
            "one_attempt_usd": round(one, 8),
            "max_expected_usd": round(one * attempts, 8),
            "pricing": pricing}
    if transport:
        result.update(transport)
    return result


def actual_cost(model: str, input_tokens: int | None, output_tokens: int | None,
                *, image_tokens: int = 0, audio_tokens: int = 0) -> float | None:
    pricing = model_pricing(model)
    if not pricing or input_tokens is None or output_tokens is None:
        return None
    return round(max(0.0, int(input_tokens) * pricing["prompt"] +
                     int(output_tokens) * pricing["completion"] +
                     int(image_tokens or 0) * pricing["image"] +
                     int(audio_tokens or 0) * pricing["audio"]), 8)


_LEDGER_LOCK = threading.RLock()


class BudgetBlocked(RuntimeError):
    """Raised before a provider request when its maximum cost is not bounded."""


class BudgetLedger:
    VERSION = "peakcut-ai-budget-ledger-1"

    def __init__(self, path: Path, budget_usd: float, output_token_limit: int = 2048):
        self.path = Path(path)
        self.budget_usd = parse_budget_usd(budget_usd)
        self.output_token_limit = max(1, int(output_token_limit))
        # Jobs can create separate BudgetLedger instances for the same user
        # ledger. A process-wide lock keeps reservations cumulative across
        # those instances instead of allowing a read-modify-write race.
        self._lock = _LEDGER_LOCK

    def _read(self) -> dict:
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            value = {}
        if not isinstance(value, dict):
            value = {}
        value.setdefault("version", self.VERSION)
        value.setdefault("budget_usd", self.budget_usd)
        value.setdefault("attempts", [])
        value.setdefault("cache", {})
        value.setdefault("spent_usd", 0.0)
        value.setdefault("reserved_usd", 0.0)
        return value

    def _write(self, value: dict):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        try:
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def request_key(prompt: str, model: str, purpose: str, multimodal: bool = False) -> str:
        raw = json.dumps({"prompt": str(prompt), "model": str(model), "purpose": str(purpose),
                          "multimodal": bool(multimodal)}, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def reserve(self, *, request_key: str, purpose: str, model: str,
                estimated_cost_usd: float | None, input_tokens: int | None = None,
                output_tokens: int | None = None, multimodal: bool = False,
                image_billing_available: bool = False) -> dict:
        with self._lock:
            ledger = self._read()
            existing = (ledger.get("cache") or {}).get(request_key)
            if existing and existing.get("status") in {"success", "rejected", "failed"}:
                return {"status": "cached", "reservation_id": existing.get("reservation_id"),
                        "request_key": request_key, "estimated_cost_usd": existing.get("estimated_cost_usd", 0.0)}
            reason = ""
            if estimated_cost_usd is None:
                reason = "cost_estimate_unavailable"
            elif multimodal and not image_billing_available:
                reason = "multimodal_input_cost_unbounded"
            else:
                estimate = max(0.0, float(estimated_cost_usd))
                available = self.budget_usd - float(ledger.get("spent_usd") or 0) - float(ledger.get("reserved_usd") or 0)
                if estimate > available + 1e-9:
                    reason = "insufficient_remaining_budget"
            if reason:
                ledger["attempts"].append({"reservation_id": str(uuid.uuid4()), "request_key": request_key,
                                           "purpose": purpose, "model": model, "status": "blocked",
                                           "reason": reason, "estimated_cost_usd": estimated_cost_usd,
                                           "input_tokens": input_tokens, "output_tokens": output_tokens,
                                           "multimodal": bool(multimodal)})
                self._write(ledger)
                raise BudgetBlocked(f"AI request blocked by budget ledger: {reason}")
            reservation_id = str(uuid.uuid4())
            estimate = max(0.0, float(estimated_cost_usd or 0.0))
            ledger["reserved_usd"] = round(float(ledger.get("reserved_usd") or 0) + estimate, 8)
            ledger["attempts"].append({"reservation_id": reservation_id, "request_key": request_key,
                                       "purpose": purpose, "model": model, "status": "reserved",
                                       "estimated_cost_usd": estimate, "input_tokens": input_tokens,
                                       "output_tokens": output_tokens, "multimodal": bool(multimodal)})
            self._write(ledger)
            return {"status": "reserved", "reservation_id": reservation_id, "request_key": request_key,
                    "estimated_cost_usd": estimate}

    def settle(self, reservation_id: str, *, status: str, actual_cost_usd: float | None = None,
               response_hash: str = "", error: str = "", usage_status: str = "NOT_AVAILABLE") -> dict:
        with self._lock:
            ledger = self._read()
            row = next((item for item in ledger["attempts"] if item.get("reservation_id") == reservation_id), None)
            if not row:
                return ledger
            if row.get("status") != "reserved":
                return ledger
            estimate = float(row.get("estimated_cost_usd") or 0.0)
            actual = estimate if actual_cost_usd is None else max(0.0, float(actual_cost_usd))
            ledger["reserved_usd"] = round(max(0.0, float(ledger.get("reserved_usd") or 0) - estimate), 8)
            ledger["spent_usd"] = round(float(ledger.get("spent_usd") or 0) + actual, 8)
            row.update({"status": str(status), "actual_cost_usd": actual,
                        "usage_status": str(usage_status), "response_hash": response_hash,
                        "error": str(error)[:240]})
            ledger.setdefault("cache", {})[str(row.get("request_key"))] = dict(row)
            self._write(ledger)
            return ledger

    def snapshot(self) -> dict:
        with self._lock:
            return self._read()

    def set_budget(self, budget_usd) -> dict:
        """Change the consent ceiling without resetting attempts or spend."""
        amount = parse_budget_usd(budget_usd)
        with self._lock:
            value = self._read()
            value["budget_usd"] = amount
            self.budget_usd = amount
            self._write(value)
            return value

    def ensure(self) -> dict:
        with self._lock:
            value = self._read()
            self._write(value)
            return value


def response_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()
