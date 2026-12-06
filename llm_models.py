"""Dynamic zero-cost OpenRouter model discovery and benchmarking.

Every eligible text model is discovered at runtime. Eligibility requires both an
explicit ``:free`` model ID and numeric $0 prompt/completion pricing. The exact
model ID used for every attempted inference is recorded in ``model_usage`` so
benchmark metadata saved with the forecast is auditable.
"""
from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime, timezone
from typing import Any

import requests

from model import ALPHABET
from deep_models import _row_labels, _mean_ci

SYMBOL_SIZES = (len(ALPHABET), 10, 10, 10, 10, 10, 10)
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models?output_modalities=text"
DEFAULT_TIMEOUT = 45
MAX_FREE_CASES_PER_SPLIT = 2
DEFAULT_MAX_MODELS = 3
_CATALOG_CACHE: list[dict[str, Any]] | None = None
MAX_TOKENS = 3000            # reasoning models need headroom beyond the JSON itself
MAX_RATE_LIMIT_RETRIES = 2   # extra attempts after a 429
RETRY_BACKOFF_SECONDS = (8, 20)
MAX_RETRY_AFTER = 30         # never wait longer than this for one retry
CALL_DELAY_SECONDS = 4       # pause between benchmark calls to respect free-tier limits
MAX_RATE_LIMITED_CALLS = 2   # give up on a model after this many exhausted 429s


class RateLimitError(RuntimeError):
    """OpenRouter free-tier rate limit persisted after retries."""


def _snippet(text: Any, limit: int = 300) -> str:
    return " ".join(str(text).split())[:limit]


def _is_zero_price(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and number == 0.0


def _is_free_text_chat_model(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    model_id = str(item.get("id", "")).strip()
    if not model_id.endswith(":free"):
        return False
    architecture = item.get("architecture") or {}
    modalities = architecture.get("output_modalities") or []
    if "text" not in modalities:
        return False
    pricing = item.get("pricing") or {}
    return _is_zero_price(pricing.get("prompt")) and _is_zero_price(pricing.get("completion"))


def discover_free_models(force_refresh: bool = False) -> list[dict[str, Any]]:
    """Discover all listed free text models; no provider/family allow-list."""
    global _CATALOG_CACHE
    if _CATALOG_CACHE is None or force_refresh:
        response = requests.get(OPENROUTER_MODELS_URL, timeout=20)
        response.raise_for_status()
        payload = response.json()
        raw_models = payload.get("data", []) if isinstance(payload, dict) else []
        found = []
        for item in raw_models:
            if _is_free_text_chat_model(item):
                found.append({
                    "id": str(item["id"]),
                    "name": str(item.get("name") or item["id"]),
                    "context_length": item.get("context_length"),
                    "prompt_price": str((item.get("pricing") or {}).get("prompt")),
                    "completion_price": str((item.get("pricing") or {}).get("completion")),
                })
        _CATALOG_CACHE = sorted(found, key=lambda row: row["id"].lower())
    return [dict(item) for item in _CATALOG_CACHE]


def discover_free_model_ids(force_refresh: bool = False) -> list[str]:
    return [item["id"] for item in discover_free_models(force_refresh)]


def resolve_free_model(requested: str | None = None) -> str:
    """Resolve an optional model preference against the live free catalogue."""
    requested = (requested or "").strip()
    if requested and not requested.endswith(":free"):
        raise ValueError("Zero-cost mode only permits model IDs ending in :free")
    available = discover_free_model_ids()
    if requested and requested in available:
        return requested
    if requested:
        raise RuntimeError(f"Requested free model is not currently listed: {requested}")
    if not available:
        raise RuntimeError("OpenRouter currently lists no eligible :free text models with zero prompt and completion pricing")
    return available[0]


def _headers() -> dict[str, str]:
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not configured")
    return {
        "Authorization": "Bearer " + key,
        "Content-Type": "application/json",
        "HTTP-Referer": os.getenv("NYX_PUBLIC_URL", "https://project-nyx.streamlit.app"),
        "X-Title": "Project Nyx",
    }


def _prompt(history: list[dict[str, Any]]) -> str:
    compact = [{"draw": int(r["draw_number"]), "letter": r["letter"],
                "digits": r["digits"]} for r in history[-100:]]
    return (
        "You are a probability-forecasting benchmark. Lottery-style draws may be "
        "independent and random; do not claim that patterns guarantee prediction. "
        "Given historical observations, return probability distributions for the "
        "next draw's seven independent positions. The first distribution has "
        f"exactly {len(ALPHABET)} values ordered as {ALPHABET}; the next six each "
        "have exactly 10 values ordered 0 through 9. Each array must contain "
        "nonnegative finite numbers. Return ONLY JSON with this shape: "
        '{"vectors":[[...25 values...],[...10...],... seven arrays total]}. '
        "Do not include markdown or commentary. History:\n" + json.dumps(compact)
    )


def _extract_json(text: str) -> Any:
    """Parse JSON even when a model wraps it in ```json fences or adds prose."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(text[start:end + 1])


def _validate_vectors(payload: Any) -> list[list[float]]:
    if isinstance(payload, str):
        payload = _extract_json(payload)
    vectors = payload.get("vectors") if isinstance(payload, dict) else None
    if not isinstance(vectors, list) or len(vectors) != 7:
        raise ValueError("LLM response must contain seven probability vectors")
    clean = []
    for vector, size in zip(vectors, SYMBOL_SIZES):
        if not isinstance(vector, list) or len(vector) != size:
            raise ValueError("LLM returned a probability vector with the wrong size")
        values = [float(x) for x in vector]
        if any(not math.isfinite(x) or x < 0 for x in values):
            raise ValueError("LLM probabilities must be finite and nonnegative")
        total = sum(values)
        if total <= 0:
            raise ValueError("LLM probability vector has zero mass")
        clean.append([x / total for x in values])
    return clean


def predict_next(history: list[dict[str, Any]], model_id: str,
                 usage_log: list[dict[str, Any]] | None = None,
                 purpose: str = "forecast") -> tuple[list[list[float]], float]:
    """Call one exact free model and append an auditable usage event."""
    selected_model = resolve_free_model(model_id)
    started = time.perf_counter()
    event: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": selected_model,
        "purpose": purpose,
        "status": "started",
    }
    try:
        payload = {
            "model": selected_model,
            "temperature": 0,
            "max_tokens": MAX_TOKENS,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "Return valid JSON only. Do not invent certainty."},
                {"role": "user", "content": _prompt(history)},
            ],
        }
        attempt = 0
        while True:
            response = requests.post(OPENROUTER_URL, headers=_headers(), json=payload,
                                     timeout=DEFAULT_TIMEOUT)
            if response.status_code == 400 and "response_format" in payload:
                # Some models do not support JSON mode; retry once without it.
                payload.pop("response_format")
                continue
            if response.status_code == 429:
                if attempt >= MAX_RATE_LIMIT_RETRIES:
                    raise RateLimitError("OpenRouter free-tier rate limit reached (retries exhausted)")
                try:
                    wait = float(response.headers.get("Retry-After", ""))
                except (TypeError, ValueError):
                    wait = RETRY_BACKOFF_SECONDS[min(attempt, len(RETRY_BACKOFF_SECONDS) - 1)]
                time.sleep(min(max(wait, 1), MAX_RETRY_AFTER))
                attempt += 1
                continue
            break
        if response.status_code == 402:
            raise RuntimeError("OpenRouter refused the request; zero-cost route unavailable or account restricted")
        response.raise_for_status()
        body = response.json()
        choice = body["choices"][0]
        content = (choice.get("message") or {}).get("content")
        try:
            if not content:
                raise ValueError("LLM returned empty content")
            vectors = _validate_vectors(content)
        except ValueError as exc:
            # Keep a short sample so a bad response can be diagnosed from the usage log.
            raise ValueError(f"{exc} (finish_reason={choice.get('finish_reason')}; "
                             f"response_start={_snippet(content)!r})") from exc
        elapsed = time.perf_counter() - started
        event.update({
            "status": "success",
            "elapsed_seconds": round(elapsed, 4),
            "response_id": body.get("id"),
            "returned_model_id": body.get("model"),
            "usage": body.get("usage"),
        })
        return vectors, elapsed
    except Exception as exc:
        event.update({
            "status": "error",
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "error": f"{type(exc).__name__}: {exc}"[:700],
        })
        raise
    finally:
        if usage_log is not None:
            usage_log.append(event)


def _score(predictions: list[list[list[float]]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    losses, briers, hits = [], [], []
    for vectors, row in zip(predictions, rows):
        actual = _row_labels(row)
        losses.append(sum(-math.log(max(v[a], 1e-15)) for v, a in zip(vectors, actual)) / 7)
        briers.append(sum(sum((p - int(k == a)) ** 2 for k, p in enumerate(v))
                          for v, a in zip(vectors, actual)) / 7)
        hits.append(sum(int(max(range(len(v)), key=lambda k: v[k]) == a)
                        for v, a in zip(vectors, actual)))
    low, high = _mean_ci(losses)
    return {
        "mean_log_loss": sum(losses) / len(losses) if losses else None,
        "log_loss_ci_low": low, "log_loss_ci_high": high,
        "mean_brier_score": sum(briers) / len(briers) if briers else None,
        "mean_symbol_hits": sum(hits) / len(hits) if hits else None,
        "cases": len(losses),
    }


def evaluate_llm_models(history: list[dict[str, Any]], max_cases: int = 2,
                        max_models: int | None = None) -> dict[str, Any]:
    """Benchmark a bounded set of dynamically discovered free models.

    The catalogue is not restricted to GPT-OSS/Llama or any predefined vendor.
    Model count and cases are capped to protect free-tier quotas. Every attempted
    inference records the exact model ID, split, timestamp, status and latency.
    """
    if not os.getenv("OPENROUTER_API_KEY", "").strip():
        return {
            "available": False,
            "reason": "OpenRouter is not configured. Add OPENROUTER_API_KEY to GitHub Actions secrets.",
            "scores": {}, "model_usage": [], "discovered_models": [],
            "max_cases_per_split": max(1, min(int(max_cases), MAX_FREE_CASES_PER_SPLIT)),
            "free_mode": True,
        }
    max_cases = max(1, min(int(max_cases), MAX_FREE_CASES_PER_SPLIT))
    try:
        catalog = discover_free_models(force_refresh=True)
    except Exception as exc:
        return {
            "available": False,
            "reason": f"OpenRouter model discovery failed ({type(exc).__name__}): {exc}",
            "scores": {}, "model_usage": [], "discovered_models": [],
            "max_cases_per_split": max_cases, "free_mode": True,
        }

    try:
        requested_limit = int(max_models if max_models is not None else os.getenv("NYX_LLM_MAX_MODELS", str(DEFAULT_MAX_MODELS)))
    except (TypeError, ValueError):
        requested_limit = DEFAULT_MAX_MODELS
    model_limit = max(1, min(requested_limit, 10))
    preferred = [x.strip() for x in os.getenv("NYX_LLM_MODELS", "").split(",") if x.strip()]
    catalog_ids = [item["id"] for item in catalog]
    # Explicit preferences only reorder eligible catalogue entries; they cannot
    # introduce an unlisted or paid model.
    ordered = [m for m in preferred if m in catalog_ids]
    ordered += [m for m in catalog_ids if m not in ordered]
    selected_models = ordered[:model_limit]

    base = {
        "scores": {}, "model_usage": [], "discovered_models": catalog,
        "selected_models": selected_models, "max_models": model_limit,
        "max_cases_per_split": max_cases, "free_mode": True,
        "selection_note": "All selected models are live-discovered :free text variants with $0 prompt and completion pricing. No paid fallback is permitted.",
    }
    if len(history) < 380:
        return {"available": False, "reason": "LLM evaluation requires at least 380 historical draws.", **base}
    if not selected_models:
        return {"available": False,
                "reason": "OpenRouter currently lists no eligible :free text models with zero prompt and completion pricing.",
                **base}

    evaluable = min(200, len(history) - 180)
    validation_cases = evaluable // 2
    validation_start = len(history) - evaluable
    test_start = validation_start + validation_cases

    def indices(start: int, end: int) -> list[int]:
        count = min(max_cases, end - start)
        if count <= 0:
            return []
        if count == 1:
            return [end - 1]
        return sorted(set(round(start + i * (end - start - 1) / (count - 1))
                          for i in range(count)))

    split_indices = {"validation": indices(validation_start, test_start),
                     "test": indices(test_start, len(history))}
    scores: dict[str, Any] = {}
    usage: list[dict[str, Any]] = []
    for model_id in selected_models:
        scores[model_id] = {"model_id": model_id, "validation": {}, "test": {}}
        rate_limited = 0
        for split, positions in split_indices.items():
            forecasts, forecast_rows, durations = [], [], []
            errors = []
            for index in positions:
                if rate_limited >= MAX_RATE_LIMITED_CALLS:
                    errors.append("Skipped: model repeatedly rate limited")
                    continue
                purpose = f"benchmark:{split}:draw-{history[index]['draw_number']}"
                before_events = len(usage)
                try:
                    vectors, elapsed = predict_next(
                        history[:index], model_id, usage_log=usage, purpose=purpose,
                    )
                    if len(usage) == before_events:
                        # Defensive event record for wrapped/mock/custom callers;
                        # the normal predict_next path records richer response data.
                        usage.append({
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "model_id": model_id, "purpose": purpose,
                            "status": "success", "elapsed_seconds": round(float(elapsed), 4),
                        })
                    forecasts.append(vectors)
                    forecast_rows.append(history[index])
                    durations.append(elapsed)
                except Exception as exc:
                    if isinstance(exc, RateLimitError):
                        rate_limited += 1
                    if len(usage) == before_events:
                        usage.append({
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "model_id": model_id, "purpose": purpose,
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}"[:500],
                        })
                    errors.append(f"{type(exc).__name__}: {exc}"[:500])
                finally:
                    time.sleep(CALL_DELAY_SECONDS)
            if forecasts:
                scored = _score(forecasts, forecast_rows)
                scored.update({
                    "mean_inference_seconds": sum(durations) / len(durations),
                    "successful_calls": len(forecasts),
                    "requested_calls": len(positions),
                    "errors": errors[:3],
                })
                scores[model_id][split] = scored
            else:
                scores[model_id][split] = {
                    "cases": 0, "successful_calls": 0,
                    "requested_calls": len(positions), "errors": errors[:3],
                    "reason": "No successful inference calls",
                }
    return {
        "available": any(v["validation"].get("cases", 0) for v in scores.values()),
        "reason": None if any(v["validation"].get("cases", 0) for v in scores.values())
                  else "Free models were discovered, but no benchmark inference succeeded.",
        **base,
        "scores": scores,
        "model_usage": usage,
        "validation_start_draw": history[validation_start]["draw_number"],
        "test_start_draw": history[test_start]["draw_number"],
        "daily_request_budget_estimate": len(selected_models) * max_cases * 2 * 3,
    }
