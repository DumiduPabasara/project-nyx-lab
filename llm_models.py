"""Zero-cost GPT-OSS and Llama benchmarks through OpenRouter.

The OpenRouter model catalogue is discovered at runtime. Only explicit ``:free``
variants with zero prompt and completion prices are eligible; models that merely
show $0 pricing without the ``:free`` variant are excluded because OpenRouter may
require a funded account for those routes. There is never a paid or cross-family
fallback. GPT-OSS and Llama are reported independently when either family is absent.
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Any

import requests

from model import ALPHABET
from deep_models import _row_labels, _mean_ci

SYMBOL_SIZES = (len(ALPHABET), 10, 10, 10, 10, 10, 10)
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models?output_modalities=text"
DEFAULT_GPT_MODEL = "openai/gpt-oss-20b:free"  # preference only; catalogue is authoritative
DEFAULT_LLAMA_MODEL = "meta-llama/llama-3.3-70b-instruct:free"  # preference only
DEFAULT_TIMEOUT = 45
MAX_FREE_CASES_PER_SPLIT = 2
_CATALOG_CACHE: list[dict[str, Any]] | None = None

FAMILIES = {
    "gpt": {"prefixes": ("openai/gpt-oss-",), "label": "GPT-OSS"},
    "llama": {"prefixes": ("meta-llama/llama-",), "label": "Llama"},
}


def provider_config() -> dict[str, dict[str, Any]]:
    """Expose GPT-OSS and Llama families backed by one OpenRouter key."""
    enabled = bool(os.getenv("OPENROUTER_API_KEY", "").strip())
    return {
        "gpt": {
            "enabled": enabled,
            "model": os.getenv("NYX_GPT_MODEL", DEFAULT_GPT_MODEL).strip(),
            "family_prefix": FAMILIES["gpt"]["prefixes"][0],
        },
        "llama": {
            "enabled": enabled,
            "model": os.getenv("NYX_LLAMA_MODEL", DEFAULT_LLAMA_MODEL).strip(),
            "family_prefix": FAMILIES["llama"]["prefixes"][0],
        },
    }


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


def _is_zero_price(value: Any) -> bool:
    """Accept explicit numeric/string zero; reject missing or malformed prices."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and number == 0.0


def _is_free_text_chat_model(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    model_id = str(item.get("id", ""))
    if not model_id.endswith(":free"):
        return False
    architecture = item.get("architecture") or {}
    modalities = architecture.get("output_modalities") or []
    if "text" not in modalities:
        return False
    pricing = item.get("pricing") or {}
    return _is_zero_price(pricing.get("prompt")) and _is_zero_price(pricing.get("completion"))


def discover_free_models(force_refresh: bool = False) -> list[dict[str, Any]]:
    """Fetch and cache the live catalogue of strictly free text chat variants.

    The models endpoint is public; discovery does not consume a chat-completion
    request or require a key. Only model IDs ending in ``:free`` are eligible.
    """
    global _CATALOG_CACHE
    if _CATALOG_CACHE is None or force_refresh:
        response = requests.get(OPENROUTER_MODELS_URL, timeout=20)
        response.raise_for_status()
        payload = response.json()
        raw_models = payload.get("data", []) if isinstance(payload, dict) else []
        _CATALOG_CACHE = [
            {
                "id": str(item["id"]),
                "name": str(item.get("name") or item["id"]),
                "context_length": item.get("context_length"),
            }
            for item in raw_models if _is_free_text_chat_model(item)
        ]
        _CATALOG_CACHE.sort(key=lambda item: item["id"])
    return [dict(item) for item in _CATALOG_CACHE]


def discover_family_models(provider: str, force_refresh: bool = False) -> list[str]:
    """Return currently listed :free model IDs for exactly one requested family."""
    family = FAMILIES.get(provider)
    if family is None:
        raise ValueError("Unknown LLM provider")
    prefixes = family["prefixes"]
    return [item["id"] for item in discover_free_models(force_refresh)
            if item["id"].startswith(prefixes)]


def resolve_free_model(provider: str, configured_model: str | None = None) -> str:
    """Choose configured free model if live; otherwise same-family free fallback.

    A paid configured ID is rejected immediately. A stale :free ID is treated as
    a preference and replaced only by another currently listed :free model from
    the same family. No unrelated model family is ever substituted.
    """
    cfg = provider_config().get(provider)
    if cfg is None:
        raise ValueError("Unknown LLM provider")
    requested = (configured_model if configured_model is not None else cfg["model"]).strip()
    if requested and not requested.endswith(":free"):
        raise ValueError("Zero-cost mode only permits OpenRouter model IDs ending in :free")
    candidates = discover_family_models(provider)
    if requested and requested in candidates:
        return requested
    if candidates:
        return candidates[0]
    family_label = FAMILIES[provider]["label"]
    raise RuntimeError(
        f"No currently available zero-cost {family_label} model was found. "
        "OpenRouter discovery requires a live :free variant with $0 prompt and completion pricing."
    )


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


def _validate_vectors(payload: Any) -> list[list[float]]:
    if isinstance(payload, str):
        payload = json.loads(payload)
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


def predict_next(history: list[dict[str, Any]], provider: str,
                 model: str | None = None) -> tuple[list[list[float]], float]:
    if provider not in FAMILIES:
        raise ValueError("Unknown LLM provider")
    cfg = provider_config()[provider]
    if not cfg["enabled"]:
        raise RuntimeError("OPENROUTER_API_KEY is not configured")
    selected_model = resolve_free_model(provider, model)
    started = time.perf_counter()
    response = requests.post(
        OPENROUTER_URL,
        headers=_headers(),
        json={
            "model": selected_model,
            "temperature": 0,
            "max_tokens": 1400,
            "messages": [
                {"role": "system", "content": "Return valid JSON only. Do not invent certainty."},
                {"role": "user", "content": _prompt(history)},
            ],
        },
        timeout=DEFAULT_TIMEOUT,
    )
    # No automatic retry: failed requests can count against free daily quotas.
    if response.status_code == 402:
        raise RuntimeError("OpenRouter refused the request; zero-cost route unavailable or account restricted")
    if response.status_code == 429:
        raise RuntimeError("OpenRouter free-tier rate limit reached; the forecast will use the existing fallback")
    response.raise_for_status()
    body = response.json()
    try:
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("OpenRouter returned an unexpected chat-completion response") from exc
    elapsed = time.perf_counter() - started
    return _validate_vectors(content), elapsed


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


def evaluate_llm_models(history: list[dict[str, Any]], max_cases: int = 2) -> dict[str, Any]:
    """Evaluate available GPT-OSS/Llama free variants on chronological samples.

    Hard cap: two cases per split per family. With two families and three
    scheduled jobs/day this is at most 24 chat-completion requests/day. The
    model catalogue is discovered once per runner process and cached.
    """
    cfg = provider_config()
    enabled = [name for name in FAMILIES if cfg[name]["enabled"]]
    max_cases = max(1, min(int(max_cases), MAX_FREE_CASES_PER_SPLIT))
    if not enabled:
        return {"available": False,
                "reason": "OpenRouter is not configured. Add OPENROUTER_API_KEY to GitHub Actions secrets.",
                "scores": {}, "providers": cfg, "discovery": {},
                "max_cases_per_split": max_cases, "free_mode": True}
    try:
        catalog = discover_free_models(force_refresh=True)
        discovery = {
            provider: {
                "family": FAMILIES[provider]["label"],
                "available_models": discover_family_models(provider),
                "available": bool(discover_family_models(provider)),
            }
            for provider in enabled
        }
    except Exception as exc:
        reason = f"OpenRouter model discovery failed ({type(exc).__name__}): {exc}"
        return {"available": False, "reason": reason, "scores": {}, "providers": cfg,
                "discovery": {}, "max_cases_per_split": max_cases, "free_mode": True}

    for provider in enabled:
        if not discovery[provider]["available"]:
            discovery[provider]["reason"] = (
                "No currently listed :free model with zero prompt and completion pricing "
                "was found for this model family. No other family or paid model was substituted."
            )

    if len(history) < 380:
        return {"available": False, "reason": "LLM evaluation requires at least 380 historical draws.",
                "scores": {}, "providers": cfg, "discovery": discovery,
                "catalog_free_model_count": len(catalog), "max_cases_per_split": max_cases,
                "free_mode": True}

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
    for provider in enabled:
        scores[provider] = {"validation": {}, "test": {}, "model": None}
        if not discovery[provider]["available"]:
            for split in ("validation", "test"):
                scores[provider][split] = {"cases": 0, "errors": ["ModelUnavailable"],
                                           "reason": discovery[provider]["reason"]}
            continue
        try:
            selected_model = resolve_free_model(provider, cfg[provider]["model"])
            scores[provider]["model"] = selected_model
        except Exception as exc:
            for split in ("validation", "test"):
                scores[provider][split] = {"cases": 0, "errors": [type(exc).__name__], "reason": str(exc)}
            continue
        for split, positions in split_indices.items():
            forecasts, forecast_rows, durations = [], [], []
            errors = []
            for index in positions:
                try:
                    vectors, elapsed = predict_next(history[:index], provider, selected_model)
                    forecasts.append(vectors)
                    forecast_rows.append(history[index])
                    durations.append(elapsed)
                except Exception as exc:
                    errors.append(f"{type(exc).__name__}: {exc}")
            if forecasts:
                scored = _score(forecasts, forecast_rows)
                scored["mean_inference_seconds"] = sum(durations) / len(durations)
                scored["successful_calls"] = len(forecasts)
                scored["requested_calls"] = len(positions)
                scored["errors"] = errors[:3]
                scores[provider][split] = scored
            else:
                scores[provider][split] = {"cases": 0, "errors": errors[:3],
                                           "reason": "No successful inference calls"}
    return {
        "available": any(scores[p]["validation"].get("cases", 0) for p in enabled),
        "reason": None if any(discovery[p]["available"] for p in enabled) else
                  "No free GPT-OSS or Llama model is currently listed. Check the OpenRouter free catalogue and run again.",
        "scores": scores, "providers": cfg, "discovery": discovery,
        "catalog_free_model_count": len(catalog),
        "validation_start_draw": history[validation_start]["draw_number"],
        "test_start_draw": history[test_start]["draw_number"],
        "max_cases_per_split": max_cases,
        "daily_request_budget_estimate": max_cases * 2 * len(enabled) * 3,
        "free_mode": True,
        "selection_note": "Runtime-discovered :free models with $0 input/output pricing only. No paid or cross-family fallback. LLM results are benchmark-only.",
    }
