"""Zero-cost GPT-family and Llama probability forecasters via OpenRouter.

Only OpenRouter model IDs ending in ``:free`` are accepted. The provider
catalogue is checked at runtime and a missing configured model is replaced only
with another free model from the same model family. There are no paid fallbacks.
LLM outputs are experimental probability estimates, not evidence of predictability.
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
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
DEFAULT_GPT_MODEL = "openai/gpt-oss-20b:free"
DEFAULT_LLAMA_MODEL = "meta-llama/llama-3.3-70b-instruct:free"
DEFAULT_TIMEOUT = 45
MAX_FREE_CASES_PER_SPLIT = 2
_MODEL_CATALOG: list[str] | None = None


def provider_config() -> dict[str, dict[str, Any]]:
    """Expose two model families backed by the same OpenRouter API key."""
    enabled = bool(os.getenv("OPENROUTER_API_KEY", "").strip())
    return {
        "gpt": {
            "enabled": enabled,
            "model": os.getenv("NYX_GPT_MODEL", DEFAULT_GPT_MODEL).strip(),
            "family_prefix": "openai/gpt-oss-",
        },
        "llama": {
            "enabled": enabled,
            "model": os.getenv("NYX_LLAMA_MODEL", DEFAULT_LLAMA_MODEL).strip(),
            "family_prefix": "meta-llama/llama-",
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


def _free_model_catalog() -> list[str]:
    """Fetch available free chat models once per runner process."""
    global _MODEL_CATALOG
    if _MODEL_CATALOG is None:
        response = requests.get(OPENROUTER_MODELS_URL, headers=_headers(), timeout=15)
        response.raise_for_status()
        payload = response.json()
        models = payload.get("data", []) if isinstance(payload, dict) else []
        _MODEL_CATALOG = sorted({
            str(item.get("id", "")) for item in models
            if isinstance(item, dict)
            and str(item.get("id", "")).endswith(":free")
            and "text" in (item.get("architecture", {}).get("output_modalities") or ["text"])
        })
    return _MODEL_CATALOG


def resolve_free_model(provider: str, configured_model: str | None = None) -> str:
    """Resolve a configured model or same-family free fallback; never paid."""
    cfg = provider_config().get(provider)
    if cfg is None:
        raise ValueError("Unknown LLM provider")
    requested = (configured_model or cfg["model"]).strip()
    if not requested.endswith(":free"):
        raise ValueError("Zero-cost mode only permits OpenRouter model IDs ending in :free")
    available = _free_model_catalog()
    if requested in available:
        return requested
    family = [model for model in available if model.startswith(cfg["family_prefix"])]
    if family:
        # Stable selection makes runs reproducible while adapting to catalogue changes.
        return sorted(family)[0]
    raise RuntimeError(f"No currently listed free {provider.upper()} family model is available on OpenRouter")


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
    if provider not in ("gpt", "llama"):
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
        raise RuntimeError("OpenRouter refused the request; verify the selected model is free and account balance is not negative")
    if response.status_code == 429:
        raise RuntimeError("OpenRouter free-tier rate limit reached; the forecast will use the existing fallback")
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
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
    """Evaluate both free model families on small chronological samples.

    Hard cap: two cases per split per family. With two providers and three
    scheduled jobs/day this is at most 24 chat-completion requests/day.
    Catalogue lookups are separate and performed once per runner process.
    """
    cfg = provider_config()
    enabled = [name for name in ("gpt", "llama") if cfg[name]["enabled"]]
    max_cases = max(1, min(int(max_cases), MAX_FREE_CASES_PER_SPLIT))
    if not enabled:
        return {"available": False, "reason": "OpenRouter is not configured. Add OPENROUTER_API_KEY to GitHub Actions secrets.",
                "scores": {}, "providers": cfg, "max_cases_per_split": max_cases}
    if len(history) < 380:
        return {"available": False, "reason": "LLM evaluation requires at least 380 historical draws.",
                "scores": {}, "providers": cfg, "max_cases_per_split": max_cases}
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
        scores[provider] = {"validation": {}, "test": {}, "model": cfg[provider]["model"]}
        try:
            selected_model = resolve_free_model(provider)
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
                    errors.append(type(exc).__name__)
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
        "reason": None, "scores": scores, "providers": cfg,
        "validation_start_draw": history[validation_start]["draw_number"],
        "test_start_draw": history[test_start]["draw_number"],
        "max_cases_per_split": max_cases,
        "daily_request_budget_estimate": max_cases * 2 * len(enabled) * 3,
        "free_mode": True,
        "selection_note": "Free-only OpenRouter routes. LLM results are benchmark-only; no automatic promotion.",
    }
