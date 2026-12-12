"""Groq LLM / VLM client with model fallback chain, rate-limit cooldowns and retries.

Every logical call walks the configured model list. A model that answers 429 is put on
cooldown (using Groq's retry-after); if *every* model is cooling down we wait for the
earliest one instead of failing, until LLM_CALL_DEADLINE_S is exhausted.
"""
import asyncio
import logging
import random
import re
import time
from dataclasses import dataclass, field

import httpx

from app.config import settings
from app.utils.text import parse_json

log = logging.getLogger(__name__)


class LLMUnavailable(Exception):
    """All models failed for this call."""


@dataclass
class LLMResult:
    text: str
    model: str
    usage: dict = field(default_factory=dict)


_cooldowns: dict[str, float] = {}
_semaphore: asyncio.Semaphore | None = None
_http: httpx.AsyncClient | None = None


def _sem() -> asyncio.Semaphore:
    global _semaphore
    if _semaphore is None:
        _semaphore = asyncio.Semaphore(settings.LLM_MAX_CONCURRENCY)
    return _semaphore


def _client() -> httpx.AsyncClient:
    global _http
    if _http is None:
        _http = httpx.AsyncClient(
            base_url=settings.GROQ_BASE_URL,
            timeout=httpx.Timeout(settings.LLM_TIMEOUT_S, connect=15),
            headers={"Authorization": f"Bearer {settings.GROQ_API_KEY}"},
        )
    return _http


async def close() -> None:
    global _http
    if _http is not None:
        await _http.aclose()
        _http = None


def _retry_after(resp: httpx.Response) -> float:
    h = resp.headers.get("retry-after")
    if h:
        try:
            return min(float(h), 120.0)
        except ValueError:
            pass
    m = re.search(r"try again in ([\d.]+)(ms|s|m)", resp.text)
    if m:
        v = float(m.group(1))
        return min({"ms": v / 1000, "s": v, "m": v * 60}[m.group(2)], 120.0)
    return 10.0


_THINK = re.compile(r"<think>.*?</think>", re.S)
_CITE = re.compile(r"【\s*(S\d+|E\d+(?:\.\d+)?)[^】]*】")


def _clean(text: str) -> str:
    """Strip reasoning blocks (qwen) and normalise fullwidth citations 【S1†L3】 → [S1] (gpt-oss)."""
    text = _THINK.sub("", text)
    if "<think>" in text:  # unterminated reasoning
        text = text.split("</think>")[-1] if "</think>" in text else ""
    text = re.sub("[\u200b\u2060\ufeff]", "", text)  # invisible characters, which would hide citations from us
    # [ S1 ] → [S1], [S1, S2] → [S1][S2]; joiners are only dropped here, because some scripts need them
    text = re.sub(r"\[((?:[\s\u200c\u200d,;]*S\d+)+[\s\u200c\u200d]*)\]", lambda m: "".join(f"[{x}]" for x in re.findall(r"S\d+", m[1])), text)
    text = re.sub(r"\s*【[\d:–\-\s]+】", "", text)  # a time used as a citation
    return _CITE.sub(lambda m: f"[{m.group(1)}]", text).strip()


def _tier_models(tier: str) -> list[str]:
    if tier == "fast":
        return settings.llm_fast_models
    if tier == "vision":
        return settings.vlm_models
    return settings.llm_models


async def chat(
    messages: list[dict],
    *,
    tier: str = "main",
    json_mode: bool = False,
    max_tokens: int = 1500,
    temperature: float = 0.1,
    reasoning_effort: str | None = None,
) -> LLMResult:
    """Call Groq with fallback across the tier's models. Raises LLMUnavailable only when
    every model failed and the deadline expired."""
    if not settings.GROQ_API_KEY:
        raise LLMUnavailable("GROQ_API_KEY is not configured")

    models = _tier_models(tier)
    deadline = time.monotonic() + settings.LLM_CALL_DEADLINE_S
    errors: list[str] = []
    use_json = json_mode
    hard_failed: set[str] = set()  # models that rejected this request for non-transient reasons

    while time.monotonic() < deadline:
        attempted = False
        for model in models:
            if model in hard_failed:
                continue
            if _cooldowns.get(model, 0) > time.monotonic():
                continue
            attempted = True
            body: dict = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if use_json:
                body["response_format"] = {"type": "json_object"}
            if "gpt-oss" in model:
                body["reasoning_effort"] = reasoning_effort or ("low" if tier == "fast" else "medium")
                body["max_tokens"] = max_tokens + 1024  # reasoning tokens count against the limit
            try:
                async with _sem():
                    resp = await _client().post("/chat/completions", json=body)
            except (httpx.TimeoutException, httpx.TransportError) as e:
                errors.append(f"{model}: {type(e).__name__}")
                _cooldowns[model] = time.monotonic() + 5
                continue

            if resp.status_code == 200:
                data = resp.json()
                text = _clean(data["choices"][0]["message"].get("content") or "")
                if not text:
                    errors.append(f"{model}: empty content")
                    hard_failed.add(model)
                    continue
                if json_mode:
                    try:
                        parse_json(text)
                    except ValueError:
                        errors.append(f"{model}: invalid json")
                        hard_failed.add(model)
                        continue
                return LLMResult(text=text, model=model, usage=data.get("usage", {}))

            detail = resp.text[:300]
            if resp.status_code == 429:
                wait = _retry_after(resp)
                # daily-limit exhaustion → park the model for a long time
                if "per day" in detail.lower() or "tpd" in detail.lower() or "rpd" in detail.lower():
                    wait = max(wait, 600)
                _cooldowns[model] = time.monotonic() + wait
                errors.append(f"{model}: 429 ({wait:.0f}s)")
            elif resp.status_code == 413 or "context_length" in detail or "too large" in detail.lower():
                hard_failed.add(model)
                errors.append(f"{model}: request too large")
            elif resp.status_code == 400 and use_json and "json" in detail.lower():
                use_json = False  # retry the chain in free-text mode, we still parse leniently
                errors.append(f"{model}: json mode rejected")
            elif resp.status_code in (400, 404, 422) and ("model" in detail.lower() or "decommission" in detail):
                hard_failed.add(model)
                errors.append(f"{model}: {resp.status_code} {detail[:120]}")
            elif resp.status_code in (401, 403):
                raise LLMUnavailable(f"Groq auth failed ({resp.status_code}): {detail[:200]}")
            else:
                _cooldowns[model] = time.monotonic() + 3
                errors.append(f"{model}: {resp.status_code} {detail[:120]}")

        remaining = [m for m in models if m not in hard_failed]
        if not remaining:
            break
        if not attempted or all(_cooldowns.get(m, 0) > time.monotonic() for m in remaining):
            soonest = min(_cooldowns.get(m, 0) for m in remaining) - time.monotonic()
            wait = max(0.5, soonest) + random.uniform(0, 0.5)
            if time.monotonic() + wait > deadline:
                break
            log.info("All %s models cooling down, waiting %.1fs", tier, wait)
            await asyncio.sleep(wait)

    log.error("LLM call failed: %s", "; ".join(errors[-8:]))
    raise LLMUnavailable("; ".join(errors[-8:]) or "no models available")


async def chat_json(messages: list[dict], **kw) -> tuple[dict | list, str]:
    res = await chat(messages, json_mode=True, **kw)
    return parse_json(res.text), res.model


async def vision(prompt: str, images_b64: list[tuple[str, str]], *, system: str | None = None,
                 max_tokens: int = 1200) -> LLMResult:
    """images_b64: list of (mime, base64)."""
    content: list[dict] = [{"type": "text", "text": prompt}]
    for mime, b64 in images_b64[:5]:  # Groq accepts up to 5 images per request
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": content})
    return await chat(messages, tier="vision", max_tokens=max_tokens, temperature=0.1)


async def health() -> dict:
    return {
        "configured": bool(settings.GROQ_API_KEY),
        "cooling_down": {m: round(t - time.monotonic(), 1) for m, t in _cooldowns.items() if t > time.monotonic()},
    }
