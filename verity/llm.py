"""Thin LLM wrapper.

Provider-agnostic over any OpenAI-compatible endpoint. Groq is the default
because it is fast and effectively free at this volume -- same choice as
Aura 2.0.

Everything here tracks tokens and latency, because cost-per-memo is one of
your reportable metrics.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "default_model": "llama-3.3-70b-versatile",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "key_env": "OPENAI_API_KEY",
        "default_model": "gpt-4o-mini",
    },
    "together": {
        "base_url": "https://api.together.xyz/v1",
        "key_env": "TOGETHER_API_KEY",
        "default_model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    },
}


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    latencies: list[float] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def median_latency(self) -> float:
        if not self.latencies:
            return 0.0
        s = sorted(self.latencies)
        n = len(s)
        return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2

    def summary(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "total_seconds": round(self.seconds, 2),
            "median_latency_s": round(self.median_latency(), 2),
        }


class LLM:
    def __init__(self, provider: str = None, model: str = None, temperature: float = 0.1):
        provider = provider or os.getenv("VERITY_PROVIDER", "groq")
        if provider not in PROVIDERS:
            raise ValueError(f"Unknown provider {provider!r}. Options: {list(PROVIDERS)}")
        cfg = PROVIDERS[provider]
        key = os.getenv(cfg["key_env"])
        if not key:
            # Streamlit Cloud's docs say root-level secrets are exposed as
            # env vars automatically, but community reports of this not
            # always working are common enough to be worth a direct
            # fallback rather than trusting it blindly.
            try:
                import streamlit as st
                key = st.secrets.get(cfg["key_env"])
            except Exception:
                pass
        if not key:
            raise RuntimeError(
                f"Set {cfg['key_env']} in your environment to use provider {provider!r}."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("pip install openai") from exc

        self.provider = provider
        self.model = model or os.getenv("VERITY_MODEL") or cfg["default_model"]
        self.temperature = temperature
        self.client = OpenAI(api_key=key, base_url=cfg["base_url"])
        self.usage = Usage()

    def complete(self, system: str, user: str, json_mode: bool = False,
                 max_tokens: int = 2000, _retries: int = 3) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        for attempt in range(_retries + 1):
            t0 = time.monotonic()
            try:
                resp = self.client.chat.completions.create(**kwargs)
            except Exception as exc:  # noqa: BLE001
                # Rate limits (429) are the one error worth waiting out rather
                # than retrying instantly -- an instant retry just hits the
                # same per-minute budget again. Groq's error message includes
                # a suggested wait; we use a fixed escalating backoff instead
                # of parsing it, since the exact error shape isn't guaranteed
                # stable across providers.
                is_rate_limit = "429" in str(exc) or "rate_limit" in str(exc).lower()
                if is_rate_limit and attempt < _retries:
                    time.sleep(2 ** (attempt + 1))  # 2s, 4s, 8s
                    continue
                raise
            dt = time.monotonic() - t0

            self.usage.calls += 1
            self.usage.seconds += dt
            self.usage.latencies.append(dt)
            if resp.usage:
                self.usage.prompt_tokens += resp.usage.prompt_tokens or 0
                self.usage.completion_tokens += resp.usage.completion_tokens or 0

            return resp.choices[0].message.content or ""

    def complete_json(self, system: str, user: str, max_tokens: int = 2000,
                      retries: int = 3) -> Any:
        """JSON completion with a repair retry.

        Models occasionally wrap JSON in prose or code fences even in JSON
        mode -- that case is handled by parsing and retrying below. Some
        providers' servers also reject malformed JSON outright with a 400
        error (Groq does this for some open-weight models under strict
        json_object mode) before we ever see raw text to repair. Both failure
        modes are caught here and treated the same way: tell the model what
        went wrong and retry, rather than letting either kind crash the run.
        """
        last_raw = ""
        last_err: Exception | None = None
        for attempt in range(retries + 1):
            try:
                raw = self.complete(system, user, json_mode=True, max_tokens=max_tokens)
            except Exception as exc:  # noqa: BLE001 -- provider error classes vary
                last_err = exc
                raw = ""
            else:
                last_raw = raw
                parsed = _try_parse_json(raw)
                if parsed is not None:
                    return parsed
                last_err = None

            hint = f" (error: {last_err})" if last_err else ""
            user = (
                f"{user}\n\nYour previous reply was not valid JSON{hint}. "
                f"Reply with ONLY a JSON object, no prose, no code fences, "
                f"no trailing commas, every key double-quoted."
            )
        raise ValueError(
            f"Model did not return valid JSON after {retries + 1} attempts: "
            f"{(last_raw[:400] if last_raw else last_err)}"
        )


def _try_parse_json(raw: str) -> Any | None:
    raw = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
    if fence:
        raw = fence.group(1).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Fall back to the outermost brace pair.
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(raw[start:end + 1])
        except json.JSONDecodeError:
            return None
    return None
