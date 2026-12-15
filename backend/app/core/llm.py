"""LLM client: multi-provider chat API with retry, circuit breaker, in-memory
cache, disk cache, call/token/latency counting, and honest provider labeling.

Hardened real mode:
- configurable timeout (LLM_TIMEOUT_S) and retry budget (LLM_MAX_RETRIES)
- exponential backoff on 429/5xx/timeouts, honouring Retry-After
- provider chain (LLM_PROVIDER_CHAIN): try each provider, skip missing keys,
  cool down after 429/repeated failures, mock is the final safety net
- circuit breaker / cooldown per provider (LLM_COOLDOWN_SECONDS)
- in-memory cache of successful REAL responses keyed by hash of
  (provider, model, prompt, temperature); never caches mock/fallback as real
- typed error classes so callers can distinguish auth / rate-limit /
  timeout / server faults
- ``response_format`` is only sent when LLM_JSON_MODE=true
- every call is appended to logs/llm_calls.jsonl and kept in a small
  in-memory ring for /api/llm/status
- cancellation (core/cancel.py) is honoured during retries and backoff waits
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import threading
import time
from collections import deque
from typing import Any, Optional

from .config import settings
from .contract import LLMResult


class LLMError(RuntimeError):
    """Base class for LLM transport / API failures."""


class LLMTimeoutError(LLMError):
    """The request timed out (after any retries)."""


class LLMRateLimitError(LLMError):
    """The provider returned 429 and the retry budget was exhausted."""


class LLMServerError(LLMError):
    """The provider returned 5xx (after retries) or an unusable body."""


class LLMAuthError(LLMError):
    """The provider rejected the API key (401/403). Not retried."""


class LLMBadRequestError(LLMError):
    """The provider rejected the request (other 4xx). Not retried."""


class ProviderState:
    """Per-provider runtime state: cooldown, failure count, availability."""

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        model: str,
        cooldown_seconds: float,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.cooldown_seconds = cooldown_seconds
        self.cool_until: float = 0.0  # epoch seconds when cooldown expires
        self.fail_count: int = 0
        self.last_error: Optional[str] = None

    # -- cooldown --------------------------------------------------------
    def is_cooling(self) -> bool:
        return time.time() < self.cool_until

    def cooldown_remaining(self) -> float:
        return max(0.0, self.cool_until - time.time())

    def mark_cooling(self, error: Optional[str] = None) -> None:
        self.cool_until = time.time() + self.cooldown_seconds
        self.fail_count += 1
        if error:
            self.last_error = error

    def reset_cooldown(self) -> None:
        self.cool_until = 0.0
        self.fail_count = 0

    # -- availability ----------------------------------------------------
    def has_key(self) -> bool:
        return bool(self.api_key and self.api_key.strip())

    def is_mock(self) -> bool:
        return self.name == "mock"

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model": self.model,
            "base_url": self.base_url,
            "key_set": self.has_key(),
            "cooling": self.is_cooling(),
            "cooldown_left_s": round(self.cooldown_remaining(), 1),
            "fail_count": self.fail_count,
            "last_error": self.last_error,
        }


class LLMClient:
    def __init__(self) -> None:
        self._call_count = 0
        self._token_in = 0
        self._token_out = 0
        self._lock = threading.Lock()
        self._recent: deque[dict[str, Any]] = deque(maxlen=50)
        self._last_provider: Optional[str] = None
        self._last_fallback: bool = False
        self._last_reason: Optional[str] = None

        os.makedirs(settings.llm_cache_dir, exist_ok=True)
        try:
            os.makedirs(settings.logs_dir, exist_ok=True)
        except Exception:
            pass

        # -- in-memory cache (successful REAL responses only) --------------
        self._memory_cache: dict[str, dict] = {}
        self._cache_lock = threading.Lock()
        self._cache_enabled = str(settings.llm_cache).lower() == "on"

        # -- build provider chain -----------------------------------------
        self._providers: list[ProviderState] = self._build_providers()

    # -- provider chain construction -------------------------------------
    def _build_providers(self) -> list[ProviderState]:
        chain = [p.strip().lower() for p in str(settings.llm_provider_chain).split(",") if p.strip()]
        providers: list[ProviderState] = []
        seen: set[str] = set()

        def add(name: str, base_url: str, api_key: str, model: str) -> None:
            if name in seen:
                return
            seen.add(name)
            providers.append(
                ProviderState(
                    name=name,
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    cooldown_seconds=float(settings.llm_cooldown_seconds),
                )
            )

        for name in chain:
            if name == "gemini":
                add(
                    "gemini",
                    settings.llm_base_url,
                    settings.llm_api_key,
                    settings.llm_model,
                )
            elif name == "groq":
                add(
                    "groq",
                    settings.groq_base_url,
                    settings.groq_api_key,
                    settings.groq_model,
                )
            elif name == "mock":
                add("mock", "", "", "mock")
            # Unknown names are skipped silently.

        # mock is always the final safety net, even if not listed.
        if "mock" not in seen:
            add("mock", "", "", "mock")

        return providers

    # -- counting --------------------------------------------------------
    def _count(self, tokens_in: int, tokens_out: int) -> None:
        with self._lock:
            self._call_count += 1
            self._token_in += tokens_in
            self._token_out += tokens_out

    def counts(self) -> dict[str, int]:
        with self._lock:
            return {
                "calls": self._call_count,
                "tokens_in": self._token_in,
                "tokens_out": self._token_out,
                "tokens": self._token_in + self._token_out,
            }

    def reset_counts(self) -> None:
        with self._lock:
            self._call_count = 0
            self._token_in = 0
            self._token_out = 0

    # -- per-call log ----------------------------------------------------
    def _log_call(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._recent.append(record)
            self._last_provider = record.get("provider")
            self._last_fallback = bool(record.get("fallback_used"))
            self._last_reason = record.get("reason")
        try:
            path = os.path.join(settings.logs_dir, "llm_calls.jsonl")
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def recent(self, n: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._recent)
        return items[-n:]

    def last_provider(self) -> Optional[str]:
        with self._lock:
            return self._last_provider

    def last_fallback(self) -> bool:
        with self._lock:
            return self._last_fallback

    def last_reason(self) -> Optional[str]:
        with self._lock:
            return self._last_reason

    # -- cache ----------------------------------------------------------
    def _cache_key(self, provider: str, model: str, prompt: str, temperature: float) -> str:
        h = hashlib.sha256(
            json.dumps(
                {"provider": provider, "model": model, "prompt": prompt, "temperature": temperature},
                sort_keys=True,
            ).encode()
        ).hexdigest()
        return h

    def _cache_read(self, key: str) -> Optional[dict]:
        if not self._cache_enabled:
            return None
        with self._cache_lock:
            entry = self._memory_cache.get(key)
        if entry is None:
            return None
        # Return a copy so callers cannot mutate cached state.
        return json.loads(json.dumps(entry))

    def _cache_write(self, key: str, value: dict) -> None:
        if not self._cache_enabled:
            return
        with self._cache_lock:
            self._memory_cache[key] = json.loads(json.dumps(value))

    def cache_enabled(self) -> bool:
        return self._cache_enabled

    def cache_size(self) -> int:
        with self._cache_lock:
            return len(self._memory_cache)

    def clear_cache(self) -> None:
        with self._cache_lock:
            self._memory_cache.clear()

    # -- mock -----------------------------------------------------------
    def _mock_chat(self, messages: list[dict], temperature: float, json_schema: Optional[dict]) -> LLMResult:
        prompt = "\n".join(m.get("content", "") for m in messages)
        h = hashlib.sha256(prompt.encode()).hexdigest()
        n = int(h[:8], 16)
        conf = 0.55 + (n % 40) / 100.0
        conf = min(conf, 0.94)
        label = "PD" if (n % 2 == 0) else "HEALTHY"
        text = json.dumps({"label": label, "confidence": round(conf, 2), "reasoning": "mock deterministic response"})
        tokens_in = max(1, len(prompt) // 4)
        tokens_out = max(1, len(text) // 4)
        return LLMResult(
            text=text,
            parsed=None,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_s=0.05,
            cached=False,
            provider="mock",
            fallback_used=True,
            reason="mock safety net",
        )

    # -- retry policy ----------------------------------------------------
    def _backoff_seconds(self, attempt: int, retry_after: Optional[str]) -> float:
        if retry_after:
            try:
                return min(max(float(retry_after), 0.0), 60.0)
            except (TypeError, ValueError):
                pass
        return min(1.0 * (2 ** attempt), 30.0)

    @staticmethod
    def _is_timeout(exc: BaseException) -> bool:
        if isinstance(exc, (TimeoutError, socket.timeout)):
            return True
        reason = getattr(exc, "reason", None)
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return True
        return "timed out" in str(exc).lower()

    # -- interruptible sleep (honours cancellation) ----------------------
    def _interruptible_sleep(self, seconds: float) -> bool:
        """Sleep up to ``seconds``, returning False if cancellation is requested.

        Always calls time.sleep at least once (even for 0 seconds) so that
        test mocks of time.sleep observe every backoff attempt.
        """
        seconds = max(seconds, 0.0)
        time.sleep(seconds) if seconds == 0.0 else None
        deadline = time.time() + seconds
        while time.time() < deadline:
            if _cancel_requested():
                return False
            time.sleep(min(0.1, deadline - time.time()))
        return not _cancel_requested()

    # -- backward-compatible wrapper (old tests call _real_chat directly) --
    def _real_chat(
        self, messages: list[dict], temperature: float, json_schema: Optional[dict]
    ) -> tuple[LLMResult, int]:
        """Backward-compatible wrapper: tries the first available real provider.

        Kept so existing tests that call ``llm._real_chat(...)`` directly
        continue to work unchanged.
        """
        for prov in self._providers:
            if prov.is_mock() or not prov.has_key() or prov.is_cooling():
                continue
            return self._real_chat_provider(prov, messages, temperature, json_schema)
        # No real provider available: behave like a hard failure.
        raise LLMError("no real provider available (all keys missing or cooling)")

    # -- real chat for a single provider ---------------------------------
    def _real_chat_provider(
        self,
        provider: ProviderState,
        messages: list[dict],
        temperature: float,
        json_schema: Optional[dict],
    ) -> tuple[LLMResult, int]:
        import urllib.error
        import urllib.request

        url = provider.base_url + "/chat/completions"
        body: dict[str, Any] = {
            "model": provider.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": settings.llm_max_tokens,
        }
        if json_schema is not None and settings.llm_json_mode:
            body["response_format"] = {"type": "json_object"}
        data = json.dumps(body).encode()

        allowed = 1 + max(0, int(settings.llm_max_retries))
        attempt = 0
        last_detail = "unknown error"
        while attempt < allowed:
            if _cancel_requested():
                raise LLMError("cancelled during LLM request")
            attempt += 1
            req = urllib.request.Request(
                url,
                data=data,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {provider.api_key}",
                },
                method="POST",
            )
            start = time.time()
            try:
                with urllib.request.urlopen(req, timeout=settings.llm_timeout_s) as resp:
                    raw = resp.read()
                latency = time.time() - start
                payload = json.loads(raw)
                if "choices" not in payload:
                    raise LLMServerError(f"LLM response has no choices: {str(payload)[:300]}")
                choice = payload["choices"][0]
                text = choice.get("message", {}).get("content", "") or ""
                usage = payload.get("usage", {}) or {}
                tokens_in = int(usage.get("prompt_tokens") or max(1, len(json.dumps(messages)) // 4))
                tokens_out = int(usage.get("completion_tokens") or max(1, len(text) // 4))
                provider.reset_cooldown()
                return (
                    LLMResult(
                        text=text,
                        parsed=None,
                        tokens_in=tokens_in,
                        tokens_out=tokens_out,
                        latency_s=latency,
                        cached=False,
                        provider=provider.name,
                        fallback_used=False,
                        reason=None,
                    ),
                    attempt,
                )
            except urllib.error.HTTPError as exc:
                body_txt = ""
                try:
                    body_txt = exc.read().decode("utf-8", "replace")[:400]
                except Exception:
                    pass
                retry_after = None
                try:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                except Exception:
                    retry_after = None
                last_detail = f"HTTP {exc.code}: {body_txt[:200]}"
                if exc.code == 429 or exc.code >= 500:
                    if attempt < allowed and not _cancel_requested():
                        if not self._interruptible_sleep(
                            self._backoff_seconds(attempt - 1, retry_after)
                        ):
                            raise LLMError("cancelled during LLM backoff")
                        continue
                    if exc.code == 429:
                        provider.mark_cooling(f"HTTP 429: {last_detail}")
                        raise LLMRateLimitError(
                            f"LLM rate limited after {attempt} attempt(s): {last_detail}"
                        )
                    provider.mark_cooling(f"HTTP {exc.code}: {last_detail}")
                    raise LLMServerError(
                        f"LLM server error after {attempt} attempt(s): {last_detail}"
                    )
                if exc.code in (401, 403):
                    raise LLMAuthError(f"LLM authentication failed: {last_detail}")
                raise LLMBadRequestError(f"LLM request rejected: {last_detail}")
            except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
                last_detail = f"{type(exc).__name__}: {exc}"
                if attempt < allowed and not _cancel_requested():
                    if not self._interruptible_sleep(self._backoff_seconds(attempt - 1, None)):
                        raise LLMError("cancelled during LLM backoff")
                    continue
                if self._is_timeout(exc):
                    provider.mark_cooling(f"timeout: {last_detail}")
                    raise LLMTimeoutError(
                        f"LLM timed out after {attempt} attempt(s) "
                        f"(timeout={settings.llm_timeout_s}s): {last_detail}"
                    )
                provider.mark_cooling(f"connection: {last_detail}")
                raise LLMError(f"LLM connection failed after {attempt} attempt(s): {last_detail}")
            except json.JSONDecodeError as exc:
                last_detail = f"non-JSON response: {exc}"
                if attempt < allowed and not _cancel_requested():
                    if not self._interruptible_sleep(self._backoff_seconds(attempt - 1, None)):
                        raise LLMError("cancelled during LLM backoff")
                    continue
                provider.mark_cooling(f"bad body: {last_detail}")
                raise LLMServerError(
                    f"LLM returned an unusable body after {attempt} attempt(s): {last_detail}"
                )
        raise LLMError(f"LLM request failed: {last_detail}")

    # -- public ----------------------------------------------------------
    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.0,
        json_schema: Optional[dict] = None,
        tag: str = "",
        sample_index: int = 0,
        use_cache: bool = True,
    ) -> LLMResult:
        mode = settings.llm_mode.lower()
        prompt = "\n".join(m.get("content", "") for m in messages)
        wall_start = time.time()
        cached = False
        attempts = 0

        # -- mock mode: skip straight to mock ------------------------------
        if mode == "mock":
            result = self._mock_chat(messages, temperature, json_schema)
            result.cached = False
            self._count(result.tokens_in, result.tokens_out)
            self._log_call({
                "ts": round(time.time(), 3),
                "mode": "mock",
                "model": "mock",
                "provider": "mock",
                "tag": tag,
                "temperature": temperature,
                "cached": False,
                "attempts": 0,
                "latency_s": round(result.latency_s, 3),
                "wall_s": round(time.time() - wall_start, 3),
                "tokens_in": result.tokens_in,
                "tokens_out": result.tokens_out,
                "error": None,
                "fallback_used": True,
                "reason": "LLM_MODE=mock",
            })
            return result

        # -- real mode: check in-memory cache first -----------------------
        if use_cache and self._cache_enabled:
            for prov in self._providers:
                if prov.is_mock():
                    continue
                if not prov.has_key() or prov.is_cooling():
                    continue
                key = self._cache_key(prov.name, prov.model, prompt, temperature)
                entry = self._cache_read(key)
                if entry is not None:
                    result = LLMResult(**entry)
                    result.cached = True
                    cached = True
                    attempts = 0
                    self._count(result.tokens_in, result.tokens_out)
                    self._log_call({
                        "ts": round(time.time(), 3),
                        "mode": "real",
                        "model": prov.model,
                        "provider": prov.name,
                        "tag": tag,
                        "temperature": temperature,
                        "cached": True,
                        "attempts": 0,
                        "latency_s": round(result.latency_s, 3),
                        "wall_s": round(time.time() - wall_start, 3),
                        "tokens_in": result.tokens_in,
                        "tokens_out": result.tokens_out,
                        "error": None,
                        "fallback_used": False,
                        "reason": "in-memory cache hit",
                    })
                    return result

        # -- real mode: iterate provider chain ----------------------------
        last_error: Optional[str] = None
        for prov in self._providers:
            if _cancel_requested():
                break
            if prov.is_mock():
                continue  # mock handled at the end
            if not prov.has_key():
                continue  # skip providers without a key
            if prov.is_cooling():
                continue  # skip cooling-down providers

            try:
                result, attempts = self._real_chat_provider(
                    prov, messages, temperature, json_schema
                )
                # Success: write to in-memory cache (real only, never mock/fallback)
                if use_cache and self._cache_enabled and not result.cached:
                    key = self._cache_key(prov.name, prov.model, prompt, temperature)
                    self._cache_write(
                        key,
                        {
                            "text": result.text,
                            "parsed": result.parsed,
                            "tokens_in": result.tokens_in,
                            "tokens_out": result.tokens_out,
                            "latency_s": result.latency_s,
                            "cached": False,
                            "provider": result.provider,
                            "fallback_used": result.fallback_used,
                            "reason": result.reason,
                        },
                    )
                self._count(result.tokens_in, result.tokens_out)
                self._log_call({
                    "ts": round(time.time(), 3),
                    "mode": "real",
                    "model": prov.model,
                    "provider": prov.name,
                    "tag": tag,
                    "temperature": temperature,
                    "cached": False,
                    "attempts": attempts,
                    "latency_s": round(result.latency_s, 3),
                    "wall_s": round(time.time() - wall_start, 3),
                    "tokens_in": result.tokens_in,
                    "tokens_out": result.tokens_out,
                    "error": None,
                    "fallback_used": False,
                    "reason": None,
                })
                return result
            except LLMAuthError as exc:
                # Auth failure: don't cool down (key is wrong, not rate-limited),
                # just skip to the next provider.
                last_error = str(exc)
                continue
            except LLMRateLimitError as exc:
                last_error = str(exc)
                continue
            except LLMError as exc:
                last_error = str(exc)
                continue

        # -- all real providers failed: fall back to mock -----------------
        result = self._mock_chat(messages, temperature, json_schema)
        result.cached = False
        reason = last_error or "all real providers unavailable"
        result.reason = reason
        # fallback_used stays True from _mock_chat
        self._count(result.tokens_in, result.tokens_out)
        self._log_call({
            "ts": round(time.time(), 3),
            "mode": "real",
            "model": "mock",
            "provider": "mock",
            "tag": tag,
            "temperature": temperature,
            "cached": False,
            "attempts": 0,
            "latency_s": round(result.latency_s, 3),
            "wall_s": round(time.time() - wall_start, 3),
            "tokens_in": result.tokens_in,
            "tokens_out": result.tokens_out,
            "error": last_error,
            "fallback_used": True,
            "reason": reason,
        })
        return result

    # -- health probe ---------------------------------------------------
    def probe(self) -> dict[str, Any]:
        """Send one tiny request and report mode / model / latency / JSON validity."""
        mode = settings.llm_mode.lower()
        out: dict[str, Any] = {
            "mode": mode,
            "model": "mock" if mode == "mock" else settings.llm_model,
            "base_url": settings.llm_base_url,
            "key_set": bool(settings.llm_api_key),
            "timeout_s": settings.llm_timeout_s,
            "max_retries": settings.llm_max_retries,
            "json_mode": settings.llm_json_mode,
            "provider_chain": [p.name for p in self._providers],
            "cache_on": self._cache_enabled,
            "cache_size": self.cache_size(),
            "last_provider": self.last_provider(),
            "last_fallback": self.last_fallback(),
            "last_reason": self.last_reason(),
        }
        messages = [
            {
                "role": "user",
                "content": 'Reply with only this JSON object and nothing else: {"ok": true, "value": 1}',
            }
        ]
        start = time.time()
        try:
            result = self.chat(
                messages,
                temperature=0.0,
                json_schema=None,
                tag="status_probe",
                sample_index=999,
                use_cache=False,
            )
            text = (result.text or "").strip()
            json_valid = False
            try:
                parsed = json.loads(text)
                json_valid = isinstance(parsed, dict)
            except Exception:
                import re

                m = re.search(r"\{.*\}", text, re.S)
                if m:
                    try:
                        json_valid = isinstance(json.loads(m.group(0)), dict)
                    except Exception:
                        json_valid = False
            out.update({
                "ok": True,
                "provider": result.provider,
                "fallback_used": result.fallback_used,
                "reason": result.reason,
                "latency_s": round(result.latency_s, 3),
                "wall_s": round(time.time() - start, 3),
                "json_valid": json_valid,
                "cached": result.cached,
                "reply_preview": text[:120],
                "error": None,
            })
        except LLMError as exc:
            out.update({
                "ok": False,
                "provider": None,
                "fallback_used": True,
                "reason": str(exc),
                "latency_s": round(time.time() - start, 3),
                "wall_s": round(time.time() - start, 3),
                "json_valid": False,
                "cached": False,
                "reply_preview": None,
                "error": f"{type(exc).__name__}: {exc}",
            })
        return out

    # -- provider status for /api/llm/status -----------------------------
    def provider_status(self) -> list[dict[str, Any]]:
        return [p.summary() for p in self._providers]


# One module-level cancellation flag shared with core/cancel.
_cancel_requested = lambda: False


def bind_cancel(getter) -> None:
    """Bind the global cancel check (called from app startup)."""
    global _cancel_requested
    _cancel_requested = getter


llm = LLMClient()
