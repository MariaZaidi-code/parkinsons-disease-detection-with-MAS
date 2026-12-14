"""LLM client: OpenAI-compatible chat API with MOCK mode, retries, disk cache, call/token/latency counting.

Hardened real mode:
- configurable timeout (LLM_TIMEOUT_S) and retry budget (LLM_MAX_RETRIES)
- exponential backoff on 429/5xx/timeouts, honouring Retry-After
- typed error classes so callers can distinguish auth / rate-limit /
  timeout / server faults
- ``response_format`` is only sent when LLM_JSON_MODE=true (not every
  provider supports it)
- every call is appended to logs/llm_calls.jsonl (latency, tokens, cache
  hit, attempts) and kept in a small in-memory ring for /api/llm/status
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


class LLMClient:
    def __init__(self) -> None:
        self._call_count = 0
        self._token_in = 0
        self._token_out = 0
        self._lock = threading.Lock()
        self._recent: deque[dict[str, Any]] = deque(maxlen=50)
        os.makedirs(settings.llm_cache_dir, exist_ok=True)
        try:
            os.makedirs(settings.logs_dir, exist_ok=True)
        except Exception:
            pass

    # -- counting -------------------------------------------------------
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

    # -- per-call log ---------------------------------------------------
    def _log_call(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._recent.append(record)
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

    # -- cache ----------------------------------------------------------
    def _cache_key(self, prompt: str, temperature: float, sample_index: int) -> str:
        h = hashlib.sha256(
            json.dumps({"prompt": prompt, "temperature": temperature, "sample": sample_index}, sort_keys=True).encode()
        ).hexdigest()
        return os.path.join(settings.llm_cache_dir, f"{h}.json")

    def _cache_read(self, key: str) -> Optional[dict]:
        try:
            with open(key, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def _cache_write(self, key: str, value: dict) -> None:
        try:
            with open(key, "w", encoding="utf-8") as f:
                json.dump(value, f)
        except Exception:
            pass

    # -- mock -----------------------------------------------------------
    def _mock_chat(self, messages: list[dict], temperature: float, json_schema: Optional[dict]) -> LLMResult:
        prompt = "\n".join(m.get("content", "") for m in messages)
        # Deterministic plausible JSON derived from the prompt hash.
        h = hashlib.sha256(prompt.encode()).hexdigest()
        n = int(h[:8], 16)
        conf = 0.55 + (n % 40) / 100.0  # 0.55..0.94
        conf = min(conf, 0.94)
        label = "PD" if (n % 2 == 0) else "HEALTHY"
        text = json.dumps({"label": label, "confidence": round(conf, 2), "reasoning": "mock deterministic response"})
        tokens_in = max(1, len(prompt) // 4)
        tokens_out = max(1, len(text) // 4)
        latency = 0.05
        return LLMResult(text=text, parsed=None, tokens_in=tokens_in, tokens_out=tokens_out, latency_s=latency, cached=False)

    # -- retry policy ---------------------------------------------------
    def _backoff_seconds(self, attempt: int, retry_after: Optional[str]) -> float:
        """Exponential backoff, capped; honours a Retry-After hint when present."""
        if retry_after:
            try:
                return min(max(float(retry_after), 0.0), 60.0)
            except (TypeError, ValueError):
                pass
        return min(1.0 * (2**attempt), 30.0)

    @staticmethod
    def _is_timeout(exc: BaseException) -> bool:
        if isinstance(exc, (TimeoutError, socket.timeout)):
            return True
        reason = getattr(exc, "reason", None)
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return True
        return "timed out" in str(exc).lower()

    # -- providers --------------------------------------------------------
    def _providers(self) -> list[dict[str, str]]:
        """Ordered cloud providers for real mode (no local models).

        Order: the configured primary provider (Groq when GROQ_API_KEY is
        present — see config.get_settings), then OpenRouter, then the
        OmniRoute gateway when configured/reachable. ``chat()`` tries each
        in turn and only fails when every provider fails, so a network
        block or dead key on one provider (e.g. Groq 403s from some
        networks) does not take answering down.
        """
        providers: list[dict[str, str]] = []

        def add(name: str, base_url: str, api_key: str, model: str) -> None:
            if not base_url or not model:
                return
            ident = (base_url.rstrip("/"), model)
            if any((p["base_url"].rstrip("/"), p["model"]) == ident for p in providers):
                return
            providers.append(
                {"name": name, "base_url": base_url, "api_key": api_key, "model": model}
            )

        add("primary", settings.llm_base_url, settings.llm_api_key, settings.llm_model)
        groq_key = os.environ.get("GROQ_API_KEY", "")
        if groq_key:
            add(
                "groq",
                "https://api.groq.com/openai/v1",
                groq_key,
                os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
            )
        openrouter_key = os.environ.get("OPENROUTER_API_KEY", "")
        if openrouter_key:
            # Default to the fast paid Llama instruct model: the free router
            # (openrouter/free) queues on shared capacity and its reasoning
            # models often return empty content. Override with
            # OPENROUTER_MODEL=openrouter/free to stay on the free tier.
            add(
                "openrouter",
                "https://openrouter.ai/api/v1",
                openrouter_key,
                os.environ.get("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct"),
            )
        omni_key = os.environ.get("OMNIROUTE_API_KEY", "")
        omni_base = os.environ.get("OMNIROUTE_BASE_URL", "")
        if omni_key or omni_base:
            add(
                "omniroute",
                omni_base or "http://localhost:20128/v1",
                omni_key or "sk-dummy",
                os.environ.get("OMNIROUTE_MODEL", settings.llm_model),
            )
        return providers

    # -- real -----------------------------------------------------------
    def _real_chat(
        self,
        messages: list[dict],
        temperature: float,
        json_schema: Optional[dict],
        provider: Optional[dict[str, str]] = None,
    ) -> tuple[LLMResult, int]:
        """Perform the request with retries. Returns (result, attempts_used)."""
        import urllib.error
        import urllib.request

        if provider is None:
            provider = {
                "base_url": settings.llm_base_url,
                "api_key": settings.llm_api_key,
                "model": settings.llm_model,
            }
        url = provider["base_url"].rstrip("/") + "/chat/completions"
        body: dict[str, Any] = {
            "model": provider["model"],
            "messages": messages,
            "temperature": temperature,
            "max_tokens": settings.llm_max_tokens,
        }
        # response_format is not universally supported - only opt in explicitly.
        if json_schema is not None and settings.llm_json_mode:
            body["response_format"] = {"type": "json_object"}
        data = json.dumps(body).encode()

        allowed = 1 + max(0, int(settings.llm_max_retries))
        attempt = 0
        last_detail = "unknown error"
        while attempt < allowed:
            attempt += 1
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {provider['api_key']}"},
                method="POST",
            )
            start = time.time()
            try:
                with urllib.request.urlopen(req, timeout=settings.llm_timeout_s) as resp:  # nosec
                    raw = resp.read()
                latency = time.time() - start
                payload = json.loads(raw)
                if "choices" not in payload:
                    raise LLMServerError(f"LLM response has no choices: {str(payload)[:300]}")
                choice = payload["choices"][0]
                text = choice.get("message", {}).get("content", "") or ""
                if not text.strip():
                    # Some routed models burn max_tokens on hidden reasoning
                    # and return empty content. That is a retryable server
                    # fault, never a cacheable success (an empty cache entry
                    # poisoned every repeat ask with an instant fallback).
                    last_detail = "empty content in LLM response"
                    if attempt < allowed:
                        time.sleep(self._backoff_seconds(attempt - 1, None))
                        continue
                    raise LLMServerError(
                        f"LLM returned empty content after {attempt} attempt(s)"
                    )
                usage = payload.get("usage", {}) or {}
                tokens_in = int(usage.get("prompt_tokens") or max(1, len(json.dumps(messages)) // 4))
                tokens_out = int(usage.get("completion_tokens") or max(1, len(text) // 4))
                return (
                    LLMResult(
                        text=text,
                        parsed=None,
                        tokens_in=tokens_in,
                        tokens_out=tokens_out,
                        latency_s=latency,
                        cached=False,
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
                    if attempt < allowed:
                        time.sleep(self._backoff_seconds(attempt - 1, retry_after))
                        continue
                    if exc.code == 429:
                        raise LLMRateLimitError(f"LLM rate limited after {attempt} attempt(s): {last_detail}")
                    raise LLMServerError(f"LLM server error after {attempt} attempt(s): {last_detail}")
                if exc.code in (401, 403):
                    raise LLMAuthError(f"LLM authentication failed: {last_detail}")
                raise LLMBadRequestError(f"LLM request rejected: {last_detail}")
            except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
                last_detail = f"{type(exc).__name__}: {exc}"
                # A refused localhost gateway (e.g. OmniRoute not started)
                # will not come back within the retry window — fail fast so
                # the chain moves on instead of sleeping through retries on
                # every LLM call.
                exc_text = str(exc).lower()
                if ("127.0.0.1" in url or "localhost" in url) and (
                    "refused" in exc_text or "10061" in exc_text
                ):
                    raise LLMError(f"LLM local gateway refused connection: {last_detail}")
                if attempt < allowed:
                    time.sleep(self._backoff_seconds(attempt - 1, None))
                    continue
                if self._is_timeout(exc):
                    raise LLMTimeoutError(
                        f"LLM timed out after {attempt} attempt(s) "
                        f"(timeout={settings.llm_timeout_s}s): {last_detail}"
                    )
                raise LLMError(f"LLM connection failed after {attempt} attempt(s): {last_detail}")
            except json.JSONDecodeError as exc:
                # A 200 with a non-JSON body: treat as server fault, retryable.
                last_detail = f"non-JSON response: {exc}"
                if attempt < allowed:
                    time.sleep(self._backoff_seconds(attempt - 1, None))
                    continue
                raise LLMServerError(f"LLM returned an unusable body after {attempt} attempt(s): {last_detail}")
        raise LLMError(f"LLM request failed: {last_detail}")

    # -- public ---------------------------------------------------------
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

        used_provider: Optional[dict[str, str]] = None
        if mode == "mock":
            result = self._mock_chat(messages, temperature, json_schema)
            result.cached = False
        else:
            key = self._cache_key(prompt, temperature, sample_index)
            cached_payload = self._cache_read(key) if use_cache else None
            if cached_payload is not None and not (cached_payload.get("text") or "").strip():
                # Poisoned entry (empty content cached as success): miss.
                cached_payload = None
            if cached_payload is not None:
                result = LLMResult(**cached_payload)
                result.cached = True
                cached = True
                attempts = 0
            else:
                # Provider chain: Groq -> OpenRouter -> OmniRoute. A dead
                # key or network block on one provider falls through to
                # the next instead of failing the whole answer.
                last_error: Optional[LLMError] = None
                for provider in self._providers():
                    try:
                        result, provider_attempts = self._real_chat(
                            messages, temperature, json_schema, provider
                        )
                        attempts += provider_attempts
                        used_provider = provider
                        break
                    except LLMError as exc:
                        last_error = exc
                        attempts += 1
                        continue
                else:
                    if last_error is not None:
                        raise last_error
                    raise LLMError("no LLM provider configured")
                if (result.text or "").strip():
                    self._cache_write(
                        key,
                        {
                            "text": result.text,
                            "parsed": result.parsed,
                            "tokens_in": result.tokens_in,
                            "tokens_out": result.tokens_out,
                            "latency_s": result.latency_s,
                            "cached": False,
                        },
                    )

        self._count(result.tokens_in, result.tokens_out)
        self._log_call(
            {
                "ts": round(time.time(), 3),
                "mode": mode,
                "model": "mock" if mode == "mock" else (used_provider or {}).get("model", settings.llm_model),
                "provider": "mock" if mode == "mock" else (used_provider or {}).get("name", "primary"),
                "tag": tag,
                "temperature": temperature,
                "cached": cached,
                "attempts": attempts,
                "latency_s": round(result.latency_s, 3),
                "wall_s": round(time.time() - wall_start, 3),
                "tokens_in": result.tokens_in,
                "tokens_out": result.tokens_out,
                "error": None,
            }
        )
        return result

    # -- health probe ---------------------------------------------------
    def probe(self) -> dict[str, Any]:
        """Send one tiny request and report mode / model / latency / JSON validity."""
        mode = settings.llm_mode.lower()
        providers = self._providers()
        out: dict[str, Any] = {
            "mode": mode,
            "model": "mock" if mode == "mock" else settings.llm_model,
            "base_url": settings.llm_base_url,
            "providers": [p["name"] for p in providers],
            "key_set": any(bool(p["api_key"]) for p in providers),
            "timeout_s": settings.llm_timeout_s,
            "max_retries": settings.llm_max_retries,
            "json_mode": settings.llm_json_mode,
        }
        messages = [
            {
                "role": "user",
                "content": 'Reply with only this JSON object and nothing else: {"ok": true, "value": 1}',
            }
        ]
        start = time.time()
        try:
            # use_cache=False: a readiness probe must prove live connectivity.
            result = self.chat(
                messages, temperature=0.0, json_schema=None, tag="status_probe", sample_index=999, use_cache=False
            )
            text = (result.text or "").strip()
            json_valid = False
            try:
                parsed = json.loads(text)
                json_valid = isinstance(parsed, dict)
            except Exception:
                # tolerate prose around a JSON object
                import re

                m = re.search(r"\{.*\}", text, re.S)
                if m:
                    try:
                        json_valid = isinstance(json.loads(m.group(0)), dict)
                    except Exception:
                        json_valid = False
            out.update(
                {
                    "ok": True,
                    "latency_s": round(result.latency_s, 3),
                    "wall_s": round(time.time() - start, 3),
                    "json_valid": json_valid,
                    "cached": result.cached,
                    "reply_preview": text[:120],
                    "error": None,
                }
            )
        except LLMError as exc:
            out.update(
                {
                    "ok": False,
                    "latency_s": round(time.time() - start, 3),
                    "wall_s": round(time.time() - start, 3),
                    "json_valid": False,
                    "cached": False,
                    "reply_preview": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        return out


llm = LLMClient()
