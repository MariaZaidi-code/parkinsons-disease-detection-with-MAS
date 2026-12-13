"""LLM client: OpenAI-compatible chat API with MOCK mode, disk cache, call/token/latency counting."""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any, Optional

from .config import settings
from .contract import LLMResult


class LLMClient:
    def __init__(self) -> None:
        self._call_count = 0
        self._token_in = 0
        self._token_out = 0
        self._lock = __import__("threading").Lock()
        os.makedirs(settings.llm_cache_dir, exist_ok=True)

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

    # -- real -----------------------------------------------------------
    def _real_chat(self, messages: list[dict], temperature: float, json_schema: Optional[dict]) -> LLMResult:
        import urllib.request

        url = settings.llm_base_url.rstrip("/") + "/chat/completions"
        body = {
            "model": settings.llm_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": settings.llm_max_tokens,
        }
        if json_schema is not None:
            body["response_format"] = {"type": "json_object"}
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {settings.llm_api_key}"},
            method="POST",
        )
        start = time.time()
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:  # nosec
                raw = resp.read()
        except Exception as exc:  # pragma: no cover - network
            raise RuntimeError(f"LLM request failed: {exc}") from exc
        latency = time.time() - start
        payload = json.loads(raw)
        choice = payload["choices"][0]
        text = choice.get("message", {}).get("content", "")
        usage = payload.get("usage", {})
        tokens_in = int(usage.get("prompt_tokens", len(text) // 4))
        tokens_out = int(usage.get("completion_tokens", len(text) // 4))
        return LLMResult(text=text, parsed=None, tokens_in=tokens_in, tokens_out=tokens_out, latency_s=latency, cached=False)

    # -- public ---------------------------------------------------------
    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.0,
        json_schema: Optional[dict] = None,
        tag: str = "",
        sample_index: int = 0,
    ) -> LLMResult:
        mode = settings.llm_mode.lower()
        prompt = "\n".join(m.get("content", "") for m in messages)

        if mode == "mock":
            result = self._mock_chat(messages, temperature, json_schema)
            result.cached = False
        else:
            key = self._cache_key(prompt, temperature, sample_index)
            cached = self._cache_read(key)
            if cached is not None:
                result = LLMResult(**cached)
                result.cached = True
            else:
                result = self._real_chat(messages, temperature, json_schema)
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
        return result


llm = LLMClient()
