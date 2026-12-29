"""Zero-dependency OpenAI-compatible and deterministic rule compaction backends."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

from .prompts import build_messages
from .rules import compact_rules, format_short_deterministic_ex, strip_ansi
from .tokenizer import count_tokens

_THINK_BLOCK_RE = re.compile(r"^\s*(?:<think>[\s\S]*?</think>\s*)+", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^\s*```[A-Za-z0-9_.\-]*\r?\n([\s\S]*?)\r?\n```\s*$")


def strip_thinking_and_fences(text: str) -> str:
    """Strip leading ``<think>...</think>`` blocks and outer markdown code fences."""
    cleaned = (text or "").strip()
    cleaned = _THINK_BLOCK_RE.sub("", cleaned).strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


def resolve_provider_config(
    provider: str = "custom",
    base_url: str = "",
    model: str = "",
    api_key: str = "",
) -> tuple[str, str, str]:
    """Resolve ``(base_url, model, api_key)`` from explicit args or env vars."""
    prov = (provider or "custom").lower()
    if prov == "minimax":
        resolved_url = base_url or os.environ.get("MINIMAX_BASE_URL", "https://api.minimaxi.com/v1")
        resolved_model = model or os.environ.get("MINIMAX_MODEL", "deepseek-flash")
        resolved_key = api_key or os.environ.get("MINIMAX_API_KEY", "")
    elif prov == "deepseek":
        resolved_url = base_url or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
        resolved_model = model or "deepseek-chat"
        resolved_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
    elif prov == "ollama":
        resolved_url = base_url or "http://127.0.0.1:11434/v1"
        resolved_model = model or "qwen2.5:3b"
        resolved_key = api_key or "ollama"
    elif prov == "custom":
        resolved_url = base_url or os.environ.get("TEACHER_BASE_URL", "http://127.0.0.1:11434/v1")
        resolved_model = model or os.environ.get("TEACHER_MODEL", "qwen2.5:3b")
        resolved_key = api_key or os.environ.get("TEACHER_API_KEY", "ollama")
    else:
        raise ValueError(f"Unsupported provider: {provider}")
    return resolved_url, resolved_model, resolved_key


class RulesBackend:
    """Deterministic Layer 1 + Layer 2 backend exposing the same interface as LLM backends."""

    model = "rules-v0.1"

    def __init__(self, bypass_chars: int = 500, max_lines: int = 40) -> None:
        self.bypass_chars = bypass_chars
        self.max_lines = max_lines

    def compact(self, cmd: str, exit_code: int, raw_output: str) -> dict[str, object]:
        t0 = time.perf_counter()
        result = compact_rules(
            raw_output=raw_output,
            cmd=cmd,
            exit_code=exit_code,
            bypass_chars=self.bypass_chars,
            max_lines=self.max_lines,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "compacted": str(result["compacted"]),
            "latency_ms": latency_ms,
            "model": self.model,
            "mode": str(result["mode"]),
            "error": None,
        }


class OpenAICompatBackend:
    """OpenAI-compatible chat-completions client using only Python stdlib.

    Works with Ollama (``http://localhost:11434/v1``), ``llama-server``, vLLM,
    DeepSeek, Gemini OpenAI-compatible endpoints, and similar servers.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "ollama",
        timeout: int = 60,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        min_llm_tokens: int = 0,
        short_log_policy: str = "passthrough",
    ) -> None:
        if short_log_policy not in ("passthrough", "deterministic"):
            raise ValueError(f"Unsupported short_log_policy: {short_log_policy}")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.min_llm_tokens = int(min_llm_tokens)
        self.short_log_policy = short_log_policy

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def compact_messages(self, messages: list[dict[str, str]]) -> dict[str, object]:
        """Send an explicit chat messages list and return normalized response metadata."""
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        request = urllib.request.Request(self._endpoint(), data=body, headers=headers, method="POST")

        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                raw_resp = resp.read().decode("utf-8")
            data = json.loads(raw_resp)
            content = strip_thinking_and_fences(data["choices"][0]["message"].get("content") or "")
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "compacted": content,
                "latency_ms": latency_ms,
                "model": self.model,
                "error": None,
            }
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "compacted": "",
                "latency_ms": latency_ms,
                "model": self.model,
                "error": f"HTTP {exc.code}: {detail[:300]}",
            }
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "compacted": "",
                "latency_ms": latency_ms,
                "model": self.model,
                "error": f"{type(exc).__name__}: {exc}",
            }

    def compact(self, cmd: str, exit_code: int, raw_output: str) -> dict[str, object]:
        raw_tok, tok_name = count_tokens(raw_output)
        tok_degraded = tok_name != "tiktoken:cl100k_base"
        fallback_reason = "tokenizer_regex_fallback" if tok_degraded else None
        if self.min_llm_tokens > 0 and raw_tok < self.min_llm_tokens:
            t0 = time.perf_counter()
            if self.short_log_policy == "deterministic":
                ex = format_short_deterministic_ex(raw_output, cmd=cmd, exit_code=exit_code)
                compacted = str(ex["compacted"])
                truncated = bool(ex["truncated"])
                omitted_lines = int(ex["omitted_lines"])
                evidence_lines = ex["evidence_lines"]
                status = ex["status"]
            else:
                compacted = strip_ansi(raw_output).strip()
                truncated = False
                omitted_lines = 0
                evidence_lines = []
                status = None
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "compacted": compacted,
                "latency_ms": latency_ms,
                "model": f"{self.model}:{self.short_log_policy}",
                "mode": self.short_log_policy,
                "route_mode": self.short_log_policy,
                "exit_code": exit_code,
                "status": status,
                "truncated": truncated,
                "omitted_lines": omitted_lines,
                "evidence_lines": evidence_lines,
                "raw_ref": None,
                "tokenizer": tok_name,
                "tokenizer_degraded": tok_degraded,
                "fallback_reason": fallback_reason,
                "error": None,
            }
        messages = build_messages(cmd=cmd, exit_code=exit_code, raw_output=raw_output)
        res = self.compact_messages(messages)
        res.update(
            {
                "mode": "llm",
                "route_mode": "llm",
                "exit_code": exit_code,
                "truncated": False,
                "omitted_lines": 0,
                "raw_ref": None,
                "tokenizer": tok_name,
                "tokenizer_degraded": tok_degraded,
                "fallback_reason": fallback_reason,
            }
        )
        return res
