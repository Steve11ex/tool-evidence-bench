"""Deterministic secret and PII redaction before dataset generation or sharing."""

from __future__ import annotations

import re

_RULES: list[tuple[re.Pattern[str], str]] = [
    # Bearer tokens
    (
        re.compile(r"(?i)(Authorization\s*[:=]\s*Bearer\s+|Bearer\s+)[A-Za-z0-9._\-+/=]{12,}"),
        r"\1<REDACTED_TOKEN>",
    ),
    # Provider-style API keys (OpenAI, Anthropic, GitHub, AWS)
    (
        re.compile(r"\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_\-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"),
        "<REDACTED_TOKEN>",
    ),
    # Generic password/secret/token assignments (env, CLI, JSON, INI)
    (
        re.compile(
            r'(?i)(["\']?\b(?:password|passwd|pwd|secret|api_?key|access_?token|auth_?token|client_?secret)\b["\']?\s*[:=]\s*)(["\']?)([^\s"\',;&}]{4,})\2'
        ),
        r"\1\2<REDACTED_SECRET>\2",
    ),
    # Private IPv4 ranges (RFC 1918)
    (
        re.compile(
            r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b"
        ),
        "<INTERNAL_IP>",
    ),
    # Email addresses
    (
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        "<REDACTED_EMAIL>",
    ),
    # Home directory paths (Windows, Linux, macOS)
    (
        re.compile(r"(?i)C:\\Users\\[^\\/\r\n:]+\\"),
        "<HOME>/",
    ),
    (
        re.compile(r"(?i)C:/Users/[^\\/\r\n:]+/"),
        "<HOME>/",
    ),
    (
        re.compile(r"/(?:home|Users)/[^/\r\n\s:]+/"),
        "<HOME>/",
    ),
]


def sanitize_text(text: str) -> str:
    """Redact common secrets, tokens, private IPs, emails, and home paths."""
    result = text
    for pattern, replacement in _RULES:
        result = pattern.sub(replacement, result)
    return result
