"""Offline-safe token counting with optional tiktoken support."""

from __future__ import annotations

import re

_CHUNK_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")

_ENCODER = None
_TIKTOKEN_CHECKED = False


def _get_encoder():
    global _ENCODER, _TIKTOKEN_CHECKED
    if not _TIKTOKEN_CHECKED:
        _TIKTOKEN_CHECKED = True
        try:
            import tiktoken  # type: ignore

            _ENCODER = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _ENCODER = None
    return _ENCODER


def count_tokens(text: str) -> tuple[int, str]:
    """Return ``(token_count, backend_name)``.

    Uses ``tiktoken`` (cl100k_base) when available locally, otherwise falls
    back to a deterministic regex estimator that requires no network access.
    """
    if not text:
        encoder = _get_encoder()
        return 0, "tiktoken:cl100k_base" if encoder is not None else "regex_fallback"

    encoder = _get_encoder()
    if encoder is not None:
        return len(encoder.encode(text, disallowed_special=())), "tiktoken:cl100k_base"

    return len(_CHUNK_RE.findall(text)), "regex_fallback"


def estimate_tokens(text: str) -> int:
    """Return only the integer token count for ``text``."""
    count, _ = count_tokens(text)
    return count
