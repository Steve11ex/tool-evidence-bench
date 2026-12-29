"""Deterministic Track A, Track B, and diagnostic adapters.

All Track A baselines strictly consume ONLY ``(cmd, exit_code, raw_output)``.
Only Track B ``run_lexical_retrieval`` receives ``question``.
"""

from __future__ import annotations

import re
import time
from typing import Any

from compactor.backends import RulesBackend
from compactor.rules import strip_ansi
from compactor.tokenizer import count_tokens

from . import make_compressor_record
from .integrity import has_control_tokens

_QUERY_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:\-]+")
_EXIT_SUMMARY_RE = re.compile(
    r"(?:"
    r"exit(?:_|\s+)code[:=\s]+\d+|returned non-zero|exited with code"
    r"|\b\d+\s+(?:passed|failed|errors?|warnings?|skipped|xfailed|xpassed|matched|matches)\b"
    r"|short test summary info|^=+\s*.*\s*=+$|^Found\s+\d+\s+(?:warning|error)"
    r"|^warning:|^error(?:\[E\d+\])?:|^Summary:|^Total:|^Test Suites:|^Tests:"
    r")",
    re.IGNORECASE,
)

# Minimal English + question/policy boilerplate stopwords for lexical retrieval.
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "where",
        "which", "what", "who", "whom", "whose", "how", "why", "is", "are", "was",
        "were", "be", "been", "being", "do", "does", "did", "have", "has", "had",
        "can", "could", "should", "would", "will", "shall", "may", "might", "must",
        "in", "on", "at", "to", "for", "from", "of", "by", "with", "about", "into",
        "over", "under", "between", "after", "before", "during", "only", "also",
        "any", "all", "both", "each", "no", "not", "none", "more", "less", "than",
        "that", "this", "these", "those", "it", "its", "they", "them", "their",
        "as", "up", "out", "so", "too", "very", "just", "per", "via",
        "policy", "return", "answer", "question", "output", "raw", "command",
        "respond", "strictly", "json", "exact", "value", "number", "count",
        "list", "string", "true", "false", "yes", "insufficient_info", "insufficient",
        "reported", "report", "present", "presents", "found", "based", "using",
        "according", "state", "whether", "give", "provide", "identify", "determine",
        "total", "many", "much", "line", "lines",
    }
)


def _whitelisted(sample: dict[str, Any]) -> tuple[str, str, str, int, str]:
    sid = str(sample.get("id") or sample.get("sample_id") or "unknown")
    split = str(sample.get("split") or "unknown")
    cmd = str(sample["cmd"])
    exit_code = int(sample["exit_code"])
    raw_output = str(sample["raw_output"])
    return sid, split, cmd, exit_code, raw_output


def run_raw(
    sample: dict[str, Any],
    *,
    run_id: str = "dev",
    run_config_sha256: str | None = None,
) -> dict[str, Any]:
    """Track A reference ceiling: pass ``raw_output`` unchanged."""
    sid, split, _cmd, _ec, raw_output = _whitelisted(sample)
    raw_tok, _ = count_tokens(raw_output)
    return make_compressor_record(
        run_id=run_id,
        run_config_sha256=run_config_sha256,
        record_status="ok",
        sample_id=sid,
        split=split,
        method="raw",
        track="A",
        question_id=None,
        model_revision="raw-passthrough-v1",
        quantization="none",
        runtime="deterministic",
        role_token_escape_policy="none_passthrough",
        input_has_control_tokens=has_control_tokens(raw_output),
        output_has_control_tokens=has_control_tokens(raw_output),
        rendered_prompt_sha256=None,
        route_mode="passthrough",
        compress_calls=0,
        raw_response=raw_output,
        presented_output=raw_output,
        input_tokens_cl100k=raw_tok,
        rendered_input_tokens_cl100k=raw_tok,
        output_tokens_cl100k=raw_tok,
        input_tokens_native=None,
        runtime_prompt_tokens=None,
        output_tokens_native=None,
        latency_ms=0.0,
        warm_latency_ms=0.0,
    )


def run_metadata_only(
    sample: dict[str, Any],
    *,
    run_id: str = "dev",
    run_config_sha256: str | None = None,
) -> dict[str, Any]:
    """Track A diagnostic: empty ``TOOL_OUTPUT`` so Reader sees only ``cmd`` and ``exit_code``."""
    sid, split, _cmd, _ec, raw_output = _whitelisted(sample)
    raw_tok, _ = count_tokens(raw_output)
    return make_compressor_record(
        run_id=run_id,
        run_config_sha256=run_config_sha256,
        record_status="ok",
        sample_id=sid,
        split=split,
        method="metadata_only",
        track="A",
        question_id=None,
        model_revision="metadata-only-v1",
        quantization="none",
        runtime="deterministic",
        role_token_escape_policy="none_empty",
        input_has_control_tokens=has_control_tokens(raw_output),
        output_has_control_tokens=[],
        rendered_prompt_sha256=None,
        route_mode="metadata_only",
        compress_calls=0,
        raw_response="",
        presented_output="",
        input_tokens_cl100k=raw_tok,
        rendered_input_tokens_cl100k=0,
        output_tokens_cl100k=0,
        input_tokens_native=None,
        runtime_prompt_tokens=None,
        output_tokens_native=None,
        latency_ms=0.0,
        warm_latency_ms=0.0,
    )


def run_head_tail(
    sample: dict[str, Any],
    *,
    head_tokens: int = 128,
    tail_tokens: int = 192,
    run_id: str = "dev",
    run_config_sha256: str | None = None,
) -> dict[str, Any]:
    """Track A cheap baseline: ANSI-stripped line-aligned token-budgeted head+tail (soft budget)."""
    sid, split, _cmd, _ec, raw_output = _whitelisted(sample)
    t0 = time.perf_counter()
    cleaned = strip_ansi(raw_output)
    raw_tok, tok_name = count_tokens(raw_output)
    cleaned_tok, _ = count_tokens(cleaned)
    budget = head_tokens + tail_tokens

    lines = cleaned.splitlines()
    if not lines or cleaned_tok <= budget:
        presented = cleaned
        route_mode = "passthrough_short"
        omitted = 0
    else:
        line_toks = [max(1, count_tokens(ln)[0]) for ln in lines]
        head_kept: list[int] = []
        head_sum = 0
        for i, lt in enumerate(line_toks):
            if head_kept and head_sum + lt > head_tokens and len(head_kept) >= 2:
                break
            head_kept.append(i)
            head_sum += lt
            if len(head_kept) >= len(lines):
                break

        tail_kept: list[int] = []
        tail_sum = 0
        head_set = set(head_kept)
        for i in range(len(lines) - 1, -1, -1):
            if i in head_set:
                break
            lt = line_toks[i]
            if tail_kept and tail_sum + lt > tail_tokens and len(tail_kept) >= 4:
                break
            tail_kept.append(i)
            tail_sum += lt
        tail_kept.reverse()

        omitted = len(lines) - len(head_kept) - len(tail_kept)
        if omitted <= 0:
            presented = cleaned
            route_mode = "passthrough_short"
            omitted = 0
        else:
            parts = [lines[i] for i in head_kept]
            parts.append(f"... ({omitted} lines omitted) ...")
            parts.extend(lines[i] for i in tail_kept)
            presented = "\n".join(parts)
            route_mode = "head_tail"

    latency_ms = (time.perf_counter() - t0) * 1000.0
    out_tok, _ = count_tokens(presented)
    return make_compressor_record(
        run_id=run_id,
        run_config_sha256=run_config_sha256,
        record_status="ok",
        sample_id=sid,
        split=split,
        method="head_tail",
        track="A",
        question_id=None,
        model_revision=f"HeadTail-{head_tokens}/{tail_tokens} (line-aligned, soft budget)",
        quantization="none",
        runtime="deterministic",
        role_token_escape_policy="none_passthrough",
        input_has_control_tokens=has_control_tokens(raw_output),
        output_has_control_tokens=has_control_tokens(presented),
        rendered_prompt_sha256=None,
        route_mode=route_mode,
        compress_calls=0,
        raw_response=presented,
        presented_output=presented,
        input_tokens_cl100k=raw_tok,
        rendered_input_tokens_cl100k=raw_tok,
        output_tokens_cl100k=out_tok,
        input_tokens_native=None,
        runtime_prompt_tokens=None,
        output_tokens_native=None,
        latency_ms=latency_ms,
        warm_latency_ms=latency_ms,
        fallback_reason="tokenizer_regex_fallback" if tok_name != "tiktoken:cl100k_base" else None,
        extra={
            "omitted_lines": omitted,
            "head_tokens": head_tokens,
            "tail_tokens": tail_tokens,
            "soft_budget_exceeded": bool(out_tok > budget and omitted > 0),
        },
    )


def run_rules(
    sample: dict[str, Any],
    *,
    bypass_chars: int = 500,
    max_lines: int = 40,
    run_id: str = "dev",
    run_config_sha256: str | None = None,
) -> dict[str, Any]:
    """Track A cheap baseline delegating directly to frozen ``compactor.backends.RulesBackend``."""
    sid, split, cmd, exit_code, raw_output = _whitelisted(sample)
    backend = RulesBackend(bypass_chars=bypass_chars, max_lines=max_lines)
    res = backend.compact(cmd=cmd, exit_code=exit_code, raw_output=raw_output)
    presented = str(res["compacted"])
    raw_tok, _ = count_tokens(raw_output)
    out_tok, _ = count_tokens(presented)
    err = res["error"] if isinstance(res["error"], str) else None
    lat = float(res["latency_ms"])
    return make_compressor_record(
        run_id=run_id,
        run_config_sha256=run_config_sha256,
        record_status="infrastructure_error" if err else "ok",
        sample_id=sid,
        split=split,
        method="rules",
        track="A",
        question_id=None,
        model_revision=str(res["model"]),
        quantization="none",
        runtime="deterministic",
        role_token_escape_policy="none_passthrough",
        input_has_control_tokens=has_control_tokens(raw_output),
        output_has_control_tokens=has_control_tokens(presented),
        rendered_prompt_sha256=None,
        route_mode=str(res["mode"]),
        compress_calls=0,
        raw_response=presented,
        presented_output=presented,
        input_tokens_cl100k=raw_tok,
        rendered_input_tokens_cl100k=raw_tok,
        output_tokens_cl100k=out_tok,
        input_tokens_native=None,
        runtime_prompt_tokens=None,
        output_tokens_native=None,
        latency_ms=lat,
        warm_latency_ms=lat,
        error=err,
    )


def _extract_query_terms(question: str) -> list[tuple[str, float]]:
    """Extract weighted retrieval terms (identifiers/paths/numbers get weight 2.0)."""
    seen: dict[str, float] = {}
    for raw_tok in _QUERY_TOKEN_RE.findall(question):
        tok = raw_tok.strip(".,:;()[]{}'\"`")
        if len(tok) < 2 and not tok.isdigit():
            continue
        low = tok.lower()
        if low in _STOPWORDS:
            continue
        is_special = bool(
            re.search(r"[/\\._:\-]", tok)
            or re.search(r"\d", tok)
            or any(c.isupper() for c in tok[1:])
        )
        weight = 2.0 if is_special else 1.0
        if low not in seen or weight > seen[low]:
            seen[low] = weight
    return list(seen.items())


def run_lexical_retrieval(
    sample: dict[str, Any],
    question_spec: dict[str, Any],
    *,
    context_window: int = 2,
    max_hit_lines: int = 36,
    run_id: str = "dev",
    run_config_sha256: str | None = None,
) -> dict[str, Any]:
    """Track B cheap baseline: Query-Aware Lexical Retrieval per PROTOCOL.md §8.2."""
    sid, split, _cmd, _ec, raw_output = _whitelisted(sample)
    qid = str(question_spec["question_id"])
    q_text = str(question_spec["question"])

    t0 = time.perf_counter()
    cleaned = strip_ansi(raw_output)
    raw_tok, tok_name = count_tokens(raw_output)
    cleaned_tok, _ = count_tokens(cleaned)
    lines = cleaned.splitlines()

    if len(lines) <= 10 or cleaned_tok <= 128:
        presented = cleaned
        route_mode = "passthrough_short"
        kept_indices = list(range(len(lines)))
        omitted = 0
        query_terms: list[tuple[str, float]] = []
    else:
        query_terms = _extract_query_terms(q_text)
        scored: list[tuple[float, int]] = []
        for idx, line in enumerate(lines):
            low = line.lower()
            if not low.strip():
                continue
            score = 0.0
            for term, weight in query_terms:
                if weight >= 2.0:
                    if term in low:
                        score += weight
                else:
                    if re.search(rf"(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_])", low):
                        score += weight
            if score > 0.0:
                scored.append((score, idx))

        scored.sort(key=lambda item: (-item[0], item[1]))
        hit_indices = [idx for _sc, idx in scored[:max_hit_lines]]

        keep: set[int] = set()
        for idx in hit_indices:
            lo = max(0, idx - context_window)
            hi = min(len(lines) - 1, idx + context_window)
            keep.update(range(lo, hi + 1))

        non_empty_head = [i for i, ln in enumerate(lines) if ln.strip()][:2]
        keep.update(non_empty_head)
        keep.update(range(max(0, len(lines) - 5), len(lines)))
        summary_lines = [i for i, ln in enumerate(lines) if _EXIT_SUMMARY_RE.search(ln)]
        keep.update(summary_lines[-6:])

        kept_indices = sorted(keep)
        parts: list[str] = []
        prev = -1
        omitted = 0
        for idx in kept_indices:
            gap = idx - prev - 1
            if gap > 0:
                parts.append(f"... ({gap} lines omitted) ...")
                omitted += gap
            parts.append(lines[idx])
            prev = idx
        if prev < len(lines) - 1:
            gap = (len(lines) - 1) - prev
            parts.append(f"... ({gap} lines omitted) ...")
            omitted += gap

        presented = "\n".join(parts)
        route_mode = "lexical_retrieval"

    latency_ms = (time.perf_counter() - t0) * 1000.0
    out_tok, _ = count_tokens(presented)
    rendered_in_tok, _ = count_tokens(f"{q_text}\n{raw_output}")
    return make_compressor_record(
        run_id=run_id,
        run_config_sha256=run_config_sha256,
        record_status="ok",
        sample_id=sid,
        split=split,
        method="lexical_retrieval",
        track="B",
        question_id=qid,
        model_revision=f"lexical-retrieval-ctx{context_window}-top{max_hit_lines}-v1",
        quantization="none",
        runtime="deterministic",
        role_token_escape_policy="none_passthrough",
        input_has_control_tokens=has_control_tokens(raw_output),
        output_has_control_tokens=has_control_tokens(presented),
        rendered_prompt_sha256=None,
        route_mode=route_mode,
        compress_calls=1,
        raw_response=presented,
        presented_output=presented,
        input_tokens_cl100k=raw_tok,
        rendered_input_tokens_cl100k=rendered_in_tok,
        output_tokens_cl100k=out_tok,
        input_tokens_native=None,
        runtime_prompt_tokens=None,
        output_tokens_native=None,
        latency_ms=latency_ms,
        warm_latency_ms=latency_ms,
        fallback_reason="tokenizer_regex_fallback" if tok_name != "tiktoken:cl100k_base" else None,
        extra={
            "kept_lines": len(kept_indices),
            "total_lines": len(lines),
            "omitted_lines": omitted,
            "query_term_count": len(query_terms),
            "context_window": context_window,
            "max_hit_lines": max_hit_lines,
        },
    )


def render_question_only_messages(question: str) -> list[dict[str, str]]:
    """Build blind diagnostic Reader messages omitting COMMAND, EXIT_CODE, and TOOL_OUTPUT."""
    from eval.gold_grader import READER_SYSTEM_PROMPT

    user_content = (
        f"QUESTION:\n{question}\n\n"
        'Respond strictly in JSON: {"answer": ..., "evidence": ["..."]}'
    )
    return [
        {"role": "system", "content": READER_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
