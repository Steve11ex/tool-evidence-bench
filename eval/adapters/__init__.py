"""Day 8/8.5 unified adapters for Track A, Track B, and diagnostic baselines.

Lives strictly outside frozen ``compactor/`` so Day 4 library hashes remain untouched.
"""

from __future__ import annotations

import hashlib
from typing import Any

SQUEEZ_REPO_COMMIT = "aa0bd37c4d32ade33f98e4b278801e4f139fbd9e"
SQUEEZ_MODEL_ID = "KRLabsOrg/squeez-2b"
SQUEEZ_MODEL_REVISION = "9d38282ae6174c180fc4c92c2214420503050b98"
QWEN25_CODER_HF_REVISION = "aedcc2d42b622764e023cf882b6652e646b95671"
SQUEEZ_TOKENIZER_SHA256 = "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4"

PRIMARY_READER_MODEL = "qwen2.5-coder:14b"
PRIMARY_READER_SLUG = "qwen25-coder-14b"
SECONDARY_READER_MODEL = "qwen3:14b"
SECONDARY_READER_SLUG = "qwen3-14b"

COMPACTOR_V01_MODEL = "compactor-4b:latest"
COMPACTOR_V02_MODEL = "compactor-4b-v0.2:latest"

# Explicit record status taxonomy (Day 8.5 P0-02)
TERMINAL_COMPRESSOR_STATUSES: frozenset[str] = frozenset({"ok", "generation_limit"})
CONSUMABLE_COMPRESSOR_STATUSES: frozenset[str] = frozenset({"ok", "generation_limit"})
TERMINAL_READER_STATUSES: frozenset[str] = frozenset({"ok", "generation_limit", "invalid_json"})
RETRYABLE_STATUSES: frozenset[str] = frozenset({"infrastructure_error", "timeout"})
HALT_STATUSES: frozenset[str] = frozenset({"runtime_input_truncated"})

METHOD_REGISTRY: dict[str, dict[str, Any]] = {
    "raw": {
        "track": "A",
        "query_conditioned": False,
        "requires_gpu": False,
        "role_token_escape_policy": "none_passthrough",
    },
    "metadata_only": {
        "track": "A",
        "query_conditioned": False,
        "requires_gpu": False,
        "role_token_escape_policy": "none_empty",
    },
    "question_only": {
        "track": "diagnostic",
        "query_conditioned": False,
        "requires_gpu": False,
        "role_token_escape_policy": "none_no_log",
    },
    "head_tail": {
        "track": "A",
        "query_conditioned": False,
        "requires_gpu": False,
        "role_token_escape_policy": "none_passthrough",
    },
    "rules": {
        "track": "A",
        "query_conditioned": False,
        "requires_gpu": False,
        "role_token_escape_policy": "none_passthrough",
    },
    "squeez_generic": {
        "track": "A",
        "query_conditioned": False,
        "requires_gpu": True,
        "role_token_escape_policy": "squeez_official_none",
    },
    "squeez_empty": {
        "track": "A",
        "query_conditioned": False,
        "requires_gpu": True,
        "role_token_escape_policy": "squeez_official_none",
    },
    "compactor_v01": {
        "track": "A",
        "query_conditioned": False,
        "requires_gpu": True,
        "role_token_escape_policy": "chatml_fullwidth_escape",
    },
    "compactor_v02": {
        "track": "A",
        "query_conditioned": False,
        "requires_gpu": True,
        "role_token_escape_policy": "chatml_fullwidth_escape",
    },
    "compactor_v02_det128": {
        "track": "A",
        "query_conditioned": False,
        "requires_gpu": True,
        "role_token_escape_policy": "chatml_fullwidth_escape",
    },
    "lexical_retrieval": {
        "track": "B",
        "query_conditioned": True,
        "requires_gpu": False,
        "role_token_escape_policy": "none_passthrough",
    },
    "squeez_official": {
        "track": "B",
        "query_conditioned": True,
        "requires_gpu": True,
        "role_token_escape_policy": "squeez_official_none",
    },
}

TRACK_A_METHODS = [k for k, v in METHOD_REGISTRY.items() if v["track"] == "A"]
TRACK_B_METHODS = [k for k, v in METHOD_REGISTRY.items() if v["track"] == "B"]
DIAGNOSTIC_METHODS = [k for k, v in METHOD_REGISTRY.items() if v["track"] == "diagnostic"]
ALL_METHODS = list(METHOD_REGISTRY.keys())


def sha256_text(text: str) -> str:
    """Compute SHA-256 hex digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _token_diag_fields(
    input_tokens_native: int | None,
    runtime_prompt_tokens: int | None,
    prompt_token_delta: int | None,
    runtime_input_mismatch: bool | None,
) -> tuple[int | None, bool]:
    if prompt_token_delta is None and input_tokens_native is not None and runtime_prompt_tokens is not None:
        prompt_token_delta = runtime_prompt_tokens - input_tokens_native
    if runtime_input_mismatch is None:
        runtime_input_mismatch = bool(prompt_token_delta is not None and prompt_token_delta != 0)
    return prompt_token_delta, runtime_input_mismatch


def make_compressor_record(
    *,
    sample_id: str,
    split: str,
    method: str,
    track: str,
    question_id: str | None,
    model_revision: str,
    quantization: str,
    runtime: str,
    role_token_escape_policy: str,
    input_has_control_tokens: list[str],
    output_has_control_tokens: list[str],
    rendered_prompt_sha256: str | None,
    route_mode: str,
    compress_calls: int,
    raw_response: str,
    presented_output: str,
    input_tokens_cl100k: int,
    output_tokens_cl100k: int,
    input_tokens_native: int | None,
    runtime_prompt_tokens: int | None,
    output_tokens_native: int | None,
    latency_ms: float,
    load_ms: float = 0.0,
    warm_latency_ms: float | None = None,
    prompt_eval_ms: float | None = None,
    eval_ms: float | None = None,
    rendered_input_tokens_cl100k: int | None = None,
    truncated: bool = False,
    done_reason: str | None = None,
    fallback_reason: str | None = None,
    error: str | None = None,
    run_id: str = "dev",
    run_config_sha256: str | None = None,
    attempt: int = 1,
    record_status: str = "ok",
    prompt_token_delta: int | None = None,
    input_budget_exceeded: bool = False,
    runtime_input_mismatch: bool | None = None,
    generation_limit_hit: bool = False,
    eos_token_hit: bool | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a standardized compressor prediction record conforming to PROTOCOL.md §6.1 + Day 8.5."""
    delta, mismatch = _token_diag_fields(
        input_tokens_native, runtime_prompt_tokens, prompt_token_delta, runtime_input_mismatch
    )
    rec: dict[str, Any] = {
        "record_kind": "compressor",
        "run_id": run_id,
        "run_config_sha256": run_config_sha256,
        "attempt": int(attempt),
        "record_status": record_status,
        "sample_id": sample_id,
        "split": split,
        "method": method,
        "track": track,
        "question_id": question_id,
        "model_revision": model_revision,
        "quantization": quantization,
        "runtime": runtime,
        "role_token_escape_policy": role_token_escape_policy,
        "input_has_control_tokens": input_has_control_tokens,
        "output_has_control_tokens": output_has_control_tokens,
        "rendered_prompt_sha256": rendered_prompt_sha256,
        "route_mode": route_mode,
        "compress_calls": compress_calls,
        "raw_response": raw_response,
        "presented_output": presented_output,
        "input_tokens_cl100k": input_tokens_cl100k,
        "rendered_input_tokens_cl100k": rendered_input_tokens_cl100k,
        "output_tokens_cl100k": output_tokens_cl100k,
        "input_tokens_native": input_tokens_native,
        "runtime_prompt_tokens": runtime_prompt_tokens,
        "prompt_token_delta": delta,
        "input_budget_exceeded": bool(input_budget_exceeded),
        "runtime_input_mismatch": mismatch,
        "generation_limit_hit": bool(generation_limit_hit),
        "eos_token_hit": eos_token_hit,
        "output_tokens_native": output_tokens_native,
        "latency_ms": round(float(latency_ms), 3),
        "warm_latency_ms": round(float(warm_latency_ms), 3) if warm_latency_ms is not None else round(float(latency_ms), 3),
        "load_ms": round(float(load_ms), 3),
        "prompt_eval_ms": round(float(prompt_eval_ms), 3) if prompt_eval_ms is not None else None,
        "eval_ms": round(float(eval_ms), 3) if eval_ms is not None else None,
        "truncated": bool(truncated),
        "done_reason": done_reason,
        "fallback_reason": fallback_reason,
        "error": error,
    }
    if extra:
        rec["extra"] = extra
    return rec


def make_reader_record(
    *,
    sample_id: str,
    split: str,
    method: str,
    track: str,
    question_id: str,
    slot: str,
    reader_model: str,
    model_revision: str,
    quantization: str,
    runtime: str,
    role_token_escape_policy: str,
    input_has_control_tokens: list[str],
    output_has_control_tokens: list[str],
    rendered_prompt_sha256: str,
    route_mode: str,
    raw_response: str,
    presented_output: str,
    input_tokens_cl100k: int,
    output_tokens_cl100k: int,
    input_tokens_native: int | None,
    runtime_prompt_tokens: int | None,
    output_tokens_native: int | None,
    latency_ms: float,
    load_ms: float = 0.0,
    warm_latency_ms: float | None = None,
    prompt_eval_ms: float | None = None,
    eval_ms: float | None = None,
    rendered_input_tokens_cl100k: int | None = None,
    truncated: bool = False,
    done_reason: str | None = None,
    fallback_reason: str | None = None,
    error: str | None = None,
    run_id: str = "dev",
    run_config_sha256: str | None = None,
    attempt: int = 1,
    record_status: str = "ok",
    upstream_presented_sha256: str | None = None,
    upstream_record_status: str | None = None,
    prompt_token_delta: int | None = None,
    input_budget_exceeded: bool = False,
    runtime_input_mismatch: bool | None = None,
    generation_limit_hit: bool = False,
    eos_token_hit: bool | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a standardized blind Reader prediction record conforming to PROTOCOL.md §6.1 + Day 8.5."""
    delta, mismatch = _token_diag_fields(
        input_tokens_native, runtime_prompt_tokens, prompt_token_delta, runtime_input_mismatch
    )
    rec: dict[str, Any] = {
        "record_kind": "reader",
        "run_id": run_id,
        "run_config_sha256": run_config_sha256,
        "attempt": int(attempt),
        "record_status": record_status,
        "upstream_presented_sha256": upstream_presented_sha256,
        "upstream_record_status": upstream_record_status,
        "sample_id": sample_id,
        "split": split,
        "method": method,
        "track": track,
        "question_id": question_id,
        "slot": slot,
        "reader_model": reader_model,
        "model_revision": model_revision,
        "quantization": quantization,
        "runtime": runtime,
        "role_token_escape_policy": role_token_escape_policy,
        "input_has_control_tokens": input_has_control_tokens,
        "output_has_control_tokens": output_has_control_tokens,
        "rendered_prompt_sha256": rendered_prompt_sha256,
        "route_mode": route_mode,
        "compress_calls": 0,
        "raw_response": raw_response,
        "presented_output": presented_output,
        "input_tokens_cl100k": input_tokens_cl100k,
        "rendered_input_tokens_cl100k": rendered_input_tokens_cl100k,
        "output_tokens_cl100k": output_tokens_cl100k,
        "input_tokens_native": input_tokens_native,
        "runtime_prompt_tokens": runtime_prompt_tokens,
        "prompt_token_delta": delta,
        "input_budget_exceeded": bool(input_budget_exceeded),
        "runtime_input_mismatch": mismatch,
        "generation_limit_hit": bool(generation_limit_hit),
        "eos_token_hit": eos_token_hit,
        "output_tokens_native": output_tokens_native,
        "latency_ms": round(float(latency_ms), 3),
        "warm_latency_ms": round(float(warm_latency_ms), 3) if warm_latency_ms is not None else round(float(latency_ms), 3),
        "load_ms": round(float(load_ms), 3),
        "prompt_eval_ms": round(float(prompt_eval_ms), 3) if prompt_eval_ms is not None else None,
        "eval_ms": round(float(eval_ms), 3) if eval_ms is not None else None,
        "truncated": bool(truncated),
        "done_reason": done_reason,
        "fallback_reason": fallback_reason,
        "error": error,
    }
    if extra:
        rec["extra"] = extra
    return rec
