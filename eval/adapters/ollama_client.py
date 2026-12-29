"""Direct local Ollama /api/chat client (proxy-bypassed) for Compactor and blind Readers."""

from __future__ import annotations

import json
import re
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from compactor.backends import strip_thinking_and_fences
from compactor.prompts import build_user_prompt, escape_control_tokens
from compactor.rules import format_short_deterministic_ex
from compactor.tokenizer import count_tokens
from eval.fresh30_protocol import (
    COMPACTOR_MAX_INPUT_TOKENS,
    COMPACTOR_NUM_CTX,
    COMPACTOR_OUTPUT_RESERVE,
    render_reader_messages,
)
from eval.gold_grader import parse_reader_json

from . import (
    COMPACTOR_V01_MODEL,
    COMPACTOR_V02_MODEL,
    PRIMARY_READER_MODEL,
    SECONDARY_READER_MODEL,
    make_compressor_record,
    make_reader_record,
    sha256_text,
)
from .baselines import render_question_only_messages
from .integrity import has_control_tokens

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OLLAMA_BASE = "http://127.0.0.1:11434"
READER_NUM_CTX = 8192
READER_NUM_PREDICT = 256
READER_MAX_INPUT_TOKENS = READER_NUM_CTX - READER_NUM_PREDICT  # 7936

_SYSTEM_BLOCK_RE = re.compile(r'^SYSTEM\s+"""(.*?)"""', re.MULTILINE | re.DOTALL)
_MODELFILE_BY_MODEL = {
    COMPACTOR_V01_MODEL: ROOT / "outputs" / "compactor-4b-gguf" / "Modelfile",
    COMPACTOR_V02_MODEL: ROOT / "outputs" / "compactor-4b-v0.2-gguf" / "Modelfile",
}
_TOKENIZER_CACHE: dict[str, Any] = {}
_MANIFEST_DIGESTS_CACHE: dict[str, str] | None = None


def _direct_opener() -> urllib.request.OpenerDirector:
    """Bypass HTTP/HTTPS proxy so local Ollama (127.0.0.1:11434) is always reached directly."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _get_manifest_digest(model_name: str) -> str:
    global _MANIFEST_DIGESTS_CACHE
    if _MANIFEST_DIGESTS_CACHE is None:
        manifest = json.loads((ROOT / "eval" / "fresh30_manifest.json").read_text(encoding="utf-8"))
        _MANIFEST_DIGESTS_CACHE = {
            str(name): str(meta["digest"])
            for name, meta in manifest.get("ollama_models", {}).items()
        }
    return _MANIFEST_DIGESTS_CACHE.get(model_name, "unknown")


def parse_modelfile_system_prompt(modelfile_path: Path) -> str:
    """Extract the exact baked-in SYSTEM prompt string from an Ollama Modelfile."""
    text = modelfile_path.read_text(encoding="utf-8")
    m = _SYSTEM_BLOCK_RE.search(text)
    if not m:
        raise ValueError(f"Could not find SYSTEM triple-quoted block in {modelfile_path}")
    return m.group(1)


def render_qwen25_chatml(messages: list[dict[str, str]]) -> str:
    """Match ``ollama show qwen2.5-coder:14b --template`` for system/user -> assistant."""
    parts: list[str] = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            parts.append(f"<|im_start|>system\n{content}<|im_end|>\n")
        elif role == "user":
            parts.append(f"<|im_start|>user\n{content}<|im_end|>\n")
        elif role == "assistant":
            parts.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
        else:
            raise ValueError(f"Unsupported role: {role}")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def render_qwen3_chatml(messages: list[dict[str, str]], *, think: bool = False) -> str:
    """Match ``ollama show qwen3:14b --template`` verbatim (including /no_think & empty think)."""
    last_user_idx = -1
    for i, msg in enumerate(messages):
        if msg["role"] == "user":
            last_user_idx = i
    parts: list[str] = []
    for i, msg in enumerate(messages):
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            parts.append(f"<|im_start|>system\n{content}<|im_end|>\n")
        elif role == "user":
            suffix = ""
            if i == last_user_idx:
                suffix = " /think" if think else " /no_think"
            parts.append(f"<|im_start|>user\n{content}{suffix}<|im_end|>\n")
        elif role == "assistant":
            parts.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
        else:
            raise ValueError(f"Unsupported role: {role}")
    if think:
        parts.append("<|im_start|>assistant\n")
    else:
        parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


def _get_hf_tokenizer(tok_json: Path) -> Any:
    key = str(tok_json.resolve())
    if key in _TOKENIZER_CACHE:
        return _TOKENIZER_CACHE[key]
    try:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        tok = Tokenizer.from_file(key)
        _TOKENIZER_CACHE[key] = ("direct", tok)
        return _TOKENIZER_CACHE[key]
    except Exception:
        _TOKENIZER_CACHE[key] = ("uv", tok_json)
        return _TOKENIZER_CACHE[key]


def count_native_tokens_batch(texts: list[str], tok_json: Path) -> list[int]:
    """Count exact token lengths using a local HuggingFace tokenizer.json."""
    if not texts:
        return []
    kind, obj = _get_hf_tokenizer(tok_json)
    if kind == "direct":
        enc = obj.encode if hasattr(obj, "encode") else obj.compile().encode
        return [len(enc(t).ids) for t in texts]
    from eval.fresh30_protocol import _count_hf_tokens_batch

    return _count_hf_tokens_batch(texts, tok_json)


def tokenizer_path_for_model(model_name: str) -> Path:
    """Resolve the cached native tokenizer.json path for each frozen Ollama model."""
    if model_name == PRIMARY_READER_MODEL:
        return ROOT / "eval" / "work" / "qwen25_coder_tokenizer" / "tokenizer.json"
    if model_name in (SECONDARY_READER_MODEL, COMPACTOR_V01_MODEL, COMPACTOR_V02_MODEL):
        return ROOT / "eval" / "work" / "qwen3_tokenizer" / "tokenizer.json"
    raise ValueError(f"No native tokenizer registered for model: {model_name}")


def _post_ollama_json(
    path: str,
    payload: dict[str, Any],
    *,
    base_url: str = DEFAULT_OLLAMA_BASE,
    timeout: int = 300,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}{path}"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _direct_opener().open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def list_loaded_models(base_url: str = DEFAULT_OLLAMA_BASE) -> list[str]:
    """Return names of Ollama models currently loaded in VRAM/RAM."""
    with _direct_opener().open(f"{base_url.rstrip('/')}/api/ps", timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [str(m.get("name")) for m in data.get("models", [])]


def unload_ollama_model(
    model_name: str,
    *,
    base_url: str = DEFAULT_OLLAMA_BASE,
    wait_seconds: float = 20.0,
    strict: bool = False,
) -> None:
    """Request immediate model unload (keep_alive=0) and verify absence from /api/ps.

    When ``strict=True``, raises ``RuntimeError`` on unload request errors, unreachable
    ``/api/ps``, or if the model remains resident after ``wait_seconds``.
    """
    unload_errors: list[str] = []
    unloaded_req_ok = False
    try:
        _post_ollama_json(
            "/api/generate",
            {"model": model_name, "prompt": "", "stream": False, "keep_alive": 0},
            base_url=base_url,
            timeout=60,
        )
        unloaded_req_ok = True
    except Exception as exc:  # noqa: BLE001
        unload_errors.append(f"/api/generate: {type(exc).__name__}: {exc}")

    if not unloaded_req_ok:
        try:
            _post_ollama_json(
                "/api/chat",
                {"model": model_name, "messages": [], "stream": False, "keep_alive": 0},
                base_url=base_url,
                timeout=60,
            )
            unloaded_req_ok = True
        except Exception as exc:  # noqa: BLE001
            unload_errors.append(f"/api/chat: {type(exc).__name__}: {exc}")

    if strict and not unloaded_req_ok:
        raise RuntimeError(f"Failed to send unload request for {model_name}: {'; '.join(unload_errors)}")

    deadline = time.monotonic() + wait_seconds
    last_ps_err: str | None = None
    last_loaded: list[str] = []
    while True:
        try:
            last_loaded = list_loaded_models(base_url=base_url)
            last_ps_err = None
            if model_name not in last_loaded:
                return
        except Exception as exc:  # noqa: BLE001
            last_ps_err = f"{type(exc).__name__}: {exc}"
            if not strict:
                return
        if time.monotonic() >= deadline:
            break
        time.sleep(0.5)

    if strict:
        if last_ps_err is not None:
            raise RuntimeError(f"Could not verify unload of {model_name} via /api/ps: {last_ps_err}")
        raise RuntimeError(f"Model {model_name} still resident in Ollama VRAM after {wait_seconds}s: {last_loaded}")


def ensure_ollama_vram_clear(
    *,
    base_url: str = DEFAULT_OLLAMA_BASE,
    wait_seconds: float = 20.0,
) -> None:
    """Unload any resident Ollama models and verify ``/api/ps`` is completely empty."""
    try:
        loaded = list_loaded_models(base_url=base_url)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Cannot verify Ollama VRAM state via /api/ps: {type(exc).__name__}: {exc}") from exc
    for name in loaded:
        unload_ollama_model(name, base_url=base_url, wait_seconds=wait_seconds, strict=True)
    remaining = list_loaded_models(base_url=base_url)
    if remaining:
        raise RuntimeError(f"Ollama VRAM not clear before GPU phase; still loaded: {remaining}")


def _is_timeout_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    reason = getattr(exc, "reason", None)
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return True
    return "timed out" in str(exc).lower()


def run_compactor_ollama(
    sample: dict[str, Any],
    *,
    model_name: str,
    method_name: str,
    keep_alive: str = "5m",
    base_url: str = DEFAULT_OLLAMA_BASE,
    timeout: int = 300,
    run_id: str = "dev",
    run_config_sha256: str | None = None,
    attempt: int = 1,
) -> dict[str, Any]:
    """Run a frozen compactor-4b model via Ollama using its own baked-in Modelfile SYSTEM prompt."""
    sid = str(sample.get("id") or sample.get("sample_id") or "unknown")
    split = str(sample.get("split") or "unknown")
    cmd = str(sample["cmd"])
    exit_code = int(sample["exit_code"])
    raw_output = str(sample["raw_output"])

    modelfile_path = _MODELFILE_BY_MODEL[model_name]
    system_prompt = parse_modelfile_system_prompt(modelfile_path)
    user_prompt = build_user_prompt(cmd=cmd, exit_code=exit_code, raw_output=raw_output)
    rendered_chatml = render_qwen25_chatml(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    )
    prompt_hash = sha256_text(rendered_chatml)
    raw_tok_cl100k, _ = count_tokens(raw_output)
    rendered_tok_cl100k, _ = count_tokens(rendered_chatml)
    tok_path = tokenizer_path_for_model(model_name)
    native_in = count_native_tokens_batch([rendered_chatml], tok_path)[0] if tok_path.exists() else None

    payload = {
        "model": model_name,
        # Send ONLY user message so Ollama injects each model's own baked-in Modelfile SYSTEM prompt.
        "messages": [{"role": "user", "content": user_prompt}],
        "stream": False,
        "keep_alive": keep_alive,
        "options": {
            "temperature": 0,
            "num_ctx": COMPACTOR_NUM_CTX,
            "repeat_penalty": 1.0,
            "num_predict": COMPACTOR_OUTPUT_RESERVE,
        },
    }

    t0 = time.perf_counter()
    error_msg: str | None = None
    is_timeout = False
    raw_response = ""
    presented = ""
    load_ms = 0.0
    prompt_eval_ms: float | None = None
    eval_ms: float | None = None
    runtime_prompt_tokens: int | None = None
    output_tokens_native: int | None = None
    done_reason: str | None = None

    try:
        data = _post_ollama_json("/api/chat", payload, base_url=base_url, timeout=timeout)
        raw_response = str(data.get("message", {}).get("content") or "")
        presented = strip_thinking_and_fences(raw_response)
        load_ms = float(data.get("load_duration") or 0) / 1e6
        if data.get("prompt_eval_duration") is not None:
            prompt_eval_ms = float(data["prompt_eval_duration"]) / 1e6
        if data.get("eval_duration") is not None:
            eval_ms = float(data["eval_duration"]) / 1e6
        if data.get("prompt_eval_count") is not None:
            runtime_prompt_tokens = int(data["prompt_eval_count"])
        if data.get("eval_count") is not None:
            output_tokens_native = int(data["eval_count"])
        done_reason = data.get("done_reason")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        error_msg = f"HTTP {exc.code}: {detail[:300]}"
    except Exception as exc:  # noqa: BLE001
        is_timeout = _is_timeout_error(exc)
        error_msg = f"{type(exc).__name__}: {exc}"

    latency_ms = (time.perf_counter() - t0) * 1000.0
    warm_latency_ms = max(0.0, latency_ms - load_ms)
    ollama_compute_ms = (
        (prompt_eval_ms or 0.0) + (eval_ms or 0.0)
        if (prompt_eval_ms is not None or eval_ms is not None)
        else None
    )
    out_tok_cl100k, _ = count_tokens(presented)
    input_budget_exceeded = bool(
        (native_in is not None and native_in > COMPACTOR_MAX_INPUT_TOKENS)
        or (runtime_prompt_tokens is not None and runtime_prompt_tokens > COMPACTOR_MAX_INPUT_TOKENS)
    )
    generation_limit_hit = done_reason == "length"
    eos_token_hit = (done_reason == "stop") if error_msg is None else None
    truncated = input_budget_exceeded or generation_limit_hit

    if error_msg is not None:
        record_status = "timeout" if is_timeout else "infrastructure_error"
    elif input_budget_exceeded:
        record_status = "runtime_input_truncated"
    elif generation_limit_hit:
        record_status = "generation_limit"
    else:
        record_status = "ok"

    return make_compressor_record(
        run_id=run_id,
        run_config_sha256=run_config_sha256,
        attempt=attempt,
        record_status=record_status,
        sample_id=sid,
        split=split,
        method=method_name,
        track="A",
        question_id=None,
        model_revision=_get_manifest_digest(model_name),
        quantization="Q4_K_M",
        runtime=f"ollama:{model_name}",
        role_token_escape_policy="chatml_fullwidth_escape",
        input_has_control_tokens=has_control_tokens(raw_output),
        output_has_control_tokens=has_control_tokens(presented),
        rendered_prompt_sha256=prompt_hash,
        route_mode="llm",
        compress_calls=1,
        raw_response=raw_response,
        presented_output=presented,
        input_tokens_cl100k=raw_tok_cl100k,
        rendered_input_tokens_cl100k=rendered_tok_cl100k,
        output_tokens_cl100k=out_tok_cl100k,
        input_tokens_native=native_in,
        runtime_prompt_tokens=runtime_prompt_tokens,
        output_tokens_native=output_tokens_native,
        latency_ms=latency_ms,
        warm_latency_ms=warm_latency_ms,
        load_ms=load_ms,
        prompt_eval_ms=prompt_eval_ms,
        eval_ms=eval_ms,
        truncated=truncated,
        input_budget_exceeded=input_budget_exceeded,
        generation_limit_hit=generation_limit_hit,
        eos_token_hit=eos_token_hit,
        done_reason=done_reason,
        error=error_msg,
        extra={
            "modelfile_path": str(modelfile_path.relative_to(ROOT)).replace("\\", "/"),
            "system_prompt_sha256": sha256_text(system_prompt),
            "ollama_compute_ms": round(ollama_compute_ms, 3) if ollama_compute_ms is not None else None,
        },
    )


def run_compactor_v02_det128(
    sample: dict[str, Any],
    *,
    min_llm_tokens: int = 128,
    keep_alive: str = "5m",
    base_url: str = DEFAULT_OLLAMA_BASE,
    timeout: int = 300,
    run_id: str = "dev",
    run_config_sha256: str | None = None,
    attempt: int = 1,
) -> dict[str, Any]:
    """Routed Track A variant: deterministic formatting when raw_output < 128 cl100k tokens, else v0.2."""
    sid = str(sample.get("id") or sample.get("sample_id") or "unknown")
    split = str(sample.get("split") or "unknown")
    cmd = str(sample["cmd"])
    exit_code = int(sample["exit_code"])
    raw_output = str(sample["raw_output"])

    raw_tok_cl100k, tok_name = count_tokens(raw_output)
    if raw_tok_cl100k < min_llm_tokens:
        t0 = time.perf_counter()
        ex = format_short_deterministic_ex(raw_output, cmd=cmd, exit_code=exit_code)
        presented = str(ex["compacted"])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        out_tok_cl100k, _ = count_tokens(presented)
        det_truncated = bool(ex.get("truncated", False))
        return make_compressor_record(
            run_id=run_id,
            run_config_sha256=run_config_sha256,
            attempt=attempt,
            record_status="ok",
            sample_id=sid,
            split=split,
            method="compactor_v02_det128",
            track="A",
            question_id=None,
            model_revision=f"{_get_manifest_digest(COMPACTOR_V02_MODEL)}:det<{min_llm_tokens}",
            quantization="Q4_K_M/deterministic",
            runtime=f"routed:{COMPACTOR_V02_MODEL}",
            role_token_escape_policy="chatml_fullwidth_escape_plus_header_guard",
            input_has_control_tokens=has_control_tokens(raw_output),
            output_has_control_tokens=has_control_tokens(presented),
            rendered_prompt_sha256=None,
            route_mode="deterministic",
            compress_calls=0,
            raw_response=presented,
            presented_output=presented,
            input_tokens_cl100k=raw_tok_cl100k,
            rendered_input_tokens_cl100k=raw_tok_cl100k,
            output_tokens_cl100k=out_tok_cl100k,
            input_tokens_native=None,
            runtime_prompt_tokens=None,
            output_tokens_native=None,
            latency_ms=latency_ms,
            warm_latency_ms=latency_ms,
            truncated=det_truncated,
            fallback_reason="tokenizer_regex_fallback" if tok_name != "tiktoken:cl100k_base" else None,
            extra={
                "omitted_lines": int(ex.get("omitted_lines", 0)),
                "status_code": ex.get("status"),
            },
        )

    return run_compactor_ollama(
        sample,
        model_name=COMPACTOR_V02_MODEL,
        method_name="compactor_v02_det128",
        keep_alive=keep_alive,
        base_url=base_url,
        timeout=timeout,
        run_id=run_id,
        run_config_sha256=run_config_sha256,
        attempt=attempt,
    )


def run_reader_ollama(
    sample: dict[str, Any],
    presented_output: str,
    question_spec: dict[str, Any],
    *,
    reader_model: str,
    method_name: str,
    track: str,
    question_only: bool = False,
    escape_presented: bool = False,
    keep_alive: str = "5m",
    base_url: str = DEFAULT_OLLAMA_BASE,
    timeout: int = 300,
    run_id: str = "dev",
    run_config_sha256: str | None = None,
    attempt: int = 1,
    upstream_presented_sha256: str | None = None,
    upstream_record_status: str | None = None,
) -> dict[str, Any]:
    """Run a blind single-candidate local Reader via Ollama with frozen parameters."""
    sid = str(sample.get("id") or sample.get("sample_id") or "unknown")
    split = str(sample.get("split") or "unknown")
    qid = str(question_spec["question_id"])
    slot = str(question_spec["slot"])
    q_text = str(question_spec["question"])

    if question_only:
        messages = render_question_only_messages(q_text)
        escape_policy = "none_no_log"
        fed_output = ""
    else:
        fed_output = escape_control_tokens(presented_output) if escape_presented else presented_output
        escape_policy = "reader_chatml_fullwidth_escape" if escape_presented else "none_verbatim_presented"
        messages = render_reader_messages(sample, fed_output, q_text)

    if upstream_presented_sha256 is None:
        upstream_presented_sha256 = sha256_text(presented_output) if not question_only else sha256_text("")

    is_qwen3 = reader_model == SECONDARY_READER_MODEL
    rendered = render_qwen3_chatml(messages, think=False) if is_qwen3 else render_qwen25_chatml(messages)
    prompt_hash = sha256_text(rendered)

    in_tok_cl100k, _ = count_tokens(messages[1]["content"])
    rendered_tok_cl100k, _ = count_tokens(rendered)
    tok_path = tokenizer_path_for_model(reader_model)
    native_in = count_native_tokens_batch([rendered], tok_path)[0] if tok_path.exists() else None

    payload: dict[str, Any] = {
        "model": reader_model,
        "messages": messages,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {
            "temperature": 0,
            "num_ctx": READER_NUM_CTX,
            "repeat_penalty": 1.0,
            "num_predict": READER_NUM_PREDICT,
        },
    }
    if is_qwen3:
        payload["think"] = False

    t0 = time.perf_counter()
    error_msg: str | None = None
    is_timeout = False
    raw_response = ""
    thinking_text = ""
    load_ms = 0.0
    prompt_eval_ms: float | None = None
    eval_ms: float | None = None
    runtime_prompt_tokens: int | None = None
    output_tokens_native: int | None = None
    done_reason: str | None = None

    try:
        data = _post_ollama_json("/api/chat", payload, base_url=base_url, timeout=timeout)
        msg_obj = data.get("message", {}) or {}
        raw_response = str(msg_obj.get("content") or "")
        thinking_text = str(msg_obj.get("thinking") or "")
        load_ms = float(data.get("load_duration") or 0) / 1e6
        if data.get("prompt_eval_duration") is not None:
            prompt_eval_ms = float(data["prompt_eval_duration"]) / 1e6
        if data.get("eval_duration") is not None:
            eval_ms = float(data["eval_duration"]) / 1e6
        if data.get("prompt_eval_count") is not None:
            runtime_prompt_tokens = int(data["prompt_eval_count"])
        if data.get("eval_count") is not None:
            output_tokens_native = int(data["eval_count"])
        done_reason = data.get("done_reason")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        error_msg = f"HTTP {exc.code}: {detail[:300]}"
    except Exception as exc:  # noqa: BLE001
        is_timeout = _is_timeout_error(exc)
        error_msg = f"{type(exc).__name__}: {exc}"

    latency_ms = (time.perf_counter() - t0) * 1000.0
    warm_latency_ms = max(0.0, latency_ms - load_ms)
    ollama_compute_ms = (
        (prompt_eval_ms or 0.0) + (eval_ms or 0.0)
        if (prompt_eval_ms is not None or eval_ms is not None)
        else None
    )
    out_tok_cl100k, _ = count_tokens(raw_response)
    input_budget_exceeded = bool(
        (native_in is not None and native_in > READER_MAX_INPUT_TOKENS)
        or (runtime_prompt_tokens is not None and runtime_prompt_tokens > READER_MAX_INPUT_TOKENS)
    )
    generation_limit_hit = done_reason == "length"
    eos_token_hit = (done_reason == "stop") if error_msg is None else None
    truncated = input_budget_exceeded or generation_limit_hit

    if error_msg is not None:
        record_status = "timeout" if is_timeout else "infrastructure_error"
    elif input_budget_exceeded:
        record_status = "runtime_input_truncated"
    elif generation_limit_hit:
        record_status = "generation_limit"
    else:
        _, parse_err, _used_fence = parse_reader_json(raw_response)
        record_status = "invalid_json" if parse_err is not None else "ok"

    return make_reader_record(
        run_id=run_id,
        run_config_sha256=run_config_sha256,
        attempt=attempt,
        record_status=record_status,
        upstream_presented_sha256=upstream_presented_sha256,
        upstream_record_status=upstream_record_status,
        sample_id=sid,
        split=split,
        method=method_name,
        track=track,
        question_id=qid,
        slot=slot,
        reader_model=reader_model,
        model_revision=_get_manifest_digest(reader_model),
        quantization="Q4_K_M",
        runtime=f"ollama:{reader_model}",
        role_token_escape_policy=escape_policy,
        input_has_control_tokens=has_control_tokens(fed_output),
        output_has_control_tokens=has_control_tokens(raw_response),
        rendered_prompt_sha256=prompt_hash,
        route_mode="question_only" if question_only else "blind_single_candidate",
        raw_response=raw_response,
        presented_output=fed_output,
        input_tokens_cl100k=in_tok_cl100k,
        rendered_input_tokens_cl100k=rendered_tok_cl100k,
        output_tokens_cl100k=out_tok_cl100k,
        input_tokens_native=native_in,
        runtime_prompt_tokens=runtime_prompt_tokens,
        output_tokens_native=output_tokens_native,
        latency_ms=latency_ms,
        warm_latency_ms=warm_latency_ms,
        load_ms=load_ms,
        prompt_eval_ms=prompt_eval_ms,
        eval_ms=eval_ms,
        truncated=truncated,
        input_budget_exceeded=input_budget_exceeded,
        generation_limit_hit=generation_limit_hit,
        eos_token_hit=eos_token_hit,
        done_reason=done_reason,
        error=error_msg,
        extra={
            "think_disabled": is_qwen3,
            "thinking_chars": len(thinking_text),
            "raw_has_think_tag": "<think>" in raw_response.lower(),
            "escape_presented": escape_presented,
            "ollama_compute_ms": round(ollama_compute_ms, 3) if ollama_compute_ms is not None else None,
        },
    )
