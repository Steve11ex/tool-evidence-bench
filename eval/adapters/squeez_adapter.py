"""Main-Python wrapper dispatching Squeez-2B budget checks and streaming inference to venv-squeez."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

from compactor.tokenizer import count_tokens

from . import (
    SQUEEZ_MODEL_ID,
    SQUEEZ_MODEL_REVISION,
    SQUEEZ_REPO_COMMIT,
    make_compressor_record,
)
from .integrity import has_control_tokens

ROOT = Path(__file__).resolve().parent.parent.parent
SQUEEZ_VENV_PYTHON = ROOT / "eval" / "work" / "venv-squeez" / "Scripts" / "python.exe"
SQUEEZ_TOKENIZER_DIR = ROOT / "eval" / "work" / "squeez_tokenizer"
SQUEEZ_WORKER_SCRIPT = Path(__file__).resolve().parent / "squeez_worker.py"


def _worker_env() -> dict[str, str]:
    env = os.environ.copy()
    # Never hardcode a personal local proxy port (Day 8.5 P1-06).
    opt_proxy = env.get("SQUEEZ_HTTP_PROXY", "").strip()
    if opt_proxy:
        env.setdefault("HTTP_PROXY", opt_proxy)
        env.setdefault("HTTPS_PROXY", opt_proxy)
    env.setdefault("NO_PROXY", "localhost,127.0.0.1,::1")
    env["PYTHONUTF8"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    # Disable HF Hub Triton kernels on Windows (pure-PyTorch fallback; upstream squeez_repo untouched).
    env["USE_HUB_KERNELS"] = "0"
    return env


def run_squeez_budget_check(jobs: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify exact official Squeez wrapper rendered prompt token budgets across all jobs."""
    if not SQUEEZ_VENV_PYTHON.exists():
        raise RuntimeError(f"Isolated Squeez venv python not found: {SQUEEZ_VENV_PYTHON}")
    with tempfile.TemporaryDirectory(prefix="squeez_bc_") as tmpdir:
        in_path = Path(tmpdir) / "jobs.json"
        out_path = Path(tmpdir) / "result.json"
        in_path.write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
        proc = subprocess.run(
            [
                str(SQUEEZ_VENV_PYTHON),
                str(SQUEEZ_WORKER_SCRIPT),
                "budget-check",
                "--input",
                str(in_path),
                "--output",
                str(out_path),
                "--tokenizer-dir",
                str(SQUEEZ_TOKENIZER_DIR),
            ],
            env=_worker_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=300,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Squeez budget-check failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
        return json.loads(out_path.read_text(encoding="utf-8"))


def _worker_row_to_record(
    row: dict[str, Any],
    orig_job: dict[str, Any],
    meta: dict[str, Any],
    *,
    run_id: str,
    run_config_sha256: str | None,
    attempt: int,
) -> dict[str, Any]:
    raw_output = str(orig_job["raw_output"])
    presented = str(row.get("presented_output") or "")
    raw_tok, _ = count_tokens(raw_output)
    out_tok, _ = count_tokens(presented)
    rendered_text = row.get("rendered_prompt_text_for_cl100k")
    rendered_in_tok = count_tokens(str(rendered_text))[0] if rendered_text is not None else None
    lat_ms = float(row.get("latency_ms") or 0.0)
    load_ms = float(row.get("load_ms") or 0.0)
    return make_compressor_record(
        run_id=run_id,
        run_config_sha256=run_config_sha256,
        attempt=attempt,
        record_status=str(row.get("record_status") or ("infrastructure_error" if row.get("error") else "ok")),
        sample_id=str(row["sample_id"]),
        split=str(row["split"]),
        method=str(row["method"]),
        track=str(row["track"]),
        question_id=row.get("question_id"),
        model_revision=f"{SQUEEZ_MODEL_ID}@{SQUEEZ_MODEL_REVISION[:12]}|repo@{SQUEEZ_REPO_COMMIT[:12]}",
        quantization=str(meta.get("dtype") or "unknown"),
        runtime=f"transformers-official:{meta.get('backend') or 'transformers'}",
        role_token_escape_policy="squeez_official_none",
        input_has_control_tokens=has_control_tokens(raw_output),
        output_has_control_tokens=has_control_tokens(presented),
        rendered_prompt_sha256=row.get("rendered_prompt_sha256"),
        route_mode="squeez_official",
        compress_calls=1,
        raw_response=str(row.get("raw_response") or ""),
        presented_output=presented,
        input_tokens_cl100k=raw_tok,
        rendered_input_tokens_cl100k=rendered_in_tok,
        output_tokens_cl100k=out_tok,
        input_tokens_native=row.get("input_tokens_native"),
        runtime_prompt_tokens=row.get("runtime_prompt_tokens"),
        output_tokens_native=row.get("output_tokens_native"),
        latency_ms=lat_ms,
        warm_latency_ms=lat_ms,
        load_ms=load_ms,
        truncated=bool(row.get("truncated", False)),
        input_budget_exceeded=bool(row.get("input_budget_exceeded", False)),
        generation_limit_hit=bool(row.get("generation_limit_hit", False)),
        eos_token_hit=row.get("eos_token_hit"),
        done_reason=row.get("done_reason"),
        error=row.get("error"),
        extra={
            "decoding_args": row.get("decoding_args"),
            "device": meta.get("device"),
            "use_hub_kernels": meta.get("use_hub_kernels", "0"),
            "snapshot_tokenizer_sha256": meta.get("snapshot_tokenizer_sha256"),
            "snapshot_chat_template_sha256": meta.get("snapshot_chat_template_sha256"),
        },
    )


def _make_failure_record(
    job: dict[str, Any],
    *,
    record_status: str,
    error_msg: str,
    run_id: str,
    run_config_sha256: str | None,
    attempt: int,
    latency_ms: float = 0.0,
) -> dict[str, Any]:
    raw_output = str(job["raw_output"])
    raw_tok, _ = count_tokens(raw_output)
    return make_compressor_record(
        run_id=run_id,
        run_config_sha256=run_config_sha256,
        attempt=attempt,
        record_status=record_status,
        sample_id=str(job["sample_id"]),
        split=str(job["split"]),
        method=str(job["method"]),
        track=str(job["track"]),
        question_id=job.get("question_id"),
        model_revision=f"{SQUEEZ_MODEL_ID}@{SQUEEZ_MODEL_REVISION[:12]}|repo@{SQUEEZ_REPO_COMMIT[:12]}",
        quantization="unknown",
        runtime="transformers-official:transformers",
        role_token_escape_policy="squeez_official_none",
        input_has_control_tokens=has_control_tokens(raw_output),
        output_has_control_tokens=[],
        rendered_prompt_sha256=None,
        route_mode="squeez_official",
        compress_calls=1,
        raw_response="",
        presented_output="",
        input_tokens_cl100k=raw_tok,
        rendered_input_tokens_cl100k=None,
        output_tokens_cl100k=0,
        input_tokens_native=None,
        runtime_prompt_tokens=None,
        output_tokens_native=None,
        latency_ms=latency_ms,
        warm_latency_ms=latency_ms,
        load_ms=0.0,
        truncated=False,
        error=error_msg,
    )


def _reader_thread(pipe: Any, q: queue.Queue[str | None]) -> None:
    try:
        for line in pipe:
            q.put(line)
    finally:
        q.put(None)


def run_squeez_inference(
    jobs: list[dict[str, Any]],
    *,
    temperature: float = 0.0,
    max_new_tokens: int = 1024,
    device: str = "auto",
    load_timeout_s: float = 600.0,
    item_timeout_s: float = 300.0,
    run_id: str = "dev",
    run_config_sha256: str | None = None,
    attempt: int = 1,
    on_record: Callable[[dict[str, Any]], None] | None = None,
    worker_cmd_override: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run official Squeez-2B in a single resident worker with per-item streaming & idle timeout.

    Every completed item is converted and handed to ``on_record`` immediately after the worker
    flushes & fsyncs it to the raw stream JSONL, so a crash or stall on item ``k`` never loses
    completed items ``0..k-1``.
    """
    if not jobs:
        return [], {}
    if worker_cmd_override is None and not SQUEEZ_VENV_PYTHON.exists():
        raise RuntimeError(f"Isolated Squeez venv python not found: {SQUEEZ_VENV_PYTHON}")

    records: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    emitted_indices: set[int] = set()

    with tempfile.TemporaryDirectory(prefix="squeez_stream_") as tmpdir:
        tmp_path = Path(tmpdir)
        in_path = tmp_path / "jobs.json"
        raw_stream_path = tmp_path / "raw_stream.jsonl"
        in_path.write_text(json.dumps({"jobs": jobs}), encoding="utf-8")

        if worker_cmd_override is not None:
            cmd = [
                *worker_cmd_override,
                "--input",
                str(in_path),
                "--stream-jsonl",
                str(raw_stream_path),
            ]
        else:
            cmd = [
                str(SQUEEZ_VENV_PYTHON),
                str(SQUEEZ_WORKER_SCRIPT),
                "infer",
                "--input",
                str(in_path),
                "--stream-jsonl",
                str(raw_stream_path),
                "--temperature",
                str(temperature),
                "--max-new-tokens",
                str(max_new_tokens),
                "--device",
                device,
            ]

        proc = subprocess.Popen(
            cmd,
            env=_worker_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        out_q: queue.Queue[str | None] = queue.Queue()
        err_lines: list[str] = []

        t_out = threading.Thread(target=_reader_thread, args=(proc.stdout, out_q), daemon=True)
        t_out.start()

        def _drain_stderr() -> None:
            assert proc.stderr is not None
            for ln in proc.stderr:
                err_lines.append(ln)

        t_err = threading.Thread(target=_drain_stderr, daemon=True)
        t_err.start()

        model_loaded = False
        timed_out = False
        raw_offset = 0

        def _consume_raw_stream() -> None:
            nonlocal raw_offset
            if not raw_stream_path.exists():
                return
            lines = raw_stream_path.read_text(encoding="utf-8").splitlines()
            while raw_offset < len(lines):
                ln = lines[raw_offset].strip()
                raw_offset += 1
                if not ln:
                    continue
                row = json.loads(ln)
                idx = int(row["index"])
                if idx in emitted_indices:
                    continue
                rec = _worker_row_to_record(
                    row,
                    jobs[idx],
                    meta,
                    run_id=run_id,
                    run_config_sha256=run_config_sha256,
                    attempt=attempt,
                )
                emitted_indices.add(idx)
                records.append(rec)
                if on_record is not None:
                    on_record(rec)

        try:
            while True:
                wait_limit = item_timeout_s if model_loaded else load_timeout_s
                try:
                    line = out_q.get(timeout=wait_limit)
                except queue.Empty:
                    timed_out = True
                    proc.kill()
                    break
                if line is None:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    evt = json.loads(line)
                except json.JSONDecodeError:
                    continue
                kind = evt.get("event")
                if kind == "model_loaded":
                    meta = {k: v for k, v in evt.items() if k != "event"}
                    model_loaded = True
                elif kind == "item_done":
                    _consume_raw_stream()
                elif kind == "done":
                    _consume_raw_stream()
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=15)
            t_out.join(timeout=5)
            t_err.join(timeout=5)
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
            # Final sweep for any rows written right before crash/exit.
            try:
                _consume_raw_stream()
            except Exception:
                pass

        rc = proc.returncode
        stderr_tail = "".join(err_lines[-40:]).strip()
        if timed_out or rc != 0:
            next_idx = len(emitted_indices)
            if next_idx < len(jobs):
                for missing_idx in range(len(jobs)):
                    if missing_idx not in emitted_indices:
                        err_status = "timeout" if timed_out else "infrastructure_error"
                        reason = (
                            f"Squeez worker idle timeout ({item_timeout_s if model_loaded else load_timeout_s}s)"
                            if timed_out
                            else f"Squeez worker exited rc={rc}: {stderr_tail[:300]}"
                        )
                        fail_rec = _make_failure_record(
                            jobs[missing_idx],
                            record_status=err_status,
                            error_msg=reason,
                            run_id=run_id,
                            run_config_sha256=run_config_sha256,
                            attempt=attempt,
                        )
                        records.append(fail_rec)
                        if on_record is not None:
                            on_record(fail_rec)
                        # Only record the single failing item on crash/timeout so --resume cleanly retries remaining items.
                        break

    meta.setdefault("repo_commit", SQUEEZ_REPO_COMMIT)
    meta["worker_returncode"] = rc
    meta["timed_out"] = timed_out
    return records, meta
