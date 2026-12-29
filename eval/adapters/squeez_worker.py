"""Subprocess worker executed inside isolated ``eval/work/venv-squeez`` (Python 3.11).

Uses verbatim ``squeez.inference.extractor._build_messages`` and ``ToolOutputExtractor``
from pinned ``KRLabsOrg/squeez`` @ ``aa0bd37c4d32ade33f98e4b278801e4f139fbd9e``.
Supports per-item JSONL streaming persistence (``--stream-jsonl``) and exact EOS detection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

SQUEEZ_MODEL_ID = "KRLabsOrg/squeez-2b"
SQUEEZ_MODEL_REVISION = "9d38282ae6174c180fc4c92c2214420503050b98"
SQUEEZ_MAX_LENGTH = 4096
SQUEEZ_MAX_NEW_TOKENS = 1024

_RELEVANT_LINES_RE = re.compile(r"<relevant_lines>\s*\n?(.*?)\n?\s*</relevant_lines>", re.DOTALL)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_eos_ids(tokenizer: Any, model: Any) -> set[int]:
    ids: set[int] = set()
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(tok_eos, int):
        ids.add(tok_eos)
    elif isinstance(tok_eos, (list, tuple, set)):
        ids.update(int(x) for x in tok_eos if x is not None)
    gen_cfg = getattr(model, "generation_config", None)
    cfg_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
    if isinstance(cfg_eos, int):
        ids.add(cfg_eos)
    elif isinstance(cfg_eos, (list, tuple, set)):
        ids.update(int(x) for x in cfg_eos if x is not None)
    return ids


def cmd_budget_check(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    from squeez.data.config import SYSTEM_PROMPT
    from squeez.inference.extractor import _build_messages

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    tok_dir = str(args.tokenizer_dir)
    jobs: list[dict[str, Any]] = payload["jobs"]

    tokenizer = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
    empty_msgs = _build_messages("", "")
    empty_rendered = tokenizer.apply_chat_template(empty_msgs, tokenize=False, add_generation_prompt=True)
    empty_tokens_default = len(tokenizer(empty_rendered, truncation=False)["input_ids"])
    empty_tokens_no_spec = len(tokenizer(empty_rendered, truncation=False, add_special_tokens=False)["input_ids"])

    results: list[dict[str, Any]] = []
    over_count = 0
    for job in jobs:
        task = str(job["task"])
        raw_output = str(job["raw_output"])
        messages = _build_messages(task, raw_output)
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        toks_default = len(tokenizer(rendered, truncation=False)["input_ids"])
        toks_no_spec = len(tokenizer(rendered, truncation=False, add_special_tokens=False)["input_ids"])
        raw_body_toks = len(tokenizer(raw_output, truncation=False, add_special_tokens=False)["input_ids"])
        over = toks_default > SQUEEZ_MAX_LENGTH
        if over:
            over_count += 1
        results.append(
            {
                "sample_id": job["sample_id"],
                "split": job["split"],
                "mode": job["mode"],
                "question_id": job.get("question_id"),
                "extractor_input_tokens": toks_default,
                "no_special_input_tokens": toks_no_spec,
                "raw_body_tokens": raw_body_toks,
                "system_framing_overhead_tokens": toks_default - raw_body_toks,
                "over_4096": over,
                "headroom_4096": SQUEEZ_MAX_LENGTH - toks_default,
                "rendered_prompt_sha256": _sha256_text(rendered),
                "has_im_start_in_raw": "<|im_start|>" in raw_output,
                "has_im_end_in_raw": "<|im_end|>" in raw_output,
            }
        )

    out = {
        "system_prompt_sha256": _sha256_text(SYSTEM_PROMPT),
        "empty_template_tokens_default": empty_tokens_default,
        "empty_template_tokens_no_special": empty_tokens_no_spec,
        "max_length": SQUEEZ_MAX_LENGTH,
        "total_jobs": len(results),
        "over_4096_count": over_count,
        "max_tokens": max((r["extractor_input_tokens"] for r in results), default=0),
        "results": results,
    }
    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


def _emit_event(obj: dict[str, Any]) -> None:
    print(json.dumps(obj, ensure_ascii=False), flush=True)


def _append_fsync(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def cmd_infer(args: argparse.Namespace) -> int:
    import torch
    from huggingface_hub import snapshot_download

    from squeez.inference.extractor import ToolOutputExtractor, _build_messages

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    jobs: list[dict[str, Any]] = payload["jobs"]
    temperature = float(args.temperature)
    max_new_tokens = int(args.max_new_tokens)
    stream_path = Path(args.stream_jsonl) if args.stream_jsonl else None

    t_load0 = time.perf_counter()
    local_dir = snapshot_download(
        repo_id=SQUEEZ_MODEL_ID,
        revision=SQUEEZ_MODEL_REVISION,
        local_dir=args.model_cache_dir or None,
    )
    local_dir_path = Path(local_dir)
    snapshot_tok_sha = _sha256_file(local_dir_path / "tokenizer.json")
    snapshot_tpl_sha = _sha256_file(local_dir_path / "chat_template.jinja")

    extractor = ToolOutputExtractor(
        model_path=local_dir,
        max_length=SQUEEZ_MAX_LENGTH,
        device=args.device,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    model_dtype = str(next(extractor._model.parameters()).dtype)
    model_device = str(extractor._model.device)
    backend_name = str(extractor._backend)
    eos_ids = _collect_eos_ids(extractor._tokenizer, extractor._model)

    meta: dict[str, Any] = {
        "model_id": SQUEEZ_MODEL_ID,
        "model_revision": SQUEEZ_MODEL_REVISION,
        "backend": backend_name,
        "dtype": model_dtype,
        "device": model_device,
        "load_ms": load_ms,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "use_hub_kernels": os.environ.get("USE_HUB_KERNELS", "1"),
        "snapshot_tokenizer_sha256": snapshot_tok_sha,
        "snapshot_chat_template_sha256": snapshot_tpl_sha,
        "eos_token_ids": sorted(eos_ids),
    }

    if stream_path is not None:
        _emit_event({"event": "model_loaded", **meta})

    results: list[dict[str, Any]] = []
    for idx, job in enumerate(jobs):
        task = str(job["task"])
        raw_output = str(job["raw_output"])
        messages = _build_messages(task, raw_output)
        rendered = extractor._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_hash = _sha256_text(rendered)
        full_input_len = len(extractor._tokenizer(rendered, truncation=False)["input_ids"])

        t0 = time.perf_counter()
        raw_response = ""
        presented = ""
        runtime_prompt_tokens: int | None = None
        output_tokens_native: int | None = None
        error_msg: str | None = None
        done_reason: str | None = None
        eos_token_hit: bool | None = None
        generation_limit_hit = False
        input_budget_exceeded = full_input_len > SQUEEZ_MAX_LENGTH
        decoding_args: dict[str, Any] = {}

        try:
            inputs = extractor._tokenizer(
                rendered,
                return_tensors="pt",
                truncation=True,
                max_length=extractor.max_length,
            )
            runtime_prompt_tokens = int(inputs["input_ids"].shape[1])
            inputs = {k: v.to(extractor._model.device) for k, v in inputs.items()}

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": temperature > 0.0,
                "pad_token_id": extractor._tokenizer.pad_token_id,
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = temperature
            decoding_args = {
                "max_new_tokens": max_new_tokens,
                "do_sample": gen_kwargs["do_sample"],
                "temperature": temperature,
            }

            with torch.no_grad():
                outputs = extractor._model.generate(**inputs, **gen_kwargs)

            gen_ids = outputs[0][inputs["input_ids"].shape[1] :]
            output_tokens_native = int(gen_ids.shape[0])
            eos_token_hit = bool(output_tokens_native > 0 and int(gen_ids[-1].item()) in eos_ids)
            generation_limit_hit = bool(output_tokens_native >= max_new_tokens and not eos_token_hit)
            raw_response = extractor._tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            m = _RELEVANT_LINES_RE.search(raw_response)
            presented = m.group(1).strip() if m else raw_response
            done_reason = "length" if generation_limit_hit else "stop"
        except Exception as exc:  # noqa: BLE001
            error_msg = f"{type(exc).__name__}: {exc}"

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        truncated = input_budget_exceeded or generation_limit_hit

        if error_msg is not None:
            record_status = "infrastructure_error"
        elif input_budget_exceeded:
            record_status = "runtime_input_truncated"
        elif generation_limit_hit:
            record_status = "generation_limit"
        else:
            record_status = "ok"

        row: dict[str, Any] = {
            "index": idx,
            "sample_id": job["sample_id"],
            "split": job["split"],
            "method": job["method"],
            "track": job["track"],
            "question_id": job.get("question_id"),
            "rendered_prompt": rendered,
            "raw_response": raw_response,
            "presented_output": presented,
            "input_tokens_native": full_input_len,
            "runtime_prompt_tokens": runtime_prompt_tokens,
            "output_tokens_native": output_tokens_native,
            "rendered_prompt_sha256": prompt_hash,
            "input_budget_exceeded": input_budget_exceeded,
            "generation_limit_hit": generation_limit_hit,
            "eos_token_hit": eos_token_hit,
            "truncated": truncated,
            "done_reason": done_reason,
            "record_status": record_status,
            "latency_ms": latency_ms,
            "load_ms": load_ms if idx == 0 else 0.0,
            "error": error_msg,
            "decoding_args": decoding_args,
        }
        if stream_path is not None:
            # Drop large duplicated rendered_prompt from disk stream; pass only its length/hash.
            row_out = {k: v for k, v in row.items() if k != "rendered_prompt"}
            row_out["rendered_prompt_chars"] = len(rendered)
            row_out["rendered_prompt_text_for_cl100k"] = rendered
            _append_fsync(stream_path, row_out)
            _emit_event(
                {
                    "event": "item_done",
                    "index": idx,
                    "sample_id": job["sample_id"],
                    "method": job["method"],
                    "question_id": job.get("question_id"),
                    "record_status": record_status,
                }
            )
        else:
            row["rendered_prompt_text_for_cl100k"] = rendered
            row.pop("rendered_prompt", None)
            results.append(row)

    if args.output:
        out = {**meta, "results": results}
        Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    if stream_path is not None:
        _emit_event({"event": "done", "count": len(jobs)})
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bc = sub.add_parser("budget-check")
    p_bc.add_argument("--input", required=True)
    p_bc.add_argument("--output", required=True)
    p_bc.add_argument("--tokenizer-dir", required=True)

    p_inf = sub.add_parser("infer")
    p_inf.add_argument("--input", required=True)
    p_inf.add_argument("--output", default="")
    p_inf.add_argument("--stream-jsonl", default="")
    p_inf.add_argument("--temperature", type=float, default=0.0)
    p_inf.add_argument("--max-new-tokens", type=int, default=SQUEEZ_MAX_NEW_TOKENS)
    p_inf.add_argument("--device", default="auto")
    p_inf.add_argument("--model-cache-dir", default="")

    args = parser.parse_args(argv)
    if args.cmd == "budget-check":
        return cmd_budget_check(args)
    if args.cmd == "infer":
        return cmd_infer(args)
    raise ValueError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
