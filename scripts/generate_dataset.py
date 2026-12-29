"""Generate sanitized, fact-verified, grounded ChatML SFT data using dual Teachers."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compactor.backends import OpenAICompatBackend, RulesBackend, resolve_provider_config
from compactor.facts import check_format_validity, evaluate_compaction, extract_critical_facts
from compactor.prompts import build_messages
from compactor.sanitizer import sanitize_text


def _rules_to_contract(cmd: str, exit_code: int, raw_output: str, compacted: str) -> str:
    """Wrap deterministic rules output in the Output Contract for dry-run pipeline testing."""
    status = "PASS" if exit_code == 0 else "FAIL"
    body_lines = [ln for ln in compacted.splitlines() if ln.strip() and not ln.startswith("[COMPACTED ")]
    error_lines = [
        f"- {ln.strip()}"
        for ln in body_lines
        if any(
            tok in ln.lower()
            for tok in ("error", "fail", "exception", "eresolve", "crash", "oomkilled", "500", "502", "429", "conflict")
        )
    ][:8]
    if not error_lines:
        error_lines = ["- none"]

    fact_lines = [f"- exit_code={exit_code}"] if exit_code != 0 else []
    extracted = extract_critical_facts(raw_output, exit_code=exit_code)
    for item in extracted[:12]:
        if item != f"exit_code={exit_code}":
            fact_lines.append(f"- {item}")
    if not fact_lines:
        fact_lines = [f"- cmd={cmd or '<unknown>'} completed with exit_code={exit_code}"]

    return "\n".join(
        [
            f"STATUS: {status} ({cmd or 'command'} exited with {exit_code})",
            "KEY_ERRORS:",
            *error_lines,
            "KEY_FACTS:",
            *fact_lines,
        ]
    )


def _validate_candidate(
    raw_output: str,
    candidate: str,
    expected_facts: list[str],
    exit_code: int,
    min_recall: float,
    min_compression: float,
    max_compact_tokens: int,
) -> tuple[dict[str, object], list[str]]:
    metrics = evaluate_compaction(
        raw_output=raw_output,
        compacted_text=candidate,
        expected_facts=expected_facts,
        require_contract=True,
        exit_code=exit_code,
    )
    reasons: list[str] = []
    if not metrics["format_valid"]:
        reasons.append("invalid_contract_format")
    if float(metrics["recall"]) < min_recall:
        missing = ", ".join(str(x) for x in metrics["missing"])
        reasons.append(f"low_recall={float(metrics['recall']):.3f} (missing: {missing})")
    if not metrics["grounded"]:
        hallucinated = ", ".join(str(x) for x in metrics["hallucinations"])
        reasons.append(f"hallucinated: {hallucinated}")
    if float(metrics["compression_ratio"]) < min_compression:
        reasons.append(f"low_compression={float(metrics['compression_ratio']):.3f}")
    if int(metrics["compact_tokens"]) > max_compact_tokens:
        reasons.append(f"too_long={int(metrics['compact_tokens'])}>{max_compact_tokens}")
    return metrics, reasons


def _generate_with_teacher(
    teacher: OpenAICompatBackend,
    fallback_teacher: OpenAICompatBackend | None,
    cmd: str,
    exit_code: int,
    raw_output: str,
    expected_facts: list[str],
    min_recall: float,
    min_compression: float,
    max_compact_tokens: int,
    max_retries: int,
) -> tuple[bool, str, dict[str, object], list[str], str]:
    base_messages = build_messages(cmd=cmd, exit_code=exit_code, raw_output=raw_output)
    messages = list(base_messages)
    last_output = ""
    last_metrics: dict[str, object] = {}
    last_reasons: list[str] = []
    last_source = teacher.model

    for attempt in range(max_retries + 1):
        use_fallback = fallback_teacher is not None and attempt == max_retries and max_retries > 0
        active = fallback_teacher if use_fallback else teacher
        assert active is not None
        last_source = active.model

        res = active.compact_messages(messages)
        backoff_waits = 0
        while res["error"] and ("HTTP 429" in str(res["error"]) or "HTTP 5" in str(res["error"])) and backoff_waits < 4:
            backoff_waits += 1
            time.sleep(min(30, 5 * (2 ** (backoff_waits - 1))))
            res = active.compact_messages(messages)
        if res["error"]:
            last_reasons = [f"teacher_error ({active.model}): {res['error']}"]
            continue

        candidate = str(res["compacted"]).strip()
        metrics, reasons = _validate_candidate(
            raw_output=raw_output,
            candidate=candidate,
            expected_facts=expected_facts,
            exit_code=exit_code,
            min_recall=min_recall,
            min_compression=min_compression,
            max_compact_tokens=max_compact_tokens,
        )

        last_output = candidate
        last_metrics = metrics
        last_reasons = reasons

        if not reasons:
            return True, candidate, metrics, [], last_source

        if attempt < max_retries:
            feedback = (
                "Your previous summary failed validation: "
                + "; ".join(reasons)
                + ". Regenerate strictly following STATUS / KEY_ERRORS / KEY_FACTS, copy every missing fact verbatim, remove any hallucinated path/code not in RAW_OUTPUT, and stay concise."
            )
            messages = [
                *base_messages,
                {"role": "assistant", "content": candidate},
                {"role": "user", "content": feedback},
            ]

    return False, last_output, last_metrics, last_reasons, last_source


def _load_existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                ids.add(str(json.loads(stripped).get("id", "")))
            except json.JSONDecodeError:
                continue
    return ids


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build verified ChatML SFT dataset from raw tool logs.")
    parser.add_argument("--input", type=Path, required=True, help="Input JSONL with cmd, exit_code, raw_output.")
    parser.add_argument("--out-train", type=Path, required=True, help="Output JSONL for passing ChatML samples.")
    parser.add_argument("--out-rejected", type=Path, required=True, help="Output JSONL for rejected samples.")
    parser.add_argument(
        "--provider",
        choices=("minimax", "deepseek", "ollama", "custom"),
        default="minimax",
        help="Teacher provider preset (default: minimax).",
    )
    parser.add_argument("--base-url", default="", help="Teacher OpenAI-compatible base URL override.")
    parser.add_argument("--model", default="", help="Primary Teacher model override (default for minimax: deepseek-flash).")
    parser.add_argument(
        "--fallback-model",
        default=None,
        help="Fallback Teacher model used on final retry (default for minimax: MiniMax-M4).",
    )
    parser.add_argument("--api-key", default="", help="Teacher API key override (defaults to provider env var).")
    parser.add_argument("--workers", type=int, default=10, help="Concurrent worker threads.")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on samples to process (0 = all).")
    parser.add_argument("--resume", action="store_true", help="Skip sample IDs already present in --out-train.")
    parser.add_argument("--min-recall", type=float, default=0.95, help="Minimum Critical-Fact Recall.")
    parser.add_argument("--min-compression", type=float, default=0.45, help="Minimum token compression ratio.")
    parser.add_argument("--max-compact-tokens", type=int, default=260, help="Maximum compacted token count.")
    parser.add_argument("--max-retries", type=int, default=2, help="Retries per failing sample.")
    parser.add_argument(
        "--dry-run-rules",
        action="store_true",
        help="Use deterministic rules wrapper instead of calling a Teacher API.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    args.out_train.parent.mkdir(parents=True, exist_ok=True)
    args.out_rejected.parent.mkdir(parents=True, exist_ok=True)

    done_ids = _load_existing_ids(args.out_train) if args.resume else set()

    records: list[dict[str, object]] = []
    with args.input.open("r", encoding="utf-8") as fin:
        for idx, line in enumerate(fin, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            rec.setdefault("id", f"sample-{idx}")
            if str(rec["id"]) in done_ids:
                continue
            records.append(rec)
            if args.limit > 0 and len(records) >= args.limit:
                break

    if not records:
        print(f"Nothing to process (resume skipped {len(done_ids)} existing samples).")
        return 0

    rules = RulesBackend()
    teacher: OpenAICompatBackend | None = None
    fallback_teacher: OpenAICompatBackend | None = None

    if not args.dry_run_rules:
        base_url, model, api_key = resolve_provider_config(
            provider=args.provider,
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
        )
        if not api_key:
            print(f"Error: missing API key for provider '{args.provider}'.", file=sys.stderr)
            return 2
        teacher = OpenAICompatBackend(base_url=base_url, model=model, api_key=api_key, timeout=90, max_tokens=2048)

        fb_model = args.fallback_model
        if fb_model is None:
            fb_model = "MiniMax-M4" if args.provider == "minimax" and model != "MiniMax-M4" else ""
        if fb_model and fb_model != model:
            fallback_teacher = OpenAICompatBackend(
                base_url=base_url, model=fb_model, api_key=api_key, timeout=90, max_tokens=2048
            )

    lock = threading.Lock()
    passed_count = 0
    rejected_count = 0
    processed = 0
    total = len(records)

    train_mode = "a" if args.resume and args.out_train.exists() else "w"
    rej_mode = "a" if args.resume and args.out_rejected.exists() else "w"

    def process_one(rec: dict[str, object]) -> tuple[bool, dict[str, object]]:
        rec_id = str(rec["id"])
        category = str(rec.get("category", "uncategorized"))
        cmd = sanitize_text(str(rec.get("cmd", "")))
        exit_code = int(rec.get("exit_code", 0))
        raw_output = sanitize_text(str(rec.get("raw_output", "")))
        if rec.get("expected_facts"):
            expected_facts = [sanitize_text(str(f)) for f in rec["expected_facts"]]
        else:
            expected_facts = extract_critical_facts(raw_output, exit_code=exit_code)

        if args.dry_run_rules:
            rules_res = rules.compact(cmd=cmd, exit_code=exit_code, raw_output=raw_output)
            candidate = _rules_to_contract(cmd, exit_code, raw_output, str(rules_res["compacted"]))
            metrics, reasons = _validate_candidate(
                raw_output=raw_output,
                candidate=candidate,
                expected_facts=expected_facts,
                exit_code=exit_code,
                min_recall=args.min_recall,
                min_compression=args.min_compression,
                max_compact_tokens=args.max_compact_tokens,
            )
            ok = len(reasons) == 0 and check_format_validity(candidate)
            source = "dry_run_rules"
        else:
            assert teacher is not None
            ok, candidate, metrics, reasons, source = _generate_with_teacher(
                teacher=teacher,
                fallback_teacher=fallback_teacher,
                cmd=cmd,
                exit_code=exit_code,
                raw_output=raw_output,
                expected_facts=expected_facts,
                min_recall=args.min_recall,
                min_compression=args.min_compression,
                max_compact_tokens=args.max_compact_tokens,
                max_retries=args.max_retries,
            )

        if ok:
            return True, {
                "id": rec_id,
                "category": category,
                "messages": build_messages(
                    cmd=cmd, exit_code=exit_code, raw_output=raw_output, assistant_content=candidate
                ),
                "metadata": {
                    "recall": metrics.get("recall"),
                    "grounded": metrics.get("grounded"),
                    "compression_ratio": metrics.get("compression_ratio"),
                    "raw_tokens": metrics.get("raw_tokens"),
                    "compact_tokens": metrics.get("compact_tokens"),
                    "source": source,
                },
            }
        return False, {
            "id": rec_id,
            "category": category,
            "cmd": cmd,
            "exit_code": exit_code,
            "source": source,
            "reasons": reasons,
            "metrics": metrics,
            "candidate": candidate,
        }

    with (
        args.out_train.open(train_mode, encoding="utf-8") as f_train,
        args.out_rejected.open(rej_mode, encoding="utf-8") as f_rej,
    ):
        workers = max(1, 1 if args.dry_run_rules else args.workers)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(process_one, rec) for rec in records]
            for fut in as_completed(futures):
                ok, payload = fut.result()
                with lock:
                    processed += 1
                    if ok:
                        f_train.write(json.dumps(payload, ensure_ascii=False) + "\n")
                        f_train.flush()
                        passed_count += 1
                    else:
                        f_rej.write(json.dumps(payload, ensure_ascii=False) + "\n")
                        f_rej.flush()
                        rejected_count += 1
                    if processed % 50 == 0 or processed == total:
                        rate = passed_count / processed * 100.0
                        print(f"[{processed}/{total}] Passed: {passed_count} ({rate:.1f}%), Rejected: {rejected_count}", flush=True)

    print(f"Done. Passed: {passed_count}, Rejected: {rejected_count} (skipped {len(done_ids)} resumed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
