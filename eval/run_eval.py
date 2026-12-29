"""Evaluate raw, rules-based, and OpenAI-compatible LLM compactors on JSONL benchmarks."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compactor.backends import OpenAICompatBackend, RulesBackend, resolve_provider_config
from compactor.facts import VERIFIER_VERSION, evaluate_compaction, verify_or_patch
from compactor.tokenizer import count_tokens


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil((pct / 100.0) * len(ordered)) - 1
    rank = max(0, min(len(ordered) - 1, rank))
    return ordered[rank]


def load_dataset(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if "raw_output" not in item or "expected_facts" not in item:
                raise ValueError(f"{path}:{line_no} missing required 'raw_output' or 'expected_facts'")
            records.append(item)
    return records


def _aggregate(rows: list[dict[str, object]]) -> dict[str, object]:
    n = len(rows)
    if n == 0:
        return {
            "count": 0,
            "avg_raw_tokens": 0.0,
            "avg_compact_tokens": 0.0,
            "micro_savings": 0.0,
            "avg_compression_ratio": 0.0,
            "avg_fact_recall": 0.0,
            "tuple_recall": None,
            "tuple_total": 0,
            "tuple_samples": 0,
            "tuple_precision": None,
            "diag_ref_total": 0,
            "avg_relation_accuracy": 0.0,
            "sample_perfect_rate": 0.0,
            "hallucination_sample_rate": 0.0,
            "section_contradiction_rate": 0.0,
            "perfect_recall_rate": 0.0,
            "grounded_rate": 0.0,
            "format_valid_rate": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "error_count": 0,
            "verifier_version": VERIFIER_VERSION,
        }
    latencies = [float(r["latency_ms"]) for r in rows]
    total_raw = sum(int(r["raw_tokens"]) for r in rows)
    total_compact = sum(int(r["compact_tokens"]) for r in rows)
    micro_savings = 0.0 if total_raw == 0 else (total_raw - total_compact) / total_raw
    tuple_total = sum(int(r.get("total_tuples", 0)) for r in rows)
    tuple_samples = sum(1 for r in rows if int(r.get("total_tuples", 0)) > 0)
    tuple_matched = sum(
        int(r.get("total_tuples", 0)) - len(r.get("missing_tuples", []))
        for r in rows
        if int(r.get("total_tuples", 0)) > 0
    )
    tuple_recall = None if tuple_total == 0 else tuple_matched / tuple_total
    diag_ref_total = sum(int(r.get("diag_ref_total", 0)) for r in rows)
    diag_ref_grounded = sum(int(r.get("diag_ref_grounded", 0)) for r in rows)
    tuple_precision = None if diag_ref_total == 0 else diag_ref_grounded / diag_ref_total
    return {
        "count": n,
        "avg_raw_tokens": total_raw / n,
        "avg_compact_tokens": total_compact / n,
        "micro_savings": micro_savings,
        "avg_compression_ratio": sum(float(r["compression_ratio"]) for r in rows) / n,
        "avg_fact_recall": sum(float(r["recall"]) for r in rows) / n,
        "tuple_recall": tuple_recall,
        "tuple_total": tuple_total,
        "tuple_samples": tuple_samples,
        "tuple_precision": tuple_precision,
        "diag_ref_total": diag_ref_total,
        "avg_relation_accuracy": sum(float(r.get("relation_accuracy", 1.0)) for r in rows) / n,
        "sample_perfect_rate": sum(1 for r in rows if bool(r.get("sample_perfect", False))) / n,
        "hallucination_sample_rate": sum(1 for r in rows if bool(r.get("hallucinated_sample", False))) / n,
        "section_contradiction_rate": sum(1 for r in rows if bool(r.get("has_contradiction", False))) / n,
        "perfect_recall_rate": sum(1 for r in rows if float(r["recall"]) >= 1.0) / n,
        "grounded_rate": sum(1 for r in rows if bool(r.get("grounded", True))) / n,
        "format_valid_rate": sum(1 for r in rows if bool(r["format_valid"])) / n,
        "p50_latency_ms": _percentile(latencies, 50.0),
        "p95_latency_ms": _percentile(latencies, 95.0),
        "error_count": sum(1 for r in rows if r.get("error")),
        "verifier_version": VERIFIER_VERSION,
    }


def run_single_backend(
    records: list[dict[str, object]],
    label: str,
    backend_kind: str,
    base_url: str = "",
    model: str = "",
    api_key: str = "ollama",
    verify_patch: bool = False,
    min_recall: float = 0.95,
    bypass_chars: int = 500,
    max_lines: int = 40,
) -> dict[str, object]:
    """Run one backend across all benchmark records and aggregate metrics."""
    rows: list[dict[str, object]] = []
    by_category: dict[str, list[dict[str, object]]] = defaultdict(list)

    rules_backend = RulesBackend(bypass_chars=bypass_chars, max_lines=max_lines)
    llm_backend = (
        OpenAICompatBackend(base_url=base_url, model=model, api_key=api_key)
        if backend_kind == "llm"
        else None
    )

    for rec in records:
        rec_id = str(rec.get("id", "unknown"))
        category = str(rec.get("category", "uncategorized"))
        cmd = str(rec.get("cmd", ""))
        exit_code = int(rec.get("exit_code", 0))
        raw_output = str(rec["raw_output"])
        expected_facts = [str(f) for f in rec["expected_facts"]]
        raw_tuples = rec.get("expected_tuples") or []
        expected_tuples = [[str(item) for item in tup] for tup in raw_tuples]
        forbidden_claims = [str(c) for c in (rec.get("forbidden_claims") or [])]

        error_msg = None
        patched = False
        if backend_kind == "raw":
            t0 = time.perf_counter()
            compacted = raw_output
            latency_ms = (time.perf_counter() - t0) * 1000.0
        elif backend_kind == "rules":
            res = rules_backend.compact(cmd=cmd, exit_code=exit_code, raw_output=raw_output)
            compacted = str(res["compacted"])
            latency_ms = float(res["latency_ms"])
        elif backend_kind == "llm":
            assert llm_backend is not None
            res = llm_backend.compact(cmd=cmd, exit_code=exit_code, raw_output=raw_output)
            compacted = str(res["compacted"])
            latency_ms = float(res["latency_ms"])
            error_msg = res["error"]
            if error_msg or not compacted:
                fallback = rules_backend.compact(cmd=cmd, exit_code=exit_code, raw_output=raw_output)
                compacted = str(fallback["compacted"])
        else:
            raise ValueError(f"Unsupported backend_kind: {backend_kind}")

        if verify_patch and backend_kind != "raw":
            compacted, patch_info = verify_or_patch(compacted, expected_facts, min_recall=min_recall)
            patched = bool(patch_info.get("patched", False))

        metrics = evaluate_compaction(
            raw_output=raw_output,
            compacted_text=compacted,
            expected_facts=expected_facts,
            require_contract=(backend_kind == "llm" and not error_msg),
            exit_code=exit_code,
            expected_tuples=expected_tuples,
            forbidden_claims=(None if backend_kind == "raw" else forbidden_claims),
        )
        if backend_kind == "raw":
            # Raw baseline represents passing exit_code alongside stdout without compression.
            raw_with_exit = f"{raw_output}\nexit_code={exit_code}"
            raw_metrics = evaluate_compaction(
                raw_output=raw_output,
                compacted_text=raw_with_exit,
                expected_facts=expected_facts,
                require_contract=False,
                exit_code=exit_code,
                expected_tuples=expected_tuples,
                forbidden_claims=None,
            )
            metrics["recall"] = raw_metrics["recall"]
            metrics["matched"] = raw_metrics["matched"]
            metrics["missing"] = raw_metrics["missing"]
            metrics["relation_accuracy"] = raw_metrics["relation_accuracy"]
            metrics["missing_tuples"] = raw_metrics["missing_tuples"]
            metrics["sample_perfect"] = raw_metrics["sample_perfect"]
            metrics["hallucinated_sample"] = raw_metrics["hallucinated_sample"]
            metrics["grounded"] = raw_metrics["grounded"]
            metrics["compact_tokens"] = metrics["raw_tokens"]
            metrics["compression_ratio"] = 0.0

        row = {
            "id": rec_id,
            "category": category,
            "cmd": cmd,
            "exit_code": exit_code,
            "latency_ms": latency_ms,
            "error": error_msg,
            "patched": patched,
            "compacted": "" if backend_kind == "raw" else compacted,
            **metrics,
        }
        rows.append(row)
        by_category[category].append(row)

    category_summary = {cat: _aggregate(cat_rows) for cat, cat_rows in sorted(by_category.items())}
    return {
        "label": label,
        "backend_kind": backend_kind,
        "verify_patch": verify_patch,
        "overall": _aggregate(rows),
        "by_category": category_summary,
        "samples": rows,
    }


def render_markdown_report(
    results: list[dict[str, object]],
    dataset_path: str,
    sample_count: int,
    tokenizer_name: str,
) -> str:
    """Format benchmark results as a GitHub-flavored Markdown report."""
    lines = [
        "# Critical-Fact Recall Benchmark Report",
        "",
        f"- **Dataset**: `{dataset_path}` ({sample_count} samples)",
        f"- **Tokenizer**: `{tokenizer_name}`",
        f"- **Verifier**: `v{VERIFIER_VERSION}`",
        "",
        "## Overall Leaderboard",
        "",
        "| Backend | Avg Raw Tok | Avg Compact Tok | Micro Save | Macro Save | Fact Recall | Tuple Rec | Sample Perfect | Halluc Sample | Format Valid | P50 (ms) | P95 (ms) | Errors |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for res in results:
        o = res["overall"]
        assert isinstance(o, dict)
        tuple_rec_str = "—" if o["tuple_recall"] is None else f"{o['tuple_recall'] * 100:.1f}%"
        lines.append(
            f"| `{res['label']}` "
            f"| {o['avg_raw_tokens']:.1f} "
            f"| {o['avg_compact_tokens']:.1f} "
            f"| {o['micro_savings'] * 100:.1f}% "
            f"| {o['avg_compression_ratio'] * 100:.1f}% "
            f"| {o['avg_fact_recall'] * 100:.1f}% "
            f"| {tuple_rec_str} "
            f"| {o['sample_perfect_rate'] * 100:.1f}% "
            f"| {o['hallucination_sample_rate'] * 100:.1f}% "
            f"| {o['format_valid_rate'] * 100:.1f}% "
            f"| {o['p50_latency_ms']:.2f} "
            f"| {o['p95_latency_ms']:.2f} "
            f"| {o['error_count']} |"
        )

    lines.extend(["", "## Per-Category Breakdown", ""])
    for res in results:
        lines.extend(
            [
                f"### `{res['label']}`",
                "",
                "| Category | N | Avg Raw Tok | Avg Compact Tok | Micro Save | Macro Save | Fact Recall | Tuple Rec | Sample Perfect | Halluc Sample |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        by_cat = res["by_category"]
        assert isinstance(by_cat, dict)
        for cat, stats in by_cat.items():
            cat_tuple_str = "—" if stats["tuple_recall"] is None else f"{stats['tuple_recall'] * 100:.1f}%"
            lines.append(
                f"| `{cat}` "
                f"| {stats['count']} "
                f"| {stats['avg_raw_tokens']:.1f} "
                f"| {stats['avg_compact_tokens']:.1f} "
                f"| {stats['micro_savings'] * 100:.1f}% "
                f"| {stats['avg_compression_ratio'] * 100:.1f}% "
                f"| {stats['avg_fact_recall'] * 100:.1f}% "
                f"| {cat_tuple_str} "
                f"| {stats['sample_perfect_rate'] * 100:.1f}% "
                f"| {stats['hallucination_sample_rate'] * 100:.1f}% |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Critical-Fact Recall Benchmark.")
    parser.add_argument("--dataset", type=Path, default=Path("data/eval_seed.jsonl"), help="Path to eval JSONL.")
    parser.add_argument(
        "--backend",
        choices=("raw", "rules", "llm"),
        default="rules",
        help="Primary backend to evaluate.",
    )
    parser.add_argument(
        "--compare-baselines",
        action="store_true",
        help="Always include raw and rules baselines in the report.",
    )
    parser.add_argument(
        "--provider",
        choices=("custom", "minimax", "deepseek", "ollama"),
        default="custom",
        help="Provider preset resolving base URL, model, and API key from environment variables.",
    )
    parser.add_argument(
        "--base-url",
        default="",
        help="OpenAI-compatible base URL for --backend llm (overrides --provider default).",
    )
    parser.add_argument(
        "--model",
        default="",
        help="Model name for --backend llm (overrides --provider default).",
    )
    parser.add_argument(
        "--api-key",
        default="",
        help="API key for --backend llm (overrides --provider env var).",
    )
    parser.add_argument("--verify-patch", action="store_true", help="Enable verify_or_patch safety net.")
    parser.add_argument("--min-recall", type=float, default=0.95, help="Threshold for verify_or_patch.")
    parser.add_argument("--bypass-chars", type=int, default=500, help="Rules bypass character threshold.")
    parser.add_argument("--max-lines", type=int, default=40, help="Rules max lines kept.")
    parser.add_argument("--out-json", type=Path, help="Optional path to write full JSON results.")
    parser.add_argument("--out-md", type=Path, help="Optional path to write Markdown report.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    records = load_dataset(args.dataset)
    _, tokenizer_name = count_tokens("sample")

    results: list[dict[str, object]] = []
    if args.compare_baselines or args.backend == "raw":
        results.append(run_single_backend(records, label="raw", backend_kind="raw"))
    if args.compare_baselines or args.backend == "rules":
        label = "rules+verify" if (args.verify_patch and args.backend == "rules") else "rules"
        results.append(
            run_single_backend(
                records,
                label=label,
                backend_kind="rules",
                verify_patch=(args.verify_patch and args.backend == "rules"),
                min_recall=args.min_recall,
                bypass_chars=args.bypass_chars,
                max_lines=args.max_lines,
            )
        )
    if args.backend == "llm":
        base_url, model, api_key = resolve_provider_config(
            provider=args.provider,
            base_url=args.base_url or os.environ.get("COMPACTOR_BASE_URL", ""),
            model=args.model or os.environ.get("COMPACTOR_MODEL", ""),
            api_key=args.api_key or os.environ.get("COMPACTOR_API_KEY", ""),
        )
        label = f"llm:{model}" + ("+verify" if args.verify_patch else "")
        results.append(
            run_single_backend(
                records,
                label=label,
                backend_kind="llm",
                base_url=base_url,
                model=model,
                api_key=api_key,
                verify_patch=args.verify_patch,
                min_recall=args.min_recall,
                bypass_chars=args.bypass_chars,
                max_lines=args.max_lines,
            )
        )

    report_md = render_markdown_report(
        results=results,
        dataset_path=args.dataset.as_posix(),
        sample_count=len(records),
        tokenizer_name=tokenizer_name,
    )

    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(report_md, encoding="utf-8")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps({"dataset": args.dataset.as_posix(), "tokenizer": tokenizer_name, "results": results}, indent=2),
            encoding="utf-8",
        )

    sys.stdout.write(report_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
