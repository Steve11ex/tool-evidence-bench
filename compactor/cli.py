"""Simple stdin/file CLI for testing rules or local LLM compaction pipelines."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .backends import OpenAICompatBackend, RulesBackend
from .facts import extract_critical_facts, verify_or_patch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compact verbose tool output via rules or an OpenAI-compatible LLM.")
    parser.add_argument("--file", type=Path, help="Read raw output from file instead of stdin.")
    parser.add_argument("--mode", choices=("rules", "llm"), default="rules", help="Compaction backend mode.")
    parser.add_argument("--cmd", default="", help="Original command string for context.")
    parser.add_argument("--exit-code", type=int, default=0, help="Original command exit code.")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("COMPACTOR_BASE_URL", "http://localhost:11434/v1"),
        help="OpenAI-compatible base URL (default: Ollama localhost).",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("COMPACTOR_MODEL", "compactor-4b"),
        help="Model name for --mode llm.",
    )
    parser.add_argument(
        "--min-llm-tokens",
        type=int,
        default=0,
        help="Route inputs strictly shorter than this token threshold via --short-log-policy (0 disables routing).",
    )
    parser.add_argument(
        "--short-log-policy",
        choices=("passthrough", "deterministic"),
        default="passthrough",
        help="Routing strategy for short inputs when --min-llm-tokens > 0.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("COMPACTOR_API_KEY", "ollama"),
        help="API key for --mode llm.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify extracted critical facts and append RECOVERED_FACTS if any are missing.",
    )
    parser.add_argument("--min-recall", type=float, default=0.95, help="Minimum recall before patching.")
    parser.add_argument("--bypass-chars", type=int, default=500, help="Bypass rules when output <= this length.")
    parser.add_argument("--max-lines", type=int, default=40, help="Maximum lines kept by rules mode.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.file is not None:
        raw_output = args.file.read_text(encoding="utf-8")
    else:
        raw_output = sys.stdin.read()

    if args.mode == "rules":
        backend = RulesBackend(bypass_chars=args.bypass_chars, max_lines=args.max_lines)
        result = backend.compact(cmd=args.cmd, exit_code=args.exit_code, raw_output=raw_output)
    else:
        llm = OpenAICompatBackend(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            min_llm_tokens=args.min_llm_tokens,
            short_log_policy=args.short_log_policy,
        )
        result = llm.compact(cmd=args.cmd, exit_code=args.exit_code, raw_output=raw_output)
        if result["error"]:
            print(f"[compactor] LLM error ({result['error']}); falling back to rules.", file=sys.stderr)
            result = RulesBackend(bypass_chars=args.bypass_chars, max_lines=args.max_lines).compact(
                cmd=args.cmd,
                exit_code=args.exit_code,
                raw_output=raw_output,
            )

    output_text = str(result["compacted"])
    if args.verify:
        expected = extract_critical_facts(raw_output, exit_code=args.exit_code)
        output_text, _ = verify_or_patch(output_text, expected, min_recall=args.min_recall)

    sys.stdout.write(output_text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
