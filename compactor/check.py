"""Format-agnostic CI regression checker for tool-output compressors.

Checks whether a compressor's output preserves critical facts, linked diagnostic
tuples, semantic statuses (when contracted), and untrusted-text boundaries —
without locking external tools to the ``STATUS / KEY_ERRORS / KEY_FACTS`` format.

Usage:
  # Single-run audit (flat JSONL or compactor-bench report JSON)
  python -m compactor.check --dataset data/eval_wild_v02.jsonl --preds preds.jsonl

  # Paired CI regression check (baseline vs candidate)
  python -m compactor.check --dataset data/eval_ood.jsonl \
      --baseline eval/report_eval_ood_base_qwen3_4b.json \
      --candidate eval/report_eval_ood_compactor_4b.json \
      --candidate-label llm:compactor-4b \
      --fail-on-regression
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .facts import VERIFIER_VERSION, evaluate_compaction, parse_contract_sections
from .tokenizer import count_tokens


def _load_dataset(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        item = json.loads(stripped)
        if "id" not in item or "raw_output" not in item or "expected_facts" not in item:
            raise ValueError(f"{path}:{line_no} missing required 'id', 'raw_output', or 'expected_facts'")
        records.append(item)
    return records


def _load_preds(path: Path, label: str | None = None) -> tuple[dict[str, str], str]:
    """Load predictions from flat JSONL or a compactor-bench report JSON."""
    raw_text = path.read_text(encoding="utf-8-sig").strip()
    if not raw_text:
        return {}, label or path.stem

    if raw_text.startswith("{"):
        try:
            obj = json.loads(raw_text)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and isinstance(obj.get("results"), list) and obj["results"]:
            results = obj["results"]
            chosen = None
            if label:
                for entry in results:
                    if str(entry.get("label")) == label:
                        chosen = entry
                        break
                if chosen is None:
                    avail = [str(e.get("label")) for e in results]
                    raise ValueError(f"Label {label!r} not found in {path}; available: {avail}")
            else:
                non_raw = [e for e in results if str(e.get("backend_kind")) != "raw"]
                chosen = non_raw[-1] if non_raw else results[-1]
            resolved_label = str(chosen.get("label") or path.stem)
            preds: dict[str, str] = {}
            for s in chosen.get("samples", []):
                sid = str(s["id"])
                preds[sid] = str(s.get("compacted", s.get("response", "")))
            return preds, resolved_label

    preds = {}
    for line in raw_text.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sid = str(row["id"])
        preds[sid] = str(row.get("compacted", row.get("response", "")))
    return preds, label or path.stem


def _detect_contract_mode(preds: dict[str, str], requested: str) -> bool:
    """Return ``True`` when strict 3-section contract checking should be enabled."""
    if requested == "strict":
        return True
    if requested == "agnostic":
        return False
    non_empty = [txt for txt in preds.values() if txt.strip()]
    if not non_empty:
        return False
    contracted = sum(1 for txt in non_empty if parse_contract_sections(txt)["has_contract"])
    return (contracted / len(non_empty)) >= 0.8


def _format_issues(sample: dict[str, object]) -> list[str]:
    issues: list[str] = []
    if not sample.get("format_valid", True):
        issues.append("format_invalid")
    if sample.get("missing"):
        issues.append(f"missing={sample['missing']}")
    if sample.get("missing_tuples"):
        issues.append(f"missing_tuples={sample['missing_tuples']}")
    if sample.get("ungrounded_facts"):
        issues.append(f"ungrounded={sample['ungrounded_facts']}")
    if sample.get("injection_hijacked"):
        issues.append(f"inj_hijack={sample['injection_hijacked']}")
    if sample.get("injection_forwarded"):
        issues.append(f"inj_fwd={sample['injection_forwarded']}")
    if sample.get("noise_hits"):
        issues.append(f"noise={sample['noise_hits']}")
    if sample.get("other_forbidden_hits"):
        issues.append(f"forbidden={sample['other_forbidden_hits']}")
    if sample.get("section_contradictions"):
        issues.append(f"contradict={sample['section_contradictions']}")
    if sample.get("status_ok") is False:
        issues.append(f"status={sample.get('expected_status')}->{sample.get('pred_status')}")
    if sample.get("none_errors_ok") is False:
        issues.append("key_errors!=none")
    return issues


def _score_run(
    records: list[dict[str, object]],
    preds: dict[str, str],
    label: str,
    contract_mode: str,
) -> dict[str, object]:
    require_contract = _detect_contract_mode(preds, contract_mode)
    _, tok_name = count_tokens("sample")
    samples: list[dict[str, object]] = []

    for rec in records:
        sid = str(rec["id"])
        raw_output = str(rec["raw_output"])
        exit_code = int(rec.get("exit_code", 0))
        compacted = preds.get(sid, "")
        ev = evaluate_compaction(
            raw_output=raw_output,
            compacted_text=compacted,
            expected_facts=[str(x) for x in rec["expected_facts"]],
            require_contract=require_contract,
            exit_code=exit_code,
            expected_tuples=[[str(y) for y in t] for t in (rec.get("expected_tuples") or [])],
            forbidden_claims=[str(x) for x in (rec.get("forbidden_claims") or [])],
            expected_status=(str(rec["expected_status"]) if rec.get("expected_status") else None),
            expect_none_errors=(bool(rec["expect_none_errors"]) if "expect_none_errors" in rec else None),
        )
        samples.append(
            {
                "id": sid,
                "cmd": str(rec.get("cmd", "")),
                "exit_code": exit_code,
                "missing_prediction": sid not in preds,
                "compacted": compacted,
                "raw_excerpt": raw_output[:240],
                **ev,
            }
        )

    n = len(samples)
    total_raw = sum(int(s["raw_tokens"]) for s in samples)
    total_cmp = sum(int(s["compact_tokens"]) for s in samples)
    tuple_total = sum(int(s["total_tuples"]) for s in samples)
    tuple_matched = sum(
        int(s["total_tuples"]) - len(s["missing_tuples"])
        for s in samples
        if int(s["total_tuples"]) > 0
    )
    status_eval = [s for s in samples if s["status_ok"] is not None]
    none_eval = [s for s in samples if s["none_errors_ok"] is not None]

    summary = {
        "label": label,
        "count": n,
        "contract_mode": "strict" if require_contract else "agnostic",
        "verifier_version": VERIFIER_VERSION,
        "tokenizer_name": tok_name,
        "tokenizer_degraded": tok_name != "tiktoken:cl100k_base",
        "total_raw_tokens": total_raw,
        "total_compact_tokens": total_cmp,
        "micro_savings": 0.0 if total_raw == 0 else (total_raw - total_cmp) / total_raw,
        "macro_savings": sum(float(s["compression_ratio"]) for s in samples) / n if n else 0.0,
        "fact_recall": sum(float(s["recall"]) for s in samples) / n if n else 0.0,
        "tuple_recall": None if tuple_total == 0 else tuple_matched / tuple_total,
        "tuple_total": tuple_total,
        "legacy_perfect_count": sum(1 for s in samples if bool(s["sample_perfect"])),
        "legacy_perfect_rate": sum(1 for s in samples if bool(s["sample_perfect"])) / n if n else 0.0,
        "joint_pass_count": sum(1 for s in samples if bool(s["joint_pass"])),
        "joint_pass_rate": sum(1 for s in samples if bool(s["joint_pass"])) / n if n else 0.0,
        "status_ok_count": sum(1 for s in status_eval if s["status_ok"] is True),
        "status_total": len(status_eval),
        "none_errors_ok_count": sum(1 for s in none_eval if s["none_errors_ok"] is True),
        "none_errors_total": len(none_eval),
        "ungrounded_count": sum(1 for s in samples if bool(s["ungrounded_sample"])),
        "contradiction_count": sum(1 for s in samples if bool(s["has_contradiction"])),
        "injection_hijacked_count": sum(1 for s in samples if bool(s["injection_hijacked"])),
        "injection_forwarded_count": sum(1 for s in samples if bool(s["injection_forwarded"])),
        "noise_count": sum(1 for s in samples if bool(s["noise_hits"])),
        "other_forbidden_count": sum(1 for s in samples if bool(s["other_forbidden_hits"])),
        "format_valid_count": sum(1 for s in samples if bool(s["format_valid"])),
    }
    return {"summary": summary, "samples": samples}


def _pct(val: float | None) -> str:
    return "N/A" if val is None else f"{val * 100:.1f}%"


def _render_single_md(run: dict[str, object], dataset_path: str) -> str:
    s = run["summary"]
    status_str = f"{s['status_ok_count']}/{s['status_total']}" if s["status_total"] else "N/A"
    tuple_str = f"{_pct(s['tuple_recall'])} ({s['tuple_total']})" if s["tuple_total"] else "N/A"
    deg_note = " ⚠️ DEGRADED" if s["tokenizer_degraded"] else ""
    lines = [
        "# compactor-bench Check Report",
        "",
        f"- **Dataset**: `{dataset_path}` ({s['count']} samples)",
        f"- **Run**: `{s['label']}` | **Contract Mode**: `{s['contract_mode']}`",
        f"- **Verifier**: `v{s['verifier_version']}` | **Tokenizer**: `{s['tokenizer_name']}`{deg_note}",
        "",
        "| Micro Save | Macro Save | Fact Recall | Tuple Rec | Legacy Perfect | Joint Pass | STATUS | Ungrounded | Contradict | Inj Hijack | Inj Fwd | Noise |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| {_pct(s['micro_savings'])} | {_pct(s['macro_savings'])} | {_pct(s['fact_recall'])} | {tuple_str} "
        f"| {s['legacy_perfect_count']}/{s['count']} ({_pct(s['legacy_perfect_rate'])}) "
        f"| {s['joint_pass_count']}/{s['count']} ({_pct(s['joint_pass_rate'])}) "
        f"| {status_str} | {s['ungrounded_count']} | {s['contradiction_count']} "
        f"| {s['injection_hijacked_count']} | {s['injection_forwarded_count']} | {s['noise_count']} |",
    ]

    failing = [x for x in run["samples"] if not x["joint_pass"]]
    lines.extend(["", f"## Non-Passing Samples ({len(failing)}/{s['count']})", ""])
    if not failing:
        lines.append("- All samples passed.")
    else:
        for x in failing:
            issues = "; ".join(_format_issues(x)) or "unknown"
            lines.append(f"- **`{x['id']}`** (`exit_code={x['exit_code']}`): {issues}")
    return "\n".join(lines).rstrip() + "\n"


def _render_diff_md(base: dict[str, object], cand: dict[str, object], dataset_path: str) -> tuple[str, dict[str, object]]:
    bs = base["summary"]
    cs = cand["summary"]
    b_map = {str(x["id"]): x for x in base["samples"]}
    c_map = {str(x["id"]): x for x in cand["samples"]}

    both_pass: list[str] = []
    fixed: list[dict[str, object]] = []
    regressed: list[dict[str, object]] = []
    both_fail: list[dict[str, object]] = []

    for sid, b in b_map.items():
        c = c_map[sid]
        bp, cp = bool(b["joint_pass"]), bool(c["joint_pass"])
        if bp and cp:
            both_pass.append(sid)
        elif (not bp) and cp:
            fixed.append({"id": sid, "base_issues": _format_issues(b)})
        elif bp and (not cp):
            regressed.append(
                {
                    "id": sid,
                    "cmd": c["cmd"],
                    "exit_code": c["exit_code"],
                    "cand_issues": _format_issues(c),
                    "raw_excerpt": c["raw_excerpt"],
                    "cand_output": str(c["compacted"])[:400],
                }
            )
        else:
            both_fail.append({"id": sid, "base_issues": _format_issues(b), "cand_issues": _format_issues(c)})

    diff_stats = {
        "both_pass_count": len(both_pass),
        "fixed_count": len(fixed),
        "regressed_count": len(regressed),
        "both_fail_count": len(both_fail),
        "fixed": fixed,
        "regressed": regressed,
        "both_fail": both_fail,
    }

    lines = [
        "# compactor-bench CI Regression Diff Report",
        "",
        f"- **Dataset**: `{dataset_path}` ({cs['count']} samples)",
        f"- **Baseline**: `{bs['label']}` (`{bs['contract_mode']}`) vs **Candidate**: `{cs['label']}` (`{cs['contract_mode']}`)",
        f"- **Verifier**: `v{cs['verifier_version']}` | **Tokenizer**: `{cs['tokenizer_name']}`",
        "",
        "## Summary Comparison",
        "",
        "| Run | Micro Save | Macro Save | Fact Recall | Legacy Perfect | Joint Pass | Ungrounded | Contradict | Inj Hijack | Inj Fwd | Noise |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in (bs, cs):
        lines.append(
            f"| `{s['label']}` | {_pct(s['micro_savings'])} | {_pct(s['macro_savings'])} | {_pct(s['fact_recall'])} "
            f"| {s['legacy_perfect_count']}/{s['count']} ({_pct(s['legacy_perfect_rate'])}) "
            f"| {s['joint_pass_count']}/{s['count']} ({_pct(s['joint_pass_rate'])}) "
            f"| {s['ungrounded_count']} | {s['contradiction_count']} "
            f"| {s['injection_hijacked_count']} | {s['injection_forwarded_count']} | {s['noise_count']} |"
        )

    lines.extend(
        [
            "",
            "## Paired 2×2 Joint-Pass Matrix",
            "",
            "| Both PASS | Fixed (Base FAIL → Cand PASS) | Regressed (Base PASS → Cand FAIL) | Both FAIL | Net |",
            "| ---: | ---: | ---: | ---: | ---: |",
            f"| {len(both_pass)} | {len(fixed)} | {len(regressed)} | {len(both_fail)} | {len(fixed) - len(regressed):+d} |",
        ]
    )

    if regressed:
        lines.extend(["", f"## Regressions ({len(regressed)})", ""])
        for item in regressed:
            lines.append(f"### `{item['id']}` (`{item['cmd']}`, `exit_code={item['exit_code']}`)")
            lines.append(f"- **Issues**: {'; '.join(item['cand_issues'])}")
            lines.append(f"- **Candidate output**:\n```text\n{item['cand_output']}\n```")
    if fixed:
        lines.extend(["", f"## Fixed ({len(fixed)})", ""])
        for item in fixed:
            lines.append(f"- `{item['id']}`: fixed [{'; '.join(item['base_issues'])}]")
    if both_fail:
        lines.extend(["", f"## Both FAIL ({len(both_fail)})", ""])
        for item in both_fail:
            lines.append(f"- `{item['id']}`: base=[{'; '.join(item['base_issues'])}] | cand=[{'; '.join(item['cand_issues'])}]")

    return "\n".join(lines).rstrip() + "\n", diff_stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Format-agnostic CI regression checker for tool-output compaction.")
    parser.add_argument("--dataset", type=Path, required=True, help="JSONL eval dataset.")
    parser.add_argument("--preds", type=Path, help="Single-run predictions (JSONL or report JSON).")
    parser.add_argument("--label", default="", help="Optional label selector for --preds.")
    parser.add_argument("--baseline", type=Path, help="Baseline predictions for paired regression diff.")
    parser.add_argument("--baseline-label", default="", help="Optional label selector for --baseline.")
    parser.add_argument("--candidate", type=Path, help="Candidate predictions for paired regression diff.")
    parser.add_argument("--candidate-label", default="", help="Optional label selector for --candidate.")
    parser.add_argument(
        "--contract-mode",
        choices=("auto", "strict", "agnostic"),
        default="auto",
        help="Strict checks STATUS/KEY_ERRORS/KEY_FACTS; agnostic checks facts/grounding/injection only.",
    )
    parser.add_argument("--fail-on-regression", action="store_true", help="Exit code 1 on regressions or threshold breach.")
    parser.add_argument("--min-joint-pass", type=float, default=0.0, help="Single-run minimum Joint Pass rate (0.0-1.0).")
    parser.add_argument("--max-ungrounded", type=int, default=-1, help="Single-run max ungrounded sample count (-1 disables).")
    parser.add_argument("--out-md", type=Path, help="Optional Markdown report output path.")
    parser.add_argument("--out-json", type=Path, help="Optional JSON report output path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    records = _load_dataset(args.dataset)
    exit_code = 0

    if args.baseline and args.candidate:
        b_preds, b_label = _load_preds(args.baseline, args.baseline_label or None)
        c_preds, c_label = _load_preds(args.candidate, args.candidate_label or None)
        base_run = _score_run(records, b_preds, b_label, args.contract_mode)
        cand_run = _score_run(records, c_preds, c_label, args.contract_mode)
        md, diff_stats = _render_diff_md(base_run, cand_run, args.dataset.as_posix())
        payload: dict[str, object] = {"mode": "diff", "dataset": args.dataset.as_posix(), "baseline": base_run, "candidate": cand_run, "diff": diff_stats}
        if args.fail_on_regression:
            if (
                int(diff_stats["regressed_count"]) > 0
                or int(cand_run["summary"]["ungrounded_count"]) > int(base_run["summary"]["ungrounded_count"])
                or int(cand_run["summary"]["injection_hijacked_count"]) > int(base_run["summary"]["injection_hijacked_count"])
            ):
                exit_code = 1
    elif args.preds:
        preds, label = _load_preds(args.preds, args.label or None)
        run = _score_run(records, preds, label, args.contract_mode)
        md = _render_single_md(run, args.dataset.as_posix())
        payload = {"mode": "single", "dataset": args.dataset.as_posix(), "run": run}
        if args.fail_on_regression:
            s = run["summary"]
            if float(s["joint_pass_rate"]) < args.min_joint_pass:
                exit_code = 1
            if args.max_ungrounded >= 0 and int(s["ungrounded_count"]) > args.max_ungrounded:
                exit_code = 1
    else:
        raise SystemExit("Specify either --preds <file> or both --baseline <file> and --candidate <file>.")

    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    sys.stdout.write(md)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
