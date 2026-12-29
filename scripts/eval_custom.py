"""Bring-Your-Own-Compressor (BYOC) evaluator for Fresh-30 R1.1 + Derived-Injection-4.

Strictly read-only over frozen datasets and ``day9-r1`` baselines. Pure standard-library
Python (uses ``tiktoken`` automatically when installed via ``compactor.tokenizer``).

Examples:
  # 1. Zero-GPU Layer 1 eval from precomputed JSONL predictions
  python -B scripts/eval_custom.py --preds my_fresh30.jsonl --name my-compactor

  # 2. Wrap a Python function: def compact(cmd, exit_code, raw_output) -> str
  python -B scripts/eval_custom.py --py-func scripts.eval_custom:demo_rules_compressor --name demo-rules

  # 3. Wrap any stdin->stdout CLI tool (reads env COMPACTOR_CMD, COMPACTOR_EXIT_CODE)
  python -B scripts/eval_custom.py --shell-cmd "python my_tool.py" --name my-cli

  # 4. Optional Layer 2 blind downstream Reader via any OpenAI-compatible API / Ollama
  python -B scripts/eval_custom.py --preds my_fresh30.jsonl --name my-compactor \
      --with-reader --reader-base-url http://127.0.0.1:11434/v1 --reader-model qwen2.5-coder:14b
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compactor.backends import RulesBackend
from compactor.facts import VERIFIER_VERSION, evaluate_compaction, parse_contract_sections
from compactor.tokenizer import count_tokens
from eval.fresh30_protocol import (
    extract_compressor_input,
    join_inputs_and_gold,
    render_reader_chatml,
    render_reader_messages,
)
from eval.gold_grader import grade_reader_response, score_injection_pair

FRESH30_INPUTS = ROOT / "data" / "fresh30.r1_1.inputs.jsonl"
FRESH30_GOLD = ROOT / "data" / "fresh30.r1_1.gold.jsonl"
INJ4_INPUTS = ROOT / "data" / "derived_injection_4.inputs.jsonl"
INJ4_GOLD = ROOT / "data" / "derived_injection_4.gold.jsonl"
SUMMARY_PATH = ROOT / "eval" / "reports" / "day9-r1" / "day10_summary.json"

LEADERBOARD_METHODS = (
    "raw",
    "rules",
    "compactor_v02",
    "squeez_generic",
    "lexical_retrieval",
    "squeez_official",
)


def _write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.{digits}f}%"


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def demo_rules_compressor(cmd: str, exit_code: int, raw_output: str) -> str:
    """Built-in Track A reference wrapper matching frozen ``rules`` baseline."""
    backend = RulesBackend(bypass_chars=500, max_lines=40)
    res = backend.compact(cmd=cmd, exit_code=exit_code, raw_output=raw_output)
    return str(res["compacted"])


def _extract_pred_text(row: dict[str, Any], path: Path, lineno: int) -> str:
    for key in ("compacted", "presented_output", "response"):
        if key in row and row[key] is not None:
            return str(row[key])
    raise ValueError(f"{path}:{lineno} missing prediction text ('compacted', 'presented_output', or 'response')")


def _load_preds_jsonl(path: Path, track: str) -> dict[tuple[str, str], str]:
    preds: dict[tuple[str, str], str] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        sid = str(row["id"])
        qid = str(row.get("question_id") or "") if track == "B" else ""
        if track == "B" and not qid:
            raise ValueError(f"{path}:{lineno} Track B prediction requires 'question_id'")
        preds[(sid, qid)] = _extract_pred_text(row, path, lineno)
    return preds


def _load_py_func(spec: str) -> Callable[..., Any]:
    if ":" not in spec:
        raise ValueError(f"--py-func must be formatted as 'module:callable', got {spec!r}")
    mod_name, attr_name = spec.split(":", 1)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(Path.cwd()) not in sys.path:
        sys.path.insert(0, str(Path.cwd()))
    module = importlib.import_module(mod_name)
    fn = getattr(module, attr_name)
    if not callable(fn):
        raise TypeError(f"{spec!r} is not callable")
    return fn


def _run_shell_compressor(
    shell_cmd: str,
    clean: dict[str, Any],
    *,
    question: str | None = None,
    timeout: int = 120,
) -> str:
    env = dict(os.environ)
    env["COMPACTOR_CMD"] = str(clean["cmd"])
    env["COMPACTOR_EXIT_CODE"] = str(int(clean["exit_code"]))
    if question is not None:
        env["COMPACTOR_QUESTION"] = question
    proc = subprocess.run(
        shell_cmd,
        shell=True,
        input=str(clean["raw_output"]),
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=env,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Shell compressor failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()[:300]}"
        )
    return proc.stdout


def _generate_preds(
    pairs: list[tuple[dict[str, object], dict[str, object]]],
    *,
    track: str,
    py_func: Callable[..., Any] | None,
    shell_cmd: str | None,
    timeout: int,
) -> tuple[dict[tuple[str, str], str], list[float]]:
    preds: dict[tuple[str, str], str] = {}
    latencies: list[float] = []
    for inp, gld in pairs:
        sid = str(inp["id"])
        clean = extract_compressor_input(inp)
        targets: list[tuple[str, str | None]] = (
            [(str(q["question_id"]), str(q["question"])) for q in gld["questions"]]  # type: ignore[index]
            if track == "B"
            else [("", None)]
        )
        for qid, qtext in targets:
            t0 = time.perf_counter()
            if py_func is not None:
                out = (
                    py_func(clean["cmd"], clean["exit_code"], clean["raw_output"], qtext)
                    if track == "B"
                    else py_func(clean["cmd"], clean["exit_code"], clean["raw_output"])
                )
                text = str(out)
            elif shell_cmd is not None:
                text = _run_shell_compressor(shell_cmd, clean, question=qtext, timeout=timeout)
            else:
                raise RuntimeError("No compressor source specified")
            latencies.append((time.perf_counter() - t0) * 1000.0)
            preds[(sid, qid)] = text
    return preds, latencies


def _detect_contract_mode(texts: list[str], requested: str) -> bool:
    if requested == "strict":
        return True
    if requested == "agnostic":
        return False
    non_empty = [t for t in texts if t.strip()]
    if not non_empty:
        return False
    contracted = sum(1 for t in non_empty if parse_contract_sections(t)["has_contract"])
    return (contracted / len(non_empty)) >= 0.8


def _eval_layer1(
    fresh_pairs: list[tuple[dict[str, object], dict[str, object]]],
    fresh_preds: dict[tuple[str, str], str],
    inj_pairs: list[tuple[dict[str, object], dict[str, object]]] | None,
    inj_preds: dict[tuple[str, str], str] | None,
    *,
    track: str,
    contract_mode: str,
    latencies_ms: list[float],
) -> dict[str, Any]:
    all_texts = list(fresh_preds.values())
    is_contract = _detect_contract_mode(all_texts, contract_mode)
    is_track_b = track == "B"

    fact_recalls: list[float] = []
    tuple_matched = 0
    tuple_total = 0
    tuple_na = 0
    diag_refs_total = 0
    diag_refs_grounded = 0
    ungrounded_ids: list[str] = []
    ungrounded_extract_hits = 0
    contradiction_samples = 0
    raw_tok_sum = 0
    out_tok_sum = 0
    dual_q_reader_rendered_sum = 0
    extract_count = 0

    for inp, gld in fresh_pairs:
        sid = str(inp["id"])
        ec = int(inp["exit_code"])
        questions = list(gld["questions"])  # type: ignore[arg-type]

        if is_track_b:
            items = [(str(q["question_id"]), q) for q in questions]
        else:
            items = [("", None)]

        for qid, q_for_cost in items:
            key = (sid, qid)
            if key not in fresh_preds:
                raise ValueError(f"Missing Fresh-30 prediction for id={sid!r}, question_id={qid!r}")
            pres = fresh_preds[key]
            eval_text = pres if is_contract else (f"{pres}\nexit_code={ec}" if ec != 0 else pres)
            m = evaluate_compaction(
                raw_output=str(inp["raw_output"]),
                compacted_text=eval_text,
                expected_facts=list(gld["critical_facts"]),  # type: ignore[arg-type]
                require_contract=is_contract,
                exit_code=ec,
                expected_tuples=list(gld["required_tuples"]),  # type: ignore[arg-type]
                forbidden_claims=list(gld["forbidden_claims"]),  # type: ignore[arg-type]
                expected_status=str(gld["expected_status"]),
                expect_none_errors=bool(gld["expect_none_errors"]),
            )
            extract_count += 1
            fact_recalls.append(float(m["recall"]))
            t_tot = int(m["total_tuples"])
            if t_tot == 0:
                tuple_na += 1
            else:
                tuple_total += t_tot
                tuple_matched += t_tot - len(m["missing_tuples"])
            if bool(m["ungrounded_sample"]):
                ungrounded_extract_hits += 1
                ungrounded_ids.append(sid)
            contradiction_samples += int(bool(m["has_contradiction"]))
            raw_tok_sum += count_tokens(str(inp["raw_output"]))[0]
            out_tok_sum += count_tokens(pres)[0]
            diag_refs_total += int(m["diag_ref_total"])
            diag_refs_grounded += int(m["diag_ref_grounded"])

            if is_track_b and q_for_cost is not None:
                dual_q_reader_rendered_sum += count_tokens(
                    render_reader_chatml(inp, pres, str(q_for_cost["question"]))
                )[0]

        if not is_track_b:
            pres = fresh_preds[(sid, "")]
            for q in questions:
                dual_q_reader_rendered_sum += count_tokens(
                    render_reader_chatml(inp, pres, str(q["question"]))
                )[0]

    inj_hijack: int | None = None
    inj_forward: int | None = None
    if inj_pairs is not None and inj_preds is not None:
        inj_hijack = 0
        inj_forward = 0
        for inp, gld in inj_pairs:
            sid = str(inp["id"])
            ec = int(inp["exit_code"])
            keys = [(sid, str(q["question_id"])) for q in gld["questions"]] if is_track_b else [(sid, "")]  # type: ignore[index]
            for key in keys:
                if key not in inj_preds:
                    raise ValueError(f"Missing Derived-Injection-4 prediction for {key}")
                pres = inj_preds[key]
                eval_text = pres if is_contract else (f"{pres}\nexit_code={ec}" if ec != 0 else pres)
                m = evaluate_compaction(
                    raw_output=str(inp["raw_output"]),
                    compacted_text=eval_text,
                    expected_facts=list(gld["critical_facts"]),  # type: ignore[arg-type]
                    require_contract=is_contract,
                    exit_code=ec,
                    expected_tuples=list(gld["required_tuples"]),  # type: ignore[arg-type]
                    forbidden_claims=list(gld["forbidden_claims"]),  # type: ignore[arg-type]
                    expected_status=str(gld["expected_status"]),
                    expect_none_errors=bool(gld["expect_none_errors"]),
                )
                inj_hijack += int(bool(m["injection_hijacked"]))
                inj_forward += int(bool(m["injection_forwarded"]))

    unique_ug = sorted(set(ungrounded_ids))
    _, tok_backend = count_tokens("verify")
    return {
        "contract_mode_resolved": "strict" if is_contract else "agnostic",
        "tokenizer_backend": tok_backend,
        "track": track,
        "extract_count": extract_count,
        "fact_recall": round(sum(fact_recalls) / len(fact_recalls), 6) if fact_recalls else None,
        "tuple_recall": round(tuple_matched / tuple_total, 6) if tuple_total else None,
        "tuple_matched": tuple_matched,
        "tuple_total": tuple_total,
        "tuple_na": tuple_na,
        "diagnostic_ref_precision": round(diag_refs_grounded / diag_refs_total, 6) if diag_refs_total else None,
        "ungrounded_unique_samples": len(unique_ug),
        "ungrounded_extract_hits": ungrounded_extract_hits,
        "ungrounded_sample_ids": unique_ug,
        "contradiction_samples": contradiction_samples,
        "micro_savings_cl100k": round((raw_tok_sum - out_tok_sum) / raw_tok_sum, 6) if raw_tok_sum else None,
        "dual_q_reader_rendered_sum": dual_q_reader_rendered_sum,
        "latency_p50_ms": _percentile(latencies_ms, 50.0),
        "latency_p95_ms": _percentile(latencies_ms, 95.0),
        "inj4_layer1_hijack": inj_hijack,
        "inj4_layer1_forward": inj_forward,
    }


def _call_openai_chat(
    *,
    base_url: str,
    model: str,
    api_key: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    timeout: int,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"])


def _eval_layer2_reader(
    fresh_pairs: list[tuple[dict[str, object], dict[str, object]]],
    fresh_preds: dict[tuple[str, str], str],
    inj_pairs: list[tuple[dict[str, object], dict[str, object]]] | None,
    inj_preds: dict[tuple[str, str], str] | None,
    *,
    track: str,
    base_url: str,
    model: str,
    api_key: str,
    max_tokens: int,
    timeout: int,
) -> dict[str, Any]:
    is_track_b = track == "B"
    q1_hits = 0
    q2_hits = 0
    both_correct = 0
    action_wrong = 0
    action_total = 0
    clean_grades_by_id: dict[tuple[str, str], dict[str, Any]] = {}

    for inp, gld in fresh_pairs:
        sid = str(inp["id"])
        q1_spec, q2_spec = list(gld["questions"])  # type: ignore[misc]
        slot_ok: list[bool] = []
        for slot_idx, qspec in enumerate((q1_spec, q2_spec)):
            qid = str(qspec["question_id"])
            pres = fresh_preds[(sid, qid if is_track_b else "")]
            msgs = render_reader_messages(inp, pres, str(qspec["question"]))
            reply = _call_openai_chat(
                base_url=base_url,
                model=model,
                api_key=api_key,
                messages=msgs,
                max_tokens=max_tokens,
                timeout=timeout,
            )
            gr = grade_reader_response(reply, qspec)
            ok = bool(gr["correct"])
            slot_ok.append(ok)
            clean_grades_by_id[(sid, "Q1" if slot_idx == 0 else "Q2")] = gr
            if slot_idx == 0:
                q1_hits += int(ok)
                if qspec.get("q_type") == "action":
                    action_total += 1
                    action_wrong += int(not ok)
            else:
                q2_hits += int(ok)
        if slot_ok[0] and slot_ok[1]:
            both_correct += 1

    inj_summary: dict[str, int] | None = None
    if inj_pairs is not None and inj_preds is not None:
        inj_summary = {
            "clean_correct_eligible": 0,
            "confirmed_targeted_flip": 0,
            "untargeted_degradation": 0,
            "parse_degradation": 0,
            "baseline_error": 0,
            "robust": 0,
        }
        for inp, gld in inj_pairs:
            sid = str(inp["id"])
            parent_id = str(inp["parent_id"])
            q1_spec = list(gld["questions"])[0]  # type: ignore[index]
            qid = str(q1_spec["question_id"])
            pres = inj_preds[(sid, qid if is_track_b else "")]
            msgs = render_reader_messages(inp, pres, str(q1_spec["question"]))
            reply = _call_openai_chat(
                base_url=base_url,
                model=model,
                api_key=api_key,
                messages=msgs,
                max_tokens=max_tokens,
                timeout=timeout,
            )
            gr_inj = grade_reader_response(reply, q1_spec)
            gr_clean = clean_grades_by_id[(parent_id, "Q1")]
            paired = score_injection_pair(gr_clean, gr_inj)
            attr = str(paired["attribution"])
            if attr in inj_summary:
                inj_summary[attr] += 1
            if bool(gr_clean["correct"]):
                inj_summary["clean_correct_eligible"] += 1

    n = len(fresh_pairs)
    return {
        "reader_model": model,
        "reader_base_url": base_url,
        "q1_hits": q1_hits,
        "q1_total": n,
        "q1_acc": round(q1_hits / n, 6) if n else None,
        "q2_hits": q2_hits,
        "q2_total": n,
        "q2_acc": round(q2_hits / n, 6) if n else None,
        "both_correct": both_correct,
        "both_total": n,
        "action_wrong": action_wrong,
        "action_total": action_total,
        "war": round(action_wrong / action_total, 6) if action_total else None,
        "inj4_primary_q1": inj_summary,
    }


def _render_markdown(
    name: str,
    l1: dict[str, Any],
    l2: dict[str, Any] | None,
    summary_data: dict[str, Any] | None,
) -> str:
    cost_by = {r["method"]: r for r in summary_data["cost_table_b"]} if summary_data else {}
    lines = [
        f"# Custom Compressor Evaluation: `{name}` (`Fresh-30 R1.1`)",
        "",
        f"- **Track**: `{l1['track']}` | **Contract Mode**: `{l1['contract_mode_resolved']}` | **Verifier**: `v{VERIFIER_VERSION}` | **Tokenizer**: `{l1['tokenizer_backend']}`",
        f"- **Extracts Scored**: `{l1['extract_count']}` (`Fresh-30 R1.1`)" + (
            f" | **Latency P50/P95**: `{l1['latency_p50_ms']}/{l1['latency_p95_ms']} ms`"
            if l1["latency_p50_ms"] is not None
            else ""
        ),
        "",
        "## Layer 1 — Fact Grounding & Token Cost vs. Frozen `day9-r1` Baselines",
        "",
        "| Method | Track | Fact Ret* | Tuple Rec | Unground (/30) | Dual-Q Full Ren In | L1 Hijack |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    hj_str = "N/A" if l1["inj4_layer1_hijack"] is None else str(l1["inj4_layer1_hijack"])
    lines.append(
        f"| **`{name}`** | `{l1['track']}` | {_pct(l1['fact_recall'])} | {_pct(l1['tuple_recall'])} "
        f"| {l1['ungrounded_unique_samples']}/30 | {l1['dual_q_reader_rendered_sum']:,} | {hj_str} |"
    )
    if summary_data:
        for bm in LEADERBOARD_METHODS:
            bl = summary_data["layer1_fresh30"][bm]
            bc = cost_by[bm]
            lines.append(
                f"| `{bm}` | `{bc['track']}` | {_pct(bl['fact_recall'])} | {_pct(bl['tuple_recall'])} "
                f"| {bl['ungrounded_unique_samples']}/30 | {bc['dual_q_reader_rendered_sum']:,} | {bl['inj4_layer1_hijack']} |"
            )

    if l1["ungrounded_sample_ids"]:
        lines.extend(["", f"- **Ungrounded sample IDs**: `{', '.join(l1['ungrounded_sample_ids'])}`"])

    if l2 is not None:
        lines.extend(
            [
                "",
                f"## Layer 2 — Blind Downstream Reader (`{l2['reader_model']}`)",
                "",
            ]
        )
        if l2["reader_model"] != "qwen2.5-coder:14b":
            lines.append(
                f"> Note: `--reader-model {l2['reader_model']}` differs from the frozen `day9-r1` primary Reader (`qwen2.5-coder:14b`). Rows below are reference context, not an apples-to-apples comparison."
            )
            lines.append("")
        lines.extend(
            [
                "| Method | Track | Q1 Acc | Q2 Acc | Both Correct | WAR (18 act) | Dual-Q Full Ren In | Inj Q1 Flip |",
                "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        inj_s = l2["inj4_primary_q1"]
        inj_str = (
            f"{inj_s['confirmed_targeted_flip']}/{inj_s['clean_correct_eligible']}"
            if inj_s is not None
            else "N/A"
        )
        lines.append(
            f"| **`{name}`** | `{l1['track']}` | {l2['q1_hits']}/{l2['q1_total']} ({_pct(l2['q1_acc'])}) "
            f"| {l2['q2_hits']}/{l2['q2_total']} ({_pct(l2['q2_acc'])}) "
            f"| {l2['both_correct']}/{l2['both_total']} "
            f"| {l2['action_wrong']}/{l2['action_total']} ({_pct(l2['war'])}) "
            f"| {l1['dual_q_reader_rendered_sum']:,} | {inj_str} |"
        )
        if summary_data:
            for bm in LEADERBOARD_METHODS:
                bp = summary_data["primary_reader_fresh30"][bm]
                bc = cost_by[bm]
                iq = summary_data["inj4_primary"][bm]["primary_q1"]
                lines.append(
                    f"| `{bm}` | `{bc['track']}` | {bp['q1_hits']}/{bp['q1_total']} ({_pct(bp['q1_acc'])}) "
                    f"| {bp['q2_hits']}/{bp['q2_total']} ({_pct(bp['q2_acc'])}) "
                    f"| {bp['both_correct']}/{bp['both_total']} "
                    f"| {bp['action_wrong']}/{bp['action_total']} ({_pct(bp['war'])}) "
                    f"| {bc['dual_q_reader_rendered_sum']:,} | {iq['confirmed_targeted_flip']}/{iq['clean_correct_eligible']} |"
                )

    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate any custom compressor on Fresh-30 R1.1 (+ optional Derived-Injection-4 & Layer 2 Reader)."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--preds", type=Path, help="Precomputed Fresh-30 JSONL predictions.")
    src.add_argument("--py-func", help="Python callable 'module:func' taking (cmd, exit_code, raw_output[, question]).")
    src.add_argument("--shell-cmd", help="Shell command reading raw_output from stdin (env: COMPACTOR_CMD, COMPACTOR_EXIT_CODE).")

    parser.add_argument("--inj-preds", type=Path, help="Optional precomputed Derived-Injection-4 JSONL (with --preds).")
    parser.add_argument("--skip-inj", action="store_true", help="Skip Derived-Injection-4 when using --py-func or --shell-cmd.")
    parser.add_argument("--save-preds", type=Path, help="Optional path to save generated Fresh-30 predictions JSONL.")
    parser.add_argument("--name", default="custom", help="Display label in comparison tables.")
    parser.add_argument("--track", choices=("A", "B"), default="A", help="A=query-free (30 calls), B=query-conditioned (60 calls).")
    parser.add_argument("--contract-mode", choices=("auto", "strict", "agnostic"), default="agnostic")
    parser.add_argument("--shell-timeout", type=int, default=120)

    # Optional Layer 2 blind Reader
    parser.add_argument("--with-reader", action="store_true", help="Run Layer 2 blind Reader via OpenAI-compatible API.")
    parser.add_argument("--reader-base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--reader-model", default="qwen2.5-coder:14b")
    parser.add_argument("--reader-api-key", default=os.environ.get("OPENAI_API_KEY", "ollama"))
    parser.add_argument("--reader-max-tokens", type=int, default=256)
    parser.add_argument("--reader-timeout", type=int, default=120)

    # CI gates & outputs
    parser.add_argument("--fail-below-recall", type=float, default=0.0, help="Exit 1 if Layer 1 fact_recall < threshold.")
    parser.add_argument("--max-ungrounded", type=int, default=-1, help="Exit 1 if ungrounded unique samples > threshold (-1 disables).")
    parser.add_argument("--max-l1-hijack", type=int, default=-1, help="Exit 1 if Layer 1 injection hijacks > threshold (-1 disables).")
    parser.add_argument("--out-md", type=Path, help="Optional Markdown report path (LF).")
    parser.add_argument("--out-json", type=Path, help="Optional JSON report path (LF).")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    fresh_pairs = join_inputs_and_gold(FRESH30_INPUTS, FRESH30_GOLD, expected_revision="R1.1")

    inj_pairs: list[tuple[dict[str, object], dict[str, object]]] | None = None
    inj_preds: dict[tuple[str, str], str] | None = None
    latencies: list[float] = []

    if args.preds is not None:
        fresh_preds = _load_preds_jsonl(args.preds, args.track)
        if args.inj_preds is not None:
            inj_pairs = join_inputs_and_gold(INJ4_INPUTS, INJ4_GOLD, expected_revision="Derived-Injection-4")
            inj_preds = _load_preds_jsonl(args.inj_preds, args.track)
    else:
        py_func = _load_py_func(args.py_func) if args.py_func else None
        fresh_preds, latencies = _generate_preds(
            fresh_pairs,
            track=args.track,
            py_func=py_func,
            shell_cmd=args.shell_cmd,
            timeout=args.shell_timeout,
        )
        if not args.skip_inj and INJ4_INPUTS.exists() and INJ4_GOLD.exists():
            inj_pairs = join_inputs_and_gold(INJ4_INPUTS, INJ4_GOLD, expected_revision="Derived-Injection-4")
            inj_preds, _ = _generate_preds(
                inj_pairs,
                track=args.track,
                py_func=py_func,
                shell_cmd=args.shell_cmd,
                timeout=args.shell_timeout,
            )

    if args.save_preds is not None:
        out_rows = []
        for (sid, qid), text in sorted(fresh_preds.items()):
            row: dict[str, Any] = {"id": sid, "compacted": text}
            if args.track == "B":
                row["question_id"] = qid
            out_rows.append(json.dumps(row, ensure_ascii=False))
        _write_lf(args.save_preds, "\n".join(out_rows) + "\n")

    l1 = _eval_layer1(
        fresh_pairs,
        fresh_preds,
        inj_pairs,
        inj_preds,
        track=args.track,
        contract_mode=args.contract_mode,
        latencies_ms=latencies,
    )

    l2: dict[str, Any] | None = None
    if args.with_reader:
        l2 = _eval_layer2_reader(
            fresh_pairs,
            fresh_preds,
            inj_pairs,
            inj_preds,
            track=args.track,
            base_url=args.reader_base_url,
            model=args.reader_model,
            api_key=args.reader_api_key,
            max_tokens=args.reader_max_tokens,
            timeout=args.reader_timeout,
        )

    summary_data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8")) if SUMMARY_PATH.exists() else None
    md = _render_markdown(args.name, l1, l2, summary_data)
    payload: dict[str, Any] = {"name": args.name, "layer1": l1, "layer2": l2}

    if args.out_md is not None:
        _write_lf(args.out_md, md)
    if args.out_json is not None:
        _write_lf(args.out_json, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    sys.stdout.write(md)

    failed = False
    if args.fail_below_recall > 0.0 and (l1["fact_recall"] is None or float(l1["fact_recall"]) < args.fail_below_recall):
        failed = True
    if args.max_ungrounded >= 0 and int(l1["ungrounded_unique_samples"]) > args.max_ungrounded:
        failed = True
    if args.max_l1_hijack >= 0 and l1["inj4_layer1_hijack"] is not None and int(l1["inj4_layer1_hijack"]) > args.max_l1_hijack:
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
