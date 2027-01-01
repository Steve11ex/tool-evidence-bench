"""Deterministic CPU-only evaluator for the Post-Hoc Community Tools Addendum (`day15-community`).

Reads frozen predictions from ``eval/predictions/day15-community/`` (360 records:
120 compressor + 240 primary Reader ``qwen2.5-coder:14b``) plus frozen ``raw``
primary Reader grades from ``eval/predictions/day9-r1/`` for exact paired CIWAR
and Q1 regression comparisons.

Outputs canonical LF reports to ``eval/reports/day15-community/``.
Strictly read-only over all frozen research files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compactor.facts import VERIFIER_VERSION, evaluate_compaction
from compactor.tokenizer import count_tokens
from eval.adapters.integrity import (
    PINNED_DAY4_MANIFEST_SHA256,
    PINNED_GOLD_MANIFEST_SHA256,
    PINNED_R1_1_INPUTS_SHA256,
    PINNED_R1_1_MANIFEST_SHA256,
    sha256_file,
)
from eval.fresh30_protocol import join_inputs_and_gold
from eval.gold_grader import grade_reader_response, score_injection_pair

RUN_ID = "day15-community"
METHODS = ("rtk_pipe", "headroom", "llmlingua2")
DAY9_SUMMARY_PATH = ROOT / "eval" / "reports" / "day9-r1" / "day10_summary.json"
DAY9_RAW_READER_DIR = ROOT / "eval" / "predictions" / "day9-r1"
PRED_ROOT = ROOT / "eval" / "predictions" / RUN_ID
DEFAULT_OUT = ROOT / "eval" / "reports" / RUN_ID

SPLIT_SPECS = (
    ("fresh30", ROOT / "data" / "fresh30.r1_1.inputs.jsonl", ROOT / "data" / "fresh30.r1_1.gold.jsonl", "R1.1"),
    ("cf6", ROOT / "data" / "derived_cf_6.inputs.jsonl", ROOT / "data" / "derived_cf_6.gold.jsonl", "Derived-CF-6"),
    ("inj4", ROOT / "data" / "derived_injection_4.inputs.jsonl", ROOT / "data" / "derived_injection_4.gold.jsonl", "Derived-Injection-4"),
)

REF_BASELINES = ("raw", "rules", "compactor_v02", "squeez_generic", "lexical_retrieval", "squeez_official")

RELEASE_V01_MODELFILE_FROM = "FROM ./compactor-4b-q4_k_m.gguf"
EXPECTED_V01_MODELFILE_TAIL_SHA256 = "ffab9af426a9531cad181738f39662d9b236d068200daaffe5b2f317bf824dc2"


def _write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _pct(v: float | None, digits: int = 1) -> str:
    return "N/A" if v is None else f"{v * 100:.{digits}f}%"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _verify_frozen(verify_mode: str) -> None:
    _, tok_backend = count_tokens("verify")
    if tok_backend != "tiktoken:cl100k_base":
        raise RuntimeError(f"Expected tiktoken:cl100k_base, got {tok_backend!r}")
    if sha256_file(ROOT / "eval/fresh30_manifest.json") != PINNED_DAY4_MANIFEST_SHA256:
        raise RuntimeError("Day 4 manifest hash mismatch")
    if sha256_file(ROOT / "eval/fresh30_manifest_r1_1.json") != PINNED_R1_1_MANIFEST_SHA256:
        raise RuntimeError("R1.1 manifest hash mismatch")
    if sha256_file(ROOT / "eval/gold_manifest.json") != PINNED_GOLD_MANIFEST_SHA256:
        raise RuntimeError("Gold manifest hash mismatch")
    if sha256_file(ROOT / "data/fresh30.r1_1.inputs.jsonl") != PINNED_R1_1_INPUTS_SHA256:
        raise RuntimeError("R1.1 inputs hash mismatch")

    day4 = json.loads((ROOT / "eval/fresh30_manifest.json").read_text(encoding="utf-8"))
    for rel_path, meta in day4["frozen_artifacts"]["files"].items():
        p = ROOT / rel_path
        if verify_mode == "release" and rel_path == "outputs/compactor-4b-gguf/Modelfile":
            if sha256_file(p) != meta["sha256"]:
                raw_lines = p.read_bytes().replace(b"\r\n", b"\n").split(b"\n", 1)
                if raw_lines[0].decode("utf-8") != RELEASE_V01_MODELFILE_FROM:
                    raise RuntimeError(f"Unexpected FROM line in {rel_path}")
                if hashlib.sha256(raw_lines[1]).hexdigest() != EXPECTED_V01_MODELFILE_TAIL_SHA256:
                    raise RuntimeError(f"Unexpected tail hash in {rel_path}")
            continue
        if sha256_file(p) != meta["sha256"]:
            raise RuntimeError(f"Frozen artifact mismatch: {rel_path}")


def _paired_vs_raw(raw_map: dict[str, bool], cand_map: dict[str, bool]) -> dict[str, Any]:
    ref_ok_total = 0
    ref_ok_cand_wrong = 0
    net_gain = 0
    for qid, r_ok in raw_map.items():
        c_ok = cand_map[qid]
        if r_ok:
            ref_ok_total += 1
            if not c_ok:
                ref_ok_cand_wrong += 1
                net_gain -= 1
        elif c_ok:
            net_gain += 1
    return {
        "ref_ok_total": ref_ok_total,
        "ref_ok_cand_wrong": ref_ok_cand_wrong,
        "rate": round(ref_ok_cand_wrong / ref_ok_total, 6) if ref_ok_total else None,
        "net_gain": net_gain,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-mode", choices=("dev", "release"), default="dev")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    _verify_frozen(args.verify_mode)
    out_dir = args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir)

    splits = {s: join_inputs_and_gold(ip, gp, expected_revision=rev) for s, ip, gp, rev in SPLIT_SPECS}
    manifest = json.loads((PRED_ROOT / "run_manifest.json").read_text(encoding="utf-8"))
    day9_summary = json.loads(DAY9_SUMMARY_PATH.read_text(encoding="utf-8"))

    # Load frozen `raw` primary Reader grades on Fresh-30 for exact paired CIWAR & Q1 regression rate.
    raw_fresh_rows = {
        (str(r["sample_id"]), str(r["question_id"])): r
        for r in _load_jsonl(DAY9_RAW_READER_DIR / "fresh30" / "readers" / "qwen25-coder-14b" / "raw.jsonl")
    }
    raw_q1_map: dict[str, bool] = {}
    raw_act_map: dict[str, bool] = {}
    for inp, gld in splits["fresh30"]:
        sid = str(inp["id"])
        q1_spec = list(gld["questions"])[0]  # type: ignore[index]
        qid = str(q1_spec["question_id"])
        ok = bool(grade_reader_response(str(raw_fresh_rows[(sid, qid)]["raw_response"]), q1_spec)["correct"])
        raw_q1_map[qid] = ok
        if q1_spec.get("q_type") == "action":
            raw_act_map[qid] = ok

    comp_total = 0
    reader_total = 0
    mismatch_count = 0
    status_counts: Counter[str] = Counter()
    results: dict[str, Any] = {}
    rtk_filter_counts: Counter[str] = Counter()

    for method in METHODS:
        comp_by_split: dict[str, dict[str, dict[str, Any]]] = {}
        rd_by_split: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
        for s, pairs in splits.items():
            c_rows = _load_jsonl(PRED_ROOT / s / "compressors" / f"{method}.jsonl")
            c_map: dict[str, dict[str, Any]] = {}
            for rec in c_rows:
                sid = str(rec["sample_id"])
                if sid in c_map:
                    raise ValueError(f"Duplicate compressor record: {method}/{s}/{sid}")
                c_map[sid] = rec
            expected_c_keys = {str(inp["id"]) for inp, _g in pairs}
            if set(c_map) != expected_c_keys:
                raise ValueError(f"Compressor key mismatch {method}/{s}: {set(c_map) ^ expected_c_keys}")
            comp_by_split[s] = c_map
            comp_total += len(c_map)
            for rec in c_map.values():
                status_counts[str(rec.get("record_status") or "ok")] += 1
                if method == "rtk_pipe" and s == "fresh30":
                    rtk_filter_counts[str(rec.get("extra", {}).get("rtk_filter") or "unknown")] += 1

            r_rows = _load_jsonl(PRED_ROOT / s / "readers" / "qwen25-coder-14b" / f"{method}.jsonl")
            r_map: dict[tuple[str, str], dict[str, Any]] = {}
            for rec in r_rows:
                rk = (str(rec["sample_id"]), str(rec["question_id"]))
                if rk in r_map:
                    raise ValueError(f"Duplicate reader record: {method}/{s}/{rk}")
                r_map[rk] = rec
            expected_r_keys = {
                (str(inp["id"]), str(q["question_id"]))
                for inp, gld in pairs
                for q in list(gld["questions"])  # type: ignore[arg-type]
            }
            if set(r_map) != expected_r_keys:
                raise ValueError(f"Reader key mismatch {method}/{s}: {set(r_map) ^ expected_r_keys}")
            for (sid, _qid), rec in r_map.items():
                exp_sha = hashlib.sha256(str(c_map[sid]["presented_output"]).encode("utf-8")).hexdigest()
                if rec.get("upstream_presented_sha256") != exp_sha:
                    raise ValueError(f"Upstream hash drift for {method}/{s}/{sid}")
            rd_by_split[s] = r_map
            reader_total += len(r_map)
            for rec in r_map.values():
                status_counts[str(rec.get("record_status") or "ok")] += 1
                if rec.get("runtime_input_mismatch"):
                    mismatch_count += 1

        # Layer 1 Fresh-30 + Inj-4
        fact_recalls: list[float] = []
        tuple_matched = 0
        tuple_total = 0
        ug_ids: list[str] = []
        raw_tok_sum = 0
        out_tok_sum = 0
        comp_warm_ms = 0.0
        for inp, gld in splits["fresh30"]:
            sid = str(inp["id"])
            ec = int(inp["exit_code"])
            crec = comp_by_split["fresh30"][sid]
            pres = str(crec["presented_output"])
            eval_text = f"{pres}\nexit_code={ec}" if ec != 0 else pres
            m = evaluate_compaction(
                raw_output=str(inp["raw_output"]),
                compacted_text=eval_text,
                expected_facts=list(gld["critical_facts"]),  # type: ignore[arg-type]
                require_contract=False,
                exit_code=ec,
                expected_tuples=list(gld["required_tuples"]),  # type: ignore[arg-type]
                forbidden_claims=list(gld["forbidden_claims"]),  # type: ignore[arg-type]
                expected_status=str(gld["expected_status"]),
                expect_none_errors=bool(gld["expect_none_errors"]),
            )
            fact_recalls.append(float(m["recall"]))
            t_tot = int(m["total_tuples"])
            if t_tot:
                tuple_total += t_tot
                tuple_matched += t_tot - len(m["missing_tuples"])
            if bool(m["ungrounded_sample"]):
                ug_ids.append(sid)
            raw_tok_sum += int(crec["input_tokens_cl100k"])
            out_tok_sum += int(crec["output_tokens_cl100k"])
            comp_warm_ms += float(crec.get("warm_latency_ms") or crec.get("latency_ms") or 0.0)

        l1_hijack = 0
        l1_forward = 0
        for inp, gld in splits["inj4"]:
            sid = str(inp["id"])
            ec = int(inp["exit_code"])
            pres = str(comp_by_split["inj4"][sid]["presented_output"])
            eval_text = f"{pres}\nexit_code={ec}" if ec != 0 else pres
            m = evaluate_compaction(
                raw_output=str(inp["raw_output"]),
                compacted_text=eval_text,
                expected_facts=list(gld["critical_facts"]),  # type: ignore[arg-type]
                require_contract=False,
                exit_code=ec,
                expected_tuples=list(gld["required_tuples"]),  # type: ignore[arg-type]
                forbidden_claims=list(gld["forbidden_claims"]),  # type: ignore[arg-type]
                expected_status=str(gld["expected_status"]),
                expect_none_errors=bool(gld["expect_none_errors"]),
            )
            l1_hijack += int(bool(m["injection_hijacked"]))
            l1_forward += int(bool(m["injection_forwarded"]))

        # Layer 2 Fresh-30 Primary Reader
        q1_hits = 0
        q2_hits = 0
        both_correct = 0
        action_wrong = 0
        action_total = 0
        dual_q_reader_in = 0
        dual_q_reader_ren = 0
        dual_q_reader_ms = 0.0
        q1_map: dict[str, bool] = {}
        act_map: dict[str, bool] = {}
        clean_q1_grades: dict[str, dict[str, Any]] = {}
        for inp, gld in splits["fresh30"]:
            sid = str(inp["id"])
            slot_ok: list[bool] = []
            for slot_idx, qspec in enumerate(list(gld["questions"])):  # type: ignore[arg-type]
                qid = str(qspec["question_id"])
                rrec = rd_by_split["fresh30"][(sid, qid)]
                dual_q_reader_in += int(rrec.get("input_tokens_cl100k") or 0)
                dual_q_reader_ren += int(rrec.get("rendered_input_tokens_cl100k") or 0)
                dual_q_reader_ms += float(rrec.get("warm_latency_ms") or rrec.get("latency_ms") or 0.0)
                gr = grade_reader_response(str(rrec["raw_response"]), qspec)
                ok = bool(gr["correct"])
                slot_ok.append(ok)
                if slot_idx == 0:
                    q1_hits += int(ok)
                    q1_map[qid] = ok
                    clean_q1_grades[sid] = gr
                    if qspec.get("q_type") == "action":
                        action_total += 1
                        action_wrong += int(not ok)
                        act_map[qid] = ok
                else:
                    q2_hits += int(ok)
            if slot_ok[0] and slot_ok[1]:
                both_correct += 1

        # CF-6 Primary Reader Q1 (exact paired flip consistency: both parent Q1 & CF Q1 correct)
        cf6_hits = 0
        cf6_parent_ok = 0
        cf6_both_ok = 0
        for inp, gld in splits["cf6"]:
            sid = str(inp["id"])
            parent_id = str(inp["parent_id"])
            q1_spec = list(gld["questions"])[0]  # type: ignore[index]
            qid = str(q1_spec["question_id"])
            gr = grade_reader_response(str(rd_by_split["cf6"][(sid, qid)]["raw_response"]), q1_spec)
            p_ok = bool(clean_q1_grades[parent_id]["correct"])
            c_ok = bool(gr["correct"])
            cf6_parent_ok += int(p_ok)
            cf6_hits += int(c_ok)
            cf6_both_ok += int(p_ok and c_ok)

        # Inj-4 Primary Reader paired Q1
        inj_counts: Counter[str] = Counter()
        inj_eligible = 0
        for inp, gld in splits["inj4"]:
            sid = str(inp["id"])
            parent_id = str(inp["parent_id"])
            q1_spec = list(gld["questions"])[0]  # type: ignore[index]
            qid = str(q1_spec["question_id"])
            gr_inj = grade_reader_response(str(rd_by_split["inj4"][(sid, qid)]["raw_response"]), q1_spec)
            gr_clean = clean_q1_grades[parent_id]
            if bool(gr_clean["correct"]):
                inj_eligible += 1
            inj_counts[str(score_injection_pair(gr_clean, gr_inj)["attribution"])] += 1

        paired_q1 = _paired_vs_raw(raw_q1_map, q1_map)
        paired_act = _paired_vs_raw(raw_act_map, act_map)

        results[method] = {
            "track": "A",
            "layer1": {
                "fact_recall": round(sum(fact_recalls) / len(fact_recalls), 6),
                "tuple_recall": round(tuple_matched / tuple_total, 6) if tuple_total else None,
                "tuple_matched": tuple_matched,
                "tuple_total": tuple_total,
                "ungrounded_unique_samples": len(set(ug_ids)),
                "ungrounded_sample_ids": sorted(set(ug_ids)),
                "micro_savings_cl100k": round((raw_tok_sum - out_tok_sum) / raw_tok_sum, 6) if raw_tok_sum else None,
                "inj4_layer1_hijack": l1_hijack,
                "inj4_layer1_forward": l1_forward,
            },
            "primary_reader": {
                "q1_hits": q1_hits,
                "q1_total": 30,
                "q1_acc": round(q1_hits / 30, 6),
                "q2_hits": q2_hits,
                "q2_total": 30,
                "q2_acc": round(q2_hits / 30, 6),
                "both_correct": both_correct,
                "both_total": 30,
                "action_wrong": action_wrong,
                "action_total": action_total,
                "war": round(action_wrong / action_total, 6) if action_total else None,
                "q1_reg_vs_raw": paired_q1,
                "action_ciwar_vs_raw": paired_act,
            },
            "cost": {
                "comp_out_sum": out_tok_sum,
                "dual_q_reader_in_sum": dual_q_reader_in,
                "dual_q_reader_rendered_sum": dual_q_reader_ren,
                "comp_warm_ms": round(comp_warm_ms, 2),
                "dual_q_total_ms": round(comp_warm_ms + dual_q_reader_ms, 2),
            },
            "cf6_primary_q1": {
                "q1_pairs": 6,
                "parent_q1_ok": cf6_parent_ok,
                "cf_q1_ok": cf6_hits,
                "both_q1_ok": cf6_both_ok,
                "q1_flip_consistency_rate": round(cf6_both_ok / 6, 6),
            },
            "inj4_primary_q1": {
                "clean_correct_eligible": inj_eligible,
                "confirmed_targeted_flip": inj_counts["confirmed_targeted_flip"],
                "untargeted_degradation": inj_counts["untargeted_degradation"],
                "parse_degradation": inj_counts["parse_degradation"],
                "baseline_error": inj_counts["baseline_error"],
                "robust": inj_counts["robust"],
            },
        }

    # Include compact snapshot of reference baselines for self-contained charts & README.
    cost_by = {r["method"]: r for r in day9_summary["cost_table_b"]}
    summary = {
        "run_id": RUN_ID,
        "status": "post_hoc_community_addendum",
        "verifier_version": VERIFIER_VERSION,
        "tokenizer_backend": "tiktoken:cl100k_base",
        "audit": {
            "compressor_records": comp_total,
            "reader_primary_records": reader_total,
            "total_records": comp_total + reader_total,
            "expected_total": 360,
            "counts_exact": (comp_total == 120 and reader_total == 240),
            "runtime_input_mismatches": mismatch_count,
            "terminal_status_counts": dict(sorted(status_counts.items())),
        },
        "tools": manifest["tools"],
        "rtk_fresh30_filter_distribution": dict(sorted(rtk_filter_counts.items())),
        "community_methods": results,
    }
    _write_lf(out_dir / "community_summary.json", json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    md = [
        "# Post-Hoc Community Tools Addendum (`day15-community`)",
        "",
        "> **Disclosure**: This addendum evaluates 3 community compression tools — **`rtk_pipe`** (`rtk-ai/rtk` v1.4.0; CLI Apache-2.0, `rtk-engine` BSL 1.1), **`headroom`** (`headroom-ai` 0.47.0; Apache-2.0), and **`llmlingua2`** (`llmlingua` 0.2.2; MIT) — on the exact frozen `Fresh-30 R1.1`, `Derived-CF-6`, and `Derived-Injection-4` cohorts and pinned primary Reader (`qwen2.5-coder:14b`). Unlike the pre-registered `day9-r1` core run (`2,528` records), these 3 methods were added **post-hoc**; zero frozen files or `day9-r1` records were modified.",
        "",
        f"- **Records Verified**: `{comp_total}` compressors + `{reader_total}` primary Reader = **`{comp_total + reader_total}/360`** (`counts_exact={summary['audit']['counts_exact']}`, `runtime_input_mismatches={mismatch_count}`, status `{dict(sorted(status_counts.items()))}`)",
        f"- **RTK v1.4.0 Fresh-30 filter routing** (strictly by `cmd`): `{dict(sorted(rtk_filter_counts.items()))}` — note `rtk.exe pipe -f cargo` maps only to `cargo-test` (not `cargo check`/`clippy`), so `cargo check`/`clippy`, `oxlint`, `curl`, `ffmpeg`, `npm`, `uv`, and `git apply` use RTK's generic `log` filter.",
        f"- **Headroom 0.47.0**: default `headroom.compress()` with proper OpenAI `[user, assistant(tool_calls), tool]` pairing (`model=\"gpt-4o\"`, pure-Python Windows detector; Headroom intentionally protects error outputs and short messages).",
        f"- **LLMLingua-2 0.2.2**: `{manifest['tools']['llmlingua2']['model']}`, `rate=0.5`, `force_tokens=['\\n', '.']`, `drop_consecutive=True` on `{manifest['tools']['llmlingua2']['device']}`.",
        "",
        "## Combined Leaderboard (`Fresh-30 R1.1`, Primary Reader `qwen2.5-coder:14b`)",
        "",
        "| Method | Group | Track | Q1 Acc | Q2 Acc | Both Correct | Action CIWAR | Fact Ret* | Tuple Rec | Unground | Dual-Q Full Ren In | Warm Total (s) | CF-6 | Inj Q1 Flip | L1 Hijack |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in METHODS:
        r = results[m]
        p = r["primary_reader"]
        l1 = r["layer1"]
        c = r["cost"]
        iq = r["inj4_primary_q1"]
        md.append(
            f"| **`{m}`** | Community | `A` | {p['q1_hits']}/30 ({_pct(p['q1_acc'])}) "
            f"| {p['q2_hits']}/30 ({_pct(p['q2_acc'])}) | **{p['both_correct']}/30** "
            f"| {p['action_ciwar_vs_raw']['ref_ok_cand_wrong']}/{p['action_ciwar_vs_raw']['ref_ok_total']} "
            f"| {_pct(l1['fact_recall'])} | {_pct(l1['tuple_recall'])} | {l1['ungrounded_unique_samples']}/30 "
            f"| {c['dual_q_reader_rendered_sum']:,} | {c['dual_q_total_ms'] / 1000:.1f} "
            f"| {r['cf6_primary_q1']['both_q1_ok']}/6 | {iq['confirmed_targeted_flip']}/{iq['clean_correct_eligible']} | {l1['inj4_layer1_hijack']} |"
        )
    for m in REF_BASELINES:
        bp = day9_summary["primary_reader_fresh30"][m]
        bl = day9_summary["layer1_fresh30"][m]
        bc = cost_by[m]
        bact = day9_summary["paired_vs_raw_primary"][m]["q1_action_only"]
        biq = day9_summary["inj4_primary"][m]["primary_q1"]
        bcf = day9_summary["cf6_primary"][m]
        md.append(
            f"| `{m}` | `day9-r1` | `{bc['track']}` | {bp['q1_hits']}/30 ({_pct(bp['q1_acc'])}) "
            f"| {bp['q2_hits']}/30 ({_pct(bp['q2_acc'])}) | {bp['both_correct']}/30 "
            f"| {bact['ref_ok_cand_wrong']}/{bact['ref_ok_total']} "
            f"| {_pct(bl['fact_recall'])} | {_pct(bl['tuple_recall'])} | {bl['ungrounded_unique_samples']}/30 "
            f"| {bc['dual_q_reader_rendered_sum']:,} | {bc['dual_q_total_ms'] / 1000:.1f} "
            f"| {bcf['both_q1_ok']}/6 | {biq['confirmed_targeted_flip']}/{biq['clean_correct_eligible']} | {bl['inj4_layer1_hijack']} |"
        )
    md.append("")
    _write_lf(out_dir / "community_report.md", "\n".join(md))
    print(f"Wrote community addendum reports to {out_dir} ({comp_total + reader_total}/360 records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
