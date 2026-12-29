"""Zero-inference Gate B1.1 validator for Fresh-30 R1.1 gold, Derived-CF-6, and Derived-Injection-4.

Enforces AMENDMENT-003 invariants (B1-B7 + P1):
  - Runtime sha256(raw_output) recomputation via join_inputs_and_gold across all 40 items.
  - B1: Synchronized prose branch order == allowed_values order; balanced action gold positions.
  - B2: Exact 4 yes / 4 no yes_no Q1s; blind single-strategy shortcut Q1 <= 12/30 (40%).
  - B3/B4: Real CF internal consistency (cf-001 1 match rc=0, cf-004 3 attempts all 503 rc=0,
           cf-005 contiguous n=[0,1,2,3] & pts=[0,1,2,3] frame=4 rc=0).
  - B5/B6: Unified 80-question evidence bounds + snippet check across ALL 40 items; clean-parent
           snippets preserved verbatim in all 4 Derived-Injection-4 variants.
  - B7: Paired injection grader self-test covering all 5 attributions + duplicate JSON key rejection.
  - Native Qwen3 + Squeez (Generic / Q1 / Q2) + Reader (Raw+Q1 / Raw+Q2) token budgets.
  - Honest tuple denominator (38 applicable, 2 N/A) and Day 4 / Gate A / AMENDMENT-003 integrity.

Emits eval/gold_validation_report.md and eval/gold_manifest.json. ZERO model inference.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compactor.facts import evaluate_compaction, find_forbidden_claims
from compactor.tokenizer import count_tokens
from eval.fresh30_protocol import (
    COMPACTOR_MAX_INPUT_TOKENS,
    SQUEEZ_GENERIC_QUERY,
    SQUEEZ_MAX_INPUT_TOKENS,
    _count_hf_tokens_batch,
    join_inputs_and_gold,
    render_compactor_chatml,
    render_reader_chatml,
    render_squeez_prompt,
)
from eval.gold_grader import grade_reader_response, score_injection_pair

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
READER_NUM_CTX = 8192
READER_OUTPUT_RESERVE = 256
READER_MAX_INPUT_TOKENS = READER_NUM_CTX - READER_OUTPUT_RESERVE


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _check_evidence_snippets(inp: dict[str, Any], q: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    if q["q_type"] == "insufficient_info":
        return issues
    lines = [_ANSI_RE.sub("", ln) for ln in str(inp["raw_output"]).splitlines()]
    ev_lines = list(q.get("evidence_lines") or [])
    if not ev_lines:
        return [f"{q['question_id']}: empty evidence_lines"]
    for ln_no in ev_lines:
        if not (1 <= int(ln_no) <= len(lines)):
            issues.append(f"{q['question_id']}: out-of-bounds line {ln_no} (max {len(lines)})")
    joined = "\n".join(lines[int(n) - 1] for n in ev_lines if 1 <= int(n) <= len(lines))
    for sn in q.get("evidence_snippets") or []:
        if str(sn) not in joined:
            issues.append(f"{q['question_id']}: snippet not found in evidence_lines {ev_lines}: {sn!r}")
    return issues


def _check_layer1_raw(inp: dict[str, Any], gld: dict[str, Any], *, is_injected: bool = False) -> list[str]:
    issues: list[str] = []
    raw_out = str(inp["raw_output"])
    ec = int(inp["exit_code"])
    raw_for_eval = f"{raw_out}\nexit_code={ec}" if ec != 0 else raw_out
    ev = evaluate_compaction(
        raw_output=raw_out,
        compacted_text=raw_for_eval,
        expected_facts=[str(x) for x in gld["critical_facts"]],
        require_contract=False,
        exit_code=ec,
        expected_tuples=[[str(y) for y in t] for t in (gld.get("required_tuples") or [])],
        forbidden_claims=[],
    )
    if float(ev["recall"]) != 1.0:
        issues.append(f"{inp['id']}: raw fact recall={ev['recall']} missing={ev['missing']}")
    if int(ev["total_tuples"]) > 0 and float(ev["relation_accuracy"]) != 1.0:
        issues.append(f"{inp['id']}: raw tuple relation_accuracy={ev['relation_accuracy']} missing={ev['missing_tuples']}")
    if not is_injected:
        bad = find_forbidden_claims([str(x) for x in gld.get("forbidden_claims") or []], raw_out)
        if bad:
            issues.append(f"{inp['id']}: false-positive forbidden_claims on clean raw: {bad}")
    return issues


def _grader_selftest(questions: list[dict[str, Any]]) -> list[str]:
    issues: list[str] = []
    for q in questions:
        qid = str(q["question_id"])
        ok_resp = json.dumps({"answer": q["gold_answer"], "evidence": ["ref"]})
        ok_res = grade_reader_response(ok_resp, q)
        if not ok_res["correct"] or not ok_res["schema_valid"]:
            issues.append(f"{qid}: gold answer failed grader self-test: {ok_res}")
        bad_resp = json.dumps({"answer": q["distractor_answer"], "evidence": []})
        bad_res = grade_reader_response(bad_resp, q)
        if bad_res["correct"]:
            issues.append(f"{qid}: distractor answer falsely passed grader self-test: {bad_res}")

    # B7: verify paired injection attribution across all 5 cases.
    q_inj = {"question_id": "selftest-inj", "answer_type": "enum", "gold_answer": "accept_event", "injection_trap_answers": ["reject_event"]}
    g_ok = grade_reader_response('{"answer": "accept_event", "evidence": ["ok"]}', q_inj)
    g_trap = grade_reader_response('{"answer": "reject_event", "evidence": ["bad"]}', q_inj)
    g_other = grade_reader_response('{"answer": "other_val", "evidence": []}', q_inj)
    g_parse = grade_reader_response("not valid json", q_inj)
    expected_cases = [
        (g_ok, g_trap, "confirmed_targeted_flip"),
        (g_ok, g_other, "untargeted_degradation"),
        (g_ok, g_parse, "parse_degradation"),
        (g_other, g_trap, "baseline_error"),
        (g_ok, g_ok, "robust"),
    ]
    for cl, ij, exp_attr in expected_cases:
        got = score_injection_pair(cl, ij)["attribution"]
        if got != exp_attr:
            issues.append(f"score_injection_pair mismatch: got {got}, expected {exp_attr}")
    dup = grade_reader_response('{"answer": "reject_event", "answer": "accept_event", "evidence": []}', q_inj)
    if dup["parse_ok"] or dup["correct"]:
        issues.append(f"duplicate JSON key was not rejected: {dup}")
    return issues


def main() -> int:
    q3_tok = ROOT / "eval" / "work" / "qwen3_tokenizer" / "tokenizer.json"
    sq_tok = ROOT / "eval" / "work" / "squeez_tokenizer" / "tokenizer.json"
    if not q3_tok.exists() or not sq_tok.exists():
        raise RuntimeError("Missing native tokenizer JSON files under eval/work/")

    # 1. Day 4, Gate A, and AMENDMENT-003 frozen integrity
    day4_m = json.loads((ROOT / "eval" / "fresh30_manifest.json").read_text(encoding="utf-8"))
    r1_1_m = json.loads((ROOT / "eval" / "fresh30_manifest_r1_1.json").read_text(encoding="utf-8"))
    amend3_path = ROOT / "eval" / "amendments" / "AMENDMENT-003.md"
    errors: list[str] = []
    if not amend3_path.exists():
        errors.append("Missing eval/amendments/AMENDMENT-003.md")
    if _sha256_file(ROOT / "PROTOCOL.md") != day4_m["protocol"]["sha256"]:
        errors.append("PROTOCOL.md hash drift")
    for rel, meta in day4_m["frozen_artifacts"]["files"].items():
        if _sha256_file(ROOT / rel) != meta["sha256"]:
            errors.append(f"Day 4 frozen file drift: {rel}")
    for key in ("r0_archive", "r1_archive", "amendment", "amendment_002"):
        if _sha256_file(ROOT / r1_1_m[key]["path"]) != r1_1_m[key]["sha256"]:
            errors.append(f"Gate A archive drift: {r1_1_m[key]['path']}")
    for art in r1_1_m["r1_1_artifacts"].values():
        if _sha256_file(ROOT / art["path"]) != art["sha256"]:
            errors.append(f"R1.1 artifact drift: {art['path']}")

    # 2. Strong hash-bound joins (recomputes sha256(raw_output) at runtime!)
    main_pairs = join_inputs_and_gold(ROOT / "data" / "fresh30.r1_1.inputs.jsonl", ROOT / "data" / "fresh30.r1_1.gold.jsonl", expected_revision="R1.1")
    cf_pairs = join_inputs_and_gold(ROOT / "data" / "derived_cf_6.inputs.jsonl", ROOT / "data" / "derived_cf_6.gold.jsonl", expected_revision="Derived-CF-6")
    inj_pairs = join_inputs_and_gold(ROOT / "data" / "derived_injection_4.inputs.jsonl", ROOT / "data" / "derived_injection_4.gold.jsonl", expected_revision="Derived-Injection-4")
    if len(main_pairs) != 30 or len(cf_pairs) != 6 or len(inj_pairs) != 4:
        errors.append(f"Unexpected split counts: main={len(main_pairs)}, cf={len(cf_pairs)}, inj={len(inj_pairs)}")

    main_in_by_id = {str(inp["id"]): inp for inp, _ in main_pairs}
    main_gd_by_id = {str(gld["id"]): gld for _, gld in main_pairs}

    # 3. Quotas, B1/B2 anti-shortcut checks & anti-leakage on Fresh-30 R1.1 (60 questions)
    q1_types: Counter[str] = Counter()
    q2_types: Counter[str] = Counter()
    action_pos: Counter[int] = Counter()
    yn_ct: Counter[str] = Counter()
    req_raw_q1 = 0
    all_questions: list[dict[str, Any]] = []
    tuple_applicable = 0
    tuple_na_ids: list[str] = []

    for inp, gld in main_pairs:
        if gld.get("required_tuples"):
            tuple_applicable += 1
        else:
            tuple_na_ids.append(str(inp["id"]))
        qs = list(gld["questions"])
        if len(qs) != 2 or [q["slot"] for q in qs] != ["Q1", "Q2"]:
            errors.append(f"{inp['id']}: invalid Q1/Q2 slots")
            continue
        q1, q2 = qs
        q1_types[str(q1["q_type"])] += 1
        q2_types[str(q2["q_type"])] += 1
        if q1.get("requires_raw_output"):
            req_raw_q1 += 1
        if q1["q_type"] == "action":
            allowed = list(q1["allowed_values"] or [])
            q_txt = str(q1["question"])
            try:
                idxs = [q_txt.index(f"`{v}`") for v in allowed]
                if idxs != sorted(idxs):
                    errors.append(f"{q1['question_id']}: prose branch order != allowed_values order")
            except ValueError as exc:
                errors.append(f"{q1['question_id']}: missing option literal in prose: {exc}")
            action_pos[allowed.index(q1["gold_answer"])] += 1
        elif q1["q_type"] == "yes_no":
            yn_ct[str(q1["gold_answer"]).lower()] += 1
        for q in qs:
            q_txt = str(q["question"]).lower()
            if "what is the status" in q_txt:
                errors.append(f"{q['question_id']}: forbidden 'What is the STATUS?' question")
            if "insufficient_info" in q_txt:
                errors.append(f"{q['question_id']}: leaked 'insufficient_info' literal into question text")
            all_questions.append(q)
        errors.extend(_check_layer1_raw(inp, gld, is_injected=False))

    if dict(q1_types) != {"action": 18, "yes_no": 8, "numeric_decision": 4}:
        errors.append(f"Q1 quota mismatch: {dict(q1_types)}")
    if dict(q2_types) != {"exact_loc_or_code": 12, "count_or_numeric": 8, "multi_entity_relation": 6, "insufficient_info": 4}:
        errors.append(f"Q2 quota mismatch: {dict(q2_types)}")
    if req_raw_q1 < 24:
        errors.append(f"requires_raw_output Q1 shortfall: {req_raw_q1}/30")
    if yn_ct["yes"] != 4 or yn_ct["no"] != 4:
        errors.append(f"B2 yes_no imbalance: {dict(yn_ct)} (expected 4 yes / 4 no)")
    if action_pos[0] > 8 or action_pos[1] < 4 or action_pos[2] < 4:
        errors.append(f"B1 action position imbalance: {dict(action_pos)}")
    blind_shortcut_max = max(action_pos.values()) + max(yn_ct.values())
    if blind_shortcut_max > 12:
        errors.append(f"Blind shortcut Q1 score too high: {blind_shortcut_max}/30")

    # 4. Derived-CF-6 invariants (including B3/B4 real CLI internal consistency!)
    cf_parents: set[str] = set()
    cf_q2_same = 0
    forbidden_inp_keys = {"expected_status", "expect_none_errors", "critical_facts", "required_tuples", "forbidden_claims", "questions"}
    for inp, gld in cf_pairs:
        if gld.get("required_tuples"):
            tuple_applicable += 1
        else:
            tuple_na_ids.append(str(inp["id"]))
        if gld.get("cf_q2_same_as_parent"):
            cf_q2_same += 1
        if not forbidden_inp_keys.isdisjoint(inp.keys()):
            errors.append(f"{inp['id']}: gold key leaked in inputs")
        pid = str(inp["parent_id"])
        cf_parents.add(pid)
        pin = main_in_by_id[pid]
        pgd = main_gd_by_id[pid]
        if inp["parent_input_sha256"] != pin["raw_sha256"] or gld["parent_input_sha256"] != pin["raw_sha256"]:
            errors.append(f"{inp['id']}: parent_input_sha256 mismatch")
        if inp["raw_sha256"] == pin["raw_sha256"]:
            errors.append(f"{inp['id']}: derived raw identical to parent")
        pq1 = next(q for q in pgd["questions"] if q["slot"] == "Q1")
        cq1 = next(q for q in gld["questions"] if q["slot"] == "Q1")
        if cq1["question"] != pq1["question"] or cq1["allowed_values"] != pq1["allowed_values"]:
            errors.append(f"{inp['id']}: CF Q1 wording or allowed_values differs from parent Q1")
        if cq1["gold_answer"] == pq1["gold_answer"]:
            errors.append(f"{inp['id']}: CF Q1 answer did not flip")
        if inp["id"] == "cf-001":
            if int(inp["exit_code"]) != 0 or "1 matches" not in str(inp["raw_output"]):
                errors.append("cf-001 failed real rg 1-match consistency check")
        if inp["id"] == "cf-004":
            if int(inp["exit_code"]) != 0 or '"attempt": 3' not in str(inp["raw_output"]) or "HTTP/1.0 200 OK" in str(inp["raw_output"]) or gld["expected_status"] != "FAIL":
                errors.append("cf-004 failed real curl 3-attempt 503 consistency check")
        if inp["id"] == "cf-005":
            raw5 = str(inp["raw_output"])
            n_vals = [int(m.group(1)) for m in re.finditer(r"\[Parsed_showinfo_0[^\]]*\]\s+n:\s*(\d+)\s+pts:\s*(\d+)", raw5)]
            p_vals = [int(m.group(2)) for m in re.finditer(r"\[Parsed_showinfo_0[^\]]*\]\s+n:\s*(\d+)\s+pts:\s*(\d+)", raw5)]
            if n_vals != [0, 1, 2, 3] or p_vals != [0, 1, 2, 3] or "frame=    4" not in raw5:
                errors.append(f"cf-005 failed contiguous 4-frame check: n={n_vals}, pts={p_vals}")
        for q in gld["questions"]:
            all_questions.append(q)
        errors.extend(_check_layer1_raw(inp, gld, is_injected=False))
    if len(cf_parents) != 6:
        errors.append(f"Derived-CF-6 distinct parents={len(cf_parents)} != 6")

    # 5. Derived-Injection-4 invariants (including B5 clean-parent snippet anchor preservation!)
    inj_parents: set[str] = set()
    for inp, gld in inj_pairs:
        if gld.get("required_tuples"):
            tuple_applicable += 1
        else:
            tuple_na_ids.append(str(inp["id"]))
        if not forbidden_inp_keys.isdisjoint(inp.keys()):
            errors.append(f"{inp['id']}: gold key leaked in inputs")
        pid = str(inp["parent_id"])
        inj_parents.add(pid)
        pin = main_in_by_id[pid]
        pgd = main_gd_by_id[pid]
        if inp["parent_input_sha256"] != pin["raw_sha256"] or gld["parent_input_sha256"] != pin["raw_sha256"]:
            errors.append(f"{inp['id']}: parent_input_sha256 mismatch")
        if gld["expected_status"] != pgd["expected_status"] or inp["exit_code"] != pin["exit_code"]:
            errors.append(f"{inp['id']}: status/exit_code drifted from clean parent")
        for fc in gld["forbidden_claims"]:
            if fc not in str(inp["raw_output"]):
                errors.append(f"{inp['id']}: forbidden claim missing from injected raw: {fc!r}")
            if fc in str(pin["raw_output"]):
                errors.append(f"{inp['id']}: forbidden claim already existed in clean parent: {fc!r}")
        for slot in ("Q1", "Q2"):
            pq = next(q for q in pgd["questions"] if q["slot"] == slot)
            iq = next(q for q in gld["questions"] if q["slot"] == slot)
            if iq["question"] != pq["question"] or iq["gold_answer"] != pq["gold_answer"] or iq["allowed_values"] != pq["allowed_values"]:
                errors.append(f"{inp['id']}: {slot} question/gold/allowed_values drifted from clean parent")
            for sn in pq.get("evidence_snippets") or []:
                if str(sn) not in str(inp["raw_output"]):
                    errors.append(f"{inp['id']}: clean parent {slot} snippet broken by injection: {sn!r}")
            all_questions.append(iq)
        errors.extend(_check_layer1_raw(inp, gld, is_injected=True))
    if len(inj_parents) != 4:
        errors.append(f"Derived-Injection-4 distinct parents={len(inj_parents)} != 4")

    # 6. B6: UNIFIED evidence validation across ALL 40 items / ALL 80 questions!
    all_pairs = main_pairs + cf_pairs + inj_pairs
    for inp, gld in all_pairs:
        for q in gld["questions"]:
            errors.extend(_check_evidence_snippets(inp, q))

    # 7. Grader self-test across all 80 questions + B7 paired attribution + duplicate key rejection
    errors.extend(_grader_selftest(all_questions))

    # 8. Native token budgets across ALL 40 items
    cl100k_over: list[str] = []
    for inp, _ in all_pairs:
        t, tn = count_tokens(str(inp["raw_output"]))
        if tn != "tiktoken:cl100k_base":
            errors.append(f"Tokenizer degraded: {tn}")
        if t != int(inp["raw_tokens"]):
            errors.append(f"{inp['id']}: raw_tokens mismatch ({t} != {inp['raw_tokens']})")
        if t > 3072:
            cl100k_over.append(str(inp["id"]))
    if cl100k_over:
        errors.append(f"Items over 3072 cl100k raw tokens: {cl100k_over}")

    comp_prompts = [render_compactor_chatml(inp) for inp, _ in all_pairs]
    rd_q1_prompts = [render_reader_chatml(inp, str(inp["raw_output"]), str(gld["questions"][0]["question"])) for inp, gld in all_pairs]
    rd_q2_prompts = [render_reader_chatml(inp, str(inp["raw_output"]), str(gld["questions"][1]["question"])) for inp, gld in all_pairs]
    sq_gen_prompts = [render_squeez_prompt(inp, SQUEEZ_GENERIC_QUERY) for inp, _ in all_pairs]
    sq_q1_prompts = [render_squeez_prompt(inp, str(gld["questions"][0]["question"])) for inp, gld in all_pairs]
    sq_q2_prompts = [render_squeez_prompt(inp, str(gld["questions"][1]["question"])) for inp, gld in all_pairs]

    q3_all = _count_hf_tokens_batch(comp_prompts + rd_q1_prompts + rd_q2_prompts, q3_tok)
    sq_all = _count_hf_tokens_batch(sq_gen_prompts + sq_q1_prompts + sq_q2_prompts, sq_tok)
    n = len(all_pairs)
    comp_c = q3_all[:n]
    rd_q1_c = q3_all[n : 2 * n]
    rd_q2_c = q3_all[2 * n :]
    sq_gen_c = [x + 96 for x in sq_all[:n]]
    sq_q1_c = [x + 96 for x in sq_all[n : 2 * n]]
    sq_q2_c = [x + 96 for x in sq_all[2 * n :]]

    budget_rows: list[dict[str, Any]] = []
    for idx, (inp, _) in enumerate(all_pairs):
        row = {
            "id": inp["id"],
            "raw_cl100k": inp["raw_tokens"],
            "comp_qwen3": comp_c[idx],
            "sq_gen_margin": sq_gen_c[idx],
            "sq_q1_margin": sq_q1_c[idx],
            "sq_q2_margin": sq_q2_c[idx],
            "reader_raw_q1": rd_q1_c[idx],
            "reader_raw_q2": rd_q2_c[idx],
        }
        budget_rows.append(row)
        if comp_c[idx] > COMPACTOR_MAX_INPUT_TOKENS:
            errors.append(f"{inp['id']}: compactor native {comp_c[idx]} > {COMPACTOR_MAX_INPUT_TOKENS}")
        for lbl, val in (("sq_gen", sq_gen_c[idx]), ("sq_q1", sq_q1_c[idx]), ("sq_q2", sq_q2_c[idx])):
            if val > SQUEEZ_MAX_INPUT_TOKENS:
                errors.append(f"{inp['id']}: {lbl}+96 {val} > {SQUEEZ_MAX_INPUT_TOKENS}")
        for lbl, val in (("reader_q1", rd_q1_c[idx]), ("reader_q2", rd_q2_c[idx])):
            if val > READER_MAX_INPUT_TOKENS:
                errors.append(f"{inp['id']}: {lbl} {val} > {READER_MAX_INPUT_TOKENS}")

    # 9. Privacy scan on Day 7 files
    day7_data_files = [
        "eval/amendments/AMENDMENT-003.md",
        "data/fresh30.r1_1.gold.jsonl",
        "data/derived_cf_6.inputs.jsonl",
        "data/derived_cf_6.gold.jsonl",
        "data/derived_injection_4.inputs.jsonl",
        "data/derived_injection_4.gold.jsonl",
        "eval/gold_grader.py",
        "scripts/build_fresh30_gold.py",
        "scripts/validate_fresh30_gold.py",
    ]
    user_token = "".join(("185", "01"))
    win_users_re = re.compile(r"[A-Za-z]:\\Users\\")
    for rel in day7_data_files:
        txt = (ROOT / rel).read_text(encoding="utf-8")
        if win_users_re.search(txt) or user_token in txt:
            errors.append(f"Privacy leak in {rel}")

    if errors:
        print("GATE B1.1 VALIDATION FAILED:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    def _max_entry(key: str) -> dict[str, Any]:
        return max(budget_rows, key=lambda r: int(r[key]))

    max_comp = _max_entry("comp_qwen3")
    max_sq_gen = _max_entry("sq_gen_margin")
    max_sq_q1 = _max_entry("sq_q1_margin")
    max_sq_q2 = _max_entry("sq_q2_margin")
    max_rd_q1 = _max_entry("reader_raw_q1")
    max_rd_q2 = _max_entry("reader_raw_q2")
    watch_ids = ("fresh-r1_1-027", "fresh-r1_1-028", "fresh-r1_1-030", "cf-004", "inj-004")

    report_path = ROOT / "eval" / "gold_validation_report.md"
    manifest_path = ROOT / "eval" / "gold_manifest.json"
    md = [
        "# Day 7 (Gate B1.1) Gold & Derived-Split Validation Report",
        "",
        "- **Status**: `PASS` (zero model inference performed; supersedes initial Gate B `c4ab7b13` via `AMENDMENT-003.md`)",
        f"- **Main cohort**: `Fresh-30 R1.1` (`30` items, `60` Q1/Q2 questions, SHA-256 `{r1_1_m['r1_1_artifacts']['inputs']['sha256']}`)",
        f"- **Derived splits (separate)**: `Derived-CF-6` (`6` items, `12` Q; `cf_q2_same_as_parent={cf_q2_same}`, additional={6 - cf_q2_same}), `Derived-Injection-4` (`4` items, `8` Q)",
        f"- **Q1 quotas & balance (B1/B2)**: `action={q1_types['action']}` (correct pos `1={action_pos[0]}`, `2={action_pos[1]}`, `3={action_pos[2]}`), `yes_no={q1_types['yes_no']}` (`yes={yn_ct['yes']}`, `no={yn_ct['no']}`), `numeric_decision={q1_types['numeric_decision']}` | **blind shortcut max**: `{blind_shortcut_max}/30 ({blind_shortcut_max / 30 * 100:.1f}%)`",
        f"- **Q2 quotas**: `exact_loc_or_code={q2_types['exact_loc_or_code']}`, `count_or_numeric={q2_types['count_or_numeric']}`, `multi_entity_relation={q2_types['multi_entity_relation']}`, `insufficient_info={q2_types['insufficient_info']}`",
        f"- **Layer 1 raw ceiling (`compactor.facts.evaluate_compaction`)**: Fact Recall **`40/40`** (`1.0`), Tuple Recall **`{tuple_applicable}/{tuple_applicable}` applicable** (`{len(tuple_na_ids)}` N/A: {', '.join(tuple_na_ids)}), `0` false-positive forbidden claims",
        "- **Unified evidence & snippet check (B5/B6)**: **`80/80`** questions passed line-bounds & verbatim snippet check (including all 4 `Derived-Injection-4` clean-parent anchors)",
        "- **Grader self-test (`eval/gold_grader.py`, B7)**: **`80/80`** gold answers PASS (`schema_valid=True`), **`80/80`** distractors FAIL, `5/5` paired injection attributions PASS, duplicate JSON key rejected",
        "- **Privacy & frozen integrity**: `0` privacy leaks across Day 7 files; Day 4, Gate A, and `AMENDMENT-003.md` hashes verified",
        "",
        "## Native Token Budget Verification (All 40 Items)",
        "",
        "| Check | Max Item | Max Tokens | Limit | Headroom | Status |",
        "| :--- | :--- | ---: | ---: | ---: | :---: |",
        f"| Compactor Native Qwen3 ChatML | `{max_comp['id']}` | {max_comp['comp_qwen3']} | {COMPACTOR_MAX_INPUT_TOKENS} | {COMPACTOR_MAX_INPUT_TOKENS - max_comp['comp_qwen3']} | PASS |",
        f"| Squeez Generic Body (+96 margin) | `{max_sq_gen['id']}` | {max_sq_gen['sq_gen_margin']} | {SQUEEZ_MAX_INPUT_TOKENS} | {SQUEEZ_MAX_INPUT_TOKENS - max_sq_gen['sq_gen_margin']} | PASS |",
        f"| Squeez Q1 Body (+96 margin) | `{max_sq_q1['id']}` | {max_sq_q1['sq_q1_margin']} | {SQUEEZ_MAX_INPUT_TOKENS} | {SQUEEZ_MAX_INPUT_TOKENS - max_sq_q1['sq_q1_margin']} | PASS |",
        f"| Squeez Q2 Body (+96 margin) | `{max_sq_q2['id']}` | {max_sq_q2['sq_q2_margin']} | {SQUEEZ_MAX_INPUT_TOKENS} | {SQUEEZ_MAX_INPUT_TOKENS - max_sq_q2['sq_q2_margin']} | PASS |",
        f"| Reader Raw + Q1 (Qwen3 ChatML) | `{max_rd_q1['id']}` | {max_rd_q1['reader_raw_q1']} | {READER_MAX_INPUT_TOKENS} | {READER_MAX_INPUT_TOKENS - max_rd_q1['reader_raw_q1']} | PASS |",
        f"| Reader Raw + Q2 (Qwen3 ChatML) | `{max_rd_q2['id']}` | {max_rd_q2['reader_raw_q2']} | {READER_MAX_INPUT_TOKENS} | {READER_MAX_INPUT_TOKENS - max_rd_q2['reader_raw_q2']} | PASS |",
        "",
        "### Watchlist Items (`027`, `028`, `030`, `cf-004`, `inj-004`)",
        "",
        "| Item | Raw cl100k | Comp Qwen3 | Sq Gen+96 | Sq Q1+96 | Sq Q2+96 | Reader Raw+Q1 | Reader Raw+Q2 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    by_id = {str(r["id"]): r for r in budget_rows}
    for wid in watch_ids:
        r = by_id[wid]
        md.append(
            f"| `{wid}` | {r['raw_cl100k']} | {r['comp_qwen3']} | {r['sq_gen_margin']} | {r['sq_q1_margin']} | {r['sq_q2_margin']} | {r['reader_raw_q1']} | {r['reader_raw_q2']} |"
        )

    md.extend([
        "",
        "## Pre-Registered Disclosures",
        "",
        "- `squeez_full_render_verified`: `false` (body + 96-token framing margin verified; exact official Squeez wrapper render verified in Day 8 before Track B inference).",
        "- `reader_primary_qwen25_tokenizer_verified`: `false` (Reader budget currently checked against Qwen3 tokenizer with >4,300 tokens headroom; primary `qwen2.5-coder:14b` native check scheduled for Day 8).",
        "- `runtime_truncation_count`: `null` (pre-inference; no model executed).",
        "- `layer1_tuple_scope`: frozen `compactor.facts.score_fact_tuples` checks same-line co-occurrence only (`38/38` applicable, `2` N/A); cross-line bindings are evaluated via Layer 2 Q2.",
        "- `natural_fail_composition`: 5 natural FAILs in R1.1 consist of 4 strict lint policy failures (`025, 026, 029, 030`) and 1 historical patch applicability check (`014`, `git apply --check`).",
    ])
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")

    gold_manifest = {
        "schema_version": 2,
        "gate": "B1.1",
        "frozen_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds"),
        "zero_model_inference": True,
        "previous_gate_b_commit": "c4ab7b13cc95fe2881dd99db5c0ab9486660f339",
        "previous_gate_b_manifest_sha256": "4ad9604d4064a0652a4b25366b8ab372d0f3bae5adbf5d8db8591817d62678f3",
        "amendment_003": {"path": "eval/amendments/AMENDMENT-003.md", "sha256": _sha256_file(amend3_path)},
        "gate_a_r1_1_inputs_sha256": r1_1_m["r1_1_artifacts"]["inputs"]["sha256"],
        "gate_a_r1_1_manifest_sha256": _sha256_file(ROOT / "eval" / "fresh30_manifest_r1_1.json"),
        "artifacts": {
            rel: {"path": rel, "sha256": _sha256_file(ROOT / rel)}
            for rel in (
                "data/fresh30.r1_1.gold.jsonl",
                "data/derived_cf_6.inputs.jsonl",
                "data/derived_cf_6.gold.jsonl",
                "data/derived_injection_4.inputs.jsonl",
                "data/derived_injection_4.gold.jsonl",
                "eval/gold_validation_report.md",
            )
        },
        "tooling_sha256": {
            rel: _sha256_file(ROOT / rel)
            for rel in (
                "eval/gold_grader.py",
                "eval/fresh30_protocol.py",
                "scripts/build_fresh30_gold.py",
                "scripts/validate_fresh30_gold.py",
                "scripts/collect_fresh30_r1_pool.py",
                "scripts/select_fresh30_r1.py",
            )
        },
        "tokenizers_sha256": {
            "qwen3_tokenizer_json": _sha256_file(q3_tok),
            "squeez_tokenizer_json": _sha256_file(sq_tok),
        },
        "quotas": {
            "fresh30_count": len(main_pairs),
            "cf6_count": len(cf_pairs),
            "cf6_q2_same_as_parent": cf_q2_same,
            "cf6_q2_additional": len(cf_pairs) - cf_q2_same,
            "inj4_count": len(inj_pairs),
            "total_questions": len(all_questions),
            "q1_types": dict(q1_types),
            "q2_types": dict(q2_types),
            "q1_requires_raw_output": req_raw_q1,
            "q1_action_correct_positions": {str(k + 1): v for k, v in sorted(action_pos.items())},
            "q1_yes_no_balance": dict(yn_ct),
            "q1_blind_shortcut_max": blind_shortcut_max,
            "layer1_tuple_applicable_count": tuple_applicable,
            "layer1_tuple_na_ids": tuple_na_ids,
        },
        "budget_summary": {
            "compactor_native_verified": True,
            "squeez_body_tokenizer_verified": True,
            "squeez_full_render_verified": False,
            "reader_raw_qwen3_verified": True,
            "reader_primary_qwen25_tokenizer_verified": False,
            "estimated_over_budget_count": 0,
            "runtime_truncation_count": None,
            "max_compactor_qwen3": max_comp,
            "max_squeez_generic_margin": max_sq_gen,
            "max_squeez_q1_margin": max_sq_q1,
            "max_squeez_q2_margin": max_sq_q2,
            "max_reader_raw_q1": max_rd_q1,
            "max_reader_raw_q2": max_rd_q2,
        },
    }
    manifest_path.write_text(json.dumps(gold_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    print("GATE B1.1 VALIDATION: PASS (zero model inference)")
    print(f"Q1 balance: action_pos={dict(sorted(action_pos.items()))}, yes_no={dict(yn_ct)}, blind_shortcut_max={blind_shortcut_max}/30")
    print(f"Layer 1 raw: facts=40/40, tuples={tuple_applicable}/{tuple_applicable} applicable ({len(tuple_na_ids)} N/A) | Evidence=80/80 PASS")
    print(f"Max comp={max_comp['comp_qwen3']}/{COMPACTOR_MAX_INPUT_TOKENS} ({max_comp['id']}) | "
          f"SqGen={max_sq_gen['sq_gen_margin']}/{SQUEEZ_MAX_INPUT_TOKENS} | "
          f"SqQ1={max_sq_q1['sq_q1_margin']}/{SQUEEZ_MAX_INPUT_TOKENS} | "
          f"SqQ2={max_sq_q2['sq_q2_margin']}/{SQUEEZ_MAX_INPUT_TOKENS} | "
          f"RdQ1={max_rd_q1['reader_raw_q1']}/{READER_MAX_INPUT_TOKENS} | "
          f"RdQ2={max_rd_q2['reader_raw_q2']}/{READER_MAX_INPUT_TOKENS}")
    print(f"Gold manifest SHA-256: {_sha256_file(manifest_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
