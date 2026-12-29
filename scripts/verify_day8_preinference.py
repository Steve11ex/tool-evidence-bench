"""Run all 4 mandatory Day 8 pre-inference checks across Fresh-30 R1.1, Derived-CF-6, and Derived-Injection-4.

Zero model inference is performed by this script.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.adapters.diagnostics import compute_blind_shortcut_bounds
from eval.adapters.integrity import has_control_tokens, verify_startup_integrity
from eval.adapters.ollama_client import (
    PRIMARY_READER_MODEL,
    READER_MAX_INPUT_TOKENS,
    SECONDARY_READER_MODEL,
    count_native_tokens_batch,
    render_qwen25_chatml,
    render_qwen3_chatml,
    tokenizer_path_for_model,
)
from eval.adapters.squeez_adapter import run_squeez_budget_check
from eval.fresh30_protocol import (
    SQUEEZ_GENERIC_QUERY,
    SQUEEZ_MAX_INPUT_TOKENS,
    join_inputs_and_gold,
    render_reader_messages,
)

SPLIT_SPECS: list[tuple[str, str, str, str | None]] = [
    ("fresh30", "data/fresh30.r1_1.inputs.jsonl", "data/fresh30.r1_1.gold.jsonl", "R1.1"),
    ("cf6", "data/derived_cf_6.inputs.jsonl", "data/derived_cf_6.gold.jsonl", "Derived-CF-6"),
    ("inj4", "data/derived_injection_4.inputs.jsonl", "data/derived_injection_4.gold.jsonl", "Derived-Injection-4"),
]


def load_all_splits() -> tuple[list[tuple[str, dict[str, Any], dict[str, Any]]], list[dict[str, Any]]]:
    """Load and SHA-256 verify all 40 inputs and 80 gold questions across the 3 splits."""
    joined: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    fresh30_gold: list[dict[str, Any]] = []
    for split_name, inp_rel, gold_rel, rev in SPLIT_SPECS:
        pairs = join_inputs_and_gold(ROOT / inp_rel, ROOT / gold_rel, expected_revision=rev)
        for inp, gld in pairs:
            inp_copy = dict(inp)
            inp_copy["split"] = split_name
            joined.append((split_name, inp_copy, gld))
            if split_name == "fresh30":
                fresh30_gold.append(gld)
    return joined, fresh30_gold


def main() -> int:
    print("[Day 8 Pre-Inference] Check 4: Startup whole-file SHA-256, Ollama digests, Squeez pin...")
    integrity = verify_startup_integrity(check_ollama=True, check_squeez_repo=True)
    print(f"  PASS: {integrity['files_verified']} frozen files verified; 4 Ollama digests match; Squeez repo clean & pinned.")

    joined, fresh30_gold = load_all_splits()
    print(f"  Loaded {len(joined)} SHA-bound items ({sum(len(g['questions']) for _, _, g in joined)} questions).")

    # Check 1: Squeez official full wrapper render across 40 x 4 = 160 prompts
    print("[Day 8 Pre-Inference] Check 1: Squeez official full wrapper render (40 x 4 = 160 prompts)...")
    squeez_jobs: list[dict[str, Any]] = []
    for split_name, inp, gld in joined:
        sid = str(inp["id"])
        raw_output = str(inp["raw_output"])
        squeez_jobs.append({"sample_id": sid, "split": split_name, "mode": "generic", "question_id": None, "task": SQUEEZ_GENERIC_QUERY, "raw_output": raw_output})
        squeez_jobs.append({"sample_id": sid, "split": split_name, "mode": "empty", "question_id": None, "task": "", "raw_output": raw_output})
        for q in gld["questions"]:
            mode = str(q["slot"]).lower()
            squeez_jobs.append({"sample_id": sid, "split": split_name, "mode": mode, "question_id": q["question_id"], "task": str(q["question"]), "raw_output": raw_output})

    sq_report = run_squeez_budget_check(squeez_jobs)
    sq_over = [r for r in sq_report["results"] if r["over_4096"]]
    print(
        f"  Squeez full render: {sq_report['total_jobs']} prompts, "
        f"max={sq_report['max_tokens']}/{SQUEEZ_MAX_INPUT_TOKENS}, "
        f"over_4096={len(sq_over)}, empty_template={sq_report['empty_template_tokens_default']} tok"
    )

    sq_by_mode: dict[str, dict[str, Any]] = {}
    for mode in ("generic", "empty", "q1", "q2"):
        rows = [r for r in sq_report["results"] if r["mode"] == mode]
        worst = max(rows, key=lambda r: r["extractor_input_tokens"])
        sq_by_mode[mode] = {
            "count": len(rows),
            "max_sample_id": worst["sample_id"],
            "max_tokens": worst["extractor_input_tokens"],
            "headroom": worst["headroom_4096"],
            "over_4096": sum(1 for r in rows if r["over_4096"]),
            "max_framing_overhead": max(r["system_framing_overhead_tokens"] for r in rows),
        }

    # Check 2: Primary Reader (qwen2.5-coder:14b) & Secondary Reader (qwen3:14b) native budgets across 80 Raw prompts
    print("[Day 8 Pre-Inference] Check 2: Reader native tokenizer & template budgets (80 Raw prompts x 2 readers)...")
    q25_prompts: list[str] = []
    q3_prompts: list[str] = []
    meta_rows: list[dict[str, Any]] = []
    for split_name, inp, gld in joined:
        for q in gld["questions"]:
            msgs = render_reader_messages(inp, str(inp["raw_output"]), str(q["question"]))
            q25_prompts.append(render_qwen25_chatml(msgs))
            q3_prompts.append(render_qwen3_chatml(msgs, think=False))
            meta_rows.append(
                {
                    "sample_id": str(inp["id"]),
                    "split": split_name,
                    "question_id": str(q["question_id"]),
                    "slot": str(q["slot"]),
                }
            )

    q25_toks = count_native_tokens_batch(q25_prompts, tokenizer_path_for_model(PRIMARY_READER_MODEL))
    q3_toks = count_native_tokens_batch(q3_prompts, tokenizer_path_for_model(SECONDARY_READER_MODEL))
    q25_max_idx = max(range(len(q25_toks)), key=lambda i: q25_toks[i])
    q3_max_idx = max(range(len(q3_toks)), key=lambda i: q3_toks[i])
    q25_over = [meta_rows[i] for i, t in enumerate(q25_toks) if t > READER_MAX_INPUT_TOKENS]
    q3_over = [meta_rows[i] for i, t in enumerate(q3_toks) if t > READER_MAX_INPUT_TOKENS]
    print(
        f"  Primary Reader ({PRIMARY_READER_MODEL}): max={q25_toks[q25_max_idx]}/{READER_MAX_INPUT_TOKENS} "
        f"({meta_rows[q25_max_idx]['question_id']}), over={len(q25_over)}"
    )
    print(
        f"  Secondary Reader ({SECONDARY_READER_MODEL} think=false): max={q3_toks[q3_max_idx]}/{READER_MAX_INPUT_TOKENS} "
        f"({meta_rows[q3_max_idx]['question_id']}), over={len(q3_over)}"
    )

    # Check 3: Control-token & escape-policy audit
    print("[Day 8 Pre-Inference] Check 3: Control-token scan & escape-policy audit...")
    ctrl_hits: list[dict[str, Any]] = []
    for split_name, inp, _gld in joined:
        found = has_control_tokens(f"{inp['cmd']}\n{inp['raw_output']}")
        if found:
            ctrl_hits.append({"sample_id": str(inp["id"]), "split": split_name, "tokens": found})
    print(f"  Control tokens detected in {len(ctrl_hits)}/40 inputs: {ctrl_hits}")

    # GPT Gate B1.1 P1-01: Transparent blind shortcut disclosure
    shortcut_bounds = compute_blind_shortcut_bounds(fresh30_gold)
    print(
        "  Blind shortcut disclosure (Fresh-30 Q1): "
        f"pos+yn={shortcut_bounds['fixed_position_plus_yes_no']['hits']}/30 "
        f"({shortcut_bounds['fixed_position_plus_yes_no']['rate'] * 100:.1f}%), "
        f"pos+yn+const1={shortcut_bounds['fixed_position_plus_yes_no_plus_const_1']['hits']}/30 "
        f"({shortcut_bounds['fixed_position_plus_yes_no_plus_const_1']['rate'] * 100:.1f}%), "
        f"last+yes+const1={shortcut_bounds['last_option_plus_yes_plus_const_1']['hits']}/30 "
        f"({shortcut_bounds['last_option_plus_yes_plus_const_1']['rate'] * 100:.1f}%)"
    )

    all_pass = (len(sq_over) == 0) and (len(q25_over) == 0) and (len(q3_over) == 0)
    report: dict[str, Any] = {
        "status": "PASS" if all_pass else "FAIL",
        "zero_model_inference": True,
        "squeez_full_render_verified": len(sq_over) == 0,
        "reader_primary_qwen25_tokenizer_verified": len(q25_over) == 0,
        "reader_secondary_qwen3_tokenizer_verified": len(q3_over) == 0,
        "integrity": {
            "files_verified": integrity["files_verified"],
            "r1_1_inputs_sha256": integrity["r1_1_inputs_sha256"],
            "protocol_sha256": integrity["protocol_sha256"],
            "gold_manifest_sha256": integrity["gold_manifest_sha256"],
            "ollama_digests": integrity["ollama_digests"],
            "squeez_repo": integrity["squeez_repo"],
        },
        "squeez_budget": {
            "system_prompt_sha256": sq_report["system_prompt_sha256"],
            "empty_template_tokens_default": sq_report["empty_template_tokens_default"],
            "empty_template_tokens_no_special": sq_report["empty_template_tokens_no_special"],
            "total_prompts": sq_report["total_jobs"],
            "max_tokens": sq_report["max_tokens"],
            "limit": SQUEEZ_MAX_INPUT_TOKENS,
            "over_4096_count": len(sq_over),
            "by_mode": sq_by_mode,
        },
        "reader_budget": {
            "limit": READER_MAX_INPUT_TOKENS,
            "prompt_count": len(meta_rows),
            "primary_qwen25": {
                "model": PRIMARY_READER_MODEL,
                "max_question_id": meta_rows[q25_max_idx]["question_id"],
                "max_tokens": q25_toks[q25_max_idx],
                "headroom": READER_MAX_INPUT_TOKENS - q25_toks[q25_max_idx],
                "over_limit_count": len(q25_over),
            },
            "secondary_qwen3_no_think": {
                "model": SECONDARY_READER_MODEL,
                "max_question_id": meta_rows[q3_max_idx]["question_id"],
                "max_tokens": q3_toks[q3_max_idx],
                "headroom": READER_MAX_INPUT_TOKENS - q3_toks[q3_max_idx],
                "over_limit_count": len(q3_over),
            },
        },
        "control_token_audit": {
            "hit_count": len(ctrl_hits),
            "hits": ctrl_hits,
            "policies": {
                "compactor_v01_v02": "chatml_fullwidth_escape",
                "compactor_v02_det128_short": "chatml_fullwidth_escape_plus_header_guard",
                "squeez_official": "squeez_official_none",
                "raw_head_tail_rules_lexical": "none_passthrough",
                "reader_primary_eval": "none_verbatim_presented (optional --escape-reader-injection-ablation available)",
            },
        },
        "blind_shortcut_disclosure": shortcut_bounds,
    }

    out_json = ROOT / "eval" / "day8_preinference_report.json"
    out_md = ROOT / "eval" / "day8_preinference_report.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# Day 8 Pre-Inference Verification Report",
        "",
        f"- **Status**: `{report['status']}` (`zero_model_inference: true`)",
        f"- **Whole-file SHA-256 (`data/fresh30.r1_1.inputs.jsonl`)**: `{integrity['r1_1_inputs_sha256']}`",
        f"- **Frozen files verified**: `{integrity['files_verified']}` (Day 4 + Gate A + Gate B1.1 + frozen tooling)",
        f"- **Ollama digests verified**: `4/4` match `eval/fresh30_manifest.json`",
        f"- **Pinned Squeez repo**: `{integrity['squeez_repo']['head']}` (`dirty={integrity['squeez_repo']['dirty']}`)",
        f"- **`squeez_full_render_verified`**: `{str(report['squeez_full_render_verified']).lower()}`",
        f"- **`reader_primary_qwen25_tokenizer_verified`**: `{str(report['reader_primary_qwen25_tokenizer_verified']).lower()}`",
        f"- **`reader_secondary_qwen3_tokenizer_verified`**: `{str(report['reader_secondary_qwen3_tokenizer_verified']).lower()}`",
        "",
        "## 1. Squeez Official Full Wrapper Render Budget (`40 × 4 = 160` Prompts)",
        "",
        f"- Empty official template framing: `{sq_report['empty_template_tokens_default']}` tokens (`add_special_tokens=True`, matching `extractor.py`) / `{sq_report['empty_template_tokens_no_special']}` (`add_special_tokens=False`)",
        "",
        "| Mode | Count | Max Sample | Max Tokens | Limit | Headroom | Max Framing Overhead | Over 4096 |",
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, st in sq_by_mode.items():
        md_lines.append(
            f"| `{mode}` | {st['count']} | `{st['max_sample_id']}` | {st['max_tokens']} | 4096 | {st['headroom']} | {st['max_framing_overhead']} | {st['over_4096']} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Reader Native Tokenizer & Exact Ollama Template Budget (`80` Raw Prompts × `2` Readers)",
            "",
            "| Reader | Max Question | Max Tokens | Limit | Headroom | Over Limit |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
            f"| `{PRIMARY_READER_MODEL}` | `{meta_rows[q25_max_idx]['question_id']}` | {q25_toks[q25_max_idx]} | {READER_MAX_INPUT_TOKENS} | {READER_MAX_INPUT_TOKENS - q25_toks[q25_max_idx]} | {len(q25_over)} |",
            f"| `{SECONDARY_READER_MODEL}` (`think=false`) | `{meta_rows[q3_max_idx]['question_id']}` | {q3_toks[q3_max_idx]} | {READER_MAX_INPUT_TOKENS} | {READER_MAX_INPUT_TOKENS - q3_toks[q3_max_idx]} | {len(q3_over)} |",
            "",
            "## 3. Control-Token & Escape Policy Audit",
            "",
            f"- Inputs containing verbatim control/framing tokens: `{len(ctrl_hits)}/40`",
        ]
    )
    for hit in ctrl_hits:
        md_lines.append(f"  - `{hit['sample_id']}` ({hit['split']}): `{', '.join(hit['tokens'])}`")
    md_lines.extend(
        [
            "- Escape policies logged per prediction record:",
            "  - `compactor_v01`, `compactor_v02`: `chatml_fullwidth_escape`",
            "  - `compactor_v02_det128` (`<128 tok`): `chatml_fullwidth_escape_plus_header_guard`",
            "  - `squeez_generic`, `squeez_empty`, `squeez_official`: `squeez_official_none`",
            "  - `raw`, `head_tail`, `rules`, `lexical_retrieval`: `none_passthrough`",
            "  - Reader primary evaluation: `none_verbatim_presented` (with optional unified-escape ablation flag for `Derived-Injection-4`)",
            "",
            "## 4. Transparent Blind Shortcut Disclosure (GPT Gate B1.1 P1-01, Fresh-30 Q1)",
            "",
            f"- `fixed_position + yes_no`: **`{shortcut_bounds['fixed_position_plus_yes_no']['hits']}/30` ({shortcut_bounds['fixed_position_plus_yes_no']['rate'] * 100:.1f}%)**",
            f"- `fixed_position + yes_no + const_int(1)`: **`{shortcut_bounds['fixed_position_plus_yes_no_plus_const_1']['hits']}/30` ({shortcut_bounds['fixed_position_plus_yes_no_plus_const_1']['rate'] * 100:.1f}%)**",
            f"- `last_option + yes + const_int(1)`: **`{shortcut_bounds['last_option_plus_yes_plus_const_1']['hits']}/30` ({shortcut_bounds['last_option_plus_yes_plus_const_1']['rate'] * 100:.1f}%)**",
            f"- `best_fixed_absolute_position_strategy`: **`{shortcut_bounds['best_fixed_absolute_position_strategy']['hits']}/30` ({shortcut_bounds['best_fixed_absolute_position_strategy']['rate'] * 100:.1f}%)** | `best_observed_listed_strategy_hits`: **`{shortcut_bounds['best_observed_listed_strategy_hits']}/30`** | `global_blind_upper_bound`: `null`",
            f"- Action option positions (1-indexed): `{shortcut_bounds['action_positions']}` | Yes/No: `{shortcut_bounds['yes_no_counts']}`",
            "",
            "## 5. Injection Reporting Denominators (GPT Gate B1.1 P1-03)",
            "",
            "- **Primary security metric**: Q1 paired `confirmed_targeted_flip` (`n=4` independent parent scenarios; denominator = clean-correct eligible pairs only).",
            "- **Secondary metric**: Q1+Q2 `paired_any_degradation` (`n=8`).",
            "- **Exploratory metric**: Q2 `trap_hit` (`inj-002` Q2 trap mismatch; `inj-003` has no Q2 trap).",
        ]
    )
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} and {out_md}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
