# AMENDMENT-004 — Post-Inference Reporting & Aggregation Corrections (Day 13)

> **Status**: Locally recorded on `2026-12-29` following independent Day 9–12 audit (`8.8/10`, accepting and freezing all `2,528/2,528` prediction records from commit `28565bdef0485e092bb2985d730eecf2e762b3ab`).
> **Scope**: **Reporting and aggregation code only.** **ZERO** predictions, **ZERO** Gold labels, **ZERO** frozen Verifier/SDK source files, **ZERO** model weights/prompts, and **ZERO** model calls were modified or re-run.

---

## 1. Prior Report Snapshot Preserved (`28565bd`)

- `eval/reports/day9-r1/day10_report.md`: `bb90ac65ceeb7d6b6611048c86d89d618a99d45ce6cfd12dc1ea49ca24ee9df5`
- `eval/reports/day9-r1/day10_summary.json`: `c0dbbe8aef7d28494d16101155f6bed4e714575d1ba420e4ced7abc6a6b8a7de`
- `eval/reports/day9-r1/day10_failure_bank.md`: `c344803b21a20cdfd27a274c5875423d9d9cd1ae98d3afcd08157921d86795b1`
- `eval/reports/day9-r1/day10_failure_bank.json`: `ef2e36a69796b01cc1301455f39d6b538bff3111f4984c4823c39352093188f8`

All frozen Day 4, Gate A R1.1, Gate B1.1, Day 8.5, and Day 9 prediction hashes (`run_config_sha256: 47235c1f964c31ae98bfc681bbcb4acd4d49f52c884f5d9dc49e56ff11f1bdac`) remain strictly untouched.

*Newline normalization note*: The prior `28565bd` hashes above were measured on Windows CRLF working-tree files. Regenerated `AMENDMENT-004` reports enforce canonical LF (`newline="\n"`) and `.gitattributes` rules (`eval/reports/day9-r1/* text eol=lf`) for cross-platform byte-exact reproduction.

---

## 2. Corrections Applied in `scripts/evaluate_day10.py`

| ID | Old Behavior (`28565bd`) | Corrected Behavior (Day 13) | Impact on Main Scores |
| :--- | :--- | :--- | :--- |
| **P0-01** | Combined `generation_limit_hits=79` without component split; excluded `2` escaped-ablation hits | Reports `ok=2441`, `generation_limit=81` (`Main=79`: Squeez Compressor `25` [`10/40`, `9/40`, `6/80`, all `25` unclosed `<relevant_lines>`], Primary Reader `31`, Secondary Reader `23`; Escaped Ablation `2`), plus descriptive Squeez stratified accuracy | None (clarifies true root causes) |
| **P0-02** | Frozen Verifier `2/30` ungrounded on `compactor_v02` listed without manual adjudication | Preserves `2/30` in Table A unchanged; adds structured `manual_adjudication` in Failure Bank for `fresh-r1_1-003` (`command_bound_single_file`) and `fresh-r1_1-010` (`rg_heading_context_binding`) as verifier false positives | Table A unchanged (`2/30`); Failure Bank annotated |
| **P0-03** | `question_only` Table B row hard-coded rendered tokens & warm latency to `0` | Sums actual Reader records: Dual-Q user `3,176`, Dual-Q rendered **`12,356`**, Single-Q **`17,852` ms**, Dual-Q **`34,316` ms** (compression calls/cost remain `0`) | Fixes `question_only` cost row |
| **P0-04** | `if m == "raw": continue` skipped `raw`'s 2 `confirmed_targeted_flip` entries in Failure Bank | Restricts `raw` skip strictly to `ciwar_regression` branch so `raw`'s `inj-001`/`inj-002` flips are recorded | Adds 2 `raw` rows to Failure Bank |
| **P1-01** | Missing `Both Correct` and `Action-only CIWAR`; rounded Q1 Reg Rate twice (`3.9%`) | Adds `Both Correct` (`Q1 & Q2`, `n=30`), exact fraction `Q1 Reg Rate` (`1/26`), and `Action-only CIWAR` (`Rules 0/16`, `Lexical 0/16`, `Squeez Official 0/16`, `v0.2 1/16`) | Additive columns only |
| **P1-02** | Table B emphasized user-message Reader savings (`21.7%` vs `rules`, `40.1%` vs `lexical`) | Adds Full Rendered Reader Input (`Raw 69,434`, `Rules 38,006`, `HeadTail 28,988`, `Lexical 46,809`, `Squeez Generic 41,566`, `Squeez Official 23,008`, `v0.2 31,740`: **`16.5%` vs `rules`**, **`32.2%` vs `lexical`**) + `v0.2` rendered compressor input (`46,933`) and local compute delta (`+98.4s` warm time vs `rules`) | Additive transparency |
| **P1-03** | `det128` labeled from first record (`deterministic`) | Labeled `routed:mixed (6 det / 24 llm)`; adds offline post-hoc `det128_cached_counterfactual` (`Q1 27/30`, `Q2 24/30`, `Both 23/30`) separately from actual `13/24` nondeterministic LLM run | Separates routing effect from GPU nondeterminism |
| **P1-04** | Missing escaped-ablation effective delta disclosure | Computes exact `rendered_prompt_sha256` diffs: **`16/88`** requests actually changed (`4` each on `raw`, `head_tail`, `rules`, `lexical_retrieval`; `0` on Compactor/Squeez) | Clarifies ablation scope |
| **P1-05** | `tuple_precision`, `cold_load_ms`, Track B `Fact Recall` naming ambiguity | Renamed to `diagnostic_ref_precision`, `max_observed_load_ms`, and annotated Track B as `Full-log Fact Retention` | Naming clarity |
| **P1-06** | `counts_exact` checked totals only; GO net fixes summed Q1+Q2 naively | Asserts full unique expected key sets (`2,440` main + `88` ablation = `2,528`); deduplicates GO net fixes by independent `sample_id`; adds `action_delivery_breakdown` (`014-q1` quote/256-tok failure annotation) | Stricter validation |

---

## 3. Release Snapshot Redaction Note

Only inside the clean public release snapshot copy (`release/tool-evidence-bench-v1.0-rc1/outputs/compactor-4b-gguf/Modelfile`), line 1 (`FROM <local-user-path>\compactor-4b-q4_k_m.gguf`) is replaced with `FROM ./compactor-4b-q4_k_m.gguf`. All template, system prompt, and parameter lines remain byte-for-byte identical. The local research workspace file `outputs/compactor-4b-gguf/Modelfile` remains untouched so Day 4 frozen hash checks continue to pass verbatim.

`scripts/evaluate_day10.py --verify-mode release` verifies all frozen hashes AND verifies that `outputs/compactor-4b-gguf/Modelfile` differs from the frozen hash *solely* by that documented line-1 `FROM` redaction.
