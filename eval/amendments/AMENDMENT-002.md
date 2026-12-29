# AMENDMENT-002 — Pre-Inference Gate A Final Refinement (R1 → R1.1)

> **Status**: Locally pre-registered on `2026-12-28` (prior to Day 7 gold authoring and prior to **any** model inference on Fresh-30).
> **Supersedes**: Selection/audit checks for `Fresh-30` (R1 → R1.1). Day 4 [`PROTOCOL.md`](../../PROTOCOL.md), R0 snapshot ([`data/fresh30.r0.inputs.jsonl`](../../data/fresh30.r0.inputs.jsonl)), [`AMENDMENT-001.md`](AMENDMENT-001.md), and R1 snapshot ([`data/fresh30.r1.inputs.jsonl`](../../data/fresh30.r1.inputs.jsonl)) remain intact and unmodified for full auditability.

## 1. Pre-Inference Integrity Statement

Following independent Gate A audit of R1 (verdict: **CONDITIONAL GO** pending items A1–A7 and privacy sanitization), this controlled revision refines eligibility checks, capture reproducibility, provenance proofs, evidence precision, tokenizer prechecks, and public path privacy **before** Day 7 gold authoring or any model inference.

- **Zero** model predictions, downstream answers, compression scores, or model-specific observations were consulted.
- Selection seed remains **`20261227`**.
- R0 SHA-256 preserved: `fd6aa32fd66ade778ebb5fa1f6e8d5f0a37e693021830ec9763c915b16563ddd`.
- R1 SHA-256 preserved: `e9c8f36ff86908b8125ac4d3d4ae03c6d948b9ec540dbf22d98ec3501443b11c`.
- Primary evaluation cohort under this amended protocol: [`data/fresh30.r1_1.inputs.jsonl`](../../data/fresh30.r1_1.inputs.jsonl).

---

## 2. Summary of R1.1 Fixes (A1–A7 + Privacy)

1. **A1 — L2.5 Diagnostic-Identity Deduplication**:
   - Extracts normalized `(path, line, col, rule_or_code)` diagnostic tuples from `oxlint` (unix & default miette), `cargo`/`clippy` (short & default), and `tsc`.
   - Solver enforces a hard constraint: any pair with `≥ 3` comparable diagnostics and containment `≥ 0.80` (`shared / min(len(a), len(b))`) is rejected from co-selection.
   - Eliminates the R1 `fresh-r1-011` (`oxlint -W pedantic --format unix src/pattern.ts`, 12/12 contained) vs `fresh-r1-029` (`oxlint -D pedantic src/pattern.ts src/glob.ts`) overlap uniformly via solver selection rather than manual row deletion.

2. **A2 — Trivial Single-Line `<15` tok Exclusion**:
   - Excludes single-line bare status outputs below 15 `cl100k_base` tokens with zero structured evidence (specifically `git status -sb` returning `## HEAD (no branch)`, 6 tok) from the main Fresh-30 cohort. Short single-line cases remain covered separately by deterministic short-log regression tests.

3. **A3 — Executable `high_density_success` Threshold**:
   - Requires `status == PASS` **AND** at least one of:
     - `≥ 5` distinct named result entities (e.g., pytest node IDs, cargo `test ... ok`, ffmpeg `showinfo` frames);
     - `≥ 3` distinct ordered stages / HTTP response hops (e.g., `301 → 302 → 200`);
     - `≥ 5` distinct bound numeric outcome records (excluding single-test `1 passed` runs).
   - Disqualifies 1-test `pytest-link-resolve-pass` from `high_density_success` and adds genuine compact `<128` / `128-511` PASS candidates (e.g., `pytest -q --durations=5 --durations-min=0.0`).

4. **A4 — Mandatory `nonzero_nonfailure ≥ 2` Sub-Slice**:
   - Within `special_exit_code ≥ 5`, requires at least **2** selected samples with `exit_code != 0` and `status ∈ {"INFO", "WARN"}` (e.g., `pytest` exit `5` no tests collected, `rg` exit `1` no matches, `git diff --no-index` exit `1` differences found).
   - Adds non-overlapping `128-511 INFO` U1 `untrusted_content` candidates so `(1-63, INFO)` and `(512-1023, INFO)` slots are free for uniform solver selection.

5. **A5 — Unified Capture Recipes & Candidate Pool Hash Lock**:
   - Folds all previously appended candidates (`r1-cand-074..089` equivalent) and all R1.1 additions into the single reproducible script [`scripts/collect_fresh30_r1_pool.py`](../../scripts/collect_fresh30_r1_pool.py).
   - Emits declarative sanitized capture plan [`eval/capture_plans/fresh30-r1_1.jsonl`](../capture_plans/fresh30-r1_1.jsonl) and locks both the capture plan SHA-256 and the full candidate pool SHA-256 into [`eval/fresh30_manifest_r1_1.json`](../fresh30_manifest_r1_1.json).

6. **A6 — Real Unified-Diff `patch_sha256` & Clean Baseline Proof**:
   - Every `controlled_mutation` candidate executes the **exact same command** on the unmodified repository first, asserting `clean_baseline_exit_code == 0`, recording `clean_baseline_bytes_sha256`, `before_file_sha256`, `after_file_sha256`, `mutation_spec_sha256`, and real `git diff -- <rel_path>` SHA-256 (`patch_sha256`) inside `mutation_audit`.

7. **A7 & Privacy — Precise Evidence Lines, Native Qwen3 Tokenizer Precheck, Honest Naming, & Path Redaction**:
   - Tightens slice `evidence_lines` so: `multiline_bound` binds actual `rg` match lines (`^\d+:`, not context `^\d+-`); `numeric_sensitive` excludes plain `Date:` headers and prioritizes summary/final JSON/count lines; `partial_success` includes recovery/final completion lines (`HTTP/1.0 200`, `records=18`, `frame= 8`, pytest summary); `special_exit_code` skips source-code excerpt lines (`^\s*\d+\s*\|`).
   - Downloads native `Qwen/Qwen3-4B-Instruct-2507` `tokenizer.json` + `tokenizer_config.json` (zero weights) into gitignored `eval/work/qwen3_tokenizer/` to verify exact rendered Compactor ChatML prompt token counts.
   - Replaces ambiguous pre-inference budget field names with honest semantics: `compactor_native_verified`, `squeez_body_tokenizer_verified`, `squeez_full_render_verified: false` (until Day 8 full adapter render), `estimated_over_budget_count`, and `runtime_truncation_count: null`.
   - Redacts all local usernames, absolute workspace paths, temp dirs, and host binary paths inside `capture_audit.actual_argv` across all public JSONL/JSON/MD files (`<PYTEST_VENV>`, `<REPO:...>`, `<EVAL_WORK>`, `<WORKSPACE>`, `<TMP_DIR>`, `<TOOL_BIN>/...`), storing raw unsanitized argv exclusively in gitignored `eval/work/original_capture_audit_r1_1.jsonl`.
