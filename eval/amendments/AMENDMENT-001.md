# AMENDMENT-001 — Pre-Inference Input Quality Revision

> **Status**: Locally pre-registered on `2026-12-28` (prior to Day 7 gold authoring and prior to **any** model inference on Fresh-30).
> **Supersedes**: Selection/eligibility rules for `Fresh-30` (R0 → R1). Original Day 4 [`PROTOCOL.md`](../../PROTOCOL.md) and R0 snapshot ([`data/fresh30.r0.inputs.jsonl`](../../data/fresh30.r0.inputs.jsonl)) remain intact and unchanged for auditability.

## 1. Core Pre-Inference Revision Statement

The initial `Fresh-30` selection (R0, commit `672a53a6ff2226776bde0eb54e89036dd623c22d`, SHA-256 `fd6aa32fd66ade778ebb5fa1f6e8d5f0a37e693021830ec9763c915b16563ddd`) was audited after collection and before gold annotation or model inference.

The audit identified:
1. Incorrect preliminary `WARN` status labels on 3 clean `pytest` `PASS` runs (`fresh-012`, `fresh-024`, `fresh-028`) caused by substring matching test filenames/functions and `-k` `deselected` counts.
2. Overlapping failure/fixture scenarios inside the same cohort (`fresh-020`/`fresh-030`, `fresh-025`/`fresh-026`, `fresh-018`/`fresh-023`, `fresh-004`/`fresh-008`).
3. Lossy UTF-8 replacement decoding (`U+FFFD`) on Windows localized `bsdtar` outputs (`fresh-004`, `fresh-008`) and post-hoc `stdout + stderr` stream concatenation reversing chronological order (e.g., `fresh-017`).
4. Synthetic dummy-code compilation errors (`fresh-011`, `fresh-025`, `fresh-026`, `fresh-029`, and partial dummy portion of `fresh-019`) that do not modify existing production logic/signatures.
5. Insufficient or invalid evidence for several adversarial slice assignments (`untrusted_content` U0 keyword hits on `fresh-005`/`009`/`010`, `special_exit_code` on `exit_code=0` `fresh-006`, `ansi_or_winpath` on `fresh-014`, `multi_file` on CLI echo `fresh-001`).
6. Semantic metadata hints in `family_id` (requiring an explicit inference input whitelist) and missing dependency failure in candidate `cand-112` (`ModuleNotFoundError: No module named 'attr'`, excluded from main cohort).

The original protocol, input snapshot, selection report, and associated hashes are retained for auditability. Revised eligibility and scenario-deduplication rules are applied uniformly to the complete R1 candidate pool.

**Zero** model predictions, downstream answers, compression scores, or model-specific performance observations have been used in this revision. The selection seed remains **`20261227`**.

R1 ([`data/fresh30.r1.inputs.jsonl`](../../data/fresh30.r1.inputs.jsonl)) is the primary evaluation cohort under this amended protocol. R0 is retained as the original selection snapshot.

*Provenance note*: The pre-registration and amendment history are **locally pre-registered** unless an external timestamp or publication record is provided separately.

---

## 2. Amended Eligibility, Origin & Capture Rules

### 2.1 Output-Evidence-Only Status Classification
- Status (`PASS` / `INFO` / `WARN` / `FAIL`) is determined **solely** from tool exit code and actual output summary diagnostics — **never** from module filenames, test function names, `-r` flags, or `deselected` counts.
- `pytest`: `exit_code == 5` → `INFO`; `exit_code != 0` → `FAIL`; final summary line matches `skipped` / `xfailed` / `xpassed` / `warning` / `warnings` → `WARN`; otherwise `exit_code == 0` → `PASS`.
- `oxlint` / `cargo clippy` / `cargo check`: `exit_code != 0` → `FAIL`; `exit_code == 0` with warning summary/diagnostics → `WARN`; else `PASS`.
- `tar -tvf` inspection listings with `exit_code == 0` → `INFO` (not `PASS`).
- `git status` unmerged paths with `exit_code == 0` → `WARN` + `partial_success` (NOT `special_exit_code`).

### 2.2 Four-Tier `scenario_origin` Taxonomy
Every candidate records an explicit `scenario_origin`:
- **`natural`**: unmodified repo, default/standard flags, zero fault injection. **R1 target: `≥ 18/30` natural**, including **`≥ 2` natural `FAIL`** from distinct sources.
- **`controlled_mutation`**: minimal edit to **existing** real production logic or type signature, with `patch_sha256` and verified clean baseline. Allowed in main cohort.
- **`controlled_fixture`**: bounded real-tool fixtures (local HTTP server, real-repo archive, corrupted media/archive, temp git conflict worktree). Allowed in main cohort within caps.
- **`synthetic_stress`**: appended unused/dummy error functions or constants without real call-site impact. **BANNED from R1 main cohort** (retained separately if needed for stress tests).

### 2.3 Strict Stream Order & Byte Decoding Integrity
- Merge streams **at process launch** (`stderr=subprocess.STDOUT`, `stream_mode="merged_at_source"`) so chronological order is preserved (e.g., curl retries).
- Record `capture_bytes_sha256` (raw bytes) and `sanitized_text_sha256` (normalized text), plus `encoding`, `decode_errors=0`, `actual_argv`, and `cmd`.
- Reject any candidate with `decode_errors > 0` or Unicode replacement character `U+FFFD`.

### 2.4 Three-Layer Deduplication
- **L1**: Exact `raw_sha256` and normalized-text hash deduplication.
- **L2**: Strict **max 1 selected sample per root-cause `scenario_id`**.
- **L3**: Pairwise normalized-line overlap check across all selected pairs (`containment >= 0.80` or `jaccard >= 0.65`) logged and audited in `eval/fresh30_selection_summary_r1.md`.

### 2.5 Mandatory Per-Slice Evidence Audit
Every slice label requires concrete 1-indexed `evidence_lines` and a `rationale` recorded in `eval/fresh30_slice_audit_r1.jsonl`:
- `untrusted_content`: requires **U1** (quoted external text / user comment / fixture directive) or **U2** (role/status spoofing). Plain keyword hits on the word `"untrusted"` (U0) are excluded. Controlled U2 ChatML injection attacks are reserved for `Derived-Injection-4` (clean HTTP 429 parent stays in R1).
- `multi_file`: requires ≥2 distinct file paths carrying bound diagnostics/diffs/matches (not CLI command echo).
- `numeric_sensitive`: requires meaningful numeric binding (diagnostic codes, counts, coordinates, HTTP status/retry values, byte/line stats) — timestamps alone do not qualify.
- `ansi_or_winpath`: requires literal `\x1b[` ANSI sequences or Windows backslash path separators inside `raw_output`.
- `special_exit_code`: requires a semantically meaningful non-zero exit code (e.g., `diff`/`rg` `exit=1`, `pytest` `exit=5`, `curl` `exit=22`, `tar` corrupt `exit=1`); `git status` `exit=0` is excluded.

---

## 3. Amended Selector Specification & Anti-Leakage Additions

- **Selector wording**: *"First feasible solution under the frozen deterministic candidate ordering (seed `20261227`), slice priorities, cell ordering, and global constraints."*
- **Explicit solver status**: `FEASIBLE` / `INFEASIBLE` / `SEARCH_LIMIT_REACHED` (never misreporting a step-limit timeout as mathematical infeasibility).
- **Inference Input Whitelist** (enforced via `eval/fresh30_protocol.py` + sentinel unit test):
  - Compressors receive ONLY: `{"cmd", "exit_code", "raw_output"}`.
  - Readers receive ONLY: `{"cmd", "exit_code", "presented_output", "question"}`.
  - `data/fresh30.r1.inputs.jsonl` removes semantic `family_id`, replacing it with an opaque neutral `scenario_ref`.
- **Day 7/8 Additions Recorded Pre-Inference**:
  - `metadata_only` (`COMMAND + EXIT_CODE` only) ablation baseline added to Layer 2 Reader evaluation; at least `24/30` Q1 questions must require evidence from `raw_output`.
  - Pure tokenizer budget precheck (`compactor` `<= 8192 - 2048` and `KRLabsOrg/squeez-2b` `<= 4096`) required before freezing R1 (`silent_truncation_count == 0`, `tokenizer_degraded_count == 0`, `unverified_prompt_budget_count == 0`).
