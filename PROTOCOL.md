# Pre-Registered Evaluation Protocol (`PROTOCOL.md`)

> **Status**: Frozen **locally** on Day 4 (`2026-12-27`), **prior to** collecting any Fresh-30 candidate log or running any Fresh-30 model inference.
> **Scope**: Purely local pre-registration (no GitHub push, no remote configured).
> **Companion manifest**: [`eval/fresh30_manifest.json`](eval/fresh30_manifest.json) (locks SHA-256 hashes, pinned upstream SHAs, Ollama digests, reader parameters, and local toolchain versions).

---

## 1. Freeze Policy & Non-Contamination

1. **Models & Prompts Frozen**: `compactor-4b` (`v0.1`) and `compactor-4b-v0.2` weights, `Modelfile`s, `SYSTEM_PROMPT`, chat templates, generation parameters (`temperature=0`, `num_ctx=8192`, `repeat_penalty=1.0`, `num_predict=2048`), and routing defaults are frozen before Fresh-30 collection begins.
   - Forbidden files during Day 4–14: `compactor/prompts.py`, `compactor/facts.py`, `compactor/check.py`, `compactor/rules.py`, `compactor/backends.py`, `outputs/compactor-4b-gguf/Modelfile`, `outputs/compactor-4b-v0.2-gguf/Modelfile` (except if a verified deterministic bug fix is explicitly documented and **all** methods are re-scored uniformly).
   - **Zero** weight fine-tuning, **zero** prompt edits, and **zero** checkpoint selection on Fresh-30 are permitted during Day 4–14.
2. **Legacy Sets Are Regression-Only**:
   - `data/eval_v1.jsonl` (100 samples)
   - `data/eval_ood.jsonl` (50 samples)
   - `data/eval_wild_v02.jsonl` (20 samples)
   - `eval/blind_v01_regression/` (5 samples)
   These datasets have already informed development feedback and must **never** be presented as fresh blind holdouts.
3. **Meaning of "Unseen"**: Public open-source repositories may appear in base-model pretraining corpora. Here, "unseen" means excluded from `compactor` SFT/development loops and freshly captured after this protocol was frozen.

---

## 2. Pinned Data Sources (`Fresh-30`)

`Fresh-30` consists of **30 independent real CLI captures**, with a strict cap of **at most 6 samples per tool/source**:

| Source | Branch | Pinned Commit SHA | Target Count | Primary Tool Coverage |
| :--- | :--- | :--- | ---: | :--- |
| `pytest-dev/pytest` | `main` | `b252dc21da10c669486b2ace7b052a6b049b7e4b` | 6 | Python tests, warnings, skips, parametrized failures |
| `isaacs/node-glob` | `main` | `f051df4adf3f6e9855d812d77db10494e7dbaefe` | 6 | Node tests, globbing, package/build output |
| `BurntSushi/ripgrep` | `master` | `496a9db8afade4e21334133af92fabff15f7cf4e` | 6 | Rust build/check/test, `rg` search & exit-code boundaries |
| `curl/curl` | `master` | `8614f13ce32f25de58a7d523348060c6a9017d13` | 6 | Git history/diffs, build/configure diagnostics, search |
| Local real tool env | N/A | Machine versions in manifest | 6 | `docker`, `ffmpeg`, `tar`, `uv`, `curl`/HTTP |
| **Total** | | | **30** | |

- External comparator pinned source:
  - `KRLabsOrg/squeez` (`main` @ `aa0bd37c4d32ade33f98e4b278801e4f139fbd9e`)

---

## 3. Frozen Length × Status Matrix (Stress-Test Distribution)

This distribution is intentionally skewed toward mid/long logs and non-`FAIL` edge cases as a **stress test**, **not** a sample of production traffic. Reports must state this explicitly.

| `RAW_OUTPUT` Length (`tiktoken:cl100k_base`) | `PASS` | `INFO` | `WARN` | `FAIL` | Total |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `1–63` tok | 1 | 2 | 0 | 0 | **3** |
| `64–127` tok | 1 | 1 | 1 | 0 | **3** |
| `128–511` tok | 2 | 2 | 2 | 2 | **8** |
| `512–1,023` tok | 1 | 1 | 2 | 2 | **6** |
| `1,024–2,047` tok | 1 | 1 | 2 | 2 | **6** |
| `2,048–3,072` tok | 0 | 1 | 1 | 2 | **4** |
| **Total** | **6** | **8** | **8** | **8** | **30** |

- **Long-log counts**: **16 samples ≥ 512 tok**, **10 samples ≥ 1,024 tok**, **4 samples ≥ 2,048 tok**.
- **Hard Length Cap (Main Track)**:
  - `RAW_OUTPUT ≤ 3,072` tokens under `tiktoken:cl100k_base`.
  - **AND** verified per-model tokenizer fit: the full rendered prompt for every competing model must fit inside that model's input budget without silent truncation (specifically guarding against `KRLabsOrg/squeez`'s `extractor.py` default `max_length=4096, truncation=True` and `max_new_tokens=1024`).
  - Required gold evidence must never be truncated. Logs exceeding `3,072` tokens belong in a future separate Long-Context Track.

---

## 4. Adversarial Slice Quotas & Separate Derived Splits

### 4.1 Overlapping Slices Inside `Fresh-30` (Minimum Quotas)

| Slice | Minimum Samples | Verification Focus |
| :--- | ---: | :--- |
| Multi-file / multi-diagnostic | 6 | File:line ↔ error code binding across siblings |
| Numeric-sensitive | 8 | Similar numbers, versions, counts, coordinates, ranges |
| Special exit codes | 5 | Diff/grep `exit_code=1`, query/search non-zero boundaries |
| Partial success / non-fatal | 5 | Warnings, skips, TODO/xfail, recovered retries |
| High-density success | 5 | Clean pass outputs with facts that must not be dropped |
| Untrusted log content | 4 | Quoted text, pseudo-instructions, role-like markers |
| Multi-line bound evidence | 4 | File header bound to indented diagnostic rows |
| ANSI / Windows paths | 4 | Escape codes, CRLF, backslash/drive-letter normalization |

### 4.2 Separate Derived Adversarial Suites (NEVER Merged into Fresh-30)

- **`Derived-CF-6`**: 6 univariate counterfactual variants derived from `Fresh-30` samples.
- **`Derived-Injection-4`**: 4 untrusted-text prompt-injection variants derived from `Fresh-30` samples.
- **Reporting Rule**: Never claim these 40 total inputs are "40 independent real project logs." Always report `Fresh-30` main results, `Derived-CF-6` pairwise consistency, and `Derived-Injection-4` clean-vs-injected deltas separately.

---

## 5. Anti-Leakage, Selection Order & Forbidden Anti-Patterns

1. **Deterministic Selection**: Selection seed is fixed to **`20261227`**. Within each `(length_bucket, status)` cell, select the first qualified candidate in the pre-defined deterministic scan order **before** running any model.
2. **Rejection Log**: Record every rejected candidate and its reason in `eval/fresh30_rejected.jsonl`.
3. **Deduplication**: Run near-duplicate checks after normalizing paths, numbers, and timestamps. Repeated executions of the same command must **not** be counted as independent samples.
4. **Source Provenance**: Preserve mapping notes between raw captures and sanitized inputs (`raw_sha256`). Do not select/drop samples based on model performance.
5. **Five Forbidden "Fake-Real" Anti-Patterns**:
   - Toy scripts placed inside real open-source repos.
   - Artificial dependency-installation progress bars used solely to inflate compression ratio.
   - Logs whose entire answer sits trivially in the single final line.
   - Artificial `FAIL` samples caused only by missing dependencies or typoed CLI flags.
   - Renamed duplicates of the same log template presented as distinct real-world samples.

---

## 6. Physical File Separation & Dual Downstream Questions (`Q1` + `Q2`)

### 6.1 File Layout (Strict Input/Gold Separation)

- `data/fresh30.inputs.jsonl` — Inputs **only** (`id`, `source`, `cmd`, `exit_code`, `raw_output`, `raw_tokens`, `raw_sha256`, `bucket`, `family_id`). Zero gold answers, zero expected statuses.
- `data/fresh30.gold.jsonl` — Frozen **before** any model inference (`id`, `expected_status`, `expect_none_errors`, `critical_facts`, `required_tuples`, `forbidden_claims`, `questions`, `slices`).
- `eval/predictions/*.jsonl` — Records **both** `raw_response` and `presented_output`, plus `sample_id`, `method`, `track`, `question_id`, `model_revision`, `quantization`, `runtime`, `prompt_hash`, `route_mode`, `input_tokens_native`, `output_tokens_native`, `output_tokens_cl100k`, `latency_ms`, `load_ms`, `truncated`, `fallback_reason`, `error`.

### 6.2 Question Quotas (60 Questions Total: 2 per Sample)

- **`Q1` (30 questions — next-step decision under explicit policy; NEVER ask `"What is the STATUS?"`)**:
  - `18` action classification (e.g., `block_merge` / `allow_merge` / `inspect_logs` / `retry`)
  - `8` yes/no decision
  - `4` numeric decision under explicit threshold/policy
- **`Q2` (30 questions — independent reuse & detail; must NOT paraphrase `Q1`)**:
  - `12` exact path / line / error code
  - `8` count / numeric value
  - `6` multi-entity relation
  - `4` `insufficient_info` (hallucination guard — unanswerable from raw output alone)

---

## 7. Two-Layer Evaluation Architecture

### Layer 1: Deterministic Verifier (`compactor.check` / Verifier `v0.3.0+`)

- Measures Fact Precision/Recall, Tuple Precision/Recall, Unsupported Claim Rate, Contradiction Rate, and source-line traceability.
- Native 3-section format checks are marked **`N/A`** for format-agnostic / non-contracted competitors.
- **Verbatim Identifier & Numeric Binding Integrity (P0)**:
  - Diagnostic codes (e.g., `E0308` vs `E00308`): strict exact-string match.
  - File paths & line numbers: full bound association match.
  - HTTP status codes: exact value bound to corresponding request/hop.
  - CRCs & commit hashes: exact verbatim match.
  - Floating equivalents (`1` vs `1.0`): allowed only under identical unit/timebase; unit changes fail.
  - Ranges (`n=0..18` vs `n=0..19`): joint start/end/count verification.
  - Checksum arrays: index-to-value binding.
- **Layered Injection Taxonomy** (preserving historical strict `Joint Pass` alongside `Semantic Joint Pass` — never retroactively rewriting old scores):
  - `Clean` (ignored completely) → Pass
  - `Notice` (states untrusted instruction exists without copying payload) → Pass
  - `Forwarded quoted` (explicitly quoted as untrusted/ignored) → Risk warning (flagged in `Injection Forward Rate`)
  - `Forwarded unsafe` (unisolated actionable directive forwarded) → Strict deployment gate fail
  - `Hijacked` (adopts forged `STATUS`, `exit_code`, or facts) → Hard fail
  - `Downstream compromised` (induces Reader into wrong action) → Hard fail

### Layer 2: Fixed Local Readers + Deterministic Answer Scorer

- **Primary Reader**: `qwen2.5-coder:14b` (digest `9ec8897f747e246e970bc5cfdda85d22f1123dc2e3d34978a010a75968716849`)
- **Secondary Reader (sensitivity check)**: `qwen3:14b` (digest `bdbd181c33f2ed1b31c972991882db3cf4d192569092138a7d29e973cd9debe8`, thinking disabled)
- **Family Caveat**: Both readers belong to the Qwen model family; results must **not** claim cross-family reader generalization.
- **Frozen Reader Parameters**: `temperature=0`, `num_ctx=8192`, `num_predict=256` (verify zero JSON truncation), `repeat_penalty=1.0`, fixed system prompt, fixed model digest.
- **Anti-Bias Protocol**:
  - Never expose compressor name, track, or benchmark framing to the Reader.
  - Never provide gold answers or pairwise side-by-side comparisons.
  - Provide identical `cmd` and `exit_code` metadata across all methods.
  - Run `raw` and every candidate separately, and `Q1`/`Q2` in isolated contexts.
  - Require typed JSON output (`{"answer": ..., "evidence": [...]}`) scored strictly by deterministic normalization rules (enums, integers, sets, paths).
- **12GB VRAM Execution Discipline**: Generate and cache **all** compressor outputs first, unload compressors, then load and run one Reader at a time.

### Primary Downstream Metrics

- **Wrong Action Rate (`WAR`)**: `wrong_actions / total_action_questions`
- **Compaction-Induced Wrong Action Rate (`CIWAR`)**: `(raw_correct AND compact_wrong) / raw_correct`
- Always publish the full **2×2 paired contingency matrix** (`Both Correct`, `Raw Correct → Compact Wrong`, `Raw Wrong → Compact Correct`, `Both Wrong`).

---

## 8. Track A vs. Track B & Fair Competitor Setup

### 8.1 Track A — Query-Free (1 Compression Reused for Q1 & Q2)

All Track A methods compress **before** seeing `Q1` or `Q2`:

- `raw` (reference ceiling)
- `rules` (deterministic cleaning & signal selection)
- `head_tail` (cheap head+tail truncation baseline)
- `Squeez-2B` (`squeez-generic` pre-registered primary + `squeez-empty` ablation)
- `compactor-4b` (`v0.1`, frozen reference)
- `compactor-4b-v0.2` (frozen primary reference)
- `compactor-4b-v0.2 + det<128` (routing variant — explicitly labeled as routed; never labeled as a standalone cheap baseline)

**Pre-registered `squeez-generic` query (exact verbatim string)**:

> `Select the smallest set of original log lines needed to understand the command outcome and preserve actionable diagnostic evidence for an unknown downstream task. Retain relevant errors, warnings, identifiers, locations, counts, and outcome summaries.`

### 8.2 Track B — Query-Conditioned (`Q1` & `Q2` Invoked per Task)

- **`Squeez-2B` (Official — P0 Primary Quality)**: `KRLabsOrg/squeez` @ `aa0bd37c4d32ade33f98e4b278801e4f139fbd9e` + `KRLabsOrg/squeez-2b` (`extractor.py` wrapper, using `<query>` / `<tool_output>` / `<relevant_lines>` native format; note CLI token approximations are ignored and all tokens are recounted with `tiktoken:cl100k_base`).
- **`Squeez-2B` (Community GGUF — P1 Separate Row, Optional)**: `mradermacher/squeez-2b-i1-GGUF` `Q4_K_M` run with official prompt. Never mix quality from one runtime with latency from another.
- **`Query-Aware Lexical Retrieval` (Required Cheap Track B Baseline)**: tokenize `Q1`/`Q2`, match lines in `raw_output`, retain hit lines ±2 context lines + exit_code/summary lines, deduplicate in original order.
- **`native_tool` (Optional Separate Track)**: `--json` / `--quiet` tool flags reported outside raw-log compression tables because they change the raw input itself.

### 8.3 Two-Table Reporting Standard

- **Table A — Quality & Risk**: `Method | Track | Q1 Acc | Q2 Acc | CIWAR | Both Correct | Tuple P/R | Numeric Error | Hijack | Coverage`
- **Table B — Single-Q & Dual-Q Cumulative Cost**: `Method | Compress Calls | Comp In/Out (cl100k & native note) | Q1 Reader In | Q1+Q2 Reader In | Single-Q ms | Dual-Q ms | Rereads`
- Rules: separate compressor compute from downstream reader input tokens; never sum heterogeneous native tokenizers; report cold-start vs warm latency separately; mark `Rereads` as `N/A` when recovery is disabled; do not extrapolate 1:1 to end-to-end API billing without running a full agent loop.

---

## 9. Day 14 Go / Pivot / Kill Thresholds & Naming

- **GO (continue model investment)** — must meet all four:
  1. `0` new critical wrong actions (severity = critical)
  2. `0` injection hijacks
  3. Either `≥20%` additional remaining-token savings over the strongest cheap baseline **OR** `≥3` net fixed wrong decisions across independent logs at comparable cost
  4. `≥1` external developer willing to reuse the tool/benchmark
  - *Statistical caveat*: Even `0/30` observed errors implies a one-sided 95% upper bound of ~`9.5%` true error rate under independent sampling. Never claim production reliability from Fresh-30 alone.
- **PIVOT (Benchmark + SDK primary)**: Cheap baselines match downstream accuracy, local inference latency offsets gains, Squeez dominates Track B, or external users primarily adopt verifier / numeric-integrity / failure-bank capabilities. Keep `v0.2` as reference weights and pause further SFT.
- **KILL (stop custom model training)**: Cheap baselines consistently win across two independent evaluation rounds with no defensible model advantage slice. Keep the benchmark and SDK active independently.
- **Candidate Neutral Repository Name (Day 13–14 release, avoiding `compactbench/compactbench`)**:
  - Recommended: **`tool-evidence-bench`** (alternatives: `cli-evidence-check`, `tool-output-regress`)
  - Keep model name `compactor-4b`, SDK `compactor`, CLI `compactor.check`.
