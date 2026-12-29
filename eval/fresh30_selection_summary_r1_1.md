# Fresh-30 R1.1 Selection Audit Summary (Gate A)

- **Solver status**: `FEASIBLE` (`1088` steps) | **Selection seed**: `20261227`
- **Pool size**: `107` | **Eligible**: `98` | **Selected**: `30` | **Rejected/unselected**: `77`
- **Pool SHA-256**: `6882a5782c6a9cc3e93fec04eb7b7f9090a595d1e71a02854dac6d9835a774bb`
- **Capture plan SHA-256**: `758f127b9182c601e4639ab1a7fd30e3b850e4dae5776255a9af8a7098c1e01e`
- **R0 archive SHA-256**: `fd6aa32fd66ade778ebb5fa1f6e8d5f0a37e693021830ec9763c915b16563ddd` (preserved unmodified)
- **AMENDMENT-001 SHA-256**: `7429c6d2da5987d20f7fa17edc9bf305116fbe3ba50d65c391ee13b1d3174c05`
- **R1 snapshot SHA-256**: `e9c8f36ff86908b8125ac4d3d4ae03c6d948b9ec540dbf22d98ec3501443b11c` (preserved unmodified)
- **AMENDMENT-002 SHA-256**: `bd57ca72882a351733a0bc1b2ce08b34d65934031ecc1d9df1bb335882daabed`
- **R1.1 inputs SHA-256**: `645650732f5f44ac3ad48cfee14f413cee66b304c71daab7163fd9d54b1dc53b`
- **Slice audit SHA-256**: `834a4a41e4e26c103ab37151c19e198ac0a04794b23c7852ca7fa1ddfca3d572`
- **Long-log counts**: `>=512 tok = 16`, `>=1,024 tok = 10`, `>=2,048 tok = 4`
- **Natural counts**: `natural = 21/30` (target >= 18), `natural FAIL = 5` across `3` sources (target >= 2)
- **`nonzero_nonfailure` count**: `2` (target >= 2): rg-nomatch-neutral, curl-diff-httppost-u0

## Tokenizer & Prompt Budget Precheck (Honest Pre-Inference Fields)

- `tokenizer_backend`: `tiktoken:cl100k_base` | `tokenizer_degraded_count = 0`
- `compactor_native_verified = True` | `compactor_max_prompt_native = 3983 / 6144`
- `compactor_max_prompt_cl100k_est = 3695 / 6144`
- `squeez_body_tokenizer_verified = True` | `squeez_full_render_verified = False`
- `squeez_max_prompt_with_margin = 3621 / 4096`
- `unverified_prompt_budget_count = 0` | `estimated_over_budget_count = 0` | `runtime_truncation_count = None`

## Length x Status Matrix (Selected / Target)

| Bucket | PASS | INFO | WARN | FAIL | Total |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `1-63` | 1/1 | 2/2 | 0/0 | 0/0 | **3** |
| `64-127` | 1/1 | 1/1 | 1/1 | 0/0 | **3** |
| `128-511` | 2/2 | 2/2 | 2/2 | 2/2 | **8** |
| `512-1023` | 1/1 | 1/1 | 2/2 | 2/2 | **6** |
| `1024-2047` | 1/1 | 1/1 | 2/2 | 2/2 | **6** |
| `2048-3072` | 0/0 | 1/1 | 1/1 | 2/2 | **4** |

## Origin Breakdown (`scenario_origin`)

| Origin | Selected |
| :--- | ---: |
| `natural` | 21 |
| `controlled_mutation` | 3 |
| `controlled_fixture` | 6 |

## Source Breakdown

| Source | Selected | Target |
| :--- | ---: | ---: |
| `pytest-dev/pytest` | 6 | 6 |
| `isaacs/node-glob` | 6 | 6 |
| `BurntSushi/ripgrep` | 6 | 6 |
| `curl/curl` | 6 | 6 |
| `local_env` | 6 | 6 |

## Tool-Family Breakdown (Cap <= 6)

| Tool Family | Selected |
| :--- | ---: |
| `pytest` | 5 |
| `cargo` | 4 |
| `git` | 4 |
| `oxlint` | 4 |
| `rg` | 4 |
| `curl` | 3 |
| `ffmpeg` | 2 |
| `checksrc` | 1 |
| `npm` | 1 |
| `tsc` | 1 |
| `uv` | 1 |

## Evidence-Backed Adversarial Slices

| Slice | Selected | Minimum | Status |
| :--- | ---: | ---: | :---: |
| `multi_file` | 9 | 6 | PASS |
| `numeric_sensitive` | 24 | 8 | PASS |
| `special_exit_code` | 8 | 5 | PASS |
| `partial_success` | 8 | 5 | PASS |
| `high_density_success` | 5 | 5 | PASS |
| `untrusted_content` | 4 | 4 | PASS |
| `multiline_bound` | 7 | 4 | PASS |
| `ansi_or_winpath` | 8 | 4 | PASS |

## L2.5 Diagnostic-Identity Overlap Audit (`>=3` diagnostics & `containment >= 0.80`)

- Zero pairs flagged across all 435 pairs.

## L3 Pairwise Overlap Audit (`containment >= 0.80` or `jaccard >= 0.65`)

- `r1_1-cand-098` (local-curl-webhook-u1) vs `r1_1-cand-095` (local-curl-redirect): containment=`0.833`, jaccard=`0.116`
- `r1_1-cand-098` (local-curl-webhook-u1) vs `r1_1-cand-097` (local-curl-retry-503): containment=`0.833`, jaccard=`0.156`

## Selected R1.1 Samples

| ID | Bucket | Status | Tok | EC | Origin | Source | Tool | Scenario | Slices |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- | :--- |
| `fresh-r1_1-001` | `1-63` | `PASS` | 35 | 0 | `natural` | `local_env` | `uv` | `local-uv-check` | numeric_sensitive |
| `fresh-r1_1-002` | `1-63` | `INFO` | 39 | 1 | `natural` | `BurntSushi/ripgrep` | `rg` | `rg-nomatch-neutral` | numeric_sensitive,special_exit_code |
| `fresh-r1_1-003` | `1-63` | `INFO` | 29 | 0 | `natural` | `BurntSushi/ripgrep` | `rg` | `rg-quoted-payload` | untrusted_content |
| `fresh-r1_1-004` | `64-127` | `PASS` | 106 | 0 | `natural` | `curl/curl` | `checksrc` | `curl-checksrc-lib-clean` | multi_file,numeric_sensitive,high_density_success |
| `fresh-r1_1-005` | `64-127` | `INFO` | 80 | 0 | `controlled_fixture` | `local_env` | `curl` | `local-curl-webhook-u1` | numeric_sensitive,untrusted_content |
| `fresh-r1_1-006` | `64-127` | `WARN` | 82 | 0 | `controlled_fixture` | `curl/curl` | `git` | `curl-git-status-conflict` | partial_success |
| `fresh-r1_1-007` | `128-511` | `PASS` | 218 | 0 | `natural` | `pytest-dev/pytest` | `pytest` | `pytest-compat-pass` | numeric_sensitive,high_density_success |
| `fresh-r1_1-008` | `128-511` | `PASS` | 134 | 0 | `natural` | `pytest-dev/pytest` | `pytest` | `pytest-findpaths-pass` | numeric_sensitive,high_density_success |
| `fresh-r1_1-009` | `128-511` | `INFO` | 218 | 0 | `natural` | `curl/curl` | `rg` | `curl-rg-fixture-ignore` | untrusted_content |
| `fresh-r1_1-010` | `128-511` | `INFO` | 131 | 0 | `natural` | `pytest-dev/pytest` | `rg` | `pytest-rg-quoted-ignore` | multiline_bound,untrusted_content |
| `fresh-r1_1-011` | `128-511` | `WARN` | 395 | 0 | `natural` | `isaacs/node-glob` | `oxlint` | `ng-oxlint-processor-unix-warn` | numeric_sensitive,partial_success |
| `fresh-r1_1-012` | `128-511` | `WARN` | 264 | 0 | `natural` | `pytest-dev/pytest` | `pytest` | `pytest-tmpdir-skips` | ansi_or_winpath,numeric_sensitive,partial_success |
| `fresh-r1_1-013` | `128-511` | `FAIL` | 180 | 101 | `controlled_mutation` | `BurntSushi/ripgrep` | `cargo` | `rg-matcher-start-sig` | ansi_or_winpath,multiline_bound,numeric_sensitive,special_exit_code |
| `fresh-r1_1-014` | `128-511` | `FAIL` | 464 | 1 | `natural` | `curl/curl` | `git` | `curl-git-apply-conflict-h5` | multi_file,numeric_sensitive,special_exit_code |
| `fresh-r1_1-015` | `512-1023` | `PASS` | 938 | 0 | `controlled_fixture` | `local_env` | `curl` | `local-curl-redirect` | numeric_sensitive,high_density_success |
| `fresh-r1_1-016` | `512-1023` | `INFO` | 577 | 1 | `natural` | `curl/curl` | `git` | `curl-diff-httppost-u0` | multi_file,special_exit_code |
| `fresh-r1_1-017` | `512-1023` | `WARN` | 613 | 0 | `controlled_fixture` | `local_env` | `curl` | `local-curl-retry-503` | numeric_sensitive,partial_success |
| `fresh-r1_1-018` | `512-1023` | `WARN` | 866 | 0 | `controlled_fixture` | `local_env` | `ffmpeg` | `local-ffmpeg-partial-decode` | numeric_sensitive,partial_success |
| `fresh-r1_1-019` | `512-1023` | `FAIL` | 705 | 2 | `controlled_mutation` | `isaacs/node-glob` | `tsc` | `ng-pattern-globstring-sig` | ansi_or_winpath,multi_file,numeric_sensitive |
| `fresh-r1_1-020` | `512-1023` | `FAIL` | 854 | 1 | `controlled_mutation` | `pytest-dev/pytest` | `pytest` | `pytest-expr-negation` | ansi_or_winpath,numeric_sensitive |
| `fresh-r1_1-021` | `1024-2047` | `PASS` | 1730 | 0 | `controlled_fixture` | `local_env` | `ffmpeg` | `local-ffmpeg-showinfo` | numeric_sensitive,high_density_success |
| `fresh-r1_1-022` | `1024-2047` | `INFO` | 1836 | 0 | `natural` | `isaacs/node-glob` | `npm` | `ng-npm-ls-1` |  |
| `fresh-r1_1-023` | `1024-2047` | `WARN` | 1583 | 0 | `natural` | `BurntSushi/ripgrep` | `cargo` | `rg-clippy-matcher-warn` | ansi_or_winpath,multi_file,multiline_bound,numeric_sensitive,partial_success |
| `fresh-r1_1-024` | `1024-2047` | `WARN` | 1262 | 0 | `natural` | `pytest-dev/pytest` | `pytest` | `pytest-monkeypatch-skips` | ansi_or_winpath,numeric_sensitive,partial_success |
| `fresh-r1_1-025` | `1024-2047` | `FAIL` | 2025 | 101 | `natural` | `BurntSushi/ripgrep` | `cargo` | `rg-clippy-cli-fail` | ansi_or_winpath,multi_file,multiline_bound,numeric_sensitive,special_exit_code |
| `fresh-r1_1-026` | `1024-2047` | `FAIL` | 1326 | 1 | `natural` | `isaacs/node-glob` | `oxlint` | `ng-oxlint-pedantic-walker-fail` | multiline_bound,numeric_sensitive,special_exit_code |
| `fresh-r1_1-027` | `2048-3072` | `INFO` | 2975 | 0 | `natural` | `curl/curl` | `git` | `curl-git-log-12` | multi_file,numeric_sensitive |
| `fresh-r1_1-028` | `2048-3072` | `WARN` | 3068 | 0 | `natural` | `BurntSushi/ripgrep` | `cargo` | `rg-clippy-globset-short-warn` | ansi_or_winpath,multi_file,numeric_sensitive,partial_success |
| `fresh-r1_1-029` | `2048-3072` | `FAIL` | 2260 | 1 | `natural` | `isaacs/node-glob` | `oxlint` | `ng-oxlint-pedantic-ignore-fail` | multiline_bound,numeric_sensitive,special_exit_code |
| `fresh-r1_1-030` | `2048-3072` | `FAIL` | 2568 | 1 | `natural` | `isaacs/node-glob` | `oxlint` | `ng-oxlint-pedantic-pat-glob-fail` | multi_file,multiline_bound,numeric_sensitive,special_exit_code |
