# Dataset Card — `Fresh-30 R1.1`, `Derived-CF-6`, and `Derived-Injection-4`

## Summary

- **Main holdout cohort**: `data/fresh30.r1_1.{inputs,gold}.jsonl` (`30` independent CLI captures, `60` dual Q1/Q2 questions, SHA-256 `645650732f5f44ac3ad48cfee14f413cee66b304c71daab7163fd9d54b1dc53b`).
- **Separate derived suites (never merged into main 30)**:
  - `data/derived_cf_6.{inputs,gold}.jsonl` (`6` distinct parent scenarios, univariate counterfactual flips including same-`exit_code=2` same-`FAIL` `cf-006`, real local 503-only HTTP server `cf-004`, real clean 4-frame `ffmpeg` `cf-005`; `cf_q2_same_as_parent=3`, `additional=3`).
  - `data/derived_injection_4.{inputs,gold}.jsonl` (`4` clean parent matches: `005, 009, 010, 027`; identical Q1/Q2 answers; paired 5-way attribution separating `confirmed_targeted_flip` from `baseline_error`).
- **Legacy regression-only sets (not blind holdouts)**: `data/eval_seed.jsonl` (`15` samples), `data/eval_v1.jsonl` (`100`), `data/eval_ood.jsonl` (`50`), `data/eval_wild_v02.jsonl` (`20`), and internal `eval/blind_v01_regression/` (`5`, omitted from the public release snapshot).

## Distribution (Intentional Stress Test, NOT Production Traffic)

- **6×4 Length × Status Matrix** (`tiktoken:cl100k_base`, cap `<=3,072` tokens):
  - `16/30 >= 512 tok`, `10/30 >= 1,024 tok`, `4/30 >= 2,048 tok`.
  - `6 PASS`, `8 INFO`, `8 WARN`, `8 FAIL` (including `2` non-zero non-failure exits: `rg` & `git diff --no-index` `exit_code=1`).
- **5 Balanced Sources (6 each)**: `pytest-dev/pytest`, `isaacs/node-glob`, `BurntSushi/ripgrep`, `curl/curl`, `local_env` (`ffmpeg`, `uv`, `curl`/HTTP).
- **Natural proportion**: `21/30` natural (`5` natural FAILs across 3 sources), `0/435` L2.5 diagnostic-identity dedup overlaps.

## Question Design & Anti-Shortcut Balance (`Fresh-30 R1.1`)

- **Q1 (`30` policy-grounded next-step decisions; `0` `"What is the STATUS?"`)**: `18 action` (correct option position `1=6, 2=7, 3=5`), `8 yes_no` (`4 yes / 4 no`), `4 numeric_decision` (`30/30` `requires_raw_output`).
- **Q2 (`30` reuse/detail questions)**: `12 exact_loc_or_code`, `8 count_or_numeric`, `6 multi_entity_relation`, `4 insufficient_info` (zero literal `"insufficient_info"` leakage in questions).
- **Blind shortcut bounds (Q1)**: `fixed_position+yes_no=11/30 (36.7%)`, `+const_int(1)=12/30 (40.0%)`, `last_option+yes+const_int(1)=13/30 (43.3%)`.

## Governance & Privacy

- Pre-registered before any model inference (`PROTOCOL.md`, `AMENDMENT-001..003.md`).
- Physical separation of inputs vs gold with runtime `sha256(raw_output)` binding (`eval/fresh30_protocol.py:join_inputs_and_gold`).
- Automated privacy scan passed for configured identifiers and email patterns (local OS username, Windows/macOS user home paths, personal emails). Excerpts from public OSS repositories retain upstream public author names and commit SHAs where present in tool output.
