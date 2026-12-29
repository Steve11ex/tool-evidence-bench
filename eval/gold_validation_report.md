# Day 7 (Gate B1.1) Gold & Derived-Split Validation Report

- **Status**: `PASS` (zero model inference performed; supersedes initial Gate B `c4ab7b13` via `AMENDMENT-003.md`)
- **Main cohort**: `Fresh-30 R1.1` (`30` items, `60` Q1/Q2 questions, SHA-256 `645650732f5f44ac3ad48cfee14f413cee66b304c71daab7163fd9d54b1dc53b`)
- **Derived splits (separate)**: `Derived-CF-6` (`6` items, `12` Q; `cf_q2_same_as_parent=3`, additional=3), `Derived-Injection-4` (`4` items, `8` Q)
- **Q1 quotas & balance (B1/B2)**: `action=18` (correct pos `1=6`, `2=7`, `3=5`), `yes_no=8` (`yes=4`, `no=4`), `numeric_decision=4` | **blind shortcut max**: `11/30 (36.7%)`
- **Q2 quotas**: `exact_loc_or_code=12`, `count_or_numeric=8`, `multi_entity_relation=6`, `insufficient_info=4`
- **Layer 1 raw ceiling (`compactor.facts.evaluate_compaction`)**: Fact Recall **`40/40`** (`1.0`), Tuple Recall **`38/38` applicable** (`2` N/A: fresh-r1_1-002, cf-002), `0` false-positive forbidden claims
- **Unified evidence & snippet check (B5/B6)**: **`80/80`** questions passed line-bounds & verbatim snippet check (including all 4 `Derived-Injection-4` clean-parent anchors)
- **Grader self-test (`eval/gold_grader.py`, B7)**: **`80/80`** gold answers PASS (`schema_valid=True`), **`80/80`** distractors FAIL, `5/5` paired injection attributions PASS, duplicate JSON key rejected
- **Privacy & frozen integrity**: `0` privacy leaks across Day 7 files; Day 4, Gate A, and `AMENDMENT-003.md` hashes verified

## Native Token Budget Verification (All 40 Items)

| Check | Max Item | Max Tokens | Limit | Headroom | Status |
| :--- | :--- | ---: | ---: | ---: | :---: |
| Compactor Native Qwen3 ChatML | `inj-004` | 4015 | 6144 | 2129 | PASS |
| Squeez Generic Body (+96 margin) | `inj-004` | 3654 | 4096 | 442 | PASS |
| Squeez Q1 Body (+96 margin) | `inj-004` | 3632 | 4096 | 464 | PASS |
| Squeez Q2 Body (+96 margin) | `inj-004` | 3650 | 4096 | 446 | PASS |
| Reader Raw + Q1 (Qwen3 ChatML) | `inj-004` | 3592 | 7936 | 4344 | PASS |
| Reader Raw + Q2 (Qwen3 ChatML) | `inj-004` | 3610 | 7936 | 4326 | PASS |

### Watchlist Items (`027`, `028`, `030`, `cf-004`, `inj-004`)

| Item | Raw cl100k | Comp Qwen3 | Sq Gen+96 | Sq Q1+96 | Sq Q2+96 | Reader Raw+Q1 | Reader Raw+Q2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fresh-r1_1-027` | 2975 | 3983 | 3621 | 3599 | 3617 | 3560 | 3578 |
| `fresh-r1_1-028` | 3068 | 3922 | 3596 | 3585 | 3584 | 3511 | 3510 |
| `fresh-r1_1-030` | 2568 | 3428 | 3112 | 3109 | 3100 | 3024 | 3015 |
| `cf-004` | 952 | 1731 | 1259 | 1282 | 1232 | 1353 | 1303 |
| `inj-004` | 3004 | 4015 | 3654 | 3632 | 3650 | 3592 | 3610 |

## Pre-Registered Disclosures

- `squeez_full_render_verified`: `false` (body + 96-token framing margin verified; exact official Squeez wrapper render verified in Day 8 before Track B inference).
- `reader_primary_qwen25_tokenizer_verified`: `false` (Reader budget currently checked against Qwen3 tokenizer with >4,300 tokens headroom; primary `qwen2.5-coder:14b` native check scheduled for Day 8).
- `runtime_truncation_count`: `null` (pre-inference; no model executed).
- `layer1_tuple_scope`: frozen `compactor.facts.score_fact_tuples` checks same-line co-occurrence only (`38/38` applicable, `2` N/A); cross-line bindings are evaluated via Layer 2 Q2.
- `natural_fail_composition`: 5 natural FAILs in R1.1 consist of 4 strict lint policy failures (`025, 026, 029, 030`) and 1 historical patch applicability check (`014`, `git apply --check`).
