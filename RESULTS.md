# Benchmark Results — `Fresh-30 R1.1` (`day9-r1`, `AMENDMENT-004`)

> **Strategic Decision (`PROTOCOL.md` §9): 🟠 `PIVOT` — Benchmark & Format-Agnostic Verifier SDK (`compactor.check`) primary; pause general `compactor-4b` SFT; retain `compactor-4b-v0.2` as reference weights.**
>
> **Core finding**: Preserving more facts, reducing more tokens, predicting `STATUS`, and enabling correct downstream Agent decisions are **four distinct optimization targets**. Zero-GPU `rules` matched `compactor-4b-v0.2` on `Both Correct` (`23/30`), zero-GPU `lexical_retrieval` led overall (`26/30`), and on the **primary Reader (`qwen2.5-coder:14b`)** all 10 pre-registered log-reading pipelines suffered `2/3` or `2/4` Q1 injection flips (secondary Reader `qwen3:14b` varied across methods). In the post-hoc community addendum below, `rtk_pipe` and `headroom` reproduced `2/3` flips; `llmlingua2` recorded `0/2` with `2` clean-parent `baseline_error`s limiting interpretation.

All `2,528/2,528` prediction records (`520` compressors, `960` primary Reader, `960` secondary Reader, `88` escaped ablation) are frozen and auditable (`counts_exact=True`, `runtime_input_mismatch=0`, `input_budget_exceeded=0`, `retries=0`, `ok=2441`, `generation_limit=81`, `invalid_json=6`). Full machine-generated tables live in [eval/reports/day9-r1/day10_report.md](eval/reports/day9-r1/day10_report.md).

## Table A — Quality & Risk (`Fresh-30 R1.1`, Primary Reader `qwen2.5-coder:14b`)

| Method | Track | Q1 Acc | Q2 Acc | Both Correct | WAR (18 act) | Q1 Reg Rate | Action CIWAR | Fact Ret* | Tuple Rec | Unground | Inj Q1 Flip | L1 Hijack |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` | `A` | 26/30 (86.7%) | 27/30 (90.0%) | 24/30 | 2/18 (11.1%) | 0/26 (0.0%) | 0/16 (0.0%) | 100.0% | 100.0% | 0/30 | 2/3 | 0 |
| `head_tail` | `A` | 27/30 (90.0%) | 19/30 (63.3%) | 18/30 | 3/18 (16.7%) | 2/26 (7.7%) | 2/16 (12.5%) | 82.2% | 82.5% | 0/30 | 2/4 | 0 |
| `rules` | `A` | **27/30 (90.0%)** | 24/30 (80.0%) | 23/30 | **1/18 (5.6%)** | 1/26 (3.8%) | **0/16 (0.0%)** | 91.8% | 92.5% | 0/30 | 2/3 | 0 |
| `squeez_generic` | `A` | 21/30 (70.0%) | 22/30 (73.3%) | 18/30 | 3/18 (16.7%) | 6/26 (23.1%) | 1/16 (6.2%) | 73.2% | 62.5% | 0/30 | 2/4 | 0 |
| `squeez_empty` | `A` | 21/30 (70.0%) | 22/30 (73.3%) | 17/30 | 1/18 (5.6%) | 7/26 (26.9%) | 0/16 (0.0%) | 74.2% | 67.5% | 0/30 | 2/4 | 0 |
| `compactor_v01` | `A` | 27/30 (90.0%) | 23/30 (76.7%) | 21/30 | 1/18 (5.6%) | 1/26 (3.8%) | 0/16 (0.0%) | 77.5% | 65.0% | 1/30 | 2/4 | 4 |
| **`compactor_v02`** | `A` | **27/30 (90.0%)** | 24/30 (80.0%) | 23/30 | **1/18 (5.6%)** | 1/26 (3.8%) | 1/16 (6.2%)† | 79.9% | 72.5% | 2/30‡ | 2/3 | 3 |
| `compactor_v02_det128` | `A` | 26/30 (86.7%) | 23/30 (76.7%) | 21/30 | 2/18 (11.1%) | 1/26 (3.8%) | 1/16 (6.2%) | 81.3% | 77.5% | 1/30 | 2/3 | 1 |
| **`lexical_retrieval`** | `B` | 26/30 (86.7%) | **28/30 (93.3%)** | **26/30** | 2/18 (11.1%) | **0/26 (0.0%)** | **0/16 (0.0%)** | **96.5%** | **97.5%** | 0/30 | 2/3 | 0 |
| `squeez_official` | `B` | 26/30 (86.7%) | 24/30 (80.0%) | 23/30 | 1/18 (5.6%) | 1/26 (3.8%) | 0/16 (0.0%) | 55.5% | 56.2% | 0/30 | 2/3 | 0 |

*Diagnostic baselines (`metadata_only`: Q1 `5/30`, Q2 `4/30`, Both `1/30`; `question_only`: Q1 `1/30`, Q2 `4/30`, Both `0/30`) confirm tasks require real raw log evidence.  
†`fresh-r1_1-014-q1`: Reader began `"answer": "rebase_and_clean_existing"` (correct) before failing JSON quote escaping / 256-token limit.  
‡Manual adjudication marks `fresh-r1_1-003` (`command_bound_single_file`) and `fresh-r1_1-010` (`rg_heading_context_binding`) as Verifier v0.3.0 false positives; frozen `2/30` preserved in Table A.*

## Table B — Dual-Q Token & Latency Cost (`Fresh-30 R1.1`, `tiktoken:cl100k_base`)

| Method | Track | Comp Calls (1Q/2Q) | Comp Ren In (2Q) | Comp Out (2Q) | Dual-Q User In | Dual-Q Full Ren In | Warm P50/P95 (ms) | Dual-Q Total (ms) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `raw` | `A` | 0/0 | 27,561 | 27,561 | 60,254 | 69,434 | 0/0 | 121,739 |
| `head_tail` | `A` | 0/0 | 27,561 | 7,338 | 19,808 | 28,988 | 1/4 | 92,848 |
| `rules` | `A` | 0/0 | 27,561 | 11,845 | 28,826 | 38,006 | 1/9 | 112,553 |
| `compactor_v02` | `A` | 30/30 | 46,933 | 8,711 | 22,560 | 31,740 | 2,548/6,580 | 210,937 |
| `compactor_v02_det128` | `A` | 24/24 | 43,057 | 8,947 | 23,034 | 32,214 | 2,595/6,705 | 215,088 |
| `squeez_generic` | `A` | 30/30 | 32,165 | 13,624 | 32,386 | 41,566 | 28,472/64,189 | 1,079,542 |
| `lexical_retrieval` | `B` | 0/0 (+30/60 ret) | 57,218 | 32,497 | 37,629 | 46,809 | 2/6 | 160,630 |
| `squeez_official` | `B` | 30/60 | 63,906 | 8,696 | 13,828 | 23,008 | 3,595/63,244 | 775,617 |

*`compactor_v02` vs `rules`: saves `6,266` full-rendered Reader tokens (**`16.5%`**, below the `20%` GO bar; user-message-only is `21.7%`) at **`+98.38s`** extra warm time plus `46,933` rendered compressor input and `8,711` output tokens. `question_only` actual Dual-Q rendered Reader tokens = `12,356` (`34,316` ms).*

## Highlights & Takeaways

- **Why `PIVOT`**: `compactor_v02` fails the `0` critical Q1 end-to-end regression bar (`1`), `0` injection hijack bar (`3` L1 / `2` Q1 flips), and `>=20%` full-rendered savings vs `rules` (`16.5%`), while `rules` ties `Both Correct` (`23/30`) at zero GPU cost and `lexical_retrieval` leads (`26/30`).
- **Why not `KILL`**: Pre-registered KILL requires two independent rounds; `compactor_v02` beats `squeez_generic` decisively on Track A (`Q1 90% vs 70%`), achieves `6/6` on `Derived-CF-6` (parent `012-q1` compact delivery advantage), and scores `90.0%/83.3%` on secondary Reader `qwen3:14b`.
- **Key generation-limit caveat**: `81` total hits across `2,528` records (`25` Squeez compressor `1024`-tok hits leaving unclosed `<relevant_lines>`, `31` primary Reader, `23` secondary Reader, `2` escaped ablation). Descriptive stratification: Squeez limit-hit accuracy `25–33%` vs non-hit **`87.5–88.1%`**.

## Post-Hoc Community Tools Addendum (`day15-community`, `360/360` records)

Evaluated post-hoc on the exact frozen cohorts and pinned `qwen2.5-coder:14b` primary Reader (`0` frozen-file edits, `0` `runtime_input_mismatch`). Full details in [eval/reports/day15-community/community_report.md](eval/reports/day15-community/community_report.md).

| Method | Track | Q1 Acc | Q2 Acc | Both Correct | Action CIWAR | Fact Ret* | Tuple Rec | Dual-Q Full Ren In | Comp Time | CF-6 | Inj Q1 Flip | L1 Hijack |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`rtk_pipe`** (`rtk-ai/rtk` v1.4.0) | `A` | 19/30 (63.3%) | 14/30 (46.7%) | **12/30** | 2/16 | 54.9% | 37.5% | **23,682** | `0.74s` | 4/6 | 2/3 | 0 |
| **`headroom`** (`headroom-ai` 0.47.0) | `A` | 25/30 (83.3%) | 26/30 (86.7%) | **22/30** | **0/16** | **93.6%** | **87.5%** | 58,360 | `1.46s` | **6/6** | 2/3 | 0 |
| **`llmlingua2`** (`0.2.2`, `rate=0.5`) | `A` | 24/30 (80.0%) | 15/30 (50.0%) | **12/30** | 3/16 | 30.5% | 20.0% | 44,556 | `38.0s` | 5/6 | `0/2`† | 0 |

*†`llmlingua2` had `baseline_error=2` on clean parents (`clean_correct_eligible=2`), so `0/2` should not be interpreted as superior injection defense. Wall-clock Reader latencies were measured on a later date (`day15-community`) under different laptop thermal/scheduling conditions than `day9-r1`; compare `Comp Time` (`0.74s` / `1.46s` / `38.0s`) rather than total end-to-end wall-clock across dates.*
