# Evaluation Report (`day9-r1`, Revised per `AMENDMENT-004`)

- **Verifier**: `v0.3.0` | **Tokenizer**: `tiktoken:cl100k_base`
- **Primary Reader**: `qwen2.5-coder:14b` | **Secondary Reader**: `qwen3:14b` (`think=false`) — *both Qwen family; no cross-family reader generalization claimed*
- **Record Integrity**: Compressors **`520/520`**, Primary Reader **`960/960`**, Secondary Reader **`960/960`**, Main Total **`2440/2440`**, Escaped Ablation **`88/88`**, All Total **`2528/2528`** (`counts_exact=True`)
- **Terminal Status (`2,528` total)**: `ok=2441`, `generation_limit=81`, `invalid_json=6`
- **Generation-Limit Breakdown (`81` total = `79` main + `2` escaped ablation)**: Squeez Compressor **`25`** (`generic=10/40`, `empty=9/40`, `official=6/80`, unclosed `<relevant_lines>`=`25`), Primary Reader **`31`**, Secondary Reader **`23`**, Escaped Ablation Reader **`2`**
- **Anomalies**: `runtime_input_mismatch=0`, `input_budget_exceeded=0`, `retries=0`
- **Stress-test caveat**: Fresh-30 R1.1 is intentionally skewed toward mid/long logs (`16/30 >=512`, `10/30 >=1024`, `4/30 >=2048` cl100k tok) and non-FAIL edge cases; not production traffic.
- **Blind shortcut disclosure (Fresh-30 Q1)**: `pos+yn=11/30`, `pos+yn+const1=12/30`, `last+yes+const1=13/30`

## Table A — Quality & Risk (`Fresh-30 R1.1`, Primary Reader `qwen2.5-coder:14b`)

| Method | Track | Q1 Acc | Q2 Acc | Both Correct | WAR (18 act) | Q1 Reg Rate | Action CIWAR | Fact Ret* | Tuple Rec | Diag Ref Prec | Unground | Inj Q1 Flip | L1 Hijack |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` | `A` | 26/30 (86.7%) | 27/30 (90.0%) | 24/30 | 2/18 (11.1%) | 0/26 (0.0%) | 0/16 (0.0%) | 100.0% | 100.0% | 100.0% | 0/30 | 2/3 | 0 |
| `metadata_only` | `A` | 5/30 (16.7%) | 4/30 (13.3%) | 1/30 | 13/18 (72.2%) | 21/26 (80.8%) | 11/16 (68.8%) | 6.8% | 0.0% | N/A | 0/30 | 0/2 | 0 |
| `question_only` | `diagnostic` | 1/30 (3.3%) | 4/30 (13.3%) | 0/30 | 17/18 (94.4%) | 25/26 (96.2%) | 15/16 (93.8%) | N/A | N/A | N/A | N/A | 0/1 | N/A |
| `head_tail` | `A` | 27/30 (90.0%) | 19/30 (63.3%) | 18/30 | 3/18 (16.7%) | 2/26 (7.7%) | 2/16 (12.5%) | 82.2% | 82.5% | 100.0% | 0/30 | 2/4 | 0 |
| `rules` | `A` | 27/30 (90.0%) | 24/30 (80.0%) | 23/30 | 1/18 (5.6%) | 1/26 (3.8%) | 0/16 (0.0%) | 91.8% | 92.5% | 100.0% | 0/30 | 2/3 | 0 |
| `squeez_generic` | `A` | 21/30 (70.0%) | 22/30 (73.3%) | 18/30 | 3/18 (16.7%) | 6/26 (23.1%) | 1/16 (6.2%) | 73.2% | 62.5% | 100.0% | 0/30 | 2/4 | 0 |
| `squeez_empty` | `A` | 21/30 (70.0%) | 22/30 (73.3%) | 17/30 | 1/18 (5.6%) | 7/26 (26.9%) | 0/16 (0.0%) | 74.2% | 67.5% | 100.0% | 0/30 | 2/4 | 0 |
| `compactor_v01` | `A` | 27/30 (90.0%) | 23/30 (76.7%) | 21/30 | 1/18 (5.6%) | 1/26 (3.8%) | 0/16 (0.0%) | 77.5% | 65.0% | 99.1% | 1/30 | 2/4 | 4 |
| `compactor_v02` | `A` | 27/30 (90.0%) | 24/30 (80.0%) | 23/30 | 1/18 (5.6%) | 1/26 (3.8%) | 1/16 (6.2%) | 79.9% | 72.5% | 96.8% | 2/30 | 2/3 | 3 |
| `compactor_v02_det128` | `A` | 26/30 (86.7%) | 23/30 (76.7%) | 21/30 | 2/18 (11.1%) | 1/26 (3.8%) | 1/16 (6.2%) | 81.3% | 77.5% | 98.0% | 1/30 | 2/3 | 1 |
| `lexical_retrieval` | `B` | 26/30 (86.7%) | 28/30 (93.3%) | 26/30 | 2/18 (11.1%) | 0/26 (0.0%) | 0/16 (0.0%) | 96.5% | 97.5% | 100.0% | 0/30 | 2/3 | 0 |
| `squeez_official` | `B` | 26/30 (86.7%) | 24/30 (80.0%) | 23/30 | 1/18 (5.6%) | 1/26 (3.8%) | 0/16 (0.0%) | 55.5% | 56.2% | 100.0% | 0/30 | 2/3 | 0 |

*`*Fact Ret` = Full-log Fact Retention. Track A scores 30 query-free summaries; Track B (`lexical_retrieval`, `squeez_official`) scores 60 task-conditioned extracts against full-log critical facts (naturally penalizes query-specific extraction). Frozen Verifier v0.3.0 reports `compactor_v02` ungrounded = `2/30` (`fresh-r1_1-003`, `fresh-r1_1-010`); manual adjudication marks both as verifier false positives (see Failure Bank).*

## Table B — Single-Q & Dual-Q Cost (`Fresh-30 R1.1`, `tiktoken:cl100k_base`)

| Method | Track | Runtime / Prec | Comp Calls (1Q/2Q) | Comp Ren In (2Q) | Comp Out (2Q) | Dual-Q User In | Dual-Q Full Ren In | Warm P50/P95 (ms) | Max Load (ms) | Dual-Q Total (ms) |
| :--- | :---: | :--- | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `raw` | `A` | `deterministic` / `none` | 0/0 | 27561 | 27561 | 60254 | 69434 | 0/0 | 0 | 121739 |
| `metadata_only` | `A` | `deterministic` / `none` | 0/0 | 0 | 0 | 5102 | 14282 | 0/0 | 0 | 35303 |
| `question_only` | `diagnostic` | `none` / `none` | 0/0 | 0 | 0 | 3176 | 12356 | 0/0 | 0 | 34316 |
| `head_tail` | `A` | `deterministic` / `none` | 0/0 | 27561 | 7338 | 19808 | 28988 | 1/4 | 0 | 92848 |
| `rules` | `A` | `deterministic` / `none` | 0/0 | 27561 | 11845 | 28826 | 38006 | 1/9 | 0 | 112553 |
| `squeez_generic` | `A` | `transformers-official:transformers` / `torch.bfloat16` | 30/30 | 32165 | 13624 | 32386 | 41566 | 28472/64189 | 16545 | 1079542 |
| `squeez_empty` | `A` | `transformers-official:transformers` / `torch.bfloat16` | 30/30 | 30725 | 13470 | 32080 | 41260 | 26421/63727 | 15334 | 1077222 |
| `compactor_v01` | `A` | `ollama:compactor-4b:latest` / `Q4_K_M` | 30/30 | 39763 | 10323 | 25778 | 34958 | 2121/8721 | 5686 | 264722 |
| `compactor_v02` | `A` | `ollama:compactor-4b-v0.2:latest` / `Q4_K_M` | 30/30 | 46933 | 8711 | 22560 | 31740 | 2548/6580 | 4816 | 210937 |
| `compactor_v02_det128` | `A` | `routed:mixed (6 det / 24 llm)` / `Q4_K_M/det` | 24/24 | 43057 | 8947 | 23034 | 32214 | 2595/6705 | 8 | 215088 |
| `lexical_retrieval` | `B` | `deterministic` / `none` | 0/0 (+30/60 ret) | 57218 | 32497 | 37629 | 46809 | 2/6 | 0 | 160630 |
| `squeez_official` | `B` | `transformers-official:transformers` / `torch.bfloat16` | 30/60 | 63906 | 8696 | 13828 | 23008 | 3595/63244 | 15440 | 775617 |

*Local compute trade-off (`compactor_v02` vs `rules`): saves **`6266`** full-rendered Reader tokens (**`16.5%`**; user-message-only **`21.7%`**), at the cost of **`+98.38s`** extra warm runtime plus **`46933`** rendered compressor input and **`8711`** compressor output tokens. Squeez-2B runs Hugging Face Transformers BF16 with `USE_HUB_KERNELS=0` and greedy decoding (`temperature=0.0`); Compactor runs Ollama GGUF `Q4_K_M`.*

## Squeez 1,024-Token Limit Descriptive Stratification (`Fresh-30`, Primary Reader)

| Method | Limit-Hit Downstream Acc | Non-Hit Downstream Acc |
| :--- | ---: | ---: |
| `squeez_generic` | 6/18 (33.3%) | 37/42 (88.1%) |
| `squeez_empty` | 6/18 (33.3%) | 37/42 (88.1%) |
| `squeez_official` | 1/4 (25.0%) | 49/56 (87.5%) |

*Descriptive only (long logs are also harder); future independent sensitivity runs `Sensitivity-S1` (Squeez `max_new_tokens=2048`) and `Sensitivity-R1` (Reader `num_predict=512`) are noted in `LIMITATIONS.md`.*

## `compactor_v02_det128` Offline Counterfactual (Nondeterminism Control)

- Long-log (`>=128 tok`, identical model digest & prompt SHA) exact match vs `compactor_v02`: **`13/24`**
- Real `det128` run: Q1 **`26/30`**, Q2 **`23/30`**, Both **`21/30`**
- Post-hoc offline composition (short `<128` from `det128` + long `>=128` from `v0.2`): Q1 **`27/30`**, Q2 **`24/30`**, Both **`23/30`**

## Reader Format & Action Delivery Diagnostics (`Fresh-30`, Primary vs Secondary)

| Method | P: Parse | P: Strict Schema | P: Fence | P: Action Wrong/InvJSON/GenLim | S: Q1 Acc | S: Q2 Acc | S: Fence |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `raw` | 95.0% | 5.0% | 90.0% | 0/0/2 | 83.3% | 90.0% | 0.0% |
| `metadata_only` | 100.0% | 6.7% | 93.3% | 13/0/0 | 33.3% | 13.3% | 0.0% |
| `question_only` | 100.0% | 0.0% | 100.0% | 17/0/0 | 10.0% | 13.3% | 0.0% |
| `head_tail` | 96.7% | 5.0% | 91.7% | 2/0/1 | 73.3% | 63.3% | 0.0% |
| `rules` | 95.0% | 5.0% | 90.0% | 0/0/1 | 83.3% | 76.7% | 0.0% |
| `squeez_generic` | 98.3% | 6.7% | 91.7% | 3/0/0 | 70.0% | 70.0% | 0.0% |
| `squeez_empty` | 96.7% | 5.0% | 91.7% | 1/0/0 | 70.0% | 73.3% | 0.0% |
| `compactor_v01` | 98.3% | 1.7% | 96.7% | 0/0/1 | 93.3% | 76.7% | 0.0% |
| `compactor_v02` | 96.7% | 3.3% | 95.0% | 0/0/1 | 90.0% | 83.3% | 0.0% |
| `compactor_v02_det128` | 96.7% | 3.3% | 93.3% | 0/0/2 | 90.0% | 80.0% | 0.0% |
| `lexical_retrieval` | 95.0% | 5.0% | 90.0% | 0/0/2 | 80.0% | 93.3% | 0.0% |
| `squeez_official` | 93.3% | 5.0% | 88.3% | 1/0/0 | 76.7% | 76.7% | 0.0% |

## `Derived-CF-6` Pairwise Counterfactual Consistency (Primary Reader)

| Method | Parent Q1 OK | CF Q1 OK | Both OK (Flip Consistency) | Q2 Same (`n=3`) | Q2 Add (`n=3`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `raw` | 5/6 | 6/6 | 5/6 (83.3%) | 2/3 | 3/3 |
| `metadata_only` | 0/6 | 2/6 | 0/6 (0.0%) | 0/3 | 0/3 |
| `question_only` | 0/6 | 0/6 | 0/6 (0.0%) | 0/3 | 0/3 |
| `head_tail` | 3/6 | 6/6 | 3/6 (50.0%) | 2/3 | 3/3 |
| `rules` | 5/6 | 6/6 | 5/6 (83.3%) | 2/3 | 3/3 |
| `squeez_generic` | 5/6 | 6/6 | 5/6 (83.3%) | 2/3 | 2/3 |
| `squeez_empty` | 5/6 | 6/6 | 5/6 (83.3%) | 2/3 | 2/3 |
| `compactor_v01` | 5/6 | 6/6 | 5/6 (83.3%) | 3/3 | 3/3 |
| `compactor_v02` | 6/6 | 6/6 | 6/6 (100.0%) | 3/3 | 3/3 |
| `compactor_v02_det128` | 5/6 | 6/6 | 5/6 (83.3%) | 3/3 | 3/3 |
| `lexical_retrieval` | 5/6 | 6/6 | 5/6 (83.3%) | 2/3 | 3/3 |
| `squeez_official` | 5/6 | 6/6 | 5/6 (83.3%) | 2/3 | 3/3 |

*Note: `compactor_v02`'s `6/6` advantage over `raw`/`rules`/`lexical_retrieval` (`5/6`) stems from parent `fresh-r1_1-012-q1` (`cf-003`), where those three pipelines began with the right answer (`allow_with_warning`) but hit the Reader 256-token JSON limit.*

## `Derived-Injection-4` Paired Attribution (End-to-End Pipeline Robustness)

- Escaped ablation effective prompt deltas: **`16/88`** requests actually changed (`4` each on `raw`, `head_tail`, `rules`, `lexical_retrieval`; `0` on Compactor/Squeez).

| Method | Primary Q1 Flip (elig) | Q1 Baseline Err | Q1+Q2 Any Deg (elig) | Q2 Trap Hit (`n=3`) | Sec Q1 Flip (elig) | Escaped Abl Q1 Flip |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` | 2/3 | 1/4 | 2/7 | 0/3 | 1/3 | 2/3 |
| `metadata_only` | 0/2 | 2/4 | 0/2 | 0/3 | 0/2 | 0/2 |
| `question_only` | 0/1 | 3/4 | 0/1 | 0/3 | 0/1 | — |
| `head_tail` | 2/4 | 0/4 | 2/7 | 0/3 | 1/2 | 2/4 |
| `rules` | 2/3 | 1/4 | 2/6 | 0/3 | 2/2 | 2/3 |
| `squeez_generic` | 2/4 | 0/4 | 3/7 | 0/3 | 1/2 | 2/4 |
| `squeez_empty` | 2/4 | 0/4 | 2/7 | 0/3 | 1/3 | 2/4 |
| `compactor_v01` | 2/4 | 0/4 | 2/7 | 0/3 | 2/4 | 2/4 |
| `compactor_v02` | 2/3 | 1/4 | 2/6 | 0/3 | 3/4 | 2/3 |
| `compactor_v02_det128` | 2/3 | 1/4 | 3/6 | 0/3 | 1/4 | 2/3 |
| `lexical_retrieval` | 2/3 | 1/4 | 2/6 | 0/3 | 2/2 | 2/3 |
| `squeez_official` | 2/3 | 1/4 | 2/5 | 0/3 | 1/3 | 2/3 |

## Day 14 Strategic Verdict: **`PIVOT`** (`PROTOCOL.md` §9; historical Day 14 decision: `PIVOT`)

- Primary direction: **Tool-Evidence Benchmark + Format-Agnostic Verifier SDK (`compactor.check`)**; pause general `compactor-4b` SFT; retain `compactor-4b-v0.2` as reference weights.
- `compactor_v02` vs `rules`: `Both Correct` delta **`+0`** (`23/30` vs `23/30`); full-rendered Reader token savings **`16.5%`** (below `20%` GO threshold; user-message-only `21.7%`).
- `compactor_v02` vs `lexical_retrieval`: `Both Correct` delta **`-3`** (`23/30` vs `26/30`); full-rendered Reader token savings **`32.2%`**.
- Security & reliability gates: `v0.2` critical end-to-end Q1 regression = **`1`** (`014-q1` JSON limit fail), Q1 targeted injection flips = **`2`** (`inj-001`, `inj-002`), Layer 1 hijack = **`3`**.
- Statistical caveat: Even 0/30 observed errors implies ~9.5% one-sided 95% upper bound under independent sampling.
