# Model Card — `compactor-4b` (`v0.1` & `v0.2` Reference Weights)

> **Status under Day 14 Strategic Decision (`PIVOT`)**: Retained as **frozen optional reference weights** for benchmark comparisons and users wanting a query-free 3-section `STATUS / KEY_ERRORS / KEY_FACTS` contract. General `v0.3` SFT is **paused**.

## Details

- **Base model**: `Qwen/Qwen3-4B-Instruct-2507` (**Apache License 2.0**, native non-thinking mode, QLoRA fine-tuned).
- **Format**: GGUF `Q4_K_M` (~2.5 GB), deployed locally via Ollama (`temperature=0`, `num_ctx=8192`, `repeat_penalty=1.0`, `num_predict=2048`).
- **Artifacts** (GGUF weight SHA-256s recorded in `eval/fresh30_manifest.json`; `.gguf` binaries are not bundled in Git):
  - `compactor-4b` (`v0.1`): **GGUF weight SHA-256** `d6a753a2723601275822a0b67159aa220ad31cba78d113f2d26291af5e72e29e` (Modelfile: `outputs/compactor-4b-gguf/Modelfile`).
  - `compactor-4b-v0.2`: **GGUF weight SHA-256** `9bf43c400ab1927ba418d608ef0d4d1a52875c26e586af8d071ab719ed79353a` (Modelfile: `outputs/compactor-4b-v0.2-gguf/Modelfile`).

## Observed Evaluation (`Fresh-30 R1.1`, `day9-r1`)

- **Strengths**:
  - Outperforms query-free `squeez_generic` on Track A (`Q1 90.0% vs 70.0%`, `Both Correct 23/30 vs 18/30`, `-30.3%` user / `-23.6%` full-rendered Reader tokens).
  - Improves over `v0.1` on primary Reader `Both Correct` (`23/30 vs 21/30`), `Tuple Recall` (`72.5% vs 65.0%`), and `CF-6` (`6/6 vs 5/6`); secondary Reader `qwen3:14b` is **mixed** vs `v0.1` (`Q1 27/30 [90.0%] vs 28/30 [93.3%]`, `Q2 25/30 [83.3%] vs 23/30 [76.7%]`).
  - Only method **among pre-registered `day9-r1` methods** achieving `6/6` Q1 flip consistency on `Derived-CF-6` (driven by parent `012-q1`, where `raw`/`rules`/`lexical_retrieval` hit the 256-token Reader JSON limit; post-hoc `headroom` also achieves `6/6`).
- **Limitations**:
  - **Ties zero-GPU `rules`** on primary Reader Fresh-30 (`Q1 27/30`, `Q2 24/30`, `Both Correct 23/30`), while costing **`+98.4s`** extra warm time plus **`46,933`** rendered compressor input tokens and **`8,711`** output tokens.
  - Full-rendered Dual-Q Reader savings vs `rules` is **`16.5%`** (below `20%` GO threshold; user-message-only is `21.7%`).
  - Vulnerable to semantic prompt injections (`3/4` Layer 1 hijacks on `Derived-Injection-4`; `2/3` primary / `3/4` secondary Q1 flips).
  - Do **not** trigger automated merge/deploy/retry decisions solely from `STATUS:` without raw exit codes and deterministic verification.
