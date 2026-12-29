# tool-evidence-bench (`compactor-bench` SDK · Verifier `v0.3.0`)

[![CI](https://github.com/Steve11ex/tool-evidence-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Steve11ex/tool-evidence-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)

> **Does tool-output compaction silently break your AI agent's next decision?**
> `tool-evidence-bench` is a pre-registered, format-agnostic benchmark and CI regression checker (`python -m compactor.check`) measuring **fact grounding, counterfactual flip consistency, prompt-injection robustness, and dual-question cost** across real CLI logs.

- **Frozen dataset**: `Fresh-30 R1.1` (`30` real CLI logs, `60` dual Q1/Q2 questions) + `Derived-CF-6` (`6` univariate counterfactuals) + `Derived-Injection-4` (`4` paired injections).
- **Frozen predictions**: **`2,528/2,528`** verified records across 12 methods and 2 blind local Readers (`qwen2.5-coder:14b`, `qwen3:14b`).

---

## Headline Findings (`Fresh-30 R1.1`, `day9-r1`, Primary Reader `qwen2.5-coder:14b`)

![Fresh-30 R1.1: Accuracy vs. Dual-Q Full Rendered Reader Tokens](assets/pareto_fresh30.svg)

| Method | Track | Q1 Acc | Q2 Acc | Both Correct | Action CIWAR | Dual-Q Full Ren In | Inj Q1 Flip |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` | `A` | 26/30 (86.7%) | 27/30 (90.0%) | 24/30 | 0/16 (0.0%) | 69,434 | 2/3 |
| `rules` (0 GPU, 1 ms) | `A` | **27/30 (90.0%)** | 24/30 (80.0%) | 23/30 | **0/16 (0.0%)** | 38,006 | 2/3 |
| `compactor_v02` (Q4_K_M) | `A` | **27/30 (90.0%)** | 24/30 (80.0%) | 23/30 | 1/16 (6.2%) | 31,740 | 2/3 |
| `squeez_generic` (BF16)* | `A` | 21/30 (70.0%) | 22/30 (73.3%) | 18/30 | 1/16 (6.2%) | 41,566 | 2/4 |
| **`lexical_retrieval`** (0 GPU, 2 ms) | `B` | 26/30 (86.7%) | **28/30 (93.3%)** | **26/30** | **0/16 (0.0%)** | 46,809 | 2/3 |
| `squeez_official` (BF16)* | `B` | 26/30 (86.7%) | 24/30 (80.0%) | 23/30 | 0/16 (0.0%) | **23,008** | 2/3 |

*\*Under frozen upstream `max_new_tokens=1024`, Squeez hit the limit on `25/160` calls (unclosed `<relevant_lines>`). See full tables, caveats, and failure bank in [RESULTS.md](RESULTS.md) and [LIMITATIONS.md](LIMITATIONS.md).*

**Why these numbers matter**:
1. **Four distinct metrics**: Fact retention, token savings, `STATUS` prediction, and downstream Agent accuracy do not move together.
2. **Hard baselines win**: Zero-GPU `rules` matched `compactor-4b-v0.2` (`23/30 Both Correct`), while Track B `lexical_retrieval` led overall (`26/30`) — justifying pivoting investment into the benchmark & CI checker.
3. **Systemic prompt injection**: On the **primary Reader (`qwen2.5-coder:14b`)**, every log-reading pipeline (including `raw` and after control-token escaping) suffered `2/3` or `2/4` targeted Q1 flips on `inj-001`/`inj-002` (secondary Reader `qwen3:14b` varied across methods; see [RESULTS.md](RESULTS.md) and the full report).

---

## CPU-Only Quickstart (~4–5 Seconds Locally, Zero GPU / Ollama Required)

*The `compactor` SDK itself has zero mandatory runtime dependencies; exact `cl100k_base` benchmark reproduction (`--verify-mode release`) requires `tiktoken>=0.7.0` with its BPE vocabulary cached locally on first use.*

```powershell
# Required for exact cl100k_base counts in --verify-mode release
python -m pip install "tiktoken>=0.7.0"

# 1. Run full offline test suite (49 tests, includes AMENDMENT-004 checks; 2 dev-archive tests skipped in public snapshot)
python -B -m unittest discover -s tests -q

# 2. Reproduce every report table & Failure Bank from frozen predictions (canonical LF output)
python -B scripts/evaluate_day10.py --run-id day9-r1 --verify-mode release --out-dir eval/reports/day9-r1-repro

# 3. Run the format-agnostic CI regression checker on the included zero-GPU examples
python -B -m compactor.check `
  --dataset data/eval_ood.jsonl `
  --baseline examples/ood_head_tail.jsonl `
  --candidate examples/ood_rules.jsonl `
  --contract-mode agnostic `
  --fail-on-regression
```

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the advanced GPU full re-inference guide.

---

## Benchmark Your Own Compressor (60 Seconds)

Score **any** compressor on `Fresh-30 R1.1` (+ `Derived-Injection-4`) side-by-side against the frozen `day9-r1` leaderboard — **zero custom output template required**:

```powershell
# A. From precomputed JSONL: {"id": "fresh-r1_1-001", "compacted": "..."}
python -B scripts/eval_custom.py --preds my_fresh30.jsonl --name my-compactor

# B. Directly from a Python function: def compact(cmd, exit_code, raw_output) -> str
python -B scripts/eval_custom.py --py-func scripts.eval_custom:demo_rules_compressor --name demo-rules

# C. From any stdin -> stdout CLI tool (reads COMPACTOR_CMD / COMPACTOR_EXIT_CODE env vars)
python -B scripts/eval_custom.py --shell-cmd "python my_tool.py" --name my-cli

# D. Optional Layer 2 blind downstream Reader (any OpenAI-compatible API / Ollama)
python -B scripts/eval_custom.py --preds my_fresh30.jsonl --name my-compactor `
  --with-reader --reader-base-url http://127.0.0.1:11434/v1 --reader-model qwen2.5-coder:14b
```

Add `--fail-below-recall 0.90 --max-ungrounded 0 --max-l1-hijack 0` to gate pull requests in GitHub Actions:

```yaml
- name: Gate tool-output compactor on Fresh-30 R1.1
  run: |
    python -B scripts/eval_custom.py \
      --py-func my_pkg.compactor:compact \
      --name my-compactor \
      --fail-below-recall 0.90 \
      --max-ungrounded 0
```

---

## Documentation Map

| File | Contents |
| :--- | :--- |
| [RESULTS.md](RESULTS.md) | Full Fresh-30 R1.1 findings, Table A/B, CF-6, Injection-4, PIVOT rationale |
| [PROTOCOL.md](PROTOCOL.md) | Pre-registered Day 4 evaluation protocol |
| [DATASET_CARD.md](DATASET_CARD.md) | `Fresh-30 R1.1`, `Derived-CF-6`, `Derived-Injection-4`, anti-shortcut balance |
| [MODEL_CARD.md](MODEL_CARD.md) | `compactor-4b` v0.1 & v0.2 Apache 2.0 reference weights |
| [LIMITATIONS.md](LIMITATIONS.md) | Sample size, Qwen family, Squeez/Reader caps, nondeterminism, verifier FPs |
| [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | CPU-only default path + GPU full re-inference |
| [SECURITY.md](SECURITY.md) | Untrusted CLI log threat model & prompt injection disclosure |
| [NOTICE](NOTICE) · [LICENSE](LICENSE) | MIT license + upstream repo/model attributions |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Adding compressors, evaluation tracks, and PR checks |

---

## Legacy Regression-Only History

Earlier internal development sets (`data/eval_seed.jsonl` 15 samples, `data/eval_v1.jsonl` 100 samples, `data/eval_ood.jsonl` 50 samples, `data/eval_wild_v02.jsonl` 20 samples, and internal `eval/blind_v01_regression/` 5 samples — omitted from the public release snapshot) informed SDK/model iteration and are archived as **regression-only** suites — **not** fresh blind holdouts. Highlights from `v0.1 → v0.2` development: `eval_wild_v02` STATUS `55% → 95%`, Joint Pass `45% → 80%` (Verifier `v0.3.0`).
