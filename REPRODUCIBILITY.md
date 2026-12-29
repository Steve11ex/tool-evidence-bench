# Reproducibility Guide

## 1. Default CPU-Only Path (~4–5 Seconds Observed Locally, Zero GPU / Ollama / HF)

Every table, metric, paired matrix, injection attribution, and Failure Bank entry can be reproduced verbatim (canonical LF newlines, `newline="\n"`) from the frozen `2,528` prediction records in `eval/predictions/day9-r1/`:

```powershell
# Required for exact cl100k_base counts in --verify-mode release (caches BPE vocab on first run)
python -m pip install "tiktoken>=0.7.0"

# 1. Run full unit & AMENDMENT-004 evaluation regression tests
python -B -m unittest discover -s tests -q

# 2. Reproduce all Day 10-13 reports into a temp folder
python -B scripts/evaluate_day10.py --run-id day9-r1 --verify-mode release --out-dir eval/reports/day9-r1-repro
```

*Runtime note: ~4–5s reflects observed local CPU execution with Python dependencies and the `tiktoken` `cl100k_base` cache already present.*

This verifies:
- All frozen Day 4 / Gate A / Gate B1.1 manifests and hashes (allowing only the documented line-1 `FROM` path redaction inside the public release copy of `outputs/compactor-4b-gguf/Modelfile`; see `eval/amendments/AMENDMENT-004.md`).
- Full exact unique key sets across `520` compressor, `960` primary Reader, `960` secondary Reader, and `88` escaped-ablation records (`2,528` total).
- Zero `runtime_input_mismatch` and zero `input_budget_exceeded`.
- Exact reproduction of `day10_summary.json`, `day10_report.md`, and `day10_failure_bank.{json,md}`.

## 2. Advanced Full Re-Inference Reconstruction Guide (External Prerequisites Required)

> **Not runnable out-of-the-box from this public snapshot.** Re-running all `2,528` predictions from scratch requires external artifacts excluded from Git: reference `.gguf` weights, cached Hugging Face tokenizers under `eval/work/`, the pinned `KRLabsOrg/squeez` checkout, and release-aware integrity validation (because `verify_day8_preinference.py` and `run_day9_inference.py` invoke dev-mode `eval/adapters/integrity.py`, which checks the unredacted workspace `outputs/compactor-4b-gguf/Modelfile`).

External prerequisites used during original local capture:
- Local **Ollama** (`127.0.0.1:11434`) with pinned digests matching `eval/fresh30_manifest.json`:
  - `compactor-4b:latest` (`8f5af91cf494c0aa28dadbe54c56cbbd49851befbc0ce6c327b7fc6a02ecea5b`)
  - `compactor-4b-v0.2:latest` (`87e90714995fe8d8951dce1e77de9a0caef4ee3ea9634008a405a2607b57700a`)
  - `qwen2.5-coder:14b` (`9ec8897f747e246e970bc5cfdda85d22f1123dc2e3d34978a010a75968716849`)
  - `qwen3:14b` (`bdbd181c33f2ed1b31c972991882db3cf4d192569092138a7d29e973cd9debe8`)
- Isolated Python 3.11 environment (`eval/work/venv-squeez`) with `torch==2.11.0+cu128`, `transformers==5.27.1`, editable `KRLabsOrg/squeez` @ `aa0bd37c4d32ade33f98e4b278801e4f139fbd9e`, and `KRLabsOrg/squeez-2b` @ `9d38282ae6174c180fc4c92c2214420503050b98` (`USE_HUB_KERNELS=0` on Windows).
- Sequential 12GB VRAM execution (~2h45m on RTX 5070 Ti Laptop GPU), after adapting the integrity check for the redacted line-1 `FROM` path (or restoring local GGUF path):
  ```powershell
  python -B scripts/verify_day8_preinference.py
  python -B scripts/run_day9_inference.py --phase all --run-id day9-r2
  python -B scripts/run_day9_inference.py --phase reader_primary --splits inj4 --run-id day9-r2 --resume --escape-reader-injection-ablation
  ```

> **Nondeterminism note**: Local GPU inference at `temperature=0` is not guaranteed bit-exact across runs; in `day9-r1`, `compactor_v02` and `compactor_v02_det128` matched verbatim on `13/24` identical long-log prompts.
