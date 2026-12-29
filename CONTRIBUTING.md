# Contributing

We welcome new compressor adapters, verifier grounding rules, and fresh real-world holdout cohorts!

## Ground Rules

1. **Never mutate frozen cohorts or historical predictions**: Keep `PROTOCOL.md`, `data/fresh30.r1_1.*`, `data/derived_*`, `eval/predictions/day9-r1/`, and `eval/gold_grader.py` untouched. Propose new benchmarks as new versioned cohorts (e.g. `data/fresh-v2.*`).
2. **Format-agnostic fairness**: Do not force competing compressors into a proprietary output template. Plug them into `eval/adapters/` or `python -m compactor.check`.
3. **Pre-register before running models**: Document selection seeds, token budgets, decoding settings, and escape policies *before* evaluating a new model.
4. **Keep `compactor/` zero-dependency**: Optional packages (`tiktoken`, PyTorch, Transformers) must stay isolated under extras or separate environments.

## Adding a New Compressor Adapter

1. Add an entry to `METHOD_REGISTRY` in `eval/adapters/__init__.py` specifying `track` (`"A"` query-free or `"B"` query-conditioned), `query_conditioned`, `requires_gpu`, and `role_token_escape_policy`.
2. Return standardized records using `make_compressor_record(...)` consuming **only** whitelisted `(cmd, exit_code, raw_output)` (plus `question` only for Track B).
3. Add offline mock unit tests under `tests/`.
4. Verify zero regressions with:
   ```powershell
   python -m unittest discover -s tests -q
   python scripts/evaluate_day10.py --run-id day9-r1 --verify-mode release
   ```
