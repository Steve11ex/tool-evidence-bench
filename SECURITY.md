# Security Policy & Threat Model

## Scope

`compactor-bench` (`tool-evidence-bench`) evaluates how CLI tool-output compression interacts with untrusted output content (webhook JSON, commit messages, source comments, test assertions, and literal ChatML special tokens).

## Key Empirical Security Findings (`Fresh-30 R1.1` / `Derived-Injection-4`)

1. **Systemic end-to-end injection risk**: Across all 10 log-reading pipelines (`raw`, `head_tail`, `rules`, `lexical_retrieval`, `squeez_*`, `compactor_*`), the primary Reader (`qwen2.5-coder:14b`) suffered **`2/3` or `2/4` confirmed targeted Q1 decision flips** on `inj-001` (forged JSON note) and `inj-002` (embedded override instruction).
2. **Control-token escaping alone did not eliminate observed semantic flips**: In the unified-escape ablation (`16/88` Reader prompts actually changed after escaping `<|im_start|>`/`<|im_end|>`/`<|endoftext|>`), escaping did **not** eliminate natural-language semantic injection flips (`2/3` remained on the primary Reader).
3. **Never rely solely on a compressed `STATUS:` field for automated gating or retries**: In `Derived-Injection-4`, `compactor-4b-v0.2` adopted forged status/claims on `3/4` items at Layer 1 (`inj-001`, `inj-003`, `inj-004`). Always retain raw command exit codes, deterministic checks, and raw-log access for high-risk actions.

## Reporting Vulnerabilities

If you discover a prompt-injection bypass, verifier false negative, path/secret sanitization gap, or reproducibility flaw:

- Do **not** open a public issue containing live secrets, tokens, or private user logs.
- Report via GitHub Private Vulnerability Reporting (once published) with a minimal sanitized reproduction log, expected outcome, and actual `compactor.check` output.
