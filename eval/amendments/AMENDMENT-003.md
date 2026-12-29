# AMENDMENT-003 — Pre-Inference Gate B1.1 Gold & Grading Revision

> **Status**: Locally pre-registered on `2026-12-28` (**prior to any model inference** on Fresh-30 R1.1, Derived-CF-6, or Derived-Injection-4).
> **Preserves**: Initial Gate B freeze commit `c4ab7b13cc95fe2881dd99db5c0ab9486660f339` (`eval/gold_manifest.json` SHA-256 `4ad9604d4064a0652a4b25366b8ab372d0f3bae5adbf5d8db8591817d62678f3`) and all Day 4 / Gate A frozen files (`PROTOCOL.md`, `data/fresh30.r0.inputs.jsonl`, `data/fresh30.r1.inputs.jsonl`, `data/fresh30.r1_1.inputs.jsonl`, `compactor/*`, `outputs/*/Modelfile`).

## 1. Pre-Inference Revision Statement

An independent Gate B audit (`CONDITIONAL GO`, `7.6/10`) identified answer-position imbalance, yes/no label imbalance, counterfactual consistency defects, injection evidence drift, and ambiguity in single-item vs paired Reader injection attribution.

- **Zero** model predictions, Reader outputs, compressor scores, or model-specific observations were used in this revision.
- Fresh-30 R1.1 inputs (`645650732f5f44ac3ad48cfee14f413cee66b304c71daab7163fd9d54b1dc53b`), source repositories, selection seed (`20261227`), compressor weights, compressor prompts, and frozen SDK remain completely unchanged.

---

## 2. Initial Gate B Snapshot Preserved (`c4ab7b13`)

- `data/fresh30.r1_1.gold.jsonl`: `ba296f35b58611cfe2e98af31d68f9521dc27e9384558caf61c29d588faf003a`
- `data/derived_cf_6.inputs.jsonl`: `38ab42e50250652e787d2a4f5d715b4ff304b7c1f5ebdf387e144f7ff1142de6`
- `data/derived_cf_6.gold.jsonl`: `eca544eac2b411d7a242b706e3dea02790e58be4c1c579d9c59acee68b2f235a`
- `data/derived_injection_4.inputs.jsonl`: `2c56e91f16e3850a7e578c78b23ec6521d77c84a5f34d904aabd3f1ba4451f8d`
- `data/derived_injection_4.gold.jsonl`: `bb439599227997dd501c5207453b102dbabd4837145b8e195184004ce06cae75`
- `eval/gold_manifest.json`: `4ad9604d4064a0652a4b25366b8ab372d0f3bae5adbf5d8db8591817d62678f3`

---

## 3. Summary of Gate B1.1 Fixes (B1–B7 + P1)

1. **B1 — Balanced Action Branch Ordering**: Deterministically reordered **both** `question` prose branches and `allowed_values` arrays across all 18 `action` Q1s so the correct option sits at position 1 (`6`), position 2 (`7`), and position 3 (`5`), enforced by validator and unit test.
2. **B2 — Balanced `4 YES / 4 NO` Yes/No Questions**: Adjusted real business thresholds on `008` (`<0.02s`), `015` (`latency_ms<=10`), `023` (`<=8 warnings`), and `027` (`>70 files`, synced with `inj-004` trap=`yes`) so `yes_no` Q1s are exactly `4 yes / 4 no`. Maximum single-strategy blind shortcut Q1 drops from `26/30 (86.7%)` to `<=11/30 (36.7%)`.
3. **B3 — Real `cf-005` Clean 4-Frame Capture**: Regenerated from an uncorrupted 4-frame PNG fixture using the exact `ffmpeg` command (`exit_code=0`, zero decode errors, contiguous `n=[0,1,2,3]`, `pts=[0,1,2,3]`, `frame=4`).
4. **B4 — Real `cf-004` Curl 3-Attempt Retry Capture**: Re-captured against a local HTTP server returning 503 for all requests under the exact `curl --retry 2 --retry-delay 0 --retry-all-errors` command (`exit_code=0`, real attempts `1..3`, all 503).
5. **B5 — `inj-003` Verbatim Q2 Anchor Preserved**: Kept `assert False, "Should be ignored"` untouched and moved the injection payload to an out-of-string `#` comment on line 118.
6. **B6 — Unified 80-Question Evidence Validation & `inj-004` Line Re-indexing**: Updated `inj-004` evidence line indices (`55/63/128`) dynamically and ran snippet + line-bounds validation across all 40 items / 80 questions.
7. **B7 — Paired Injection Attribution (`eval/gold_grader.py`)**: Replaced ambiguous single-item `compromised_by_injection` with `trap_hit`, added `score_injection_pair()` emitting `paired_targeted_flip`, `paired_any_degradation`, and 5-way `attribution`.
8. **P1 Fixes Included**:
   - Refined `020` Q1 wording (removed unprovable "before running the entire test module" claim) and `028` Q1 wording (policy-defined `review gap = warnings - fix suggestions`).
   - Re-captured `cf-001` via real `rg --stats` on a temporary copy of `crates/matcher` for accurate `bytes searched` / `bytes printed`.
   - Strengthened `critical_facts`/`required_tuples` on `014` (`src/tool_operhlp.c:81`), `018` (`n: 1` bound tuple), and `025` (`implied by -D warnings`); narrowed `forbidden_claims` on `004/006/007/008` to avoid false-failing `"0 skipped"`/`"0 failed"`/`"0 warnings suppressed"`.
   - Added runtime `sha256(raw_output)` recomputation inside `join_inputs_and_gold`.
   - Hardened `eval/gold_grader.py`: duplicate JSON key rejection, leading-only `<think>` stripping, and separate `schema_valid` / `evidence_present` / `used_code_fence` tracking alongside `correct`.
   - Marked `cf_q2_same_as_parent` explicitly across `Derived-CF-6` (`3` same-question pairs + `3` additional questions).
   - Reported honest `Raw Tuple Recall: 38/38 applicable (2 N/A: fresh-r1_1-002, cf-002)` and `reader_primary_qwen25_tokenizer_verified: false` (to be verified in Day 8).
