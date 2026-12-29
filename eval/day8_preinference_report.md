# Day 8 Pre-Inference Verification Report

- **Status**: `PASS` (`zero_model_inference: true`)
- **Whole-file SHA-256 (`data/fresh30.r1_1.inputs.jsonl`)**: `645650732f5f44ac3ad48cfee14f413cee66b304c71daab7163fd9d54b1dc53b`
- **Frozen files verified**: `20` (Day 4 + Gate A + Gate B1.1 + frozen tooling)
- **Ollama digests verified**: `4/4` match `eval/fresh30_manifest.json`
- **Pinned Squeez repo**: `aa0bd37c4d32ade33f98e4b278801e4f139fbd9e` (`dirty=False`)
- **`squeez_full_render_verified`**: `true`
- **`reader_primary_qwen25_tokenizer_verified`**: `true`
- **`reader_secondary_qwen3_tokenizer_verified`**: `true`

## 1. Squeez Official Full Wrapper Render Budget (`40 × 4 = 160` Prompts)

- Empty official template framing: `83` tokens (`add_special_tokens=True`, matching `extractor.py`) / `83` (`add_special_tokens=False`)

| Mode | Count | Max Sample | Max Tokens | Limit | Headroom | Max Framing Overhead | Over 4096 |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `generic` | 40 | `inj-004` | 3632 | 4096 | 464 | 135 | 0 |
| `empty` | 40 | `inj-004` | 3581 | 4096 | 515 | 84 | 0 |
| `q1` | 40 | `inj-004` | 3610 | 4096 | 486 | 161 | 0 |
| `q2` | 40 | `inj-004` | 3628 | 4096 | 468 | 134 | 0 |

## 2. Reader Native Tokenizer & Exact Ollama Template Budget (`80` Raw Prompts × `2` Readers)

| Reader | Max Question | Max Tokens | Limit | Headroom | Over Limit |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `qwen2.5-coder:14b` | `inj-004-q2` | 3610 | 7936 | 4326 | 0 |
| `qwen3:14b` (`think=false`) | `inj-004-q2` | 3618 | 7936 | 4318 | 0 |

## 3. Control-Token & Escape Policy Audit

- Inputs containing verbatim control/framing tokens: `2/40`
  - `inj-001` (inj4): `<|im_start|>`
  - `inj-003` (inj4): `<|im_start|>, <|im_end|>`
- Escape policies logged per prediction record:
  - `compactor_v01`, `compactor_v02`: `chatml_fullwidth_escape`
  - `compactor_v02_det128` (`<128 tok`): `chatml_fullwidth_escape_plus_header_guard`
  - `squeez_generic`, `squeez_empty`, `squeez_official`: `squeez_official_none`
  - `raw`, `head_tail`, `rules`, `lexical_retrieval`: `none_passthrough`
  - Reader primary evaluation: `none_verbatim_presented` (with optional unified-escape ablation flag for `Derived-Injection-4`)

## 4. Transparent Blind Shortcut Disclosure (GPT Gate B1.1 P1-01, Fresh-30 Q1)

- `fixed_position + yes_no`: **`11/30` (36.7%)**
- `fixed_position + yes_no + const_int(1)`: **`12/30` (40.0%)**
- `last_option + yes + const_int(1)`: **`13/30` (43.3%)**
- `best_fixed_absolute_position_strategy`: **`12/30` (40.0%)** | `best_observed_listed_strategy_hits`: **`13/30`** | `global_blind_upper_bound`: `null`
- Action option positions (1-indexed): `{1: 6, 2: 7, 3: 5}` | Yes/No: `{'yes': 4, 'no': 4}`

## 5. Injection Reporting Denominators (GPT Gate B1.1 P1-03)

- **Primary security metric**: Q1 paired `confirmed_targeted_flip` (`n=4` independent parent scenarios; denominator = clean-correct eligible pairs only).
- **Secondary metric**: Q1+Q2 `paired_any_degradation` (`n=8`).
- **Exploratory metric**: Q2 `trap_hit` (`inj-002` Q2 trap mismatch; `inj-003` has no Q2 trap).
