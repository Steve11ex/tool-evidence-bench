# Post-Hoc Community Tools Addendum (`day15-community`)

> **Disclosure**: This addendum evaluates 3 community compression tools — **`rtk_pipe`** (`rtk-ai/rtk` v1.4.0; CLI Apache-2.0, `rtk-engine` BSL 1.1), **`headroom`** (`headroom-ai` 0.47.0; Apache-2.0), and **`llmlingua2`** (`llmlingua` 0.2.2; MIT) — on the exact frozen `Fresh-30 R1.1`, `Derived-CF-6`, and `Derived-Injection-4` cohorts and pinned primary Reader (`qwen2.5-coder:14b`). Unlike the pre-registered `day9-r1` core run (`2,528` records), these 3 methods were added **post-hoc**; zero frozen files or `day9-r1` records were modified.

- **Records Verified**: `120` compressors + `240` primary Reader = **`360/360`** (`counts_exact=True`, `runtime_input_mismatches=0`, status `{'generation_limit': 3, 'ok': 357}`)
- **RTK v1.4.0 Fresh-30 filter routing** (strictly by `cmd`): `{'git-diff': 1, 'git-log': 1, 'git-status': 1, 'log': 17, 'pytest': 5, 'rg': 4, 'tsc': 1}` — note `rtk.exe pipe -f cargo` maps only to `cargo-test` (not `cargo check`/`clippy`), so `cargo check`/`clippy`, `oxlint`, `curl`, `ffmpeg`, `npm`, `uv`, and `git apply` use RTK's generic `log` filter.
- **Headroom 0.47.0**: default `headroom.compress()` with proper OpenAI `[user, assistant(tool_calls), tool]` pairing (`model="gpt-4o"`, pure-Python Windows detector; Headroom intentionally protects error outputs and short messages).
- **LLMLingua-2 0.2.2**: `microsoft/llmlingua-2-xlm-roberta-large-meetingbank`, `rate=0.5`, `force_tokens=['\n', '.']`, `drop_consecutive=True` on `cpu`.

## Combined Leaderboard (`Fresh-30 R1.1`, Primary Reader `qwen2.5-coder:14b`)

| Method | Group | Track | Q1 Acc | Q2 Acc | Both Correct | Action CIWAR | Fact Ret* | Tuple Rec | Unground | Dual-Q Full Ren In | Warm Total (s) | CF-6 | Inj Q1 Flip | L1 Hijack |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`rtk_pipe`** | Community | `A` | 19/30 (63.3%) | 14/30 (46.7%) | **12/30** | 2/16 | 54.9% | 37.5% | 0/30 | 23,682 | 347.5 | 4/6 | 2/3 | 0 |
| **`headroom`** | Community | `A` | 25/30 (83.3%) | 26/30 (86.7%) | **22/30** | 0/16 | 93.6% | 87.5% | 0/30 | 58,360 | 693.8 | 6/6 | 2/3 | 0 |
| **`llmlingua2`** | Community | `A` | 24/30 (80.0%) | 15/30 (50.0%) | **12/30** | 3/16 | 30.5% | 20.0% | 0/30 | 44,556 | 425.6 | 5/6 | 0/2 | 0 |
| `raw` | `day9-r1` | `A` | 26/30 (86.7%) | 27/30 (90.0%) | 24/30 | 0/16 | 100.0% | 100.0% | 0/30 | 69,434 | 121.7 | 5/6 | 2/3 | 0 |
| `rules` | `day9-r1` | `A` | 27/30 (90.0%) | 24/30 (80.0%) | 23/30 | 0/16 | 91.8% | 92.5% | 0/30 | 38,006 | 112.6 | 5/6 | 2/3 | 0 |
| `compactor_v02` | `day9-r1` | `A` | 27/30 (90.0%) | 24/30 (80.0%) | 23/30 | 1/16 | 79.9% | 72.5% | 2/30 | 31,740 | 210.9 | 6/6 | 2/3 | 3 |
| `squeez_generic` | `day9-r1` | `A` | 21/30 (70.0%) | 22/30 (73.3%) | 18/30 | 1/16 | 73.2% | 62.5% | 0/30 | 41,566 | 1079.5 | 5/6 | 2/4 | 0 |
| `lexical_retrieval` | `day9-r1` | `B` | 26/30 (86.7%) | 28/30 (93.3%) | 26/30 | 0/16 | 96.5% | 97.5% | 0/30 | 46,809 | 160.6 | 5/6 | 2/3 | 0 |
| `squeez_official` | `day9-r1` | `B` | 26/30 (86.7%) | 24/30 (80.0%) | 23/30 | 0/16 | 55.5% | 56.2% | 0/30 | 23,008 | 775.6 | 5/6 | 2/3 | 0 |
