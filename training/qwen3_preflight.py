"""Qwen3-4B-Instruct-2507 single-turn SFT preflight. No model forward or file writes.

Supports both:
- Local source-only validation: ``check("data/train.jsonl", tokenizer=None, system=SYSTEM_PROMPT)``
- Full Colab verification (after ``train_on_responses_only``):
  ``report = check("/content/train.jsonl", tokenizer, trainer, system=SYSTEM_PROMPT, count=1200, limit=8192)``
  ``assert report["ok"], report["issues"]``
"""

from __future__ import annotations

import hashlib
import json
import re
from array import array
from collections import defaultdict
from pathlib import Path

END = "<|im_end|>"
START = "<|im_start|>"
SCHEMA = re.compile(
    r"STATUS: (PASS|FAIL|WARN|INFO) \([^\r\n]+\)\r?\nKEY_ERRORS:\r?\n"
    r"((?:- [^\r\n]+\r?\n)+)KEY_FACTS:\r?\n(- [^\r\n]+(?:\r?\n- [^\r\n]+)*)"
)
CONFLICT = re.compile(
    r"unmerged paths|both (?:modified|added|deleted):|(?:added|deleted) by (?:us|them):"
    r"|^\s*(?:u )?(?:DD|AU|UD|UA|DU|AA|UU)\s",
    re.I | re.M,
)


def fingerprint(ids):
    return hashlib.sha256(array("I", ids).tobytes()).digest()


def _to_list(val):
    return val.tolist() if hasattr(val, "tolist") else list(val)


def _iter_batch_samples(batch, pad_id):
    """Yield ``(input_ids, labels, attention_mask)`` per sample for 2D padded or padding-free batches."""
    inputs = _to_list(batch["input_ids"])
    labels = _to_list(batch["labels"])
    if "attention_mask" in batch:
        masks = _to_list(batch["attention_mask"])
        for x, y, mask in zip(inputs, labels, masks):
            yield x, y, mask
        return

    if "packed_seq_lengths" in batch and len(inputs) == 1:
        seq_lens = [int(v) for v in _to_list(batch["packed_seq_lengths"])]
        if seq_lens and isinstance(seq_lens[0], list):
            seq_lens = [int(v) for v in seq_lens[0]]
        x, y = inputs[0], labels[0]
        cur = 0
        for length in seq_lens:
            if length <= 0:
                continue
            seg_x, seg_y = x[cur : cur + length], y[cur : cur + length]
            cur += length
            if all(lab == -100 for lab in seg_y) and all(t in (pad_id, 0) for t in seg_x):
                continue
            yield seg_x, seg_y, [1] * len(seg_x)
        if cur < len(x):
            tail_x, tail_y = x[cur:], y[cur:]
            if any(lab != -100 for lab in tail_y):
                yield tail_x, tail_y, [0] * len(tail_x)
        return

    if "cu_seq_lens_q" in batch and len(inputs) == 1:
        offsets = [int(v) for v in _to_list(batch["cu_seq_lens_q"])]
        x, y = inputs[0], labels[0]
        for a, b in zip(offsets[:-1], offsets[1:]):
            if b <= a:
                continue
            seg_x, seg_y = x[a:b], y[a:b]
            if all(t in (pad_id, 0) for t in seg_x) and all(lab == -100 for lab in seg_y):
                continue
            yield seg_x, seg_y, [0 if t == pad_id else 1 for t in seg_x]
        return

    if "position_ids" in batch:
        positions = _to_list(batch["position_ids"])
        for x, y, pos in zip(inputs, labels, positions):
            if not x:
                continue
            starts = [j for j in range(len(pos)) if j == 0 or (pos[j] == 0 and pos[j - 1] > 0)]
            if len(starts) <= 1:
                yield x, y, [0 if t == pad_id else 1 for t in x]
                continue
            bounds = starts + [len(x)]
            for a, b in zip(bounds[:-1], bounds[1:]):
                seg_x, seg_y = x[a:b], y[a:b]
                if all(t in (pad_id, 0) for t in seg_x) and all(lab == -100 for lab in seg_y):
                    continue
                yield seg_x, seg_y, [0 if t == pad_id else 1 for t in seg_x]
        return

    for x, y in zip(inputs, labels):
        yield x, y, [0 if t == pad_id else 1 for t in x]


def check(path, tokenizer=None, trainer=None, *, system=None, count=1200, limit=8192):
    issues = defaultdict(list)
    expected = defaultdict(list)
    lengths, prompts, answers, git_rows = [], [], [], []
    n = 0

    eos = None
    if tokenizer is not None:
        eos = tokenizer.convert_tokens_to_ids(END)
        if eos != 151645 or tokenizer.eos_token_id != eos or tokenizer.pad_token_id == eos:
            issues["inspect EOS/pad mapping"].append("tokenizer")

    def encode(s):
        return list(tokenizer.encode(s, add_special_tokens=False, truncation=False))

    def render(messages, generate):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=generate
        )

    with Path(path).open(encoding="utf-8-sig") as src:
        for i, line in enumerate(src, 1):
            if not line.strip():
                continue
            n += 1
            try:
                m = json.loads(line)["messages"]
                if [x["role"] for x in m] != ["system", "user", "assistant"]:
                    raise ValueError("roles")
                s, u, a = [x["content"] for x in m]
                if not all(isinstance(x, str) and x.strip() for x in (s, u, a)):
                    raise ValueError("empty or non-string")
            except (ValueError, KeyError, TypeError):
                issues["invalid single-turn messages"].append(i)
                continue
            if system is None:
                system = s
            if s != system:
                issues["system mismatch"].append(i)
            if any(tok in x for tok in (START, END, "<|endoftext|>") for x in (u, a)):
                issues["literal control token in user/answer, inspect escaping"].append(i)
            data = SCHEMA.fullmatch(a.rstrip("\r\n"))
            command = re.search(r"(?mi)^COMMAND:[ \t]*([^\r\n]+)", u)
            code = re.search(r"(?mi)^EXIT_CODE:[ \t]*(-?\d+)[ \t]*\r?$", u)
            raw = u.partition("RAW_OUTPUT:")[2]
            if not (command and code and "RAW_OUTPUT:" in u):
                issues["input headers, adapt parser if needed"].append(i)
            elif data:
                status, errors, facts = data.groups()
                ec = code.group(1)
                if re.findall(r"(?<!\w)exit_code=(-?\d+)(?!\w)", facts) != [ec]:
                    issues["exit_code missing, duplicated or inconsistent"].append(i)
                if re.search(r"\bgit\b.*?\bstatus\b", command.group(1), re.I):
                    git_rows.append(i)
                    if ec == "0" and CONFLICT.search(raw):
                        if status != "WARN" or errors.strip() != "- none" or not re.search(
                            r"unmerged|conflict|both (modified|added|deleted)|by (us|them)"
                            r"|\b(?:DD|AU|UD|UA|DU|AA|UU)\b|冲突|未合并",
                            facts,
                            re.I,
                        ):
                            issues["review git status conflict routing"].append(i)
                if ec == "137" and re.search(r"\bOOM(?:Killed)?\b|out of memory|内存不足", a, re.I):
                    if not re.search(r"\bOOM(?:Killed)?\b|out of memory|内存不足", raw, re.I):
                        issues["review unsupported OOM claim"].append(i)
            if not data or a.count("STATUS:") != 1 or a.count("KEY_ERRORS:") != 1 or a.count("KEY_FACTS:") != 1:
                issues["review three-section schema"].append(i)

            if tokenizer is None:
                continue

            pre = render(m[:2], True)
            full = render(m, False)
            target = f"{START}system\n{s}{END}\n{START}user\n{u}{END}\n{START}assistant\n"
            if pre != target or full != pre + a + END + "\n":
                issues["template differs from single-turn qwen3-instruct"].append(i)
                continue
            ids, p = encode(full), encode(pre)
            if ids[:len(p)] != p or ids.count(eos) != 3 or eos not in ids[len(p):]:
                issues["prefix boundary or EOS count"].append(i)
                continue
            stop = ids.index(eos, len(p)) + 1
            lengths.append(len(ids))
            prompts.append(len(p))
            answers.append(stop - len(p))
            if len(ids) > limit:
                issues["full untruncated sequence over limit"].append(i)
            expected[fingerprint(ids[:stop])].append((i, len(p), ids[stop:]))

    if n != count:
        issues["row count"].append(f"{n} vs {count}")
    for name, values in (("full", lengths), ("prompt", prompts), ("answer+EOS", answers)):
        if values:
            v = sorted(values)
            print(name, "min/p50/p95/max", [v[round((len(v) - 1) * p)] for p in (0, 0.5, 0.95, 1)])
    print("git status candidate lines:", len(git_rows))

    seen = 0
    if trainer is not None and tokenizer is not None:
        pad_id = tokenizer.pad_token_id
        for step, batch in enumerate(trainer.get_train_dataloader(), 1):
            if step == 1:
                print("first batch keys:", sorted(batch.keys()), "input_ids len:", len(_to_list(batch["input_ids"])))
            for row, (x, y, mask) in enumerate(_iter_batch_samples(batch, pad_id)):
                seen += 1
                loc = f"batch {step} row {row}"
                if len(x) != len(y) or len(y) != len(mask) or any(
                    lab != -100 for lab, keep in zip(y, mask) if not keep
                ):
                    issues["bad shape or pad supervision"].append(loc)
                    continue
                ids = [t for t, keep in zip(x, mask) if keep]
                labs = [t for t, keep in zip(y, mask) if keep]
                stop = len(ids) - ids[::-1].index(eos) if eos in ids else 0
                candidates = expected.get(fingerprint(ids[:stop]))
                if not candidates:
                    issues["unmatched input through EOS, inspect truncation/duplication"].append(loc)
                    continue
                i, start, tail = candidates.pop()
                if ids[stop:] not in ([], tail):
                    issues["unexpected tokens after EOS"].append(i)
                if labs[:start] != [-100] * start or labs[start:stop] != ids[start:stop]:
                    issues["prompt leak or answer/EOS masked or changed"].append(i)
                if any(lab not in (-100, tok) for lab, tok in zip(labs[stop:], ids[stop:])):
                    issues["bad trailing labels"].append(i)
        issues["source rows missing from batch pass"].extend(i for rows in expected.values() for i, _, _ in rows)

    issues = {k: v for k, v in issues.items() if v}
    for key, lines in issues.items():
        print(key, len(lines), lines[:25])
    ok = not issues and trainer is not None and tokenizer is not None and seen == n and n > 0
    print(f"source={n} batch_rows={seen} full_check_ok={ok}")
    return {"ok": ok, "issues": issues, "git_status_lines": git_rows, "source": n, "seen": seen}
