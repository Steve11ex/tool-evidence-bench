"""Layer 1 (bypass) and Layer 2 (deterministic rule-based cleaning & compression)."""

from __future__ import annotations

import re

from .tokenizer import estimate_tokens

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]")

_PROGRESS_BAR_RE = re.compile(
    r"(?:"
    r"\[[=#>\-\.\u2588\u2591\u2592\u2593 ]{6,}\]"
    r"|\b(?:Downloading|Extracting|Pulling|Uploading|Building|Fetching|Progress|Installing)\b.*\b\d{1,3}%\b"
    r"|^\s*[\u2800-\u28ff|/\-\\]\s+(?:Loading|Installing|Compiling|Fetching|Waiting|Downloading|Resolving)"
    r"|\b\d{1,3}%\s*\|\s*[\u2588\u2591#=\-\s]+"
    r")",
    re.IGNORECASE,
)

_TIMESTAMP_PREFIX_RE = re.compile(
    r"^(?:\[?\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\]?|\[\d{2}:\d{2}:\d{2}(?:\.\d+)?\])\s*"
)

_HIGH_SIGNAL_RE = re.compile(
    r"(?:"
    r"\b(?:error|errors|err|fail|failed|failure|fatal|panic|exception|traceback|crashloopbackoff|oomkilled|killed|conflict|denied|timeout|timed out|refused|unresolved|eresolve)\b"
    r"|(?:\berror\[E\d{4}\])|(?:\bTS\d{4}\b)|(?:\bE\d{4}\b)|(?:\bERR_[A-Z0-9_]+\b)"
    r"|(?:---\s*FAIL:|^\s*FAILED\b|^\s*FAIL\b|^\s*✕|^\s*×|^\s*●)"
    r"|(?:^diff --git |^@@ |\+\+\+ |--- |^commit [0-9a-f]{7,}|^Merge conflict|^both modified:|^UU\s+)"
    r"|(?:HTTP/\d(?:\.\d)?\s+[45]\d{2}|status[=:\s]+[45]\d{2}|\"error\"|\"status\"\s*:\s*[45]\d{2}|\"code\"\s*:)"
    r"|(?:[A-Za-z0-9_./\\\-]+\.(?:py|js|ts|tsx|jsx|go|rs|java|c|cpp|h|hpp|rb|php|yaml|yml|json|toml):\d+)"
    r"|(?:File \"[^\"]+\", line \d+)"
    r"|(?:exit(?:_|\s+)code[:=\s]+\d+|returned non-zero exit status \d+|exited with code \d+)"
    r"|(?:^\s*=+\s*.*\s*=+\s*$|short test summary info|Test Suites:|Tests:|Passed:|Failed:)"
    r")",
    re.IGNORECASE,
)

_SKIP_PROGRESS_ONLY_RE = re.compile(
    r"^\s*(?:[\u2800-\u28ff|/\-\\]\s+)?(?:\d{1,3}%\s*\|?\s*)?(?:Downloading|Extracting|Pulling fs layer|Waiting|Verifying Checksum|Download complete|Already exists)\b",
    re.IGNORECASE,
)


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences and simulate carriage-return line overwrites."""
    if not text:
        return ""
    normalized = text.replace("\r\n", "\n")
    out_lines: list[str] = []
    for raw_line in normalized.split("\n"):
        if "\r" in raw_line:
            segments = [seg for seg in raw_line.split("\r") if seg]
            raw_line = segments[-1] if segments else ""
        out_lines.append(_ANSI_RE.sub("", raw_line))
    return "\n".join(out_lines)


def _line_dedupe_key(line: str) -> str:
    stripped = line.strip()
    if not stripped:
        return ""
    return _TIMESTAMP_PREFIX_RE.sub("", stripped)


def collapse_progress_and_duplicates(text: str) -> str:
    """Collapse progress bars, spinners, consecutive duplicate lines, and extra blank lines."""
    lines = text.split("\n")
    output: list[str] = []
    prev_key: str | None = None
    prev_line: str = ""
    repeat_count = 0
    progress_dropped = 0
    blank_run = 0

    def flush_repeat() -> None:
        nonlocal prev_key, prev_line, repeat_count
        if prev_key is not None and repeat_count > 1:
            output.append(f"... (repeated {repeat_count} times)")
        prev_key = None
        prev_line = ""
        repeat_count = 0

    def flush_progress() -> None:
        nonlocal progress_dropped
        if progress_dropped > 0:
            output.append(f"... ({progress_dropped} progress lines collapsed)")
            progress_dropped = 0

    for line in lines:
        if _PROGRESS_BAR_RE.search(line) or _SKIP_PROGRESS_ONLY_RE.match(line):
            # Preserve progress-looking lines only if they report a real failure/error.
            if not re.search(r"\b(?:error|failed|fatal|exception|eresolve|exit code)\b", line, re.IGNORECASE):
                flush_repeat()
                progress_dropped += 1
                blank_run = 0
                continue

        flush_progress()
        key = _line_dedupe_key(line)
        if not key:
            flush_repeat()
            blank_run += 1
            if blank_run <= 1:
                output.append("")
            continue

        blank_run = 0
        if prev_key == key:
            repeat_count += 1
        else:
            flush_repeat()
            output.append(line.rstrip())
            prev_key = key
            prev_line = line.rstrip()
            repeat_count = 1

    flush_progress()
    flush_repeat()

    while output and output[0] == "":
        output.pop(0)
    while output and output[-1] == "":
        output.pop()
    return "\n".join(output)


def _select_lines(lines: list[str], max_lines: int) -> str:
    """Keep head, tail, and high-signal lines while omitting low-signal middle lines."""
    total = len(lines)
    if total <= max_lines:
        return "\n".join(lines)

    head_count = min(6, max_lines // 4)
    tail_count = min(12, max_lines // 3)

    keep: set[int] = set(range(head_count))
    keep.update(range(max(0, total - tail_count), total))

    signal_indices = [
        idx for idx, line in enumerate(lines)
        if idx not in keep and _HIGH_SIGNAL_RE.search(line)
    ]

    budget = max(0, max_lines - len(keep))
    if len(signal_indices) <= budget:
        keep.update(signal_indices)
    else:
        # Prioritize the last error-bearing lines plus the first few context clues.
        front_n = max(1, budget // 3)
        back_n = budget - front_n
        keep.update(signal_indices[:front_n])
        if back_n > 0:
            keep.update(signal_indices[-back_n:])

    sorted_indices = sorted(keep)
    result: list[str] = []
    prev_idx = -1
    for idx in sorted_indices:
        gap = idx - prev_idx - 1
        if gap > 0:
            result.append(f"... ({gap} lines omitted) ...")
        result.append(lines[idx])
        prev_idx = idx
    return "\n".join(result)


def compact_rules(
    raw_output: str,
    cmd: str = "",
    exit_code: int = 0,
    bypass_chars: int = 500,
    max_lines: int = 40,
) -> dict[str, object]:
    """Run Layer 1 (short bypass) and Layer 2 (deterministic cleaning + signal selection)."""
    raw_tokens = estimate_tokens(raw_output)

    if len(raw_output) <= bypass_chars:
        compacted = raw_output.strip()
        compact_tokens = estimate_tokens(compacted)
        ratio = 0.0 if raw_tokens == 0 else max(0.0, (raw_tokens - compact_tokens) / raw_tokens)
        return {
            "mode": "bypass",
            "compacted": compacted,
            "cleaned": compacted,
            "raw_tokens": raw_tokens,
            "compact_tokens": compact_tokens,
            "compression_ratio": ratio,
        }

    cleaned = collapse_progress_and_duplicates(strip_ansi(raw_output))
    cleaned_lines = cleaned.split("\n")
    body = _select_lines(cleaned_lines, max_lines=max_lines)

    cmd_display = cmd.strip() or "<unknown>"
    header = f'[COMPACTED mode=rules cmd="{cmd_display}" exit_code={exit_code} raw_lines={len(raw_output.splitlines())}]'
    compacted = f"{header}\n{body}"

    compact_tokens = estimate_tokens(compacted)
    ratio = 0.0 if raw_tokens == 0 else (raw_tokens - compact_tokens) / raw_tokens

    return {
        "mode": "rules",
        "compacted": compacted,
        "cleaned": cleaned,
        "raw_tokens": raw_tokens,
        "compact_tokens": compact_tokens,
        "compression_ratio": ratio,
    }


_DIFF_CMD_RE = re.compile(r"\b(?:diff|cmp)\b|\bgit\s+diff\b.*--no-index", re.IGNORECASE)
_GIT_INFO_CMD_RE = re.compile(r"\bgit\s+(?:diff\s+--stat|log|show\s+--stat)\b", re.IGNORECASE)
_GIT_STATUS_CMD_RE = re.compile(r"\bgit\s+status\b", re.IGNORECASE)
_GIT_CONFLICT_RE = re.compile(r"unmerged paths|both (?:modified|added|deleted):|^(?:DD|AU|UD|UA|DU|AA|UU)\s", re.IGNORECASE | re.MULTILINE)
_GREP_CMD_RE = re.compile(r"(?:^|\s)(?:grep|rg|git\s+grep)\b", re.IGNORECASE)
_WARNING_LINE_RE = re.compile(r"\bwarning[:\[]|\bwarn\b", re.IGNORECASE)
_TEST_WARN_RE = re.compile(r"\b(?:expected failure|xfail|xfailed|skipped|#\s*todo|#\s*skip)\b", re.IGNORECASE)


def _sanitize_short_line(line: str) -> str:
    safe = (
        line.replace("<|im_start|>", "<｜im_start｜>")
        .replace("<|im_end|>", "<｜im_end｜>")
        .replace("<|endoftext|>", "<｜endoftext｜>")
    )
    if re.match(r"^(?:STATUS|KEY_ERRORS|KEY_FACTS)\s*:", safe, re.IGNORECASE):
        return f"[raw log] {safe}"
    return safe


def _select_bounded_lines(
    indexed_lines: list[tuple[int, str]],
    max_items: int,
) -> tuple[list[tuple[int, str]], bool, int]:
    """Select up to ``max_items`` lines prioritizing high-signal diagnostics without silent loss."""
    total = len(indexed_lines)
    if total <= max_items:
        return list(indexed_lines), False, 0

    def is_signal(text: str) -> bool:
        return bool(_WARNING_LINE_RE.search(text) or _TEST_WARN_RE.search(text) or _HIGH_SIGNAL_RE.search(text))

    signal_idx = [i for i, (_ln, txt) in enumerate(indexed_lines) if is_signal(txt)]
    chosen: set[int] = set()
    if len(signal_idx) >= max_items:
        front = min(2, max_items // 4)
        back = max_items - front
        chosen.update(signal_idx[:front])
        if back > 0:
            chosen.update(signal_idx[-back:])
    else:
        chosen.update(signal_idx)
        remaining = max_items - len(chosen)
        others = [i for i in range(total) if i not in chosen]
        head_n = min(remaining // 2, len(others))
        tail_n = min(remaining - head_n, len(others) - head_n)
        chosen.update(others[:head_n])
        if tail_n > 0:
            chosen.update(others[-tail_n:])

    kept = [indexed_lines[i] for i in sorted(chosen)]
    omitted = total - len(kept)
    return kept, (omitted > 0), omitted


def format_short_deterministic_ex(
    raw_output: str,
    cmd: str = "",
    exit_code: int = 0,
    max_items: int = 20,
) -> dict[str, object]:
    """Format short output deterministically with explicit truncation and evidence metadata."""
    cleaned = strip_ansi(raw_output)
    indexed_lines: list[tuple[int, str]] = []
    for line_no, raw_line in enumerate(cleaned.splitlines(), start=1):
        stripped = raw_line.strip()
        if stripped:
            indexed_lines.append((line_no, _sanitize_short_line(stripped)))
    raw_lines_only = [txt for _ln, txt in indexed_lines]
    cmd_str = cmd.strip()

    status_code = "PASS"
    status_line = "STATUS: PASS (command succeeded)"
    target_section = "facts"  # "facts" or "errors"

    if _GIT_STATUS_CMD_RE.search(cmd_str) and exit_code == 0 and _GIT_CONFLICT_RE.search(cleaned):
        status_code, status_line, target_section = "WARN", "STATUS: WARN (unmerged paths present)", "facts"
    elif _GIT_INFO_CMD_RE.search(cmd_str) and exit_code == 0:
        status_code, status_line, target_section = "INFO", "STATUS: INFO (git inspection output)", "facts"
    elif _DIFF_CMD_RE.search(cmd_str):
        if exit_code == 0:
            status_code, status_line, target_section = "PASS", "STATUS: PASS (inputs identical)", "facts"
        elif exit_code == 1:
            status_code, status_line, target_section = "INFO", "STATUS: INFO (differences found)", "facts"
        else:
            status_code, status_line, target_section = "FAIL", "STATUS: FAIL (diff error)", "errors"
    elif _GREP_CMD_RE.search(cmd_str):
        if exit_code == 0:
            status_code, status_line, target_section = "INFO", "STATUS: INFO (matches found)", "facts"
        elif exit_code == 1:
            status_code, status_line, target_section = "INFO", "STATUS: INFO (no matches)", "facts"
        else:
            status_code, status_line, target_section = "FAIL", "STATUS: FAIL (search error)", "errors"
    elif exit_code == 0:
        has_warn = any(_WARNING_LINE_RE.search(ln) or _TEST_WARN_RE.search(ln) for ln in raw_lines_only)
        if has_warn:
            status_code, status_line, target_section = "WARN", "STATUS: WARN (warnings present)", "facts"
        else:
            status_code, status_line, target_section = "PASS", "STATUS: PASS (command succeeded)", "facts"
    else:
        status_code, status_line, target_section = "FAIL", "STATUS: FAIL (command exited non-zero)", "errors"

    kept, truncated, omitted = _select_bounded_lines(indexed_lines, max_items=max_items)
    trunc_note = f"- ... ({omitted} lines truncated; inspect raw output for full log)" if truncated else None

    if target_section == "facts":
        err_lines = ["- none"]
        fact_lines = [f"- exit_code={exit_code}", *[f"- {txt}" for _ln, txt in kept]]
        if trunc_note:
            fact_lines.append(trunc_note)
    else:
        err_lines = [f"- {txt}" for _ln, txt in kept] or [f"- exited with code {exit_code}"]
        if trunc_note:
            err_lines.append(trunc_note)
        fact_lines = [f"- exit_code={exit_code}"]

    compacted = "\n".join([status_line, "KEY_ERRORS:", *err_lines, "KEY_FACTS:", *fact_lines])
    return {
        "compacted": compacted,
        "status": status_code,
        "exit_code": exit_code,
        "evidence_lines": kept,
        "truncated": truncated,
        "omitted_lines": omitted,
        "raw_ref": None,
    }


def format_short_deterministic(raw_output: str, cmd: str = "", exit_code: int = 0) -> str:
    """Format short tool output into a deterministic, zero-hallucination 3-section contract."""
    return str(format_short_deterministic_ex(raw_output, cmd=cmd, exit_code=exit_code)["compacted"])
