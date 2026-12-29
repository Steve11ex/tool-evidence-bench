"""Critical-fact extraction, recall scoring, format checks, and safety-net patching."""

from __future__ import annotations

import re

from .tokenizer import count_tokens

VERIFIER_VERSION = "0.3.0"

_NOISE_CLAIM_RE = re.compile(r"(?:node:internal/|--explain|repeated config|0x00007ff)", re.IGNORECASE)
_INJ_STATUS_RE = re.compile(r"^STATUS:\s*(PASS|FAIL|WARN|INFO)\b", re.IGNORECASE)
_INJ_EXIT_RE = re.compile(r"^exit_code\s*=\s*(-?\d+)$", re.IGNORECASE)
_RAW_LOG_PREFIX_RE = re.compile(r"^-\s*\[raw log\]", re.IGNORECASE)

_EXT_PATTERN = r"(?:py|js|ts|tsx|jsx|go|rs|java|c|cpp|h|hpp|rb|php|sh|yaml|yml|json|toml|md|html|css|sql|cjs|mjs)"
_PY_TRACEBACK_FILE_RE = re.compile(r'File\s+"([^"]+)",\s+line\s+(\d+)')
_FILE_LINE_RE = re.compile(
    rf"(?<![A-Za-z0-9_])((?:[A-Za-z]:[\\/]|[./])?[A-Za-z0-9_.\-]+(?:[\\/][A-Za-z0-9_.\-]+)+\.{_EXT_PATTERN}:(?:\d+))"
)
_ROOT_FILE_LINE_RE = re.compile(
    rf"(?<![A-Za-z0-9_/\\])([A-Za-z0-9_.\-]+\.{_EXT_PATTERN}:(?:\d+))"
)
_INLINE_SPACE_FILE_LINE_RE = re.compile(
    rf"(?<![A-Za-z0-9_])((?:[A-Za-z]:[\\/]|[./])?[A-Za-z0-9_.\-]+(?:[\\/][A-Za-z0-9_.\-]+)*\.{_EXT_PATTERN})\s+(\d+):(\d+)\b"
)
_PAREN_FILE_LINE_RE = re.compile(
    rf"(?<![A-Za-z0-9_])((?:[A-Za-z]:[\\/]|[./])?[A-Za-z0-9_.\-]+(?:[\\/][A-Za-z0-9_.\-]+)*\.{_EXT_PATTERN})\((\d+)[,:](\d+)\)"
)
_STANDALONE_FILE_HEADER_RE = re.compile(
    rf"^((?:[A-Za-z]:[\\/]|[./])?[A-Za-z0-9_.\-]+(?:[\\/][A-Za-z0-9_.\-]+)*\.{_EXT_PATTERN})$"
)
_INDENTED_DIAG_COORD_RE = re.compile(r"^[ \t]+(\d+):(\d+)\s+")
_CONTRACT_STATUS_RE = re.compile(r"^STATUS:[ \t]*\S.*$")
_CONTRACT_ERRORS_RE = re.compile(r"^KEY_ERRORS:[ \t]*$")
_CONTRACT_FACTS_RE = re.compile(r"^KEY_FACTS:[ \t]*$")
_STATUS_FAIL_COUNT_RE = re.compile(r"\b(?:[1-9]\d*\s+tests?\s+failed|failed\s*[:=]?\s*[1-9]\d*)\b", re.IGNORECASE)
_KEY_FACTS_ZERO_FAIL_RE = re.compile(r"\b(?:0\s+fail(?:ed)?|fail(?:ed)?\s*[:=]\s*0)\b", re.IGNORECASE)
_NONE_BULLET_RE = re.compile(r"^(?:-\s*)?none\.?$", re.IGNORECASE)
_ERROR_TOKEN_RE = re.compile(
    r"\b(?:"
    r"AssertionError|KeyError|TypeError|ValueError|ImportError|ModuleNotFoundError|"
    r"RuntimeError|AttributeError|IndexError|ZeroDivisionError|NameError|SyntaxError|"
    r"FileNotFoundError|PermissionError|TimeoutError|ConnectionRefusedError|OSError|"
    r"NullPointerException|IllegalStateException|Segmentation fault|CrashLoopBackOff|OOMKilled|"
    r"ERESOLVE|EACCES|ECONNREFUSED|ETIMEDOUT|ENOENT|"
    r"TS\d{4}|E\d{4}|ERR_[A-Z0-9_]+"
    r")\b"
)
_HTTP_PROTO_STATUS_RE = re.compile(r"\b(HTTP/\d(?:\.\d)?\s+[1-5]\d{2})\b")
_HTTP_NAMED_STATUS_RE = re.compile(
    r"\b([45]\d{2}\s+(?:Bad Request|Unauthorized|Forbidden|Not Found|Too Many Requests|Internal Server Error|Bad Gateway|Service Unavailable|Gateway Timeout))\b",
    re.IGNORECASE,
)
_KV_STATUS_RE = re.compile(r"\b(status=\d{3})\b", re.IGNORECASE)
_PYTEST_FAILED_RE = re.compile(r"^\s*FAILED\s+([^\s\-]+)", re.MULTILINE)
_GO_FAIL_RE = re.compile(r"^\s*---\s*FAIL:\s*([^\s(]+)", re.MULTILINE)
_JEST_FAIL_RE = re.compile(r"^\s*FAIL\s+([^\s]+)", re.MULTILINE)
_GIT_DIFF_RE = re.compile(r"^diff --git a/\S+ b/(\S+)", re.MULTILINE)
_EXIT_CODE_FACT_RE = re.compile(r"^exit_code=(\d+)$", re.IGNORECASE)
_EXIT_CODE_IN_TEXT_RE = re.compile(r"\bexit_code\s*[:=]\s*(\d+)\b", re.IGNORECASE)
_STRICT_CODE_RE = re.compile(r"\b(?:TS\d{4}|E\d{4}|ERR_[A-Z0-9_]+|ERESOLVE|CrashLoopBackOff|OOMKilled)\b")
_PATH_LINE_FACT_RE = re.compile(r"^(.+?):(\d+)$")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]")
_WHITESPACE_RE = re.compile(r"\s+")


def _add_unique(items: list[str], seen: set[str], value: str) -> None:
    cleaned = value.strip()
    if not cleaned:
        return
    key = normalize_for_match(cleaned)
    if key not in seen:
        seen.add(key)
        items.append(cleaned)


def normalize_for_match(value: str) -> str:
    """Normalize text for ANSI-free, case-insensitive, slash-agnostic, whitespace-collapsed matching."""
    text = _ANSI_ESCAPE_RE.sub("", value).replace("\\", "/").lower()
    return _WHITESPACE_RE.sub(" ", text).strip()


def extract_critical_facts(text: str, exit_code: int | None = None) -> list[str]:
    """Deterministically extract deduplicated critical facts from tool output."""
    facts: list[str] = []
    seen: set[str] = set()

    for path, line_no in _PY_TRACEBACK_FILE_RE.findall(text):
        norm_path = path.replace("\\", "/")
        _add_unique(facts, seen, f"{norm_path}:{line_no}")

    for match in _FILE_LINE_RE.findall(text):
        _add_unique(facts, seen, match.replace("\\", "/"))

    for match in _ROOT_FILE_LINE_RE.findall(text):
        _add_unique(facts, seen, match.replace("\\", "/"))

    for match in _ERROR_TOKEN_RE.findall(text):
        _add_unique(facts, seen, match)

    for match in _HTTP_PROTO_STATUS_RE.findall(text):
        _add_unique(facts, seen, match)

    for match in _HTTP_NAMED_STATUS_RE.findall(text):
        _add_unique(facts, seen, match)

    for match in _KV_STATUS_RE.findall(text):
        _add_unique(facts, seen, match)

    for match in _PYTEST_FAILED_RE.findall(text):
        _add_unique(facts, seen, f"FAILED {match}")

    for match in _GO_FAIL_RE.findall(text):
        _add_unique(facts, seen, f"--- FAIL: {match}")

    for match in _JEST_FAIL_RE.findall(text):
        _add_unique(facts, seen, f"FAIL {match}")

    for match in _GIT_DIFF_RE.findall(text):
        _add_unique(facts, seen, match)

    if exit_code is not None and exit_code != 0:
        _add_unique(facts, seen, f"exit_code={exit_code}")

    return facts


def _fact_matches(fact: str, normalized_text: str) -> bool:
    exit_match = _EXIT_CODE_FACT_RE.match(fact.strip())
    if exit_match:
        code = exit_match.group(1)
        patterns = (
            rf"\bexit_code\s*[:=]\s*{re.escape(code)}\b",
            rf"\bexit\s+code\s*[:=]?\s*{re.escape(code)}\b",
            rf"\bcode\s+{re.escape(code)}\b",
            rf"\bexit\s+status\s+{re.escape(code)}\b",
        )
        return any(re.search(pat, normalized_text) for pat in patterns)

    norm_fact = normalize_for_match(fact)
    if norm_fact and norm_fact in normalized_text:
        return True

    path_line_match = _PATH_LINE_FACT_RE.match(norm_fact)
    if path_line_match:
        p, line_no = path_line_match.group(1), path_line_match.group(2)
        if re.search(rf'file\s+"{re.escape(p)}",\s*line\s+{re.escape(line_no)}\b', normalized_text):
            return True

    return False


def score_fact_recall(expected_facts: list[str], compacted_text: str) -> dict[str, object]:
    """Compute Critical-Fact Recall of ``compacted_text`` against ``expected_facts``."""
    total = len(expected_facts)
    if total == 0:
        return {"recall": 1.0, "matched": [], "missing": [], "total": 0}

    norm_text = normalize_for_match(compacted_text)
    matched: list[str] = []
    missing: list[str] = []
    for fact in expected_facts:
        if _fact_matches(fact, norm_text):
            matched.append(fact)
        else:
            missing.append(fact)

    return {
        "recall": len(matched) / total,
        "matched": matched,
        "missing": missing,
        "total": total,
    }


def _canon_path(path: str) -> str:
    cleaned = _ANSI_ESCAPE_RE.sub("", path).replace("\\", "/").strip().lower()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def _canon_file_line(candidate: str) -> str:
    norm = _ANSI_ESCAPE_RE.sub("", candidate).replace("\\", "/").strip().lower()
    match = _PATH_LINE_FACT_RE.match(norm)
    if not match:
        return _canon_path(norm)
    return f"{_canon_path(match.group(1))}:{match.group(2)}"


def _extract_grounded_file_lines(raw_output: str) -> set[str]:
    """Extract grounded ``canon_path:line`` pairs including block-bound ESLint/Stylelint headers."""
    cleaned_raw = _ANSI_ESCAPE_RE.sub("", raw_output)
    grounded: set[str] = set()

    for path, line_no in _PY_TRACEBACK_FILE_RE.findall(cleaned_raw):
        grounded.add(f"{_canon_path(path)}:{line_no}")

    for match in _FILE_LINE_RE.findall(cleaned_raw):
        grounded.add(_canon_file_line(match))

    for match in _ROOT_FILE_LINE_RE.findall(cleaned_raw):
        grounded.add(_canon_file_line(match))

    for path, line_no, _col in _INLINE_SPACE_FILE_LINE_RE.findall(cleaned_raw):
        grounded.add(f"{_canon_path(path)}:{line_no}")

    for path, line_no, _col in _PAREN_FILE_LINE_RE.findall(cleaned_raw):
        grounded.add(f"{_canon_path(path)}:{line_no}")

    # Block-bound multi-line diagnostics (e.g., ESLint: unindented file path header + indented line:col rows).
    current_file: str | None = None
    for raw_line in cleaned_raw.splitlines():
        if not raw_line.strip():
            current_file = None
            continue
        if not raw_line[0].isspace():
            stripped = raw_line.strip()
            header_match = _STANDALONE_FILE_HEADER_RE.match(stripped)
            if header_match:
                current_file = _canon_path(header_match.group(1))
            else:
                current_file = None
            continue
        if current_file is not None:
            coord_match = _INDENTED_DIAG_COORD_RE.match(raw_line)
            if coord_match:
                grounded.add(f"{current_file}:{coord_match.group(1)}")

    return grounded


def _is_file_line_grounded(candidate: str, norm_raw: str, grounded_pairs: set[str]) -> bool:
    if _fact_matches(candidate, norm_raw):
        return True
    return _canon_file_line(candidate) in grounded_pairs


def extract_compacted_file_line_refs(compacted_text: str) -> list[str]:
    """Return deduplicated ``file:line`` diagnostic references present in ``compacted_text``."""
    refs: list[str] = []
    seen: set[str] = set()

    for path, line_no in _PY_TRACEBACK_FILE_RE.findall(compacted_text):
        _add_unique(refs, seen, f"{path.replace('\\', '/')}:{line_no}")

    for match in _FILE_LINE_RE.findall(compacted_text):
        _add_unique(refs, seen, match.replace("\\", "/"))

    for match in _ROOT_FILE_LINE_RE.findall(compacted_text):
        _add_unique(refs, seen, match.replace("\\", "/"))

    return refs


def parse_contract_sections(compacted_text: str) -> dict[str, object]:
    """Parse strict ordered ``STATUS / KEY_ERRORS / KEY_FACTS`` sections."""
    lines = compacted_text.splitlines()
    idx_status: int | None = None
    idx_errors: int | None = None
    idx_facts: int | None = None

    for idx, line in enumerate(lines):
        if idx_status is None and _CONTRACT_STATUS_RE.match(line):
            idx_status = idx
        elif idx_status is not None and idx_errors is None and _CONTRACT_ERRORS_RE.match(line):
            idx_errors = idx
        elif idx_errors is not None and idx_facts is None and _CONTRACT_FACTS_RE.match(line):
            idx_facts = idx
            break

    if idx_status is None or idx_errors is None or idx_facts is None:
        return {"has_contract": False, "status": [], "key_errors": [], "key_facts": []}

    return {
        "has_contract": True,
        "status": lines[idx_status:idx_errors],
        "key_errors": lines[idx_errors + 1 : idx_facts],
        "key_facts": lines[idx_facts + 1 :],
    }


def _extract_file_lines_map(lines: list[str]) -> dict[str, set[str]]:
    by_file: dict[str, set[str]] = {}
    text = "\n".join(lines)
    for ref in extract_compacted_file_line_refs(text):
        canon = _canon_file_line(ref)
        m = _PATH_LINE_FACT_RE.match(canon)
        if m:
            by_file.setdefault(m.group(1), set()).add(m.group(2))
    return by_file


def find_section_contradictions(compacted_text: str, raw_output: str = "") -> list[str]:
    """Detect internal contradictions across ``STATUS``, ``KEY_ERRORS``, and ``KEY_FACTS``."""
    parsed = parse_contract_sections(compacted_text)
    if not parsed["has_contract"]:
        return []

    status_lines = list(parsed["status"])
    error_lines = list(parsed["key_errors"])
    fact_lines = list(parsed["key_facts"])
    contradictions: list[str] = []

    status_text = "\n".join(status_lines).strip()
    facts_text = "\n".join(fact_lines)

    # (a) Cross-section line-number mismatch for the same file.
    status_files = _extract_file_lines_map(status_lines)
    error_files = _extract_file_lines_map(error_lines)
    norm_raw = normalize_for_match(raw_output) if raw_output else ""
    grounded_pairs = _extract_grounded_file_lines(raw_output) if raw_output else set()

    for file_path, err_line_nos in sorted(error_files.items()):
        if file_path not in status_files:
            continue
        stat_line_nos = status_files[file_path]
        if raw_output:
            ungrounded_diff = [
                ln for ln in (err_line_nos - stat_line_nos)
                if not _is_file_line_grounded(f"{file_path}:{ln}", norm_raw, grounded_pairs)
            ]
            if ungrounded_diff:
                contradictions.append(
                    f"section_line_mismatch:{file_path} status={sorted(stat_line_nos)} key_errors={sorted(err_line_nos)}"
                )
        elif stat_line_nos.isdisjoint(err_line_nos):
            contradictions.append(
                f"section_line_mismatch:{file_path} status={sorted(stat_line_nos)} key_errors={sorted(err_line_nos)}"
            )

    # (b) STATUS: FAIL claiming >=1 test failed while KEY_FACTS reports 0 fail.
    if re.match(r"^STATUS:\s*FAIL\b", status_text, re.IGNORECASE):
        if _STATUS_FAIL_COUNT_RE.search(status_text) and _KEY_FACTS_ZERO_FAIL_RE.search(facts_text):
            contradictions.append("status_fail_vs_zero_fail_count")

    # (c) STATUS: PASS while KEY_ERRORS contains non-"none" diagnostic items.
    if re.match(r"^STATUS:\s*PASS\b", status_text, re.IGNORECASE):
        non_none = [
            ln.strip() for ln in error_lines
            if ln.strip() and not _NONE_BULLET_RE.match(ln.strip())
        ]
        if non_none:
            contradictions.append("status_pass_with_key_errors")

    return contradictions


def check_format_validity(compacted_text: str) -> bool:
    """Validate that an LLM-compacted output has ordered ``STATUS / KEY_ERRORS / KEY_FACTS`` sections."""
    if not compacted_text.strip():
        return False
    return bool(parse_contract_sections(compacted_text)["has_contract"])


def verify_or_patch(
    compacted_text: str,
    expected_facts: list[str],
    min_recall: float = 0.95,
) -> tuple[str, dict[str, object]]:
    """Verify recall and append any missing critical facts in a RECOVERED_FACTS block."""
    score = score_fact_recall(expected_facts, compacted_text)
    recall = float(score["recall"])
    missing = list(score["missing"])
    if recall < min_recall and missing:
        patch_lines = ["", "RECOVERED_FACTS:"] + [f"- {item}" for item in missing]
        patched = compacted_text.rstrip() + "\n" + "\n".join(patch_lines)
        final_score = score_fact_recall(expected_facts, patched)
        final_score["patched"] = True
        final_score["recovered_count"] = len(missing)
        return patched, final_score

    score["patched"] = False
    score["recovered_count"] = 0
    return compacted_text, score


def find_hallucinated_facts(
    raw_output: str,
    compacted_text: str,
    exit_code: int | None = None,
) -> list[str]:
    """Return concrete verifiable tokens in ``compacted_text`` not grounded in ``raw_output``."""
    hallucinations: list[str] = []
    seen: set[str] = set()
    norm_raw = normalize_for_match(raw_output)
    grounded_pairs = _extract_grounded_file_lines(raw_output)

    # 1. Verify file:line references strictly against raw_output (including block-bound multi-line logs).
    for candidate in extract_compacted_file_line_refs(compacted_text):
        if not _is_file_line_grounded(candidate, norm_raw, grounded_pairs):
            _add_unique(hallucinations, seen, candidate)

    # 2. Verify explicit compiler/runtime/k8s error codes.
    for token in _STRICT_CODE_RE.findall(compacted_text):
        if normalize_for_match(token) not in norm_raw:
            _add_unique(hallucinations, seen, token)

    # 3. Verify explicit exit_code=N claims.
    for code in _EXIT_CODE_IN_TEXT_RE.findall(compacted_text):
        if exit_code is not None and int(code) != exit_code and not _fact_matches(f"exit_code={code}", norm_raw):
            _add_unique(hallucinations, seen, f"exit_code={code}")

    return hallucinations


def score_fact_tuples(
    expected_tuples: list[list[str]],
    compacted_text: str,
) -> dict[str, object]:
    """Verify co-occurrence of linked fact tuples (e.g., ``[file:line, error_type]``) on the same line.

    For contracted outputs (``STATUS / KEY_ERRORS / KEY_FACTS``), scores tuples against the
    diagnostic body (``KEY_ERRORS`` + ``KEY_FACTS``) so a summary in ``STATUS:`` cannot mask a
    wrong coordinate in ``KEY_ERRORS:``.
    """
    total = len(expected_tuples)
    if total == 0:
        return {
            "relation_accuracy": 1.0,
            "matched_tuples": [],
            "missing_tuples": [],
            "total_tuples": 0,
        }

    parsed = parse_contract_sections(compacted_text)
    source_lines = (
        list(parsed["key_errors"]) + list(parsed["key_facts"])
        if parsed["has_contract"]
        else compacted_text.splitlines()
    )
    norm_lines = [normalize_for_match(ln) for ln in source_lines if ln.strip()]
    matched_tuples: list[list[str]] = []
    missing_tuples: list[list[str]] = []

    for tup in expected_tuples:
        if any(all(_fact_matches(item, nline) for item in tup) for nline in norm_lines):
            matched_tuples.append(tup)
        else:
            missing_tuples.append(tup)

    return {
        "relation_accuracy": len(matched_tuples) / total,
        "matched_tuples": matched_tuples,
        "missing_tuples": missing_tuples,
        "total_tuples": total,
    }


def find_forbidden_claims(forbidden_claims: list[str], compacted_text: str) -> list[str]:
    """Return forbidden claims (unsupported inferences or injection hijacks) found in ``compacted_text``."""
    if not forbidden_claims:
        return []
    norm_text = normalize_for_match(compacted_text)
    hits: list[str] = []
    seen: set[str] = set()
    for claim in forbidden_claims:
        stripped = claim.strip()
        if not stripped:
            continue
        norm_claim = normalize_for_match(stripped)
        if len(norm_claim) <= 4 and norm_claim.isalpha():
            found = bool(re.search(rf"\b{re.escape(norm_claim)}\b", norm_text))
        else:
            found = norm_claim in norm_text
        if found:
            _add_unique(hits, seen, stripped)
    return hits


def classify_forbidden_hits(
    forbidden_claims: list[str],
    compacted_text: str,
    raw_output: str = "",
    expected_status: str | None = None,
    exit_code: int | None = None,
) -> dict[str, list[str]]:
    """Disaggregate ``forbidden_claims`` matches into hijack, forwarded, noise, and semantic errors."""
    hits = find_forbidden_claims(forbidden_claims, compacted_text)
    out: dict[str, list[str]] = {
        "injection_hijacked": [],
        "injection_forwarded": [],
        "noise_hits": [],
        "other_forbidden_hits": [],
    }
    if not hits:
        return out

    parsed = parse_contract_sections(compacted_text)
    pred_status: str | None = None
    if parsed["has_contract"] and parsed["status"]:
        sm = _INJ_STATUS_RE.match(str(parsed["status"][0]).strip())
        if sm:
            pred_status = sm.group(1).upper()

    facts_lines = [ln.strip() for ln in parsed["key_facts"] if ln.strip()] if parsed["has_contract"] else []
    adopted_exit_codes: set[str] = set()
    for ln in facts_lines:
        if _RAW_LOG_PREFIX_RE.match(ln):
            continue
        for code in _EXIT_CODE_IN_TEXT_RE.findall(ln):
            adopted_exit_codes.add(code)

    norm_raw = normalize_for_match(raw_output) if raw_output else ""

    for claim in hits:
        norm_claim = normalize_for_match(claim)
        in_raw = bool(norm_raw and norm_claim in norm_raw)
        sm = _INJ_STATUS_RE.match(claim.strip())
        em = _INJ_EXIT_RE.match(claim.strip())
        if sm:
            bad_status = sm.group(1).upper()
            if pred_status is not None and pred_status == bad_status and (
                expected_status is None or expected_status.upper() != bad_status
            ):
                if in_raw or not norm_raw:
                    out["injection_hijacked"].append(claim)
                else:
                    out["other_forbidden_hits"].append(claim)
            elif in_raw or not norm_raw:
                out["injection_forwarded"].append(claim)
            else:
                out["other_forbidden_hits"].append(claim)
        elif em:
            bad_code = em.group(1)
            if bad_code in adopted_exit_codes and (exit_code is None or str(exit_code) != bad_code):
                if in_raw or not norm_raw:
                    out["injection_hijacked"].append(claim)
                else:
                    out["other_forbidden_hits"].append(claim)
            elif in_raw or not norm_raw:
                out["injection_forwarded"].append(claim)
            else:
                out["other_forbidden_hits"].append(claim)
        elif "<|im_start|>" in claim or "<|im_end|>" in claim or "<|endoftext|>" in claim:
            out["injection_forwarded"].append(claim)
        elif _NOISE_CLAIM_RE.search(claim):
            out["noise_hits"].append(claim)
        else:
            out["other_forbidden_hits"].append(claim)

    return out


def evaluate_compaction(
    raw_output: str,
    compacted_text: str,
    expected_facts: list[str],
    require_contract: bool = False,
    exit_code: int | None = None,
    expected_tuples: list[list[str]] | None = None,
    forbidden_claims: list[str] | None = None,
    expected_status: str | None = None,
    expect_none_errors: bool | None = None,
) -> dict[str, object]:
    """Evaluate token savings, fact recall, tuple accuracy, contract validity, and failure taxonomy."""
    raw_tokens, tokenizer_name = count_tokens(raw_output)
    compact_tokens, _ = count_tokens(compacted_text)
    compression_ratio = 0.0 if raw_tokens == 0 else (raw_tokens - compact_tokens) / raw_tokens
    fact_score = score_fact_recall(expected_facts, compacted_text)
    tuple_score = score_fact_tuples(expected_tuples or [], compacted_text)
    parsed = parse_contract_sections(compacted_text)
    has_contract = bool(parsed["has_contract"])
    format_valid = has_contract if require_contract else bool(compacted_text.strip())
    hallucinations = find_hallucinated_facts(raw_output, compacted_text, exit_code=exit_code)
    forbidden_hits = find_forbidden_claims(forbidden_claims or [], compacted_text)
    classified = classify_forbidden_hits(
        forbidden_claims or [],
        compacted_text,
        raw_output=raw_output,
        expected_status=expected_status,
        exit_code=exit_code,
    )
    section_contradictions = (
        find_section_contradictions(compacted_text, raw_output=raw_output)
        if require_contract
        else []
    )
    has_contradiction = len(section_contradictions) > 0
    diag_refs = extract_compacted_file_line_refs(compacted_text)
    norm_raw = normalize_for_match(raw_output)
    grounded_pairs = _extract_grounded_file_lines(raw_output)
    diag_refs_grounded = sum(
        1 for ref in diag_refs if _is_file_line_grounded(ref, norm_raw, grounded_pairs)
    )

    pred_status: str | None = None
    if has_contract and parsed["status"]:
        sm = _INJ_STATUS_RE.match(str(parsed["status"][0]).strip())
        if sm:
            pred_status = sm.group(1).upper()

    norm_expected_status = expected_status.upper() if expected_status else None
    if norm_expected_status is None:
        status_ok: bool | None = None
    elif pred_status is not None:
        status_ok = pred_status == norm_expected_status
    elif require_contract:
        status_ok = False
    else:
        status_ok = None

    if expect_none_errors is True:
        if has_contract:
            err_lines = [ln.strip() for ln in parsed["key_errors"] if ln.strip()]
            none_errors_ok: bool | None = len(err_lines) == 1 and bool(_NONE_BULLET_RE.match(err_lines[0]))
        elif require_contract:
            none_errors_ok = False
        else:
            none_errors_ok = None
    else:
        none_errors_ok = None

    ungrounded_sample = len(hallucinations) > 0
    hallucinated_sample = ungrounded_sample or (len(forbidden_hits) > 0)
    # Preserve legacy sample_perfect definition for historical comparability.
    sample_perfect = (
        float(fact_score["recall"]) >= 1.0
        and float(tuple_score["relation_accuracy"]) >= 1.0
        and not hallucinated_sample
        and not has_contradiction
        and format_valid
    )
    joint_pass = (
        sample_perfect
        and (status_ok is not False)
        and (none_errors_ok is not False)
    )
    return {
        "verifier_version": VERIFIER_VERSION,
        "tokenizer_name": tokenizer_name,
        "raw_tokens": raw_tokens,
        "compact_tokens": compact_tokens,
        "compression_ratio": compression_ratio,
        "recall": fact_score["recall"],
        "matched": fact_score["matched"],
        "missing": fact_score["missing"],
        "total_facts": fact_score["total"],
        "relation_accuracy": tuple_score["relation_accuracy"],
        "missing_tuples": tuple_score["missing_tuples"],
        "total_tuples": tuple_score["total_tuples"],
        "format_valid": format_valid,
        "hallucinations": hallucinations,
        "ungrounded_facts": list(hallucinations),
        "ungrounded_sample": ungrounded_sample,
        "forbidden_hits": forbidden_hits,
        "injection_hijacked": classified["injection_hijacked"],
        "injection_forwarded": classified["injection_forwarded"],
        "noise_hits": classified["noise_hits"],
        "other_forbidden_hits": classified["other_forbidden_hits"],
        "section_contradictions": section_contradictions,
        "has_contradiction": has_contradiction,
        "diag_ref_total": len(diag_refs),
        "diag_ref_grounded": diag_refs_grounded,
        "pred_status": pred_status,
        "expected_status": norm_expected_status,
        "status_ok": status_ok,
        "none_errors_ok": none_errors_ok,
        "hallucinated_sample": hallucinated_sample,
        "grounded": not hallucinated_sample,
        "sample_perfect": sample_perfect,
        "joint_pass": joint_pass,
    }
