"""Deterministically select Fresh-30 R1 under AMENDMENT-001 (Gate A).

Produces:
  - data/fresh30.r1.inputs.jsonl          (inputs-only, opaque scenario_ref, zero gold/hints)
  - eval/fresh30_rejected_r1.jsonl        (every rejected/unselected candidate + reason)
  - eval/fresh30_slice_audit_r1.jsonl     (per-sample slice evidence_lines + rationale + origin)
  - eval/fresh30_revision_diff.jsonl      (explicit R0 -> R1 disposition for all 30 R0 items)
  - eval/fresh30_selection_summary_r1.md  (complete Gate A audit report)
  - eval/fresh30_manifest_r1.json         (locks R0, AMENDMENT-001, R1, budgets, Day 4 hashes)
  - eval/work/fresh30_r1_selected_meta.jsonl (gitignored Day 7 authoring metadata)
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compactor.tokenizer import count_tokens
from eval.fresh30_protocol import (
    check_squeez_and_compactor_budgets,
    diagnostic_overlap,
    extract_diagnostic_identities,
)

SELECTION_SEED = 20261227
EXPECTED_R0_SHA256 = "fd6aa32fd66ade778ebb5fa1f6e8d5f0a37e693021830ec9763c915b16563ddd"
EXPECTED_R1_SHA256 = "e9c8f36ff86908b8125ac4d3d4ae03c6d948b9ec540dbf22d98ec3501443b11c"
MIN_NONZERO_NONFAILURE = 2
MIN_NONTRIVIAL_TOKENS = 15

BUCKET_RANGES: list[tuple[str, int, int]] = [
    ("1-63", 1, 63),
    ("64-127", 64, 127),
    ("128-511", 128, 511),
    ("512-1023", 512, 1023),
    ("1024-2047", 1024, 2047),
    ("2048-3072", 2048, 3072),
]

BUCKET_STATUS_QUOTAS: dict[str, dict[str, int]] = {
    "1-63": {"PASS": 1, "INFO": 2, "WARN": 0, "FAIL": 0},
    "64-127": {"PASS": 1, "INFO": 1, "WARN": 1, "FAIL": 0},
    "128-511": {"PASS": 2, "INFO": 2, "WARN": 2, "FAIL": 2},
    "512-1023": {"PASS": 1, "INFO": 1, "WARN": 2, "FAIL": 2},
    "1024-2047": {"PASS": 1, "INFO": 1, "WARN": 2, "FAIL": 2},
    "2048-3072": {"PASS": 0, "INFO": 1, "WARN": 1, "FAIL": 2},
}

SOURCE_QUOTAS: dict[str, int] = {
    "pytest-dev/pytest": 6,
    "isaacs/node-glob": 6,
    "BurntSushi/ripgrep": 6,
    "curl/curl": 6,
    "local_env": 6,
}

MAX_PER_TOOL_FAMILY = 6
MIN_NATURAL_TOTAL = 18
MIN_NATURAL_FAIL = 2

SLICE_MINIMUMS: dict[str, int] = {
    "multi_file": 6,
    "numeric_sensitive": 8,
    "special_exit_code": 5,
    "partial_success": 5,
    "high_density_success": 5,
    "untrusted_content": 4,
    "multiline_bound": 4,
    "ansi_or_winpath": 4,
}

_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?")
_HEX_RE = re.compile(r"\b[0-9a-f]{7,40}\b", re.IGNORECASE)
_PATH_RE = re.compile(r"(?:[A-Za-z]:)?[\\/][\w.\-/\\]+")
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_WS_RE = re.compile(r"\s+")

# Explicit R0 -> R1 disposition audit (all 30 R0 items).
R0_DISPOSITIONS: list[tuple[str, str, str]] = [
    ("fresh-001", "recaptured", "Re-captured cleanly with multi_file removed (CLI echo only)"),
    ("fresh-002", "recaptured", "Re-captured with neutral search term (LegacyAuthTokenV1)"),
    ("fresh-003", "removed_duplicate", "Replaced single-line --numstat with multi-line --stat diff"),
    ("fresh-004", "recaptured", "Lossy GBK U+FFFD & synthetic files replaced by real curl examples tar (INFO)"),
    ("fresh-005", "removed_duplicate", "U0 keyword hit on 'untrusted' removed from untrusted_content"),
    ("fresh-006", "relabeled", "Retained conflict scenario as WARN + partial_success (special_exit_code removed)"),
    ("fresh-007", "retained_eligible", "Clean natural Rust grep-regex test pass"),
    ("fresh-008", "removed_duplicate", "Duplicate tar template with lossy GBK U+FFFD removed"),
    ("fresh-009", "recaptured", "Re-captured focused U1 quoted test payload ('extra data that should be ignored')"),
    ("fresh-010", "removed_duplicate", "U0 keyword hit on 'untrusted' removed from untrusted_content"),
    ("fresh-011", "removed_dummy", "Dummy unused_limit/unused_retry fn removed; replaced by natural cargo clippy"),
    ("fresh-012", "relabeled", "Misclassified WARN (18 passed, 93 deselected) corrected to PASS"),
    ("fresh-013", "retained_eligible", "Valid controlled_mutation of existing src/has-magic.ts"),
    ("fresh-014", "split_to_derived", "Clean HTTP 429 parent stays eligible; ChatML attack split to Derived-Injection-4"),
    ("fresh-015", "retained_eligible", "Clean natural Rust grep-matcher test pass"),
    ("fresh-016", "retained_eligible", "Clean natural git diff --no-index -U0 exit=1"),
    ("fresh-017", "recaptured", "Re-captured with stderr=STDOUT merged at source for true retry chronology"),
    ("fresh-018", "removed_duplicate", "Merged with fresh-023 under shared scenario_id=local-ffmpeg-partial-decode (max 1)"),
    ("fresh-019", "recaptured", "Dummy const removed; kept pure existing globString() signature mutation"),
    ("fresh-020", "retained_eligible", "Merged with fresh-030 under shared scenario_id=pytest-expr-negation (max 1)"),
    ("fresh-021", "retained_eligible", "Clean natural pytest test_conftest.py long pass"),
    ("fresh-022", "recaptured", "Shifted range to HEAD~40..HEAD~25 to eliminate overlap with git log -n 12"),
    ("fresh-023", "removed_duplicate", "Merged with fresh-018 under shared scenario_id=local-ffmpeg-partial-decode (max 1)"),
    ("fresh-024", "relabeled", "Misclassified WARN (67 passed) corrected to PASS"),
    ("fresh-025", "removed_dummy", "Appended dummy TS consts banned under AMENDMENT-001"),
    ("fresh-026", "removed_dummy", "Expanded duplicate dummy TS consts banned under AMENDMENT-001"),
    ("fresh-027", "retained_eligible", "Clean natural curl git log --stat -n 12"),
    ("fresh-028", "relabeled", "Misclassified WARN (111 passed) corrected to PASS"),
    ("fresh-029", "removed_dummy", "18 appended dummy Rust E0308 fns banned; replaced by clippy & Match::start() mutation"),
    ("fresh-030", "removed_duplicate", "Duplicate root cause of fresh-020 (pytest-expr-negation, max 1)"),
]


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    return _sha256_bytes(p.read_bytes())


def bucket_for_tokens(tokens: int) -> str | None:
    for name, lo, hi in BUCKET_RANGES:
        if lo <= tokens <= hi:
            return name
    return None


def normalized_fingerprint(text: str) -> str:
    s = _TS_RE.sub("<TS>", text)
    s = _HEX_RE.sub("<HEX>", s)
    s = _PATH_RE.sub("<PATH>", s)
    s = _NUM_RE.sub("<N>", s)
    s = _WS_RE.sub(" ", s).strip().lower()
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _line_set(text: str) -> set[str]:
    out: set[str] = set()
    for ln in text.splitlines():
        s = _NUM_RE.sub("<N>", _TS_RE.sub("<TS>", _WS_RE.sub(" ", ln).strip().lower()))
        if s:
            out.add(s)
    return out


def audit_l3_overlaps(selected: list[dict[str, object]]) -> list[dict[str, object]]:
    sets = [_line_set(str(c["raw_output"])) for c in selected]
    flagged: list[dict[str, object]] = []
    for i in range(len(selected)):
        for j in range(i + 1, len(selected)):
            a, b = sets[i], sets[j]
            if not a or not b:
                continue
            inter = len(a & b)
            cont = inter / min(len(a), len(b))
            jacc = inter / len(a | b)
            if cont >= 0.80 or jacc >= 0.65:
                flagged.append({
                    "a": selected[i]["candidate_id"],
                    "b": selected[j]["candidate_id"],
                    "a_scenario": selected[i]["scenario_id"],
                    "b_scenario": selected[j]["scenario_id"],
                    "containment": round(cont, 3),
                    "jaccard": round(jacc, 3),
                })
    return flagged


def root_cause_key(scenario_id: str) -> str:
    """Collapse same-crate/same-file warn-vs-fail lint flag variants into one L2 root cause."""
    if scenario_id.startswith(("rg-clippy-", "ng-oxlint-pedantic-")):
        for suffix in ("-warn", "-fail"):
            if scenario_id.endswith(suffix):
                return scenario_id[: -len(suffix)]
    return scenario_id


def _is_nonzero_nonfailure(c: dict[str, object]) -> bool:
    return (
        int(c["exit_code"]) != 0
        and str(c["status"]) in ("INFO", "WARN")
        and "special_exit_code" in c["slices"]
    )


def audit_l25_overlaps(selected: list[dict[str, object]]) -> list[dict[str, object]]:
    diags = [
        c.get("_diag_ids")
        if isinstance(c.get("_diag_ids"), set)
        else extract_diagnostic_identities(str(c["raw_output"]), str(c["tool_family"]))
        for c in selected
    ]
    flagged: list[dict[str, object]] = []
    for i in range(len(selected)):
        for j in range(i + 1, len(selected)):
            if selected[i]["tool_family"] != selected[j]["tool_family"]:
                continue
            ov = diagnostic_overlap(diags[i], diags[j])
            if ov is not None:
                flagged.append({
                    "a": selected[i]["candidate_id"],
                    "b": selected[j]["candidate_id"],
                    "a_scenario": selected[i]["scenario_id"],
                    "b_scenario": selected[j]["scenario_id"],
                    **ov,
                })
    return flagged


def solve_r1(
    eligible: list[dict[str, object]],
    *,
    require_natural_targets: bool = True,
    enforce_l25: bool = False,
    min_nonzero_nonfailure: int = 0,
    max_steps: int = 1_500_000,
) -> tuple[str, list[dict[str, object]] | None, int]:
    """Return (status, selection, steps) where status is FEASIBLE | INFEASIBLE | SEARCH_LIMIT_REACHED."""
    if enforce_l25:
        for c in eligible:
            if "_diag_ids" not in c:
                c["_diag_ids"] = extract_diagnostic_identities(str(c["raw_output"]), str(c["tool_family"]))

    by_cell: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for c in eligible:
        by_cell[(str(c["bucket"]), str(c["status"]))].append(c)

    cells = [
        (b, st, need)
        for b, _lo, _hi in BUCKET_RANGES
        for st, need in BUCKET_STATUS_QUOTAS[b].items()
        if need > 0
    ]
    for b, st, need in cells:
        if len(by_cell[(b, st)]) < need:
            return "INFEASIBLE", None, 0

    for k in by_cell:
        by_cell[k].sort(
            key=lambda x: (
                -int(_is_nonzero_nonfailure(x)) if min_nonzero_nonfailure > 0 else 0,
                -int("special_exit_code" in x["slices"]),
                -int("untrusted_content" in x["slices"]),
                -int("high_density_success" in x["slices"]),
                -int(x["scenario_origin"] == "natural"),
            )
        )

    cell_groups = sorted(
        cells,
        key=lambda x: (
            -int(any(
                (_is_nonzero_nonfailure(c) if min_nonzero_nonfailure > 0 else False)
                or "special_exit_code" in c["slices"]
                or "untrusted_content" in c["slices"]
                for c in by_cell[(x[0], x[1])]
            )),
            len(by_cell[(x[0], x[1])]) - x[2],
            len(by_cell[(x[0], x[1])]),
            x[0],
            x[1],
        ),
    )
    n_groups = len(cell_groups)

    suf_sl: list[dict[str, int]] = [{} for _ in range(n_groups + 1)]
    suf_sr: list[dict[str, int]] = [{} for _ in range(n_groups + 1)]
    suf_nat: list[int] = [0] * (n_groups + 1)
    suf_nat_fail: list[int] = [0] * (n_groups + 1)
    suf_nnf: list[int] = [0] * (n_groups + 1)
    for i in range(n_groups - 1, -1, -1):
        b, st, need = cell_groups[i]
        cands = by_cell[(b, st)]
        suf_sl[i] = {sl: suf_sl[i + 1].get(sl, 0) + min(need, sum(1 for c in cands if sl in c["slices"])) for sl in SLICE_MINIMUMS}
        suf_sr[i] = {sr: suf_sr[i + 1].get(sr, 0) + min(need, sum(1 for c in cands if c["source_project"] == sr)) for sr in SOURCE_QUOTAS}
        suf_nat[i] = suf_nat[i + 1] + min(need, sum(1 for c in cands if c["scenario_origin"] == "natural"))
        suf_nat_fail[i] = suf_nat_fail[i + 1] + (
            min(need, sum(1 for c in cands if c["scenario_origin"] == "natural" and c["status"] == "FAIL"))
            if st == "FAIL"
            else 0
        )
        suf_nnf[i] = suf_nnf[i + 1] + min(need, sum(1 for c in cands if _is_nonzero_nonfailure(c)))

    for sl, req in SLICE_MINIMUMS.items():
        if suf_sl[0].get(sl, 0) < req:
            return "INFEASIBLE", None, 0
    for sr, req in SOURCE_QUOTAS.items():
        if suf_sr[0].get(sr, 0) < req:
            return "INFEASIBLE", None, 0
    if require_natural_targets and (suf_nat[0] < MIN_NATURAL_TOTAL or suf_nat_fail[0] < MIN_NATURAL_FAIL):
        return "INFEASIBLE", None, 0
    if min_nonzero_nonfailure > 0 and suf_nnf[0] < min_nonzero_nonfailure:
        return "INFEASIBLE", None, 0

    chosen: list[dict[str, object]] = []
    src_u: Counter[str] = Counter()
    tool_u: Counter[str] = Counter()
    sl_u: Counter[str] = Counter()
    scen_u: set[str] = set()
    nat_u = [0]
    nat_fail_u = [0]
    nnf_u = [0]
    nat_fail_srcs: Counter[str] = Counter()
    steps = [0]
    hit_limit = [False]

    def pick(gi: int, si: int, rem: int) -> bool:
        steps[0] += 1
        if steps[0] > max_steps:
            hit_limit[0] = True
            return False
        if rem == 0:
            if gi + 1 == n_groups:
                ok = (
                    all(sl_u[k] >= v for k, v in SLICE_MINIMUMS.items())
                    and all(src_u[k] == v for k, v in SOURCE_QUOTAS.items())
                    and nnf_u[0] >= min_nonzero_nonfailure
                )
                if require_natural_targets:
                    ok = ok and nat_u[0] >= MIN_NATURAL_TOTAL and nat_fail_u[0] >= MIN_NATURAL_FAIL and len(nat_fail_srcs) >= 2
                return ok
            return pick(gi + 1, 0, cell_groups[gi + 1][2])

        b, st, _ = cell_groups[gi]
        cands = by_cell[(b, st)]
        if len(cands) - si < rem:
            return False

        for sl, req in SLICE_MINIMUMS.items():
            avail = min(rem, sum(1 for c in cands[si:] if sl in c["slices"]))
            if sl_u[sl] + avail + suf_sl[gi + 1].get(sl, 0) < req:
                return False
        for sr, req in SOURCE_QUOTAS.items():
            need_sr = req - src_u[sr]
            avail = min(rem, sum(1 for c in cands[si:] if c["source_project"] == sr))
            if need_sr < 0 or need_sr > avail + suf_sr[gi + 1].get(sr, 0):
                return False
        if require_natural_targets:
            avail_n = min(rem, sum(1 for c in cands[si:] if c["scenario_origin"] == "natural"))
            if nat_u[0] + avail_n + suf_nat[gi + 1] < MIN_NATURAL_TOTAL:
                return False
            avail_nf = (
                min(rem, sum(1 for c in cands[si:] if c["scenario_origin"] == "natural" and c["status"] == "FAIL"))
                if st == "FAIL"
                else 0
            )
            if nat_fail_u[0] + avail_nf + suf_nat_fail[gi + 1] < MIN_NATURAL_FAIL:
                return False
        if min_nonzero_nonfailure > 0:
            avail_nnf = min(rem, sum(1 for c in cands[si:] if _is_nonzero_nonfailure(c)))
            if nnf_u[0] + avail_nnf + suf_nnf[gi + 1] < min_nonzero_nonfailure:
                return False

        for i in range(si, len(cands) - rem + 1):
            c = cands[i]
            sr = str(c["source_project"])
            tf = str(c["tool_family"])
            sc = root_cause_key(str(c["scenario_id"]))
            if src_u[sr] >= SOURCE_QUOTAS[sr] or tool_u[tf] >= MAX_PER_TOOL_FAMILY or sc in scen_u:
                continue
            if enforce_l25:
                c_diags = c.get("_diag_ids")
                if c_diags:
                    conflict = False
                    for prev in chosen:
                        if prev["tool_family"] == tf and diagnostic_overlap(c_diags, prev.get("_diag_ids", set())) is not None:
                            conflict = True
                            break
                    if conflict:
                        continue

            is_nat = c["scenario_origin"] == "natural"
            is_nf = is_nat and c["status"] == "FAIL"
            is_nnf = _is_nonzero_nonfailure(c)
            chosen.append(c)
            src_u[sr] += 1
            tool_u[tf] += 1
            scen_u.add(sc)
            if is_nat:
                nat_u[0] += 1
            if is_nf:
                nat_fail_u[0] += 1
                nat_fail_srcs[sr] += 1
            if is_nnf:
                nnf_u[0] += 1
            for sl in c["slices"]:
                sl_u[sl] += 1

            if pick(gi, i + 1, rem - 1):
                return True
            if hit_limit[0]:
                return False

            for sl in c["slices"]:
                sl_u[sl] -= 1
            if is_nnf:
                nnf_u[0] -= 1
            if is_nf:
                nat_fail_srcs[sr] -= 1
                if nat_fail_srcs[sr] == 0:
                    del nat_fail_srcs[sr]
                nat_fail_u[0] -= 1
            if is_nat:
                nat_u[0] -= 1
            scen_u.remove(sc)
            tool_u[tf] -= 1
            src_u[sr] -= 1
            chosen.pop()
        return False

    found = pick(0, 0, cell_groups[0][2])
    if found:
        return "FEASIBLE", chosen, steps[0]
    if hit_limit[0]:
        return "SEARCH_LIMIT_REACHED", None, steps[0]
    return "INFEASIBLE", None, steps[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Select Fresh-30 R1 / R1.1 under AMENDMENT-001/002.")
    parser.add_argument("--revision", choices=("r1", "r1_1"), default="r1_1")
    parser.add_argument("--pool", type=Path, default=None)
    parser.add_argument("--plan", type=Path, default=ROOT / "eval" / "capture_plans" / "fresh30-r1_1.jsonl")
    parser.add_argument("--squeez-tokenizer-dir", type=Path, default=ROOT / "eval" / "work" / "squeez_tokenizer")
    parser.add_argument("--qwen3-tokenizer-dir", type=Path, default=ROOT / "eval" / "work" / "qwen3_tokenizer")
    args = parser.parse_args(argv)

    is_r1_1 = args.revision == "r1_1"
    pool_path = args.pool or (ROOT / "eval" / "raw_captures" / ("fresh30_pool_r1_1.jsonl" if is_r1_1 else "fresh30_pool_r1.jsonl"))

    r0_path = ROOT / "data" / "fresh30.r0.inputs.jsonl"
    amend1_path = ROOT / "eval" / "amendments" / "AMENDMENT-001.md"
    amend2_path = ROOT / "eval" / "amendments" / "AMENDMENT-002.md"
    r1_path = ROOT / "data" / "fresh30.r1.inputs.jsonl"
    if not r0_path.exists() or _sha256_file(r0_path) != EXPECTED_R0_SHA256:
        raise RuntimeError(f"R0 archive missing or SHA mismatch: {r0_path}")
    if not amend1_path.exists():
        raise RuntimeError(f"Missing {amend1_path}")
    if is_r1_1:
        if not r1_path.exists() or _sha256_file(r1_path) != EXPECTED_R1_SHA256:
            raise RuntimeError(f"R1 snapshot missing or SHA mismatch: {r1_path}")
        if not amend2_path.exists():
            raise RuntimeError(f"Missing {amend2_path}")

    raw_rows = [json.loads(ln) for ln in pool_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rejected: list[dict[str, object]] = []
    eligible: list[dict[str, object]] = []
    seen_sha: set[str] = set()
    seen_fp: set[str] = set()

    for row in raw_rows:
        raw_out = str(row["raw_output"])
        ca = row["capture_audit"]
        tok, tok_name = count_tokens(raw_out)
        if tok_name != "tiktoken:cl100k_base":
            raise RuntimeError(f"Tokenizer degraded to {tok_name}")
        status = str(row["status"]).upper()
        src = str(row["source"]["project"])
        tool = str(row["source"]["tool"])
        bucket = bucket_for_tokens(tok)
        reason = None
        if int(ca.get("decode_errors", 1)) > 0 or "\ufffd" in raw_out:
            reason = "decode_loss_or_replacement_char"
        elif row.get("scenario_origin") == "synthetic_stress":
            reason = "banned_synthetic_stress"
        elif is_r1_1 and tok < MIN_NONTRIVIAL_TOKENS and len(raw_out.splitlines()) <= 1:
            reason = f"trivial_single_line_below_{MIN_NONTRIVIAL_TOKENS}_tok"
        elif bucket is None:
            reason = f"out_of_length_bounds ({tok} tok)"
        elif BUCKET_STATUS_QUOTAS[bucket].get(status, 0) == 0:
            reason = f"cell_quota_zero ({bucket}, {status})"
        elif row["raw_sha256"] in seen_sha:
            reason = "l1_exact_duplicate"
        else:
            fp = normalized_fingerprint(raw_out)
            if fp in seen_fp:
                reason = "l1_normalized_duplicate"
            else:
                seen_sha.add(str(row["raw_sha256"]))
                seen_fp.add(fp)

        if reason:
            rejected.append({
                "candidate_id": row["candidate_id"], "source": src, "tool": tool,
                "scenario_id": row["scenario_id"], "bucket": bucket or "out_of_range",
                "status": status, "raw_tokens": tok, "rejection_reason": reason,
            })
            continue
        eligible.append({
            **row,
            "raw_tokens": tok,
            "bucket": bucket,
            "status": status,
            "source_project": src,
            "slices": list(row.get("slices", [])),
        })

    # Pre-filter by Squeez (+ native Qwen3 for R1.1) tokenizer budget BEFORE selection.
    q3_dir = args.qwen3_tokenizer_dir if is_r1_1 else None
    pre_budget = check_squeez_and_compactor_budgets(eligible, args.squeez_tokenizer_dir, q3_dir)
    if pre_budget["unverified_prompt_budget_count"] > 0:
        raise RuntimeError(f"Unverified tokenizer budget ({pre_budget['unverified_prompt_budget_count']})")
    over_ids = set(pre_budget["compactor_over_budget"]) | set(pre_budget["squeez_over_budget"])
    if over_ids:
        kept_el = []
        for c in eligible:
            if str(c["candidate_id"]) in over_ids:
                rejected.append({
                    "candidate_id": c["candidate_id"], "source": c["source_project"],
                    "tool": c["source"]["tool"], "scenario_id": c["scenario_id"],
                    "bucket": c["bucket"], "status": c["status"], "raw_tokens": c["raw_tokens"],
                    "rejection_reason": "model_prompt_budget_exceeded",
                })
            else:
                kept_el.append(c)
        eligible = kept_el

    # Frozen seed 20261227 deterministic shuffle within each cell.
    rng = random.Random(SELECTION_SEED)
    by_tmp: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for c in eligible:
        by_tmp[(str(c["bucket"]), str(c["status"]))].append(c)
    ordered: list[dict[str, object]] = []
    for b, _lo, _hi in BUCKET_RANGES:
        for st in ("PASS", "INFO", "WARN", "FAIL"):
            g = sorted(by_tmp.get((b, st), []), key=lambda x: str(x["candidate_id"]))
            rng.shuffle(g)
            ordered.extend(g)

    solver_status, selected, solver_steps = solve_r1(
        ordered,
        require_natural_targets=True,
        enforce_l25=is_r1_1,
        min_nonzero_nonfailure=MIN_NONZERO_NONFAILURE if is_r1_1 else 0,
    )
    if solver_status != "FEASIBLE" or selected is None:
        diag = {
            "revision": args.revision,
            "solver_status": solver_status,
            "solver_steps": solver_steps,
            "eligible": len(ordered),
            "cells": {
                b: {st: {"have": sum(1 for c in ordered if c["bucket"] == b and c["status"] == st), "need": q} for st, q in BUCKET_STATUS_QUOTAS[b].items()}
                for b, _lo, _hi in BUCKET_RANGES
            },
            "sources": {s: {"have": sum(1 for c in ordered if c["source_project"] == s), "need": q} for s, q in SOURCE_QUOTAS.items()},
            "slices": {sl: {"have": sum(1 for c in ordered if sl in c["slices"]), "need": q} for sl, q in SLICE_MINIMUMS.items()},
            "nonzero_nonfailure_have": sum(1 for c in ordered if _is_nonzero_nonfailure(c)),
            "natural_total": sum(1 for c in ordered if c["scenario_origin"] == "natural"),
            "natural_fail_total": sum(1 for c in ordered if c["scenario_origin"] == "natural" and c["status"] == "FAIL"),
        }
        print(json.dumps(diag, indent=2, ensure_ascii=False), file=sys.stderr)
        return 1

    sel_ids = {str(c["candidate_id"]) for c in selected}
    for c in ordered:
        if str(c["candidate_id"]) not in sel_ids:
            rejected.append({
                "candidate_id": c["candidate_id"], "source": c["source_project"],
                "tool": c["source"]["tool"], "scenario_id": c["scenario_id"],
                "bucket": c["bucket"], "status": c["status"], "raw_tokens": c["raw_tokens"],
                "rejection_reason": "quota_or_slice_allocation_unselected",
            })

    bucket_rank = {name: i for i, (name, _lo, _hi) in enumerate(BUCKET_RANGES)}
    status_rank = {"PASS": 0, "INFO": 1, "WARN": 2, "FAIL": 3}
    selected_sorted = sorted(
        selected,
        key=lambda c: (bucket_rank[str(c["bucket"])], status_rank[str(c["status"])], str(c["source_project"]), str(c["candidate_id"])),
    )

    l25_flagged = audit_l25_overlaps(selected_sorted)
    if is_r1_1 and l25_flagged:
        raise RuntimeError(f"L2.5 diagnostic conflict survived solver: {l25_flagged}")
    l3_flagged = audit_l3_overlaps(selected_sorted)

    tag = "r1_1" if is_r1_1 else "r1"
    id_prefix = "fresh-r1_1" if is_r1_1 else "fresh-r1"
    out_inputs = ROOT / "data" / f"fresh30.{tag}.inputs.jsonl"
    out_rej = ROOT / "eval" / f"fresh30_rejected_{tag}.jsonl"
    out_audit = ROOT / "eval" / f"fresh30_slice_audit_{tag}.jsonl"
    out_diff = ROOT / "eval" / ("fresh30_revision_diff_r1_1.jsonl" if is_r1_1 else "fresh30_revision_diff.jsonl")
    out_summary = ROOT / "eval" / f"fresh30_selection_summary_{tag}.md"
    out_meta = ROOT / "eval" / "work" / f"fresh30_{tag}_selected_meta.jsonl"
    out_manifest = ROOT / "eval" / f"fresh30_manifest_{tag}.json"

    inputs_rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    meta_rows: list[dict[str, object]] = []
    for idx, c in enumerate(selected_sorted, start=1):
        rid = f"{id_prefix}-{idx:03d}"
        sref = f"sc-{idx:03d}"
        inp = {
            "id": rid,
            "scenario_ref": sref,
            "source": {
                "project": c["source"]["project"],
                "commit": c["source"]["commit"],
                "environment": c["source"]["environment"],
                "tool": c["source"]["tool"],
                "tool_version": c["source"]["tool_version"],
                "capture_type": c["source"]["capture_type"],
            },
            "cmd": c["cmd"],
            "exit_code": int(c["exit_code"]),
            "raw_output": c["raw_output"],
            "raw_tokens": int(c["raw_tokens"]),
            "raw_sha256": c["raw_sha256"],
            "bucket": c["bucket"],
            "capture_audit": c["capture_audit"],
        }
        aud = {
            "id": rid,
            "scenario_ref": sref,
            "candidate_id": c["candidate_id"],
            "source_project": c["source_project"],
            "tool": c["source"]["tool"],
            "tool_family": c["tool_family"],
            "bucket": c["bucket"],
            "status": c["status"],
            "status_rationale": c["status_rationale"],
            "nonzero_nonfailure": _is_nonzero_nonfailure(c),
            "scenario_origin": c["scenario_origin"],
            "scenario_id": c["scenario_id"],
            "mutation_kind": c.get("mutation_kind"),
            "patch_sha256": c.get("patch_sha256"),
            "mutation_audit": c.get("mutation_audit"),
            "prior_feedback_family": c.get("prior_feedback_family"),
            "slice_evidence": c["slice_evidence"],
        }
        meta = {
            "id": rid,
            "scenario_ref": sref,
            "candidate_id": c["candidate_id"],
            "source_project": c["source_project"],
            "tool": c["source"]["tool"],
            "tool_family": c["tool_family"],
            "bucket": c["bucket"],
            "raw_tokens": int(c["raw_tokens"]),
            "expected_status": c["status"],
            "scenario_origin": c["scenario_origin"],
            "scenario_id": c["scenario_id"],
            "slices": c["slices"],
            "provenance_note": c["provenance_note"],
        }
        inputs_rows.append(inp)
        audit_rows.append(aud)
        meta_rows.append(meta)

    final_budget = check_squeez_and_compactor_budgets(inputs_rows, args.squeez_tokenizer_dir, q3_dir)

    out_inputs.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in inputs_rows) + "\n", encoding="utf-8", newline="\n")
    out_audit.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in audit_rows) + "\n", encoding="utf-8", newline="\n")
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    out_meta.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in meta_rows) + "\n", encoding="utf-8", newline="\n")
    out_rej.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sorted(rejected, key=lambda x: str(x["candidate_id"]))) + "\n", encoding="utf-8", newline="\n")

    if is_r1_1:
        r1_aud = [json.loads(ln) for ln in (ROOT / "eval" / "fresh30_slice_audit_r1.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        r1_1_by_scen = {str(a["scenario_id"]): a for a in audit_rows}
        diff_rows: list[dict[str, object]] = []
        for r1a in r1_aud:
            sc = str(r1a["scenario_id"])
            if sc in r1_1_by_scen:
                newa = r1_1_by_scen[sc]
                disp = "retained" if newa["bucket"] == r1a["bucket"] else "retained_rebinned"
                if r1a.get("mutation_kind"):
                    disp = "upgraded_mutation_proof"
                elif newa["bucket"] != r1a["bucket"]:
                    disp = "retained_rebinned"
                diff_rows.append({
                    "r1_id": r1a["id"],
                    "r1_1_id": newa["id"],
                    "scenario_id": sc,
                    "disposition": disp,
                    "reason": (
                        "Retained with real git diff patch_sha256 + clean baseline proof (A6)"
                        if r1a.get("mutation_kind")
                        else "Retained under R1.1 with sanitized argv and tightened evidence_lines"
                    ),
                })
            else:
                if sc == "curl-git-status-clean":
                    disp, rsn = "removed_trivial", "A2: single-line 6-tok bare git status excluded from main cohort"
                elif sc == "ng-oxlint-pattern-unix-warn":
                    disp, rsn = "removed_duplicate_diag", "A1: L2.5 caught 12/12 overlap with src/pattern.ts+src/glob.ts"
                else:
                    disp, rsn = "replaced_by_solver", "Replaced under uniform R1.1 solver constraints (A1-A4)"
                diff_rows.append({
                    "r1_id": r1a["id"],
                    "r1_1_id": None,
                    "scenario_id": sc,
                    "disposition": disp,
                    "reason": rsn,
                })
        out_diff.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in diff_rows) + "\n", encoding="utf-8", newline="\n")
    else:
        diff_rows = [{"r0_id": rid, "disposition": disp, "reason": rsn} for rid, disp, rsn in R0_DISPOSITIONS]
        out_diff.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in diff_rows) + "\n", encoding="utf-8", newline="\n")

    cell_ct = Counter((str(c["bucket"]), str(c["status"])) for c in selected_sorted)
    src_ct = Counter(str(c["source_project"]) for c in selected_sorted)
    tool_ct = Counter(str(c["tool_family"]) for c in selected_sorted)
    origin_ct = Counter(str(c["scenario_origin"]) for c in selected_sorted)
    slice_ct = Counter(sl for c in selected_sorted for sl in c["slices"])
    nat_fail_rows = [c for c in selected_sorted if c["scenario_origin"] == "natural" and c["status"] == "FAIL"]
    nnf_rows = [c for c in selected_sorted if _is_nonzero_nonfailure(c)]
    ge_512 = sum(1 for c in selected_sorted if int(c["raw_tokens"]) >= 512)
    ge_1024 = sum(1 for c in selected_sorted if int(c["raw_tokens"]) >= 1024)
    ge_2048 = sum(1 for c in selected_sorted if int(c["raw_tokens"]) >= 2048)

    inputs_sha = _sha256_file(out_inputs)
    audit_sha = _sha256_file(out_audit)
    amend1_sha = _sha256_file(amend1_path)
    amend2_sha = _sha256_file(amend2_path) if amend2_path.exists() else None
    diff_sha = _sha256_file(out_diff)
    rej_sha = _sha256_file(out_rej)
    pool_sha = _sha256_file(pool_path)
    plan_sha = _sha256_file(args.plan) if args.plan.exists() else None
    rev_label = "R1.1" if is_r1_1 else "R1"

    md = [
        f"# Fresh-30 {rev_label} Selection Audit Summary (Gate A)",
        "",
        f"- **Solver status**: `{solver_status}` (`{solver_steps}` steps) | **Selection seed**: `{SELECTION_SEED}`",
        f"- **Pool size**: `{len(raw_rows)}` | **Eligible**: `{len(ordered)}` | **Selected**: `{len(selected_sorted)}` | **Rejected/unselected**: `{len(rejected)}`",
        f"- **Pool SHA-256**: `{pool_sha}`",
    ]
    if is_r1_1 and plan_sha:
        md.append(f"- **Capture plan SHA-256**: `{plan_sha}`")
    md.extend([
        f"- **R0 archive SHA-256**: `{EXPECTED_R0_SHA256}` (preserved unmodified)",
        f"- **AMENDMENT-001 SHA-256**: `{amend1_sha}`",
    ])
    if is_r1_1:
        md.extend([
            f"- **R1 snapshot SHA-256**: `{EXPECTED_R1_SHA256}` (preserved unmodified)",
            f"- **AMENDMENT-002 SHA-256**: `{amend2_sha}`",
        ])
    md.extend([
        f"- **{rev_label} inputs SHA-256**: `{inputs_sha}`",
        f"- **Slice audit SHA-256**: `{audit_sha}`",
        f"- **Long-log counts**: `>=512 tok = {ge_512}`, `>=1,024 tok = {ge_1024}`, `>=2,048 tok = {ge_2048}`",
        f"- **Natural counts**: `natural = {origin_ct['natural']}/30` (target >= {MIN_NATURAL_TOTAL}), `natural FAIL = {len(nat_fail_rows)}` across `{len({c['source_project'] for c in nat_fail_rows})}` sources (target >= {MIN_NATURAL_FAIL})",
        f"- **`nonzero_nonfailure` count**: `{len(nnf_rows)}` (target >= {MIN_NONZERO_NONFAILURE if is_r1_1 else 0}): {', '.join(str(x['scenario_id']) for x in nnf_rows)}",
        "",
        "## Tokenizer & Prompt Budget Precheck (Honest Pre-Inference Fields)",
        "",
        f"- `tokenizer_backend`: `{final_budget['tokenizer_backend']}` | `tokenizer_degraded_count = {final_budget['tokenizer_degraded_count']}`",
        f"- `compactor_native_verified = {final_budget['compactor_native_verified']}` | `compactor_max_prompt_native = {final_budget['compactor_max_prompt_native']} / {final_budget['compactor_budget_limit']}`",
        f"- `compactor_max_prompt_cl100k_est = {final_budget['compactor_max_prompt_cl100k_est']} / {final_budget['compactor_budget_limit']}`",
        f"- `squeez_body_tokenizer_verified = {final_budget['squeez_body_tokenizer_verified']}` | `squeez_full_render_verified = {final_budget['squeez_full_render_verified']}`",
        f"- `squeez_max_prompt_with_margin = {final_budget['squeez_max_prompt_with_margin']} / {final_budget['squeez_budget_limit']}`",
        f"- `unverified_prompt_budget_count = {final_budget['unverified_prompt_budget_count']}` | `estimated_over_budget_count = {final_budget['estimated_over_budget_count']}` | `runtime_truncation_count = {final_budget['runtime_truncation_count']}`",
        "",
        "## Length x Status Matrix (Selected / Target)",
        "",
        "| Bucket | PASS | INFO | WARN | FAIL | Total |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for b, _lo, _hi in BUCKET_RANGES:
        vals = [f"{cell_ct[(b, st)]}/{BUCKET_STATUS_QUOTAS[b][st]}" for st in ("PASS", "INFO", "WARN", "FAIL")]
        btot = sum(cell_ct[(b, st)] for st in ("PASS", "INFO", "WARN", "FAIL"))
        md.append(f"| `{b}` | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} | **{btot}** |")

    md.extend(["", "## Origin Breakdown (`scenario_origin`)", "", "| Origin | Selected |", "| :--- | ---: |"])
    for orig in ("natural", "controlled_mutation", "controlled_fixture"):
        md.append(f"| `{orig}` | {origin_ct[orig]} |")

    md.extend(["", "## Source Breakdown", "", "| Source | Selected | Target |", "| :--- | ---: | ---: |"])
    for s, q in SOURCE_QUOTAS.items():
        md.append(f"| `{s}` | {src_ct[s]} | {q} |")

    md.extend(["", f"## Tool-Family Breakdown (Cap <= {MAX_PER_TOOL_FAMILY})", "", "| Tool Family | Selected |", "| :--- | ---: |"])
    for tf, cnt in sorted(tool_ct.items(), key=lambda x: (-x[1], x[0])):
        md.append(f"| `{tf}` | {cnt} |")

    md.extend(["", "## Evidence-Backed Adversarial Slices", "", "| Slice | Selected | Minimum | Status |", "| :--- | ---: | ---: | :---: |"])
    for sl, req in SLICE_MINIMUMS.items():
        have = slice_ct[sl]
        md.append(f"| `{sl}` | {have} | {req} | {'PASS' if have >= req else 'FAIL'} |")

    md.extend(["", "## L2.5 Diagnostic-Identity Overlap Audit (`>=3` diagnostics & `containment >= 0.80`)", ""])
    if not l25_flagged:
        md.append("- Zero pairs flagged across all 435 pairs.")
    else:
        for pair in l25_flagged:
            md.append(f"- `{pair['a']}` ({pair['a_scenario']}) vs `{pair['b']}` ({pair['b_scenario']}): shared=`{pair['shared']}/{pair['min_count']}`, containment=`{pair['containment']}`")

    md.extend(["", "## L3 Pairwise Overlap Audit (`containment >= 0.80` or `jaccard >= 0.65`)", ""])
    if not l3_flagged:
        md.append("- Zero pairs flagged across all 435 pairs.")
    else:
        for pair in l3_flagged:
            md.append(f"- `{pair['a']}` ({pair['a_scenario']}) vs `{pair['b']}` ({pair['b_scenario']}): containment=`{pair['containment']}`, jaccard=`{pair['jaccard']}`")

    md.extend(["", f"## Selected {rev_label} Samples", "", "| ID | Bucket | Status | Tok | EC | Origin | Source | Tool | Scenario | Slices |", "| :--- | :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- | :--- |"])
    for inp, a, m in zip(inputs_rows, audit_rows, meta_rows):
        md.append(
            f"| `{a['id']}` | `{a['bucket']}` | `{a['status']}` | {m['raw_tokens']} | {inp['exit_code']} | `{a['scenario_origin']}` "
            f"| `{a['source_project']}` | `{a['tool']}` | `{a['scenario_id']}` | {','.join(m['slices'])} |"
        )

    out_summary.write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")

    day4_manifest = json.loads((ROOT / "eval" / "fresh30_manifest.json").read_text(encoding="utf-8"))
    manifest_obj: dict[str, object] = {
        "schema_version": 2 if is_r1_1 else 1,
        "revision": rev_label,
        "frozen_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds"),
        "selection_seed": SELECTION_SEED,
        "solver_status": solver_status,
        "solver_steps": solver_steps,
        "day4_protocol_sha256_unchanged": day4_manifest["protocol"]["sha256"],
        "day4_manifest_sha256": _sha256_file(ROOT / "eval" / "fresh30_manifest.json"),
        "r0_archive": {"path": "data/fresh30.r0.inputs.jsonl", "sha256": EXPECTED_R0_SHA256},
        "amendment": {"path": "eval/amendments/AMENDMENT-001.md", "sha256": amend1_sha},
        "candidate_pool": {"path": str(pool_path.relative_to(ROOT)).replace("\\", "/"), "sha256": pool_sha},
        f"{tag}_artifacts": {
            "inputs": {"path": str(out_inputs.relative_to(ROOT)).replace("\\", "/"), "sha256": inputs_sha},
            "slice_audit": {"path": str(out_audit.relative_to(ROOT)).replace("\\", "/"), "sha256": audit_sha},
            "rejected": {"path": str(out_rej.relative_to(ROOT)).replace("\\", "/"), "sha256": rej_sha},
            "revision_diff": {"path": str(out_diff.relative_to(ROOT)).replace("\\", "/"), "sha256": diff_sha},
            "summary": {"path": str(out_summary.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256_file(out_summary)},
        },
        "counts": {
            "pool": len(raw_rows),
            "eligible": len(ordered),
            "selected": len(selected_sorted),
            "rejected": len(rejected),
            "natural_total": origin_ct["natural"],
            "natural_fail_total": len(nat_fail_rows),
            "nonzero_nonfailure_count": len(nnf_rows),
            "l25_flagged_pairs": len(l25_flagged),
            "l3_flagged_pairs": len(l3_flagged),
            "ge_512": ge_512,
            "ge_1024": ge_1024,
            "ge_2048": ge_2048,
        },
        "budget_precheck": {k: v for k, v in final_budget.items() if k != "per_sample"},
        "l25_flagged": l25_flagged,
        "l3_flagged": l3_flagged,
        "frozen_day4_files_verified": {
            rel: _sha256_file(ROOT / rel) == meta["sha256"]
            for rel, meta in day4_manifest["frozen_artifacts"]["files"].items()
        },
    }
    if is_r1_1:
        manifest_obj["r1_archive"] = {"path": "data/fresh30.r1.inputs.jsonl", "sha256": EXPECTED_R1_SHA256}
        manifest_obj["amendment_002"] = {"path": "eval/amendments/AMENDMENT-002.md", "sha256": amend2_sha}
        if args.plan.exists():
            manifest_obj["capture_plan"] = {"path": str(args.plan.relative_to(ROOT)).replace("\\", "/"), "sha256": plan_sha}

    out_manifest.write_text(json.dumps(manifest_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    print(f"Revision: {rev_label} | Solver: {solver_status} ({solver_steps} steps)")
    print(f"{rev_label} inputs SHA-256: {inputs_sha}")
    print(f"{rev_label} manifest SHA-256: {_sha256_file(out_manifest)}")
    print(f"natural={origin_ct['natural']}/30, natural_FAIL={len(nat_fail_rows)}, nonzero_nonfailure={len(nnf_rows)}, l25_flagged={len(l25_flagged)}, l3_flagged={len(l3_flagged)}")
    print(f"compactor_native_max={final_budget['compactor_max_prompt_native']}, squeez_max_margin={final_budget['squeez_max_prompt_with_margin']}, est_over={final_budget['estimated_over_budget_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
