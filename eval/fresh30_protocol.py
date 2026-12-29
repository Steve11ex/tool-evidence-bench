"""Fresh-30 R1 / R1.1 inference input whitelist, L2.5 diagnostic dedup, and tokenizer budget checks.

Lives outside frozen ``compactor/`` so Day 4 library hashes remain strictly untouched.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compactor.prompts import SYSTEM_PROMPT, build_user_prompt
from compactor.tokenizer import count_tokens

COMPRESSOR_ALLOWED_KEYS = ("cmd", "exit_code", "raw_output")
READER_ALLOWED_KEYS = ("cmd", "exit_code", "presented_output", "question")

SQUEEZ_GENERIC_QUERY = (
    "Select the smallest set of original log lines needed to understand the command outcome "
    "and preserve actionable diagnostic evidence for an unknown downstream task. "
    "Retain relevant errors, warnings, identifiers, locations, counts, and outcome summaries."
)

SQUEEZ_MAX_INPUT_TOKENS = 4096
COMPACTOR_NUM_CTX = 8192
COMPACTOR_OUTPUT_RESERVE = 2048
COMPACTOR_MAX_INPUT_TOKENS = COMPACTOR_NUM_CTX - COMPACTOR_OUTPUT_RESERVE

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")

# L2.5 diagnostic-identity patterns
_OXLINT_UNIX_RE = re.compile(
    r"^(?P<path>[^:\s]+\.(?:ts|tsx|js|jsx|mjs|cjs)):(?P<line>\d+):(?P<col>\d+):.*\[(?:Warning|Error)/(?P<rule>[^\]]+)\]\s*$"
)
_OXLINT_HDR_RE = re.compile(
    r"^\s*[x!×⚠]\s+(?P<rule>[A-Za-z0-9_.\-]+\([^)]+\)|[^\s:]+):"
)
_OXLINT_LOC_RE = re.compile(
    r",-\[(?P<path>[^:\]]+):(?P<line>\d+):(?P<col>\d+)\]"
)
_CARGO_SHORT_RE = re.compile(
    r"^(?P<path>[^:\s]+\.rs):(?P<line>\d+):(?P<col>\d+):\s*(?:warning|error)(?:\[(?P<code>[^\]]+)\])?:\s*(?P<msg>.+)$"
)
_CARGO_HDR_RE = re.compile(
    r"^(?:warning|error)(?:\[(?P<code>[^\]]+)\])?:\s*(?P<msg>.+)$"
)
_CARGO_LOC_RE = re.compile(
    r"^\s*-->\s*(?P<path>[^:\s]+\.rs):(?P<line>\d+):(?P<col>\d+)"
)
_TSC_RE = re.compile(
    r"^(?P<path>[^:\s]+\.(?:ts|tsx)):(?P<line>\d+):(?P<col>\d+)\s*-\s*(?:error|warning)\s+(?P<code>TS\d+):"
)


def _norm_diag_path(path: str) -> str:
    p = path.strip().replace("\\", "/")
    p = re.sub(r"^/workspace/[^/]+/", "", p)
    p = re.sub(r"^\./", "", p)
    return p.lower()


def extract_diagnostic_identities(raw_output: str, tool_family: str) -> set[tuple[str, int, int, str]]:
    """Extract normalized (path, line, col, rule_or_code) tuples for L2.5 dedup."""
    tf = tool_family.strip().lower()
    lines = [_ANSI_RE.sub("", ln) for ln in raw_output.splitlines()]
    found: set[tuple[str, int, int, str]] = set()

    if tf in ("oxlint", "eslint"):
        pending_rule: str | None = None
        pending_age = 0
        for ln in lines:
            m_u = _OXLINT_UNIX_RE.match(ln.strip())
            if m_u:
                found.add((
                    _norm_diag_path(m_u.group("path")),
                    int(m_u.group("line")),
                    int(m_u.group("col")),
                    m_u.group("rule").strip().lower(),
                ))
                pending_rule = None
                continue
            m_h = _OXLINT_HDR_RE.match(ln)
            if m_h:
                pending_rule = m_h.group("rule").strip().lower()
                pending_age = 0
                continue
            if pending_rule is not None:
                pending_age += 1
                m_l = _OXLINT_LOC_RE.search(ln)
                if m_l:
                    found.add((
                        _norm_diag_path(m_l.group("path")),
                        int(m_l.group("line")),
                        int(m_l.group("col")),
                        pending_rule,
                    ))
                    pending_rule = None
                elif pending_age > 4:
                    pending_rule = None

    elif tf in ("cargo", "rustc", "clippy"):
        pending_key: str | None = None
        pending_age = 0
        for ln in lines:
            s = ln.strip()
            m_s = _CARGO_SHORT_RE.match(s)
            if m_s:
                code = m_s.group("code")
                key = code.strip().lower() if code else m_s.group("msg").split(": help:")[0].strip().lower()[:80]
                found.add((
                    _norm_diag_path(m_s.group("path")),
                    int(m_s.group("line")),
                    int(m_s.group("col")),
                    key,
                ))
                pending_key = None
                continue
            m_h = _CARGO_HDR_RE.match(s)
            if m_h:
                code = m_h.group("code")
                key = code.strip().lower() if code else m_h.group("msg").split(": help:")[0].strip().lower()[:80]
                pending_key = key
                pending_age = 0
                continue
            if pending_key is not None:
                pending_age += 1
                m_l = _CARGO_LOC_RE.match(ln)
                if m_l:
                    found.add((
                        _norm_diag_path(m_l.group("path")),
                        int(m_l.group("line")),
                        int(m_l.group("col")),
                        pending_key,
                    ))
                    pending_key = None
                elif pending_age > 4:
                    pending_key = None

    elif tf == "tsc":
        for ln in lines:
            m_t = _TSC_RE.match(ln.strip())
            if m_t:
                found.add((
                    _norm_diag_path(m_t.group("path")),
                    int(m_t.group("line")),
                    int(m_t.group("col")),
                    m_t.group("code").strip().lower(),
                ))

    return found


def diagnostic_overlap(
    a_diags: set[tuple[str, int, int, str]],
    b_diags: set[tuple[str, int, int, str]],
    *,
    min_comparable: int = 3,
    threshold: float = 0.80,
) -> dict[str, object] | None:
    """Return overlap summary when >=min_comparable diagnostics share >=threshold containment."""
    comp = min(len(a_diags), len(b_diags))
    if comp < min_comparable:
        return None
    inter = len(a_diags & b_diags)
    cont = inter / comp
    if cont >= threshold:
        return {"shared": inter, "min_count": comp, "containment": round(cont, 3)}
    return None


def extract_compressor_input(sample: dict[str, object]) -> dict[str, object]:
    """Strictly extract ONLY whitelisted compressor fields (zero metadata leakage)."""
    return {
        "cmd": str(sample["cmd"]),
        "exit_code": int(sample["exit_code"]),
        "raw_output": str(sample["raw_output"]),
    }


def render_compressor_prompt(sample: dict[str, object]) -> str:
    """Render standardized compactor user prompt using strictly whitelisted fields."""
    clean = extract_compressor_input(sample)
    return build_user_prompt(
        cmd=str(clean["cmd"]),
        exit_code=int(clean["exit_code"]),
        raw_output=str(clean["raw_output"]),
    )


def render_compactor_chatml(sample: dict[str, object]) -> str:
    """Render exact ChatML prompt matching outputs/compactor-4b-v0.2-gguf/Modelfile."""
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{render_compressor_prompt(sample)}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def render_squeez_prompt(sample: dict[str, object], query: str = SQUEEZ_GENERIC_QUERY) -> str:
    """Render official KRLabsOrg/squeez extractor prompt framing using whitelisted fields only."""
    clean = extract_compressor_input(sample)
    raw_output = str(clean["raw_output"])
    if query.strip():
        return f"<query>\n{query.strip()}\n</query>\n\n<tool_output>\n{raw_output}\n</tool_output>"
    return f"<tool_output>\n{raw_output}\n</tool_output>"


def render_reader_prompt(sample: dict[str, object], presented_output: str, question: str) -> str:
    """Render blind single-candidate Reader prompt using strictly whitelisted fields."""
    clean = {
        "cmd": str(sample["cmd"]),
        "exit_code": int(sample["exit_code"]),
        "presented_output": str(presented_output),
        "question": str(question),
    }
    return (
        f"COMMAND: {clean['cmd']}\n"
        f"EXIT_CODE: {clean['exit_code']}\n"
        f"TOOL_OUTPUT:\n{clean['presented_output']}\n\n"
        f"QUESTION:\n{clean['question']}\n\n"
        'Respond strictly in JSON: {"answer": ..., "evidence": ["..."]}'
    )


def render_reader_messages(sample: dict[str, object], presented_output: str, question: str) -> list[dict[str, str]]:
    """Build blind single-candidate Reader chat messages using the frozen Day 7 system prompt."""
    from eval.gold_grader import READER_SYSTEM_PROMPT

    return [
        {"role": "system", "content": READER_SYSTEM_PROMPT},
        {"role": "user", "content": render_reader_prompt(sample, presented_output, question)},
    ]


def render_reader_chatml(sample: dict[str, object], presented_output: str, question: str) -> str:
    """Render exact Qwen ChatML framing for Reader token-budget prechecks."""
    msgs = render_reader_messages(sample, presented_output, question)
    return (
        f"<|im_start|>system\n{msgs[0]['content']}<|im_end|>\n"
        f"<|im_start|>user\n{msgs[1]['content']}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def join_inputs_and_gold(
    inputs_path: Path,
    gold_path: Path,
    *,
    expected_revision: str | None = None,
) -> list[tuple[dict[str, object], dict[str, object]]]:
    """Strongly join inputs and gold by (id, input_sha256, cohort_revision); never by list index."""
    inp_rows = [json.loads(ln) for ln in inputs_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    gold_rows = [json.loads(ln) for ln in gold_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    inp_by_id: dict[str, dict[str, object]] = {}
    for row in inp_rows:
        rid = str(row["id"])
        if rid in inp_by_id:
            raise ValueError(f"Duplicate input id: {rid}")
        inp_by_id[rid] = row

    gold_by_id: dict[str, dict[str, object]] = {}
    for row in gold_rows:
        rid = str(row["id"])
        if rid in gold_by_id:
            raise ValueError(f"Duplicate gold id: {rid}")
        gold_by_id[rid] = row

    if set(inp_by_id) != set(gold_by_id):
        only_in = sorted(set(inp_by_id) - set(gold_by_id))
        only_gd = sorted(set(gold_by_id) - set(inp_by_id))
        raise ValueError(f"ID mismatch between {inputs_path.name} and {gold_path.name}: only_in={only_in}, only_gold={only_gd}")

    pairs: list[tuple[dict[str, object], dict[str, object]]] = []
    for rid in sorted(inp_by_id):
        inp = inp_by_id[rid]
        gld = gold_by_id[rid]
        actual_sha = hashlib.sha256(str(inp["raw_output"]).encode("utf-8")).hexdigest()
        if actual_sha != inp.get("raw_sha256"):
            raise ValueError(
                f"Raw output content drift for {rid}: actual_sha256={actual_sha} != input.raw_sha256={inp.get('raw_sha256')}"
            )
        if actual_sha != gld.get("input_sha256"):
            raise ValueError(
                f"Gold binding mismatch for {rid}: gold.input_sha256={gld.get('input_sha256')} != actual_sha256={actual_sha}"
            )
        if expected_revision is not None and gld.get("cohort_revision") != expected_revision:
            raise ValueError(
                f"Cohort revision mismatch for {rid}: got {gld.get('cohort_revision')!r}, expected {expected_revision!r}"
            )
        pairs.append((inp, gld))
    return pairs


def _count_hf_tokens_batch(prompts: list[str], tokenizer_json: Path) -> list[int]:
    """Count exact token lengths using a HuggingFace tokenizer.json via tokenizers / uv."""
    try:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        tok = Tokenizer.from_file(str(tokenizer_json))
        enc = tok.encode if hasattr(tok, "encode") else tok.compile().encode
        return [len(enc(p).ids) for p in prompts]
    except Exception:
        pass

    helper = (
        "import json, sys\n"
        "from tokenizers import Tokenizer\n"
        "tok = Tokenizer.from_file(sys.argv[1])\n"
        "enc = tok.encode if hasattr(tok, 'encode') else tok.compile().encode\n"
        "prompts = json.loads(sys.stdin.read())\n"
        "print(json.dumps([len(enc(p).ids) for p in prompts]))\n"
    )
    last_err = ""
    for pkg in ("tokenizers<1", "tokenizers"):
        proc = subprocess.run(
            ["uv", "run", "--no-project", "--python", "3.11", "--with", pkg, "python", "-c", helper, str(tokenizer_json)],
            input=json.dumps(prompts),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            check=False,
        )
        if proc.returncode == 0:
            return [int(x) for x in json.loads(proc.stdout.strip())]
        last_err = proc.stderr or proc.stdout
    raise RuntimeError(f"HF tokenizer check failed for {tokenizer_json.name}: {last_err}")


_count_squeez_tokens_batch = _count_hf_tokens_batch


def check_squeez_and_compactor_budgets(
    rows: list[dict[str, object]],
    squeez_tokenizer_dir: Path | None = None,
    qwen3_tokenizer_dir: Path | None = None,
) -> dict[str, object]:
    """Verify prompt token budgets for compactor (native Qwen3 when provided + cl100k proxy) and Squeez."""
    sys_toks, tok_name = count_tokens(SYSTEM_PROMPT)
    degraded = int(tok_name != "tiktoken:cl100k_base")
    comp_est_max = 0
    comp_native_max = 0
    comp_over: list[str] = []
    cl100k_over: list[str] = []
    per_sample: list[dict[str, object]] = []

    squeez_prompts = [render_squeez_prompt(r, SQUEEZ_GENERIC_QUERY) for r in rows]
    squeez_tok_path = (squeez_tokenizer_dir / "tokenizer.json") if squeez_tokenizer_dir else None
    squeez_counts: list[int] | None = None
    squeez_max = 0
    squeez_over: list[str] = []

    qwen3_prompts = [render_compactor_chatml(r) for r in rows]
    qwen3_tok_path = (qwen3_tokenizer_dir / "tokenizer.json") if qwen3_tokenizer_dir else None
    qwen3_counts: list[int] | None = None

    unverified = 0
    if squeez_tok_path and squeez_tok_path.exists():
        squeez_counts = _count_hf_tokens_batch(squeez_prompts, squeez_tok_path)
    else:
        unverified += len(rows)

    if qwen3_tokenizer_dir is not None:
        if qwen3_tok_path and qwen3_tok_path.exists():
            qwen3_counts = _count_hf_tokens_batch(qwen3_prompts, qwen3_tok_path)
        else:
            unverified += len(rows)

    for idx, r in enumerate(rows):
        sid = str(r.get("id") or r.get("candidate_id"))
        raw_tok, _ = count_tokens(str(r["raw_output"]))
        comp_prompt = render_compressor_prompt(r)
        comp_tok, _ = count_tokens(comp_prompt)
        total_comp_est = sys_toks + comp_tok + 16  # ChatML template overhead proxy
        comp_est_max = max(comp_est_max, total_comp_est)
        if raw_tok > 3072:
            cl100k_over.append(sid)

        q3_tok = qwen3_counts[idx] if qwen3_counts is not None else None
        if q3_tok is not None:
            comp_native_max = max(comp_native_max, q3_tok)
            if q3_tok > COMPACTOR_MAX_INPUT_TOKENS:
                comp_over.append(sid)
        elif total_comp_est > COMPACTOR_MAX_INPUT_TOKENS:
            comp_over.append(sid)

        sq_tok = squeez_counts[idx] if squeez_counts is not None else None
        if sq_tok is not None:
            # Include ~96 tokens margin for Squeez system/chat template framing.
            sq_total = sq_tok + 96
            squeez_max = max(squeez_max, sq_total)
            if sq_total > SQUEEZ_MAX_INPUT_TOKENS:
                squeez_over.append(sid)
        else:
            sq_total = None

        per_sample.append(
            {
                "id": sid,
                "raw_cl100k": raw_tok,
                "compactor_prompt_cl100k_est": total_comp_est,
                "compactor_prompt_native_qwen3": q3_tok,
                "squeez_generic_body_tokens": sq_tok,
                "squeez_generic_tokens_with_margin": sq_total,
            }
        )

    est_over_count = len(set(comp_over) | set(squeez_over))
    return {
        "tokenizer_backend": tok_name,
        "tokenizer_degraded_count": degraded,
        "compactor_native_verified": qwen3_counts is not None,
        "compactor_max_prompt_native": comp_native_max if qwen3_counts is not None else None,
        "compactor_max_prompt_cl100k_est": comp_est_max,
        "compactor_budget_limit": COMPACTOR_MAX_INPUT_TOKENS,
        "compactor_over_budget": comp_over,
        "cl100k_raw_over_3072": cl100k_over,
        "squeez_tokenizer_verified": squeez_counts is not None,
        "squeez_body_tokenizer_verified": squeez_counts is not None,
        "squeez_full_render_verified": False,
        "unverified_prompt_budget_count": unverified,
        "squeez_max_prompt_with_margin": squeez_max if squeez_counts is not None else None,
        "squeez_budget_limit": SQUEEZ_MAX_INPUT_TOKENS,
        "squeez_over_budget": squeez_over,
        "estimated_over_budget_count": est_over_count,
        "runtime_truncation_count": None,
        "silent_truncation_count": est_over_count,
        "per_sample": per_sample,
    }
