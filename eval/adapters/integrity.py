"""Startup whole-file SHA-256, Ollama digest, pinned repo, tokenizer, and control-token audits."""

from __future__ import annotations

import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

from compactor.tokenizer import count_tokens

from . import SQUEEZ_REPO_COMMIT

ROOT = Path(__file__).resolve().parent.parent.parent

CONTROL_TOKEN_PATTERNS: tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<relevant_lines>",
    "</relevant_lines>",
    "<tool_output>",
    "</tool_output>",
)

PINNED_DAY4_MANIFEST_SHA256 = "1758cbee88f2a5e10c1d04df501a66c2e06946976599dc727a82a8a227a2b4b5"
PINNED_R1_1_MANIFEST_SHA256 = "ba9151861a5aea101274094ad1974a1e4547df763be3eb78562396e2213b4d78"
PINNED_R1_1_INPUTS_SHA256 = "645650732f5f44ac3ad48cfee14f413cee66b304c71daab7163fd9d54b1dc53b"
PINNED_GOLD_MANIFEST_SHA256 = "c204b471e356ed4d51d762665331f78d1a1f2e871c2b375762a1494f0468d307"

REQUIRED_OLLAMA_MODELS: tuple[str, ...] = (
    "compactor-4b:latest",
    "compactor-4b-v0.2:latest",
    "qwen2.5-coder:14b",
    "qwen3:14b",
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file's exact raw bytes."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def has_control_tokens(text: str) -> list[str]:
    """Return sorted unique control/framing markers present verbatim in ``text``."""
    if not text:
        return []
    return [tok for tok in CONTROL_TOKEN_PATTERNS if tok in text]


def _check_hash(rel_path: str, expected: str, mismatches: list[str], checked: dict[str, str]) -> None:
    p = ROOT / rel_path
    if not p.exists():
        mismatches.append(f"MISSING: {rel_path}")
        return
    actual = sha256_file(p)
    checked[rel_path] = actual
    if actual != expected:
        mismatches.append(f"HASH_MISMATCH: {rel_path} actual={actual} expected={expected}")


def compute_adapter_source_hashes() -> dict[str, str]:
    """Hash all adapter source files and Day 9 runner for run manifest freezing."""
    out: dict[str, str] = {}
    for p in sorted((ROOT / "eval" / "adapters").glob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        out[rel] = sha256_file(p)
    runner = ROOT / "scripts" / "run_day9_inference.py"
    if runner.exists():
        out["scripts/run_day9_inference.py"] = sha256_file(runner)
    return out


def compute_tokenizer_hashes() -> dict[str, str]:
    """Hash local cached tokenizer & template files used for prechecks and native counts."""
    rels = (
        "eval/work/qwen3_tokenizer/tokenizer.json",
        "eval/work/qwen25_coder_tokenizer/tokenizer.json",
        "eval/work/squeez_tokenizer/tokenizer.json",
        "eval/work/squeez_tokenizer/chat_template.jinja",
    )
    out: dict[str, str] = {}
    for rel in rels:
        p = ROOT / rel
        if p.exists():
            out[rel] = sha256_file(p)
    return out


def verify_ollama_digests(manifest: dict[str, Any], base_url: str = "http://127.0.0.1:11434") -> dict[str, str]:
    """Query local Ollama /api/tags (bypassing HTTP proxy) and confirm exact pinned digests."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"{base_url.rstrip('/')}/api/tags", timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    by_name = {str(m.get("name")): str(m.get("digest")) for m in data.get("models", [])}
    expected_models = manifest.get("ollama_models", {})
    verified: dict[str, str] = {}
    mismatches: list[str] = []
    for name in REQUIRED_OLLAMA_MODELS:
        exp_digest = str(expected_models[name]["digest"])
        act_digest = by_name.get(name)
        if act_digest is None:
            mismatches.append(f"OLLAMA_MISSING: {name}")
        elif act_digest != exp_digest:
            mismatches.append(f"OLLAMA_DIGEST_MISMATCH: {name} actual={act_digest} expected={exp_digest}")
        else:
            verified[name] = act_digest
    if mismatches:
        raise RuntimeError("Ollama digest verification failed:\n" + "\n".join(mismatches))
    return verified


def verify_squeez_repo_pin(repo_dir: Path | None = None) -> dict[str, Any]:
    """Verify cloned KRLabsOrg/squeez repo matches the exact pinned commit and is clean.

    Returns a project-relative POSIX path when inside ``ROOT`` to avoid leaking local user paths.
    """
    target = repo_dir or (ROOT / "eval" / "work" / "squeez_repo")
    if not (target / ".git").exists():
        raise RuntimeError(f"Squeez repo missing at {target}")
    head_proc = subprocess.run(
        ["git", "-C", str(target), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    head = head_proc.stdout.strip()
    if head != SQUEEZ_REPO_COMMIT:
        raise RuntimeError(f"Squeez repo HEAD mismatch: actual={head} expected={SQUEEZ_REPO_COMMIT}")
    status_proc = subprocess.run(
        ["git", "-C", str(target), "status", "--porcelain"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    dirty = bool(status_proc.stdout.strip())
    if dirty:
        raise RuntimeError(f"Squeez repo is dirty:\n{status_proc.stdout.strip()}")
    try:
        rel_path = target.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        rel_path = target.name
    return {"path": rel_path, "head": head, "dirty": dirty}


def verify_startup_integrity(
    *,
    check_ollama: bool = True,
    check_squeez_repo: bool = True,
    require_tiktoken: bool = True,
    ollama_base_url: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    """Verify all Day 4, Gate A R1.1, Gate B1.1 frozen manifests/files, tiktoken, Ollama digests, and Squeez pin."""
    if require_tiktoken:
        _, tok_backend = count_tokens("verify")
        if tok_backend != "tiktoken:cl100k_base":
            raise RuntimeError(f"Formal evaluation requires tiktoken:cl100k_base, got {tok_backend!r}")

    mismatches: list[str] = []
    checked_hashes: dict[str, str] = {}

    day4_manifest_path = ROOT / "eval" / "fresh30_manifest.json"
    r1_1_manifest_path = ROOT / "eval" / "fresh30_manifest_r1_1.json"
    gold_manifest_path = ROOT / "eval" / "gold_manifest.json"

    # Pin ALL three manifests BEFORE parsing them (Day 8.5 P0-03).
    _check_hash("eval/fresh30_manifest.json", PINNED_DAY4_MANIFEST_SHA256, mismatches, checked_hashes)
    _check_hash("eval/fresh30_manifest_r1_1.json", PINNED_R1_1_MANIFEST_SHA256, mismatches, checked_hashes)
    _check_hash("eval/gold_manifest.json", PINNED_GOLD_MANIFEST_SHA256, mismatches, checked_hashes)
    if mismatches:
        raise RuntimeError("Manifest hash verification failed:\n" + "\n".join(mismatches))

    day4 = json.loads(day4_manifest_path.read_text(encoding="utf-8"))
    r1_1 = json.loads(r1_1_manifest_path.read_text(encoding="utf-8"))
    gold = json.loads(gold_manifest_path.read_text(encoding="utf-8"))

    # PROTOCOL.md
    _check_hash(day4["protocol"]["path"], day4["protocol"]["sha256"], mismatches, checked_hashes)

    # All 7 frozen Day 4 SDK / Modelfile artifacts
    for rel_path, meta in day4["frozen_artifacts"]["files"].items():
        _check_hash(rel_path, meta["sha256"], mismatches, checked_hashes)

    # Whole-file Gate A R1.1 inputs hash (covers cmd, exit_code, raw_output, metadata)
    _check_hash(
        r1_1["r1_1_artifacts"]["inputs"]["path"],
        PINNED_R1_1_INPUTS_SHA256,
        mismatches,
        checked_hashes,
    )

    # Gate B1.1 gold artifacts + validation report
    for rel_path, meta in gold["artifacts"].items():
        _check_hash(rel_path, meta["sha256"], mismatches, checked_hashes)

    # Frozen Gate B1.1 tooling (gold_grader.py, fresh30_protocol.py)
    for rel_path in ("eval/gold_grader.py", "eval/fresh30_protocol.py"):
        _check_hash(rel_path, gold["tooling_sha256"][rel_path], mismatches, checked_hashes)

    if mismatches:
        raise RuntimeError("Frozen artifact integrity check failed:\n" + "\n".join(mismatches))

    ollama_verified: dict[str, str] | None = None
    if check_ollama:
        ollama_verified = verify_ollama_digests(day4, base_url=ollama_base_url)

    squeez_verified: dict[str, Any] | None = None
    if check_squeez_repo:
        squeez_verified = verify_squeez_repo_pin()

    return {
        "ok": True,
        "files_verified": len(checked_hashes),
        "tokenizer_backend": "tiktoken:cl100k_base" if require_tiktoken else count_tokens("verify")[1],
        "r1_1_inputs_sha256": checked_hashes["data/fresh30.r1_1.inputs.jsonl"],
        "protocol_sha256": checked_hashes["PROTOCOL.md"],
        "gold_manifest_sha256": checked_hashes["eval/gold_manifest.json"],
        "ollama_digests": ollama_verified,
        "squeez_repo": squeez_verified,
        "hashes": checked_hashes,
    }
