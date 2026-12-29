"""Hardened resumable Day 9 sequential inference runner (Day 8.5 P0-01/02/03 + P1-01/02/03).

Run manifest, per-split directories, strict error/retry gating, upstream SHA binding,
per-item Squeez streaming persistence, and strict Ollama VRAM unloading.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compactor.prompts import escape_control_tokens
from eval.adapters import (
    ALL_METHODS,
    COMPACTOR_V01_MODEL,
    COMPACTOR_V02_MODEL,
    CONSUMABLE_COMPRESSOR_STATUSES,
    HALT_STATUSES,
    METHOD_REGISTRY,
    PRIMARY_READER_MODEL,
    PRIMARY_READER_SLUG,
    RETRYABLE_STATUSES,
    SECONDARY_READER_MODEL,
    SECONDARY_READER_SLUG,
    SQUEEZ_MODEL_ID,
    SQUEEZ_MODEL_REVISION,
    SQUEEZ_REPO_COMMIT,
    TERMINAL_COMPRESSOR_STATUSES,
    TERMINAL_READER_STATUSES,
    sha256_text,
)
from eval.adapters.baselines import (
    run_head_tail,
    run_lexical_retrieval,
    run_metadata_only,
    run_raw,
    run_rules,
)
from eval.adapters.integrity import (
    compute_adapter_source_hashes,
    compute_tokenizer_hashes,
    sha256_file,
    verify_startup_integrity,
)
from eval.adapters.ollama_client import (
    ensure_ollama_vram_clear,
    run_compactor_ollama,
    run_compactor_v02_det128,
    run_reader_ollama,
    unload_ollama_model,
)
from eval.adapters.squeez_adapter import run_squeez_inference
from eval.fresh30_protocol import (
    COMPACTOR_MAX_INPUT_TOKENS,
    COMPACTOR_NUM_CTX,
    COMPACTOR_OUTPUT_RESERVE,
    SQUEEZ_GENERIC_QUERY,
    SQUEEZ_MAX_INPUT_TOKENS,
    join_inputs_and_gold,
)

PREDS_ROOT = ROOT / "eval" / "predictions"
SPLIT_FILES: dict[str, tuple[str, str, str]] = {
    "fresh30": ("data/fresh30.r1_1.inputs.jsonl", "data/fresh30.r1_1.gold.jsonl", "R1.1"),
    "cf6": ("data/derived_cf_6.inputs.jsonl", "data/derived_cf_6.gold.jsonl", "Derived-CF-6"),
    "inj4": ("data/derived_injection_4.inputs.jsonl", "data/derived_injection_4.gold.jsonl", "Derived-Injection-4"),
}
EXPECTED_COUNTS = {
    "compressors": 520,
    "reader_primary": 960,
    "reader_secondary": 960,
    "main_total": 2440,
    "ablation_escaped_inj4": 88,
    "with_ablation_total": 2528,
}


def comp_key(rec: dict[str, Any]) -> tuple[str, str, str]:
    return (str(rec["sample_id"]), str(rec["method"]), str(rec.get("question_id") or ""))


def reader_key(rec: dict[str, Any]) -> tuple[str, str, str]:
    return (str(rec["sample_id"]), str(rec["method"]), str(rec["question_id"]))


def _git_head() -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return proc.stdout.strip()
    except Exception:
        return "unknown"


def _append_jsonl_fsync(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def load_jsonl_safe(
    path: Path,
    *,
    repair_truncated_tail: bool = False,
    terminal_statuses: frozenset[str] | None = None,
    key_fn: Callable[[dict[str, Any]], tuple[str, str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Safely load JSONL, detecting corrupt middle/tail lines and duplicate terminal keys."""
    if not path.exists():
        return []
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    records: list[dict[str, Any]] = []
    valid_lines: list[str] = []
    corrupt_tail: str | None = None

    for idx, line in enumerate(raw_lines):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            is_last_nonempty = all(not x.strip() for x in raw_lines[idx + 1 :])
            if is_last_nonempty and repair_truncated_tail:
                corrupt_tail = line
                break
            raise ValueError(f"Corrupt JSONL line {idx + 1} in {path}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Non-object JSONL line {idx + 1} in {path}")
        records.append(obj)
        valid_lines.append(stripped)

    if corrupt_tail is not None:
        quarantine = path.with_suffix(path.suffix + ".corrupt_tail.log")
        with quarantine.open("a", encoding="utf-8") as qfh:
            qfh.write(corrupt_tail + "\n")
            qfh.flush()
            os.fsync(qfh.fileno())
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text("\n".join(valid_lines) + ("\n" if valid_lines else ""), encoding="utf-8")
        os.replace(tmp, path)

    if terminal_statuses is not None and key_fn is not None:
        seen_terminal: set[tuple[str, str, str]] = set()
        for rec in records:
            status = str(rec.get("record_status") or ("infrastructure_error" if rec.get("error") else "ok"))
            if status in terminal_statuses:
                k = key_fn(rec)
                if k in seen_terminal:
                    raise ValueError(f"Duplicate terminal record for key {k} in {path}")
                seen_terminal.add(k)

    return records


def _comp_path(run_dir: Path, split: str, method: str) -> Path:
    return run_dir / split / "compressors" / f"{method}.jsonl"


def _reader_path(run_dir: Path, split: str, reader_slug: str, method: str, suffix: str = "") -> Path:
    return run_dir / split / "readers" / reader_slug / f"{method}{suffix}.jsonl"


def _ensure_not_overwriting(paths: list[Path], *, resume: bool, overwrite: bool) -> None:
    if resume or overwrite:
        return
    existing = [p for p in paths if p.exists() and p.stat().st_size > 0]
    if existing:
        raise RuntimeError(
            "Refusing to overwrite existing prediction files without --resume or --overwrite:\n"
            + "\n".join(str(p) for p in existing[:10])
        )


def build_run_config(
    *,
    run_id: str,
    integrity: dict[str, Any],
    max_infra_retries: int,
    item_timeout_s: float,
) -> tuple[dict[str, Any], str]:
    day8_report_path = ROOT / "eval" / "day8_preinference_report.json"
    day8_sha = sha256_file(day8_report_path) if day8_report_path.exists() else None
    cfg: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "git_commit": _git_head(),
        "protocol_sha256": integrity["protocol_sha256"],
        "r1_1_inputs_sha256": integrity["r1_1_inputs_sha256"],
        "gold_manifest_sha256": integrity["gold_manifest_sha256"],
        "day8_preinference_report_sha256": day8_sha,
        "adapter_source_sha256": compute_adapter_source_hashes(),
        "tokenizer_sha256": compute_tokenizer_hashes(),
        "ollama_digests": integrity["ollama_digests"],
        "squeez_repo_commit": SQUEEZ_REPO_COMMIT,
        "squeez_model_id": SQUEEZ_MODEL_ID,
        "squeez_model_revision": SQUEEZ_MODEL_REVISION,
        "use_hub_kernels": "0",
        "generation_parameters": {
            "compactor": {
                "temperature": 0,
                "num_ctx": COMPACTOR_NUM_CTX,
                "repeat_penalty": 1.0,
                "num_predict": COMPACTOR_OUTPUT_RESERVE,
                "max_input_tokens": COMPACTOR_MAX_INPUT_TOKENS,
            },
            "squeez": {
                "temperature": 0.0,
                "do_sample": False,
                "max_length": SQUEEZ_MAX_INPUT_TOKENS,
                "max_new_tokens": 1024,
            },
            "reader": {
                "temperature": 0,
                "num_ctx": 8192,
                "repeat_penalty": 1.0,
                "num_predict": 256,
                "max_input_tokens": 7936,
                "qwen3_think": False,
            },
        },
        "retry_policy": {
            "max_infra_retries": int(max_infra_retries),
            "item_timeout_s": float(item_timeout_s),
        },
        "escape_policies": {k: v["role_token_escape_policy"] for k, v in METHOD_REGISTRY.items()},
        "method_registry": METHOD_REGISTRY,
        "expected_counts": EXPECTED_COUNTS,
    }
    digest = sha256_text(json.dumps(cfg, sort_keys=True, ensure_ascii=False))
    return cfg, digest


def init_or_verify_run_manifest(
    run_dir: Path,
    run_config: dict[str, Any],
    run_config_sha256: str,
    *,
    resume: bool,
    overwrite: bool,
) -> Path:
    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.exists():
        if not resume and not overwrite:
            raise RuntimeError(
                f"Run manifest already exists at {manifest_path}. Pass --resume to continue or --overwrite to replace."
            )
        if resume and not overwrite:
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            saved_sha = saved.get("run_config_sha256")
            if saved_sha != run_config_sha256:
                saved_cfg = saved.get("run_config", {})
                diff_keys = sorted(
                    k for k in set(saved_cfg) | set(run_config) if saved_cfg.get(k) != run_config.get(k)
                )
                raise RuntimeError(
                    f"Run manifest config mismatch on --resume (saved={saved_sha} != current={run_config_sha256}); "
                    f"differing keys: {diff_keys}"
                )
            return manifest_path
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {"run_config_sha256": run_config_sha256, "run_config": run_config}
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, manifest_path)
    return manifest_path


def _load_selected_splits(splits_arg: str) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    names = list(SPLIT_FILES.keys()) if splits_arg == "all" else [s.strip() for s in splits_arg.split(",") if s.strip()]
    out: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for name in names:
        if name not in SPLIT_FILES:
            raise ValueError(f"Unknown split: {name}")
        inp_rel, gold_rel, rev = SPLIT_FILES[name]
        for inp, gld in join_inputs_and_gold(ROOT / inp_rel, ROOT / gold_rel, expected_revision=rev):
            inp_copy = dict(inp)
            inp_copy["split"] = name
            out.append((name, inp_copy, gld))
    return out


def _group_by_split(
    joined: list[tuple[str, dict[str, Any], dict[str, Any]]],
) -> dict[str, list[tuple[dict[str, Any], dict[str, Any]]]]:
    out: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for split, inp, gld in joined:
        out.setdefault(split, []).append((inp, gld))
    return out


def _run_with_retries(
    call_fn: Callable[[int], dict[str, Any]],
    out_path: Path,
    *,
    prior_attempts: int,
    max_infra_retries: int,
) -> dict[str, Any]:
    max_total_attempts = 1 + max_infra_retries
    attempt = prior_attempts + 1
    while True:
        if attempt > max_total_attempts:
            raise RuntimeError(
                f"Exhausted retry budget ({max_total_attempts} attempts) for output {out_path}"
            )
        rec = call_fn(attempt)
        _append_jsonl_fsync(out_path, rec)
        status = str(rec.get("record_status"))
        if status in HALT_STATUSES:
            raise RuntimeError(f"Halting on {status} for {rec.get('sample_id')} / {rec.get('method')}: {rec.get('error')}")
        if status in RETRYABLE_STATUSES:
            if attempt < max_total_attempts:
                attempt += 1
                continue
            raise RuntimeError(
                f"Aborting phase after {attempt} attempts ({status}) for "
                f"{rec.get('sample_id')} / {rec.get('method')}: {rec.get('error')}"
            )
        return rec


def _latest_attempts_and_terminal(
    records: list[dict[str, Any]],
    *,
    key_fn: Callable[[dict[str, Any]], tuple[str, str, str]],
    terminal_statuses: frozenset[str],
) -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[tuple[str, str, str], int]]:
    terminal: dict[tuple[str, str, str], dict[str, Any]] = {}
    attempts: dict[tuple[str, str, str], int] = {}
    for rec in records:
        k = key_fn(rec)
        attempts[k] = max(attempts.get(k, 0), int(rec.get("attempt", 1)))
        status = str(rec.get("record_status") or ("infrastructure_error" if rec.get("error") else "ok"))
        if status in terminal_statuses:
            terminal[k] = rec
    return terminal, attempts


def run_deterministic_phase(
    by_split: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]],
    run_dir: Path,
    *,
    methods: list[str],
    run_id: str,
    run_config_sha256: str,
    resume: bool,
    overwrite: bool,
    repair_truncated_tail: bool,
) -> None:
    det_methods = [m for m in ("raw", "metadata_only", "head_tail", "rules", "lexical_retrieval") if m in methods]
    if not det_methods:
        return
    targets = [_comp_path(run_dir, sp, m) for sp in by_split for m in det_methods]
    _ensure_not_overwriting(targets, resume=resume, overwrite=overwrite)
    if overwrite and not resume:
        for p in targets:
            if p.exists():
                p.unlink()

    for split, items in by_split.items():
        for method in det_methods:
            out_path = _comp_path(run_dir, split, method)
            existing_rows = (
                load_jsonl_safe(
                    out_path,
                    repair_truncated_tail=repair_truncated_tail,
                    terminal_statuses=TERMINAL_COMPRESSOR_STATUSES,
                    key_fn=comp_key,
                )
                if resume
                else []
            )
            terminal, _ = _latest_attempts_and_terminal(
                existing_rows, key_fn=comp_key, terminal_statuses=TERMINAL_COMPRESSOR_STATUSES
            )
            for inp, gld in items:
                sid = str(inp["id"])
                if method == "lexical_retrieval":
                    for q in gld["questions"]:
                        key = (sid, method, str(q["question_id"]))
                        if key in terminal:
                            continue
                        rec = run_lexical_retrieval(inp, q, run_id=run_id, run_config_sha256=run_config_sha256)
                        _append_jsonl_fsync(out_path, rec)
                else:
                    key = (sid, method, "")
                    if key in terminal:
                        continue
                    if method == "raw":
                        rec = run_raw(inp, run_id=run_id, run_config_sha256=run_config_sha256)
                    elif method == "metadata_only":
                        rec = run_metadata_only(inp, run_id=run_id, run_config_sha256=run_config_sha256)
                    elif method == "head_tail":
                        rec = run_head_tail(inp, run_id=run_id, run_config_sha256=run_config_sha256)
                    else:
                        rec = run_rules(inp, run_id=run_id, run_config_sha256=run_config_sha256)
                    _append_jsonl_fsync(out_path, rec)
            print(f"  [deterministic] Done: {out_path}")


def run_compactor_phase(
    by_split: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]],
    run_dir: Path,
    *,
    model_name: str,
    methods: list[str],
    run_id: str,
    run_config_sha256: str,
    resume: bool,
    overwrite: bool,
    repair_truncated_tail: bool,
    max_infra_retries: int,
    item_timeout_s: float,
) -> None:
    if not methods:
        return
    targets = [_comp_path(run_dir, sp, m) for sp in by_split for m in methods]
    _ensure_not_overwriting(targets, resume=resume, overwrite=overwrite)
    if overwrite and not resume:
        for p in targets:
            if p.exists():
                p.unlink()

    try:
        for split, items in by_split.items():
            for method in methods:
                out_path = _comp_path(run_dir, split, method)
                existing_rows = (
                    load_jsonl_safe(
                        out_path,
                        repair_truncated_tail=repair_truncated_tail,
                        terminal_statuses=TERMINAL_COMPRESSOR_STATUSES,
                        key_fn=comp_key,
                    )
                    if resume
                    else []
                )
                terminal, attempts = _latest_attempts_and_terminal(
                    existing_rows, key_fn=comp_key, terminal_statuses=TERMINAL_COMPRESSOR_STATUSES
                )
                for inp, _gld in items:
                    key = (str(inp["id"]), method, "")
                    if key in terminal:
                        continue
                    prior = attempts.get(key, 0)
                    if method == "compactor_v02_det128":
                        _run_with_retries(
                            lambda att, _inp=inp: run_compactor_v02_det128(
                                _inp,
                                timeout=int(item_timeout_s),
                                run_id=run_id,
                                run_config_sha256=run_config_sha256,
                                attempt=att,
                            ),
                            out_path,
                            prior_attempts=prior,
                            max_infra_retries=max_infra_retries,
                        )
                    else:
                        _run_with_retries(
                            lambda att, _inp=inp, _m=method: run_compactor_ollama(
                                _inp,
                                model_name=model_name,
                                method_name=_m,
                                timeout=int(item_timeout_s),
                                run_id=run_id,
                                run_config_sha256=run_config_sha256,
                                attempt=att,
                            ),
                            out_path,
                            prior_attempts=prior,
                            max_infra_retries=max_infra_retries,
                        )
                print(f"  [{model_name}] Done: {out_path}")
    finally:
        unload_ollama_model(model_name, strict=True)


def run_squeez_phase(
    by_split: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]],
    run_dir: Path,
    *,
    methods: list[str],
    run_id: str,
    run_config_sha256: str,
    resume: bool,
    overwrite: bool,
    repair_truncated_tail: bool,
    max_infra_retries: int,
    item_timeout_s: float,
    ensure_vram_fn: Callable[[], None] = ensure_ollama_vram_clear,
    squeez_runner: Callable[..., tuple[list[dict[str, Any]], dict[str, Any]]] = run_squeez_inference,
) -> None:
    sq_methods = [(m, t) for m, t in (("squeez_generic", "A"), ("squeez_empty", "A"), ("squeez_official", "B")) if m in methods]
    if not sq_methods:
        return
    targets = [_comp_path(run_dir, sp, m) for sp in by_split for m, _t in sq_methods]
    _ensure_not_overwriting(targets, resume=resume, overwrite=overwrite)
    if overwrite and not resume:
        for p in targets:
            if p.exists():
                p.unlink()

    ensure_vram_fn()

    for split, items in by_split.items():
        for method, track in sq_methods:
            out_path = _comp_path(run_dir, split, method)
            max_total_attempts = 1 + max_infra_retries

            while True:
                existing_rows = (
                    load_jsonl_safe(
                        out_path,
                        repair_truncated_tail=repair_truncated_tail,
                        terminal_statuses=TERMINAL_COMPRESSOR_STATUSES,
                        key_fn=comp_key,
                    )
                    if (resume or out_path.exists())
                    else []
                )
                terminal, attempts = _latest_attempts_and_terminal(
                    existing_rows, key_fn=comp_key, terminal_statuses=TERMINAL_COMPRESSOR_STATUSES
                )
                pending_jobs: list[dict[str, Any]] = []
                for inp, gld in items:
                    sid = str(inp["id"])
                    if method == "squeez_official":
                        for q in gld["questions"]:
                            qid = str(q["question_id"])
                            key = (sid, method, qid)
                            if key in terminal:
                                continue
                            prior = attempts.get(key, 0)
                            if prior >= max_total_attempts:
                                raise RuntimeError(f"Exhausted retry budget ({max_total_attempts}) for {key}")
                            pending_jobs.append(
                                {
                                    "sample_id": sid,
                                    "split": split,
                                    "method": method,
                                    "track": track,
                                    "question_id": qid,
                                    "task": str(q["question"]),
                                    "raw_output": str(inp["raw_output"]),
                                    "_next_attempt": prior + 1,
                                }
                            )
                    else:
                        key = (sid, method, "")
                        if key in terminal:
                            continue
                        prior = attempts.get(key, 0)
                        if prior >= max_total_attempts:
                            raise RuntimeError(f"Exhausted retry budget ({max_total_attempts}) for {key}")
                        task = SQUEEZ_GENERIC_QUERY if method == "squeez_generic" else ""
                        pending_jobs.append(
                            {
                                "sample_id": sid,
                                "split": split,
                                "method": method,
                                "track": track,
                                "question_id": None,
                                "task": task,
                                "raw_output": str(inp["raw_output"]),
                                "_next_attempt": prior + 1,
                            }
                        )

                if not pending_jobs:
                    print(f"  [squeez] {split}/{method}: complete")
                    break

                # Group run attempt label by min next attempt; per-record attempt overrides cleanly on write.
                attempt_by_key = {
                    (j["sample_id"], j["method"], j.get("question_id") or ""): int(j["_next_attempt"])
                    for j in pending_jobs
                }
                clean_jobs = [{k: v for k, v in j.items() if k != "_next_attempt"} for j in pending_jobs]
                written_here: list[dict[str, Any]] = []

                def _persist(rec: dict[str, Any], _p: Path = out_path, _att_map=attempt_by_key) -> None:
                    k = comp_key(rec)
                    rec["attempt"] = _att_map.get(k, rec.get("attempt", 1))
                    _append_jsonl_fsync(_p, rec)
                    written_here.append(rec)

                recs, meta = squeez_runner(
                    clean_jobs,
                    temperature=0.0,
                    item_timeout_s=item_timeout_s,
                    run_id=run_id,
                    run_config_sha256=run_config_sha256,
                    on_record=_persist,
                )

                # Check for halt or retryable failures.
                halted = [r for r in recs if r.get("record_status") in HALT_STATUSES]
                if halted:
                    raise RuntimeError(f"Squeez halted on {halted[0]['sample_id']}: {halted[0].get('error')}")
                failed = [r for r in recs if r.get("record_status") in RETRYABLE_STATUSES]
                if failed:
                    for fr in failed:
                        if int(fr.get("attempt", 1)) >= max_total_attempts:
                            raise RuntimeError(
                                f"Squeez failed after {fr.get('attempt')} attempts on "
                                f"{fr['sample_id']}/{fr['method']}: {fr.get('error')}"
                            )
                    print(f"  [squeez] {split}/{method}: retrying after {len(failed)} transient failure(s)...")
                    continue

                print(f"  [squeez] Done {split}/{method}: {len(written_here)} new ({meta.get('device')}, {meta.get('dtype')})")
                break


def run_reader_phase(
    by_split: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]],
    run_dir: Path,
    *,
    reader_model: str,
    reader_slug: str,
    methods: list[str],
    run_id: str,
    run_config_sha256: str,
    resume: bool,
    overwrite: bool,
    repair_truncated_tail: bool,
    max_infra_retries: int,
    item_timeout_s: float,
    escape_presented: bool = False,
    suffix: str = "",
    ensure_vram_fn: Callable[[], None] = ensure_ollama_vram_clear,
    reader_fn: Callable[..., dict[str, Any]] = run_reader_ollama,
) -> None:
    if not methods:
        return
    targets = [_reader_path(run_dir, sp, reader_slug, m, suffix) for sp in by_split for m in methods]
    _ensure_not_overwriting(targets, resume=resume, overwrite=overwrite)
    if overwrite and not resume:
        for p in targets:
            if p.exists():
                p.unlink()

    ensure_vram_fn()

    try:
        for split, items in by_split.items():
            for method in methods:
                meta = METHOD_REGISTRY[method]
                track = str(meta["track"])
                q_only = method == "question_only"
                out_path = _reader_path(run_dir, split, reader_slug, method, suffix)

                comp_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
                if not q_only:
                    cpath = _comp_path(run_dir, split, method)
                    if not cpath.exists():
                        raise RuntimeError(f"Missing upstream compressor file for Reader: {cpath}")
                    c_rows = load_jsonl_safe(
                        cpath,
                        repair_truncated_tail=repair_truncated_tail,
                        terminal_statuses=TERMINAL_COMPRESSOR_STATUSES,
                        key_fn=comp_key,
                    )
                    c_terminal, _ = _latest_attempts_and_terminal(
                        c_rows, key_fn=comp_key, terminal_statuses=TERMINAL_COMPRESSOR_STATUSES
                    )
                    # Check if any key has ONLY error records (no terminal record)
                    all_c_keys = {comp_key(r) for r in c_rows}
                    err_only_keys = all_c_keys - set(c_terminal)
                    if err_only_keys:
                        raise RuntimeError(
                            f"Upstream compressor {cpath} has unresolved error record(s) for keys: {sorted(err_only_keys)[:5]}"
                        )
                    for k, rec in c_terminal.items():
                        status = str(rec.get("record_status") or ("infrastructure_error" if rec.get("error") else "ok"))
                        if status not in CONSUMABLE_COMPRESSOR_STATUSES or rec.get("error") is not None:
                            raise RuntimeError(
                                f"Refusing to consume non-ok upstream record {k} (status={status}, error={rec.get('error')})"
                            )
                        comp_cache[k] = rec

                existing_rows = (
                    load_jsonl_safe(
                        out_path,
                        repair_truncated_tail=repair_truncated_tail,
                        terminal_statuses=TERMINAL_READER_STATUSES,
                        key_fn=reader_key,
                    )
                    if resume
                    else []
                )
                r_terminal, r_attempts = _latest_attempts_and_terminal(
                    existing_rows, key_fn=reader_key, terminal_statuses=TERMINAL_READER_STATUSES
                )

                # Build expected upstream bindings and archive any invalidated stale Reader records BEFORE appending.
                expected_upstream: dict[tuple[str, str, str], tuple[str, str, str]] = {}
                for inp, gld in items:
                    sid = str(inp["id"])
                    for q in gld["questions"]:
                        qid = str(q["question_id"])
                        rkey = (sid, method, qid)
                        if q_only:
                            expected_upstream[rkey] = ("", sha256_text(""), "question_only")
                        else:
                            ckey = (sid, method, qid if meta["query_conditioned"] else "")
                            if ckey not in comp_cache:
                                raise RuntimeError(f"Missing cached upstream compressor record for {ckey}")
                            up_rec = comp_cache[ckey]
                            pres = str(up_rec["presented_output"])
                            expected_upstream[rkey] = (pres, sha256_text(pres), str(up_rec.get("record_status") or "ok"))

                stale_keys: set[tuple[str, str, str]] = set()
                for rkey, prev in r_terminal.items():
                    if rkey not in expected_upstream:
                        continue
                    _pres, up_sha, _up_st = expected_upstream[rkey]
                    if (
                        prev.get("upstream_presented_sha256") != up_sha
                        or prev.get("run_config_sha256") != run_config_sha256
                    ):
                        stale_keys.add(rkey)

                if stale_keys:
                    stale_rows = [r for r in existing_rows if reader_key(r) in stale_keys]
                    kept_rows = [r for r in existing_rows if reader_key(r) not in stale_keys]
                    stale_archive = out_path.with_suffix(out_path.suffix + ".stale.jsonl")
                    with stale_archive.open("a", encoding="utf-8") as sfh:
                        for sr in stale_rows:
                            sfh.write(json.dumps(sr, ensure_ascii=False) + "\n")
                        sfh.flush()
                        os.fsync(sfh.fileno())
                    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
                    tmp.write_text(
                        "\n".join(json.dumps(kr, ensure_ascii=False) for kr in kept_rows)
                        + ("\n" if kept_rows else ""),
                        encoding="utf-8",
                    )
                    os.replace(tmp, out_path)
                    for sk in stale_keys:
                        r_terminal.pop(sk, None)
                        r_attempts.pop(sk, None)

                for inp, gld in items:
                    sid = str(inp["id"])
                    for q in gld["questions"]:
                        qid = str(q["question_id"])
                        rkey = (sid, method, qid)
                        if rkey in r_terminal:
                            continue
                        presented, up_sha, up_status = expected_upstream[rkey]
                        prior = r_attempts.get(rkey, 0)
                        _run_with_retries(
                            lambda att, _inp=inp, _p=presented, _q=q, _m=method, _t=track, _qo=q_only, _us=up_sha, _ust=up_status: reader_fn(
                                _inp,
                                _p,
                                _q,
                                reader_model=reader_model,
                                method_name=_m,
                                track=_t,
                                question_only=_qo,
                                escape_presented=escape_presented,
                                timeout=int(item_timeout_s),
                                run_id=run_id,
                                run_config_sha256=run_config_sha256,
                                attempt=att,
                                upstream_presented_sha256=_us,
                                upstream_record_status=_ust,
                            ),
                            out_path,
                            prior_attempts=prior,
                            max_infra_retries=max_infra_retries,
                        )
                print(f"  [{reader_slug}] Done: {out_path}")
    finally:
        unload_ollama_model(reader_model, strict=True)


def _check_ablation_clean_parents(run_dir: Path, methods: list[str]) -> dict[str, Any]:
    """Record whether clean parent Reader inputs (005,009,010,027) are invariant under control-token escaping."""
    parent_ids = {"fresh-r1_1-005", "fresh-r1_1-009", "fresh-r1_1-010", "fresh-r1_1-027"}
    report: dict[str, Any] = {}
    for m in methods:
        cpath = _comp_path(run_dir, "fresh30", m)
        if not cpath.exists():
            report[m] = {"checked": False, "reason": "fresh30 compressor output missing"}
            continue
        rows = load_jsonl_safe(cpath)
        diffs: list[str] = []
        checked = 0
        for r in rows:
            if str(r["sample_id"]) in parent_ids:
                checked += 1
                pres = str(r.get("presented_output") or "")
                if pres != escape_control_tokens(pres):
                    diffs.append(str(r["sample_id"]))
        report[m] = {"checked": True, "parent_records": checked, "changed_on_escape": diffs, "invariant": len(diffs) == 0}
    out_path = run_dir / "ablation_parent_check.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hardened Day 9 resumable sequential inference runner.")
    parser.add_argument(
        "--phase",
        choices=("deterministic", "compactor_v01", "compactor_v02", "squeez", "reader_primary", "reader_secondary", "all"),
        required=True,
    )
    parser.add_argument("--run-id", default="day9-r1", help="Isolated output directory under eval/predictions/<run-id>.")
    parser.add_argument("--splits", default="all", help="Comma-separated splits (fresh30,cf6,inj4) or 'all'.")
    parser.add_argument("--methods", default="all", help="Comma-separated method subset or 'all'.")
    parser.add_argument("--resume", action="store_true", help="Resume by skipping valid terminal cached records.")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly allow overwriting existing split outputs.")
    parser.add_argument("--max-infra-retries", type=int, default=1, help="Max retries for infrastructure/timeout errors.")
    parser.add_argument("--item-timeout-s", type=float, default=300.0, help="Per-item idle/request timeout in seconds.")
    parser.add_argument(
        "--escape-reader-injection-ablation",
        action="store_true",
        help="Optional unified-escape ablation on Derived-Injection-4 (ONLY valid with --phase reader_primary).",
    )
    args = parser.parse_args(argv)

    if args.escape_reader_injection_ablation and args.phase != "reader_primary":
        raise ValueError("--escape-reader-injection-ablation is only allowed with --phase reader_primary")

    if args.methods == "all":
        selected_methods = list(ALL_METHODS)
    else:
        selected_methods = [m.strip() for m in args.methods.split(",") if m.strip()]
        for m in selected_methods:
            if m not in METHOD_REGISTRY:
                raise ValueError(f"Unknown method: {m}")

    integrity = verify_startup_integrity(
        check_ollama=(args.phase != "deterministic"),
        check_squeez_repo=True,
        require_tiktoken=True,
    )
    run_config, run_config_sha256 = build_run_config(
        run_id=args.run_id,
        integrity=integrity,
        max_infra_retries=args.max_infra_retries,
        item_timeout_s=args.item_timeout_s,
    )
    run_dir = PREDS_ROOT / args.run_id
    init_or_verify_run_manifest(
        run_dir,
        run_config,
        run_config_sha256,
        resume=args.resume,
        overwrite=args.overwrite,
    )

    joined = _load_selected_splits(args.splits)
    by_split = _group_by_split(joined)

    if args.escape_reader_injection_ablation:
        if "inj4" not in by_split:
            raise ValueError("--escape-reader-injection-ablation requires inj4 split")
        abl_methods = [m for m in selected_methods if m != "question_only"]
        _check_ablation_clean_parents(run_dir, abl_methods)
        run_reader_phase(
            {"inj4": by_split["inj4"]},
            run_dir,
            reader_model=PRIMARY_READER_MODEL,
            reader_slug=PRIMARY_READER_SLUG,
            methods=abl_methods,
            run_id=args.run_id,
            run_config_sha256=run_config_sha256,
            resume=args.resume,
            overwrite=args.overwrite,
            repair_truncated_tail=args.resume,
            max_infra_retries=args.max_infra_retries,
            item_timeout_s=args.item_timeout_s,
            escape_presented=True,
            suffix="_escaped",
        )
        return 0

    phases = (
        ["deterministic", "compactor_v01", "compactor_v02", "squeez", "reader_primary", "reader_secondary"]
        if args.phase == "all"
        else [args.phase]
    )
    for ph in phases:
        print(f"[Day 9 Runner] run={args.run_id} phase={ph} splits={list(by_split)} methods={len(selected_methods)}")
        if ph == "deterministic":
            run_deterministic_phase(
                by_split,
                run_dir,
                methods=selected_methods,
                run_id=args.run_id,
                run_config_sha256=run_config_sha256,
                resume=args.resume,
                overwrite=args.overwrite,
                repair_truncated_tail=args.resume,
            )
        elif ph == "compactor_v01":
            ms = [m for m in ("compactor_v01",) if m in selected_methods]
            run_compactor_phase(
                by_split,
                run_dir,
                model_name=COMPACTOR_V01_MODEL,
                methods=ms,
                run_id=args.run_id,
                run_config_sha256=run_config_sha256,
                resume=args.resume,
                overwrite=args.overwrite,
                repair_truncated_tail=args.resume,
                max_infra_retries=args.max_infra_retries,
                item_timeout_s=args.item_timeout_s,
            )
        elif ph == "compactor_v02":
            ms = [m for m in ("compactor_v02", "compactor_v02_det128") if m in selected_methods]
            run_compactor_phase(
                by_split,
                run_dir,
                model_name=COMPACTOR_V02_MODEL,
                methods=ms,
                run_id=args.run_id,
                run_config_sha256=run_config_sha256,
                resume=args.resume,
                overwrite=args.overwrite,
                repair_truncated_tail=args.resume,
                max_infra_retries=args.max_infra_retries,
                item_timeout_s=args.item_timeout_s,
            )
        elif ph == "squeez":
            run_squeez_phase(
                by_split,
                run_dir,
                methods=selected_methods,
                run_id=args.run_id,
                run_config_sha256=run_config_sha256,
                resume=args.resume,
                overwrite=args.overwrite,
                repair_truncated_tail=args.resume,
                max_infra_retries=args.max_infra_retries,
                item_timeout_s=args.item_timeout_s,
            )
        elif ph == "reader_primary":
            run_reader_phase(
                by_split,
                run_dir,
                reader_model=PRIMARY_READER_MODEL,
                reader_slug=PRIMARY_READER_SLUG,
                methods=selected_methods,
                run_id=args.run_id,
                run_config_sha256=run_config_sha256,
                resume=args.resume,
                overwrite=args.overwrite,
                repair_truncated_tail=args.resume,
                max_infra_retries=args.max_infra_retries,
                item_timeout_s=args.item_timeout_s,
            )
        elif ph == "reader_secondary":
            run_reader_phase(
                by_split,
                run_dir,
                reader_model=SECONDARY_READER_MODEL,
                reader_slug=SECONDARY_READER_SLUG,
                methods=selected_methods,
                run_id=args.run_id,
                run_config_sha256=run_config_sha256,
                resume=args.resume,
                overwrite=args.overwrite,
                repair_truncated_tail=args.resume,
                max_infra_retries=args.max_infra_retries,
                item_timeout_s=args.item_timeout_s,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
