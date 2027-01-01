"""Post-hoc community tools addendum runner (`day15-community`).

Benchmarks 3 major open-source context/tool-output compressors on the exact frozen
`Fresh-30 R1.1`, `Derived-CF-6`, and `Derived-Injection-4` cohorts and pinned
primary Reader (`qwen2.5-coder:14b`) WITHOUT modifying any frozen file or `day9-r1`:

- `rtk_pipe`: `rtk-ai/rtk` v1.4.0 (`rtk.exe pipe -f <filter>`)
- `headroom`: `headroom-ai` 0.47.0 (`headroom.compress()` default pipeline with proper OpenAI `tool_calls` pairing)
- `llmlingua2`: `llmlingua` 0.2.2 (`microsoft/llmlingua-2-xlm-roberta-large-meetingbank`, `rate=0.5`, `force_tokens=['\\n', '.']`, `drop_consecutive=True`)

Usage:
  python -B scripts/run_community_eval.py --phase compressors
  python -B scripts/run_community_eval.py --phase reader_primary
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compactor.tokenizer import count_tokens
from eval.adapters import make_compressor_record, sha256_text
from eval.adapters.integrity import (
    PINNED_DAY4_MANIFEST_SHA256,
    PINNED_GOLD_MANIFEST_SHA256,
    PINNED_R1_1_INPUTS_SHA256,
    PINNED_R1_1_MANIFEST_SHA256,
    has_control_tokens,
    sha256_file,
    verify_ollama_digests,
)
from eval.adapters.ollama_client import (
    DEFAULT_OLLAMA_BASE,
    PRIMARY_READER_MODEL,
    ensure_ollama_vram_clear,
    run_reader_ollama,
)
from eval.fresh30_protocol import join_inputs_and_gold

RUN_ID = "day15-community"
PRED_ROOT = ROOT / "eval" / "predictions" / RUN_ID
METHODS = ("rtk_pipe", "headroom", "llmlingua2")

RTK_EXE = ROOT / "eval" / "work" / "rtk" / "rtk.exe"
HEADROOM_PY = ROOT / "eval" / "work" / "venv-headroom" / "Scripts" / "python.exe"
LLMLINGUA_PY = ROOT / "eval" / "work" / "venv-llmlingua" / "Scripts" / "python.exe"
LLMLINGUA_MODEL = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"

SPLIT_SPECS = (
    ("fresh30", ROOT / "data" / "fresh30.r1_1.inputs.jsonl", ROOT / "data" / "fresh30.r1_1.gold.jsonl", "R1.1"),
    ("cf6", ROOT / "data" / "derived_cf_6.inputs.jsonl", ROOT / "data" / "derived_cf_6.gold.jsonl", "Derived-CF-6"),
    ("inj4", ROOT / "data" / "derived_injection_4.inputs.jsonl", ROOT / "data" / "derived_injection_4.gold.jsonl", "Derived-Injection-4"),
)


def _write_jsonl_lf(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _pick_rtk_filter(cmd: str) -> str:
    """Strictly route by whitelisted command prefix to RTK v1.4.0 pipe filters (no gold leakage)."""
    c = cmd.strip().lower()
    if c.startswith("pytest"):
        return "pytest"
    if c.startswith("rg "):
        return "rg"
    if c.startswith("npx tsc"):
        return "tsc"
    if c.startswith("git status"):
        return "git-status"
    if c.startswith("git log"):
        return "git-log"
    if c.startswith("git diff --no-index"):
        return "git-diff"
    # Note: rtk.exe pipe -f cargo only maps to filter_cargo_test (not cargo-check/cargo-clippy),
    # so cargo check/clippy, oxlint, curl, ffmpeg, npm, uv, and git apply route to generic `log`.
    return "log"


def _load_all_splits() -> dict[str, list[tuple[dict[str, object], dict[str, object]]]]:
    if sha256_file(ROOT / "eval/fresh30_manifest.json") != PINNED_DAY4_MANIFEST_SHA256:
        raise RuntimeError("Day 4 manifest drift")
    if sha256_file(ROOT / "eval/fresh30_manifest_r1_1.json") != PINNED_R1_1_MANIFEST_SHA256:
        raise RuntimeError("R1.1 manifest drift")
    if sha256_file(ROOT / "eval/gold_manifest.json") != PINNED_GOLD_MANIFEST_SHA256:
        raise RuntimeError("Gold manifest drift")
    if sha256_file(ROOT / "data/fresh30.r1_1.inputs.jsonl") != PINNED_R1_1_INPUTS_SHA256:
        raise RuntimeError("R1.1 inputs drift")

    out: dict[str, list[tuple[dict[str, object], dict[str, object]]]] = {}
    for split, inp_p, gld_p, rev in SPLIT_SPECS:
        out[split] = join_inputs_and_gold(inp_p, gld_p, expected_revision=rev)
    return out


def _run_rtk_phase(
    splits: dict[str, list[tuple[dict[str, object], dict[str, object]]]],
    run_cfg_sha: str,
) -> dict[str, Any]:
    if not RTK_EXE.exists():
        raise FileNotFoundError(f"Missing RTK binary: {RTK_EXE}")
    ver = subprocess.run([str(RTK_EXE), "--version"], capture_output=True, text=True, check=True).stdout.strip()
    bin_sha = sha256_file(RTK_EXE)

    counts: dict[str, int] = {}
    for split, pairs in splits.items():
        rows: list[dict[str, Any]] = []
        for inp, _gld in pairs:
            sid = str(inp["id"])
            cmd = str(inp["cmd"])
            raw = str(inp["raw_output"])
            flt = _pick_rtk_filter(cmd)
            t0 = time.perf_counter()
            proc = subprocess.run(
                [str(RTK_EXE), "pipe", "-f", flt],
                input=raw,
                text=True,
                encoding="utf-8",
                capture_output=True,
                check=False,
            )
            lat_ms = (time.perf_counter() - t0) * 1000.0
            if proc.returncode != 0:
                raise RuntimeError(f"rtk pipe -f {flt} failed on {sid}: {proc.stderr}")
            presented = proc.stdout.rstrip("\r\n") if proc.stdout else ""
            raw_tok, _ = count_tokens(raw)
            out_tok, _ = count_tokens(presented)
            rows.append(
                make_compressor_record(
                    run_id=RUN_ID,
                    run_config_sha256=run_cfg_sha,
                    record_status="ok",
                    sample_id=sid,
                    split=split,
                    method="rtk_pipe",
                    track="A",
                    question_id=None,
                    model_revision=f"{ver} (bin:{bin_sha[:12]})",
                    quantization="none",
                    runtime="rust-cli-pipe",
                    role_token_escape_policy="none_passthrough",
                    input_has_control_tokens=has_control_tokens(raw),
                    output_has_control_tokens=has_control_tokens(presented),
                    rendered_prompt_sha256=None,
                    route_mode=f"rtk:{flt}",
                    compress_calls=0,
                    raw_response=presented,
                    presented_output=presented,
                    input_tokens_cl100k=raw_tok,
                    rendered_input_tokens_cl100k=raw_tok,
                    output_tokens_cl100k=out_tok,
                    input_tokens_native=None,
                    runtime_prompt_tokens=None,
                    output_tokens_native=None,
                    latency_ms=lat_ms,
                    warm_latency_ms=lat_ms,
                    extra={"rtk_filter": flt, "rtk_bin_sha256": bin_sha},
                )
            )
        _write_jsonl_lf(PRED_ROOT / split / "compressors" / "rtk_pipe.jsonl", rows)
        counts[split] = len(rows)
        print(f"  [rtk_pipe/{split}] {len(rows)} records")
    return {"version": ver, "binary_sha256": bin_sha, "counts": counts}


def _run_headroom_phase(
    splits: dict[str, list[tuple[dict[str, object], dict[str, object]]]],
    run_cfg_sha: str,
) -> dict[str, Any]:
    if not HEADROOM_PY.exists():
        raise FileNotFoundError(f"Missing Headroom venv python: {HEADROOM_PY}")

    worker_code = r'''
import importlib.metadata, json, sys, time
import headroom

in_items = json.loads(sys.stdin.read())
ver = importlib.metadata.version("headroom-ai")
out = []
for item in in_items:
    msgs = [
        {"role": "user", "content": f"Command: {item['cmd']} (exit_code={item['exit_code']})"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "shell", "arguments": json.dumps({"cmd": item["cmd"]})},
            }],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": item["raw_output"]},
    ]
    t0 = time.perf_counter()
    res = headroom.compress(msgs, model="gpt-4o")
    lat_ms = (time.perf_counter() - t0) * 1000.0
    content = str(res.messages[-1]["content"])
    out.append({
        "split": item["split"],
        "id": item["id"],
        "presented": content,
        "latency_ms": lat_ms,
        "tokens_before": int(res.tokens_before),
        "tokens_after": int(res.tokens_after),
        "tokens_saved": int(res.tokens_saved),
        "transforms_applied": list(res.transforms_applied),
    })
sys.stdout.write(json.dumps({"version": ver, "results": out}, ensure_ascii=False))
'''
    payload = [
        {"split": split, "id": str(inp["id"]), "cmd": str(inp["cmd"]), "exit_code": int(inp["exit_code"]), "raw_output": str(inp["raw_output"])}
        for split, pairs in splits.items()
        for inp, _gld in pairs
    ]
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [str(HEADROOM_PY), "-B", "-c", worker_code],
        input=json.dumps(payload, ensure_ascii=False),
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Headroom worker failed:\n{proc.stderr[-1500:]}")
    # Pure-Python backend warning may appear on stdout before JSON; grab last JSON line/object.
    raw_out = proc.stdout
    jstart = raw_out.find('{"version":')
    if jstart < 0:
        raise RuntimeError(f"Could not parse Headroom JSON output: {raw_out[:400]}")
    data = json.loads(raw_out[jstart:])
    ver = str(data["version"])

    by_split: dict[str, list[dict[str, Any]]] = {s: [] for s in splits}
    raw_lookup = {(s, str(inp["id"])): str(inp["raw_output"]) for s, pairs in splits.items() for inp, _g in pairs}
    for r in data["results"]:
        split = str(r["split"])
        sid = str(r["id"])
        raw = raw_lookup[(split, sid)]
        presented = str(r["presented"])
        raw_tok, _ = count_tokens(raw)
        out_tok, _ = count_tokens(presented)
        lat_ms = float(r["latency_ms"])
        by_split[split].append(
            make_compressor_record(
                run_id=RUN_ID,
                run_config_sha256=run_cfg_sha,
                record_status="ok",
                sample_id=sid,
                split=split,
                method="headroom",
                track="A",
                question_id=None,
                model_revision=f"headroom-ai=={ver} (model=gpt-4o, pure-python)",
                quantization="none",
                runtime="python-sdk",
                role_token_escape_policy="none_passthrough",
                input_has_control_tokens=has_control_tokens(raw),
                output_has_control_tokens=has_control_tokens(presented),
                rendered_prompt_sha256=None,
                route_mode="headroom_compress",
                compress_calls=0,
                raw_response=presented,
                presented_output=presented,
                input_tokens_cl100k=raw_tok,
                rendered_input_tokens_cl100k=raw_tok,
                output_tokens_cl100k=out_tok,
                input_tokens_native=None,
                runtime_prompt_tokens=None,
                output_tokens_native=None,
                latency_ms=lat_ms,
                warm_latency_ms=lat_ms,
                extra={
                    "headroom_tokens_before": r["tokens_before"],
                    "headroom_tokens_after": r["tokens_after"],
                    "headroom_tokens_saved": r["tokens_saved"],
                    "transforms_applied": r["transforms_applied"],
                },
            )
        )
    counts: dict[str, int] = {}
    for split, rows in by_split.items():
        _write_jsonl_lf(PRED_ROOT / split / "compressors" / "headroom.jsonl", rows)
        counts[split] = len(rows)
        print(f"  [headroom/{split}] {len(rows)} records")
    return {"version": ver, "counts": counts}


def _run_llmlingua2_phase(
    splits: dict[str, list[tuple[dict[str, object], dict[str, object]]]],
    run_cfg_sha: str,
) -> dict[str, Any]:
    if not LLMLINGUA_PY.exists():
        raise FileNotFoundError(f"Missing LLMLingua venv python: {LLMLINGUA_PY}")

    worker_code = r'''
import importlib.metadata, json, sys, time
import torch
from llmlingua import PromptCompressor

in_data = json.loads(sys.stdin.read())
items = in_data["items"]
model_name = in_data["model_name"]
ver = importlib.metadata.version("llmlingua")
# Use CPU float32 for deterministic, hang-free execution with torch 2.11 / transformers 5.27 on Windows
# (xlm-roberta-large-meetingbank runs <1s/sample on CPU, completing all 40 inputs in ~40-60s).
device = "cpu"

t_load0 = time.perf_counter()
comp = PromptCompressor(model_name=model_name, use_llmlingua2=True, device_map=device)
load_ms = (time.perf_counter() - t_load0) * 1000.0

out = []
for item in items:
    t0 = time.perf_counter()
    res = comp.compress_prompt(
        item["raw_output"],
        rate=0.5,
        force_tokens=["\n", "."],
        drop_consecutive=True,
    )
    lat_ms = (time.perf_counter() - t0) * 1000.0
    out.append({
        "split": item["split"],
        "id": item["id"],
        "presented": str(res["compressed_prompt"]),
        "latency_ms": lat_ms,
        "origin_tokens": int(res.get("origin_tokens") or 0),
        "compressed_tokens": int(res.get("compressed_tokens") or 0),
    })

sys.stdout.write("___JSON_START___" + json.dumps({
    "version": ver,
    "device": device,
    "load_ms": round(load_ms, 2),
    "results": out,
}, ensure_ascii=False))
'''
    payload = {
        "model_name": LLMLINGUA_MODEL,
        "items": [
            {"split": split, "id": str(inp["id"]), "raw_output": str(inp["raw_output"])}
            for split, pairs in splits.items()
            for inp, _gld in pairs
        ],
    }
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", delete=False) as tf:
        json.dump(payload, tf, ensure_ascii=False)
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [str(LLMLINGUA_PY), "-B", "-c", worker_code],
            stdin=tmp_path.open("r", encoding="utf-8"),
            text=True,
            encoding="utf-8",
            capture_output=True,
            env=env,
            check=False,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"LLMLingua-2 worker failed:\n{proc.stderr[-1500:]}")
    marker = "___JSON_START___"
    if marker not in proc.stdout:
        raise RuntimeError(f"Could not locate LLMLingua JSON marker: {proc.stdout[:400]}")
    data = json.loads(proc.stdout.split(marker, 1)[1])
    ver = str(data["version"])
    device = str(data["device"])
    load_ms = float(data["load_ms"])

    by_split: dict[str, list[dict[str, Any]]] = {s: [] for s in splits}
    raw_lookup = {(s, str(inp["id"])): str(inp["raw_output"]) for s, pairs in splits.items() for inp, _g in pairs}
    for idx, r in enumerate(data["results"]):
        split = str(r["split"])
        sid = str(r["id"])
        raw = raw_lookup[(split, sid)]
        presented = str(r["presented"])
        raw_tok, _ = count_tokens(raw)
        out_tok, _ = count_tokens(presented)
        lat_ms = float(r["latency_ms"])
        by_split[split].append(
            make_compressor_record(
                run_id=RUN_ID,
                run_config_sha256=run_cfg_sha,
                record_status="ok",
                sample_id=sid,
                split=split,
                method="llmlingua2",
                track="A",
                question_id=None,
                model_revision=f"{LLMLINGUA_MODEL} (llmlingua=={ver})",
                quantization="fp32/default",
                runtime=f"hf-transformers-{device}",
                role_token_escape_policy="none_passthrough",
                input_has_control_tokens=has_control_tokens(raw),
                output_has_control_tokens=has_control_tokens(presented),
                rendered_prompt_sha256=None,
                route_mode="llmlingua2_rate_0.5",
                compress_calls=1,
                raw_response=presented,
                presented_output=presented,
                input_tokens_cl100k=raw_tok,
                rendered_input_tokens_cl100k=raw_tok,
                output_tokens_cl100k=out_tok,
                input_tokens_native=r["origin_tokens"],
                runtime_prompt_tokens=r["origin_tokens"],
                output_tokens_native=r["compressed_tokens"],
                latency_ms=lat_ms + (load_ms if idx == 0 else 0.0),
                load_ms=load_ms if idx == 0 else 0.0,
                warm_latency_ms=lat_ms,
                extra={"rate": 0.5, "force_tokens": ["\n", "."], "drop_consecutive": True, "device": device},
            )
        )
    counts: dict[str, int] = {}
    for split, rows in by_split.items():
        _write_jsonl_lf(PRED_ROOT / split / "compressors" / "llmlingua2.jsonl", rows)
        counts[split] = len(rows)
        print(f"  [llmlingua2/{split}] {len(rows)} records (device={device}, load={load_ms:.0f}ms)")
    return {"version": ver, "model": LLMLINGUA_MODEL, "device": device, "load_ms": load_ms, "counts": counts}


def _run_reader_primary(
    splits: dict[str, list[tuple[dict[str, object], dict[str, object]]]],
    run_cfg_sha: str,
) -> None:
    day4 = json.loads((ROOT / "eval/fresh30_manifest.json").read_text(encoding="utf-8"))
    actual = verify_ollama_digests(day4, base_url=DEFAULT_OLLAMA_BASE)
    print(f"Verified Ollama digests: {actual}")

    ensure_ollama_vram_clear(base_url=DEFAULT_OLLAMA_BASE)
    try:
        for method in METHODS:
            for split, pairs in splits.items():
                comp_rows = {str(r["sample_id"]): r for r in _load_jsonl(PRED_ROOT / split / "compressors" / f"{method}.jsonl")}
                out_path = PRED_ROOT / split / "readers" / "qwen25-coder-14b" / f"{method}.jsonl"
                rows: list[dict[str, Any]] = []
                for inp, gld in pairs:
                    sid = str(inp["id"])
                    crec = comp_rows[sid]
                    pres = str(crec["presented_output"])
                    pres_sha = sha256_text(pres)
                    sample = dict(inp)
                    sample["split"] = split
                    for qspec in gld["questions"]:  # type: ignore[union-attr]
                        rec = run_reader_ollama(
                            sample,
                            pres,
                            dict(qspec),
                            reader_model=PRIMARY_READER_MODEL,
                            method_name=method,
                            track="A",
                            keep_alive="5m",
                            base_url=DEFAULT_OLLAMA_BASE,
                            run_id=RUN_ID,
                            run_config_sha256=run_cfg_sha,
                            upstream_presented_sha256=pres_sha,
                        )
                        rows.append(rec)
                _write_jsonl_lf(out_path, rows)
                print(f"  [reader/{method}/{split}] {len(rows)} records")
    finally:
        ensure_ollama_vram_clear(base_url=DEFAULT_OLLAMA_BASE)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("compressors", "reader_primary"), required=True)
    args = parser.parse_args()

    cfg = {
        "run_id": RUN_ID,
        "methods": list(METHODS),
        "r1_1_inputs_sha256": PINNED_R1_1_INPUTS_SHA256,
        "gold_manifest_sha256": PINNED_GOLD_MANIFEST_SHA256,
        "primary_reader_model": PRIMARY_READER_MODEL,
        "llmlingua2": {"model": LLMLINGUA_MODEL, "rate": 0.5, "force_tokens": ["\n", "."], "drop_consecutive": True},
        "headroom": {"model": "gpt-4o", "mode": "default_compress_with_tool_calls_pairing"},
        "rtk": {"invocation": "rtk.exe pipe -f <cmd_mapped_filter_or_log>"},
    }
    run_cfg_sha = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()
    splits = _load_all_splits()
    PRED_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = PRED_ROOT / "run_manifest.json"
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {
        "run_id": RUN_ID,
        "run_config_sha256": run_cfg_sha,
        "config": cfg,
        "tools": {},
    }

    if args.phase == "compressors":
        print("Running RTK pipe compressor...")
        manifest["tools"]["rtk_pipe"] = _run_rtk_phase(splits, run_cfg_sha)
        print("Running Headroom compressor...")
        manifest["tools"]["headroom"] = _run_headroom_phase(splits, run_cfg_sha)
        print("Running LLMLingua-2 compressor (CPU float32)...")
        manifest["tools"]["llmlingua2"] = _run_llmlingua2_phase(splits, run_cfg_sha)
        manifest["compressors_completed_utc"] = datetime.now(timezone.utc).isoformat()
        with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    else:
        _run_reader_primary(splits, run_cfg_sha)
        manifest["reader_primary_completed_utc"] = datetime.now(timezone.utc).isoformat()
        with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
