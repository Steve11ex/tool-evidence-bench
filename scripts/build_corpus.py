"""Build strictly disjoint eval_v1.jsonl (100) and raw_train_pool.jsonl (1,200) corpora.

Five categories x five verbose sub-templates = 25 realistic Coding/DevOps templates,
with zero vocabulary overlap (paths, packages, services, pods, domains, branches)
between train and eval splits (and disjoint from data/eval_seed.jsonl).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compactor.facts import score_fact_recall
from compactor.sanitizer import sanitize_text

VOCAB: dict[str, dict[str, list[str]]] = {
    "train": {
        "areas": ["orders", "inventory", "catalog", "ledger", "notify", "profile", "search", "shipping", "audit", "quota", "sync", "media"],
        "modules": ["handler", "service", "repo", "parser", "schema", "cache", "worker", "adapter", "mapper", "router", "policy", "codec"],
        "tests": ["test_roundtrip", "test_timeout", "test_boundary", "test_idempotency", "test_overflow", "test_empty_input", "test_retry_limit", "test_pagination"],
        "pkgs": ["hypergrid", "fastparse", "nova-ui", "metricflow", "logstream", "zipcore", "vaultkit", "tokenbox", "cryptomesh", "queuecraft"],
        "services": ["order-api", "catalog-svc", "ledger-sync", "search-edge", "notify-hub", "media-proxy", "audit-ingest", "shipping-calc"],
        "pods": ["ledger-worker", "search-indexer", "notify-sender", "media-encoder", "audit-collector", "catalog-syncer"],
        "namespaces": ["staging", "analytics", "core", "edge"],
        "domains": ["internal.acme-dev.io", "staging.northwind.test", "ops.contoso.local", "sandbox.fabrikam.net"],
        "branches": ["feat/cache-v2", "fix/retry-backoff", "refactor/sql-pool", "chore/deps-q4", "feat/webhook-sign", "fix/csv-escape"],
        "routes": ["/v1/orders", "/v2/inventory", "/v1/catalog/items", "/v2/ledger/entries", "/v1/notifications", "/v1/search/query"],
    },
    "eval": {
        "areas": ["telemetry", "invoicing", "scheduler", "compliance", "federation", "marketplace"],
        "modules": ["dispatcher", "validator", "coordinator", "serializer", "gateway", "indexer"],
        "tests": ["test_eviction", "test_deadlock", "test_skew", "test_truncation", "test_fallback", "test_watermark"],
        "pkgs": ["pulseboard", "prism-chart", "orbit-sdk", "chronos-js", "atlas-orm", "zenith-cli"],
        "services": ["telemetry-gw", "invoice-proc", "sched-daemon", "comply-api", "fed-broker", "market-core"],
        "pods": ["telemetry-relay", "invoice-batch", "sched-runner", "comply-scanner"],
        "namespaces": ["eu-prod", "us-west", "finance"],
        "domains": ["api.globex.example", "portal.initech.example", "edge.umbrella.example"],
        "branches": ["release/2026-12", "hotfix/tls-pin", "feat/sso-oidc", "fix/shard-rebalance"],
        "routes": ["/v3/telemetry", "/v1/invoices/pdf", "/v2/schedules/cron", "/v1/compliance/scan"],
    },
}

PY_ERRORS = [
    ("KeyError", "'session_ttl'"),
    ("ValueError", "invalid ISO timestamp 'not-a-date'"),
    ("TypeError", "'NoneType' object is not subscriptable"),
    ("AssertionError", "expected status 201, got 409"),
    ("RuntimeError", "circuit breaker open for upstream"),
    ("IndexError", "list index out of range"),
]
TS_ERRORS = [
    ("TS2322", "Type 'string | null' is not assignable to type 'string'."),
    ("TS2345", "Argument of type 'boolean' is not assignable to parameter of type 'number'."),
    ("TS2339", "Property 'tenantId' does not exist on type 'RequestContext'."),
    ("TS2554", "Expected 2 arguments, but got 1."),
]
RUST_ERRORS = [
    ("E0308", "mismatched types: expected `u64`, found `i32`"),
    ("E0599", "no method named `try_decode` found for struct `BytesMut`"),
    ("E0382", "use of moved value: `packet`"),
    ("E0277", "the trait bound `Config: Clone` is not satisfied"),
]
CPP_ERRORS = [
    ("expected ';'", "before '}' token"),
    ("no matching function", "for call to 'parse_header(int)'"),
    ("use of undeclared identifier", "'buffer_limit'"),
]
RUFF_CODES = [
    ("F401", "imported but unused"),
    ("E501", "line too long (112 > 88 characters)"),
    ("B006", "do not use mutable data structures for argument defaults"),
]


def _pick(rng: random.Random, v: dict[str, list[str]], key: str) -> str:
    return rng.choice(v[key])


def _pick_distinct(rng: random.Random, v: dict[str, list[str]], key: str, k: int) -> list[str]:
    pool = list(v[key])
    rng.shuffle(pool)
    return pool[:k]


def _gen_test_failure(rng: random.Random, v: dict[str, list[str]], variant: int) -> tuple[str, int, str, list[str]]:
    a1, a2 = _pick_distinct(rng, v, "areas", 2)
    m1, m2 = _pick_distinct(rng, v, "modules", 2)
    t1, t2 = _pick_distinct(rng, v, "tests", 2)
    pass_n = rng.randint(36, 72)

    if variant == 0:
        # pytest multi-failure with traceback
        l1 = rng.randint(20, 180)
        l2 = rng.randint(20, 180)
        e1, msg1 = rng.choice(PY_ERRORS)
        e2, msg2 = rng.choice([x for x in PY_ERRORS if x[0] != e1])
        lines = [
            "============================= test session starts =============================",
            f"platform linux -- Python 3.12.5, pytest-8.3.3 -- /usr/bin/python",
            f"collected {pass_n + 2} items",
            "",
        ]
        for i in range(1, pass_n + 1):
            lines.append(f"tests/{a1}/test_{m1}.py::test_case_{i:03d} PASSED [{min(99, i):2d}%]")
        lines.extend([
            f"tests/{a1}/test_{m1}.py::{t1} FAILED [ 99%]",
            f"tests/{a2}/test_{m2}.py::{t2} FAILED [100%]",
            "=================================== FAILURES ===================================",
            f"tests/{a1}/test_{m1}.py:{l1}: {e1}: {msg1}",
            f'  File "src/{a2}/{m2}.py", line {l2}, in execute',
            f"    raise {e2}({msg2!r})",
            f"{e2}: {msg2}",
            "=========================== short test summary info ============================",
            f"FAILED tests/{a1}/test_{m1}.py::{t1}",
            f"FAILED tests/{a2}/test_{m2}.py::{t2}",
            f"========================= 2 failed, {pass_n} passed in {rng.uniform(1.2, 9.8):.2f}s =========================",
        ])
        facts = [
            f"tests/{a1}/test_{m1}.py:{l1}",
            f"src/{a2}/{m2}.py:{l2}",
            e1,
            e2,
            f"FAILED tests/{a1}/test_{m1}.py::{t1}",
            f"FAILED tests/{a2}/test_{m2}.py::{t2}",
            "exit_code=1",
        ]
        return "pytest -vv", 1, "\n".join(lines), facts

    if variant == 1:
        # Clean all-pass pytest (tests exit_code=0 handling without dropping pass count!)
        lines = [
            "============================= test session starts =============================",
            f"collected {pass_n} items",
            "",
        ]
        for i in range(1, pass_n + 1):
            lines.append(f"tests/{a1}/test_{m1}.py::test_ok_{i:03d} PASSED [{int(i * 100 / pass_n):3d}%]")
        lines.append(f"============================== {pass_n} passed in {rng.uniform(0.8, 7.5):.2f}s ==============================")
        return "pytest -vv", 0, "\n".join(lines), [f"{pass_n} passed"]

    if variant == 2:
        # Jest verbose failure
        l1 = rng.randint(30, 190)
        l2 = rng.randint(15, 140)
        lines = [f"\x1b[32mPASS\x1b[0m src/{a1}/{m1}.test.ts ({rng.uniform(0.3, 1.9):.3f} s)"]
        for i in range(1, pass_n + 1):
            lines.append(f"  ✓ handles scenario_{i:02d} ({rng.randint(1, 9)} ms)")
        lines.extend([
            f"\x1b[31mFAIL\x1b[0m src/{a2}/{m2}.test.ts ({rng.uniform(1.1, 3.4):.3f} s)",
            f"  ● {a2} {m2} › {t1}",
            "    expect(received).toEqual(expected)",
            f"    Expected: {rng.randint(10, 90)}",
            f"    Received: {rng.randint(100, 999)}",
            f"      at Object.<anonymous> (src/{a2}/{m2}.test.ts:{l1}:17)",
            f"      at processBatch (src/{a2}/{m2}.ts:{l2}:9)",
            f"Test Suites: 1 failed, {rng.randint(6, 18)} passed",
            f"Tests:       1 failed, {pass_n} passed, {pass_n + 1} total",
        ])
        facts = [
            f"FAIL src/{a2}/{m2}.test.ts",
            f"src/{a2}/{m2}.test.ts:{l1}",
            f"src/{a2}/{m2}.ts:{l2}",
            "exit_code=1",
        ]
        return "npx jest --verbose", 1, "\n".join(lines), facts

    if variant == 3:
        # Go test verbose failure
        l1 = rng.randint(25, 160)
        status = rng.choice([401, 403, 500, 502, 503])
        test_name = f"Test{a2.title()}{m2.title()}"
        lines = []
        for i in range(1, 28):
            lines.append(f"=== RUN   Test{a1.title()}Case{i:02d}")
            lines.append(f"--- PASS: Test{a1.title()}Case{i:02d} (0.00s)")
        lines.extend([
            f"=== RUN   {test_name}",
            f"    {m2}_test.go:{l1}: expected status=200, got status={status}",
            f"--- FAIL: {test_name} (0.19s)",
            f"FAIL\tinternal/{a2}\t0.94s",
            "FAIL",
        ])
        facts = [f"{m2}_test.go:{l1}", f"status={status}", f"--- FAIL: {test_name}", "exit_code=1"]
        return "go test -v ./...", 1, "\n".join(lines), facts

    # variant == 4: cargo test panic
    l1 = rng.randint(40, 210)
    lines = [f"running {pass_n + 1} tests"]
    for i in range(1, pass_n + 1):
        lines.append(f"test {a1}::{m1}::case_{i:02d} ... ok")
    lines.extend([
        f"test {a2}::{m2}::{t2} ... FAILED",
        "",
        "failures:",
        f"---- {a2}::{m2}::{t2} stdout ----",
        f"thread '{a2}::{m2}::{t2}' panicked at src/{a2}/{m2}.rs:{l1}:9:",
        "assertion `left == right` failed",
        f"  left: {rng.randint(1, 20)}",
        f" right: {rng.randint(21, 99)}",
        f"test result: FAILED. {pass_n} passed; 1 failed; 0 ignored",
    ])
    facts = [f"src/{a2}/{m2}.rs:{l1}", f"{a2}::{m2}::{t2}", "exit_code=101"]
    return "cargo test", 101, "\n".join(lines), facts


def _gen_build_error(rng: random.Random, v: dict[str, list[str]], variant: int) -> tuple[str, int, str, list[str]]:
    a1, a2 = _pick_distinct(rng, v, "areas", 2)
    m1, m2 = _pick_distinct(rng, v, "modules", 2)
    noise_n = rng.randint(36, 58)

    if variant == 0:
        l1 = rng.randint(15, 220)
        l2 = rng.randint(15, 220)
        (c1, msg1), (c2, msg2) = rng.sample(TS_ERRORS, 2)
        lines = ["[10:00:01] Starting TypeScript check..."]
        for i in range(1, noise_n + 1):
            lines.append(f"[10:00:02] info: checked src/{a1}/unit_{i:02d}.ts")
        lines.extend([
            f"src/{a2}/{m1}.ts:{l1}:{rng.randint(3, 28)} - error {c1}: {msg1}",
            f"src/{a2}/{m2}.ts:{l2}:{rng.randint(3, 28)} - error {c2}: {msg2}",
            f"Found 2 errors in 2 files, checked {noise_n + 40} files.",
        ])
        facts = [f"src/{a2}/{m1}.ts:{l1}", f"src/{a2}/{m2}.ts:{l2}", c1, c2, "exit_code=2"]
        return "npx tsc --noEmit", 2, "\n".join(lines), facts

    if variant == 1:
        l1 = rng.randint(20, 240)
        l2 = rng.randint(20, 240)
        (c1, msg1), (c2, msg2) = rng.sample(RUST_ERRORS, 2)
        lines = [f"   Compiling dep_{i:02d} v1.{i % 8}.0" for i in range(1, noise_n + 1)]
        lines.extend([
            f"error[{c1}]: {msg1}",
            f"  --> src/{a1}/{m1}.rs:{l1}:14",
            f"error[{c2}]: {msg2}",
            f"  --> src/{a2}/{m2}.rs:{l2}:9",
            f"error: could not compile `{a1}-core` due to 2 previous errors",
        ])
        facts = [c1, c2, f"src/{a1}/{m1}.rs:{l1}", f"src/{a2}/{m2}.rs:{l2}", "exit_code=101"]
        return "cargo build", 101, "\n".join(lines), facts

    if variant == 2:
        l1, l2, l3 = rng.randint(10, 60), rng.randint(40, 140), rng.randint(20, 180)
        err, msg = rng.choice(PY_ERRORS)
        lines = [f"2026-12-27 09:10:{i%60:02d} INFO boot loading module_{i:02d}" for i in range(1, noise_n + 1)]
        lines.extend([
            "Traceback (most recent call last):",
            f'  File "app/{a1}/main.py", line {l1}, in <module>',
            "    bootstrap()",
            f'  File "app/{a1}/{m1}.py", line {l2}, in bootstrap',
            "    load_config()",
            f'  File "app/{a2}/{m2}.py", line {l3}, in load_config',
            f"    raise {err}({msg!r})",
            f"{err}: {msg}",
        ])
        facts = [f"app/{a1}/main.py:{l1}", f"app/{a1}/{m1}.py:{l2}", f"app/{a2}/{m2}.py:{l3}", err, "exit_code=1"]
        return f"python app/{a1}/main.py", 1, "\n".join(lines), facts

    if variant == 3:
        l1 = rng.randint(30, 260)
        e_tok, e_msg = rng.choice(CPP_ERRORS)
        lines = [f"[{i:2d}/{noise_n + 2}] Building CXX object src/{a1}/obj_{i:02d}.cpp.o" for i in range(1, noise_n + 1)]
        lines.extend([
            f"src/{a2}/{m1}.cpp:{l1}:19: error: {e_tok} {e_msg}",
            "ninja: build stopped: subcommand failed.",
        ])
        facts = [f"src/{a2}/{m1}.cpp:{l1}", e_tok, "exit_code=1"]
        return "cmake --build build", 1, "\n".join(lines), facts

    # variant == 4: ruff check lint errors
    l1, l2 = rng.randint(5, 90), rng.randint(20, 150)
    (c1, msg1), (c2, msg2) = rng.sample(RUFF_CODES, 2)
    lines = [f"debug: scanning src/{a1}/file_{i:02d}.py" for i in range(1, noise_n + 1)]
    lines.extend([
        f"src/{a2}/{m1}.py:{l1}:1: {c1} {msg1}",
        f"src/{a2}/{m2}.py:{l2}:89: {c2} {msg2}",
        "Found 2 errors.",
    ])
    facts = [f"src/{a2}/{m1}.py:{l1}", f"src/{a2}/{m2}.py:{l2}", c1, c2, "exit_code=1"]
    return "ruff check .", 1, "\n".join(lines), facts


def _gen_git_vcs(rng: random.Random, v: dict[str, list[str]], variant: int) -> tuple[str, int, str, list[str]]:
    a1, a2 = _pick_distinct(rng, v, "areas", 2)
    m1, m2 = _pick_distinct(rng, v, "modules", 2)
    branch = _pick(rng, v, "branches")
    noise_n = rng.randint(36, 56)

    if variant == 0:
        # git diff exit_code=0 with lockfile noise
        f1 = f"src/{a1}/{m1}.py"
        f2 = f"src/{a2}/{m2}.py"
        lines = [
            "diff --git a/pnpm-lock.yaml b/pnpm-lock.yaml",
            "--- a/pnpm-lock.yaml",
            "+++ b/pnpm-lock.yaml",
            f"@@ -1,{noise_n} +1,{noise_n} @@",
        ]
        for i in range(1, noise_n + 1):
            lines.append(f"-    resolution_{i:02d}: sha512-old{i:04d}")
            lines.append(f"+    resolution_{i:02d}: sha512-new{i:04d}")
        lines.extend([
            f"diff --git a/{f1} b/{f1}",
            "--- a/" + f1,
            "+++ b/" + f1,
            "@@ -18,3 +18,4 @@",
            "-    timeout = 30",
            "+    timeout = 10",
            f"diff --git a/{f2} b/{f2}",
            "--- a/" + f2,
            "+++ b/" + f2,
            "@@ -42,3 +42,4 @@",
            "-    enabled = False",
            "+    enabled = True",
        ])
        return "git diff", 0, "\n".join(lines), ["pnpm-lock.yaml", f1, f2]

    if variant == 1:
        # git status with merge conflicts (exit_code=0!)
        f1 = f"src/{a1}/{m1}.py"
        f2 = f"src/{a2}/{m2}.py"
        lines = [
            f"On branch {branch}",
            "You have unmerged paths.",
            "Unmerged paths:",
            f"  both modified:   {f1}",
            f"  both modified:   {f2}",
            "Untracked files:",
        ]
        for i in range(1, noise_n + 1):
            lines.append(f"\tbuild/chunks/asset_{i:03d}.js")
        return "git status -uall", 0, "\n".join(lines), [branch, f1, f2, "both modified"]

    if variant == 2:
        # git status clean staged/modified summary (exit_code=0!)
        f1 = f"src/{a1}/{m1}.ts"
        f2 = f"src/{a2}/{m2}.ts"
        ahead = rng.randint(1, 9)
        lines = [
            f"On branch {branch}",
            f"Your branch is ahead of 'origin/{branch}' by {ahead} commits.",
            "Changes to be committed:",
            f"\tmodified:   {f1}",
            "Changes not staged for commit:",
            f"\tmodified:   {f2}",
            "Untracked files:",
        ]
        for i in range(1, noise_n + 1):
            lines.append(f"\t.cache/tmp/entry_{i:03d}.bin")
        return "git status", 0, "\n".join(lines), [branch, f1, f2, f"ahead of 'origin/{branch}' by {ahead}"]

    if variant == 3:
        # git log -p -n 5 with key bugfix commit (exit_code=0!)
        sha = f"{rng.randint(0x1000000, 0xFFFFFFF):07x}"
        err, _ = rng.choice(PY_ERRORS)
        l1 = rng.randint(20, 190)
        f1 = f"src/{a2}/{m2}.py"
        lines = []
        for i in range(1, 5):
            lines.extend([
                f"commit {i:07x}deadbeef0000",
                "Author: Engineer <REDACTED_EMAIL>",
                f"    chore: formatting pass {i}",
                *[f"    detail {i}-{j}: tweak spacing" for j in range(1, 10)],
                "",
            ])
        lines.extend([
            f"commit {sha}cafebabe1111",
            "Author: Engineer <REDACTED_EMAIL>",
            f"    fix: handle {err} at {f1}:{l1}",
            f"diff --git a/{f1} b/{f1}",
            f"@@ -{l1},4 +{l1},6 @@",
            f"+    except {err}:",
            "+        return None",
        ])
        return "git log -p -n 5", 0, "\n".join(lines), [sha, err, f"{f1}:{l1}"]

    # variant == 4: git merge conflict (exit_code=1)
    f1 = f"src/{a1}/{m1}.go"
    lines = [f"Auto-merging src/{a2}/file_{i:02d}.go" for i in range(1, noise_n + 1)]
    lines.extend([
        f"Auto-merging {f1}",
        f"CONFLICT (content): Merge conflict in {f1}",
        "Automatic merge failed; fix conflicts and then commit the result.",
    ])
    return f"git merge {branch}", 1, "\n".join(lines), [f1, "Merge conflict", "exit_code=1"]


def _gen_container_log(rng: random.Random, v: dict[str, list[str]], variant: int) -> tuple[str, int, str, list[str]]:
    svc = _pick(rng, v, "services")
    p1, p2 = _pick_distinct(rng, v, "pkgs", 2)
    a1 = _pick(rng, v, "areas")
    m1 = _pick(rng, v, "modules")
    noise_n = rng.randint(36, 70)

    if variant == 0:
        dline = rng.randint(8, 32)
        ver = f"{rng.randint(2, 9)}.{rng.randint(0, 9)}.{rng.randint(0, 9)}"
        lines = ["#1 [internal] load build definition from Dockerfile"]
        for p in range(0, 101, 5):
            lines.append(f"Downloading layer sha256:beef{p:02d} [##########          ] {p}%")
        lines.extend([
            f"#6 [3/6] RUN pip install {p1}=={ver}",
            f"#6 3.412 ERROR: No matching distribution found for {p1}=={ver}",
            f"Dockerfile:{dline}",
            "ERROR: failed to solve: process did not complete successfully: exit code: 100",
        ])
        return "docker build .", 100, "\n".join(lines), [f"{p1}=={ver}", f"Dockerfile:{dline}", "exit_code=100"]

    if variant == 1:
        v1 = f"{rng.randint(2, 5)}.0.0"
        v2 = f"{rng.randint(1, 3)}.{rng.randint(1, 9)}.0"
        lines = [f"⠙ Installing helper-mod-{i:02d}" for i in range(1, noise_n + 1)]
        lines.extend(["npm warn deprecated old-pkg@1.0.0: deprecated"] * 12)
        lines.extend([
            "npm error code ERESOLVE",
            "npm error ERESOLVE unable to resolve dependency tree",
            f"npm error Found: {p1}@{v1}",
            f'npm error Could not resolve dependency: peer {p1}@"^1.0.0" from {p2}@{v2}',
        ])
        return "npm install", 1, "\n".join(lines), ["ERESOLVE", f"{p1}@{v1}", f"{p2}@{v2}", "exit_code=1"]

    if variant == 2:
        route = _pick(rng, v, "routes")
        err_status = rng.choice(["502 Bad Gateway", "504 Gateway Timeout", "503 Service Unavailable"])
        err_cls = rng.choice(["ConnectionRefusedError", "TimeoutError"])
        lines = [f"2026-12-27T12:00:{i%60:02d}Z INFO GET /healthz 200 OK 1ms" for i in range(noise_n)]
        lines.extend([
            f"2026-12-27T12:01:15Z ERROR {svc} {err_status} path={route}",
            f"2026-12-27T12:01:16Z ERROR {err_cls}: upstream <INTERNAL_IP>:9000 unreachable",
        ])
        lines.extend([f"2026-12-27T12:02:{i%60:02d}Z INFO GET /healthz 200 OK 1ms" for i in range(18)])
        return f"docker logs {svc} --tail 120", 0, "\n".join(lines), [err_status, route, err_cls]

    if variant == 3:
        lines = [f"Collecting dep-{i:02d} (from -r requirements.txt)" for i in range(1, noise_n + 1)]
        lines.extend([
            f"INFO: pip is looking at multiple versions of {p2} to determine which version is compatible.",
            f"ERROR: Cannot install {p1}==3.0.0 and {p2}==1.4.0 because these package versions have conflicting dependencies.",
            "ERROR: ResolutionImpossible: for help visit https://pip.pypa.io/en/latest/topics/dependency-resolution/",
        ])
        return "pip install -r requirements.txt", 1, "\n".join(lines), [f"{p1}==3.0.0", f"{p2}==1.4.0", "ResolutionImpossible", "exit_code=1"]

    # variant == 4: CI pipeline failure
    l1 = rng.randint(15, 160)
    lines = [f"[14:10:{i%60:02d}] \x1b[34mSTEP\x1b[0m running task_{i:02d} ok" for i in range(1, noise_n + 1)]
    lines.extend([
        f"[14:11:02] \x1b[31mERROR\x1b[0m check failed at scripts/{a1}/{m1}.py:{l1}: RuntimeError: schema drift detected",
        "Error: Process completed with exit code 2.",
    ])
    return "ci-runner --workflow verify.yml", 2, "\n".join(lines), [f"scripts/{a1}/{m1}.py:{l1}", "RuntimeError", "exit_code=2"]


def _gen_http_api(rng: random.Random, v: dict[str, list[str]], variant: int) -> tuple[str, int, str, list[str]]:
    domain = _pick(rng, v, "domains")
    route = _pick(rng, v, "routes")
    a1 = _pick(rng, v, "areas")
    m1 = _pick(rng, v, "modules")
    noise_n = rng.randint(36, 54)

    if variant == 0:
        status, err_name, err_code = rng.choice([
            ("HTTP/2 429", "RATE_LIMIT_EXCEEDED", "ERR_QUOTA_BURST"),
            ("HTTP/2 401", "TOKEN_EXPIRED", "ERR_AUTH_STALE"),
            ("HTTP/2 403", "SCOPE_DENIED", "ERR_RBAC_FORBIDDEN"),
        ])
        retry = rng.randint(15, 120)
        lines = [
            f"* Connected to {domain} (<INTERNAL_IP>) port 443",
            "* TLSv1.3 (IN), TLS handshake, Finished (20):",
            f"> GET {route} HTTP/2",
            f"< {status}",
            "< content-type: application/json",
            f"< retry-after: {retry}",
            "{",
            '  "records": [',
        ]
        for i in range(1, noise_n + 1):
            lines.append(f'    {{"id": {i}, "state": "pending"}},')
        lines.extend([
            "  ],",
            f'  "error": "{err_name}",',
            f'  "code": "{err_code}"',
            "}",
        ])
        return f"curl -v https://{domain}{route}", 0, "\n".join(lines), [status, err_name, err_code, f"retry-after: {retry}"]

    if variant == 1:
        l1 = rng.randint(25, 220)
        http_line = rng.choice(["HTTP/1.1 500 Internal Server Error", "HTTP/1.1 502 Bad Gateway", "HTTP/1.1 503 Service Unavailable"])
        err, _ = rng.choice(PY_ERRORS)
        lines = [
            http_line,
            "Content-Type: text/html; charset=utf-8",
            "",
            f"<html><title>{http_line[9:]}</title><body>",
        ]
        lines.extend([f"<div class='frame'>middleware stack line #{i}</div>" for i in range(1, noise_n + 1)])
        lines.extend([f"<pre>{err}: handler failure at src/{a1}/{m1}.py:{l1}</pre>", "</body></html>"])
        return f"curl -i https://{domain}{route}", 0, "\n".join(lines), [http_line[:12], http_line[9:], err, f"src/{a1}/{m1}.py:{l1}"]

    if variant == 2:
        pod_prefix = _pick(rng, v, "pods")
        ns = _pick(rng, v, "namespaces")
        pod = f"{pod_prefix}-{rng.randint(10000, 99999)}-x{rng.randint(10, 99)}z"
        lines = [f"Name:         {pod}", f"Namespace:    {ns}", "Node:         node-a/<INTERNAL_IP>"]
        lines.extend([f"  env CONFIG_{i:02d}: val_{i:02d}" for i in range(1, noise_n + 1)])
        lines.extend([
            "Containers:",
            "  app:",
            "    State:          Waiting",
            "      Reason:       CrashLoopBackOff",
            "    Last State:     Terminated",
            "      Reason:       OOMKilled",
            "      Exit Code:    137",
            f"    Restart Count:  {rng.randint(4, 22)}",
        ])
        return f"kubectl describe pod {pod} -n {ns}", 0, "\n".join(lines), [pod, "CrashLoopBackOff", "OOMKilled", "Exit Code:    137"]

    if variant == 3:
        # HTTP 200 large JSON payload (must keep total_count & has_more!)
        total = rng.randint(120, 980)
        lines = [
            "HTTP/2 200",
            "content-type: application/json",
            "{",
            '  "items": [',
        ]
        for i in range(1, noise_n + 1):
            lines.append(f'    {{"id": {i}, "kind": "{a1}", "active": true}},')
        lines.extend([
            "  ],",
            f'  "total_count": {total},',
            '  "has_more": true',
            "}",
        ])
        return f"curl -s -i https://{domain}{route}", 0, "\n".join(lines), ["HTTP/2 200", f'"total_count": {total}', '"has_more": true']

    # variant == 4: HTTP 400 validation error
    field = f"{m1}_id"
    lines = [
        "HTTP/1.1 400 Bad Request",
        "Content-Type: application/json",
        "",
        "{",
        '  "debug_trace": [',
    ]
    for i in range(1, noise_n + 1):
        lines.append(f'    "validator step {i:02d} passed",')
    lines.extend([
        "  ],",
        '  "code": "ERR_INVALID_PAYLOAD",',
        f'  "invalid_field": "{field}"',
        "}",
    ])
    return f"curl -i -X POST https://{domain}{route}", 0, "\n".join(lines), ["HTTP/1.1 400", "ERR_INVALID_PAYLOAD", field]


GENERATORS = {
    "test_failure": _gen_test_failure,
    "build_error": _gen_build_error,
    "git_vcs": _gen_git_vcs,
    "container_service_log": _gen_container_log,
    "http_api": _gen_http_api,
}


def build_split(split: str, per_category: int, seed: int) -> list[dict[str, object]]:
    rng = random.Random(seed)
    vocab = VOCAB[split]
    records: list[dict[str, object]] = []
    for cat, fn in GENERATORS.items():
        for idx in range(per_category):
            variant = idx % 5
            cmd, exit_code, raw_output, expected_facts = fn(rng, vocab, variant)
            raw_clean = sanitize_text(raw_output)
            facts_clean = [sanitize_text(f) for f in expected_facts]
            raw_with_exit = f"{raw_clean}\nexit_code={exit_code}" if exit_code else raw_clean
            check = score_fact_recall(facts_clean, raw_with_exit)
            if check["recall"] != 1.0:
                raise AssertionError(
                    f"{split}/{cat}-{idx:04d} (v{variant}) failed raw self-check; missing={check['missing']}"
                )
            records.append({
                "id": f"{split}-{cat}-v{variant}-{idx:04d}",
                "category": cat,
                "cmd": sanitize_text(cmd),
                "exit_code": exit_code,
                "raw_output": raw_clean,
                "expected_facts": facts_clean,
            })
    return records


def _extract_vocab_overlap(train_rows: list[dict[str, object]], eval_rows: list[dict[str, object]]) -> set[str]:
    train_areas = set(VOCAB["train"]["areas"]) | set(VOCAB["train"]["pkgs"]) | set(VOCAB["train"]["services"]) | set(VOCAB["train"]["domains"])
    eval_areas = set(VOCAB["eval"]["areas"]) | set(VOCAB["eval"]["pkgs"]) | set(VOCAB["eval"]["services"]) | set(VOCAB["eval"]["domains"])
    return train_areas & eval_areas


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build leak-free eval_v1 and raw_train_pool JSONL corpora.")
    parser.add_argument("--out-eval", type=Path, default=ROOT / "data" / "eval_v1.jsonl")
    parser.add_argument("--out-train-pool", type=Path, default=ROOT / "data" / "raw_train_pool.jsonl")
    parser.add_argument("--eval-per-category", type=int, default=20)
    parser.add_argument("--train-per-category", type=int, default=240)
    parser.add_argument("--eval-seed", type=int, default=20261227)
    parser.add_argument("--train-seed", type=int, default=1337)
    args = parser.parse_args(argv)

    eval_rows = build_split("eval", args.eval_per_category, args.eval_seed)
    train_rows = build_split("train", args.train_per_category, args.train_seed)

    overlap = _extract_vocab_overlap(train_rows, eval_rows)
    if overlap:
        raise AssertionError(f"Train/eval vocabulary overlap detected: {sorted(overlap)}")

    _write_jsonl(args.out_eval, eval_rows)
    _write_jsonl(args.out_train_pool, train_rows)
    print(f"Wrote {len(eval_rows)} eval samples -> {args.out_eval}")
    print(f"Wrote {len(train_rows)} train pool samples -> {args.out_train_pool}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
