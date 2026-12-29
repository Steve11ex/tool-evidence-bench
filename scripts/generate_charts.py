"""Generate publication-grade SVG Pareto chart and GitHub Social Preview source SVG.

Reads exact frozen metrics directly from ``eval/reports/day9-r1/day10_summary.json``.
Pure standard-library Python with canonical LF output.

Usage:
  python -B scripts/generate_charts.py
  python -B scripts/generate_charts.py --social-svg path/to/social_preview.svg
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "eval" / "reports" / "day9-r1" / "day10_summary.json"
DEFAULT_PARETO_OUT = ROOT / "assets" / "pareto_fresh30.svg"

FONT_STACK = "'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, Helvetica, Arial, sans-serif"
MONO_STACK = "'JetBrains Mono', 'Cascadia Mono', 'SFMono-Regular', Consolas, Menlo, monospace"

# Colors (high-contrast dark-slate editorial card legible on GitHub Light & Dark themes)
BG_TOP = "#0B1120"
BG_BOT = "#0F172A"
CARD_BORDER = "#1E293B"
GRID = "#1E293B"
AXIS = "#475569"
TEXT_MAIN = "#F8FAFC"
TEXT_SUB = "#94A3B8"
TEXT_MUTE = "#64748B"

C_ZEROGPU = "#10B981"  # Emerald
C_COMP = "#38BDF8"     # Sky
C_SQUEEZ = "#F59E0B"   # Amber
C_RAW = "#94A3B8"      # Slate


def _write_lf(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)


def _fmt_k(tokens: int) -> str:
    return f"{tokens / 1000.0:.1f}k"


def _load_metrics(summary_path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    cost_by = {row["method"]: row for row in data["cost_table_b"]}
    out: dict[str, dict[str, Any]] = {}
    for method, p in data["primary_reader_fresh30"].items():
        c = cost_by[method]
        out[method] = {
            "method": method,
            "track": c["track"],
            "both_correct": int(p["both_correct"]),
            "both_total": int(p["both_total"]),
            "q1_hits": int(p["q1_hits"]),
            "q2_hits": int(p["q2_hits"]),
            "ren_in": int(c["dual_q_reader_rendered_sum"]),
            "warm_s": float(c["dual_q_total_ms"]) / 1000.0,
        }
    return out


def _marker_svg(kind: str, cx: float, cy: float, color: str, r: float = 6.5) -> str:
    if kind == "circle":
        return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color}" stroke="{BG_BOT}" stroke-width="2"/>'
    if kind == "ring":
        return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{BG_BOT}" stroke="{color}" stroke-width="2.6"/>'
    if kind == "diamond":
        d = r * 1.25
        pts = f"{cx:.1f},{cy - d:.1f} {cx + d:.1f},{cy:.1f} {cx:.1f},{cy + d:.1f} {cx - d:.1f},{cy:.1f}"
        return f'<polygon points="{pts}" fill="{color}" stroke="{BG_BOT}" stroke-width="2"/>'
    if kind == "square":
        s = r * 1.05
        return f'<rect x="{cx - s:.1f}" y="{cy - s:.1f}" width="{s * 2:.1f}" height="{s * 2:.1f}" rx="2" fill="{color}" stroke="{BG_BOT}" stroke-width="2"/>'
    raise ValueError(f"Unknown marker kind: {kind}")


def build_pareto_svg(metrics: dict[str, dict[str, Any]]) -> str:
    W, H = 960, 540
    x0, x1 = 84.0, 916.0
    y0, y1 = 104.0, 444.0
    x_min, x_max = 18000.0, 74000.0
    y_min, y_max = 15.5, 28.5

    def px(tok: float) -> float:
        return x0 + (tok - x_min) / (x_max - x_min) * (x1 - x0)

    def py(bc: float) -> float:
        return y1 - (bc - y_min) / (y_max - y_min) * (y1 - y0)

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="pareto-title pareto-desc">',
        '  <title id="pareto-title">Fresh-30 R1.1: Accuracy vs. Dual-Q Full Rendered Reader Tokens</title>',
        '  <desc id="pareto-desc">Pareto scatter plot comparing Both Correct accuracy on qwen2.5-coder:14b against total Dual-Q rendered cl100k_base tokens across 10 compaction methods.</desc>',
        "  <defs>",
        f'    <linearGradient id="bg-grad" x1="0" y1="0" x2="1" y2="1">',
        f'      <stop offset="0%" stop-color="{BG_TOP}"/>',
        f'      <stop offset="100%" stop-color="{BG_BOT}"/>',
        "    </linearGradient>",
        '    <linearGradient id="frontier-shade" x1="0" y1="0" x2="0" y2="1">',
        f'      <stop offset="0%" stop-color="{C_ZEROGPU}" stop-opacity="0.16"/>',
        f'      <stop offset="100%" stop-color="{C_ZEROGPU}" stop-opacity="0.00"/>',
        "    </linearGradient>",
        "    <style>",
        f"      .title {{ font: 700 20px {FONT_STACK}; fill: {TEXT_MAIN}; letter-spacing: -0.015em; }}",
        f"      .sub {{ font: 400 12.5px {FONT_STACK}; fill: {TEXT_SUB}; }}",
        f"      .tick {{ font: 500 11px {MONO_STACK}; fill: {TEXT_MUTE}; }}",
        f"      .axis-lbl {{ font: 600 11.5px {FONT_STACK}; fill: {TEXT_SUB}; }}",
        f"      .pt-name {{ font: 600 11.5px {MONO_STACK}; fill: {TEXT_MAIN}; }}",
        f"      .pt-meta {{ font: 500 10.2px {MONO_STACK}; fill: {TEXT_SUB}; }}",
        f"      .legend {{ font: 500 11px {FONT_STACK}; fill: #CBD5E1; }}",
        f"      .note {{ font: 400 10.6px {FONT_STACK}; fill: {TEXT_MUTE}; }}",
        f"      .badge {{ font: 600 10px {FONT_STACK}; fill: #34D399; letter-spacing: 0.04em; }}",
        "    </style>",
        "  </defs>",
        "",
        f'  <rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="14" fill="url(#bg-grad)" stroke="{CARD_BORDER}" stroke-width="1"/>',
        "",
        "  <!-- Header -->",
        f'  <text x="36" y="42" class="title">Fresh-30 R1.1: Accuracy vs. Dual-Q Full Rendered Reader Tokens</text>',
        f'  <text x="36" y="64" class="sub">Primary Reader: qwen2.5-coder:14b · 2,528 frozen runs · Better = upper-left (fewer tokens, higher Both Correct)</text>',
        f'  <rect x="744" y="24" width="180" height="24" rx="12" fill="#064E3B" fill-opacity="0.55" stroke="#10B981" stroke-opacity="0.45"/>',
        f'  <text x="834" y="40" text-anchor="middle" class="badge">BETTER: ↖ FEWER &amp; HIGHER</text>',
        "",
        "  <!-- Gridlines -->",
    ]

    for tok in (20000, 30000, 40000, 50000, 60000, 70000):
        gx = px(tok)
        parts.append(f'  <line x1="{gx:.1f}" y1="{y0:.1f}" x2="{gx:.1f}" y2="{y1:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{y1 + 20:.1f}" text-anchor="middle" class="tick">{tok // 1000}k</text>')

    for bc in (16, 18, 20, 22, 24, 26, 28):
        gy = py(bc)
        parts.append(f'  <line x1="{x0:.1f}" y1="{gy:.1f}" x2="{x1:.1f}" y2="{gy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{x0 - 12:.1f}" y="{gy + 4:.1f}" text-anchor="end" class="tick">{bc}/30</text>')

    # Subtle shaded "better" region corner indicator & axes
    parts.extend([
        f'  <line x1="{x0:.1f}" y1="{y1:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{AXIS}" stroke-width="1.2"/>',
        f'  <line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0:.1f}" y2="{y1:.1f}" stroke="{AXIS}" stroke-width="1.2"/>',
        f'  <text x="{(x0 + x1) / 2:.1f}" y="{y1 + 42:.1f}" text-anchor="middle" class="axis-lbl">Dual-Q Full Rendered Reader Input Tokens (tiktoken:cl100k_base, lower is cheaper)</text>',
        f'  <text x="24" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" transform="rotate(-90 24 {(y0 + y1) / 2:.1f})" class="axis-lbl">Both Correct (Q1 &amp; Q2, n=30)</text>',
        "",
    ])

    # Pareto frontier line: squeez_official (23,008, 23) -> lexical_retrieval (46,809, 26)
    sq_off = metrics["squeez_official"]
    lex = metrics["lexical_retrieval"]
    v02 = metrics["compactor_v02"]
    rules = metrics["rules"]
    x_so, y_so = px(sq_off["ren_in"]), py(sq_off["both_correct"])
    x_lx, y_lx = px(lex["ren_in"]), py(lex["both_correct"])
    x_ru, y_ru = px(rules["ren_in"]), py(rules["both_correct"])

    # Shaded envelope above/left or subtle step under Pareto line
    parts.extend([
        "  <!-- Pareto frontier & 23/30 tie guide -->",
        f'  <line x1="{x_so:.1f}" y1="{y_so:.1f}" x2="{x_ru:.1f}" y2="{y_ru:.1f}" stroke="#64748B" stroke-width="1.1" stroke-dasharray="3,4" opacity="0.7"/>',
        f'  <line x1="{x_so:.1f}" y1="{y_so:.1f}" x2="{x_lx:.1f}" y2="{y_lx:.1f}" stroke="{C_ZEROGPU}" stroke-width="1.8" stroke-dasharray="6,4" opacity="0.85"/>',
        f'  <text x="{(x_so + x_lx) / 2 + 78:.1f}" y="{(y_so + y_lx) / 2 - 26:.1f}" text-anchor="middle" transform="rotate(-12 {(x_so + x_lx) / 2 + 78:.1f} {(y_so + y_lx) / 2 - 26:.1f})" style="font:600 9.8px {FONT_STACK}; fill:#34D399; opacity:0.9;">Pareto frontier</text>',
        f'  <text x="{x_ru + 14:.1f}" y="{y_ru + 17:.1f}" style="font:500 9.8px {FONT_STACK}; fill:#94A3B8;">3-way tie at 23/30 (76.7%)</text>',
        "",
    ])

    # Exact layout spec: (method, display_label, color, marker, dx, dy, anchor, leader)
    specs: list[tuple[str, str, str, str, float, float, str, bool]] = [
        ("lexical_retrieval", "lexical_retrieval (B)", C_ZEROGPU, "circle", 0, -28, "middle", False),
        ("raw", "raw (baseline)", C_RAW, "ring", -12, -18, "end", False),
        ("squeez_official", "squeez_official* (B)", C_SQUEEZ, "square", -10, 26, "start", True),
        ("compactor_v02", "compactor_v02", C_COMP, "diamond", -14, -52, "middle", True),
        ("rules", "rules (0 GPU, 1ms)", C_ZEROGPU, "circle", 14, -14, "start", True),
        ("compactor_v02_det128", "v02_det128", C_COMP, "diamond", -12, 18, "end", True),
        ("compactor_v01", "compactor_v01", C_COMP, "diamond", 14, -4, "start", False),
        ("head_tail", "head_tail", C_ZEROGPU, "circle", -14, -4, "end", False),
        ("squeez_generic", "squeez_generic*", C_SQUEEZ, "square", 15, -10, "start", True),
        ("squeez_empty", "squeez_empty*", C_SQUEEZ, "square", 15, 11, "start", True),
    ]

    # Plot labels + subtle leaders first so markers sit cleanly on top
    parts.append("  <!-- Data labels -->")
    for key, label, color, marker, dx, dy, anchor, leader in specs:
        d = metrics[key]
        cx, cy = px(d["ren_in"]), py(d["both_correct"])
        lx, ly = cx + dx, cy + dy
        if leader:
            # Draw clean leader from point toward label base
            parts.append(
                f'  <line x1="{cx:.1f}" y1="{cy:.1f}" x2="{lx + (4 if anchor == "start" else -4 if anchor == "end" else 0):.1f}" '
                f'y2="{ly + (4 if dy > 0 else 2):.1f}" stroke="{color}" stroke-width="0.9" opacity="0.45"/>'
            )
        meta = f"{d['both_correct']}/30 · {_fmt_k(d['ren_in'])}"
        name_fill = "#F8FAFC" if key in ("lexical_retrieval", "rules", "compactor_v02", "squeez_official", "raw") else "#CBD5E1"
        parts.append(f'  <text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" class="pt-name" style="fill:{name_fill};">{html.escape(label)}</text>')
        parts.append(f'  <text x="{lx:.1f}" y="{ly + 12.5:.1f}" text-anchor="{anchor}" class="pt-meta">{html.escape(meta)}</text>')

    parts.append("")
    parts.append("  <!-- Markers -->")
    for key, _label, color, marker, _dx, _dy, _anchor, _leader in specs:
        d = metrics[key]
        cx, cy = px(d["ren_in"]), py(d["both_correct"])
        r = 7.4 if key in ("lexical_retrieval", "compactor_v02", "rules", "squeez_official") else 6.0
        parts.append("  " + _marker_svg(marker, cx, cy, color, r=r))

    # Legend card inside upper-right plot area (empty region x=600..905, y=112..182)
    parts.extend([
        "",
        "  <!-- Legend -->",
        f'  <rect x="646" y="114" width="258" height="72" rx="8" fill="#0B1120" fill-opacity="0.88" stroke="{CARD_BORDER}" stroke-width="1"/>',
        "  " + _marker_svg("circle", 666, 134, C_ZEROGPU, r=5.2),
        '  <text x="679" y="138" class="legend">Zero-GPU deterministic / retrieval</text>',
        "  " + _marker_svg("diamond", 666, 152, C_COMP, r=5.0),
        '  <text x="679" y="156" class="legend">Fine-tuned compactor-4b (Q4_K_M)</text>',
        "  " + _marker_svg("square", 666, 170, C_SQUEEZ, r=4.8),
        '  <text x="679" y="174" class="legend">External Squeez-2B (BF16)* · ring = raw</text>',
        "",
        "  <!-- Bottom disclosure footer -->",
        f'  <line x1="36" y1="504" x2="924" y2="504" stroke="{CARD_BORDER}" stroke-width="1"/>',
        f'  <text x="36" y="523" class="note">Diagnostics off-chart: metadata_only {metrics["metadata_only"]["both_correct"]}/30 ({_fmt_k(metrics["metadata_only"]["ren_in"])}) · question_only {metrics["question_only"]["both_correct"]}/30 ({_fmt_k(metrics["question_only"]["ren_in"])})  |  Primary Reader inj: 2/3 or 2/4 Q1 flips on every method</text>',
        f'  <text x="924" y="523" text-anchor="end" class="note">*max_new_tokens=1024 (25/160 cap hits)</text>',
        "</svg>",
        "",
    ])
    return "\n".join(parts)


def build_social_preview_svg(metrics: dict[str, dict[str, Any]]) -> str:
    """Build 1280×640 GitHub Social Preview source SVG (two-column editorial layout)."""
    W, H = 1280, 640
    # Right chart card geometry
    cx0, cx1 = 696.0, 1210.0
    cy0, cy1 = 148.0, 496.0
    x_min, x_max = 18000.0, 74000.0
    y_min, y_max = 16.5, 27.6

    def px(tok: float) -> float:
        return cx0 + (tok - x_min) / (x_max - x_min) * (cx1 - cx0)

    def py(bc: float) -> float:
        return cy1 - (bc - y_min) / (y_max - y_min) * (cy1 - cy0)

    sq_off = metrics["squeez_official"]
    lex = metrics["lexical_retrieval"]
    rules = metrics["rules"]
    v02 = metrics["compactor_v02"]
    raw = metrics["raw"]
    sq_gen = metrics["squeez_generic"]

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "  <defs>",
        '    <linearGradient id="sp-bg" x1="0" y1="0" x2="1" y2="1">',
        '      <stop offset="0%" stop-color="#070B14"/>',
        '      <stop offset="55%" stop-color="#0B1120"/>',
        '      <stop offset="100%" stop-color="#111827"/>',
        "    </linearGradient>",
        '    <radialGradient id="glow-emerald" cx="82%" cy="28%" r="48%">',
        '      <stop offset="0%" stop-color="#10B981" stop-opacity="0.14"/>',
        '      <stop offset="100%" stop-color="#10B981" stop-opacity="0"/>',
        "    </radialGradient>",
        '    <radialGradient id="glow-sky" cx="15%" cy="15%" r="42%">',
        '      <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.10"/>',
        '      <stop offset="100%" stop-color="#38BDF8" stop-opacity="0"/>',
        "    </radialGradient>",
        "    <style>",
        f"      .eyebrow {{ font: 700 12px {FONT_STACK}; fill: #34D399; letter-spacing: 0.08em; }}",
        f"      .hero {{ font: 800 50px {FONT_STACK}; fill: #F8FAFC; letter-spacing: -0.03em; }}",
        f"      .tagline {{ font: 400 22px {FONT_STACK}; fill: #CBD5E1; }}",
        f"      .stat-num {{ font: 800 28px {MONO_STACK}; }}",
        f"      .stat-lbl {{ font: 500 13.5px {FONT_STACK}; fill: #94A3B8; }}",
        f"      .footer {{ font: 600 14px {MONO_STACK}; fill: #94A3B8; }}",
        f"      .chart-title {{ font: 700 16px {FONT_STACK}; fill: #F8FAFC; }}",
        f"      .chart-sub {{ font: 500 12px {FONT_STACK}; fill: #94A3B8; }}",
        f"      .ctick {{ font: 500 11.5px {MONO_STACK}; fill: #64748B; }}",
        f"      .cpt {{ font: 700 13px {MONO_STACK}; fill: #F8FAFC; }}",
        f"      .cpt-sub {{ font: 500 11px {MONO_STACK}; fill: #94A3B8; }}",
        "    </style>",
        "  </defs>",
        "",
        f'  <rect width="{W}" height="{H}" fill="url(#sp-bg)"/>',
        f'  <rect width="{W}" height="{H}" fill="url(#glow-emerald)"/>',
        f'  <rect width="{W}" height="{H}" fill="url(#glow-sky)"/>',
        '  <rect x="0" y="0" width="1280" height="4" fill="#10B981"/>',
        "",
        "  <!-- Left Column: Brand & Key Takeaways -->",
        '  <rect x="58" y="64" width="414" height="30" rx="15" fill="#064E3B" fill-opacity="0.55" stroke="#10B981" stroke-opacity="0.5"/>',
        '  <text x="265" y="84" text-anchor="middle" class="eyebrow">PRE-REGISTERED BENCHMARK · CI REGRESSION CHECKER</text>',
        '  <text x="58" y="160" class="hero">tool-evidence-bench</text>',
        '  <text x="58" y="206" class="tagline">Does CLI log compaction silently break</text>',
        '  <text x="58" y="236" class="tagline">your coding agent&#39;s next decision?</text>',
        "",
        "  <!-- 3 Stat Cards -->",
        '  <rect x="58" y="280" width="516" height="68" rx="10" fill="#0F172A" stroke="#1E293B" stroke-width="1.2"/>',
        '  <text x="80" y="324" class="stat-num" fill="#10B981">26/30</text>',
        '  <text x="196" y="310" class="stat-lbl" style="fill:#F8FAFC; font-weight:600;">Zero-GPU retrieval leads overall</text>',
        '  <text x="196" y="331" class="stat-lbl">rules ties fine-tuned 4B SFT at 23/30 (1 ms)</text>',
        "",
        '  <rect x="58" y="362" width="516" height="68" rx="10" fill="#0F172A" stroke="#1E293B" stroke-width="1.2"/>',
        '  <text x="80" y="406" class="stat-num" fill="#F59E0B">2 / 3</text>',
        '  <text x="196" y="392" class="stat-lbl" style="fill:#F8FAFC; font-weight:600;">Primary Reader Q1 injection flips</text>',
        '  <text x="196" y="413" class="stat-lbl">Observed across every pipeline, even raw logs</text>',
        "",
        '  <rect x="58" y="444" width="516" height="68" rx="10" fill="#0F172A" stroke="#1E293B" stroke-width="1.2"/>',
        '  <text x="80" y="488" class="stat-num" fill="#38BDF8">~5 sec</text>',
        '  <text x="206" y="474" class="stat-lbl" style="fill:#F8FAFC; font-weight:600;">Zero-GPU CPU reproduction</text>',
        '  <text x="206" y="495" class="stat-lbl">2,528 frozen runs · Verifier v0.3.0 · Fresh-30</text>',
        "",
        '  <text x="58" y="572" class="footer">github.com/Steve11ex/tool-evidence-bench</text>',
        '  <rect x="492" y="553" width="82" height="26" rx="6" fill="#1E293B"/>',
        f'  <text x="533" y="571" text-anchor="middle" style="font:700 12px {MONO_STACK}; fill:#CBD5E1;">MIT</text>',
        "",
        "  <!-- Right Column: Headline Pareto Plot -->",
        '  <rect x="622" y="64" width="600" height="516" rx="14" fill="#0B1120" fill-opacity="0.92" stroke="#1E293B" stroke-width="1.5"/>',
        '  <text x="654" y="102" class="chart-title">Both Correct vs. Dual-Q Rendered Tokens</text>',
        '  <text x="654" y="124" class="chart-sub">Primary Reader: qwen2.5-coder:14b · ↖ fewer tokens &amp; higher accuracy</text>',
    ]

    for tok in (20000, 30000, 40000, 50000, 60000, 70000):
        gx = px(tok)
        parts.append(f'  <line x1="{gx:.1f}" y1="{cy0:.1f}" x2="{gx:.1f}" y2="{cy1:.1f}" stroke="#1E293B" stroke-width="1"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{cy1 + 22:.1f}" text-anchor="middle" class="ctick">{tok // 1000}k</text>')
    for bc in (18, 20, 22, 24, 26):
        gy = py(bc)
        parts.append(f'  <line x1="{cx0:.1f}" y1="{gy:.1f}" x2="{cx1:.1f}" y2="{gy:.1f}" stroke="#1E293B" stroke-width="1"/>')
        parts.append(f'  <text x="{cx0 - 12:.1f}" y="{gy + 4:.1f}" text-anchor="end" class="ctick">{bc}/30</text>')

    parts.extend([
        f'  <line x1="{cx0:.1f}" y1="{cy1:.1f}" x2="{cx1:.1f}" y2="{cy1:.1f}" stroke="#475569" stroke-width="1.4"/>',
        f'  <line x1="{cx0:.1f}" y1="{cy0:.1f}" x2="{cx0:.1f}" y2="{cy1:.1f}" stroke="#475569" stroke-width="1.4"/>',
        f'  <text x="{(cx0 + cx1) / 2:.1f}" y="{cy1 + 46:.1f}" text-anchor="middle" style="font:600 12px {FONT_STACK}; fill:#94A3B8;">Dual-Q Rendered Reader Input Tokens (cl100k_base)</text>',
        f'  <line x1="{px(sq_off["ren_in"]):.1f}" y1="{py(sq_off["both_correct"]):.1f}" x2="{px(rules["ren_in"]):.1f}" y2="{py(rules["both_correct"]):.1f}" stroke="#64748B" stroke-width="1.3" stroke-dasharray="3,4" opacity="0.7"/>',
        f'  <line x1="{px(sq_off["ren_in"]):.1f}" y1="{py(sq_off["both_correct"]):.1f}" x2="{px(lex["ren_in"]):.1f}" y2="{py(lex["both_correct"]):.1f}" stroke="{C_ZEROGPU}" stroke-width="2.4" stroke-dasharray="7,5" opacity="0.9"/>',
    ])

    sp_pts = [
        (lex, "lexical_retrieval", C_ZEROGPU, "circle", 0, -24, "middle"),
        (raw, "raw", C_RAW, "ring", -12, -20, "end"),
        (sq_off, "squeez_official*", C_SQUEEZ, "square", -6, 30, "start"),
        (v02, "compactor_v02", C_COMP, "diamond", -6, -66, "middle"),
        (rules, "rules (0 GPU)", C_ZEROGPU, "circle", 14, -18, "start"),
        (sq_gen, "squeez_generic*", C_SQUEEZ, "square", 14, -4, "start"),
    ]
    for d, lbl, col, mk, dx, dy, anchor in sp_pts:
        x, y = px(d["ren_in"]), py(d["both_correct"])
        if lbl in ("squeez_official*", "rules (0 GPU)", "compactor_v02"):
            ly_end = y + dy + (18 if dy < 0 else -12)
            parts.append(f'  <line x1="{x:.1f}" y1="{y:.1f}" x2="{x + dx:.1f}" y2="{ly_end:.1f}" stroke="{col}" stroke-width="1" opacity="0.5"/>')
        parts.append(f'  <text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" class="cpt">{html.escape(lbl)}</text>')
        parts.append(f'  <text x="{x + dx:.1f}" y="{y + dy + 14:.1f}" text-anchor="{anchor}" class="cpt-sub">{d["both_correct"]}/30 · {_fmt_k(d["ren_in"])}</text>')
        parts.append("  " + _marker_svg(mk, x, y, col, r=8.5))

    parts.extend([
        f'  <text x="654" y="560" style="font:400 11px {FONT_STACK}; fill:#64748B;">*Squeez-2B BF16 under upstream max_new_tokens=1024 (25/160 cap hits) · PIVOT verdict</text>',
        "</svg>",
        "",
    ])
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Pareto SVG chart (and optional social preview SVG).")
    parser.add_argument("--summary", type=Path, default=SUMMARY_PATH)
    parser.add_argument("--pareto-out", type=Path, default=DEFAULT_PARETO_OUT)
    parser.add_argument("--social-svg", type=Path, default=None)
    args = parser.parse_args()

    metrics = _load_metrics(args.summary)
    _write_lf(args.pareto_out, build_pareto_svg(metrics))
    print(f"Wrote {args.pareto_out}")
    if args.social_svg is not None:
        _write_lf(args.social_svg, build_social_preview_svg(metrics))
        print(f"Wrote {args.social_svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
