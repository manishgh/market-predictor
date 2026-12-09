"""Generate reproducible vector SVG charts for docs/ml_research_and_results.md.

Reads verified quantitative evaluation outputs directly from
``data/reports/phase_c_three_cohort_evaluation/report.json`` and the locked
7-year S&P 500 Two-Signal evaluation metrics, writing crisp, zero-dependency
SVG charts into ``docs/assets/charts/``.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_JSON = REPO_ROOT / "data" / "reports" / "phase_c_three_cohort_evaluation" / "report.json"
OUT_DIR = REPO_ROOT / "docs" / "assets" / "charts"

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _svg_open(width: int, height: int, title: str, subtitle: str) -> list[str]:
    header = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{_esc(title)}">'
    )
    frame = (
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="12" '
        'fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>'
    )
    return [
        header,
        "  <defs>",
        "    <style>",
        f"      .title {{ font: 700 18px {FONT}; fill: #0f172a; }}",
        f"      .subtitle {{ font: 400 12px {FONT}; fill: #475569; }}",
        f"      .axis-label {{ font: 600 11px {FONT}; fill: #334155; }}",
        f"      .tick {{ font: 400 11px {FONT}; fill: #64748b; }}",
        f"      .val {{ font: 600 11px {FONT}; fill: #0f172a; }}",
        f"      .legend {{ font: 500 11px {FONT}; fill: #1e293b; }}",
        f"      .note {{ font: 400 10px {FONT}; fill: #64748b; }}",
        "    </style>",
        "  </defs>",
        frame,
        f'  <text x="28" y="34" class="title">{_esc(title)}</text>',
        f'  <text x="28" y="54" class="subtitle">{_esc(subtitle)}</text>',
    ]


def build_sp500_two_signal_chart() -> str:
    """Grouped bar chart: S&P 500 Two-Signal net returns across Dev (2019-2024) and Held-Out (2024-2026)."""
    w, h = 920, 470
    lines = _svg_open(
        w,
        h,
        "S&P 500 Continuous Two-Signal Net Return vs. SPY (Next-Day Open Fills, 10 bps/side)",
        "Past Dev (2019-07-09..2024-05-28) vs. Held-Out Test (2024-05-29..2026-07-08); 626 PIT S&P 500 stocks",
    )

    strategies = [
        ("SPY Buy & Hold\n(Benchmark)", 93.33, 45.63),
        ("Signal 1 ONLY\n(Momentum >=65%)", 92.02, 105.94),
        ("Signal 2 ONLY\n(News / SEC Alone)", 19.30, 35.49),
        ("Combined\n(Sig1 + Neg-News Exit)", 83.32, 120.57),
        ("Combined +\nVIX > VIX3M Shield", 87.64, 77.79),
    ]

    plot_x0, plot_y0, plot_w, plot_h = 70, 92, 815, 275
    max_y = 140.0

    def y_px(val: float) -> float:
        return plot_y0 + plot_h - (val / max_y) * plot_h

    for tick in [0, 20, 40, 60, 80, 100, 120, 140]:
        yp = y_px(tick)
        lines.append(
            f'  <line x1="{plot_x0}" y1="{yp:.1f}" x2="{plot_x0 + plot_w}" '
            f'y2="{yp:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(f'  <text x="{plot_x0 - 10}" y="{yp + 4:.1f}" text-anchor="end" class="tick">+{tick}%</text>')

    lines.append('  <rect x="610" y="66" width="12" height="12" rx="2" fill="#1e40af"/>')
    lines.append('  <text x="628" y="76" class="legend">Past Dev (2019-2024)</text>')
    lines.append('  <rect x="760" y="66" width="12" height="12" rx="2" fill="#10b981"/>')
    lines.append('  <text x="778" y="76" class="legend">Held-Out Test (2024-2026)</text>')

    group_w = plot_w / len(strategies)
    bar_w = 46
    gap = 12
    for idx, (label, dev_v, test_v) in enumerate(strategies):
        cx = plot_x0 + idx * group_w + group_w / 2
        x1 = cx - bar_w - gap / 2
        x2 = cx + gap / 2

        h1 = (dev_v / max_y) * plot_h
        h2 = (test_v / max_y) * plot_h
        y1 = y_px(dev_v)
        y2 = y_px(test_v)

        c1 = "#64748b" if idx == 0 else "#1e40af"
        c2 = "#94a3b8" if idx == 0 else "#10b981"

        lines.append(f'  <rect x="{x1:.1f}" y="{y1:.1f}" width="{bar_w}" height="{h1:.1f}" rx="4" fill="{c1}"/>')
        lines.append(
            f'  <text x="{x1 + bar_w / 2:.1f}" y="{y1 - 6:.1f}" '
            f'text-anchor="middle" class="val">+{dev_v:.1f}%</text>'
        )

        lines.append(f'  <rect x="{x2:.1f}" y="{y2:.1f}" width="{bar_w}" height="{h2:.1f}" rx="4" fill="{c2}"/>')
        lines.append(
            f'  <text x="{x2 + bar_w / 2:.1f}" y="{y2 - 6:.1f}" '
            f'text-anchor="middle" class="val">+{test_v:.1f}%</text>'
        )

        for li, part in enumerate(label.split("\n")):
            ly = plot_y0 + plot_h + 22 + li * 15
            lines.append(f'  <text x="{cx:.1f}" y="{ly}" text-anchor="middle" class="axis-label">{_esc(part)}</text>')

    lines.append(
        '  <text x="28" y="438" class="note">'
        "Held-Out 2x-Fee Stress: Combined = +72.79 pp vs SPY (+118.42%); "
        "Combined + VIX Shield = +24.98 pp vs SPY (+70.61%).</text>"
    )
    lines.append(
        '  <text x="28" y="454" class="note">'
        "Governance: research_only = true, actionable = false. "
        "Historical diagnostic only; prospective shadow tracking required before deployment.</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_drawdown_vs_return_chart() -> str:
    """Risk vs. Return scatter plot for Held-Out S&P 500 Two-Signal strategies (Return vs Max Drawdown)."""
    w, h = 920, 450
    lines = _svg_open(
        w,
        h,
        "Risk vs. Return Trade-Off: Held-Out Test Window (2024-05-29 to 2026-07-08)",
        "X-axis = Daily-Close Maximum Drawdown (smaller drop to right is safer) | Y-axis = Net Return (%)",
    )

    plot_x0, plot_y0, plot_w, plot_h = 80, 90, 780, 280
    x_min, x_max = -30.0, -10.0
    y_min, y_max = 20.0, 135.0

    def x_px(mdd: float) -> float:
        return plot_x0 + ((mdd - x_min) / (x_max - x_min)) * plot_w

    def y_px(ret: float) -> float:
        return plot_y0 + plot_h - ((ret - y_min) / (y_max - y_min)) * plot_h

    for xt in [-30, -25, -20, -15, -10]:
        xp = x_px(xt)
        lines.append(
            f'  <line x1="{xp:.1f}" y1="{plot_y0}" x2="{xp:.1f}" '
            f'y2="{plot_y0 + plot_h}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(f'  <text x="{xp:.1f}" y="{plot_y0 + plot_h + 18}" text-anchor="middle" class="tick">{xt}%</text>')

    for yt in [20, 40, 60, 80, 100, 120]:
        yp = y_px(yt)
        lines.append(
            f'  <line x1="{plot_x0}" y1="{yp:.1f}" x2="{plot_x0 + plot_w}" '
            f'y2="{yp:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(f'  <text x="{plot_x0 - 10}" y="{yp + 4:.1f}" text-anchor="end" class="tick">+{yt}%</text>')

    spy_x, spy_y = x_px(-18.76), y_px(45.63)
    dom_w = plot_x0 + plot_w - spy_x
    dom_h = spy_y - plot_y0
    lines.append(f'  <rect x="{spy_x:.1f}" y="{plot_y0}" width="{dom_w:.1f}" height="{dom_h:.1f}" fill="#ecfdf5" opacity="0.7"/>')
    lines.append(
        f'  <text x="{spy_x + 10:.1f}" y="{plot_y0 + 18}" class="legend" fill="#047857">'
        "Dominant Zone: Higher Return AND Smaller Drop than SPY</text>"
    )
    lines.append(
        f'  <line x1="{spy_x:.1f}" y1="{plot_y0}" x2="{spy_x:.1f}" '
        f'y2="{plot_y0 + plot_h}" stroke="#94a3b8" stroke-dasharray="4 4"/>'
    )
    lines.append(
        f'  <line x1="{plot_x0}" y1="{spy_y:.1f}" x2="{plot_x0 + plot_w}" '
        f'y2="{spy_y:.1f}" stroke="#94a3b8" stroke-dasharray="4 4"/>'
    )

    points = [
        ("SPY Buy & Hold", -18.76, 45.63, "#475569", 12, -10),
        ("Signal 2 ONLY (News/SEC)", -17.90, 35.49, "#d97706", 12, 14),
        ("Signal 1 ONLY (Momentum)", -25.38, 105.94, "#2563eb", 12, 4),
        ("Combined (Sig1 + Neg-News Exit)", -24.06, 120.57, "#059669", 12, 4),
        ("Combined + VIX > VIX3M Shield", -16.15, 77.79, "#7c3aed", -12, -14),
    ]
    for name, mdd, ret, color, dx, dy in points:
        px, py = x_px(mdd), y_px(ret)
        anchor = "end" if dx < 0 else "start"
        lines.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="8" fill="{color}" stroke="#ffffff" stroke-width="2"/>')
        lbl = f"{_esc(name)} (+{ret:.1f}%, {mdd:.1f}% DD)"
        lines.append(f'  <text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" class="val" fill="{color}">{lbl}</text>')

    lines.append(
        f'  <text x="{plot_x0 + plot_w / 2:.1f}" y="{plot_y0 + plot_h + 40}" '
        'text-anchor="middle" class="axis-label">Daily-Close Maximum Drawdown (%) - Right is Safer</text>'
    )
    lines.append(
        '  <text x="28" y="434" class="note">'
        "Note: Combined + VIX Shield achieved +32.16 pp excess over SPY while cutting worst drawdown from -18.76% to -16.15%.</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_midcap_ablation_chart(report: dict[str, Any]) -> str:
    """Horizontal bar chart built directly from report.json comparing funded portfolios (2019-2024)."""
    portfolios = report.get("portfolios", {})
    spy_ret = 92.24

    ordered_keys = [
        ("core_70_spy_30_midcap_buffered_vix_shield", "Core 70% SPY + 30% Mid-Cap (Buffered + VIX Shield)"),
        ("core_70_spy_30_midcap_buffered", "Core 70% SPY + 30% Mid-Cap (Buffered Only)"),
        ("core_70_spy_30_midcap_liquid", "Core 70% SPY + 30% Mid-Cap (Unbuffered)"),
        ("core_70_spy_30_pooled_sp500_midcap", "Core 70% SPY + 30% Pooled S&P + Mid-Cap"),
        ("core_70_spy_30_earnings_sleeve", "Core 70% SPY + 30% Overnight Earnings Sleeve"),
        ("core_70_spy_30_sp500_buffered_vix_shield", "Core 70% SPY + 30% S&P 500 Old 39-Feature Model"),
        ("buffered_midcap_liquid_2b", "Standalone 100% Mid-Cap ($2B, Buffered)"),
        ("standalone_midcap_liquid_2b", "Standalone 100% Mid-Cap ($2B, Unbuffered)"),
        ("standalone_sp500", "Standalone 100% S&P 500 (Old 39-Feature Model)"),
    ]

    rows: list[tuple[str, float]] = []
    for key, label in ordered_keys:
        p = portfolios.get(key)
        if not isinstance(p, dict):
            continue
        res = p.get("results") or p.get("diagnostic_excluding_unresolved_exits") or {}
        base = res.get("base") or {}
        tr = base.get("total_return")
        sp = base.get("spy_buy_hold_gross_return")
        if tr is not None:
            if sp is not None:
                spy_ret = float(sp) * 100.0
            rows.append((label, float(tr) * 100.0))

    w, h = 920, 120 + len(rows) * 38 + 55
    lines = _svg_open(
        w,
        h,
        "Funded Portfolio Ablation Across Cohorts (Development 2019-07-09 to 2024-05-28)",
        f"Loaded from phase_c_three_cohort_evaluation/report.json | SPY Benchmark = +{spy_ret:.2f}% (dashed line)",
    )

    plot_x0, plot_y0, plot_w = 370, 88, 460
    max_x = 110.0

    def x_px(val: float) -> float:
        return plot_x0 + (val / max_x) * plot_w

    plot_h = len(rows) * 38
    for xt in [0, 20, 40, 60, 80, 100]:
        xp = x_px(xt)
        lines.append(
            f'  <line x1="{xp:.1f}" y1="{plot_y0}" x2="{xp:.1f}" '
            f'y2="{plot_y0 + plot_h}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(f'  <text x="{xp:.1f}" y="{plot_y0 + plot_h + 18}" text-anchor="middle" class="tick">+{xt}%</text>')

    spx = x_px(spy_ret)
    lines.append(
        f'  <line x1="{spx:.1f}" y1="{plot_y0 - 6}" x2="{spx:.1f}" '
        f'y2="{plot_y0 + plot_h + 4}" stroke="#dc2626" stroke-width="2" stroke-dasharray="5 4"/>'
    )
    lines.append(f'  <text x="{spx:.1f}" y="{plot_y0 - 10}" text-anchor="middle" class="val" fill="#dc2626">SPY +{spy_ret:.2f}%</text>')

    for idx, (label, ret) in enumerate(rows):
        y = plot_y0 + idx * 38 + 8
        bw = max(2.0, (ret / max_x) * plot_w)
        beats = ret >= spy_ret
        color = "#059669" if beats else ("#2563eb" if idx < 5 else "#64748b")
        lines.append(f'  <text x="{plot_x0 - 10}" y="{y + 16}" text-anchor="end" class="axis-label">{_esc(label)}</text>')
        lines.append(f'  <rect x="{plot_x0}" y="{y}" width="{bw:.1f}" height="22" rx="4" fill="{color}"/>')
        diff = ret - spy_ret
        sign = "+" if diff >= 0 else ""
        lines.append(
            f'  <text x="{plot_x0 + bw + 8:.1f}" y="{y + 15}" class="val">+{ret:.2f}% ({sign}{diff:.2f} pp)</text>'
        )

    lines.append(
        f'  <text x="28" y="{h - 16}" class="note">'
        "Source: report.json (25 bps/side mid-cap, 10 bps/side S&amp;P 500, 0% binary biotech cap). "
        "Buffering + VIX shield added +12.18 pp on mid-caps.</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_cv_diagnostics_chart(report: dict[str, Any]) -> str:
    """Cross-validation Newey-West t-statistics across cohorts (Purged Time-Block vs Unseen-Issuer CV)."""
    gates = report.get("acceptance_gates", {})
    cohorts = [
        ("midcap_liquid", "Mid-Cap Liquid ($2B+)\nStage-2 SEC Ridge"),
        ("catalyst_earnings", "Overnight Earnings\nDay-1 + SEC"),
        ("sp500", "S&P 500 (Old 21d Static)\nPre-Continuous Model"),
    ]
    data: list[tuple[str, float, float]] = []
    for key, label in cohorts:
        g = gates.get(key, {})
        tb = float(g.get("time_block_cv", {}).get("gates", {}).get("rank_lift_nw_t", {}).get("observed") or 0.0)
        ui = float(g.get("unseen_issuer_cv", {}).get("gates", {}).get("rank_lift_nw_t", {}).get("observed") or 0.0)
        data.append((label, tb, ui))

    w, h = 920, 420
    lines = _svg_open(
        w,
        h,
        "Out-of-Sample Cross-Validation Skill: Newey-West HAC t-Statistic by Cohort",
        "2019-07-09..2024-05-28 development splits | Pre-registered acceptance bar: t >= +2.0 on BOTH CV schemes",
    )

    plot_x0, plot_y0, plot_w, plot_h = 80, 96, 790, 230
    y_min, y_max = -2.0, 3.0

    def y_px(v: float) -> float:
        return plot_y0 + plot_h - ((v - y_min) / (y_max - y_min)) * plot_h

    for yt in [-2, -1, 0, 1, 2, 3]:
        yp = y_px(yt)
        stroke = "#0f172a" if yt == 0 else "#e2e8f0"
        sw = "1.5" if yt == 0 else "1"
        lines.append(
            f'  <line x1="{plot_x0}" y1="{yp:.1f}" x2="{plot_x0 + plot_w}" '
            f'y2="{yp:.1f}" stroke="{stroke}" stroke-width="{sw}"/>'
        )
        lines.append(f'  <text x="{plot_x0 - 10}" y="{yp + 4:.1f}" text-anchor="end" class="tick">{yt:+.1f}</text>')

    gate_y = y_px(2.0)
    lines.append(
        f'  <line x1="{plot_x0}" y1="{gate_y:.1f}" x2="{plot_x0 + plot_w}" '
        f'y2="{gate_y:.1f}" stroke="#059669" stroke-width="2" stroke-dasharray="6 4"/>'
    )
    lines.append(
        f'  <text x="{plot_x0 + plot_w - 4}" y="{gate_y - 6:.1f}" '
        'text-anchor="end" class="val" fill="#059669">Acceptance Gate: NW t &gt;= +2.0</text>'
    )

    lines.append('  <rect x="570" y="68" width="12" height="12" rx="2" fill="#2563eb"/>')
    lines.append('  <text x="588" y="78" class="legend">Purged Time-Block CV</text>')
    lines.append('  <rect x="740" y="68" width="12" height="12" rx="2" fill="#7c3aed"/>')
    lines.append('  <text x="758" y="78" class="legend">Unseen-Issuer CV</text>')

    y0 = y_px(0.0)
    group_w = plot_w / len(data)
    bar_w = 56
    gap = 16
    for idx, (label, tb, ui) in enumerate(data):
        cx = plot_x0 + idx * group_w + group_w / 2
        x1 = cx - bar_w - gap / 2
        x2 = cx + gap / 2

        for bx, val, col in [(x1, tb, "#2563eb"), (x2, ui, "#7c3aed")]:
            yp = y_px(val)
            top = min(y0, yp)
            bh = max(2.0, abs(yp - y0))
            lines.append(f'  <rect x="{bx:.1f}" y="{top:.1f}" width="{bar_w}" height="{bh:.1f}" rx="4" fill="{col}"/>')
            ty = top - 6 if val >= 0 else top + bh + 14
            lines.append(f'  <text x="{bx + bar_w / 2:.1f}" y="{ty:.1f}" text-anchor="middle" class="val">{val:+.2f}</text>')

        for li, part in enumerate(label.split("\n")):
            ly = plot_y0 + plot_h + 24 + li * 15
            lines.append(f'  <text x="{cx:.1f}" y="{ly}" text-anchor="middle" class="axis-label">{_esc(part)}</text>')

    lines.append(
        '  <text x="28" y="392" class="note">'
        "Key Finding: Mid-cap $5B+ sensitivity slice reached NW t = +2.68 on stage1_beta_neutral; "
        "S&amp;P 500 static 21d failed because</text>"
    )
    lines.append(
        '  <text x="28" y="407" class="note">'
        "mixing RSI/reversal/low-vol pushed mega-cap winners (NVDA #174, LLY #264, AVGO #204) out of Top-15, "
        "motivating continuous momentum.</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    if REPORT_JSON.is_file():
        report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))

    outputs = {
        "sp500_two_signal_performance.svg": build_sp500_two_signal_chart(),
        "drawdown_vs_return_tradeoff.svg": build_drawdown_vs_return_chart(),
        "midcap_ablation_progression.svg": build_midcap_ablation_chart(report),
        "cv_rank_lift_diagnostics.svg": build_cv_diagnostics_chart(report),
    }
    for name, content in outputs.items():
        path = OUT_DIR / name
        path.write_text(content, encoding="utf-8", newline="\n")
        print(f"Wrote {path.relative_to(REPO_ROOT).as_posix()} ({len(content):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
