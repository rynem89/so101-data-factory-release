"""Markdown & standalone self-contained HTML snapshot exporters for Eval Studio v3."""

from __future__ import annotations

import html
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from .scanner import EvalRun


def _fmt_draws(draws: int | None, passes: float | None) -> str:
    if draws is None:
        return "—"
    label = f"{draws / 1_000_000:.3f}M" if draws >= 1_000_000 else f"{draws // 1_000}K"
    return f"{label} ({passes:.2f} passes)" if passes is not None else label


def _fmt_lat(run: EvalRun) -> str:
    mean_ms = run.latency_ms.get("mean_ms")
    ratio = run.latency_ms.get("rt_ratio_mean")
    if mean_ms is None:
        return "—"
    cohort = run.latency_ms.get("cohort")
    cohort_txt = f" ({cohort})" if cohort else ""
    p95 = run.latency_ms.get("p95_ms")
    p95_txt = f" / {p95:.2f}" if p95 is not None else ""
    rt_txt = f" ({ratio:.2f}x of 400 ms)" if ratio is not None else ""
    out = f"{mean_ms:.2f}{p95_txt} ms{cohort_txt}{rt_txt}"
    prev_mean = run.latency_ms.get("preview_mean_ms")
    prev_p95 = run.latency_ms.get("preview_p95_ms")
    if cohort == "locked40" and prev_mean is not None:
        prev_p95_txt = f" / {prev_p95:.2f}" if prev_p95 is not None else ""
        out += f"; {prev_mean:.2f}{prev_p95_txt} ms (4-seed)"
    return out


def render_markdown_leaderboard(runs: Sequence[EvalRun]) -> str:
    """Render a clean GFM leaderboard table (``RW1650`` Basket Task Completion primary, SIM only)."""
    lines = [
        "| Model / Checkpoint | Family | RW1650 Basket-Placement Success | RW1650+retreat (Retreat-Inclusive) | Strict1050 | Nom / Rnd (Basket) | Exposure | Policy Latency (vs 400 ms) | Eval VRAM (w/ Sim) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        badge = " ★" if r.is_champion else ""
        bsk = f"**{r.rw_basket.passed}/{r.rw_basket.total} ({r.rw_basket.rate_pct:.1f}%)**"
        rwr = f"{r.rw_retreat.passed}/{r.rw_retreat.total} ({r.rw_retreat.rate_pct:.1f}%)"
        st = f"{r.strict1050.passed}/{r.strict1050.total} ({r.strict1050.rate_pct:.1f}%)"
        nr = f"{r.rw_basket.nominal}/20 · {r.rw_basket.random}/20" if r.is_locked40 else "—"
        ev_vram = r.eval_peak_vram_mib if r.eval_peak_vram_mib is not None else r.peak_vram_mib
        vram = f"{ev_vram:.0f} MiB" if ev_vram is not None else "—"
        lines.append(
            f"| {r.label}{badge} | `{r.policy_family}` | {bsk} | {rwr} | {st} | {nr} | "
            f"{_fmt_draws(r.exposure_draws, r.exposure_passes)} | {_fmt_lat(r)} | {vram} |"
        )
    return "\n".join(lines) + "\n"


def export_standalone_html(
    runs: Sequence[EvalRun],
    *,
    sources: dict[str, Any],
    generated_at: str | None = None,
) -> str:
    """Generate a single-file, zero-external-URL HTML snapshot of Eval Studio v3."""
    ts = generated_at or datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    runs_dirs = ", ".join(str(x) for x in sources.get("runs_dirs", []))
    videos_dirs = ", ".join(str(x) for x in sources.get("videos_dirs", []))
    locked_runs = [r for r in runs if r.is_locked40]
    best_bsk = max((r.rw_basket.passed for r in locked_runs), default=0)
    measured_lat = [r for r in locked_runs if r.latency_ms.get("mean_ms") is not None]
    within_budget_count = sum(1 for r in measured_lat if r.latency_ms.get("realtime_ok") is True)

    rows_html: list[str] = []
    for r in runs:
        champ = '<span class="pill champ">Champion</span>' if r.is_champion else ""
        bsk_cls = "good" if r.rw_basket.rate_pct >= 65 else ("mid" if r.rw_basket.rate_pct >= 45 else "low")
        ev_vram = r.eval_peak_vram_mib if r.eval_peak_vram_mib is not None else r.peak_vram_mib
        vram_txt = f"{ev_vram:,.0f} MiB" if ev_vram is not None else "—"
        smooth_txt = (
            f"acc {r.smoothness['acc_l2_mean']:.2f} · jerk {r.smoothness['jerk_l2_mean']:.1f}"
            if r.smoothness.get("acc_l2_mean") is not None
            else "—"
        )
        rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(r.label)}</strong> {champ}<div class='sub'>{html.escape(r.checkpoint_id)}</div></td>"
            f"<td><code>{html.escape(r.policy_family)}</code></td>"
            f"<td class='num {bsk_cls}'><strong>{r.rw_basket.passed}/{r.rw_basket.total}</strong> ({r.rw_basket.rate_pct:.1f}%)<div class='sub'>{r.rw_retreat.passed}/{r.rw_retreat.total} ({r.rw_retreat.rate_pct:.1f}%) +retreat</div></td>"
            f"<td class='num'>{r.strict1050.passed}/{r.strict1050.total} ({r.strict1050.rate_pct:.1f}%)</td>"
            f"<td class='num'>{r.rw_basket.nominal}/{r.rw_basket.random}</td>"
            f"<td class='num'>{r.stages.get('pickup', '—')} / {r.stages.get('handover', '—')}</td>"
            f"<td class='num'>{html.escape(_fmt_draws(r.exposure_draws, r.exposure_passes))}</td>"
            f"<td class='num'>{html.escape(_fmt_lat(r))}</td>"
            f"<td class='num'>{html.escape(smooth_txt)}</td>"
            f"<td class='num'>{html.escape(vram_txt)}</td>"
            f"<td class='num'>{int(r.guards.get('torque_guard', 0))} / {int(r.guards.get('distractor_contact', 0))}</td>"
            "</tr>"
        )

    within_txt = f"{within_budget_count} / {len(measured_lat)}" if measured_lat else "—"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SO-101 Eval Studio v3 — Snapshot</title>
<style>
  :root {{ color-scheme: light dark; --bg: #0f172a; --card: #1e293b; --border: #334155; --fg: #f8fafc; --muted: #94a3b8; --accent: #38bdf8; --good: #4ade80; --mid: #facc15; --low: #f87171; }}
  @media (prefers-color-scheme: light) {{ :root {{ --bg: #f8fafc; --card: #ffffff; --border: #e2e8f0; --fg: #0f172a; --muted: #64748b; --accent: #0284c7; --good: #15803d; --mid: #a16207; --low: #b91c1c; }} }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 24px; background: var(--bg); color: var(--fg); }}
  .wrap {{ max-width: 1320px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; }}
  .meta {{ color: var(--muted); font-size: 13px; margin-bottom: 20px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .card .k {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .card .v {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  .tbl-wrap {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
  th {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  td.num, th.num {{ text-align: right; }}
  .sub {{ font-size: 11px; color: var(--muted); }}
  .pill {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 10px; font-weight: 600; margin-left: 6px; }}
  .champ {{ background: rgba(56, 189, 248, 0.2); color: var(--accent); }}
  .good {{ color: var(--good); }} .mid {{ color: var(--mid); }} .low {{ color: var(--low); }}
  footer {{ margin-top: 16px; color: var(--muted); font-size: 12px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>SO-101 Data Factory — Eval Studio v3.1 Snapshot</h1>
  <div class="meta">Generated {html.escape(ts)} · Simulation Only · Read-Only Snapshot · Sources: <code>{html.escape(runs_dirs)}</code></div>
  <div class="cards">
    <div class="card"><div class="k">Locked40 Runs</div><div class="v">{len(locked_runs)}</div></div>
    <div class="card"><div class="k">Best Task Completion (Basket)</div><div class="v good">{best_bsk}/40</div></div>
    <div class="card"><div class="k">Within 400 ms Budget</div><div class="v">{html.escape(within_txt)}</div></div>
    <div class="card"><div class="k">Chunk Budget (H=8)</div><div class="v">400 ms</div></div>
  </div>
  <div class="tbl-wrap">
    <table>
      <thead><tr>
        <th>Model / Checkpoint</th><th>Family</th><th class="num">Task Completion (RW1650 Basket)</th>
        <th class="num">Strict1050</th><th class="num">Nom / Rnd (Basket)</th>
        <th class="num">Pick / HO</th><th class="num">Exposure</th>
        <th class="num">Policy Latency</th><th class="num">Smoothness</th>
        <th class="num">Eval VRAM (w/ Sim)</th><th class="num">Torque / Dist</th>
      </tr></thead>
      <tbody>{''.join(rows_html) or '<tr><td colspan="11">No runs loaded.</td></tr>'}</tbody>
    </table>
  </div>
  <footer>Videos dir: <code>{html.escape(videos_dirs or 'none')}</code> · Policy-only latency (zero simulator FPS metrics).</footer>
</div>
</body>
</html>
"""
