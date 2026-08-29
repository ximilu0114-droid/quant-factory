"""Standalone, dependency-free HTML evidence report for one M6 family run."""

from __future__ import annotations

import html
import math
from collections.abc import Mapping, Sequence


def _escape(value: object) -> str:
    return html.escape(str(value if value is not None else "—"), quote=True)


def _metric(value: object, *, percent: bool = False) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "—"
    number = float(value)
    if not math.isfinite(number):
        return "—"
    return f"{number * 100:.2f}%" if percent else f"{number:.4f}"


def _candidate_color(index: int) -> str:
    palette = (
        "#12d8c4",
        "#56a8ff",
        "#ffb84d",
        "#d58cff",
        "#ff6f91",
        "#8bd450",
        "#f37735",
        "#4dd0e1",
        "#c7a0ff",
        "#ffd166",
        "#72e0a5",
        "#ff8fa3",
    )
    return palette[index % len(palette)]


def _svg_path(values: Sequence[float], *, low: float, high: float) -> str:
    left, top, width, height = 72.0, 24.0, 896.0, 270.0
    span = high - low or 1.0
    count = max(1, len(values) - 1)
    points = []
    for index, value in enumerate(values):
        x = left + width * index / count
        y = top + height * (high - value) / span
        points.append(f"{x:.2f},{y:.2f}")
    return "M " + " L ".join(points)


def _curve_chart(
    stage: str,
    traces: Mapping[str, Mapping[str, object]],
    catalog: Mapping[str, Mapping[str, object]],
    recommended: str | None,
) -> str:
    available: list[tuple[str, Mapping[str, object]]] = []
    for candidate_id, stages in traces.items():
        trace = stages.get(stage)
        if isinstance(trace, Mapping):
            available.append((candidate_id, trace))
    if not available:
        return '<div class="empty">本阶段没有可用曲线（候选可能在评估前失败或未运行）。</div>'

    all_values: list[float] = []
    for _candidate_id, trace in available:
        for key in ("portfolio_nav", "benchmark_nav"):
            raw = trace.get(key)
            if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                all_values.extend(
                    float(value)
                    for value in raw
                    if isinstance(value, (int, float)) and math.isfinite(float(value))
                )
    if not all_values:
        return '<div class="empty">曲线数据为空。</div>'
    raw_low, raw_high = min(all_values), max(all_values)
    padding = max((raw_high - raw_low) * 0.08, 0.01)
    low, high = raw_low - padding, raw_high + padding

    grid: list[str] = []
    for index in range(5):
        y = 24 + 270 * index / 4
        value = high - (high - low) * index / 4
        grid.append(
            f'<line x1="72" y1="{y:.2f}" x2="968" y2="{y:.2f}" class="grid"/>'
            f'<text x="62" y="{y + 4:.2f}" text-anchor="end">{value:.2f}</text>'
        )

    lines: list[str] = []
    legend: list[str] = []
    first_trace = available[0][1]
    benchmark_values = first_trace.get("benchmark_nav")
    if isinstance(benchmark_values, Sequence) and not isinstance(benchmark_values, (str, bytes)):
        benchmark = [float(value) for value in benchmark_values]
        lines.append(
            f'<path d="{_svg_path(benchmark, low=low, high=high)}" ' 'class="curve benchmark"/>'
        )
        legend.append('<span><i style="background:#8794a6"></i>基准指数</span>')

    for index, (candidate_id, trace) in enumerate(available):
        raw_values = trace.get("portfolio_nav")
        if not isinstance(raw_values, Sequence) or isinstance(raw_values, (str, bytes)):
            continue
        values = [float(value) for value in raw_values]
        color = _candidate_color(index)
        selected = candidate_id == recommended
        class_name = "curve selected" if selected else "curve"
        lines.append(
            f'<path d="{_svg_path(values, low=low, high=high)}" class="{class_name}" '
            f'style="stroke:{color}"/>'
        )
        info = catalog.get(candidate_id, {})
        label = str(info.get("display_name") or candidate_id[:12])
        suffix = " · 推荐" if selected else ""
        legend.append(f'<span><i style="background:{color}"></i>{_escape(label + suffix)}</span>')

    dates = first_trace.get("dates")
    start_label = "—"
    end_label = "—"
    if isinstance(dates, Sequence) and not isinstance(dates, (str, bytes)) and dates:
        start_label, end_label = str(dates[0]), str(dates[-1])
    svg = (
        '<svg viewBox="0 0 1000 330" role="img" '
        f'aria-label="{_escape(stage)} normalized equity curves">'
        + "".join(grid)
        + "".join(lines)
        + f'<text x="72" y="320">{_escape(start_label)}</text>'
        + f'<text x="968" y="320" text-anchor="end">{_escape(end_label)}</text>'
        + "</svg>"
    )
    return svg + '<div class="legend">' + "".join(legend) + "</div>"


def render_m6_html_report(
    *,
    result: Mapping[str, object],
    candidate_catalog: Mapping[str, Mapping[str, object]],
    traces: Mapping[str, Mapping[str, object]],
    run_manifest: Mapping[str, object],
    blockers: Sequence[str],
) -> str:
    """Render a complete M6 comparison report without external assets or scripts."""
    recommended = result.get("recommended_candidate_id")
    recommended_id = recommended if isinstance(recommended, str) else None
    recommended_info = candidate_catalog.get(recommended_id or "", {})
    recommendation = (
        f"{recommended_info.get('display_name', recommended_id[:12])} · {recommended_id[:12]}"
        if recommended_id
        else "没有候选通过显式硬约束"
    )
    objective = run_manifest.get("objective")
    objective_text = "—"
    if isinstance(objective, Mapping):
        objective_text = f"{objective.get('metric', '—')} / {objective.get('direction', '—')}"

    outcomes = result.get("outcomes")
    rows: list[str] = []
    if isinstance(outcomes, Sequence) and not isinstance(outcomes, (str, bytes)):
        for raw in outcomes:
            if not isinstance(raw, Mapping):
                continue
            candidate_id = str(raw.get("candidate_id") or "")
            info = candidate_catalog.get(candidate_id, {})
            train = (
                raw.get("train_metrics") if isinstance(raw.get("train_metrics"), Mapping) else {}
            )
            valid = (
                raw.get("validation_metrics")
                if isinstance(raw.get("validation_metrics"), Mapping)
                else {}
            )
            parameters = info.get("parameters")
            parameter_text = "固定代码" if not parameters else str(parameters)
            failure = raw.get("failed_constraints")
            if isinstance(failure, Sequence) and not isinstance(failure, (str, bytes)):
                failure_text = ", ".join(str(item) for item in failure)
            else:
                failure_text = ""
            failure_text = failure_text or str(raw.get("reason_code") or "—")
            selected = " selected-row" if candidate_id == recommended_id else ""
            rows.append(
                f'<tr class="{selected}">'
                f'<td><strong>{_escape(info.get("display_name") or candidate_id[:12])}</strong>'
                f"<small>{_escape(candidate_id)}</small></td>"
                f"<td>{_escape(parameter_text)}</td>"
                f'<td>{_escape(raw.get("status"))}</td>'
                f'<td>{_metric(raw.get("objective_value"))}</td>'
                f'<td>{_metric(train.get("total_return"), percent=True)}</td>'
                f'<td>{_metric(valid.get("total_return"), percent=True)}</td>'
                f'<td>{_metric(valid.get("sharpe"))}</td>'
                f'<td>{_metric(valid.get("max_drawdown"), percent=True)}</td>'
                f"<td>{_escape(failure_text)}</td>"
                "</tr>"
            )

    blocker_items = "".join(f"<li>{_escape(item)}</li>" for item in blockers)
    train_chart = _curve_chart("train", traces, candidate_catalog, recommended_id)
    validation_chart = _curve_chart("validation", traces, candidate_catalog, recommended_id)
    family_id = str(result.get("family_id") or "")
    result_hash = str(result.get("result_hash") or "")
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>QuantFactory M6 候选对比报告</title>
<style>
:root{{--bg:#08131c;--panel:#0e1c27;--line:#203443;--text:#e5edf3;--muted:#91a0ae;--teal:#12d8c4;--warn:#ffb84d}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--text);font:14px/1.55 system-ui,-apple-system,sans-serif}}
main{{max-width:1240px;margin:auto;padding:36px 24px 64px}} h1{{font-size:30px;margin:6px 0}} h2{{font-size:18px;margin:0 0 16px}}
.kicker{{color:var(--teal);font:600 12px ui-monospace,monospace;letter-spacing:.14em}} .muted,small{{color:var(--muted)}} small{{display:block;font:10px ui-monospace,monospace;overflow-wrap:anywhere}}
.warning{{border:1px solid #715a2f;background:#211d15;color:#ffd68c;padding:14px 16px;margin:22px 0}}
.grid3{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:18px 0}} .card{{background:var(--panel);border:1px solid var(--line);padding:18px;margin:14px 0}}
.label{{color:var(--muted);font-size:11px;text-transform:uppercase}} .value{{font-size:17px;font-weight:650;margin-top:4px;overflow-wrap:anywhere}}
svg{{width:100%;height:auto;background:#091720;border:1px solid var(--line)}} svg text{{fill:#78909f;font-size:11px}} .grid{{stroke:#1c303e;stroke-width:1}}
.curve{{fill:none;stroke-width:2;opacity:.76}} .curve.selected{{stroke-width:4;opacity:1}} .curve.benchmark{{stroke:#8794a6;stroke-width:2;stroke-dasharray:8 6}}
.legend{{display:flex;flex-wrap:wrap;gap:8px 18px;margin-top:10px;color:var(--muted);font-size:12px}} .legend i{{display:inline-block;width:18px;height:3px;margin:0 7px 3px 0}}
.table-wrap{{overflow:auto}} table{{border-collapse:collapse;width:100%;min-width:1100px}} th,td{{border-bottom:1px solid var(--line);padding:10px;text-align:left;vertical-align:top}} th{{color:var(--muted);font-size:11px}} .selected-row{{background:#0c2b2a}}
.empty{{color:var(--muted);padding:44px;text-align:center;border:1px dashed var(--line)}} code{{font-family:ui-monospace,monospace;color:#b9c8d4}} ul{{margin-bottom:0}}
@media(max-width:760px){{.grid3{{grid-template-columns:1fr}} main{{padding:24px 14px}}}}
</style></head><body><main>
<div class="kicker">QUANTFACTORY · M6 · EXPERIMENTAL</div><h1>候选家族对比报告</h1>
<p class="muted">训练集与验证集净值均从 1.0 归一化；报告不包含、也没有访问 Locked OOS。</p>
<div class="warning"><strong>运行内推荐，不是晋级结论。</strong> 推荐只表示候选在本次显式目标与硬约束下排名最高；仍需 M7 反过拟合验证和人工冻结。</div>
<section class="grid3">
<div class="card"><div class="label">推荐候选</div><div class="value">{_escape(recommendation)}</div></div>
<div class="card"><div class="label">目标</div><div class="value">{_escape(objective_text)}</div></div>
<div class="card"><div class="label">运行状态</div><div class="value">{_escape(result.get("status"))}</div></div>
</section>
<section class="card"><h2>验证集收益曲线</h2>{validation_chart}</section>
<section class="card"><h2>训练集收益曲线</h2>{train_chart}</section>
<section class="card"><h2>候选指标与约束结果</h2><div class="table-wrap"><table><thead><tr>
<th>候选</th><th>参数</th><th>状态</th><th>目标值</th><th>训练收益</th><th>验证收益</th><th>验证 Sharpe</th><th>验证最大回撤</th><th>未通过原因</th>
</tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>
<section class="card"><h2>证据身份</h2><p>family_id<br><code>{_escape(family_id)}</code></p><p>result_hash<br><code>{_escape(result_hash)}</code></p><p>stopped_reason<br><code>{_escape(result.get("stopped_reason"))}</code></p></section>
<section class="card"><h2>研究阻断项</h2><ul>{blocker_items}</ul></section>
</main></body></html>"""


__all__ = ["render_m6_html_report"]
