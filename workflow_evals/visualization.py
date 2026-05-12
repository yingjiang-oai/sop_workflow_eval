from __future__ import annotations

import csv
import html
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


MODEL_ORDER = (
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.4-nano",
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-4.1",
    "gpt-4.1-mini",
)
EFFORT_ORDER = ("none", "low", "medium", "high", "xhigh")
WINDOW_OPTIONS = (3, 5, 7, 9, 11, 13)


@dataclass(frozen=True)
class EvalPoint:
    series_key: str
    label: str
    family: str
    model: str
    reasoning_effort: str
    depth: int
    graph_node_count: float | None
    runs: int
    completed_runs: int
    pass_count: int
    error_count: int
    unavailable_count: int
    pass_rate: float | None
    median_correct_prefix_len: float | None
    p95_correct_prefix_len: float | None
    prefix_ratio: float | None
    most_common_divergence_type: str | None


@dataclass(frozen=True)
class SeriesSummary:
    series_key: str
    label: str
    family: str
    model: str
    reasoning_effort: str
    overall_pass_rate: float | None
    pass_count: int
    completed_runs: int
    error_count: int
    first_failure_depth: int | None
    clean_through_depth: int | None
    terminal_depth: int | None
    terminal_depth_pass_count: int | None
    terminal_depth_completed_runs: int | None
    common_divergence_type: str | None


@dataclass
class _Aggregate:
    workflow_family: str = ""
    tool_count: int = 0
    model: str = ""
    reasoning_effort: str = ""
    depth: int = 0
    graph_node_total: float = 0.0
    graph_node_weight: int = 0
    runs: int = 0
    completed_runs: int = 0
    pass_count: int = 0
    error_count: int = 0
    unavailable_count: int = 0
    prefix_total: float = 0.0
    prefix_weight: int = 0
    p95_total: float = 0.0
    p95_weight: int = 0
    divergence_counts: Counter[str] | None = None


def load_summary_csvs(paths: list[Path], max_depth: int | None = None) -> list[EvalPoint]:
    aggregates: dict[tuple[str, str, int], _Aggregate] = {}

    for path in paths:
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                model = row["model"]
                effort = row["reasoning_effort"]
                depth = _int(row.get("depth"))
                if max_depth is not None and depth > max_depth:
                    continue
                key = (model, effort, depth)
                aggregate = aggregates.setdefault(key, _Aggregate())
                if aggregate.divergence_counts is None:
                    aggregate.divergence_counts = Counter()
                aggregate.workflow_family = row.get("workflow_family", aggregate.workflow_family)
                aggregate.tool_count = _int(row.get("tool_count")) or aggregate.tool_count
                aggregate.model = model
                aggregate.reasoning_effort = effort
                aggregate.depth = depth
                aggregate.runs += _int(row.get("runs"))
                aggregate.completed_runs += _int(row.get("completed_runs"))
                aggregate.pass_count += _int(row.get("pass_count"))
                aggregate.error_count += _int(row.get("error_count"))
                aggregate.unavailable_count += _int(row.get("unavailable_count"))

                completed_runs = _int(row.get("completed_runs"))
                graph_node_count = _float(row.get("graph_node_count"))
                if graph_node_count is not None:
                    weight = max(completed_runs, 1)
                    aggregate.graph_node_total += graph_node_count * weight
                    aggregate.graph_node_weight += weight

                median_prefix = _float(row.get("median_correct_prefix_len"))
                if median_prefix is not None and completed_runs > 0:
                    aggregate.prefix_total += median_prefix * completed_runs
                    aggregate.prefix_weight += completed_runs

                p95_prefix = _float(row.get("p95_correct_prefix_len"))
                if p95_prefix is not None and completed_runs > 0:
                    aggregate.p95_total += p95_prefix * completed_runs
                    aggregate.p95_weight += completed_runs

                divergence = row.get("most_common_divergence_type", "").strip()
                if divergence:
                    aggregate.divergence_counts[divergence] += max(completed_runs - _int(row.get("pass_count")), 1)

    return sorted(
        (_point_from_aggregate(aggregate) for aggregate in aggregates.values()),
        key=lambda point: (_series_sort_key(point.model, point.reasoning_effort), point.depth),
    )


def compute_rolling_pass_rates(points: list[EvalPoint], window_depths: int) -> dict[str, list[dict[str, Any]]]:
    _validate_window(window_depths)
    by_series: dict[str, list[EvalPoint]] = defaultdict(list)
    for point in points:
        by_series[point.series_key].append(point)

    half_window = window_depths // 2
    result: dict[str, list[dict[str, Any]]] = {}
    for series_key, series_points in by_series.items():
        ordered = sorted(series_points, key=lambda point: point.depth)
        smoothed_points: list[dict[str, Any]] = []
        for index, point in enumerate(ordered):
            window = ordered[max(0, index - half_window) : index + half_window + 1]
            completed_runs = sum(item.completed_runs for item in window)
            pass_count = sum(item.pass_count for item in window)
            smoothed = (pass_count / completed_runs) if completed_runs else None
            smoothed_points.append(
                {
                    "depth": point.depth,
                    "smoothed_pass_rate": smoothed,
                    "window_pass_count": pass_count,
                    "window_completed_runs": completed_runs,
                }
            )
        result[series_key] = smoothed_points
    return result


def build_series_summaries(points: list[EvalPoint]) -> list[SeriesSummary]:
    by_series: dict[str, list[EvalPoint]] = defaultdict(list)
    for point in points:
        by_series[point.series_key].append(point)

    summaries = []
    for series_key, series_points in by_series.items():
        ordered = sorted(series_points, key=lambda point: point.depth)
        first = ordered[0]
        pass_count = sum(point.pass_count for point in ordered)
        completed_runs = sum(point.completed_runs for point in ordered)
        error_count = sum(point.error_count for point in ordered)
        first_failure = next(
            (
                point.depth
                for point in ordered
                if point.completed_runs > 0 and point.pass_count < point.completed_runs
            ),
            None,
        )
        clean_through = _clean_through_depth(ordered)
        terminal = ordered[-1]
        divergence_counts = Counter(
            point.most_common_divergence_type
            for point in ordered
            if point.most_common_divergence_type
        )
        summaries.append(
            SeriesSummary(
                series_key=series_key,
                label=first.label,
                family=first.family,
                model=first.model,
                reasoning_effort=first.reasoning_effort,
                overall_pass_rate=(pass_count / completed_runs) if completed_runs else None,
                pass_count=pass_count,
                completed_runs=completed_runs,
                error_count=error_count,
                first_failure_depth=first_failure,
                clean_through_depth=clean_through,
                terminal_depth=terminal.depth,
                terminal_depth_pass_count=terminal.pass_count,
                terminal_depth_completed_runs=terminal.completed_runs,
                common_divergence_type=divergence_counts.most_common(1)[0][0] if divergence_counts else None,
            )
        )

    return sorted(
        summaries,
        key=lambda summary: _series_sort_key(summary.model, summary.reasoning_effort),
    )


def build_visualization_payload(points: list[EvalPoint], default_window_depths: int) -> dict[str, Any]:
    _validate_window(default_window_depths)
    depths = sorted({point.depth for point in points})
    if not depths:
        raise ValueError("No summary rows remain after applying visualization filters.")
    return {
        "points": [asdict(point) for point in points],
        "seriesSummaries": [asdict(summary) for summary in build_series_summaries(points)],
        "rollingPassRates": compute_rolling_pass_rates(points, default_window_depths),
        "windowOptions": list(WINDOW_OPTIONS),
        "defaultWindowDepths": default_window_depths,
        "depths": depths,
        "terminalDepth": max(depths),
        "families": sorted({point.family for point in points}, key=_family_sort_key),
    }


def write_html_report(
    *,
    summary_csvs: list[Path],
    output_path: Path,
    window_depths: int = 9,
    title: str = "Sequential Workflow Reliability vs Executed Steps",
    max_depth: int | None = None,
) -> None:
    points = load_summary_csvs(summary_csvs, max_depth=max_depth)
    payload = build_visualization_payload(points, window_depths)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_html(payload=payload, title=title), encoding="utf-8")


def render_html(*, payload: dict[str, Any], title: str) -> str:
    safe_json = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    return (
        HTML_TEMPLATE.replace("__TITLE__", html.escape(title))
        .replace("__DATA__", safe_json)
        .replace("__DEFAULT_WINDOW__", str(payload["defaultWindowDepths"]))
    )


def _point_from_aggregate(aggregate: _Aggregate) -> EvalPoint:
    graph_node_count = (
        aggregate.graph_node_total / aggregate.graph_node_weight
        if aggregate.graph_node_weight
        else None
    )
    median_prefix = (
        aggregate.prefix_total / aggregate.prefix_weight
        if aggregate.prefix_weight
        else None
    )
    p95_prefix = (
        aggregate.p95_total / aggregate.p95_weight
        if aggregate.p95_weight
        else None
    )
    divergence = None
    if aggregate.divergence_counts:
        divergence = aggregate.divergence_counts.most_common(1)[0][0]
    pass_rate = (
        aggregate.pass_count / aggregate.completed_runs
        if aggregate.completed_runs
        else None
    )
    prefix_ratio = (
        median_prefix / aggregate.depth
        if median_prefix is not None and aggregate.depth
        else None
    )
    return EvalPoint(
        series_key=_series_key(aggregate.model, aggregate.reasoning_effort),
        label=_series_label(aggregate.model, aggregate.reasoning_effort),
        family=_model_family(aggregate.model),
        model=aggregate.model,
        reasoning_effort=aggregate.reasoning_effort,
        depth=aggregate.depth,
        graph_node_count=graph_node_count,
        runs=aggregate.runs,
        completed_runs=aggregate.completed_runs,
        pass_count=aggregate.pass_count,
        error_count=aggregate.error_count,
        unavailable_count=aggregate.unavailable_count,
        pass_rate=pass_rate,
        median_correct_prefix_len=median_prefix,
        p95_correct_prefix_len=p95_prefix,
        prefix_ratio=prefix_ratio,
        most_common_divergence_type=divergence,
    )


def _clean_through_depth(points: list[EvalPoint]) -> int | None:
    if not points:
        return None
    ordered = sorted(points, key=lambda point: point.depth)
    step = _depth_step([point.depth for point in ordered])
    expected_depth = ordered[0].depth
    clean_depth = None
    for point in ordered:
        if point.depth != expected_depth:
            break
        if point.completed_runs <= 0 or point.pass_count < point.completed_runs:
            break
        clean_depth = point.depth
        expected_depth += step
    return clean_depth


def _depth_step(depths: list[int]) -> int:
    ordered = sorted(set(depths))
    diffs = [
        right - left
        for left, right in zip(ordered, ordered[1:])
        if right > left
    ]
    return min(diffs) if diffs else 5


def _series_key(model: str, effort: str) -> str:
    return f"{model}::{effort}"


def _series_label(model: str, effort: str) -> str:
    return f"{model} / {effort}"


def _model_family(model: str) -> str:
    if model.startswith("gpt-5.4-nano"):
        return "gpt-5.4-nano"
    if model.startswith("gpt-5.4-mini"):
        return "gpt-5.4-mini"
    if model.startswith("gpt-5.4"):
        return "gpt-5.4"
    if model.startswith("gpt-4o"):
        return "gpt-4o"
    if model.startswith("gpt-4.1"):
        return "gpt-4.1"
    return model


def _series_sort_key(model: str, effort: str) -> tuple[int, int, str, str]:
    model_rank = MODEL_ORDER.index(model) if model in MODEL_ORDER else len(MODEL_ORDER)
    effort_rank = EFFORT_ORDER.index(effort) if effort in EFFORT_ORDER else len(EFFORT_ORDER)
    return (model_rank, effort_rank, model, effort)


def _family_sort_key(family: str) -> tuple[int, str]:
    family_order = ("gpt-5.4", "gpt-5.4-mini", "gpt-5.4-nano", "gpt-4o", "gpt-4.1")
    rank = family_order.index(family) if family in family_order else len(family_order)
    return (rank, family)


def _validate_window(window_depths: int) -> None:
    if window_depths not in WINDOW_OPTIONS:
        raise ValueError(f"window_depths must be one of {WINDOW_OPTIONS}")


def _int(value: str | None) -> int:
    if value is None or value == "":
        return 0
    return int(float(value))


def _float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>__TITLE__</title>
    <style>
      :root {
        color-scheme: light;
        --bg: #f6f7f9;
        --panel: #ffffff;
        --border: #d8dee8;
        --text: #162033;
        --muted: #5f6b7a;
        --accent: #1f6feb;
        --shadow: 0 8px 24px rgba(22, 32, 51, 0.08);
      }

      * { box-sizing: border-box; }

      body {
        margin: 0;
        background: var(--bg);
        color: var(--text);
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      }

      .page {
        max-width: 1440px;
        margin: 0 auto;
        padding: 24px;
      }

      header {
        display: flex;
        justify-content: space-between;
        gap: 24px;
        align-items: flex-start;
        margin-bottom: 18px;
      }

      h1 {
        margin: 0 0 6px;
        font-size: 28px;
        line-height: 1.15;
      }

      .subtitle {
        margin: 0;
        color: var(--muted);
        font-size: 14px;
      }

      .controls {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        align-items: center;
        justify-content: flex-end;
      }

      .control {
        display: flex;
        gap: 8px;
        align-items: center;
        min-height: 36px;
        padding: 8px 10px;
        background: var(--panel);
        border: 1px solid var(--border);
        border-radius: 8px;
        box-shadow: var(--shadow);
        font-size: 13px;
      }

      select, button {
        font: inherit;
      }

      select {
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 4px 8px;
        background: #ffffff;
      }

      button {
        border: 1px solid var(--border);
        background: #ffffff;
        border-radius: 6px;
        padding: 5px 8px;
        cursor: pointer;
      }

      .layout {
        display: grid;
        grid-template-columns: minmax(0, 1fr);
        gap: 16px;
      }

      .panel {
        background: var(--panel);
        border: 1px solid var(--border);
        border-radius: 8px;
        box-shadow: var(--shadow);
        overflow: hidden;
      }

      .panel-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        padding: 14px 16px;
        border-bottom: 1px solid var(--border);
      }

      .panel-title {
        margin: 0;
        font-size: 16px;
      }

      .panel-note {
        color: var(--muted);
        font-size: 12px;
      }

      .chart-wrap {
        position: relative;
        padding: 10px 14px 14px;
      }

      svg {
        display: block;
        width: 100%;
        height: auto;
      }

      .axis text {
        fill: var(--muted);
        font-size: 12px;
      }

      .axis line, .axis path, .grid-line {
        stroke: #dfe5ee;
        stroke-width: 1;
      }

      .series-line {
        fill: none;
        stroke-width: 2.3;
      }

      .raw-dot {
        cursor: crosshair;
        stroke: #ffffff;
        stroke-width: 1.4;
      }

      .raw-dot.error {
        stroke: #b45309;
        stroke-width: 2.5;
      }

      .legend {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
        gap: 8px;
        padding: 14px 16px;
        border-top: 1px solid var(--border);
      }

      .legend-item {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 13px;
        color: var(--text);
      }

      .swatch {
        width: 12px;
        height: 12px;
        border-radius: 50%;
        flex: 0 0 auto;
      }

      .tooltip {
        position: fixed;
        pointer-events: none;
        z-index: 10;
        max-width: 280px;
        padding: 10px 12px;
        background: #101828;
        color: #ffffff;
        border-radius: 8px;
        box-shadow: 0 10px 26px rgba(0, 0, 0, 0.22);
        font-size: 12px;
        line-height: 1.45;
        opacity: 0;
        transform: translate(-50%, calc(-100% - 12px));
      }

      .tooltip strong {
        display: block;
        margin-bottom: 4px;
        font-size: 13px;
      }

      .heatmap-wrap, .table-wrap {
        overflow: auto;
        padding: 14px 16px 16px;
      }

      .heatmap {
        display: grid;
        grid-template-columns: 190px repeat(var(--depth-count), 32px);
        gap: 4px;
        min-width: max-content;
        align-items: center;
      }

      .heat-cell, .heat-label, .heat-depth {
        min-height: 28px;
        border-radius: 6px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 11px;
      }

      .heat-label {
        justify-content: flex-start;
        padding: 0 8px;
        font-weight: 650;
        background: #f4f6f9;
        color: var(--text);
      }

      .heat-depth {
        color: var(--muted);
        font-weight: 650;
      }

      .heat-cell {
        color: #122033;
        border: 1px solid rgba(0, 0, 0, 0.05);
      }

      table {
        width: 100%;
        border-collapse: collapse;
        font-size: 13px;
        min-width: 900px;
      }

      th, td {
        padding: 9px 10px;
        border-bottom: 1px solid var(--border);
        text-align: right;
        white-space: nowrap;
      }

      th:first-child, td:first-child,
      th:nth-child(2), td:nth-child(2) {
        text-align: left;
      }

      th {
        color: var(--muted);
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        background: #f7f9fc;
      }

      @media (max-width: 800px) {
        .page { padding: 16px; }
        header { display: block; }
        .controls { justify-content: flex-start; margin-top: 14px; }
      }
    </style>
  </head>
  <body>
    <script id="eval-data" type="application/json">__DATA__</script>
    <div class="page">
      <header>
        <div>
          <h1>__TITLE__</h1>
          <p class="subtitle" id="subtitle"></p>
        </div>
        <div class="controls">
          <label class="control">Family <select id="family-filter"></select></label>
          <label class="control">Smoothing <select id="window-select"></select></label>
          <label class="control"><input id="raw-toggle" type="checkbox" checked /> raw dots</label>
          <button id="select-all" type="button">Select all</button>
          <button id="select-none" type="button">Select none</button>
        </div>
      </header>

      <main class="layout">
        <section class="panel">
          <div class="panel-header">
            <h2 class="panel-title">Exact ordered execution reliability</h2>
            <span class="panel-note">Smoothed line + raw pass-rate dots</span>
          </div>
          <div class="chart-wrap">
            <svg id="main-chart" viewBox="0 0 1060 460" role="img"></svg>
            <div id="tooltip" class="tooltip"></div>
          </div>
          <div id="legend" class="legend"></div>
        </section>

        <section class="panel">
          <div class="panel-header">
            <h2 class="panel-title">Raw pass-count heatmap</h2>
            <span class="panel-note">Each cell is pass_count / completed_runs</span>
          </div>
          <div class="heatmap-wrap">
            <div id="heatmap" class="heatmap"></div>
          </div>
        </section>

        <section class="panel">
          <div class="panel-header">
            <h2 class="panel-title">Series summary</h2>
            <span class="panel-note">Errors are tracked separately from model failures</span>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Effort</th>
                  <th>Overall pass</th>
                  <th>Errors</th>
                  <th>First failure</th>
                  <th>Clean through</th>
                  <th id="terminal-depth-header">Max depth</th>
                  <th>Common divergence</th>
                </tr>
              </thead>
              <tbody id="summary-body"></tbody>
            </table>
          </div>
        </section>
      </main>
    </div>

    <script>
      const data = JSON.parse(document.getElementById("eval-data").textContent);
      const points = data.points;
      const summaries = data.seriesSummaries;
      const depths = data.depths;
      const seriesKeys = summaries.map((item) => item.series_key);
      const colorBySeries = new Map();
      const palette = [
        "#1f6feb", "#0e8f68", "#c2410c", "#7c3aed", "#b42318",
        "#0f766e", "#a16207", "#2563eb", "#475569", "#be123c",
        "#15803d", "#0369a1", "#b45309", "#4f46e5", "#64748b",
        "#dc2626", "#0891b2", "#65a30d", "#9333ea"
      ];
      seriesKeys.forEach((key, index) => colorBySeries.set(key, palette[index % palette.length]));

      const state = {
        selected: new Set(seriesKeys),
        family: "all",
        windowDepths: data.defaultWindowDepths,
        showRaw: true,
      };

      const mainChart = document.getElementById("main-chart");
      const legend = document.getElementById("legend");
      const heatmap = document.getElementById("heatmap");
      const tooltip = document.getElementById("tooltip");
      const summaryBody = document.getElementById("summary-body");
      const familyFilter = document.getElementById("family-filter");
      const windowSelect = document.getElementById("window-select");
      const rawToggle = document.getElementById("raw-toggle");

      document.getElementById("subtitle").textContent =
        `${summaries.length} model-effort series, ${Math.min(...depths)}-${Math.max(...depths)} executed steps`;
      document.getElementById("terminal-depth-header").textContent = `Depth ${data.terminalDepth}`;

      function initControls() {
        familyFilter.innerHTML = [`<option value="all">All families</option>`]
          .concat(data.families.map((family) => `<option value="${escapeHtml(family)}">${escapeHtml(family)}</option>`))
          .join("");
        familyFilter.addEventListener("change", () => {
          state.family = familyFilter.value;
          render();
        });

        windowSelect.innerHTML = data.windowOptions
          .map((value) => `<option value="${value}" ${value === data.defaultWindowDepths ? "selected" : ""}>${value} depths</option>`)
          .join("");
        windowSelect.addEventListener("change", () => {
          state.windowDepths = Number(windowSelect.value);
          render();
        });

        rawToggle.addEventListener("change", () => {
          state.showRaw = rawToggle.checked;
          renderCharts();
        });

        document.getElementById("select-all").addEventListener("click", () => {
          visibleSummaries().forEach((summary) => state.selected.add(summary.series_key));
          render();
        });
        document.getElementById("select-none").addEventListener("click", () => {
          visibleSummaries().forEach((summary) => state.selected.delete(summary.series_key));
          render();
        });
      }

      function visibleSummaries() {
        return summaries.filter((summary) => state.family === "all" || summary.family === state.family);
      }

      function activeSummaries() {
        return visibleSummaries().filter((summary) => state.selected.has(summary.series_key));
      }

      function render() {
        renderLegend();
        renderCharts();
        renderHeatmap();
        renderTable();
      }

      function renderLegend() {
        legend.innerHTML = visibleSummaries().map((summary) => {
          const checked = state.selected.has(summary.series_key) ? "checked" : "";
          return `<label class="legend-item">
            <input type="checkbox" data-series="${escapeHtml(summary.series_key)}" ${checked} />
            <span class="swatch" style="background:${colorBySeries.get(summary.series_key)}"></span>
            <span>${escapeHtml(summary.label)}</span>
          </label>`;
        }).join("");
        legend.querySelectorAll("input[data-series]").forEach((input) => {
          input.addEventListener("change", () => {
            if (input.checked) {
              state.selected.add(input.dataset.series);
            } else {
              state.selected.delete(input.dataset.series);
            }
            renderCharts();
            renderHeatmap();
            renderTable();
          });
        });
      }

      function renderCharts() {
        renderReliabilityChart();
      }

      function renderReliabilityChart() {
        const width = 1060;
        const height = 460;
        const margin = { left: 64, right: 28, top: 24, bottom: 54 };
        const x = scale(Math.min(...depths), Math.max(...depths), margin.left, width - margin.right);
        const y = scale(0, 1, height - margin.bottom, margin.top);
        const groups = groupPoints();
        mainChart.innerHTML = axisMarkup(width, height, margin, x, y, "Smoothed exact-pass rate");

        activeSummaries().forEach((summary) => {
          const raw = groups.get(summary.series_key) || [];
          const rolling = rollingFor(raw, state.windowDepths);
          const path = linePath(rolling, x, (point) => y(point.smoothed_pass_rate));
          if (path) {
            mainChart.insertAdjacentHTML("beforeend", `<path class="series-line" d="${path}" stroke="${colorBySeries.get(summary.series_key)}"></path>`);
          }
          if (state.showRaw) {
            raw.forEach((point) => {
              if (point.pass_rate === null) return;
              const dotClass = point.error_count > 0 ? "raw-dot error" : "raw-dot";
              const smoothed = rolling.find((item) => item.depth === point.depth);
              mainChart.insertAdjacentHTML(
                "beforeend",
                `<circle class="${dotClass}" cx="${x(point.depth)}" cy="${y(point.pass_rate)}" r="4.2" fill="${colorBySeries.get(summary.series_key)}"
                  data-tooltip="${escapeHtml(tooltipText(point, smoothed))}"></circle>`
              );
            });
          }
        });
        attachTooltips(mainChart);
      }

      function renderHeatmap() {
        const active = activeSummaries();
        heatmap.style.setProperty("--depth-count", depths.length);
        heatmap.innerHTML = `<div></div>` + depths.map((depth) => `<div class="heat-depth">${depth}</div>`).join("");
        const groups = groupPoints();
        active.forEach((summary) => {
          heatmap.insertAdjacentHTML("beforeend", `<div class="heat-label"><span class="swatch" style="background:${colorBySeries.get(summary.series_key)}"></span>&nbsp;${escapeHtml(summary.label)}</div>`);
          const byDepth = new Map((groups.get(summary.series_key) || []).map((point) => [point.depth, point]));
          depths.forEach((depth) => {
            const point = byDepth.get(depth);
            const rate = point && point.completed_runs ? point.pass_count / point.completed_runs : null;
            const label = point ? `${point.pass_count}/${point.completed_runs}` : "-";
            heatmap.insertAdjacentHTML("beforeend", `<div class="heat-cell" title="${escapeHtml(summary.label)} depth ${depth}: ${label}" style="background:${heatColor(rate)}">${label}</div>`);
          });
        });
      }

      function renderTable() {
        summaryBody.innerHTML = activeSummaries().map((summary) => {
          const terminalDepth = summary.terminal_depth_completed_runs === null
            ? "-"
            : `${summary.terminal_depth_pass_count}/${summary.terminal_depth_completed_runs}`;
          return `<tr>
            <td>${escapeHtml(summary.model)}</td>
            <td>${escapeHtml(summary.reasoning_effort)}</td>
            <td>${formatPercent(summary.overall_pass_rate)} (${summary.pass_count}/${summary.completed_runs})</td>
            <td>${summary.error_count}</td>
            <td>${summary.first_failure_depth ?? "-"}</td>
            <td>${summary.clean_through_depth ?? "-"}</td>
            <td>${terminalDepth}</td>
            <td>${escapeHtml(summary.common_divergence_type || "-")}</td>
          </tr>`;
        }).join("");
      }

      function groupPoints() {
        const groups = new Map();
        points.forEach((point) => {
          if (!groups.has(point.series_key)) groups.set(point.series_key, []);
          groups.get(point.series_key).push(point);
        });
        groups.forEach((items) => items.sort((left, right) => left.depth - right.depth));
        return groups;
      }

      function rollingFor(raw, windowDepths) {
        const half = Math.floor(windowDepths / 2);
        return raw.map((point, index) => {
          const window = raw.slice(Math.max(0, index - half), index + half + 1);
          const completed = sum(window, (item) => item.completed_runs);
          const passed = sum(window, (item) => item.pass_count);
          return {
            depth: point.depth,
            smoothed_pass_rate: completed ? passed / completed : null,
            window_pass_count: passed,
            window_completed_runs: completed,
          };
        });
      }

      function axisMarkup(width, height, margin, x, y, yLabel) {
        const xTicks = [5, 50, 100, 150, 200].filter((tick) => tick >= Math.min(...depths) && tick <= Math.max(...depths));
        const yTicks = [0, 0.25, 0.5, 0.75, 1];
        return `
          <g class="axis">
            ${yTicks.map((tick) => `<line class="grid-line" x1="${margin.left}" x2="${width - margin.right}" y1="${y(tick)}" y2="${y(tick)}"></line><text x="${margin.left - 12}" y="${y(tick) + 4}" text-anchor="end">${Math.round(tick * 100)}%</text>`).join("")}
            <line x1="${margin.left}" x2="${width - margin.right}" y1="${height - margin.bottom}" y2="${height - margin.bottom}"></line>
            ${xTicks.map((tick) => `<line x1="${x(tick)}" x2="${x(tick)}" y1="${height - margin.bottom}" y2="${height - margin.bottom + 6}"></line><text x="${x(tick)}" y="${height - margin.bottom + 24}" text-anchor="middle">${tick}</text>`).join("")}
            <text x="${(width + margin.left - margin.right) / 2}" y="${height - 12}" text-anchor="middle">Executed steps</text>
            <text transform="translate(18 ${(height - margin.bottom + margin.top) / 2}) rotate(-90)" text-anchor="middle">${yLabel}</text>
          </g>`;
      }

      function linePath(pointsForLine, x, yFn) {
        const valid = pointsForLine.filter((point) => {
          const value = point.smoothed_pass_rate ?? point.prefix_ratio;
          return value !== null && Number.isFinite(value);
        });
        if (valid.length === 0) return "";
        return valid.map((point, index) => `${index === 0 ? "M" : "L"} ${x(point.depth).toFixed(2)} ${yFn(point).toFixed(2)}`).join(" ");
      }

      function tooltipText(point, smoothed) {
        return [
          point.label,
          `Depth: ${point.depth}`,
          `Raw: ${point.pass_count}/${point.completed_runs} (${formatPercent(point.pass_rate)})`,
          `Smoothed: ${formatPercent(smoothed ? smoothed.smoothed_pass_rate : null)}`,
          `Graph nodes: ${formatNumber(point.graph_node_count)}`,
          `Errors: ${point.error_count}`,
          `Divergence: ${point.most_common_divergence_type || "-"}`
        ].join("\\n");
      }

      function attachTooltips(root) {
        root.querySelectorAll("[data-tooltip]").forEach((node) => {
          node.addEventListener("mousemove", (event) => {
            const lines = node.dataset.tooltip.split("\\n");
            tooltip.innerHTML = `<strong>${escapeHtml(lines[0])}</strong>${lines.slice(1).map((line) => `<div>${escapeHtml(line)}</div>`).join("")}`;
            tooltip.style.left = `${event.clientX}px`;
            tooltip.style.top = `${event.clientY}px`;
            tooltip.style.opacity = "1";
          });
          node.addEventListener("mouseleave", () => {
            tooltip.style.opacity = "0";
          });
        });
      }

      function scale(domainMin, domainMax, rangeMin, rangeMax) {
        return (value) => {
          if (domainMax === domainMin) return (rangeMin + rangeMax) / 2;
          return rangeMin + ((value - domainMin) / (domainMax - domainMin)) * (rangeMax - rangeMin);
        };
      }

      function heatColor(rate) {
        if (rate === null) return "#eef2f7";
        if (rate >= 0.999) return "#bbf7d0";
        if (rate >= 0.666) return "#fef08a";
        if (rate >= 0.333) return "#fed7aa";
        return "#fecaca";
      }

      function sum(items, accessor) {
        return items.reduce((total, item) => total + accessor(item), 0);
      }

      function formatPercent(value) {
        if (value === null || value === undefined || Number.isNaN(value)) return "-";
        return `${(value * 100).toFixed(1)}%`;
      }

      function formatNumber(value) {
        if (value === null || value === undefined || Number.isNaN(value)) return "-";
        return Number(value).toFixed(0);
      }

      function escapeHtml(value) {
        return String(value)
          .replaceAll("&", "&amp;")
          .replaceAll("<", "&lt;")
          .replaceAll(">", "&gt;")
          .replaceAll('"', "&quot;")
          .replaceAll("'", "&#039;");
      }

      initControls();
      render();
    </script>
  </body>
</html>
"""
