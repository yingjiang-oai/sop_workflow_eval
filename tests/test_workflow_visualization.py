from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

from workflow_evals.visualization import (
    build_series_summaries,
    build_visualization_payload,
    compute_rolling_pass_rates,
    load_summary_csvs,
    render_html,
)


FIELDNAMES = [
    "workflow_family",
    "tool_count",
    "model",
    "reasoning_effort",
    "depth",
    "graph_node_count",
    "runs",
    "completed_runs",
    "pass_count",
    "unavailable_count",
    "error_count",
    "pass_rate",
    "median_correct_prefix_len",
    "p95_correct_prefix_len",
    "text_branch_accuracy",
    "tool_selection_accuracy",
    "tool_argument_accuracy",
    "tool_output_branch_accuracy",
    "final_leaf_accuracy",
    "most_common_divergence_type",
]


def _write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            full_row = {field: "" for field in FIELDNAMES}
            full_row.update(row)
            writer.writerow(full_row)


def _row(
    *,
    model: str = "gpt-test",
    effort: str = "none",
    depth: int,
    completed: int = 3,
    passed: int,
    errors: int = 0,
    divergence: str = "",
) -> dict[str, object]:
    pass_rate = passed / completed if completed else ""
    return {
        "workflow_family": "production_hybrid",
        "tool_count": 80,
        "model": model,
        "reasoning_effort": effort,
        "depth": depth,
        "graph_node_count": depth + 2,
        "runs": completed + errors,
        "completed_runs": completed,
        "pass_count": passed,
        "error_count": errors,
        "pass_rate": pass_rate,
        "median_correct_prefix_len": depth if passed == completed else depth // 2,
        "p95_correct_prefix_len": depth,
        "most_common_divergence_type": divergence,
    }


def test_load_summary_csvs_aggregates_duplicate_model_effort_depth(tmp_path: Path) -> None:
    csv_path = tmp_path / "summary.csv"
    _write_summary(
        csv_path,
        [
            _row(depth=5, completed=3, passed=2, errors=1, divergence="tool_selection"),
            _row(depth=5, completed=2, passed=1, errors=0, divergence="text_branch"),
        ],
    )

    points = load_summary_csvs([csv_path])

    assert len(points) == 1
    point = points[0]
    assert point.completed_runs == 5
    assert point.pass_count == 3
    assert point.error_count == 1
    assert point.pass_rate == 0.6
    assert point.most_common_divergence_type == "tool_selection"


def test_compute_rolling_pass_rates_uses_weighted_centered_window(tmp_path: Path) -> None:
    csv_path = tmp_path / "summary.csv"
    _write_summary(
        csv_path,
        [
            _row(depth=5, passed=3),
            _row(depth=10, passed=3),
            _row(depth=15, passed=0),
            _row(depth=20, passed=0),
            _row(depth=25, passed=0),
        ],
    )
    points = load_summary_csvs([csv_path])

    rolling = compute_rolling_pass_rates(points, window_depths=3)["gpt-test::none"]

    assert rolling[0]["smoothed_pass_rate"] == 1.0
    assert rolling[2]["window_pass_count"] == 3
    assert rolling[2]["window_completed_runs"] == 9
    assert rolling[2]["smoothed_pass_rate"] == 1 / 3


def test_series_summary_first_failure_and_clean_through_exclude_errors(tmp_path: Path) -> None:
    csv_path = tmp_path / "summary.csv"
    _write_summary(
        csv_path,
        [
            _row(depth=5, completed=3, passed=3),
            _row(depth=10, completed=2, passed=2, errors=1),
            _row(depth=15, completed=3, passed=2, divergence="tool_selection"),
        ],
    )
    points = load_summary_csvs([csv_path])

    summary = build_series_summaries(points)[0]

    assert summary.error_count == 1
    assert summary.first_failure_depth == 15
    assert summary.clean_through_depth == 10
    assert summary.terminal_depth == 15
    assert summary.overall_pass_rate == 7 / 8


def test_load_summary_csvs_can_filter_to_max_depth(tmp_path: Path) -> None:
    csv_path = tmp_path / "summary.csv"
    _write_summary(
        csv_path,
        [
            _row(depth=5, passed=3),
            _row(depth=150, passed=2),
            _row(depth=155, passed=0),
            _row(depth=200, passed=3),
        ],
    )

    points = load_summary_csvs([csv_path], max_depth=150)
    payload = build_visualization_payload(points, default_window_depths=9)

    assert [point.depth for point in points] == [5, 150]
    assert payload["depths"] == [5, 150]
    assert payload["terminalDepth"] == 150
    assert payload["seriesSummaries"][0]["terminal_depth_pass_count"] == 2
    assert payload["seriesSummaries"][0]["terminal_depth_completed_runs"] == 3


def test_render_html_is_self_contained_and_contains_payload(tmp_path: Path) -> None:
    csv_path = tmp_path / "summary.csv"
    _write_summary(
        csv_path,
        [
            _row(model="gpt-5.4", depth=5, passed=3),
            _row(model="gpt-4o", depth=5, passed=2, divergence="tool_selection"),
        ],
    )
    points = load_summary_csvs([csv_path])
    payload = build_visualization_payload(points, default_window_depths=9)

    html = render_html(payload=payload, title="Test Report")

    assert "Test Report" in html
    assert "gpt-5.4::none" in html
    assert "gpt-4o::none" in html
    assert "terminal-depth-header" in html
    assert "<script src=" not in html
    assert "<link " not in html


def test_visualization_cli_smoke(tmp_path: Path) -> None:
    csv_path = tmp_path / "summary.csv"
    output_path = tmp_path / "report.html"
    _write_summary(csv_path, [_row(depth=5, passed=3), _row(depth=10, passed=2)])
    script = Path(__file__).resolve().parents[1] / "visualize_workflow_eval.py"

    subprocess.run(
        [
            sys.executable,
            str(script),
            "--summary-csv",
            str(csv_path),
            "--output",
            str(output_path),
            "--window-depths",
            "3",
            "--max-depth",
            "5",
        ],
        check=True,
    )

    html = output_path.read_text()
    assert "Sequential Workflow Reliability vs Executed Steps" in html
    assert "gpt-test::none" in html
    assert '"depth": 10' not in html
    assert '"terminalDepth": 5' in html
