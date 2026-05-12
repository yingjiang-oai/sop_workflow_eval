from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any


def percentile(values: list[int], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((pct / 100) * (len(ordered) - 1))))
    return float(ordered[index])


def aggregate_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_cell: dict[tuple[str, int, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_cell[
            (
                str(record.get("workflow_family", "linear")),
                int(record.get("tool_count", 0)),
                record["model"],
                record["reasoning_effort"],
                int(record["depth"]),
            )
        ].append(record)

    cells: list[dict[str, Any]] = []
    by_model_effort: dict[tuple[str, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for (workflow_family, tool_count, model, effort, depth), cell_records in sorted(by_cell.items()):
        completed = [record for record in cell_records if record["status"] in {"passed", "failed"}]
        passed = [record for record in completed if record["status"] == "passed"]
        prefixes = [
            int(record["score"]["correct_prefix_len"])
            for record in completed
            if record.get("score") is not None
        ]
        divergence_types = [
            str(record["score"].get("divergence_type"))
            for record in completed
            if record.get("score") is not None and record["score"].get("divergence_type")
        ]
        graph_node_counts = [
            int(record.get("graph_node_count", 0))
            for record in cell_records
            if record.get("graph_node_count") is not None
        ]
        cell = {
            "workflow_family": workflow_family,
            "tool_count": tool_count,
            "model": model,
            "reasoning_effort": effort,
            "depth": depth,
            "graph_node_count": median(graph_node_counts) if graph_node_counts else None,
            "runs": len(cell_records),
            "completed_runs": len(completed),
            "pass_count": len(passed),
            "unavailable_count": sum(1 for record in cell_records if record["status"] == "unavailable"),
            "error_count": sum(1 for record in cell_records if record["status"] == "error"),
            "pass_rate": (len(passed) / len(completed)) if completed else None,
            "median_correct_prefix_len": median(prefixes) if prefixes else None,
            "p95_correct_prefix_len": percentile(prefixes, 95),
            "text_branch_accuracy": _score_bool_rate(completed, "text_branch_match"),
            "tool_selection_accuracy": _score_bool_rate(completed, "tool_selection_match"),
            "tool_argument_accuracy": _score_bool_rate(completed, "tool_argument_match"),
            "tool_output_branch_accuracy": _score_bool_rate(completed, "tool_output_branch_match"),
            "final_leaf_accuracy": _score_bool_rate(completed, "final_leaf_match"),
            "most_common_divergence_type": _most_common(divergence_types),
        }
        cells.append(cell)
        by_model_effort[(workflow_family, tool_count, model, effort)].append(cell)

    model_effort_summary = []
    for (workflow_family, tool_count, model, effort), cell_records in sorted(by_model_effort.items()):
        exact_pass_depths = [
            cell["depth"]
            for cell in cell_records
            if cell["completed_runs"] > 0
            and cell["pass_count"] == cell["completed_runs"]
            and cell["error_count"] == 0
        ]
        failure_depths = [
            cell["depth"]
            for cell in cell_records
            if cell["completed_runs"] > 0 and cell["pass_count"] < cell["completed_runs"]
        ]
        model_effort_summary.append(
            {
                "workflow_family": workflow_family,
                "tool_count": tool_count,
                "model": model,
                "reasoning_effort": effort,
                "longest_all_pass_depth": max(exact_pass_depths) if exact_pass_depths else None,
                "first_observed_failure_depth": min(failure_depths) if failure_depths else None,
                "depth_200_passed": _depth_passed(cell_records, 200),
            }
        )

    return {
        "cells": cells,
        "model_effort_summary": model_effort_summary,
    }


def _most_common(values: list[str]) -> str | None:
    if not values:
        return None
    counts: dict[str, int] = defaultdict(int)
    for value in values:
        counts[value] += 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _score_bool_rate(records: list[dict[str, Any]], score_key: str) -> float | None:
    values = [
        bool(record["score"][score_key])
        for record in records
        if record.get("score") is not None and score_key in record["score"]
    ]
    if not values:
        return None
    return sum(1 for value in values if value) / len(values)


def _depth_passed(cell_records: list[dict[str, Any]], depth: int) -> bool | None:
    matching = [cell for cell in cell_records if cell["depth"] == depth]
    if not matching:
        return None
    cell = matching[0]
    if cell["completed_runs"] == 0:
        return None
    return bool(cell["pass_count"] == cell["completed_runs"] and cell["error_count"] == 0)


def write_summary_files(output_dir: Path, records: list[dict[str, Any]]) -> None:
    summary = aggregate_results(records)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    csv_path = output_dir / "summary.csv"
    fieldnames = [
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
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary["cells"])
