from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from workflow_evals.cases import generate_cases  # noqa: E402
from workflow_evals.fixtures import (  # noqa: E402
    DEFAULT_DEPTHS,
    DEFAULT_MODELS,
    DEFAULT_REASONING_EFFORTS,
    make_configurable_tree_workflow,
    make_deep_path_workflow,
    make_production_hybrid_workflow,
    make_sequential_workflow,
    make_wide_tree_workflow,
)
from workflow_evals.runner import MockWorkflowRunner, OpenAIWorkflowRunner  # noqa: E402
from workflow_evals.runner import NON_REASONING_MODELS  # noqa: E402
from workflow_evals.summary import write_summary_files  # noqa: E402


def parse_csv_values(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_depths(args: argparse.Namespace) -> list[int]:
    if args.depths:
        return [int(value) for value in parse_csv_values(args.depths)]
    if args.depth_start is not None or args.depth_end is not None or args.depth_step is not None:
        start = args.depth_start if args.depth_start is not None else 5
        end = args.depth_end if args.depth_end is not None else 200
        step = args.depth_step if args.depth_step is not None else 5
        return list(range(start, end + 1, step))
    return list(DEFAULT_DEPTHS)


def expand_model_efforts(
    *,
    models: list[str],
    efforts: list[str],
    effort_policy: str,
) -> tuple[list[tuple[str, str]], list[dict[str, str]]]:
    if effort_policy not in {"auto", "cross-product"}:
        raise ValueError("effort_policy must be auto or cross-product")

    pairs: list[tuple[str, str]] = []
    skipped: list[dict[str, str]] = []
    for model in models:
        for effort in efforts:
            if effort_policy == "auto" and model in NON_REASONING_MODELS and effort != "none":
                skipped.append(
                    {
                        "model": model,
                        "reasoning_effort": effort,
                        "reason": "model does not support reasoning efforts; auto policy keeps only none",
                    }
                )
                continue
            pairs.append((model, effort))
    return pairs, skipped


def build_run_specs(
    *,
    depths: list[int],
    model_effort_pairs: list[tuple[str, str]],
    repetitions: int,
    max_cases_per_depth: int | None,
    workflow_family: str,
    tool_count: int,
    branch_source: str,
    tree_depth: int,
    max_branching_factor: int,
) -> list[dict[str, object]]:
    specs: list[dict[str, object]] = []
    families = (
        ("deep_path", "wide_tree", "production_hybrid", "configurable_tree")
        if workflow_family == "all"
        else (workflow_family,)
    )
    for family in families:
        for depth in depths:
            workflow = make_workflow(
                family=family,
                depth=depth,
                tool_count=tool_count,
                branch_source=branch_source,
                tree_depth=tree_depth,
                max_branching_factor=max_branching_factor,
            )
            cases = generate_cases(workflow)
            if max_cases_per_depth is not None:
                cases = cases[:max_cases_per_depth]
            for model, effort in model_effort_pairs:
                for repetition in range(1, repetitions + 1):
                    for case in cases:
                        specs.append(
                            {
                                "workflow": workflow,
                                "case": case,
                                "model": model,
                                "reasoning_effort": effort,
                                "repetition": repetition,
                            }
                        )
    return specs


def make_workflow(
    *,
    family: str,
    depth: int,
    tool_count: int,
    branch_source: str,
    tree_depth: int,
    max_branching_factor: int,
):
    if family == "linear":
        return make_sequential_workflow(depth)
    if family == "deep_path":
        return make_deep_path_workflow(depth, tool_count, branch_source=branch_source)
    if family == "wide_tree":
        return make_wide_tree_workflow(depth, width=4, tool_count=tool_count, branch_source=branch_source)
    if family == "production_hybrid":
        return make_production_hybrid_workflow(depth, tool_count, branch_source=branch_source)
    if family == "configurable_tree":
        return make_configurable_tree_workflow(
            depth,
            tool_count,
            max_tree_depth=tree_depth,
            max_branching_factor=max_branching_factor,
            branch_source=branch_source,
        )
    raise ValueError(f"Unknown workflow family `{family}`")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run synthetic workflow reliability evals.")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--reasoning-efforts", default=",".join(DEFAULT_REASONING_EFFORTS))
    parser.add_argument(
        "--effort-policy",
        default="auto",
        choices=("auto", "cross-product"),
        help=(
            "auto filters incompatible model/effort pairs; cross-product runs every requested "
            "model with every requested effort."
        ),
    )
    parser.add_argument(
        "--workflow-family",
        default="production_hybrid",
        choices=("linear", "deep_path", "wide_tree", "production_hybrid", "configurable_tree", "all"),
    )
    parser.add_argument("--tool-count", type=int, default=80, choices=(40, 60, 80, 100))
    parser.add_argument("--branch-source", default="mixed", choices=("mixed", "tool-only", "text-only"))
    parser.add_argument(
        "--tree-depth",
        type=int,
        default=8,
        help="Maximum number of decision levels on a configurable_tree executed path.",
    )
    parser.add_argument(
        "--max-branching-factor",
        type=int,
        default=4,
        help="Maximum branches per configurable_tree decision node.",
    )
    parser.add_argument("--depths", help="Comma-separated explicit depth list, e.g. 5,10,20.")
    parser.add_argument("--depth-start", type=int)
    parser.add_argument("--depth-end", type=int)
    parser.add_argument("--depth-step", type=int)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mock-runner", action="store_true", help="Use deterministic expected traces; no API calls.")
    parser.add_argument("--max-cases-per-depth", type=int, help="Limit generated cases per workflow depth.")
    parser.add_argument("--parallelism", type=int, default=8, help="Number of concurrent run records to execute.")
    args = parser.parse_args()

    depths = parse_depths(args)
    for depth in depths:
        if depth < 5 or depth > 200:
            raise SystemExit(f"Depth `{depth}` is outside the supported 5..200 range.")

    models = parse_csv_values(args.models)
    efforts = parse_csv_values(args.reasoning_efforts)
    model_effort_pairs, skipped_model_efforts = expand_model_efforts(
        models=models,
        efforts=efforts,
        effort_policy=args.effort_policy,
    )
    if not model_effort_pairs:
        raise SystemExit("No model/effort pairs selected.")
    if args.parallelism < 1:
        raise SystemExit("--parallelism must be at least 1")
    if args.tree_depth < 1:
        raise SystemExit("--tree-depth must be at least 1")
    if args.max_branching_factor < 2 or args.max_branching_factor > 10:
        raise SystemExit("--max-branching-factor must be between 2 and 10")
    output_dir = args.output_dir or Path("workflow_eval_results") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.mock_runner and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is required unless --mock-runner is set.")

    runner = MockWorkflowRunner() if args.mock_runner else OpenAIWorkflowRunner()
    specs = build_run_specs(
        depths=depths,
        model_effort_pairs=model_effort_pairs,
        repetitions=args.repetitions,
        max_cases_per_depth=args.max_cases_per_depth,
        workflow_family=args.workflow_family,
        tool_count=args.tool_count,
        branch_source=args.branch_source,
        tree_depth=args.tree_depth,
        max_branching_factor=args.max_branching_factor,
    )
    run_config = {
        "workflow_family": args.workflow_family,
        "tool_count": args.tool_count,
        "branch_source": args.branch_source,
        "tree_depth": args.tree_depth,
        "max_branching_factor": args.max_branching_factor,
        "depths": depths,
        "requested_models": models,
        "requested_reasoning_efforts": efforts,
        "effort_policy": args.effort_policy,
        "model_effort_pairs": [
            {"model": model, "reasoning_effort": effort}
            for model, effort in model_effort_pairs
        ],
        "skipped_model_efforts": skipped_model_efforts,
        "repetitions": args.repetitions,
        "max_cases_per_depth": args.max_cases_per_depth,
        "parallelism": args.parallelism,
        "expected_run_count": len(specs),
        "mock_runner": args.mock_runner,
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, ensure_ascii=False))
    records = []
    jsonl_path = output_dir / "runs.jsonl"

    with jsonl_path.open("w") as handle:
        if args.parallelism == 1:
            for index, spec in enumerate(specs, start=1):
                record = runner.run(**spec)
                records.append(record)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(f"[{index}/{len(specs)}] {record['status']} {record['model']} {record['reasoning_effort']} depth={record['depth']}")
        else:
            with ThreadPoolExecutor(max_workers=args.parallelism) as executor:
                futures = [executor.submit(runner.run, **spec) for spec in specs]
                for index, future in enumerate(as_completed(futures), start=1):
                    record = future.result()
                    records.append(record)
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
                    print(f"[{index}/{len(specs)}] {record['status']} {record['model']} {record['reasoning_effort']} depth={record['depth']}")

    write_summary_files(output_dir, records)
    print(f"Wrote {len(records)} run records to {jsonl_path}")
    print(f"Wrote summary files to {output_dir}")


if __name__ == "__main__":
    main()
