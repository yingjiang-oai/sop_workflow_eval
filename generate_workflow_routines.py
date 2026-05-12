from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from workflow_evals.cases import generate_cases  # noqa: E402
from workflow_evals.compiler import compile_workflow_prompt  # noqa: E402
from workflow_evals.dsl import EvalCase, WorkflowSpec  # noqa: E402
from workflow_evals.fixtures import (  # noqa: E402
    DEFAULT_DEPTHS,
    make_configurable_tree_workflow,
)


DEFAULT_OUTPUT_DIR = Path("routines/configurable_tree_tools80_tree8_branch4_mixed")


def parse_csv_ints(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_depths(args: argparse.Namespace) -> list[int]:
    if args.depths:
        return parse_csv_ints(args.depths)
    if args.depth_start is not None or args.depth_end is not None or args.depth_step is not None:
        start = args.depth_start if args.depth_start is not None else 5
        end = args.depth_end if args.depth_end is not None else 200
        step = args.depth_step if args.depth_step is not None else 5
        return list(range(start, end + 1, step))
    return list(DEFAULT_DEPTHS)


def full_model_prompt(base_prompt: str, case: EvalCase) -> str:
    if not case.input_message:
        return base_prompt
    return (
        f"{base_prompt}\n\n"
        "Current input message:\n"
        f"{case.input_message}\n\n"
        "Use this message for text-decision nodes."
    )


def case_record(
    *,
    workflow: WorkflowSpec,
    case: EvalCase,
    prompt_path: Path,
    base_prompt: str,
    output_dir: Path,
) -> dict[str, Any]:
    return {
        "case_id": case.case_id,
        "workflow_id": case.workflow_id,
        "workflow_family": workflow.workflow_family,
        "depth": case.depth,
        "prompt_path": prompt_path.relative_to(output_dir).as_posix(),
        "input_message": case.input_message,
        "full_model_prompt": full_model_prompt(base_prompt, case),
        "branch_choices": case.branch_choices,
        "tool_outputs": case.tool_outputs,
        "expected_trace": [asdict(call) for call in case.expected_trace],
        "expected_terminal": case.expected_terminal,
        "expected_leaf": case.expected_leaf,
        "expected_template_slot": case.expected_template_slot,
        "decision_source_counts": case.decision_source_counts,
    }


def generate_routine_artifacts(
    *,
    output_dir: Path,
    depths: list[int],
    tool_count: int,
    branch_source: str,
    tree_depth: int,
    max_branching_factor: int,
) -> dict[str, Any]:
    prompts_dir = output_dir / "prompts"
    cases_dir = output_dir / "cases"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    cases_dir.mkdir(parents=True, exist_ok=True)

    per_depth: list[dict[str, Any]] = []
    total_case_count = 0

    for depth in depths:
        if depth < 5 or depth > 200:
            raise ValueError(f"Depth `{depth}` is outside the supported 5..200 range.")

        workflow = make_configurable_tree_workflow(
            depth,
            tool_count=tool_count,
            max_tree_depth=tree_depth,
            max_branching_factor=max_branching_factor,
            branch_source=branch_source,
        )
        base_prompt = compile_workflow_prompt(workflow)
        cases = generate_cases(workflow)

        prompt_path = prompts_dir / f"depth_{depth:03d}.md"
        cases_path = cases_dir / f"depth_{depth:03d}.jsonl"
        prompt_path.write_text(base_prompt + "\n")
        with cases_path.open("w") as handle:
            for case in cases:
                handle.write(
                    json.dumps(
                        case_record(
                            workflow=workflow,
                            case=case,
                            prompt_path=prompt_path,
                            base_prompt=base_prompt,
                            output_dir=output_dir,
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        total_case_count += len(cases)
        per_depth.append(
            {
                "depth": depth,
                "workflow_id": workflow.workflow_id,
                "prompt_path": prompt_path.relative_to(output_dir).as_posix(),
                "cases_path": cases_path.relative_to(output_dir).as_posix(),
                "case_count": len(cases),
                "graph_node_count": workflow.graph_node_count,
                "expected_trace_length": len(cases[0].expected_trace) if cases else 0,
                "decision_source_counts": workflow.decision_source_counts,
            }
        )

    manifest = {
        "artifact_type": "workflow_routine_dump",
        "workflow_family": "configurable_tree",
        "tool_count": tool_count,
        "branch_source": branch_source,
        "tree_depth": tree_depth,
        "max_branching_factor": max_branching_factor,
        "depths": depths,
        "prompt_count": len(depths),
        "total_case_count": total_case_count,
        "per_depth": per_depth,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate persistent workflow prompts, tests, and ground truths."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--depths", help="Comma-separated explicit depth list, e.g. 5,20,200.")
    parser.add_argument("--depth-start", type=int)
    parser.add_argument("--depth-end", type=int)
    parser.add_argument("--depth-step", type=int)
    parser.add_argument("--tool-count", type=int, default=80, choices=(40, 60, 80, 100))
    parser.add_argument("--branch-source", default="mixed", choices=("mixed", "tool-only", "text-only"))
    parser.add_argument("--tree-depth", type=int, default=8)
    parser.add_argument("--max-branching-factor", type=int, default=4)
    args = parser.parse_args()

    if args.tree_depth < 1:
        raise SystemExit("--tree-depth must be at least 1")
    if args.max_branching_factor < 2 or args.max_branching_factor > 10:
        raise SystemExit("--max-branching-factor must be between 2 and 10")

    manifest = generate_routine_artifacts(
        output_dir=args.output_dir,
        depths=parse_depths(args),
        tool_count=args.tool_count,
        branch_source=args.branch_source,
        tree_depth=args.tree_depth,
        max_branching_factor=args.max_branching_factor,
    )
    print(f"Wrote {manifest['prompt_count']} prompt files to {args.output_dir / 'prompts'}")
    print(f"Wrote {manifest['total_case_count']} ground-truth cases to {args.output_dir / 'cases'}")
    print(f"Wrote manifest to {args.output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
