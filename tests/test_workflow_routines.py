from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from generate_workflow_routines import generate_routine_artifacts
from workflow_evals.cases import generate_cases
from workflow_evals.fixtures import DEFAULT_DEPTHS, make_configurable_tree_workflow


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_generate_routine_artifacts_smoke(tmp_path: Path) -> None:
    manifest = generate_routine_artifacts(
        output_dir=tmp_path,
        depths=[5, 20, 200],
        tool_count=80,
        branch_source="mixed",
        tree_depth=8,
        max_branching_factor=4,
    )

    assert manifest["prompt_count"] == 3
    assert manifest["depths"] == [5, 20, 200]
    assert (tmp_path / "manifest.json").exists()
    for depth in (5, 20, 200):
        prompt_path = tmp_path / "prompts" / f"depth_{depth:03d}.md"
        cases_path = tmp_path / "cases" / f"depth_{depth:03d}.jsonl"
        assert prompt_path.exists()
        assert cases_path.exists()
        prompt = prompt_path.read_text()
        cases = _read_jsonl(cases_path)
        assert "production-style branching workflow" in prompt
        assert cases
        for case in cases:
            assert case["prompt_path"] == f"prompts/depth_{depth:03d}.md"
            assert case["full_model_prompt"]
            assert case["tool_outputs"]
            assert len(case["expected_trace"]) == depth
            assert case["expected_template_slot"]


def test_generate_routine_artifacts_default_depths_match_current_cases(tmp_path: Path) -> None:
    manifest = generate_routine_artifacts(
        output_dir=tmp_path,
        depths=list(DEFAULT_DEPTHS),
        tool_count=80,
        branch_source="mixed",
        tree_depth=8,
        max_branching_factor=4,
    )

    prompt_files = sorted((tmp_path / "prompts").glob("depth_*.md"))
    case_files = sorted((tmp_path / "cases").glob("depth_*.jsonl"))
    assert len(prompt_files) == 40
    assert len(case_files) == 40

    expected_case_count = 0
    for depth in DEFAULT_DEPTHS:
        workflow = make_configurable_tree_workflow(
            depth,
            tool_count=80,
            max_tree_depth=8,
            max_branching_factor=4,
            branch_source="mixed",
        )
        expected_cases = generate_cases(workflow)
        expected_case_count += len(expected_cases)
        records = _read_jsonl(tmp_path / "cases" / f"depth_{depth:03d}.jsonl")
        assert len(records) == len(expected_cases)
        assert all(len(record["expected_trace"]) == depth for record in records)

    assert manifest["total_case_count"] == expected_case_count
    assert json.loads((tmp_path / "manifest.json").read_text())["total_case_count"] == expected_case_count


def test_generate_workflow_routines_cli_smoke(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "generate_workflow_routines.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--output-dir",
            str(tmp_path),
            "--depths",
            "5,20,200",
        ],
        check=True,
    )

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["prompt_count"] == 3
    assert manifest["total_case_count"] > 0
    assert (tmp_path / "prompts" / "depth_200.md").exists()
    assert (tmp_path / "cases" / "depth_200.jsonl").exists()
