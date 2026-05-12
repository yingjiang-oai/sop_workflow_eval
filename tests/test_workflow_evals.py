from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from workflow_evals.cases import generate_cases
from workflow_evals.compiler import compile_workflow_prompt
from workflow_evals.dsl import TextDecisionNode, ToolDecisionNode, TraceCall
from workflow_evals.fixtures import (
    DEFAULT_REASONING_EFFORTS,
    make_configurable_tree_workflow,
    make_production_hybrid_workflow,
    make_sequential_workflow,
    make_tool_specs,
    make_wide_tree_workflow,
)
from workflow_evals.runner import _tool_definitions_for_workflow
from workflow_evals.scorer import score_trace
from run_workflow_eval import expand_model_efforts


def test_workflow_generation_exact_depths() -> None:
    for depth in (5, 10, 40, 200):
        workflow = make_sequential_workflow(depth)
        baseline = generate_cases(workflow)[0]
        assert len(baseline.expected_trace) == depth
        assert workflow.target_depth == depth


def test_branching_workflow_generation_exact_depths() -> None:
    for depth in (5, 20, 100, 200):
        workflow = make_production_hybrid_workflow(depth, tool_count=80)
        baseline = generate_cases(workflow)[0]
        assert len(baseline.expected_trace) == depth
        assert workflow.target_depth == depth
        assert workflow.workflow_family == "production_hybrid"
        assert workflow.tool_count == 80
        assert workflow.graph_node_count == len(workflow.nodes)


def test_default_reasoning_efforts_use_none_not_minimal() -> None:
    assert DEFAULT_REASONING_EFFORTS == ("none", "low", "medium", "high", "xhigh")


def test_effort_policy_auto_filters_non_reasoning_models() -> None:
    pairs, skipped = expand_model_efforts(
        models=["gpt-5.4-mini", "gpt-4o"],
        efforts=["none", "low", "medium", "high"],
        effort_policy="auto",
    )
    assert pairs == [
        ("gpt-5.4-mini", "none"),
        ("gpt-5.4-mini", "low"),
        ("gpt-5.4-mini", "medium"),
        ("gpt-5.4-mini", "high"),
        ("gpt-4o", "none"),
    ]
    assert {(item["model"], item["reasoning_effort"]) for item in skipped} == {
        ("gpt-4o", "low"),
        ("gpt-4o", "medium"),
        ("gpt-4o", "high"),
    }


def test_effort_policy_cross_product_preserves_all_pairs() -> None:
    pairs, skipped = expand_model_efforts(
        models=["gpt-5.4-mini", "gpt-4o"],
        efforts=["none", "low"],
        effort_policy="cross-product",
    )
    assert pairs == [
        ("gpt-5.4-mini", "none"),
        ("gpt-5.4-mini", "low"),
        ("gpt-4o", "none"),
        ("gpt-4o", "low"),
    ]
    assert skipped == []


def test_case_generation_covers_each_branch() -> None:
    workflow = make_sequential_workflow(40)
    cases = generate_cases(workflow)
    branch_ids = {branch.step_id for branch in workflow.branch_steps}
    covered_alternates = {
        branch_id
        for case in cases
        for branch_id, choice in case.branch_choices.items()
        if choice == "escalated"
    }
    assert branch_ids
    assert covered_alternates == branch_ids


def test_branching_case_generation_covers_every_branch() -> None:
    workflow = make_production_hybrid_workflow(40, tool_count=80)
    cases = generate_cases(workflow)
    decision_nodes = [
        node
        for node in workflow.nodes
        if isinstance(node, (TextDecisionNode, ToolDecisionNode))
    ]
    expected_pairs = {
        (node.node_id, branch.label)
        for node in decision_nodes
        for branch in node.branches
    }
    covered_pairs = {
        (node_id, label)
        for case in cases
        for node_id, label in case.branch_choices.items()
    }
    assert expected_pairs
    assert expected_pairs <= covered_pairs


def test_wide_tree_has_reachable_sibling_branches_at_exact_depth() -> None:
    workflow = make_wide_tree_workflow(40, width=4, tool_count=80)
    decision_nodes = [
        node
        for node in workflow.nodes
        if isinstance(node, (TextDecisionNode, ToolDecisionNode))
    ]
    assert any(len(node.branches) == 4 for node in decision_nodes)
    for case in generate_cases(workflow):
        assert len(case.expected_trace) == 40


def test_configurable_tree_respects_depth_and_branching_factor() -> None:
    workflow = make_configurable_tree_workflow(
        40,
        tool_count=80,
        max_tree_depth=6,
        max_branching_factor=5,
    )
    decision_nodes = [
        node
        for node in workflow.nodes
        if isinstance(node, (TextDecisionNode, ToolDecisionNode))
    ]
    assert workflow.workflow_family == "configurable_tree"
    assert decision_nodes
    assert len(decision_nodes) <= 6
    assert max(len(node.branches) for node in decision_nodes) == 5
    assert all(len(node.branches) <= 5 for node in decision_nodes)
    for case in generate_cases(workflow):
        assert len(case.expected_trace) == 40


def test_configurable_tree_scales_to_depth_200() -> None:
    workflow = make_configurable_tree_workflow(
        200,
        tool_count=100,
        max_tree_depth=20,
        max_branching_factor=8,
    )
    baseline = generate_cases(workflow)[0]
    assert len(baseline.expected_trace) == 200
    assert workflow.tool_count == 100
    assert workflow.graph_node_count == len(workflow.nodes)


def test_compiler_mentions_tools_branches_and_terminal() -> None:
    workflow = make_sequential_workflow(20)
    prompt = compile_workflow_prompt(workflow)
    assert "run_workflow_step(step_id)" in prompt
    assert "load_template(slot)" in prompt
    assert "case_resolution()" in prompt
    assert "STANDARD_REVIEW" in prompt
    assert "ESCALATED_REVIEW" in prompt
    assert "LIMIT-20" in prompt


def test_branching_compiler_renders_full_graph_and_tool_surface() -> None:
    workflow = make_production_hybrid_workflow(20, tool_count=80)
    prompt = compile_workflow_prompt(workflow)
    assert "production-style branching workflow" in prompt
    assert "Available named tools:" in prompt
    assert "TEXT_DECISION" in prompt
    assert "TOOL_DECISION" in prompt
    assert "load_template(slot)" in prompt
    assert "case_resolution()" in prompt
    for tool_spec in workflow.tool_specs:
        assert tool_spec.name in prompt


def test_configurable_tree_prompt_renders_multiway_decisions() -> None:
    workflow = make_configurable_tree_workflow(
        20,
        tool_count=40,
        max_tree_depth=4,
        max_branching_factor=6,
    )
    prompt = compile_workflow_prompt(workflow)
    assert "branching factor 6" in prompt
    assert "choose one of 6 support branches" in prompt
    assert "carrier_claim" in prompt
    assert "policy_exception" in prompt
    assert "proof_missing" in prompt


def test_tool_surface_presets() -> None:
    for tool_count in (40, 80, 100):
        tool_specs = make_tool_specs(tool_count)
        assert len(tool_specs) == tool_count
        assert len({tool.name for tool in tool_specs}) == tool_count


def test_dynamic_named_tool_registration() -> None:
    for tool_count in (40, 80, 100):
        workflow = make_production_hybrid_workflow(5, tool_count=tool_count)
        tool_definitions = _tool_definitions_for_workflow(workflow)
        tool_names = [tool_definition["name"] for tool_definition in tool_definitions]
        assert len(tool_definitions) == tool_count + 2
        assert tool_names[-2:] == ["load_template", "case_resolution"]
        assert len(set(tool_names)) == tool_count + 2


def test_scorer_perfect_trace() -> None:
    case = generate_cases(make_sequential_workflow(5))[0]
    score = score_trace(case, list(case.expected_trace))
    assert score.passed
    assert score.first_divergence_index is None
    assert score.correct_prefix_len == 5
    assert score.terminal_match


def test_scorer_skipped_tool() -> None:
    case = generate_cases(make_sequential_workflow(5))[0]
    actual = list(case.expected_trace)
    del actual[2]
    score = score_trace(case, actual)
    assert not score.passed
    assert score.first_divergence_index == 2


def test_scorer_wrong_branch() -> None:
    case = generate_cases(make_sequential_workflow(10))[0]
    actual = list(case.expected_trace)
    actual[9] = TraceCall(
        tool_name="run_workflow_step",
        arguments={"step_id": "S010B"},
        output="S010B: escalated branch verified",
    )
    score = score_trace(case, actual)
    assert not score.passed
    assert score.first_divergence_index == 9


def test_scorer_wrong_argument() -> None:
    case = generate_cases(make_sequential_workflow(5))[0]
    actual = list(case.expected_trace)
    actual[1] = TraceCall(tool_name="run_workflow_step", arguments={"step_id": "S999"})
    score = score_trace(case, actual)
    assert not score.passed
    assert score.first_divergence_index == 1


def test_scorer_extra_call() -> None:
    case = generate_cases(make_sequential_workflow(5))[0]
    actual = list(case.expected_trace)
    actual.append(TraceCall(tool_name="run_workflow_step", arguments={"step_id": "S999"}))
    score = score_trace(case, actual)
    assert not score.passed
    assert score.first_divergence_index == 5
    assert score.correct_prefix_len == 5


def test_scorer_wrong_terminal_action() -> None:
    case = generate_cases(make_sequential_workflow(5))[0]
    actual = list(case.expected_trace)
    actual[-2] = TraceCall(tool_name="load_template", arguments={"slot": "WRONG"})
    score = score_trace(case, actual)
    assert not score.passed
    assert not score.terminal_match


def test_scorer_diagnoses_text_branch_failure() -> None:
    case = generate_cases(
        make_production_hybrid_workflow(20, tool_count=40, branch_source="text-only")
    )[0]
    divergence_index = next(
        index
        for index, call in enumerate(case.expected_trace)
        if call.decision_source == "text"
    )
    actual = list(case.expected_trace)
    actual[divergence_index] = TraceCall(
        tool_name="wrong_branch_tool",
        arguments={},
    )
    score = score_trace(case, actual)
    assert not score.passed
    assert score.divergence_type == "text_branch"
    assert not score.text_branch_match


def test_scorer_diagnoses_tool_output_branch_failure() -> None:
    case = generate_cases(
        make_production_hybrid_workflow(20, tool_count=40, branch_source="tool-only")
    )[0]
    divergence_index = next(
        index
        for index, call in enumerate(case.expected_trace)
        if call.decision_source == "tool"
    )
    actual = list(case.expected_trace)
    actual[divergence_index] = TraceCall(
        tool_name="wrong_branch_tool",
        arguments={},
    )
    score = score_trace(case, actual)
    assert not score.passed
    assert score.divergence_type == "tool_output_branch"
    assert not score.tool_output_branch_match


def test_cli_mock_runner_smoke(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "run_workflow_eval.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--mock-runner",
            "--workflow-family",
            "production_hybrid",
            "--tool-count",
            "40",
            "--branch-source",
            "mixed",
            "--depths",
            "5,20",
            "--models",
            "mock-model",
            "--reasoning-efforts",
            "medium",
            "--repetitions",
            "1",
            "--parallelism",
            "4",
            "--max-cases-per-depth",
            "1",
            "--output-dir",
            str(tmp_path),
        ],
        check=True,
    )
    records = [json.loads(line) for line in (tmp_path / "runs.jsonl").read_text().splitlines()]
    assert records
    assert records[0]["status"] == "passed"
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "summary.csv").exists()


def test_cli_configurable_tree_mock_runner_smoke(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "run_workflow_eval.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--mock-runner",
            "--workflow-family",
            "configurable_tree",
            "--tool-count",
            "40",
            "--branch-source",
            "mixed",
            "--tree-depth",
            "6",
            "--max-branching-factor",
            "5",
            "--depths",
            "20",
            "--models",
            "mock-model",
            "--reasoning-efforts",
            "medium",
            "--repetitions",
            "1",
            "--parallelism",
            "4",
            "--max-cases-per-depth",
            "2",
            "--output-dir",
            str(tmp_path),
        ],
        check=True,
    )
    records = [json.loads(line) for line in (tmp_path / "runs.jsonl").read_text().splitlines()]
    assert records
    assert {record["workflow_family"] for record in records} == {"configurable_tree"}


def test_cli_effort_policy_auto_mock_runner_smoke(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "run_workflow_eval.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--mock-runner",
            "--workflow-family",
            "configurable_tree",
            "--tool-count",
            "40",
            "--branch-source",
            "mixed",
            "--tree-depth",
            "6",
            "--max-branching-factor",
            "5",
            "--depths",
            "5",
            "--models",
            "gpt-5.4-mini,gpt-4o",
            "--reasoning-efforts",
            "none,low",
            "--effort-policy",
            "auto",
            "--repetitions",
            "1",
            "--parallelism",
            "4",
            "--max-cases-per-depth",
            "1",
            "--output-dir",
            str(tmp_path),
        ],
        check=True,
    )
    records = [json.loads(line) for line in (tmp_path / "runs.jsonl").read_text().splitlines()]
    run_config = json.loads((tmp_path / "run_config.json").read_text())
    assert len(records) == 3
    assert {
        (record["model"], record["reasoning_effort"])
        for record in records
    } == {
        ("gpt-5.4-mini", "none"),
        ("gpt-5.4-mini", "low"),
        ("gpt-4o", "none"),
    }
    assert run_config["expected_run_count"] == 3
    assert run_config["skipped_model_efforts"] == [
        {
            "model": "gpt-4o",
            "reasoning_effort": "low",
            "reason": "model does not support reasoning efforts; auto policy keeps only none",
        }
    ]
