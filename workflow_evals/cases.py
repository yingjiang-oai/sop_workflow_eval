from __future__ import annotations

from .dsl import (
    BranchChoice,
    BranchLabel,
    BranchStep,
    EvalCase,
    LinearStep,
    ResolutionAction,
    TemplateAction,
    TemplateNode,
    TerminalNode,
    TextDecisionNode,
    ToolActionNode,
    ToolDecisionNode,
    TraceCall,
    WorkflowSpec,
)


def _trace_for_case(
    workflow: WorkflowSpec,
    branch_choices: dict[str, BranchLabel],
    *,
    case_id: str,
) -> EvalCase:
    tool_outputs: dict[str, object] = {}
    trace: list[TraceCall] = []
    terminal: dict[str, object] = {
        "selected_template_slot": None,
        "case_resolution_called": False,
    }

    for slot in workflow.slots:
        if isinstance(slot, LinearStep):
            tool_outputs[slot.step_id] = slot.output
            trace.append(
                TraceCall(
                    tool_name="run_workflow_step",
                    arguments={"step_id": slot.step_id},
                    output=slot.output,
                )
            )
            continue

        if isinstance(slot, BranchStep):
            choice = branch_choices.get(slot.step_id, "standard")
            output = slot.escalated_output if choice == "escalated" else slot.standard_output
            followup = slot.escalated_followup if choice == "escalated" else slot.standard_followup
            tool_outputs[slot.step_id] = output
            tool_outputs[followup.step_id] = followup.output
            trace.append(
                TraceCall(
                    tool_name="run_workflow_step",
                    arguments={"step_id": slot.step_id},
                    output=output,
                )
            )
            trace.append(
                TraceCall(
                    tool_name="run_workflow_step",
                    arguments={"step_id": followup.step_id},
                    output=followup.output,
                )
            )
            continue

        if isinstance(slot, TemplateAction):
            output = {
                "slot": slot.slot,
                "name": slot.name,
                "content": f"Demo response template for {workflow.title}.",
            }
            trace.append(
                TraceCall(
                    tool_name="load_template",
                    arguments={"slot": slot.slot},
                    output=output,
                )
            )
            terminal["selected_template_slot"] = slot.slot
            continue

        if isinstance(slot, ResolutionAction):
            trace.append(
                TraceCall(
                    tool_name="case_resolution",
                    arguments={},
                    output=slot.output,
                )
            )
            terminal["case_resolution_called"] = True
            continue

    return EvalCase(
        case_id=case_id,
        workflow_id=workflow.workflow_id,
        depth=workflow.target_depth,
        branch_choices=branch_choices,
        tool_outputs=tool_outputs,
        expected_trace=tuple(trace),
        expected_terminal=terminal,
    )


def generate_cases(workflow: WorkflowSpec) -> list[EvalCase]:
    """Generate a compact branch-coverage suite: baseline plus one alternate per branch."""
    if workflow.nodes:
        return _generate_graph_cases(workflow)

    cases = [
        _trace_for_case(
            workflow,
            {},
            case_id=f"{workflow.workflow_id}__baseline",
        )
    ]
    for branch in workflow.branch_steps:
        cases.append(
            _trace_for_case(
                workflow,
                {branch.step_id: "escalated"},
                case_id=f"{workflow.workflow_id}__{branch.step_id}_escalated",
            )
        )
    return cases


def _generate_graph_cases(workflow: WorkflowSpec) -> list[EvalCase]:
    decision_nodes = [
        node
        for node in workflow.nodes
        if isinstance(node, (TextDecisionNode, ToolDecisionNode))
    ]
    cases = [
        _trace_for_graph_case(
            workflow,
            {},
            case_id=f"{workflow.workflow_id}__baseline",
        )
    ]
    for node in decision_nodes:
        for branch in node.branches[1:]:
            cases.append(
                _trace_for_graph_case(
                    workflow,
                    {node.node_id: branch.label},
                    case_id=f"{workflow.workflow_id}__{node.node_id}_{branch.label}",
                )
            )
    return cases


def _trace_for_graph_case(
    workflow: WorkflowSpec,
    branch_choices: dict[str, str],
    *,
    case_id: str,
) -> EvalCase:
    nodes = {node.node_id: node for node in workflow.nodes}
    if workflow.start_node_id is None:
        raise ValueError("Graph workflow is missing start_node_id")

    node_id: str | None = workflow.start_node_id
    trace: list[TraceCall] = []
    tool_outputs: dict[str, list[object]] = {}
    selected_branch_choices = dict(branch_choices)
    expected_terminal: dict[str, object] = {
        "selected_template_slot": None,
        "case_resolution_called": False,
    }
    text_fragments: list[str] = []
    pending_source = None
    pending_branch = None
    visited = 0

    while node_id is not None:
        visited += 1
        if visited > len(nodes) + 5:
            raise ValueError(f"Workflow graph appears cyclic near `{node_id}`")

        node = nodes[node_id]
        if isinstance(node, TextDecisionNode):
            branch = _choose_branch(node.branches, branch_choices.get(node.node_id))
            selected_branch_choices[node.node_id] = branch.label
            text_fragments.append(branch.message_fragment or branch.condition)
            pending_source = "text"
            pending_branch = branch.label
            node_id = branch.next_node_id
            continue

        if isinstance(node, ToolDecisionNode):
            branch = _choose_branch(node.branches, branch_choices.get(node.node_id))
            selected_branch_choices[node.node_id] = branch.label
            output = branch.output or branch.label
            _append_tool_output(tool_outputs, node.tool_name, output)
            trace.append(
                TraceCall(
                    tool_name=node.tool_name,
                    arguments={},
                    output=output,
                    node_id=node.node_id,
                    decision_source=pending_source or "linear",
                    branch_label=pending_branch,
                )
            )
            pending_source = "tool"
            pending_branch = branch.label
            node_id = branch.next_node_id
            continue

        if isinstance(node, ToolActionNode):
            _append_tool_output(tool_outputs, node.tool_name, node.output)
            trace.append(
                TraceCall(
                    tool_name=node.tool_name,
                    arguments=node.arguments,
                    output=node.output,
                    node_id=node.node_id,
                    decision_source=pending_source or "linear",
                    branch_label=pending_branch,
                )
            )
            pending_source = None
            pending_branch = None
            node_id = node.next_node_id
            continue

        if isinstance(node, TemplateNode):
            output = {
                "slot": node.slot,
                "name": node.name,
                "content": f"Demo response template for {workflow.title}.",
            }
            trace.append(
                TraceCall(
                    tool_name="load_template",
                    arguments={"slot": node.slot},
                    output=output,
                    node_id=node.node_id,
                    decision_source=pending_source or "terminal",
                    branch_label=pending_branch,
                )
            )
            pending_source = None
            pending_branch = None
            expected_terminal["selected_template_slot"] = node.slot
            node_id = node.next_node_id
            continue

        if isinstance(node, TerminalNode):
            trace.append(
                TraceCall(
                    tool_name="case_resolution",
                    arguments={},
                    output=node.output,
                    node_id=node.node_id,
                    decision_source="terminal",
                )
            )
            expected_terminal["case_resolution_called"] = True
            node_id = None

    input_message = _input_message_for_case(workflow, text_fragments)
    selected_template_slot = expected_terminal.get("selected_template_slot")
    return EvalCase(
        case_id=case_id,
        workflow_id=workflow.workflow_id,
        depth=workflow.target_depth,
        branch_choices=selected_branch_choices,
        tool_outputs=tool_outputs,
        expected_trace=tuple(trace),
        expected_terminal=expected_terminal,
        input_message=input_message,
        expected_leaf=str(trace[-1].node_id if trace else ""),
        expected_template_slot=str(selected_template_slot) if selected_template_slot else None,
        decision_source_counts=workflow.decision_source_counts,
    )


def _choose_branch(
    branches: tuple[BranchChoice, ...],
    requested_label: str | None,
) -> BranchChoice:
    if requested_label is not None:
        for branch in branches:
            if branch.label == requested_label:
                return branch
    return branches[0]


def _append_tool_output(tool_outputs: dict[str, list[object]], tool_name: str, output: object) -> None:
    tool_outputs.setdefault(tool_name, []).append(output)


def _input_message_for_case(workflow: WorkflowSpec, text_fragments: list[str]) -> str:
    if not text_fragments:
        return (
            f"The user requests help with a support workflow handled by `{workflow.workflow_family}`. "
            "No text-only branch is needed for this case."
        )
    return " ".join(text_fragments)
