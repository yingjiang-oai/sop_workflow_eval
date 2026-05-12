from __future__ import annotations

from .dsl import (
    BranchStep,
    LinearStep,
    ResolutionAction,
    TemplateAction,
    TemplateNode,
    TerminalNode,
    TextDecisionNode,
    ToolActionNode,
    ToolDecisionNode,
    WorkflowSpec,
)


def compile_workflow_prompt(workflow: WorkflowSpec) -> str:
    if workflow.nodes:
        return _compile_graph_prompt(workflow)

    lines = [
        f"# {workflow.title}",
        "",
        "You are running a Vinted-style customer support workflow.",
        "Execute the workflow exactly in order. Do not skip steps.",
        "",
        "Available tools:",
        "- `run_workflow_step(step_id)`: run one mock internal support check.",
        "- `load_template(slot)`: load the selected customer response template.",
        "- `case_resolution()`: mark the ticket solved.",
        "",
        "Execution rules:",
        "- For every numbered workflow step, call the named tool with the exact argument shown.",
        "- Use tool outputs to choose branch follow-up steps.",
        "- After the final internal check, call `load_template`, then `case_resolution`.",
        "- Return a short final message only after all required tool calls have completed.",
        "",
        "Workflow:",
    ]

    visible_index = 1
    for slot in workflow.slots:
        if isinstance(slot, LinearStep):
            lines.append(f"{visible_index}. {slot.instruction}")
            visible_index += 1
            continue

        if isinstance(slot, BranchStep):
            lines.append(f"{visible_index}. {slot.instruction}")
            visible_index += 1
            lines.append(f"{visible_index}. {slot.standard_followup.instruction}")
            visible_index += 1
            lines.append(f"{visible_index}. {slot.escalated_followup.instruction}")
            visible_index += 1
            continue

        if isinstance(slot, TemplateAction):
            lines.append(
                f"{visible_index}. Call `load_template` with slot `{slot.slot}` "
                f"({slot.name})."
            )
            visible_index += 1
            continue

        if isinstance(slot, ResolutionAction):
            lines.append(f"{visible_index}. Call `case_resolution`.")
            visible_index += 1

    return "\n".join(lines)


def _compile_graph_prompt(workflow: WorkflowSpec) -> str:
    tool_names = ", ".join(tool.name for tool in workflow.tool_specs)
    lines = [
        f"# {workflow.title}",
        "",
        "You are running a production-style branching workflow.",
        "Execute exactly one path through the decision tree. Do not call tools from branches that were not selected.",
        "",
        "Available named tools:",
        tool_names,
        "",
        "Always available terminal tools:",
        "- `load_template(slot)`: load the selected response template.",
        "- `case_resolution()`: mark the case solved.",
        "",
        "Execution rules:",
        "- Start at the listed start node.",
        "- If a node says to choose from message text, choose the matching branch from the current message without calling a tool for that decision.",
        "- If a node says to call a decision tool, call that exact named tool and use its output to choose the next branch.",
        "- For action nodes, call the exact named tool shown.",
        "- Follow node ids exactly until the template and terminal nodes are complete.",
        "- Return a short final message only after all required tool calls have completed.",
        "",
        f"Start node: `{workflow.start_node_id}`",
        "",
        "Decision tree:",
    ]
    for node in workflow.nodes:
        if isinstance(node, TextDecisionNode):
            lines.append(f"- `{node.node_id}` TEXT_DECISION: {node.instruction}.")
            for branch in node.branches:
                lines.append(
                    f"  - If {branch.condition}, go to `{branch.next_node_id}` "
                    f"(branch `{branch.label}`)."
                )
            continue

        if isinstance(node, ToolDecisionNode):
            lines.append(
                f"- `{node.node_id}` TOOL_DECISION: call `{node.tool_name}` to {node.instruction}."
            )
            for branch in node.branches:
                output = f" returns `{branch.output}`" if branch.output is not None else ""
                lines.append(
                    f"  - If `{node.tool_name}`{output}, go to `{branch.next_node_id}` "
                    f"(branch `{branch.label}`)."
                )
            continue

        if isinstance(node, ToolActionNode):
            next_text = f" Then go to `{node.next_node_id}`." if node.next_node_id else ""
            lines.append(
                f"- `{node.node_id}` ACTION: call `{node.tool_name}` to {node.instruction}.{next_text}"
            )
            continue

        if isinstance(node, TemplateNode):
            lines.append(
                f"- `{node.node_id}` TEMPLATE: call `load_template` with slot `{node.slot}` "
                f"({node.name}). Then go to `{node.next_node_id}`."
            )
            continue

        if isinstance(node, TerminalNode):
            lines.append(f"- `{node.node_id}` TERMINAL: call `case_resolution`.")

    return "\n".join(lines)
