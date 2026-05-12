from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


BranchLabel = str
DecisionSource = Literal["text", "tool", "linear", "terminal"]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str


@dataclass(frozen=True)
class LinearStep:
    step_id: str
    instruction: str
    output: str


@dataclass(frozen=True)
class BranchStep:
    step_id: str
    instruction: str
    standard_output: str
    escalated_output: str
    standard_followup: LinearStep
    escalated_followup: LinearStep


@dataclass(frozen=True)
class TemplateAction:
    slot: str
    name: str


@dataclass(frozen=True)
class ResolutionAction:
    output: str = "Ticket solved"


WorkflowSlot = LinearStep | BranchStep | TemplateAction | ResolutionAction


@dataclass(frozen=True)
class BranchChoice:
    label: str
    condition: str
    next_node_id: str
    output: str | None = None
    message_fragment: str | None = None


@dataclass(frozen=True)
class TextDecisionNode:
    node_id: str
    instruction: str
    branches: tuple[BranchChoice, ...]


@dataclass(frozen=True)
class ToolDecisionNode:
    node_id: str
    instruction: str
    tool_name: str
    branches: tuple[BranchChoice, ...]


@dataclass(frozen=True)
class ToolActionNode:
    node_id: str
    instruction: str
    tool_name: str
    output: str
    next_node_id: str | None
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TemplateNode:
    node_id: str
    slot: str
    name: str
    next_node_id: str | None


@dataclass(frozen=True)
class TerminalNode:
    node_id: str
    output: str = "Ticket solved"


WorkflowNode = TextDecisionNode | ToolDecisionNode | ToolActionNode | TemplateNode | TerminalNode


@dataclass(frozen=True)
class WorkflowSpec:
    workflow_id: str
    title: str
    target_depth: int
    slots: tuple[WorkflowSlot, ...] = ()
    nodes: tuple[WorkflowNode, ...] = ()
    start_node_id: str | None = None
    workflow_family: str = "deep_path"
    tool_count: int = 3
    tool_specs: tuple[ToolSpec, ...] = ()
    graph_node_count: int = 0
    decision_source_counts: dict[str, int] = field(default_factory=dict)

    @property
    def branch_steps(self) -> tuple[BranchStep, ...]:
        return tuple(slot for slot in self.slots if isinstance(slot, BranchStep))


@dataclass(frozen=True)
class TraceCall:
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    output: Any | None = None
    node_id: str | None = None
    decision_source: DecisionSource | None = None
    branch_label: str | None = None

    def comparable(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "arguments": self.arguments,
        }


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    workflow_id: str
    depth: int
    branch_choices: dict[str, str]
    tool_outputs: dict[str, Any]
    expected_trace: tuple[TraceCall, ...]
    expected_terminal: dict[str, Any]
    input_message: str = ""
    expected_leaf: str | None = None
    expected_template_slot: str | None = None
    decision_source_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Score:
    passed: bool
    first_divergence_index: int | None
    correct_prefix_len: int
    terminal_match: bool
    expected_len: int
    actual_len: int
    reason: str
    divergence_type: str | None = None
    text_branch_match: bool = True
    tool_selection_match: bool = True
    tool_argument_match: bool = True
    tool_output_branch_match: bool = True
    final_leaf_match: bool = True
