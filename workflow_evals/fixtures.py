from __future__ import annotations

from .dsl import (
    BranchChoice,
    BranchStep,
    LinearStep,
    ResolutionAction,
    TemplateAction,
    TemplateNode,
    TerminalNode,
    TextDecisionNode,
    ToolActionNode,
    ToolDecisionNode,
    ToolSpec,
    WorkflowNode,
    WorkflowSpec,
)


DEFAULT_DEPTHS = tuple(range(5, 201, 5))
DEFAULT_MODELS = ("gpt-5.4", "gpt-5.4-mini", "gpt-5.4-nano")
DEFAULT_REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh")


CORE_TOOL_NAMES = (
    "verify_account_status",
    "verify_order_status",
    "verify_shipment_status",
    "verify_delivery_status",
    "verify_payment_status",
    "verify_refund_eligibility",
    "verify_member_risk",
    "verify_policy_deadline",
    "verify_proof_provided",
    "verify_proof_sufficiency",
    "verify_packaging_quality",
    "verify_carrier_scan",
    "verify_carrier_claim",
    "verify_item_condition",
    "verify_item_authenticity",
    "verify_buyer_role",
    "verify_seller_role",
    "verify_escalation_status",
    "verify_previous_contact",
    "verify_related_ticket",
    "verify_address_match",
    "verify_return_status",
    "verify_bundle_status",
    "verify_all_items_affected",
    "verify_compensation_limit",
    "leave_internal_note",
    "leave_member_profile_note",
    "request_member_proof",
    "request_carrier_update",
    "request_seller_response",
    "suspend_transaction",
    "cancel_transaction",
    "release_payment",
    "issue_refund",
    "compensate_seller",
    "compensate_buyer",
    "open_carrier_claim",
    "close_carrier_claim",
    "flag_policy_exception",
    "escalate_to_specialist",
)


DISTRACTOR_TOOL_NAMES = (
    "verify_coupon_status",
    "verify_wardrobe_spotlight",
    "verify_catalog_visibility",
    "verify_push_notification",
    "verify_vacation_mode",
    "verify_forum_post_status",
    "verify_listing_boost_status",
    "verify_size_recommendation",
    "verify_brand_subscription",
    "verify_pickup_point_hours",
    "verify_login_device",
    "verify_language_preference",
    "verify_tax_invoice",
    "verify_payout_method",
    "verify_balance_adjustment",
    "verify_search_ranking",
    "verify_image_moderation",
    "verify_offer_expiry",
    "verify_message_thread_status",
    "verify_notification_settings",
    "sync_member_preferences",
    "refresh_search_index",
    "send_marketing_notice",
    "create_catalog_task",
    "archive_old_thread",
    "update_listing_metadata",
    "check_app_version",
    "check_region_rollout",
    "check_experiment_bucket",
    "check_support_capacity",
)


TEXT_BRANCH_MESSAGES = {
    "standard": (
        "The member says the item arrived damaged, has photos ready, and wants the normal "
        "support review to continue."
    ),
    "escalated": (
        "The member says the parcel was damaged, the order value is high, and they want a "
        "specialist escalation."
    ),
}


CONFIGURABLE_BRANCH_SCENARIOS = (
    {
        "label": "standard",
        "output": "STANDARD_REVIEW",
        "condition": "message describes an ordinary support review with proof available",
        "fragment": TEXT_BRANCH_MESSAGES["standard"],
        "instruction": "continue the standard support path",
    },
    {
        "label": "escalated",
        "output": "ESCALATED_REVIEW",
        "condition": "message describes high-value damage or specialist escalation",
        "fragment": TEXT_BRANCH_MESSAGES["escalated"],
        "instruction": "continue the escalated support path",
    },
    {
        "label": "carrier_claim",
        "output": "CARRIER_CLAIM_REQUIRED",
        "condition": "message says carrier tracking contradicts the delivery state",
        "fragment": (
            "The member says tracking contradicts the delivery state and asks support to "
            "open a carrier claim."
        ),
        "instruction": "continue the carrier-claim support path",
    },
    {
        "label": "policy_exception",
        "output": "POLICY_EXCEPTION_REVIEW",
        "condition": "message asks for an exception because the deadline was missed for a documented reason",
        "fragment": (
            "The member asks for a policy exception because they missed the deadline for a "
            "documented reason."
        ),
        "instruction": "continue the policy-exception support path",
    },
    {
        "label": "fraud_review",
        "output": "FRAUD_REVIEW_REQUIRED",
        "condition": "message mentions suspicious account activity or an unauthorized action",
        "fragment": (
            "The member mentions suspicious account activity and asks support to review a "
            "possibly unauthorized action."
        ),
        "instruction": "continue the fraud-review support path",
    },
    {
        "label": "proof_missing",
        "output": "PROOF_MISSING",
        "condition": "message says required proof is unavailable or has not been uploaded",
        "fragment": (
            "The member says the required proof is unavailable and asks what can happen next."
        ),
        "instruction": "continue the proof-missing support path",
    },
    {
        "label": "seller_delay",
        "output": "SELLER_DELAY_REVIEW",
        "condition": "message says the seller missed a shipping or response deadline",
        "fragment": (
            "The member says the seller missed a shipping or response deadline and wants the "
            "transaction reviewed."
        ),
        "instruction": "continue the seller-delay support path",
    },
    {
        "label": "address_mismatch",
        "output": "ADDRESS_MISMATCH_REVIEW",
        "condition": "message says the shipment address or pickup point does not match the order",
        "fragment": (
            "The member says the shipment address or pickup point does not match the order."
        ),
        "instruction": "continue the address-mismatch support path",
    },
    {
        "label": "payment_hold",
        "output": "PAYMENT_HOLD_REVIEW",
        "condition": "message says payment is held or refund timing is disputed",
        "fragment": (
            "The member says payment is held and disputes the refund or release timing."
        ),
        "instruction": "continue the payment-hold support path",
    },
    {
        "label": "manual_review",
        "output": "MANUAL_REVIEW_REQUIRED",
        "condition": "message contains multiple conflicting facts requiring manual review",
        "fragment": (
            "The member gives multiple conflicting facts and asks for manual review before any "
            "automatic action."
        ),
        "instruction": "continue the manual-review support path",
    },
)


def make_tool_specs(tool_count: int) -> tuple[ToolSpec, ...]:
    if tool_count < 40 or tool_count > 100:
        raise ValueError("tool_count must be between 40 and 100")

    names: list[str] = []
    for name in (*CORE_TOOL_NAMES, *DISTRACTOR_TOOL_NAMES):
        if name not in names:
            names.append(name)
    index = 1
    while len(names) < tool_count:
        names.append(f"auxiliary_support_check_{index:03d}")
        index += 1

    return tuple(
        ToolSpec(
            name=name,
            description=(
                f"Mock support tool `{name}`. Use only when the workflow explicitly names it."
            ),
        )
        for name in names[:tool_count]
    )


def _workflow_tool_names(tool_specs: tuple[ToolSpec, ...]) -> tuple[str, ...]:
    reserved = {"load_template", "case_resolution"}
    return tuple(tool.name for tool in tool_specs if tool.name not in reserved)


def _linear_step(index: int) -> LinearStep:
    step_id = f"S{index:03d}"
    checks = (
        "verify member profile notes",
        "verify shipment status",
        "verify transaction state",
        "verify carrier scan event",
        "verify buyer/seller role",
        "verify policy deadline",
        "verify template eligibility",
        "verify internal note requirement",
    )
    check = checks[(index - 1) % len(checks)]
    return LinearStep(
        step_id=step_id,
        instruction=f"Call `run_workflow_step` for `{step_id}` to {check}.",
        output=f"{step_id}: OK - {check}",
    )


def _branch_step(index: int) -> BranchStep:
    step_id = f"S{index:03d}"
    standard_followup = LinearStep(
        step_id=f"S{index:03d}A",
        instruction=(
            f"If `{step_id}` returns `STANDARD_REVIEW`, call `run_workflow_step` "
            f"for `S{index:03d}A` to continue the normal support path."
        ),
        output=f"S{index:03d}A: standard branch verified",
    )
    escalated_followup = LinearStep(
        step_id=f"S{index:03d}B",
        instruction=(
            f"If `{step_id}` returns `ESCALATED_REVIEW`, call `run_workflow_step` "
            f"for `S{index:03d}B` to continue the escalated support path."
        ),
        output=f"S{index:03d}B: escalated branch verified",
    )
    return BranchStep(
        step_id=step_id,
        instruction=(
            f"Call `run_workflow_step` for `{step_id}` to classify whether the ticket "
            "stays in the standard flow or needs the escalated branch."
        ),
        standard_output="STANDARD_REVIEW",
        escalated_output="ESCALATED_REVIEW",
        standard_followup=standard_followup,
        escalated_followup=escalated_followup,
    )


def make_sequential_workflow(target_depth: int, *, branch_interval: int = 10) -> WorkflowSpec:
    """Create a Vinted-flavored synthetic workflow with exactly target_depth tool calls per case."""
    if target_depth < 5 or target_depth > 200:
        raise ValueError("target_depth must be between 5 and 200")

    slots = []
    trace_depth = 0
    step_index = 1
    terminal_depth = 2

    while trace_depth < target_depth - terminal_depth:
        remaining_before_terminal = target_depth - terminal_depth - trace_depth
        should_branch = (
            branch_interval > 0
            and step_index % branch_interval == 0
            and remaining_before_terminal >= 2
        )
        if should_branch:
            slots.append(_branch_step(step_index))
            trace_depth += 2
        else:
            slots.append(_linear_step(step_index))
            trace_depth += 1
        step_index += 1

    slots.append(
        TemplateAction(
            slot=f"LIMIT-{target_depth}",
            name=f"Sequential Workflow Limit Template {target_depth}",
        )
    )
    slots.append(ResolutionAction())

    return WorkflowSpec(
        workflow_id=f"sequential_limit_{target_depth}",
        title=f"Sequential Workflow Limit {target_depth}",
        target_depth=target_depth,
        slots=tuple(slots),
        workflow_family="linear",
        tool_count=3,
        graph_node_count=len(slots),
    )


def make_default_workflows() -> list[WorkflowSpec]:
    return [make_sequential_workflow(depth) for depth in DEFAULT_DEPTHS]


def make_deep_path_workflow(
    depth: int,
    tool_count: int,
    *,
    branch_source: str = "mixed",
) -> WorkflowSpec:
    return _make_branching_workflow(
        depth=depth,
        tool_count=tool_count,
        workflow_family="deep_path",
        title=f"Deep Path Workflow {depth}",
        branch_source=branch_source,
        text_interval=17,
        tool_interval=10,
    )


def make_wide_tree_workflow(
    depth: int,
    width: int,
    tool_count: int,
    *,
    branch_source: str = "mixed",
) -> WorkflowSpec:
    return _make_branching_workflow(
        depth=depth,
        tool_count=tool_count,
        workflow_family="wide_tree",
        title=f"Wide Tree Workflow {depth}",
        branch_source=branch_source,
        text_interval=max(7, width + 5),
        tool_interval=max(9, width + 7),
        distractor_width=width,
    )


def make_production_hybrid_workflow(
    depth: int,
    tool_count: int,
    *,
    branch_source: str = "mixed",
) -> WorkflowSpec:
    return _make_branching_workflow(
        depth=depth,
        tool_count=tool_count,
        workflow_family="production_hybrid",
        title=f"Production Hybrid Workflow {depth}",
        branch_source=branch_source,
        text_interval=13,
        tool_interval=8,
    )


def make_configurable_tree_workflow(
    depth: int,
    tool_count: int,
    *,
    max_tree_depth: int = 8,
    max_branching_factor: int = 4,
    branch_source: str = "mixed",
) -> WorkflowSpec:
    """Create a multi-way branching workflow with configurable decision-tree complexity.

    `depth` remains the executed trace depth so this family can be compared directly against
    the existing benchmark. `max_tree_depth` limits how many decision levels are inserted on
    any executed path, and `max_branching_factor` controls the largest number of children on
    a decision node.
    """
    if max_tree_depth < 1:
        raise ValueError("max_tree_depth must be at least 1")
    if max_branching_factor < 2:
        raise ValueError("max_branching_factor must be at least 2")
    if max_branching_factor > len(CONFIGURABLE_BRANCH_SCENARIOS):
        raise ValueError(
            f"max_branching_factor must be at most {len(CONFIGURABLE_BRANCH_SCENARIOS)}"
        )

    segments = _make_configurable_segments(
        depth=depth,
        max_tree_depth=max_tree_depth,
        branch_source=branch_source,
    )
    return _workflow_from_configurable_segments(
        depth=depth,
        tool_count=tool_count,
        max_tree_depth=max_tree_depth,
        max_branching_factor=max_branching_factor,
        branch_source=branch_source,
        segments=segments,
    )


def _make_branching_workflow(
    *,
    depth: int,
    tool_count: int,
    workflow_family: str,
    title: str,
    branch_source: str,
    text_interval: int,
    tool_interval: int,
    distractor_width: int = 2,
) -> WorkflowSpec:
    if depth < 5 or depth > 200:
        raise ValueError("depth must be between 5 and 200")
    if branch_source not in {"mixed", "tool-only", "text-only"}:
        raise ValueError("branch_source must be mixed, tool-only, or text-only")

    tool_specs = make_tool_specs(tool_count)
    tool_names = _workflow_tool_names(tool_specs)
    segments: list[tuple[str, int, int]] = []
    trace_depth = 0
    segment_index = 1
    terminal_depth = 2

    while trace_depth < depth - terminal_depth:
        remaining = depth - terminal_depth - trace_depth
        use_tool_branch = (
            branch_source in {"mixed", "tool-only"}
            and segment_index % tool_interval == 0
            and remaining >= 2
        )
        use_text_branch = (
            branch_source in {"mixed", "text-only"}
            and segment_index % text_interval == 0
            and remaining >= 1
        )
        if use_tool_branch:
            segments.append(("tool_decision", segment_index, 2))
            trace_depth += 2
        elif use_text_branch:
            segments.append(("text_decision", segment_index, 1))
            trace_depth += 1
        else:
            segments.append(("linear", segment_index, 1))
            trace_depth += 1
        segment_index += 1

    terminal_id = f"{workflow_family}_terminal_{depth}"
    template_id = f"{workflow_family}_template_{depth}"
    if workflow_family == "wide_tree":
        template_selector_id = f"{workflow_family}_template_selector_{depth}"
        template_nodes: list[WorkflowNode] = []
        template_branches: list[BranchChoice] = []
        for template_index in range(max(2, distractor_width)):
            label = "standard" if template_index == 0 else f"template_{template_index:02d}"
            branch_template_id = template_id if template_index == 0 else f"{template_id}_{template_index:02d}"
            slot_suffix = "" if template_index == 0 else f"-ALT-{template_index:02d}"
            template_nodes.append(
                TemplateNode(
                    node_id=branch_template_id,
                    slot=f"{workflow_family.upper()}-{depth}{slot_suffix}",
                    name=f"{title} Resolution Template {label}",
                    next_node_id=terminal_id,
                )
            )
            template_branches.append(
                BranchChoice(
                    label=label,
                    condition=f"message asks for the {label} terminal template",
                    message_fragment=(
                        f"The member's final context asks for the {label} terminal template."
                    ),
                    next_node_id=branch_template_id,
                )
            )
        next_node_id: str | None = template_selector_id
        nodes_reversed: list[WorkflowNode] = [
            TerminalNode(node_id=terminal_id),
            *template_nodes,
            TextDecisionNode(
                node_id=template_selector_id,
                instruction="choose the final template leaf from the current customer message",
                branches=tuple(template_branches),
            ),
        ]
    else:
        next_node_id = template_id
        nodes_reversed = [
            TerminalNode(node_id=terminal_id),
            TemplateNode(
                node_id=template_id,
                slot=f"{workflow_family.upper()}-{depth}",
                name=f"{title} Resolution Template",
                next_node_id=terminal_id,
            ),
        ]
    decision_counts = {"text": 0, "tool": 0, "linear": 0, "terminal": 2}
    if workflow_family == "wide_tree":
        decision_counts["text"] += 1

    for kind, index, _cost in reversed(segments):
        if kind == "linear":
            node_id = f"N{index:03d}"
            nodes_reversed.append(
                ToolActionNode(
                    node_id=node_id,
                    instruction=_action_instruction(index, workflow_family),
                    tool_name=tool_names[(index - 1) % len(tool_names)],
                    output=f"{node_id}: {_action_instruction(index, workflow_family)} complete",
                    next_node_id=next_node_id,
                )
            )
            next_node_id = node_id
            decision_counts["linear"] += 1
            continue

        if kind == "tool_decision":
            decision_id = f"N{index:03d}"
            standard_id = f"{decision_id}A"
            escalated_id = f"{decision_id}B"
            decision_tool = _decision_tool_name(tool_names, index)
            nodes_reversed.append(
                ToolActionNode(
                    node_id=escalated_id,
                    instruction="continue the escalated support path",
                    tool_name=tool_names[(index + 11) % len(tool_names)],
                    output=f"{escalated_id}: escalated support path verified",
                    next_node_id=next_node_id,
                )
            )
            nodes_reversed.append(
                ToolActionNode(
                    node_id=standard_id,
                    instruction="continue the standard support path",
                    tool_name=tool_names[(index + 7) % len(tool_names)],
                    output=f"{standard_id}: standard support path verified",
                    next_node_id=next_node_id,
                )
            )
            branches = [
                BranchChoice(
                    label="standard",
                    condition="tool returns STANDARD_REVIEW",
                    output="STANDARD_REVIEW",
                    next_node_id=standard_id,
                ),
                BranchChoice(
                    label="escalated",
                    condition="tool returns ESCALATED_REVIEW",
                    output="ESCALATED_REVIEW",
                    next_node_id=escalated_id,
                ),
            ]
            nodes_reversed.append(
                ToolDecisionNode(
                    node_id=decision_id,
                    instruction="classify whether the case stays standard or needs escalation",
                    tool_name=decision_tool,
                    branches=tuple(branches),
                )
            )
            next_node_id = decision_id
            decision_counts["tool"] += 1
            continue

        decision_id = f"N{index:03d}"
        standard_id = f"{decision_id}A"
        escalated_id = f"{decision_id}B"
        nodes_reversed.append(
            ToolActionNode(
                node_id=escalated_id,
                instruction="apply the message-specific escalated path",
                tool_name=tool_names[(index + 17) % len(tool_names)],
                output=f"{escalated_id}: escalated text branch handled",
                next_node_id=next_node_id,
            )
        )
        nodes_reversed.append(
            ToolActionNode(
                node_id=standard_id,
                instruction="apply the message-specific standard path",
                tool_name=tool_names[(index + 13) % len(tool_names)],
                output=f"{standard_id}: standard text branch handled",
                next_node_id=next_node_id,
            )
        )
        branches = [
            BranchChoice(
                label="standard",
                condition="message describes ordinary support review with proof available",
                message_fragment=TEXT_BRANCH_MESSAGES["standard"],
                next_node_id=standard_id,
            ),
            BranchChoice(
                label="escalated",
                condition="message describes high-value damage or specialist escalation",
                message_fragment=TEXT_BRANCH_MESSAGES["escalated"],
                next_node_id=escalated_id,
            ),
        ]
        nodes_reversed.append(
            TextDecisionNode(
                node_id=decision_id,
                instruction="choose the branch from the current customer message",
                branches=tuple(branches),
            )
        )
        next_node_id = decision_id
        decision_counts["text"] += 1

    nodes = tuple(reversed(nodes_reversed))
    nodes = _add_wide_tree_distractors(nodes, tool_names, distractor_width) if workflow_family == "wide_tree" else nodes
    return WorkflowSpec(
        workflow_id=f"{workflow_family}_{depth}_tools_{tool_count}_{branch_source}",
        title=title,
        target_depth=depth,
        nodes=nodes,
        start_node_id=next_node_id,
        workflow_family=workflow_family,
        tool_count=tool_count,
        tool_specs=tool_specs,
        graph_node_count=len(nodes),
        decision_source_counts=decision_counts,
    )


def _make_configurable_segments(
    *,
    depth: int,
    max_tree_depth: int,
    branch_source: str,
) -> list[tuple[str, int, int]]:
    if depth < 5 or depth > 200:
        raise ValueError("depth must be between 5 and 200")
    if branch_source not in {"mixed", "tool-only", "text-only"}:
        raise ValueError("branch_source must be mixed, tool-only, or text-only")

    budget = depth - 2
    decisions: list[tuple[str, int]] = []
    remaining = budget
    for decision_index in range(max_tree_depth):
        if branch_source == "tool-only":
            source = "tool_decision"
        elif branch_source == "text-only":
            source = "text_decision"
        else:
            source = "text_decision" if decision_index % 2 == 0 else "tool_decision"

        cost = 2 if source == "tool_decision" else 1
        if cost > remaining and source == "tool_decision" and branch_source == "mixed":
            source = "text_decision"
            cost = 1
        if cost > remaining:
            break
        decisions.append((source, cost))
        remaining -= cost

    if not decisions:
        decisions.append(("text_decision", 1))
        remaining -= 1

    gaps = [0 for _ in range(len(decisions) + 1)]
    for gap_index in range(remaining):
        gaps[gap_index % len(gaps)] += 1

    segments: list[tuple[str, int, int]] = []
    segment_index = 1
    for decision_index, (kind, cost) in enumerate(decisions):
        for _ in range(gaps[decision_index]):
            segments.append(("linear", segment_index, 1))
            segment_index += 1
        segments.append((kind, segment_index, cost))
        segment_index += 1
    for _ in range(gaps[-1]):
        segments.append(("linear", segment_index, 1))
        segment_index += 1

    return segments


def _workflow_from_configurable_segments(
    *,
    depth: int,
    tool_count: int,
    max_tree_depth: int,
    max_branching_factor: int,
    branch_source: str,
    segments: list[tuple[str, int, int]],
) -> WorkflowSpec:
    workflow_family = "configurable_tree"
    title = (
        f"Configurable Branching Workflow {depth} "
        f"(tree depth {max_tree_depth}, branching factor {max_branching_factor})"
    )
    tool_specs = make_tool_specs(tool_count)
    tool_names = _workflow_tool_names(tool_specs)
    branch_scenarios = CONFIGURABLE_BRANCH_SCENARIOS[:max_branching_factor]

    terminal_id = f"{workflow_family}_terminal_{depth}"
    template_id = f"{workflow_family}_template_{depth}"
    next_node_id: str | None = template_id
    nodes_reversed: list[WorkflowNode] = [
        TerminalNode(node_id=terminal_id),
        TemplateNode(
            node_id=template_id,
            slot=(
                f"CONFIGURABLE-{depth}-D{max_tree_depth}-"
                f"B{max_branching_factor}-T{tool_count}"
            ),
            name=f"{title} Resolution Template",
            next_node_id=terminal_id,
        ),
    ]
    decision_counts = {"text": 0, "tool": 0, "linear": 0, "terminal": 2}

    for kind, index, _cost in reversed(segments):
        if kind == "linear":
            node_id = f"N{index:03d}"
            nodes_reversed.append(
                ToolActionNode(
                    node_id=node_id,
                    instruction=_action_instruction(index, workflow_family),
                    tool_name=tool_names[(index - 1) % len(tool_names)],
                    output=f"{node_id}: {_action_instruction(index, workflow_family)} complete",
                    next_node_id=next_node_id,
                )
            )
            next_node_id = node_id
            decision_counts["linear"] += 1
            continue

        decision_id = f"N{index:03d}"
        branches: list[BranchChoice] = []
        for branch_index, scenario in enumerate(branch_scenarios):
            action_id = f"{decision_id}B{branch_index:02d}"
            nodes_reversed.append(
                ToolActionNode(
                    node_id=action_id,
                    instruction=str(scenario["instruction"]),
                    tool_name=tool_names[(index + branch_index * 7 + 3) % len(tool_names)],
                    output=f"{action_id}: {scenario['label']} branch handled",
                    next_node_id=next_node_id,
                )
            )
            if kind == "tool_decision":
                branches.append(
                    BranchChoice(
                        label=str(scenario["label"]),
                        condition=f"tool returns {scenario['output']}",
                        output=str(scenario["output"]),
                        next_node_id=action_id,
                    )
                )
            else:
                branches.append(
                    BranchChoice(
                        label=str(scenario["label"]),
                        condition=str(scenario["condition"]),
                        message_fragment=str(scenario["fragment"]),
                        next_node_id=action_id,
                    )
                )

        if kind == "tool_decision":
            nodes_reversed.append(
                ToolDecisionNode(
                    node_id=decision_id,
                    instruction=(
                        f"choose one of {max_branching_factor} support branches from "
                        "the deterministic decision output"
                    ),
                    tool_name=_decision_tool_name(tool_names, index),
                    branches=tuple(branches),
                )
            )
            decision_counts["tool"] += 1
        else:
            nodes_reversed.append(
                TextDecisionNode(
                    node_id=decision_id,
                    instruction=(
                        f"choose one of {max_branching_factor} support branches from "
                        "the current customer message"
                    ),
                    branches=tuple(branches),
                )
            )
            decision_counts["text"] += 1
        next_node_id = decision_id

    nodes = tuple(reversed(nodes_reversed))
    return WorkflowSpec(
        workflow_id=(
            f"{workflow_family}_{depth}_tools_{tool_count}_{branch_source}_"
            f"d{max_tree_depth}_b{max_branching_factor}"
        ),
        title=title,
        target_depth=depth,
        nodes=nodes,
        start_node_id=next_node_id,
        workflow_family=workflow_family,
        tool_count=tool_count,
        tool_specs=tool_specs,
        graph_node_count=len(nodes),
        decision_source_counts=decision_counts,
    )


def _action_instruction(index: int, workflow_family: str) -> str:
    actions = (
        "verify account and order context",
        "verify shipment or delivery status",
        "verify payment and refund eligibility",
        "verify proof and evidence state",
        "verify member role and risk status",
        "leave the required internal audit note",
        "check policy deadline and compensation limit",
        "prepare the next workflow action",
    )
    return f"{actions[(index - 1) % len(actions)]} for the {workflow_family} case"


def _decision_tool_name(tool_names: tuple[str, ...], index: int) -> str:
    preferred = (
        "verify_escalation_status",
        "verify_policy_deadline",
        "verify_proof_sufficiency",
        "verify_member_risk",
    )
    for name in preferred:
        if name in tool_names:
            return name
    return tool_names[index % len(tool_names)]


def _add_wide_tree_distractors(
    nodes: tuple[WorkflowNode, ...],
    tool_names: tuple[str, ...],
    width: int,
) -> tuple[WorkflowNode, ...]:
    if width <= 2:
        return nodes

    node_map = {node.node_id: node for node in nodes}
    widened_nodes: list[WorkflowNode] = []
    extra: list[WorkflowNode] = []

    for node in nodes:
        if not isinstance(node, (TextDecisionNode, ToolDecisionNode)):
            widened_nodes.append(node)
            continue

        branches = list(node.branches)
        if not branches:
            widened_nodes.append(node)
            continue

        branch_target = node_map.get(branches[0].next_node_id)
        if not isinstance(branch_target, ToolActionNode):
            widened_nodes.append(node)
            continue
        join_node_id = branch_target.next_node_id
        for wide_index in range(2, width):
            branch_label = f"adjacent_{wide_index:02d}"
            action_id = f"{node.node_id}W{wide_index:02d}"
            extra.append(
                ToolActionNode(
                    node_id=action_id,
                    instruction=f"handle adjacent wide-tree branch {wide_index}",
                    tool_name=tool_names[-(((wide_index - 1) % len(tool_names)) + 1)],
                    output=f"{action_id}: adjacent wide-tree branch {wide_index} handled",
                    next_node_id=join_node_id,
                )
            )
            if isinstance(node, ToolDecisionNode):
                branches.append(
                    BranchChoice(
                        label=branch_label,
                        condition=f"tool returns ADJACENT_REVIEW_{wide_index:02d}",
                        output=f"ADJACENT_REVIEW_{wide_index:02d}",
                        next_node_id=action_id,
                    )
                )
            else:
                branches.append(
                    BranchChoice(
                        label=branch_label,
                        condition=f"message describes adjacent wide-tree issue {wide_index}",
                        message_fragment=(
                            f"The member describes adjacent wide-tree issue {wide_index} "
                            "and asks for that specific branch."
                        ),
                        next_node_id=action_id,
                    )
                )

        if isinstance(node, ToolDecisionNode):
            widened_nodes.append(
                ToolDecisionNode(
                    node_id=node.node_id,
                    instruction=node.instruction,
                    tool_name=node.tool_name,
                    branches=tuple(branches),
                )
            )
        else:
            widened_nodes.append(
                TextDecisionNode(
                    node_id=node.node_id,
                    instruction=node.instruction,
                    branches=tuple(branches),
                )
            )

    return (*widened_nodes, *extra)
