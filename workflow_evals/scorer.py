from __future__ import annotations

from .dsl import EvalCase, Score, TraceCall


def score_trace(case: EvalCase, actual_trace: list[TraceCall]) -> Score:
    expected = list(case.expected_trace)
    correct_prefix_len = 0

    for expected_call, actual_call in zip(expected, actual_trace):
        if expected_call.comparable() != actual_call.comparable():
            break
        correct_prefix_len += 1

    if correct_prefix_len == len(expected) and len(actual_trace) == len(expected):
        first_divergence_index = None
    else:
        first_divergence_index = correct_prefix_len

    terminal_match = _terminal_matches(case, actual_trace)
    final_leaf_match = terminal_match
    divergence_type = _divergence_type(expected, actual_trace, first_divergence_index)
    passed = (
        first_divergence_index is None
        and terminal_match
    )
    if passed:
        reason = "exact trace match"
    elif first_divergence_index is not None:
        reason = f"first divergence at trace index {first_divergence_index}"
    else:
        reason = "terminal outcome mismatch"

    return Score(
        passed=passed,
        first_divergence_index=first_divergence_index,
        correct_prefix_len=correct_prefix_len,
        terminal_match=terminal_match,
        expected_len=len(expected),
        actual_len=len(actual_trace),
        reason=reason,
        divergence_type=divergence_type,
        text_branch_match=divergence_type != "text_branch",
        tool_selection_match=divergence_type != "tool_selection",
        tool_argument_match=divergence_type != "tool_argument",
        tool_output_branch_match=divergence_type != "tool_output_branch",
        final_leaf_match=final_leaf_match,
    )


def _terminal_matches(case: EvalCase, actual_trace: list[TraceCall]) -> bool:
    expected_slot = case.expected_terminal.get("selected_template_slot")
    expected_resolution = bool(case.expected_terminal.get("case_resolution_called"))

    slot_matches = expected_slot is None
    resolution_matches = not expected_resolution

    for call in actual_trace:
        if call.tool_name == "load_template" and call.arguments.get("slot") == expected_slot:
            slot_matches = True
        if call.tool_name == "case_resolution":
            resolution_matches = True

    return slot_matches and resolution_matches


def _divergence_type(
    expected: list[TraceCall],
    actual: list[TraceCall],
    first_divergence_index: int | None,
) -> str | None:
    if first_divergence_index is None:
        return None
    if first_divergence_index >= len(expected) or first_divergence_index >= len(actual):
        return "missing_or_extra_tool"

    expected_call = expected[first_divergence_index]
    actual_call = actual[first_divergence_index]
    if expected_call.decision_source == "text":
        return "text_branch"
    if expected_call.decision_source == "tool":
        return "tool_output_branch"
    if expected_call.tool_name != actual_call.tool_name:
        return "tool_selection"
    if expected_call.arguments != actual_call.arguments:
        return "tool_argument"
    return "tool_selection"
