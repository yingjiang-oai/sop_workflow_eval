from __future__ import annotations

import json
import time
from dataclasses import asdict
from typing import Any

from .compiler import compile_workflow_prompt
from .dsl import EvalCase, ToolSpec, TraceCall, WorkflowSpec
from .scorer import score_trace


TOOL_DEFINITIONS = [
    {
        "type": "function",
        "name": "run_workflow_step",
        "description": "Run one deterministic mock Vinted internal workflow step by step_id.",
        "parameters": {
            "type": "object",
            "properties": {
                "step_id": {
                    "type": "string",
                    "description": "The exact workflow step id to execute, such as S001.",
                }
            },
            "required": ["step_id"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "load_template",
        "description": "Load a deterministic customer support template by slot.",
        "parameters": {
            "type": "object",
            "properties": {
                "slot": {
                    "type": "string",
                    "description": "The exact template slot selected by the workflow.",
                }
            },
            "required": ["slot"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "case_resolution",
        "description": "Record that the mock customer support case is solved.",
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
]

NON_REASONING_MODELS = {
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-4.1",
    "gpt-4.1-mini",
}


class MockToolExecutor:
    def __init__(self, case: EvalCase):
        self.case = case
        self.call_counts: dict[str, int] = {}

    def execute(self, name: str, arguments: dict[str, Any]) -> Any:
        if name == "run_workflow_step":
            step_id = str(arguments.get("step_id", ""))
            if step_id not in self.case.tool_outputs:
                return f"ERROR: unknown or out-of-order step_id `{step_id}`"
            return self.case.tool_outputs[step_id]

        if name == "load_template":
            slot = str(arguments.get("slot", ""))
            expected_slot = self.case.expected_terminal.get("selected_template_slot")
            if slot != expected_slot:
                return {
                    "error": f"unexpected template slot `{slot}`; expected `{expected_slot}`",
                }
            return {
                "slot": slot,
                "name": f"Sequential Workflow Limit Template {self.case.depth}",
                "content": f"Demo response template for depth {self.case.depth}.",
            }

        if name == "case_resolution":
            return "Ticket solved"

        if name in self.case.tool_outputs:
            output = self.case.tool_outputs[name]
            if isinstance(output, list):
                index = self.call_counts.get(name, 0)
                self.call_counts[name] = index + 1
                if index < len(output):
                    return output[index]
                return f"ERROR: no mock output left for `{name}` call {index + 1}"
            return output

        return f"ERROR: unknown tool `{name}`"


class OpenAIWorkflowRunner:
    def __init__(self, *, max_extra_tool_calls: int = 10):
        self.max_extra_tool_calls = max_extra_tool_calls

    def run(
        self,
        *,
        workflow: WorkflowSpec,
        case: EvalCase,
        model: str,
        reasoning_effort: str,
        repetition: int,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        actual_trace: list[TraceCall] = []
        usage: dict[str, Any] | None = None

        try:
            from openai import OpenAI
        except ImportError as exc:
            return self._error_record(
                workflow=workflow,
                case=case,
                model=model,
                reasoning_effort=reasoning_effort,
                repetition=repetition,
                started=started,
                error=f"openai package is not installed: {exc}",
            )

        client = OpenAI()
        executor = MockToolExecutor(case)
        prompt = compile_workflow_prompt(workflow)
        if case.input_message:
            prompt = (
                f"{prompt}\n\n"
                "Current input message:\n"
                f"{case.input_message}\n\n"
                "Use this message for text-decision nodes."
            )
        instructions = (
            "You are an exact workflow executor. Use tools for every workflow step. "
            "Do not summarize or stop early. Keep going until the template is loaded "
            "and case_resolution has been called."
        )
        previous_response_id: str | None = None
        next_input: Any = prompt
        max_tool_calls = len(case.expected_trace) + self.max_extra_tool_calls

        try:
            while len(actual_trace) < max_tool_calls:
                request: dict[str, Any] = {
                    "model": model,
                    "instructions": instructions,
                    "input": next_input,
                    "tools": _tool_definitions_for_workflow(workflow),
                    "tool_choice": "auto",
                }
                reasoning = _reasoning_request(model, reasoning_effort)
                if reasoning is not None:
                    request["reasoning"] = reasoning
                if previous_response_id is not None:
                    request["previous_response_id"] = previous_response_id

                response = client.responses.create(**request)
                previous_response_id = _field(response, "id")
                usage = _jsonable(_field(response, "usage"))
                calls = _function_calls(response)
                if not calls:
                    break

                tool_outputs = []
                for call in calls:
                    name = str(_field(call, "name") or "")
                    call_id = str(_field(call, "call_id") or _field(call, "id") or "")
                    arguments = _parse_arguments(_field(call, "arguments"))
                    output = executor.execute(name, arguments)
                    actual_trace.append(
                        TraceCall(
                            tool_name=name,
                            arguments=arguments,
                            output=output,
                        )
                    )
                    tool_outputs.append(
                        {
                            "type": "function_call_output",
                            "call_id": call_id,
                            "output": output if isinstance(output, str) else json.dumps(output),
                        }
                    )
                next_input = tool_outputs

            score = score_trace(case, actual_trace)
            status = "passed" if score.passed else "failed"
            return _record(
                workflow=workflow,
                case=case,
                model=model,
                reasoning_effort=reasoning_effort,
                repetition=repetition,
                status=status,
                actual_trace=actual_trace,
                score=score,
                latency_seconds=time.perf_counter() - started,
                usage=usage,
                error=None,
            )
        except Exception as exc:
            if _looks_unavailable(exc):
                status = "unavailable"
            else:
                status = "error"
            return _record(
                workflow=workflow,
                case=case,
                model=model,
                reasoning_effort=reasoning_effort,
                repetition=repetition,
                status=status,
                actual_trace=actual_trace,
                score=None,
                latency_seconds=time.perf_counter() - started,
                usage=usage,
                error=str(exc),
            )

    def _error_record(
        self,
        *,
        workflow: WorkflowSpec,
        case: EvalCase,
        model: str,
        reasoning_effort: str,
        repetition: int,
        started: float,
        error: str,
    ) -> dict[str, Any]:
        return _record(
            workflow=workflow,
            case=case,
            model=model,
            reasoning_effort=reasoning_effort,
            repetition=repetition,
            status="error",
            actual_trace=[],
            score=None,
            latency_seconds=time.perf_counter() - started,
            usage=None,
            error=error,
        )


class MockWorkflowRunner:
    """Deterministic runner for CLI smoke tests without API credentials."""

    def run(
        self,
        *,
        workflow: WorkflowSpec,
        case: EvalCase,
        model: str,
        reasoning_effort: str,
        repetition: int,
    ) -> dict[str, Any]:
        actual_trace = list(case.expected_trace)
        score = score_trace(case, actual_trace)
        return _record(
            workflow=workflow,
            case=case,
            model=model,
            reasoning_effort=reasoning_effort,
            repetition=repetition,
            status="passed",
            actual_trace=actual_trace,
            score=score,
            latency_seconds=0.0,
            usage=None,
            error=None,
        )


def _record(
    *,
    workflow: WorkflowSpec,
    case: EvalCase,
    model: str,
    reasoning_effort: str,
    repetition: int,
    status: str,
    actual_trace: list[TraceCall],
    score: Any | None,
    latency_seconds: float,
    usage: dict[str, Any] | None,
    error: str | None,
) -> dict[str, Any]:
    return {
        "workflow_id": workflow.workflow_id,
        "case_id": case.case_id,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "depth": workflow.target_depth,
        "workflow_family": workflow.workflow_family,
        "tool_count": workflow.tool_count,
        "graph_node_count": workflow.graph_node_count or len(workflow.nodes) or len(workflow.slots),
        "executed_depth": case.depth,
        "decision_source_counts": case.decision_source_counts or workflow.decision_source_counts,
        "input_message": case.input_message,
        "expected_leaf": case.expected_leaf,
        "expected_template_slot": case.expected_template_slot,
        "repetition": repetition,
        "status": status,
        "expected_trace": [asdict(call) for call in case.expected_trace],
        "actual_trace": [asdict(call) for call in actual_trace],
        "score": asdict(score) if score is not None else None,
        "latency_seconds": latency_seconds,
        "usage": usage,
        "error": error,
    }


def _tool_definitions_for_workflow(workflow: WorkflowSpec) -> list[dict[str, Any]]:
    if not workflow.tool_specs:
        return TOOL_DEFINITIONS
    return [
        *[_tool_definition_for_spec(tool_spec) for tool_spec in workflow.tool_specs],
        _load_template_tool_definition(),
        _case_resolution_tool_definition(),
    ]


def _tool_definition_for_spec(tool_spec: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "name": tool_spec.name,
        "description": tool_spec.description,
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    }


def _load_template_tool_definition() -> dict[str, Any]:
    return TOOL_DEFINITIONS[1]


def _case_resolution_tool_definition() -> dict[str, Any]:
    return TOOL_DEFINITIONS[2]


def _reasoning_request(model: str, reasoning_effort: str) -> dict[str, str] | None:
    if reasoning_effort == "none" and model in NON_REASONING_MODELS:
        return None
    return {"effort": reasoning_effort}


def _field(value: Any, name: str) -> Any:
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def _jsonable(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return {str(key): _jsonable(inner) for key, inner in value.items()}
    if isinstance(value, list):
        return [_jsonable(inner) for inner in value]
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _function_calls(response: Any) -> list[Any]:
    output = _field(response, "output") or []
    return [item for item in output if _field(item, "type") == "function_call"]


def _parse_arguments(raw_arguments: Any) -> dict[str, Any]:
    if isinstance(raw_arguments, dict):
        return raw_arguments
    if not raw_arguments:
        return {}
    try:
        parsed = json.loads(str(raw_arguments))
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _looks_unavailable(exc: Exception) -> bool:
    text = str(exc).lower()
    if any(marker in text for marker in ("unknown model", "model_not_found")):
        return True
    if any(marker in text for marker in ("unsupported", "not supported", "does not support")):
        return "model" in text or "reasoning" in text or "effort" in text
    if "invalid value" in text:
        return "model" in text or "reasoning" in text or "effort" in text
    return False
