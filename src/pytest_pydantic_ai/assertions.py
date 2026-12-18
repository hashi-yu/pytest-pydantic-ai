from collections.abc import Iterable, Sequence

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.usage import RunUsage

from .models import ToolCallRecord, UsageBudget


def extract_tool_calls(messages: Iterable[ModelMessage]) -> list[ToolCallRecord]:
    return [
        ToolCallRecord(part.tool_name, part.args if part.args is not None else {})
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ]


def assert_tool_sequence(
    messages: Iterable[ModelMessage], expected_names: Sequence[str], strict: bool = True
) -> None:
    actual = [call.tool_name for call in extract_tool_calls(messages)]
    expected = list(expected_names)
    remaining = iter(actual)
    if actual == expected or (
        not strict and all(name in remaining for name in expected)
    ):
        return
    kind = "sequence" if strict else "subsequence"
    raise AssertionError(f"Expected tool {kind} {expected!r}, got {actual!r}")


def assert_usage_within(usage: RunUsage, budget: UsageBudget) -> None:
    violations = []
    for name in ("input_tokens", "output_tokens", "requests", "tool_calls"):
        limit = getattr(budget, f"max_{name}")
        if limit is not None:
            actual = getattr(usage, name)
            if actual > limit:
                violations.append(f"{name} {actual} > {limit}")
    if violations:
        raise AssertionError("Usage budget exceeded: " + ", ".join(violations))
