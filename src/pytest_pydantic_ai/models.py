from dataclasses import dataclass
from enum import StrEnum


class ReplayMode(StrEnum):
    REPLAY = "none"
    RECORD = "missing"
    REWRITE = "rewrite"


@dataclass(frozen=True)
class UsageBudget:
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_requests: int | None = None
    max_tool_calls: int | None = None


@dataclass(frozen=True)
class CassetteFile:
    schema_version: int
    model_responses: list[dict]
    recorded_tool_calls: list[dict]


@dataclass(frozen=True)
class ToolCallRecord:
    tool_name: str
    args: dict | str
