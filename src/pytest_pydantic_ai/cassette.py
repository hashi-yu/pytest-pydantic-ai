import json
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from pydantic import TypeAdapter
from pydantic_ai import Agent, capture_run_messages
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter, ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel

from .assertions import extract_tool_calls
from .models import CassetteFile, ReplayMode


class CassetteMissingError(FileNotFoundError):
    pass


class CassetteExhaustedError(AssertionError):
    pass


def save_cassette(path: Path, messages: list[ModelMessage]) -> None:
    responses = [m for m in messages if isinstance(m, ModelResponse)]
    if not responses:
        raise ValueError(f"No model responses to record in {path}")
    cassette = CassetteFile(
        schema_version=1,
        model_responses=json.loads(ModelMessagesTypeAdapter.dump_json(responses)),
        recorded_tool_calls=[asdict(call) for call in extract_tool_calls(responses)],
    )
    data = json.dumps(asdict(cassette), indent=2, sort_keys=True, ensure_ascii=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data + "\n", encoding="utf-8")


def load_cassette(path: Path) -> CassetteFile:
    try:
        raw = path.read_bytes()
    except FileNotFoundError as error:
        raise CassetteMissingError(
            f"Missing cassette {path}. Record with --pydantic-ai-record=missing"
        ) from error
    cassette = TypeAdapter(CassetteFile).validate_json(raw, strict=True)
    if cassette.schema_version != 1:
        raise ValueError(
            f"Unsupported cassette schema {cassette.schema_version} in {path}"
        )
    return cassette


class Replay:
    def __init__(self, path: Path):
        self.path = path
        cassette = load_cassette(path)
        messages = ModelMessagesTypeAdapter.validate_json(
            json.dumps(cassette.model_responses)
        )
        self.responses: deque[ModelResponse] = deque()
        for message in messages:
            if not isinstance(message, ModelResponse):
                raise TypeError(f"Expected only model responses in {path}")
            self.responses.append(message)
        self.model = FunctionModel(self.respond)

    async def respond(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> ModelResponse:
        if not self.responses:
            raise CassetteExhaustedError(f"No more responses in {self.path}")
        return self.responses.popleft()

    def assert_consumed(self) -> None:
        if self.responses:
            raise AssertionError(
                f"{self.path} has {len(self.responses)} unused response(s)"
            )


@contextmanager
def use_cassette(agent: Agent, path: Path, mode: ReplayMode):
    record = mode == ReplayMode.REWRITE or (
        mode == ReplayMode.RECORD and not path.exists()
    )
    with capture_run_messages() as messages:
        if record:
            yield messages
            save_cassette(path, messages)
        else:
            replay = Replay(path)
            with agent.override(model=replay.model):
                yield messages
            replay.assert_consumed()
