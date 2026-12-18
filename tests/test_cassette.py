import json
import socket

import pytest
from pydantic import BaseModel
from pydantic_ai import Agent, capture_run_messages
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage, RunUsage

from pytest_pydantic_ai import ReplayMode, ToolCallRecord, UsageBudget
from pytest_pydantic_ai.assertions import (
    assert_tool_sequence,
    assert_usage_within,
    extract_tool_calls,
)
from pytest_pydantic_ai.cassette import (
    CassetteExhaustedError,
    CassetteMissingError,
    Replay,
    load_cassette,
    save_cassette,
    use_cassette,
)


def test_serialization(tmp_path):
    path = tmp_path / "nested" / "test.json"
    messages = [ModelResponse(parts=[ToolCallPart("lookup", '{"id":1}')])]
    save_cassette(path, messages)
    raw = path.read_bytes()
    save_cassette(path, messages)
    assert raw == path.read_bytes()
    assert load_cassette(path).recorded_tool_calls == [
        {"tool_name": "lookup", "args": '{"id":1}'}
    ]
    path.write_text(json.dumps(dict(json.loads(raw), schema_version=2)))
    with pytest.raises(ValueError, match="Unsupported cassette schema 2"):
        Replay(path)


def test_missing_and_exhausted(tmp_path):
    path = tmp_path / "test.json"
    with pytest.raises(CassetteMissingError, match="--pydantic-ai-record=missing"):
        Replay(path)
    save_cassette(path, [ModelResponse(parts=[TextPart("hello")])])
    replay = Replay(path)
    with pytest.raises(AssertionError, match="1 unused"):
        replay.assert_consumed()
    agent = Agent(replay.model)
    assert agent.run_sync("hi").output == "hello"
    with pytest.raises(CassetteExhaustedError, match="No more responses"):
        agent.run_sync("hi")


def test_sequence():
    messages = [
        ModelResponse(
            parts=[ToolCallPart("a", {"v": 1}), ToolCallPart("b"), ToolCallPart("a")]
        )
    ]
    assert extract_tool_calls(messages)[0] == ToolCallRecord("a", {"v": 1})
    assert_tool_sequence(messages, ["a", "b", "a"])
    assert_tool_sequence(messages, ["a", "a"], strict=False)
    with pytest.raises(AssertionError, match="subsequence"):
        assert_tool_sequence(messages, ["b", "b"], strict=False)
    with pytest.raises(AssertionError, match="sequence"):
        assert_tool_sequence(messages, ["a", "a"])


def test_budget():
    usage = RunUsage(input_tokens=8, output_tokens=6, requests=2, tool_calls=1)
    assert_usage_within(usage, UsageBudget(8, 6, 2, 1))
    with pytest.raises(AssertionError) as error:
        assert_usage_within(usage, UsageBudget(7, 5, 1, 0))
    assert str(error.value) == (
        "Usage budget exceeded: input_tokens 8 > 7, output_tokens 6 > 5, "
        "requests 2 > 1, tool_calls 1 > 0"
    )


class Answer(BaseModel):
    total: int


@pytest.fixture(scope="module")
def recorded_agent(tmp_path_factory):
    path = tmp_path_factory.mktemp("live") / "tools.json"
    turns = iter(
        [("double", {"n": 2}), ("increment", {"n": 4}), ("final_result", {"total": 5})]
    )

    async def respond(messages, info):
        name, args = next(turns)
        return ModelResponse(
            parts=[ToolCallPart(name, args)],
            usage=RequestUsage(input_tokens=10, output_tokens=3),
        )

    agent = Agent(FunctionModel(respond), output_type=Answer)

    @agent.tool_plain
    def double(n: int) -> int:
        return n * 2

    @agent.tool_plain
    def increment(n: int) -> int:
        return n + 1

    with capture_run_messages() as messages:
        assert agent.run_sync("Compute 2*2+1").output == Answer(total=5)
    save_cassette(path, messages)
    return agent, path


@pytest.mark.parametrize("iteration", range(50))
def test_live_replay(recorded_agent, monkeypatch, assert_ai_budget, iteration):
    agent, path = recorded_agent
    attempts = []

    def offline(*args, **kwargs):
        attempts.append(args)
        pytest.fail("Network access during replay")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket.socket, "connect_ex", offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)
    with use_cassette(agent, path, ReplayMode.REPLAY) as messages:
        result = agent.run_sync("Compute 2*2+1")
    assert result.output == Answer(total=5)
    assert_tool_sequence(messages, ["double", "increment", "final_result"])
    assert_ai_budget(result.usage, UsageBudget(30, 9, 3, 2))
    assert not attempts
    if iteration == 0:
        with pytest.raises(AssertionError) as order:
            assert_tool_sequence(messages, ["increment", "double", "final_result"])
        assert str(order.value) == (
            "Expected tool sequence ['increment', 'double', 'final_result'], "
            "got ['double', 'increment', 'final_result']"
        )
        with pytest.raises(AssertionError) as budget:
            assert_ai_budget(result.usage, UsageBudget(max_input_tokens=29))
        assert str(budget.value) == "Usage budget exceeded: input_tokens 30 > 29"
