# pytest-pydantic-ai

Record Pydantic AI model responses once and replay them in pytest. Check the
order of tool calls and enforce token, request and tool-call budgets.

Install from this checkout with `uv add --dev ./path/to/pytest-pydantic-ai`.
Requires Python 3.11+, pytest 8+ and pydantic-ai-slim 2.80+. Pytest discovers
the plugin automatically. Install your provider extra separately for live recording.

## Try it offline

Save this as `test_weather.py`. The example uses a local model for recording.

```python
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

from pytest_pydantic_ai import UsageBudget
from pytest_pydantic_ai.assertions import assert_tool_sequence


def test_weather(ai_cassette, assert_ai_budget):
    agent = Agent(TestModel())

    @agent.tool_plain
    def temperature(city: str) -> int:
        return 20

    with ai_cassette(agent) as messages:
        result = agent.run_sync("What's the temperature in Tokyo?")

    assert_tool_sequence(messages, ["temperature"])
    assert_ai_budget(result.usage, UsageBudget(max_requests=2, max_tool_calls=1))
```

```sh
pytest --pydantic-ai-record=missing test_weather.py
pytest test_weather.py
```

The first command saves `__ai_cassettes__/test_weather.json` beside the test.
Review responses and tool arguments for sensitive data before committing them.
Use `ai_cassette(agent, name="tokyo")` for a custom filename stem. Choose distinct
names for tests sharing a directory and test name.

| Recording option | Missing file | Existing file |
| --- | --- | --- |
| `none` (default) | Fail | Replay |
| `missing` | Record | Replay |
| `rewrite` | Record | Replace |

Recording runs your configured model and may incur costs. Use one non-streaming
agent run per context with no prior message history. Replay supplies responses
in order through a local FunctionModel. It checks that all turns are consumed,
but does not compare prompts. **Tools still execute.** Stub external services
and side effects in tools for a fully offline test.

## Assertions

- `extract_tool_calls(messages)` in `pytest_pydantic_ai.assertions` returns
  ordered records with `tool_name` and `args`. Output tools such as
  `final_result` count toward the sequence.
- `assert_tool_sequence(messages, names, strict=False)` checks an ordered
  subsequence. The default checks the full sequence.
- `assert_ai_budget` exposes `assert_usage_within(usage, budget)` as a fixture.
  Pass `result.usage` and set any of `max_input_tokens`, `max_output_tokens`,
  `max_requests`, and `max_tool_calls`. Equal values pass. Omitted limits
  are unrestricted. Replay uses recorded usage for measured responses.

The plugin sets `PYDANTIC_AI_NO_BANNER=1` and `PYDANTIC_AI_NO_VERSION_CHECK=1`
at pytest configuration time, preserving existing values. Pass
`--pydantic-ai-banner` to leave both variables untouched.
