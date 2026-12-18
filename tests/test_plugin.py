import pytest

pytest_plugins = ["pytester"]


@pytest.mark.parametrize(
    "banner,override", [(False, None), (True, None), (False, "custom")]
)
def test_discovery_and_banner(pytester, monkeypatch, banner, override):
    for key in ("PYDANTIC_AI_NO_BANNER", "PYDANTIC_AI_NO_VERSION_CHECK"):
        if override is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, override)
    expected = override or (None if banner else "1")
    pytester.makepyfile(f"""
        import os

        def test_plugin(pytestconfig, ai_cassette, assert_ai_budget):
            assert pytestconfig.pluginmanager.hasplugin("pydantic_ai")
            assert os.getenv("PYDANTIC_AI_NO_BANNER") == {expected!r}
            assert os.getenv("PYDANTIC_AI_NO_VERSION_CHECK") == {expected!r}
    """)
    args = ["--pydantic-ai-banner"] if banner else []
    pytester.runpytest_subprocess(*args).assert_outcomes(passed=1)


def test_record_modes(pytester, monkeypatch):
    pytester.makepyfile("""
        import os
        import pytest
        from pydantic_ai import Agent
        from pydantic_ai.models.test import TestModel
        from pytest_pydantic_ai import UsageBudget

        @pytest.mark.parametrize("name", [None, "custom"])
        def test_agent(ai_cassette, assert_ai_budget, name):
            agent = Agent(TestModel(custom_output_text=os.environ["MODEL_REPLY"]))
            with ai_cassette(agent, name=name) as run:
                result = agent.run_sync("hello")
            assert result.output == os.environ["EXPECTED_REPLY"]
            assert run[-1].parts[0].content == result.output
            assert_ai_budget(result.usage, UsageBudget(max_requests=1))
            assert agent.run_sync("hello").output == os.environ["MODEL_REPLY"]
    """)
    monkeypatch.setenv("MODEL_REPLY", "first")
    monkeypatch.setenv("EXPECTED_REPLY", "first")
    missing = pytester.runpytest_subprocess()
    missing.assert_outcomes(failed=2)
    missing.stdout.fnmatch_lines(
        ["*CassetteMissingError*--pydantic-ai-record=missing*"]
    )

    def run(mode):
        pytester.runpytest_subprocess(
            f"--pydantic-ai-record={mode}", "-W", "error"
        ).assert_outcomes(passed=2)

    run("missing")
    directory = pytester.path / "__ai_cassettes__"
    assert {p.name for p in directory.iterdir()} == {
        "test_agent[None].json",
        "custom.json",
    }
    monkeypatch.setenv("MODEL_REPLY", "second")
    run("none")
    run("missing")
    monkeypatch.setenv("EXPECTED_REPLY", "second")
    run("rewrite")
    run("none")
