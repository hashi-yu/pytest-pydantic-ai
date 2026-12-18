import os
from pathlib import Path

import pytest

from .models import ReplayMode


def pytest_addoption(parser):
    group = parser.getgroup("pydantic-ai")
    group.addoption(
        "--pydantic-ai-banner",
        action="store_true",
        help="Leave Pydantic AI banner and version check settings unchanged",
    )
    group.addoption(
        "--pydantic-ai-record",
        choices=list(ReplayMode),
        default=ReplayMode.REPLAY,
        help="Record no cassettes (default), only missing ones, or rewrite all",
    )


def pytest_configure(config):
    if not config.getoption("--pydantic-ai-banner"):
        os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
        os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")


@pytest.fixture
def assert_ai_budget():
    from .assertions import assert_usage_within

    return assert_usage_within


@pytest.fixture
def ai_cassette(request):
    from .cassette import use_cassette

    mode = ReplayMode(request.config.getoption("--pydantic-ai-record"))
    directory = request.path.parent / "__ai_cassettes__"

    def cassette(agent, name=None):
        if name is None:
            name = request.node.name.replace("/", "_").replace("\\", "_")
        if not name or Path(name).name != name or "\\" in name:
            raise ValueError("Cassette name must be a single filename")
        path = directory / f"{name}.json"
        return use_cassette(agent, path, mode)

    return cassette
