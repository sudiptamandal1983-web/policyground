from datetime import date

import pytest

from policyground.answer import build_assistant
from policyground.config import Settings


@pytest.fixture(scope="session")
def settings():
    return Settings(mode="offline")


@pytest.fixture(scope="session")
def assistant(settings):
    return build_assistant(settings)


@pytest.fixture
def mid_2024():
    return date(2024, 6, 30)


@pytest.fixture
def mid_2025():
    return date(2025, 6, 30)
