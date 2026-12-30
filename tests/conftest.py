import os

# Tests always run offline on the synthetic corpus, whatever a developer's .env says.
# Set before any policyground import: the .env loader never overrides variables already set.
os.environ["PG_MODE"] = "offline"
os.environ["PG_CORPUS_DIR"] = "data/corpus"
os.environ["PG_EXPLANATORY"] = "filter"
os.environ["AZURE_OPENAI_API_KEY"] = ""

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
