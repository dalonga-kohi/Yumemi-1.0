import pytest

from yumemi import tracing
from yumemi.tracing import Level


@pytest.fixture
def trace(tmp_path):
    with tracing.run("processing", tmp_path, Level.TRACE, resource_interval_s=None) as active:
        yield active


@pytest.fixture
def counters(trace):
    return lambda: trace.summary()["counters"]
