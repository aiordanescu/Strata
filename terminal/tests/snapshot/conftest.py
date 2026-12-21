"""Distribute snapshot tests, including the expensive drafting round trips."""

import pytest


def pytest_addoption(parser):
    parser.addoption("--snapshot-shard", help="Run every Nth snapshot test, starting at I (I/N)")


def pytest_collection_modifyitems(config, items):
    shard = config.getoption("--snapshot-shard", default=None)
    if not shard:
        return
    index, count = map(int, shard.split("/"))
    if not 1 <= index <= count <= len(items):
        raise pytest.UsageError(f"invalid snapshot shard {shard} for {len(items)} tests")
    selected = items[index - 1::count]
    config.hook.pytest_deselected(items=[item for i, item in enumerate(items) if i % count != index - 1])
    items[:] = selected
