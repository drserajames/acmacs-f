"""Fixtures for the af.ops tests (helpers are in jobs.py; conftest is never imported)."""

from pathlib import Path

import pytest

from .jobs import make_weekly


@pytest.fixture
def weekly(tmp_path: Path) -> dict:
    """A weekly h3 tree published from a pinned clone, and a run config for the next one."""
    return make_weekly(tmp_path)
