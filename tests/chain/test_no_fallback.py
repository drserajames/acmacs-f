"""A missing optimiser core is an error, never a silent switch to a stand-in (design rule 4).

Until 5 Dec 2026, a chain or round merge given no optimiser fell back to a numpy stand-in when
af.map._core failed to import, and said nothing. af now ships the core only; the stand-in lives
in tests/chain/stub_optimiser.py and is registered by the chain tests' fixture.
"""

from __future__ import annotations

import sys

import pytest

from af.chain import backend


@pytest.fixture
def no_core(monkeypatch: pytest.MonkeyPatch) -> None:
    """The core cannot be imported, as in an install built without a compiler. Blocked at
    af.map.optimise (the module that loads the extension), and restored afterwards: nothing is
    imported again, so the rest of the suite keeps the one module object."""
    monkeypatch.setitem(sys.modules, "af.map.optimise", None)


def test_a_caller_naming_no_optimiser_is_refused_without_the_core(no_core) -> None:
    refused = r"the optimiser core \(af\.map\.optimise, af\.map\._core\) cannot be imported"
    with pytest.raises(backend.CoreMissing, match=refused):
        backend.default_optimiser()


def test_the_core_by_key_is_refused_with_the_same_error(no_core) -> None:
    with pytest.raises(backend.CoreMissing, match="reinstall af with a C\\+\\+ compiler"):
        backend.optimiser_by_key("core", threads=1)


def test_with_the_core_the_default_is_the_core() -> None:
    assert type(backend.default_optimiser()) is backend.CoreOptimiser


def test_af_ships_no_stand_in(monkeypatch: pytest.MonkeyPatch) -> None:
    # outside the chain tests' fixture, "stub" names nothing
    monkeypatch.delitem(backend.BACKENDS, "stub", raising=False)
    assert sorted(backend.BACKENDS) == ["core"]
    with pytest.raises(ValueError, match="unknown optimiser 'stub'; known: \\['core'\\]"):
        backend.optimiser_by_key("stub")
    assert not hasattr(backend, "StubOptimiser")
