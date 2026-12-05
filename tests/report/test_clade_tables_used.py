"""A report is coloured from one clade-tables commit (Q435); older figures are counted."""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import pytest

from af.report.build import BuildError, clade_tables_used
from af.report.howmade import _clade_tables

ONE = "acmacs-data@" + "1" * 40
TWO = "acmacs-data@" + "2" * 40


def fig(prov: dict[str, Any]) -> Any:
    return types.SimpleNamespace(figure=types.SimpleNamespace(doc={"provenance": prov}))


def map_fig(source: str, tables: str | None = None) -> Any:
    scheme: dict[str, Any] = {"name": "clades", "source": source}
    if tables is not None:
        scheme["clade_tables"] = tables
    return fig({"inputs": {"colour_scheme": scheme}})


def geo_fig(*tables: str | None) -> Any:
    rows = {
        f"row{n}": {"source": "store", **({"clade_tables": t} if t else {})}
        for n, t in enumerate(tables)
    }
    return fig({"colour_source": rows})


def test_one_commit_is_recorded_with_its_figures() -> None:
    figs = {"m1": map_fig("store", ONE), "g1": geo_fig(ONE, ONE), "t": fig({})}
    assert clade_tables_used(figs) == {
        "commits": {ONE: ["g1", "m1"]},
        "store_coloured_without_commit": [],
    }


def test_two_commits_are_refused() -> None:
    figs = {"m1": map_fig("store", ONE), "m2": map_fig("store", TWO)}
    with pytest.raises(BuildError, match="2 clade-tables commits"):
        clade_tables_used(figs)
    with pytest.raises(BuildError, match="2 clade-tables commits"):
        clade_tables_used({"g": geo_fig(ONE, TWO)})


def test_older_figures_are_counted_not_refused() -> None:
    """00-v33: no figure could record the commit before Q435, so none is refused for lacking it."""
    figs = {"old": map_fig("store"), "stand-in": map_fig("stand-in"), "new": map_fig("store", ONE)}
    assert clade_tables_used(figs) == {
        "commits": {ONE: ["new"]},
        "store_coloured_without_commit": ["old"],
    }


def test_the_method_text_names_the_commit_or_says_there_is_none() -> None:
    assert _clade_tables({"clade_tables": ONE}) == "acmacs-data `111111111111`"
    assert _clade_tables({}).startswith("no commit recorded")
    edited = {"clade_tables": ONE + "+uncommitted.abcdef012345"}
    assert _clade_tables(edited) == (
        "acmacs-data `111111111111` with uncommitted edits `abcdef012345` (Q438 b)"
    )


def test_a_figure_that_read_no_clade_tables_is_neither_counted_nor_refused() -> None:
    """The caller's own scheme with no user groups: recorded as None, not as missing."""
    figs = {"own": map_fig("store", None), "new": map_fig("store", ONE)}
    figs["own"].figure.doc["provenance"]["inputs"]["colour_scheme"]["clade_tables"] = None
    assert clade_tables_used(figs) == {
        "commits": {ONE: ["new"]},
        "store_coloured_without_commit": [],
    }


def test_a_declared_second_commit_is_allowed_with_exactly_its_figures() -> None:
    """00-v34, opt-in: a past round styled from two commits, each further one declared."""
    from af.report.config import DeclaredCladeTables

    figs = {"a": map_fig("store", ONE), "b": map_fig("store", ONE), "c": map_fig("store", TWO)}
    declared = [DeclaredCladeTables(TWO, ["c"], "legend comparison")]
    record = clade_tables_used(figs, declared)
    assert record["commits"] == {ONE: ["a", "b"], TWO: ["c"]}
    assert record["declared"] == [{"commit": TWO, "slots": ["c"], "why": "legend comparison"}]
    # wrong figures, or a commit no figure used: refused, never silently accepted
    with pytest.raises(BuildError, match="declared for b, but coloured c"):
        clade_tables_used(figs, [DeclaredCladeTables(TWO, ["b"], "x")])
    three = "acmacs-data@" + "3" * 40
    with pytest.raises(BuildError, match="no figure was coloured from it"):
        clade_tables_used(figs, [*declared, DeclaredCladeTables(three, ["a"], "x")])
    # without the declaration, the default is unchanged: two commits are refused
    with pytest.raises(BuildError, match="2 clade-tables commits"):
        clade_tables_used(figs)


def test_declarations_are_checked_when_the_config_loads(tmp_path: Path) -> None:
    from af.report.config import load
    from af.util.config import ConfigError

    from .test_build import CONFIG  # a valid report config

    bad = (
        CONFIG.replace("ALLOW", "true")
        + '\n[[clade_tables]]\ncommit = "abc1234"\nslots = []\nwhy = ""\n'
    )
    (tmp_path / "r.toml").write_text(bad)
    with pytest.raises(ConfigError) as caught:
        load(tmp_path / "r.toml")
    text = str(caught.value)
    assert "is not 'acmacs-data@<40 hex>'" in text
    assert "slots: empty" in text and "why: empty" in text
