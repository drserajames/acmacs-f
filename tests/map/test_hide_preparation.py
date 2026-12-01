"""Hiding one PREPARATION, not every preparation of a designation (Sarah, Q399, 30 Nov 2026):
preparations of one virus can share a designation and differ only by the passage's date, and a
hide by name takes them all. Exact both ways. Invented names only."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from af.chart.model import Antigen, Chart, Projection, Titres, empty_table
from af.map.build import BuildError, hidden_by_rules
from af.map.config import HideConfig, MapConfig, Preparation
from af.map.roundconfig import ConfigError, load_maps_config

from .test_roundconfig import GOOD, write

NAME = "A(H9N9)/EXAMPLETOWN/45/2019"
DAY = dt.date(2026, 2, 23)


def _chart() -> Chart:
    """Three preparations of one virus, one designation, told apart only by the passage date;
    and a second virus with one preparation."""
    antigens = [
        Antigen(NAME, passage="SIAT4 (2019-09-01)"),
        Antigen(NAME, passage="SIAT4 (2020-12-22)"),
        Antigen(NAME, passage="SIAT4 (2021-11-20)"),
        Antigen("A(H9N9)/EXAMPLETOWN/7/2020", passage="MDCK1"),
    ]
    n = len(antigens)
    return Chart(info={}, antigens=antigens, sera=[], titres=Titres(empty_table(n, 0), []),
                 projections=[Projection(np.zeros((n, 2)))])  # fmt: skip


def _cfg(*hides: HideConfig) -> MapConfig:
    return MapConfig("example-lab", "clades", layout_stand_in=Path("x.ace"), hides=hides)


def test_named_preparations_hide_exactly_those_and_draw_the_twin() -> None:
    rule = HideConfig("two of three", "r", DAY, preparations=(
        Preparation(f"{NAME} SIAT4", "SIAT4 (2019-09-01)"),
        Preparation(f"{NAME} SIAT4", "SIAT4 (2020-12-22)"),
    ))  # fmt: skip
    assert hidden_by_rules(_chart(), _cfg(rule)) == {0: "two of three", 1: "two of three"}


def test_a_hide_by_name_still_takes_every_preparation() -> None:
    rule = HideConfig("by name", "r", DAY, designations=(f"{NAME} SIAT4",))
    assert set(hidden_by_rules(_chart(), _cfg(rule))) == {0, 1, 2}


@pytest.mark.parametrize(
    ("prep", "matches"),
    [
        (Preparation(f"{NAME} SIAT4", "SIAT4 (2022-01-01)"), 0),  # no such passage date
        (Preparation(f"{NAME} SIAT4", "SIAT4"), 0),  # the dateless form names no one preparation
        (Preparation(f"{NAME} MDCK1", "SIAT4 (2019-09-01)"), 0),  # designation and passage disagree
    ],
)
def test_a_preparation_that_matches_no_antigen_is_refused(prep: Preparation, matches: int) -> None:
    with pytest.raises(BuildError, match=f"matches {matches} antigens; it must match exactly one"):
        hidden_by_rules(_chart(), _cfg(HideConfig("h", "r", DAY, preparations=(prep,))))


def test_a_preparation_that_matches_several_antigens_is_refused() -> None:
    chart = _chart()
    chart.antigens.append(Antigen(NAME, passage="SIAT4 (2019-09-01)"))  # an exact twin
    chart.projections[0] = Projection(np.zeros((len(chart.antigens), 2)))
    chart.titres = Titres(empty_table(len(chart.antigens), 0), [])
    rule = HideConfig(
        "h", "r", DAY, preparations=(Preparation(f"{NAME} SIAT4", "SIAT4 (2019-09-01)"),)
    )
    with pytest.raises(BuildError, match="matches 2 antigens"):
        hidden_by_rules(chart, _cfg(rule))


def test_preparations_are_read_inline_or_from_a_tab_separated_file(tmp_path: Path) -> None:
    anchor = 'layout_stand_in = "charts/example.ace"\n'
    inline = (
        '\n  [[maps.hides]]\n  name = "one preparation"\n  reason = "r"\n  decided = 2026-02-23\n'
        f'  preparations = [{{designation = "{NAME} SIAT4", passage = "SIAT4 (2019-09-01)"}}]\n'
    )

    def load(extra: str) -> Any:
        text = GOOD.replace(anchor, anchor + extra, 1)
        hides = load_maps_config(write(tmp_path, text))[0].maps[0].hides
        return next(h for h in hides if h.name == "one preparation")

    rule = load(inline)
    assert rule.load_preparations() == (Preparation(f"{NAME} SIAT4", "SIAT4 (2019-09-01)"),)
    assert rule.load() == ()
    (tmp_path / "preps.tsv").write_text(
        f"# invented\n{NAME} SIAT4\tSIAT4 (2019-09-01)\n{NAME} SIAT4\tSIAT4 (2020-12-22)\n"
    )
    from_file = load(inline.replace(
        f'preparations = [{{designation = "{NAME} SIAT4", passage = "SIAT4 (2019-09-01)"}}]',
        'preparations_file = "preps.tsv"',
    ))  # fmt: skip
    assert len(from_file.load_preparations()) == 2
    with pytest.raises(ConfigError, match="designation and passage, both"):
        load(inline.replace(', passage = "SIAT4 (2019-09-01)"', ""))
    (tmp_path / "bad.tsv").write_text(f"{NAME} SIAT4\n")
    bad = load(inline.replace(
        f'preparations = [{{designation = "{NAME} SIAT4", passage = "SIAT4 (2019-09-01)"}}]',
        'preparations_file = "bad.tsv"',
    ))  # fmt: skip
    with pytest.raises(ValueError, match="expected <designation> TAB <passage>"):
        bad.load_preparations()


def test_a_preparation_listed_twice_is_refused() -> None:
    p = Preparation(f"{NAME} SIAT4", "SIAT4 (2019-09-01)")
    with pytest.raises(ValueError, match="listed twice"):
        HideConfig("h", "r", DAY, preparations=(p, p)).load_preparations()
