"""Vaccine marks read from a shipped map's styled chart (Q644), on invented strains."""

from __future__ import annotations

import json
import lzma
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from af.chart.model import Antigen, Chart, Titres, empty_table
from af.map.build import BuildError, shipped_vaccine_report
from af.map.roundconfig import ConfigError, load_maps_config
from af.map.shipped_vaccines import (
    ShippedVaccineError,
    load_shipped_vaccines,
    match_shipped,
    read_shipped_vaccines,
    shipped_marks,
    style_for_scheme,
)

from .test_roundconfig import GOOD
from .test_roundconfig import write as write_config


def strain(place: str, number: int, year: int) -> str:
    """Invented strain names, generated rather than written out (see tools/WHO-DATA-GATE.md)."""
    return "/".join(("A(H3N2)", place, str(number), str(year)))


CUR = strain("TESTVILLE", 1, 2024)
OLD = strain("OLDTOWN", 7, 2019)
SUR = strain("NOWHERE", 3, 2021)
PLAIN = strain("PLAINVILLE", 9, 2025)
STYLE = "-vaccines-v2"


def ag(name: str, passage: str, code: str | None = None, **more: Any) -> dict[str, Any]:
    d: dict[str, Any] = {"N": name, "P": passage, **more}
    if code:
        d["T"] = {"V": code}
    return d


def doc(style: str = STYLE, extra_mods: tuple[dict[str, Any], ...] = ()) -> dict[str, Any]:
    """A styled chart as ae writes it: tagged antigens, then the vaccine style's modifiers."""
    antigens = [
        ag(CUR, "MDCK1", "202409c"),  # no row in the map's table: a full mark
        ag(CUR, "E3", "202409e"),
        ag(OLD, "E4", "201909e"),
        ag(SUR, "MDCK2", "202302cs"),
        ag(PLAIN, "MDCK1"),  # not a vaccine
    ]
    mods = [
        {"T": {"V": True}, "s": 40},  # the common modifier, selecting every tagged antigen
        {"T": {"!i": 1}, "-": False, "l": {"t": "TV/24-egg", "s": 30}},
        {"T": {"!i": 2}, "-": False, "s": 0, "l": {"t": "OT/19-egg", "s": 0}},
        {"T": {"!i": 3}, "-": False, "s": 1, "l": {"t": "NW/21-cell", "s": 0}},
        *extra_mods,
    ]
    return {"c": {"a": antigens, "R": {style: {"A": mods}}}}


def test_the_style_is_named_after_the_clade_scheme_as_ae_names_it() -> None:
    assert style_for_scheme("clades-v10") == "-vaccines-v10"
    assert style_for_scheme("clades") == "-vaccines"
    with pytest.raises(ShippedVaccineError, match="no ae vaccine style"):
        style_for_scheme("lineages")


def test_each_tagged_antigen_gets_the_outcome_its_map_gave_it() -> None:
    found = read_shipped_vaccines(doc(), STYLE, "t")
    assert [(s.antigen.name, s.antigen.passage, s.outcome) for s in found] == [
        (CUR, "MDCK1", "marked"),
        (CUR, "E3", "marked"),
        (OLD, "E4", "hidden_size_0"),
        (SUR, "MDCK2", "dot_unmarked"),
    ]
    sur = found[3]
    assert (sur.passage_class, sur.row().year, sur.row().surrogate) == ("cell", "202302", True)
    assert found[1].passage_class == "egg" and not found[1].row().surrogate


def test_a_full_size_point_without_a_label_is_refused_not_approximated() -> None:
    odd = {"T": {"!i": 0}, "s": 40, "l": {"s": 0}}
    with pytest.raises(ShippedVaccineError, match="no label"):
        read_shipped_vaccines(doc(extra_mods=(odd,)), STYLE, "t")


def test_a_missing_style_or_no_tagged_antigen_is_an_error() -> None:
    with pytest.raises(ShippedVaccineError, match="no style '-vaccines-v1'"):
        read_shipped_vaccines(doc(), "-vaccines-v1", "t")
    bare = doc()
    for a in bare["c"]["a"]:
        a.pop("T", None)
    with pytest.raises(ShippedVaccineError, match="no antigen carries"):
        read_shipped_vaccines(bare, STYLE, "t")


def chart_antigens() -> list[Antigen]:
    """af's chart: the same antigens in another order, one of them twice with an annotation."""
    return [
        Antigen(PLAIN, "MDCK1"),
        Antigen(SUR, "MDCK2"),
        Antigen(CUR, "E3", annotations=("DISTINCT",)),
        Antigen(CUR, "E3"),
        Antigen(OLD, "E4"),
        Antigen(CUR, "MDCK1"),
    ]


def test_marks_are_found_by_designation_never_by_index() -> None:
    found = read_shipped_vaccines(doc(), STYLE, "t")
    assert match_shipped(chart_antigens(), found) == [5, 3, 4, 1]


def test_a_shipped_vaccine_af_s_chart_lacks_is_an_error() -> None:
    found = read_shipped_vaccines(doc(), STYLE, "t")
    with pytest.raises(ShippedVaccineError, match="matches 0 antigens"):
        match_shipped(chart_antigens()[:-1], found)


def test_marked_are_marked_size_0_not_drawn_dots_left_ordinary_and_all_counted() -> None:
    found = read_shipped_vaccines(doc(), STYLE, "t")
    marks = shipped_marks(chart_antigens(), found, STYLE, Path("s.ace"))
    assert [(m.antigen, m.passage_class) for m in marks.report.marks] == [(5, "cell"), (3, "egg")]
    assert sorted(marks.hidden) == [4]  # size 0; the dot (1) stays an ordinary point (Q651)
    assert marks.record["counts"] == {"marked": 2, "hidden_size_0": 1, "dot_unmarked": 1}
    assert [v["outcome"] for v in marks.record["vaccines"]] == [
        "marked",
        "marked",
        "hidden_size_0",
        "dot_unmarked",
    ]


def write_styled(path: Path, d: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(lzma.compress(json.dumps(d).encode()))
    return path


def test_the_styled_chart_is_read_whatever_its_compression(tmp_path: Path) -> None:
    style, found = load_shipped_vaccines(write_styled(tmp_path / "s.ace", doc()), "clades-v2")
    assert style == STYLE and len(found) == 4


MARKS_FROM = """
[vaccine_marks_from]
round = "shipped-round"
reason = "a validation round draws the shipped marks"
decided = 2026-12-10
"""
NO_DEFAULTS = GOOD.replace('vaccine_defaults = "shared/vaccine-defaults.toml"\n', "")


def marks_config(tmp_path: Path) -> str:
    return NO_DEFAULTS.replace("[titles]", MARKS_FROM + "\n[titles]", 1)


def test_the_round_names_the_shipped_round(tmp_path: Path) -> None:
    config, _ = load_maps_config(write_config(tmp_path, marks_config(tmp_path)))
    mf = config.vaccine_marks_from
    assert mf is not None and mf.decided.isoformat() == "2026-12-10"
    assert mf.chart("example-lab") == (tmp_path / "shipped-round/example-lab/styled.ace").resolve()


def test_selection_rules_beside_shipped_marks_are_refused(tmp_path: Path) -> None:
    with_defaults = GOOD.replace("[titles]", MARKS_FROM + "\n[titles]", 1)
    with pytest.raises(ConfigError, match="vaccine_defaults"):
        load_maps_config(write_config(tmp_path, with_defaults))
    rule = '\n  [[maps.vaccine_disable]]\n  name = "X"\n  reason = "r"\n'
    with pytest.raises(ConfigError, match="example-lab"):
        load_maps_config(write_config(tmp_path, marks_config(tmp_path) + rule))


def test_the_build_hides_what_the_shipped_map_did_not_draw_and_keeps_its_dots(
    tmp_path: Path,
) -> None:
    config, _ = load_maps_config(write_config(tmp_path, marks_config(tmp_path)))
    (cfg,) = config.maps
    assert config.vaccine_marks_from is not None
    path = write_styled(config.vaccine_marks_from.chart(cfg.folder), doc())
    antigens = chart_antigens()
    chart = Chart({}, antigens, [], Titres(empty_table(len(antigens), 0)))
    hidden = {0: "a hide rule"}
    inputs: dict[str, Any] = {}
    decisions: dict[str, Any] = {}
    report = shipped_vaccine_report(
        chart, cfg, config.vaccine_marks_from, hidden, inputs, decisions
    )
    assert [m.antigen for m in report.marks] == [5, 3]
    assert sorted(hidden) == [0, 4] and hidden[0] == "a hide rule"
    assert inputs["vaccine_marks"]["path"] == str(path)
    assert len(inputs["vaccine_marks"]["sha256"]) == 64
    assert decisions["vaccine_marks_from"]["counts"]["dot_unmarked"] == 1
    assert decisions["vaccine_marks_from"]["style"] == STYLE
    assert "shown_over_hides" not in decisions["vaccine_marks_from"]


def test_a_marked_vaccine_is_drawn_over_a_round_hide_and_the_override_recorded(
    tmp_path: Path,
) -> None:
    """The shipped vaccine style shows its marked points after the style hides, so a round hide
    that hides a marked vaccine loses; a hide on an unmarked vaccine stays."""
    config, _ = load_maps_config(write_config(tmp_path, marks_config(tmp_path)))
    (cfg,) = config.maps
    assert config.vaccine_marks_from is not None
    write_styled(config.vaccine_marks_from.chart(cfg.folder), doc())
    antigens = chart_antigens()
    chart = Chart({}, antigens, [], Titres(empty_table(len(antigens), 0)))
    hidden = {5: "a round hide", 4: "another round hide"}
    decisions: dict[str, Any] = {}
    report = shipped_vaccine_report(chart, cfg, config.vaccine_marks_from, hidden, {}, decisions)
    assert [m.antigen for m in report.marks] == [5, 3]
    assert sorted(hidden) == [4] and hidden[4] == "another round hide"
    (override,) = decisions["vaccine_marks_from"]["shown_over_hides"]
    assert override["antigen"] == 5 and override["hide"] == "a round hide"


def test_the_build_stops_when_the_styled_chart_is_missing(tmp_path: Path) -> None:
    config, _ = load_maps_config(write_config(tmp_path, marks_config(tmp_path)))
    (cfg,) = config.maps
    assert config.vaccine_marks_from is not None
    chart = Chart({}, chart_antigens(), [], Titres(empty_table(6, 0)))
    with pytest.raises(BuildError, match="no styled chart"):
        shipped_vaccine_report(chart, cfg, config.vaccine_marks_from, {}, {}, {})


def test_annotations_are_compared_as_words_however_they_are_split() -> None:
    """The shipped chart holds 'A B' as one annotation; af's chart splits it, and also holds the
    preparations carrying only 'A' or only 'B'. Exactly one of them is the shipped vaccine."""
    shipped = read_shipped_vaccines(doc(), STYLE, "t")
    egg = next(s for s in shipped if s.antigen.passage == "E3")
    one = replace(egg, antigen=replace(egg.antigen, annotations=("ISO 2 CLONEB",)))
    chart = [
        Antigen(CUR, "E3", annotations=("ISO 2",)),
        Antigen(CUR, "E3", annotations=("ISO 2", "CLONEB")),
        Antigen(CUR, "E3", annotations=("CLONEB",)),
    ]
    assert match_shipped(chart, [one]) == [1]
