"""What a map legend's numbers count: af's "painted", "matched", and AD/ae's own "matched-all"
(Q653: the V rounds print the shipped counts, which include antigens the page does not draw)."""

import datetime as dt
import json
from pathlib import Path

import pytest

from af.map.roundconfig import ConfigError, load_maps_config
from af.map.style import ColourRow, ColourScheme, PointIn, Window, style_points

from .test_roundconfig import GOOD, write

PARENT = ColourRow("P", "#111111", frozenset({"P"}))
CHILD = ColourRow("P.1", "#222222", frozenset({"P.1"}))
SCHEME = ColourScheme("test", (PARENT, CHILD))
BOTH = frozenset({"P", "P.1"})


def points() -> list[PointIn]:
    """Two shown antigens, one hidden by a rule, one without coordinates, one unpainted, a serum."""
    return [
        PointIn("ag0", "A/EXAMPLEVILLE/1/2029", "antigen", (0.0, 0.0), frozenset({"P"})),
        PointIn("ag1", "A/EXAMPLEVILLE/2/2029", "antigen", (1.0, 0.0), BOTH),
        PointIn("ag2", "A/EXAMPLEVILLE/3/2029", "antigen", (2.0, 0.0), BOTH, hide="rule-1"),
        PointIn("ag3", "A/EXAMPLEVILLE/4/2029", "antigen", None, frozenset({"P"})),
        PointIn("ag4", "A/EXAMPLEVILLE/5/2029", "antigen", (3.0, 0.0)),
        PointIn("sr0", "A/EXAMPLEVILLE/1/2029", "serum", (0.0, 1.0), frozenset({"P"})),
    ]


def counts(rule: str) -> dict[str, int]:
    scene = style_points(points(), SCHEME, Window("all", None), title="t", legend_counts=rule)  # type: ignore[arg-type]
    return {text: n for text, _, n in scene.legend}


def test_painted_counts_each_shown_antigen_once_under_its_colour() -> None:
    assert counts("painted") == {"P": 1, "P.1": 1}


def test_matched_counts_every_shown_antigen_carrying_the_row() -> None:
    assert counts("matched") == {"P": 2, "P.1": 1}


def test_matched_all_counts_hidden_and_coordinate_less_antigens_too() -> None:
    """AD/ae's count: every antigen of the chart that carries the row, drawn or not; sera never."""
    assert counts("matched-all") == {"P": 4, "P.1": 2}


def test_matched_all_does_not_change_what_is_drawn() -> None:
    def drawn(rule: str) -> list[tuple[str, bool, str | None]]:
        scene = style_points(points(), SCHEME, Window("all", None), title="t", legend_counts=rule)  # type: ignore[arg-type]
        return [(p.id, p.shown, p.colour) for p in scene.points]

    assert drawn("matched-all") == drawn("painted")


LEGEND_COUNTS = """
[legend_counts]
rule = "matched-all"
reason = "print the shipped numbers"
decided = "a person, a date"
"""


def test_a_round_sets_its_legend_counts_with_a_reason(tmp_path: Path) -> None:
    config, _ = load_maps_config(write(tmp_path, GOOD + LEGEND_COUNTS))
    assert config.legend_count_rule() == "matched-all"


def test_the_default_is_painted(tmp_path: Path) -> None:
    config, _ = load_maps_config(write(tmp_path, GOOD))
    assert config.legend_counts is None and config.legend_count_rule() == "painted"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (('"matched-all"', '"everything"'), "expected one of"),
        (('reason = "print the shipped numbers"\n', 'reason = " "\n'), "reason"),
        (('decided = "a person, a date"\n', ""), "missing decided"),
        (('decided = "a person, a date"\n', 'decided = "x"\nwho = "y"\n'), "unknown key"),
    ],
)
def test_a_bad_legend_counts_table_is_refused(
    tmp_path: Path, change: tuple[str, str], message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        load_maps_config(write(tmp_path, GOOD + LEGEND_COUNTS.replace(*change)))


def test_finish_map_writes_the_rule_s_counts_into_the_i7(tmp_path: Path) -> None:
    """The rule reaches the page: the I7 legend is what the scene counted."""
    pytest.importorskip("matplotlib")
    from af.map.finish import finish_map

    since = dt.date(2029, 1, 1)
    pts = [
        PointIn(f"ag{i}", f"A/EXAMPLEVILLE/{i}/2029", "antigen", (float(i % 5), float(i // 5)),
                BOTH if i % 2 else frozenset({"P"}), date=since, sequenced=True)
        for i in range(20)
    ]  # fmt: skip
    pts.append(PointIn("ag20", "A/EXAMPLEVILLE/20/2029", "antigen", None, BOTH, sequenced=True))
    expect = {"painted": {"P": 10, "P.1": 10}, "matched-all": {"P": 21, "P.1": 11}}
    for rule, expected in expect.items():
        out = tmp_path / rule / "figure.pdf"
        result = finish_map(
            pts,
            chart="synthetic",
            scheme=SCHEME,
            window=Window("all", None),
            title="t",
            frame_size=14.0,
            must_show_since=since,
            vaccine_labels={},
            out_pdf=out,
            created=dt.datetime(2029, 9, 25, 12, 0, tzinfo=dt.UTC),
            provenance={"inputs": {"chain": {"name": "synthetic", "sha256": "0" * 64}}},
            legend_counts=rule,  # type: ignore[arg-type]
        )
        legend = json.loads(result.i7.read_text())["map"]["legend"]
        assert {e["clade"]: e["count"] for e in legend} == expected
