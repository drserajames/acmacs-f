"""A stand-in map paints each vaccine the chart's own vaccine layer fills explicitly, as the
scheme row of that fill (opt-in, [colouring] vaccine_layer_fills): ae draws that layer after the
clade rows, so its fill is the drawn colour. Exact both ways. Invented names and clades only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from af.chart.model import Antigen, Chart, Projection, Titres, empty_table
from af.map.build import BuildError, clade_labels, scheme_from_chart, vaccine_layer_fills
from af.map.config import ColouringConfig, MapConfig
from af.map.roundconfig import load_maps_config

from .test_roundconfig import GOOD, write

SCHEME = "clades-v9"
RED, BLUE, GREEN = "#aa0000", "#0000aa", "#00aa00"


def _name(n: int) -> str:
    return "/".join(("B", "EXAMPLETOWN", str(n), "2025"))


def _styles(entries: list[dict[str, Any]], layers: int = 1) -> dict[str, Any]:
    rows = [
        {"T": {"C": c}, "F": f, "O": "black", "A": 1, "L": {"p": 9 - k, "t": c}}
        for k, (c, f) in enumerate((("X", RED), ("X.1", BLUE), ("X.1 77Q", GREEN)))
    ]
    composite = [{"R": "-reset"}, {"R": f"-{SCHEME}"}] + [
        {"R": f"-vaccines-v{k}"} for k in range(layers)
    ]
    out: dict[str, Any] = {SCHEME: {"A": composite}, f"-{SCHEME}": {"A": rows}}
    for k in range(layers):
        out[f"-vaccines-v{k}"] = {"A": [{"T": {"V": True}, "F": ":bright", "A": 1}, *entries]}
    return out


def _chart(entries: list[dict[str, Any]], layers: int = 1) -> Chart:
    """ag0 an egg vaccine labelled with the late substitution, ag1 a cell vaccine, ag2 other."""
    labels = [["X", "X.1", "X.1 77Q"], ["X", "X.1"], ["X"]]
    antigens = [
        Antigen(_name(1), passage="E3", extra={"T": {"C": labels[0], "V": True}}),
        Antigen(_name(2), passage="MDCK1", extra={"T": {"C": labels[1], "V": True}}),
        Antigen(_name(3), passage="MDCK1", extra={"T": {"C": labels[2]}}),
    ]
    n = len(antigens)
    return Chart(info={}, antigens=antigens, sera=[], titres=Titres(empty_table(n, 0), []),
                 projections=[Projection(np.zeros((n, 2)))],
                 extra={"R": _styles(entries, layers)})  # fmt: skip


def _run(chart: Chart, layout: Chart | None = None) -> tuple[list[str | None], dict[str, Any]]:
    painted, record, _ = _run_all(chart, layout)
    return painted, record


def _run_all(
    chart: Chart, layout: Chart | None = None
) -> tuple[list[str | None], dict[str, Any], dict[int, str]]:
    layout = layout or chart
    scheme = scheme_from_chart(chart, SCHEME)
    labels = [clade_labels(a) for a in layout.antigens]
    cfg = MapConfig("example-lab", SCHEME, layout_stand_in=Path("x.ace"))
    record, as_is = vaccine_layer_fills(chart, layout, scheme, labels, cfg)
    painted = [(lambda r: r.legend if r else None)(scheme.paint(lb)) for lb in labels]
    return painted, record, as_is


def test_an_explicit_fill_repaints_the_vaccine_as_that_row_and_is_recorded() -> None:
    painted, record = _run(_chart([{"T": {"!i": 0}, "F": BLUE}, {"T": {"!i": 1}, "F": BLUE}]))
    assert painted == ["X.1", "X.1", "X"]
    assert record == {
        "layer": "-vaccines-v0", "fills": 2, "agreed": 1,
        "changed": [{"antigen": "ag0", "from": "X.1 77Q", "to": "X.1"}], "count": 1,
    }  # fmt: skip


def test_entries_without_a_fill_and_selectors_other_than_one_antigen_change_nothing() -> None:
    entries: list[dict[str, Any]] = [
        {"T": {"!i": 0}, "l": {"t": "label only"}},
        {"T": {"V": True}, "F": BLUE},
    ]
    painted, record = _run(_chart(entries))
    assert painted == ["X.1 77Q", "X.1", "X"]
    assert record["fills"] == 0 and record["count"] == 0


def test_the_layer_is_carried_to_the_layout_chart_by_designation() -> None:
    styled = _chart([{"T": {"!i": 0}, "F": BLUE}])
    layout = _chart([])
    layout.antigens.reverse()  # another chart, the same viruses in another order
    painted, record = _run(styled, layout)
    assert painted == ["X", "X.1", "X.1"]
    assert record["changed"] == [{"antigen": "ag2", "from": "X.1 77Q", "to": "X.1"}]


@pytest.mark.parametrize(
    ("entries", "layers", "message"),
    [
        ([{"T": {"!i": 0}, "F": BLUE}], 2, "composes 2 vaccine layers"),
        ([{"T": {"!i": 0}, "F": BLUE}], 0, "composes 0 vaccine layers"),
        ([{"T": {"!i": 7}, "F": BLUE}], 1, "out of range"),
    ],
)
def test_a_layer_that_does_not_fit_is_refused(
    entries: list[dict[str, Any]], layers: int, message: str
) -> None:
    with pytest.raises(BuildError, match=message):
        _run(_chart(entries, layers))


def test_a_fill_two_rows_share_is_refused() -> None:
    chart = _chart([{"T": {"!i": 0}, "F": BLUE}])
    chart.extra["R"][f"-{SCHEME}"]["A"][0]["F"] = BLUE
    with pytest.raises(BuildError, match="is the colour of 2 rows"):
        _run(chart)


def test_an_antigen_the_layout_chart_lacks_is_refused() -> None:
    styled = _chart([{"T": {"!i": 0}, "F": BLUE}])
    layout = _chart([])
    layout.antigens[0] = Antigen(_name(9), passage="E3")
    with pytest.raises(BuildError, match="an antigen the layout chart lacks"):
        _run(styled, layout)


def test_off_by_default_and_read_from_the_colouring_table(tmp_path: Path) -> None:
    assert ColouringConfig("stand-in").vaccine_layer_fills is False
    on = GOOD + '\n[colouring]\nsource = "stand-in"\nvaccine_layer_fills = true\n'
    assert load_maps_config(write(tmp_path, on))[0].colouring.vaccine_layer_fills is True
    with pytest.raises(ValueError, match="true or false"):
        ColouringConfig("stand-in", vaccine_layer_fills="yes")  # type: ignore[arg-type]


def test_a_fill_no_row_has_is_drawn_as_it_is_with_its_labels_unchanged() -> None:
    painted, record, as_is = _run_all(_chart([{"T": {"!i": 0}, "F": "#123456"}]))
    assert as_is == {0: "#123456"}
    assert painted == ["X.1 77Q", "X.1", "X"]  # labels untouched: they still count in the legend
    assert record["drawn_as_is"] == [{"antigen": "ag0", "fill": "#123456"}]
    assert record["count"] == 0


def test_a_map_without_an_as_is_fill_records_what_it_always_did() -> None:
    _, record, as_is = _run_all(_chart([{"T": {"!i": 0}, "F": BLUE}]))
    assert as_is == {} and "drawn_as_is" not in record


def test_another_preparation_differing_only_in_passage_date_keeps_its_own_colour() -> None:
    """ae's layer names ONE preparation by index; one of the same virus and passage, isolated on
    another date, has the same designation and must not take the vaccine's fill."""
    chart = _chart([{"T": {"!i": 0}, "F": BLUE}])
    chart.antigens[0] = Antigen(_name(1), passage="E3 (2025-01-02)",
                                extra={"T": {"C": ["X", "X.1", "X.1 77Q"], "V": True}})  # fmt: skip
    chart.antigens[2] = Antigen(_name(1), passage="E3 (2025-03-04)",
                                extra={"T": {"C": ["X", "X.1", "X.1 77Q"]}})  # fmt: skip
    painted, record = _run(chart)
    assert painted == ["X.1", "X.1", "X.1 77Q"]
    assert record["changed"] == [{"antigen": "ag0", "from": "X.1 77Q", "to": "X.1"}]


def test_a_point_with_its_own_fill_is_drawn_so_with_no_legend_row_and_counts_unchanged() -> None:
    from af.map.style import ColourRow, ColourScheme, PointIn, Window, style_points

    scheme = ColourScheme("s", (ColourRow("X", RED, frozenset({"X"})),))
    points = [
        PointIn("ag0", _name(1), "antigen", (0.0, 0.0), frozenset({"X"}), fill="#123456"),
        PointIn("ag1", _name(2), "antigen", (1.0, 0.0), frozenset({"X"})),
    ]
    scene = style_points(points, scheme, Window("all", None), title="t")
    own, other = scene.points
    assert (own.colour, own.legend) == ("#123456", None)
    assert (other.colour, other.legend) == (RED, "X")
    assert scene.legend == [("X", RED, 2)]  # its labels still count in the legend
