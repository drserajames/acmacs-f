"""The map as drawn, saved as a chart (af.map.drawn, Q648).

What must hold, whichever way the frame is stored:
- the drawn positions come back exactly;
- the chart scores the stress the figure records;
- af redraws a carried chart in the same place;
- ae (y down) sees what af's page shows;
- a NaN point stays NaN;
- the file is byte-identical when written twice.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path

import numpy as np
import pytest

from af.chain.seed import bake_transformation
from af.chart.ace import content_hash, read_chart
from af.chart.model import Antigen, Chart, Projection, Serum, Titre, Titres, empty_table
from af.map.build import orientation_for, relaxer_for
from af.map.config import Defaults, MapConfig, MapsConfig
from af.map.drawn import (
    BAKED,
    CARRIED,
    DRAWN_CHART,
    Y_DOWN,
    DrawnChartError,
    drawn_chart,
    drawn_xy,
    save_drawn_chart,
)
from af.map.orient import Fit, Orientation, rotation

COLUMN_BASE = 8.0
SERA = np.array([[4.0, 0.0], [0.0, 4.0], [-4.0, 0.0], [0.0, -4.0], [3.0, 3.0]])
ANTIGENS = np.array([[x, y] for x in (-2.0, -1.0, 0.0, 1.0, 2.0) for y in (-1.0, 1.0)])


def _chart(layout: np.ndarray | None = None) -> Chart:
    table = empty_table(len(ANTIGENS), len(SERA))
    for i, a in enumerate(ANTIGENS):
        for j, s in enumerate(SERA):
            d = float(np.linalg.norm(a - s))
            table[i][j] = Titre.parse(str(max(10, round(10 * 2 ** (COLUMN_BASE - d)))))
    return Chart(
        info={"D": "20200115"},
        antigens=[
            Antigen(f"A(H9N9)/EXAMPLEPLACE/{i}/2020", passage="MDCK1") for i in range(len(ANTIGENS))
        ],
        sera=[
            Serum(f"A(H9N9)/EXAMPLESERUM/{j}/2019", serum_id=f"LAB F{j}/19")
            for j in range(len(SERA))
        ],
        titres=Titres(table, []),
        projections=[Projection(np.vstack([ANTIGENS, SERA]) if layout is None else layout)],
    )


@pytest.fixture(scope="module")
def mapped() -> tuple[Chart, np.ndarray, float]:
    """A relaxed chart, then one antigen moved by hand: a curated layout, not a stationary one."""
    chart = _chart()
    relax, stress = relaxer_for(chart)
    start = chart.projections[0].layout
    layout, _ = relax(start, np.ones(len(start), dtype=bool))
    layout = layout.copy()
    layout[3] += [0.7, -0.4]
    chart = _chart(layout)
    return chart, layout, float(stress(layout))


def _orientation(degrees: float, reflect: bool, shift: tuple[float, float]) -> Orientation:
    m = (np.diag([-1.0, 1.0]) if reflect else np.eye(2)) @ rotation(degrees)
    t = np.asarray(shift, dtype=float)
    return Orientation(m, t, Fit(m, t, 0.0, 0), "example", ())


@pytest.mark.parametrize("reflect", [False, True])
@pytest.mark.parametrize("frame", [CARRIED, BAKED])
def test_the_drawn_positions_come_back_exactly(mapped, frame: str, reflect: bool) -> None:
    chart, layout, stress = mapped
    ori = _orientation(37.0, reflect, (5.5, -3.25))
    drawn = drawn_chart(chart, chart.projections[0], layout, ori, stress, frame)
    np.testing.assert_allclose(drawn_xy(drawn), layout @ ori.matrix + ori.translation, atol=1e-12)


def test_carried_is_ad_s_form_and_baked_is_it_baked(mapped) -> None:
    chart, layout, stress = mapped
    ori = _orientation(-120.0, True, (2.0, 7.0))
    carried = drawn_chart(chart, chart.projections[0], layout, ori, stress, CARRIED)
    baked = drawn_chart(chart, chart.projections[0], layout, ori, stress, BAKED)
    p = carried.projections[0]
    assert p.transformation is not None
    # what ae and kateri draw (layout @ t, y down) is af's page with y flipped
    xy = layout @ ori.matrix + ori.translation
    np.testing.assert_allclose(p.layout @ p.transformation, xy @ Y_DOWN, atol=1e-12)
    assert baked.projections[0].transformation is None
    np.testing.assert_allclose(
        baked.projections[0].layout,
        bake_transformation(carried).chart.projections[0].layout,
        atol=0,
    )


@pytest.mark.parametrize("frame", [CARRIED, BAKED])
def test_the_chart_scores_the_stress_the_figure_records(mapped, frame: str) -> None:
    chart, layout, stress = mapped
    ori = _orientation(200.0, False, (-9.0, 1.5))
    drawn = drawn_chart(chart, chart.projections[0], layout, ori, stress, frame)
    p = drawn.projections[0]
    _, score = relaxer_for(drawn, projection=p)
    assert p.stress == stress
    assert float(score(p.layout)) == pytest.approx(stress, rel=1e-12)


def test_af_redraws_a_carried_chart_where_it_was_drawn(mapped) -> None:
    """orientation_reference "recorded" reads the stored t back: the same page, no fit."""
    chart, layout, stress = mapped
    ori = _orientation(73.0, True, (4.0, -6.0))
    drawn = drawn_chart(chart, chart.projections[0], layout, ori, stress, CARRIED)
    cfg = MapConfig(folder="h9-example", clade_scheme="clades", layout_stand_in=Path("unused.ace"))
    config = MapsConfig(
        defaults=Defaults(
            must_show_since=dt.date(2020, 1, 1), windows=(), orientation_reference="recorded"
        ),
        frames=(),
        maps=(),
    )
    again = orientation_for(drawn, drawn.projections[0].layout, cfg, config, "clades")
    assert again is not None
    redrawn = drawn.projections[0].layout @ again.matrix + again.translation
    np.testing.assert_allclose(redrawn, layout @ ori.matrix + ori.translation, atol=1e-12)


def test_no_orientation_draws_the_layout_as_it_is(mapped) -> None:
    chart, layout, stress = mapped
    drawn = drawn_chart(chart, chart.projections[0], layout, None, stress)
    np.testing.assert_allclose(drawn_xy(drawn), layout, atol=0)


def test_a_point_without_coordinates_stays_without(mapped) -> None:
    chart, layout, stress = mapped
    layout = layout.copy()
    layout[2] = np.nan
    drawn = drawn_chart(
        chart, chart.projections[0], layout, _orientation(10.0, False, (1, 1)), stress
    )
    assert np.isnan(drawn.projections[0].layout[2]).all()
    assert np.isfinite(np.delete(drawn.projections[0].layout, 2, axis=0)).all()


def test_the_points_titres_and_column_bases_are_the_chart_s(mapped) -> None:
    chart, layout, stress = mapped
    bases = np.full(len(SERA), 9.0)
    projection = Projection(layout, forced_column_bases=bases, minimum_column_basis="1280")
    drawn = drawn_chart(chart, projection, layout, None, stress)
    assert len(drawn.projections) == 1
    assert drawn.antigens == chart.antigens and drawn.sera == chart.sera
    assert drawn.titres is chart.titres
    np.testing.assert_array_equal(drawn.projections[0].forced_column_bases, bases)
    assert drawn.projections[0].minimum_column_basis == "1280"


def test_refusals(mapped) -> None:
    chart, layout, stress = mapped
    with pytest.raises(DrawnChartError, match="drawn_frame 'sideways'"):
        drawn_chart(chart, chart.projections[0], layout, None, stress, "sideways")
    with pytest.raises(DrawnChartError, match="rows"):
        drawn_chart(chart, chart.projections[0], layout[:-1], None, stress)
    scaled = Orientation(
        2 * np.eye(2), np.zeros(2), Fit(2 * np.eye(2), np.zeros(2), 0.0, 0), "x", ()
    )
    with pytest.raises(DrawnChartError, match="not orthogonal"):
        drawn_chart(chart, chart.projections[0], layout, scaled, stress)


def test_a_bad_drawn_frame_is_a_config_error() -> None:
    with pytest.raises(ValueError, match="defaults.drawn_frame"):
        Defaults(must_show_since=dt.date(2020, 1, 1), windows=(), drawn_frame="sideways")


def test_saved_once_per_map_with_its_hash_and_written_identically_twice(mapped, tmp_path) -> None:
    chart, layout, stress = mapped
    drawn = drawn_chart(
        chart, chart.projections[0], layout, _orientation(5.0, False, (0, 2)), stress
    )
    record = save_drawn_chart(drawn, tmp_path / "a", "h9-example")
    path = tmp_path / "a" / "map" / "h9-example" / DRAWN_CHART
    assert record["path"] == f"map/h9-example/{DRAWN_CHART}"
    assert record["sha256"] == content_hash(path)
    assert record["frame"] == CARRIED and record["projection"] == 0 and record["stress"] == stress
    save_drawn_chart(drawn, tmp_path / "b", "h9-example")
    again = tmp_path / "b" / "map" / "h9-example" / DRAWN_CHART
    assert hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256(again.read_bytes()).digest()
    back = read_chart(path)
    np.testing.assert_allclose(drawn_xy(back), drawn_xy(drawn), atol=1e-12)
