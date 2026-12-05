"""A point with no coordinates stays off the map through every finishing relax (curate.Relax:
"Rows of start that are NaN are points without coordinates and stay NaN"), even when the chart
neither lists it as disconnected nor has too few titres to disconnect it. The optimiser core
randomises such a row, which is what a chain's new points need and what a finishing move must
never do. Synthetic chart, invented names only."""

from __future__ import annotations

import numpy as np
import pytest

from af.chart.model import Antigen, Chart, Projection, Serum, Titres, empty_table
from af.chart.titre import Titre
from af.map.build import BuildError, relaxer_for, without_coordinates

N_AG, N_SR = 8, 4
OFF = 7  # every titre regular, so the threshold does not disconnect it; not listed either


def _chart(listed: tuple[int, ...] = ()) -> Chart:
    rng = np.random.default_rng(11)
    table = empty_table(N_AG, N_SR)
    for i in range(N_AG):
        for j in range(N_SR):
            table[i][j] = Titre.parse(str(10 * 2 ** int(rng.integers(1, 8))))
    layout = rng.normal(0.0, 2.0, (N_AG + N_SR, 2))
    layout[OFF] = np.nan
    return Chart(
        info={"V": "A(H9N2)", "A": "HI", "l": "TEST"},
        antigens=[Antigen(f"A(H9N2)/EXAMPLETOWN/{i}/2025", passage="MDCK1") for i in range(N_AG)],
        sera=[Serum(f"A(H9N2)/EXAMPLETOWN/{j}/2024", serum_id=f"F{j}") for j in range(N_SR)],
        titres=Titres(table),
        projections=[Projection(layout=layout, stress=1.0, disconnected=listed)],
    )


def _layout(chart: Chart) -> np.ndarray:
    return np.asarray(chart.projections[0].layout, dtype=float)


def test_a_relax_of_every_point_leaves_it_off_the_map() -> None:
    chart = _chart()
    relax, stress = relaxer_for(chart)
    relaxed, after = relax(_layout(chart), np.ones(N_AG + N_SR, dtype=np.bool_))
    assert np.isnan(relaxed[OFF]).all()  # the core alone would have given it a random place
    assert np.isfinite(np.delete(relaxed, OFF, axis=0)).all()
    assert np.isfinite(after) and after == pytest.approx(stress(relaxed))


def test_a_move_holding_the_rest_still_does_not_refuse_it() -> None:
    chart = _chart()
    relax, _ = relaxer_for(chart)
    movable = np.zeros(N_AG + N_SR, dtype=np.bool_)
    movable[0] = True  # a curation move: one point moves, the rest are held
    relaxed, after = relax(_layout(chart), movable)
    assert np.isnan(relaxed[OFF]).all() and np.isfinite(after)
    held = np.delete(np.arange(N_AG + N_SR), [0, OFF])
    assert np.array_equal(relaxed[held], _layout(chart)[held])


def test_its_stress_is_the_stress_of_the_points_on_the_map() -> None:
    chart = _chart()
    _, stress = relaxer_for(chart)
    listed = _chart(listed=(OFF,))
    _, stress_listed = relaxer_for(listed)
    assert np.isfinite(stress(_layout(chart)))
    assert stress(_layout(chart)) == stress_listed(_layout(listed))  # as if it were listed


def test_such_points_are_named_for_the_record() -> None:
    chart = _chart()
    assert without_coordinates(chart, chart.projections[0], _layout(chart)) == [OFF]
    listed = _chart(listed=(OFF,))
    assert without_coordinates(listed, listed.projections[0], _layout(listed)) == []


def test_a_stress_that_is_not_a_number_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """No layout reaches one any more; the refusal is for whatever might, so a cap is never asked
    to judge NaN (``nan <= cap`` is False, which would read as a stress rise, not as a fault)."""
    import af.map.optimise

    monkeypatch.setattr(af.map.optimise, "stress", lambda problem, layout: float("nan"))
    chart = _chart()
    _, stress = relaxer_for(chart)
    with pytest.raises(BuildError, match="not a number is refused"):
        stress(_layout(chart))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_guard_refuses_a_measurement_that_is_not_a_number(value: float) -> None:
    from af.map.curate import CurationError, GuardCheck

    with pytest.raises(ValueError, match="not a number is refused") as raised:
        GuardCheck("stress_rise", value, 1.0, "max")
    assert not isinstance(raised.value, CurationError)  # a fault, not a refused move
    assert GuardCheck("stress_rise", 2.0, 1.0, "max").passed is False  # ordinary refusals unchanged
