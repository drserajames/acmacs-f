"""A round merge removes points AFTER the layer merge, so the merge report's indices are the merged
chart's, not the finished map's (Q436, Sarah 5 Dec 2026: name the cells from the merged chart).

Naming them from the finished map ran off the end when a rule removed 10 sera, and mis-named smaller
removals silently. These tests pin both halves: the right names, and the counter that makes the one
real consequence of the ruling visible — a cell naming a point the map does not contain.
Synthetic charts throughout.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from af.chain.diagnostics import step_diagnostics
from af.chart.merge import MergeReport
from af.chart.model import Antigen, Chart, Projection, Serum, Titres
from af.chart.titre import Titre


def _chart(n_antigens: int, n_sera: int) -> Chart:
    """A small chart whose designations say their own index, so a shift is unmistakable."""
    antigens = [
        Antigen(name=f"A(H9N2)/EXAMPLETOWN/{i}/2026", passage="MDCK1") for i in range(n_antigens)
    ]
    sera = [Serum(name=f"A(H9N2)/EXAMPLETOWN/{j}/2026", serum_id=f"EXAMPLELAB-{j}")
            for j in range(n_sera)]  # fmt: skip
    table = [[Titre.parse("40") for _ in range(n_sera)] for _ in range(n_antigens)]
    rng = np.random.default_rng(0)
    return Chart(
        info={"D": "20260101"},
        antigens=antigens,
        sera=sera,
        titres=Titres(table=table),
        # step_diagnostics reads the best projection; these coordinates are never looked at
        projections=[Projection(layout=rng.random((n_antigens + n_sera, 2)), stress=1.0)],
    )


def _merged_and_chosen(n_sera: int, keep: int) -> tuple[Chart, Chart]:
    """The merged chart, and the map left after a rule removed its last `n_sera - keep` sera."""
    merged = _chart(3, n_sera)
    chosen = _chart(3, n_sera)
    chosen.sera = chosen.sera[:keep]
    chosen.titres = Titres(table=[row[:keep] for row in merged.titres.table])
    chosen.projections = [Projection(layout=chosen.projections[0].layout[: 3 + keep], stress=1.0)]
    return merged, chosen


def _report(dropped: list[tuple[int, int, str]], slack: dict[int, float] | None = None):
    return MergeReport(
        outcomes=Counter({"sd-too-big": len(dropped)}),
        dropped=dropped,
        column_basis_slack=slack or {},
    )


def _diagnostics(chosen: Chart, report, merged: Chart | None):
    return step_diagnostics(chosen, None, None, None, None, None, None, report, merged=merged)


def test_a_cell_on_a_surviving_serum_is_named_from_the_merged_chart() -> None:
    merged, chosen = _merged_and_chosen(n_sera=12, keep=2)
    d = _diagnostics(chosen, _report([(0, 1, "sd-too-big")]), merged)
    assert "EXAMPLETOWN/1/2026 EXAMPLELAB-1" in d["dropped_cells"][0]["cell"]
    assert d["dropped_cells_on_removed_points"] == 0


def test_the_index_that_used_to_run_off_the_end_now_names_its_serum() -> None:
    """Serum 11 of the merged chart does not exist in a 2-serum map: this is sep's crash."""
    merged, chosen = _merged_and_chosen(n_sera=12, keep=2)
    d = _diagnostics(chosen, _report([(0, 11, "sd-too-big")]), merged)
    assert "EXAMPLETOWN/11/2026" in d["dropped_cells"][0]["cell"]
    assert d["dropped_cells_on_removed_points"] == 1


def test_naming_from_the_finished_map_is_what_crashed() -> None:
    """Without `merged` the old behaviour is reproduced, so the test says why the argument
    exists at all."""
    _, chosen = _merged_and_chosen(n_sera=12, keep=2)
    try:
        _diagnostics(chosen, _report([(0, 11, "sd-too-big")]), None)
    except IndexError:
        return
    raise AssertionError("expected the pre-fix IndexError when the report's index is not the map's")


def test_every_dropped_cell_is_still_reported_one_for_one() -> None:
    """The record must keep one entry per merge drop: nothing is filtered by the fix."""
    merged, chosen = _merged_and_chosen(n_sera=12, keep=2)
    dropped = [(0, 1, "sd-too-big"), (1, 11, "sd-too-big"), (2, 5, "sd-too-big")]
    d = _diagnostics(chosen, _report(dropped), merged)
    assert len(d["dropped_cells"]) == len(dropped) == d["sd_too_big_cells"]
    assert d["dropped_cells_on_removed_points"] == 2


def test_column_basis_slack_is_named_from_the_merged_chart_too() -> None:
    """The twin of the same bug: its serum indices come from the same report."""
    merged, chosen = _merged_and_chosen(n_sera=12, keep=2)
    d = _diagnostics(chosen, _report([], slack={11: 2.5, 1: 3.0}), merged)
    named = {e["serum"] for e in d["column_basis_slack"]}
    assert any("EXAMPLETOWN/11/2026" in n for n in named)
    assert d["column_basis_slack_on_removed_sera"] == 1


def test_a_step_that_removed_nothing_records_no_counters() -> None:
    """Every other caller leaves `merged` unset, and its record must not grow a key."""
    chosen = _chart(3, 4)
    d = _diagnostics(chosen, _report([(0, 2, "sd-too-big")]), None)
    assert "EXAMPLETOWN/2/2026 EXAMPLELAB-2" in d["dropped_cells"][0]["cell"]
    assert "dropped_cells_on_removed_points" not in d
    assert "column_basis_slack_on_removed_sera" not in d


def test_passing_the_same_chart_as_merged_changes_nothing_but_adds_the_counters() -> None:
    """A round merge with no removal rules passes the chart it already has."""
    chosen = _chart(3, 4)
    report = _report([(0, 2, "sd-too-big")])
    with_merged = _diagnostics(chosen, report, _chart(3, 4))
    without = _diagnostics(chosen, report, None)
    assert with_merged["dropped_cells"] == without["dropped_cells"]
    assert with_merged["dropped_cells_on_removed_points"] == 0


def test_the_readings_come_from_the_chart_the_cell_was_named_from() -> None:
    """Name and readings must describe the same cell, or a record is self-consistent nonsense."""
    merged, chosen = _merged_and_chosen(n_sera=12, keep=2)
    merged.titres.table[0][11] = Titre.parse("<10")
    merged.titres.layers = [{(0, 11): Titre.parse("80")}]
    d = _diagnostics(chosen, _report([(0, 11, "sd-too-big")]), merged)
    assert d["dropped_cells"][0]["readings"] == ["80"]
