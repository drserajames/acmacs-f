"""A map's column bases from the table alone, then one relax ([maps.table_only_bases]): the older
pipeline's post-download strip as a named map decision. Synthetic charts, invented names only."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from af.chart.column_bases import table_only_bases
from af.chart.model import Antigen, Chart, Projection, Serum, Titres, empty_table
from af.chart.titre import Titre
from af.map.build import _table_only_bases, relaxer_for
from af.map.config import TableOnlyBasesConfig
from af.map.roundconfig import ConfigError, load_maps_config

from .test_roundconfig import GOOD, write

DAY = dt.date(2026, 12, 5)
ANCHOR = 'layout_stand_in = "charts/example.ace"\n'
TABLE_ONLY = (
    '  [maps.table_only_bases]\n  name = "strip"\n'
    '  reason = "the forced bases sit above every titre"\n'
    "  decided = 2026-12-05\n"
)
RULE = TableOnlyBasesConfig("strip", "test", DAY)


CHAIN = 'chain = "lab/a/main"\n'


def _load(tmp_path: Path, extra: str, source: str = CHAIN) -> Any:
    return load_maps_config(write(tmp_path, GOOD.replace(ANCHOR, source + extra, 1)))


def test_the_decision_is_read(tmp_path: Path) -> None:
    config, _ = _load(tmp_path, TABLE_ONLY)
    assert config.maps[0].table_only_bases == TableOnlyBasesConfig(
        "strip", "the forced bases sit above every titre", DAY
    )
    assert _load(tmp_path, "")[0].maps[0].table_only_bases is None  # unset: nothing changes


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ('  [maps.table_only_bases]\n  name = "strip"\n  decided = 2026-12-05\n', "missing reason"),
        (TABLE_ONLY + "  relax = false\n", "unknown key"),
        (TABLE_ONLY + '\n  [[maps.column_bases]]\n  name = "n"\n  reason = "r"\n'
         '  decided = 2026-12-05\n  sera = ["X"]\n  value = 5.0\n', "give one"),
    ],
)  # fmt: skip
def test_a_bad_decision_is_refused(tmp_path: Path, extra: str, message: str) -> None:
    with pytest.raises((ConfigError, ValueError), match=message):
        _load(tmp_path, extra)


def test_the_decision_needs_a_chain_to_relax_from(tmp_path: Path) -> None:
    with pytest.raises((ConfigError, ValueError), match="needs a chain"):
        _load(tmp_path, TABLE_ONLY, source=ANCHOR)


def _chart() -> Chart:
    """8 antigens x 4 sera, every cell a titre, plus one antigen with a single titre (disconnected:
    fewer than 3 regular titres). Forced bases 2 above the table's, as a merge whose `>` titres did
    not survive leaves them."""
    n_ag, n_sr = 9, 4
    rng = np.random.default_rng(7)
    table = empty_table(n_ag, n_sr)
    for i in range(8):
        for j in range(n_sr):
            table[i][j] = Titre.parse(str(10 * 2 ** int(rng.integers(1, 8))))
    table[8][0] = Titre.parse("40")
    layout = rng.normal(0.0, 2.0, (n_ag + n_sr, 2))
    layout[8] = np.nan
    chart = Chart(
        info={"V": "A(H9N2)", "A": "HI", "l": "TEST"},
        antigens=[Antigen(f"A(H9N2)/EXAMPLETOWN/{i}/2025", passage="MDCK1") for i in range(n_ag)],
        sera=[Serum(f"A(H9N2)/EXAMPLETOWN/{j}/2024", serum_id=f"F{j}") for j in range(n_sr)],
        titres=Titres(table),
        projections=[Projection(layout=layout, stress=1.0, disconnected=(8,))],
    )
    chart.forced_column_bases = chart.raw_column_bases() + 2.0
    return chart


def test_every_forced_base_is_dropped_for_the_tables_own() -> None:
    chart = _chart()
    stage = chart.projections[0]
    assert np.array_equal(chart.column_bases(projection=stage), chart.raw_column_bases() + 2.0)
    result = table_only_bases(chart, stage)
    after = result.projection.forced_column_bases
    assert after is not None and np.array_equal(after, chart.raw_column_bases())
    assert result.projection.stress is None  # the old stress used the old bases
    assert stage.forced_column_bases is None and stage.stress == 1.0  # input untouched
    assert [(c.before - c.after) for c in result.changes] == [2.0] * 4  # every serum reported
    again = table_only_bases(chart, result.projection)  # idempotent
    assert all(c.before == c.after for c in again.changes)


def test_the_minimum_column_basis_still_applies() -> None:
    chart = _chart()
    stage = Projection(layout=chart.projections[0].layout, minimum_column_basis="1280")
    after = table_only_bases(chart, stage).projection.forced_column_bases
    assert after is not None and np.array_equal(after, np.maximum(chart.raw_column_bases(), 7.0))


def test_the_map_is_relaxed_once_from_its_own_layout_and_recorded() -> None:
    chart = _chart()
    stage = chart.projections[0]
    layout = np.asarray(stage.layout, dtype=float)
    projection, relaxed, record = _table_only_bases(chart, stage, layout, RULE)
    assert np.array_equal(projection.forced_column_bases, chart.raw_column_bases())
    assert np.isnan(relaxed[8]).all()  # a disconnected point stays off the map
    assert np.isfinite(np.delete(relaxed, 8, axis=0)).all()
    _, stress_new = relaxer_for(chart, projection=projection)
    s = record["stress"]
    assert s["after_relax"] == pytest.approx(stress_new(relaxed))
    assert s["after_relax"] < s["new_bases_before_relax"]  # the relax fitted the new problem
    _, stress_old = relaxer_for(chart, projection=stage)
    assert s["old_bases"] == pytest.approx(stress_old(layout))
    assert record["sera"] == 4 and record["changed"] == 4
    assert record["moved"]["points"] == 12 and record["moved"]["max"] > 0  # the 12 on the map
    assert (record["name"], record["reason"], record["decided"]) == ("strip", "test", "2026-12-05")
    assert json.loads(json.dumps(record, allow_nan=False)) == record  # plain JSON for provenance
