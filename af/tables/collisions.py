"""Two antigen rows of one table that a chart would take for one antigen.

A chart identifies an antigen by name, annotations, reassortant and passage with its harvest
date (af.chart.merge.antigen_key). Two rows of one test that agree on all of it become one
point when the table is charted, their readings pooled cell by cell, a cell whose readings
disagree (SD > 1) becoming `*` (af.chain.tables; Sarah, Q551). The table is still where the
question belongs: were they one preparation
tested twice, or two that the lab's labels do not tell apart? A lab id cannot answer it (it
is not unique, and is not part of the identity), so the warning names both rows and says which
carries an id, for a reader to judge.

Rows a reader has already marked as repeat tests of one preparation (``source["repeats_row"]``,
CDC workbooks) are its own documented decision and warned there; they are not repeated here.
"""

from __future__ import annotations

from collections.abc import Iterable

from af.chart.merge import antigen_key
from af.chart.model import Antigen as ChartAntigen

from .model import Antigen, Table

#: the warning's fixed text; af.tables.warnings keys its review class on it
SHARE_IDENTITY = "share one chart identity"


def chart_key(antigen: Antigen) -> tuple:
    """The antigen's identity in a chart: the fields af.chain.tables carries into the chart
    antigen that antigen_key reads (the passage as ae writes it, harvest date included)."""
    return antigen_key(
        ChartAntigen(
            name=antigen.name,
            passage=antigen.ae_passage(),
            reassortant=antigen.reassortant,
            annotations=tuple(antigen.annotations),
        )
    )


def warnings(table: Table) -> list[str]:
    """One warning per pair of rows (the first with each later one) sharing a chart identity,
    skipping rows the reader marked as repeats of that first row."""
    first: dict[tuple, int] = {}
    out = []
    for i, antigen in enumerate(table.antigens):
        if "DISTINCT" in antigen.annotations:
            continue
        j = first.setdefault(chart_key(antigen), i)
        if j == i:
            continue
        earlier = table.antigens[j]
        if antigen.source.get("repeats_row") is not None and antigen.source[
            "repeats_row"
        ] == earlier.source.get("row"):
            continue
        out.append(
            f"antigen {_where(earlier, j)} and {_where(antigen, i)} {SHARE_IDENTITY}: "
            f"{earlier.name} {earlier.ae_passage()}; lab id on {_ids(earlier, antigen, j, i)}"
        )
    return out


def add(tables: Iterable[Table]) -> int:
    """Append each table's collision warnings to it; the number added."""
    n = 0
    for table in tables:
        found = warnings(table)
        table.warnings.extend(found)
        n += len(found)
    return n


def _where(antigen: Antigen, index: int) -> str:
    row = antigen.source.get("row")
    return f"row {row}" if row is not None else f"#{index}"


def _ids(a: Antigen, b: Antigen, i: int, j: int) -> str:
    have = [_where(x, n) for x, n in ((a, i), (b, j)) if x.lab_ids]
    if len(have) == 2:
        same = "the same" if a.lab_ids == b.lab_ids else "different"
        return f"both ({same})"
    return have[0] if have else "neither"
