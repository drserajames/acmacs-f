"""Chain input from the tables store: af tables (interface I2) turned into one-layer charts.

A chain step's input is a chart file named by the table's **map hash**, written once per
map hash. The pipeline hashes that file, so a table whose map-relevant content changes
(titres, antigen or serum identity) restarts the chain at its step, while a table whose
lab metadata changes (CDC adds EPI_ISL or a sequenced passage long after a test) does not.

The chart copies ae's representation of a table (whocc-cdc-tsv-ace), so cross-table
identity works as in today's chains:
* a passage carries its harvest date: "MDCK2/SIAT1 (2016-05-12)" (`ae_passage`);
* repeated readings of one cell in one test are merged with the lispmds rules, which is
  how ae's CDC reader collapsed them (eu-ae: whocc-cdc-tsv-ace -> titer_merge);
* two antigen rows of one test with the same identity key (name, annotations, reassortant,
  passage) are each their own point, the later ones annotated DISTINCT so the merge keeps them
  apart, and each is listed per table. This is how af built every map, and it is AD and ae's
  behaviour (Sarah, Q554, 9 Dec 2026: "stick with the AD/ae-style approach to repeat rows for
  TC1"). Pooling such rows into one point was built and then taken out of master (Sarah, 9 Dec
  2026: "Pooling should be on a separate branch for investigation post TC1"); the branch
  ``pooling-investigation`` holds it, with its tests and its measurements.

  Rows a reader marks as repeat tests of one preparation (``source["repeats_row"]``, CDC) are a
  different matter and are still pooled back here, exactly as the reader pooled them before it
  kept the rows, so a CDC chart is the one af always built (Sarah, Q555 (a), 9 Dec 2026: "Leave
  both CDC maps as built"). That is the reader's own documented decision about its own rows, not
  a rule af applies to a collision it has inferred. AD's charts differ in one respect, recorded
  as a known difference: ae kept apart the repeats of the CDC workbook route, which af pools
  (7 rows in the Dec maps). Cells this pooling turns into `*` are listed by ``repeat_drops``.

  A row the table itself already marks DISTINCT (an AD/ae input) stays apart, and the lab id
  never decides: it is not unique, and labs leave it out.
* repeated sera are unchanged (Q450): a later serum with an earlier one's key is DISTINCT.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import lzma
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from af.chain.config import ChainConfigError, TableRef
from af.chart.ace import chart_json_bytes, content_hash, write_chart
from af.chart.merge import DROPPING, antigen_key, serum_key
from af.chart.model import Antigen, Chart, Serum, Titres, empty_table
from af.chart.titre import Titre, merge_titres
from af.store.ref import StoreRef
from af.store.store import Store
from af.tables.cdc import _titre_order
from af.tables.model import Antigen as TableAntigen
from af.tables.model import Table

KIND = "tables"


class RepeatRowsError(ChainConfigError):
    """A reader's repeat marker that does not describe the table: a reader bug, never guessed."""


@dataclass
class RepeatRows:
    """A table's antigen rows, with the rows a reader marked as repeats of one of them pooled
    back into it (see the module docstring)."""

    antigens: list[TableAntigen]
    titres: list[list[list[str]]]
    reader_merged: int = 0  # rows the reader marked as repeat tests of one preparation, pooled


def merge_repeat_rows(table: Table) -> RepeatRows:
    """The antigen rows of one test, with each reader-marked repeat pooled back into the row the
    reader names; sera are untouched. Repeated rows the reader has not marked are left as they
    are and marked DISTINCT later, on the chart (``table_chart_report``).

    A pooled cell's readings are sorted as the CDC reader sorts them (``_reading_order``), so a
    reader-marked repeat rebuilds exactly the cell the reader used to pool."""
    _check_markers(table)
    by_row = {a.source["row"]: i for i, a in enumerate(table.antigens) if "row" in a.source}
    out = RepeatRows([], [])
    place: dict[int, int] = {}  # table row -> its row in `out`
    pooled: set[int] = set()
    for i, a in enumerate(table.antigens):
        readings = table.titres[i]
        if "repeats_row" in a.source:
            t = place[by_row[a.source["repeats_row"]]]
            out.titres[t] = [x + y for x, y in zip(out.titres[t], readings, strict=True)]
            out.reader_merged += 1
            pooled.add(t)
            continue
        place[i] = len(out.antigens)
        out.antigens.append(a)
        out.titres.append([list(r) for r in readings])
    for k in pooled:
        out.titres[k] = [sorted(r, key=_reading_order) for r in out.titres[k]]
    return out


def _check_markers(table: Table) -> None:
    """Every ``repeats_row`` names an earlier, unmarked row of the same identity key, and the
    first row's ``repeated_rows`` lists exactly the rows that name it. A ``repeated_rows`` none of
    whose rows is in the table is a table stored before the reader kept the rows (it pooled them
    itself): nothing to pool, and nothing wrong. Anything else is fatal:
    a wrong marker would silently pool two preparations, or split one."""
    where = table.table_id or table.source_key
    rows = [a.source.get("row") for a in table.antigens]
    by_row: dict[object, int] = {}
    for i, r in enumerate(rows):
        if r is not None and by_row.setdefault(r, i) != i:
            raise RepeatRowsError(f"{where}: two antigens claim source row {r}")
    named: dict[int, list[object]] = {}
    for i, a in enumerate(table.antigens):
        if "repeats_row" not in a.source:
            continue
        r = a.source["repeats_row"]
        t = by_row.get(r) if isinstance(r, int) and not isinstance(r, bool) else None
        what = f"{where}: antigen row {rows[i]} ({a.name}) repeats row {r!r}"
        if t is None or t >= i:
            raise RepeatRowsError(f"{what}, which is not an earlier row of the table")
        if "repeats_row" in table.antigens[t].source:
            raise RepeatRowsError(f"{what}, itself a repeat: markers must name the first row")
        if antigen_key(_chart_antigen(a)) != antigen_key(_chart_antigen(table.antigens[t])):
            raise RepeatRowsError(f"{what}, which has another identity key")
        named.setdefault(t, []).append(rows[i])
    for t, a in enumerate(table.antigens):
        listed = a.source.get("repeated_rows")
        if listed is None and t not in named:
            continue
        if t not in named and not any(r in by_row for r in listed or []):
            continue  # stored by a reader that pooled the rows itself: none of them is here
        if sorted(listed or []) != sorted(named.get(t, [])):  # type: ignore[type-var]
            raise RepeatRowsError(
                f"{where}: antigen row {rows[t]} ({a.name}) lists repeated rows {listed!r},"
                f" but rows {named.get(t, [])} name it"
            )


def _reading_order(reading: str) -> tuple[int, int, str]:
    """How the CDC reader orders a pooled cell (``af.tables.cdc._titre_order``); a reading that
    is not a number goes last, as written."""
    if reading.lstrip("<>").isdigit():
        return (*_titre_order(reading), "")
    return (sys.maxsize, 3, reading)


def repeat_drops(table: Table, rows: RepeatRows | None = None) -> list[str]:
    """Cells with several readings in one test that the merge turns into `*`, and why.

    Without this they would be a silent missing titre (the chain only ever sees the merged
    cell). Measurement only: the merge itself is unchanged (Sarah, Q64: keep sd_limit). Read
    after the reader-marked repeats are pooled, so such a repeat reports its cell as before.
    """
    rows = rows or merge_repeat_rows(table)
    out = []
    for i, row in enumerate(rows.titres):
        for j, readings in enumerate(row):
            if len(readings) > 1:
                _, outcome = merge_titres([Titre.parse(r) for r in readings])
                if outcome in DROPPING:
                    a, s = rows.antigens[i], table.sera[j]
                    out.append(
                        f"{a.name} {a.passage} × {s.name} {s.serum_id}: "
                        f"{' '.join(readings)} → * ({outcome.value})"
                    )
    return out


def cell_titre(readings: list[str]) -> Titre:
    """One cell: no reading is missing, several readings are merged (lispmds)."""
    titres = [Titre.parse(r) for r in readings]
    if len(titres) <= 1:
        return titres[0] if titres else Titre.parse("*")
    merged, _ = merge_titres(titres)
    return merged


def table_chart(table: Table) -> Chart:
    """An af table as a one-layer chart, in ae's representation (see the module docstring)."""
    return table_chart_and_repeats(table)[0]


@dataclass
class TableChart:
    chart: Chart
    distinct_marked: list[str]  # repeats kept apart: antigens and sera alike (Q450, Q554)
    drops: list[str]  # cells the merge turned into `*` (`repeat_drops`)
    reader_merged: int  # rows the reader marked as repeat tests of one preparation, pooled


def table_chart_report(table: Table) -> TableChart:
    """The chart and the record of what was done to its repeated rows (module docstring).
    Every later sample with an earlier one's key (a serum's id included) is annotated DISTINCT,
    so the merge keeps them apart."""
    rows = merge_repeat_rows(table)
    chart = _chart(table, rows.antigens, rows.titres)
    marked = _mark_repeats(chart.antigens, antigen_key, "AG")
    marked += _mark_repeats(chart.sera, serum_key, "SR")
    return TableChart(chart, marked, repeat_drops(table, rows), rows.reader_merged)


def table_chart_and_repeats(table: Table) -> tuple[Chart, list[str]]:
    """The chart, and the samples marked DISTINCT (``table_chart_report``)."""
    made = table_chart_report(table)
    return made.chart, made.distinct_marked


def _mark_repeats(points: list, key, kind: str) -> list[str]:
    seen: set = set()
    marked = []
    for p in points:
        if p.distinct:
            continue
        k = key(p)
        if k in seen:
            p.annotations = (*p.annotations, "DISTINCT")
            ids = " ".join(getattr(p, "lab_ids", ()) or ())
            marked.append(
                f"{kind} {p.designation()}{f' ({ids})' if ids else ''}: repeated, marked DISTINCT"
            )
        else:
            seen.add(k)
    return marked


def _chart_antigen(a: TableAntigen) -> Antigen:
    return Antigen(
        name=a.name,
        passage=a.ae_passage(),
        reassortant=a.reassortant,
        annotations=tuple(a.annotations),
        date=a.date or "",
        lab_ids=tuple(a.lab_ids),
        extra={"L": a.lineage[0]} if a.lineage else {},
    )


def _table_chart(table: Table) -> Chart:
    """Every row as written, repeats not pooled or marked (what af cached before 8 Dec 2026)."""
    return _chart(table, table.antigens, table.titres)


def _chart(table: Table, rows: Sequence[TableAntigen], titres: list[list[list[str]]]) -> Chart:
    antigens = [_chart_antigen(a) for a in rows]
    sera = [
        Serum(
            name=s.name,
            serum_id=s.serum_id,
            passage=s.ae_passage(),
            reassortant=s.reassortant,
            annotations=tuple(s.annotations),
            species=s.species,
            extra={"L": s.lineage[0]} if s.lineage else {},
        )
        for s in table.sera
    ]
    cells = empty_table(len(antigens), len(sera))
    for i, row in enumerate(titres):
        for j, readings in enumerate(row):
            cells[i][j] = cell_titre(readings)
    date = table.test_date.strftime("%Y%m%d") + (
        f".{table.date_suffix}" if table.date_suffix > 1 else ""
    )
    info = {"V": table.subtype, "A": table.assay, "l": table.lab, "D": date}
    if table.rbc:
        info["r"] = table.rbc
    return Chart(info=info, antigens=antigens, sera=sera, titres=Titres(cells))


def _needs_write(path: Path, chart: Chart, repeats: bool) -> bool:
    """Whether this table's chart file has to be written.

    Absent: always. Present and the table has no repeated row: never — the name carries the
    map hash, so the content is settled. Present and the table HAS repeats (rows marked DISTINCT,
    or antigens pooled by the reader's marker): only if the bytes differ, because the name cannot
    say how an older af treated them (one cached before marking could never merge; ones cached
    between 8 and 9 Dec 2026 pooled unmarked repeats, which master no longer does). Rewriting
    every marked table on every load made concurrent loaders of one shared inputs directory race
    over the file.

    An unreadable file is replaced rather than fatal: it is a cache, rebuilt here exactly from
    the store, which has already verified the table's content hash.
    """
    if not path.exists():
        return True
    if not repeats:
        return False
    try:
        return content_hash(path) != hashlib.sha256(chart_json_bytes(chart)).hexdigest()
    except (ValueError, OSError, EOFError, lzma.LZMAError):  # damaged beyond reading
        return True


def tables_from_store(
    store_root: Path,
    dataset: str,
    inputs_dir: Path,
    exclude: set[str] = frozenset(),  # type: ignore[assignment]
) -> tuple[StoreRef, list[TableRef]]:
    """The dataset's CURRENT tables as chain inputs, in (date, suffix) order.

    Each table becomes `<inputs_dir>/<table_id>.<map_hash[:16]>.ace`, written only if absent or
    (see `_needs_write`) different, so repeated loads of one `inputs_dir` leave the files alone.
    The stored table is checked against its content hash (on read) and its map hash (here).
    Every id in `exclude` must name a table of the dataset (design rule 1).
    """
    store = Store.open(store_root)
    ref = store.current(KIND, dataset)
    version = store.resolve(ref)
    index = json.loads((version / "index.json").read_text())["tables"]
    unmatched = set(exclude) - set(index)
    if unmatched:
        raise ChainConfigError(f"exclusions match no table in {dataset}: {sorted(unmatched)}")
    inputs_dir.mkdir(parents=True, exist_ok=True)
    refs = []
    for table_id, entry in index.items():
        if table_id in exclude:
            continue
        text = (version / "tables" / f"{table_id}.json").read_text(encoding="utf-8")
        table = Table.from_json(json.loads(text))  # verifies the content hash
        if table.map_hash() != entry["map_hash"]:
            raise ChainConfigError(f"{table_id}: map hash differs from the store's index")
        made = table_chart_report(table)
        path = inputs_dir / f"{table_id}.{entry['map_hash'][:16]}.ace"
        repeats = bool(made.distinct_marked or made.reader_merged)
        if _needs_write(path, made.chart, repeats):
            write_chart(made.chart, path)
        date = datetime.date.fromisoformat(entry["date"])
        suffix = int(entry["date_suffix"])
        refs.append(
            TableRef(
                table_id,
                path,
                date,
                suffix,
                tuple(table.warnings),
                tuple(made.drops),
                tuple(made.distinct_marked),
            )
        )
    if not refs:
        raise ChainConfigError(f"no tables in {dataset}")
    return ref, sorted(refs, key=lambda t: (t.date, t.suffix))
