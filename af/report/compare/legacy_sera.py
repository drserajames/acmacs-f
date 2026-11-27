"""A legacy serum count for the stat comparison only: the shipped rule, applied to af's store.

**This is not af's serum measure.** af counts sera as ``sera_new`` and ``sera_used``
(:mod:`af.stat.counts`, Sarah's definitions of 25 Sep 2026), and nothing outside the
comparison reads this module. It exists because the shipped stat pages count sera another
way, and a count is only comparable with one made by the same rule (Sarah, Q388 (b), 27 Nov
2026).

The shipped rule (legacy ``hidb5-stat``, ``scan_sera``):

- a serum *record* is one database serum: in af, one ``serum_key``;
- it is dated by the collection month of its first homologous antigen when the database
  records one, and otherwise by its strain's year, as the period ``YYYY99``;
- it counts when that period lies in ``[first, month after last)``, compared as text, so a
  year-only period ``YYYY99`` counts only when it sorts inside the window;
- ``sera_unique`` counts every record, and ``sera`` counts the first record of each strain
  name only;
- the lab is that of the record's first table.

**Homologous antigens: none.** The shipped databases record no homologous antigen for any
serum (measured, 27 Nov 2026, on the Feb and Sep databases of all three subtypes), so that
branch never applied. af's store has no such link either. So every serum is dated by its
strain year, which is what the shipped tool did in practice, and windows that hold no
``YYYY99`` period count no sera at all. This was checked on Feb 2026: the rule above, run over
the Feb database, reproduces every shipped serum cell.

Where af cannot copy the database exactly, the choice is stated:

- "first table" is the earliest by (date, date_suffix, lab, table_id), as for antigens; the
  database's own table order is not kept;
- for ``sera``, the record kept per name is the first by ``serum_key``;
- a serum whose name has no year is not dated (the shipped tool's ``"" + "99"`` falls in no
  window), and is counted apart.

Usage::

    python -m af.report.compare.legacy_sera SEROLOGY_VERSION OUT.json --first YYYY-MM --last YYYY-MM
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from af.geo.records import Month
from af.report.compare.stat import LEGACY_FORMAT, StatCompareError, parse_period

PURPOSE = (
    "a legacy serum count, made only to be comparable with the shipped stat pages "
    "(Q388 (b)); not af's own serum measure, which is sera_new and sera_used"
)
MEASURES = ("sera", "sera_unique")


@dataclass(frozen=True)
class LegacySerum:
    """One serum record, with what the legacy rule reads."""

    subtype: str
    lineage: str
    serum_key: str
    name: str
    first_lab: str  # lab of the earliest table the record appears in


def legacy_sera(con: Any) -> list[LegacySerum]:
    """Every serum record in the store. Unlike af's own counts, a serum with no readings
    still counts, as every serum in the shipped database did."""
    rows = con.execute(
        """
        SELECT t.subtype, max(coalesce(s.lineage, t.lineage, '')), s.serum_key, min(s.name),
               arg_min(t.lab, (t.date, coalesce(t.date_suffix, 0), t.lab, t.table_id))
        FROM sera s JOIN tables t USING (table_id)
        GROUP BY t.subtype, s.serum_key
        ORDER BY ALL
        """
    ).fetchall()
    return [LegacySerum(*r) for r in rows]


def strain_year(name: str) -> int | None:
    """The year at the end of a strain name (``TYPE/PLACE/ISOLATE/YEAR``), or None."""
    parts = name.split("/")
    if len(parts) == 4 and re.fullmatch(r"\d{4}", parts[3]):
        return int(parts[3])
    return None


def _code(month: Month) -> int:
    return month.year * 100 + month.month


def in_window(year: int, first: Month, last: Month) -> bool:
    """The shipped text comparison ``start <= "YYYY99" < end``, done on numbers."""
    return _code(first) <= year * 100 + 99 < _code(last.next())


def _groups(serum: LegacySerum, split: Iterable[str]) -> list[str]:
    """The serum's subtype, and for a split subtype also the legacy lineage row
    (subtype and lineage run together, e.g. ``B`` + ``VICTORIA``)."""
    if serum.subtype not in split:
        return [serum.subtype]
    return [serum.subtype, f"{serum.subtype}{serum.lineage.upper() or 'UNKNOWN'}"]


def count(
    records: Iterable[LegacySerum], first: Month, last: Month, split: Iterable[str]
) -> tuple[Counter[tuple[str, str, str, int]], Counter[str]]:
    """Cells ``(measure, subtype, lab, year) -> sera`` (lab and subtype "all" included), and
    what was left out: ``"no year"`` and ``"outside the window"`` record counts."""
    split = tuple(split)
    cells: Counter[tuple[str, str, str, int]] = Counter()
    left_out: Counter[str] = Counter()
    seen_names: set[tuple[str, str]] = set()
    for serum in sorted(records, key=lambda s: (s.subtype, s.serum_key)):
        year = strain_year(serum.name)
        if year is None:
            left_out["no year"] += 1
            continue
        if not in_window(year, first, last):
            left_out["outside the window"] += 1
            continue
        measures = ["sera_unique"]
        if (serum.subtype, serum.name) not in seen_names:
            seen_names.add((serum.subtype, serum.name))
            measures.append("sera")
        # As the shipped tool: once under the subtype, once under its lineage row if split,
        # and once under "all" (never once per lineage row).
        for measure in measures:
            for subtype in [*_groups(serum, split), "all"]:
                for lab in (serum.first_lab, "all"):
                    cells[(measure, subtype, lab, year)] += 1
    return cells, left_out


def document(
    records: Iterable[LegacySerum], first: Month, last: Month, split: Iterable[str],
    source: dict[str, Any],
) -> dict[str, Any]:  # fmt: skip
    """The comparison-ready document: cells as the shipped file lays them out (period
    ``YYYY99``, ``YYYY`` and ``all``; region ``all`` only, as af's regions are another
    vocabulary)."""
    cells, left_out = count(records, first, last, split)
    out: list[dict[str, Any]] = []
    for (measure, subtype, lab, year), n in sorted(cells.items()):
        for period in (f"{year}99", f"{year}"):
            out.append({"measure": measure, "subtype": subtype, "lab": lab,
                        "period": period, "region": "all", "count": n})  # fmt: skip
    totals: Counter[tuple[str, str, str]] = Counter()
    for (measure, subtype, lab, _), n in cells.items():
        totals[(measure, subtype, lab)] += n
    for (measure, subtype, lab), n in sorted(totals.items()):
        out.append({"measure": measure, "subtype": subtype, "lab": lab,
                    "period": "all", "region": "all", "count": n})  # fmt: skip
    return {
        "format": LEGACY_FORMAT,
        "purpose": PURPOSE,
        "source": source,
        "window": {"first": str(first), "last": str(last)},
        "rule": "legacy hidb5-stat scan_sera: dated by strain year (YYYY99), counted when "
        "first <= YYYY99 < month after last",
        "left_out": dict(left_out),
        "cells": out,
    }


def _month(text: str) -> Month:
    period = parse_period(text)
    if not period.is_month:
        raise StatCompareError(f"{text!r} is not a month (YYYY-MM)")
    assert period.year is not None and period.month is not None
    return Month(period.year, period.month)


def main(argv: list[str] | None = None) -> int:
    from af.serology import query

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("serology", type=Path, help="a serology store version directory")
    parser.add_argument("out", type=Path, help="the document to write (JSON)")
    parser.add_argument("--first", required=True, help="the round window's first month")
    parser.add_argument("--last", required=True, help="the round window's last month")
    parser.add_argument(
        "--split", action="append", default=[],
        help="a subtype whose sera are also counted per lineage, as the shipped file does "
        "(repeat); give the subtype as the store names it",
    )  # fmt: skip
    args = parser.parse_args(argv)
    if args.out.exists():
        print(f"refusing to overwrite {args.out}", file=sys.stderr)
        return 1
    records = legacy_sera(query.connect(args.serology))
    if not records:
        raise StatCompareError(f"{args.serology}: no sera")
    source = {"serology": str(args.serology), "version": args.serology.name}
    doc = document(records, _month(args.first), _month(args.last), args.split, source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{args.out}: {len(records)} serum records, left out {doc['left_out']}; {PURPOSE}",
          file=sys.stderr)  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
