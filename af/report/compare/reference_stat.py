"""Convert a shipped round's ``stat/stat.json.xz`` into the reference side of the stat comparison.

A tool run by hand against a read-only round folder or a frozen snapshot of one, like
:mod:`af.report.compare.reference_ae`. The shipped file comes from the legacy ``hidb5-stat``:
nested ``measure -> subtype -> lab -> period -> continent -> count``, where a period is
``YYYYMM``, ``YYYY99`` (dated by year only), ``YYYY`` or ``all``.

The output is long form, one record per cell, with the legacy names kept as written. Names
are normalised only when compared (:func:`af.report.compare.stat.norm`), so the reference
stays a faithful copy of what shipped.

The shipped file does not record its window, so the window is given (the round's own
``conference_data.time_series()``). It is checked: a month cell outside it is an error,
because a wrong window would compare the wrong months without saying so.

Usage::

    python -m af.report.compare.reference_stat ROUND/stat/stat.json.xz OUT.json \\
        --first 2025-08 --last 2026-01
"""

from __future__ import annotations

import argparse
import json
import lzma
import sys
from pathlib import Path
from typing import Any

from af.geo.records import Month
from af.report.compare.stat import REFERENCE_FORMAT, StatCompareError, parse_period
from af.util.artefacts import sha256_path

MEASURES = ("antigens", "sera", "sera_unique")


def read_shipped(path: Path) -> dict[str, Any]:
    """The shipped document, xz-compressed or not."""
    opener = lzma.open if path.suffix == ".xz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return dict(json.load(handle))


def _month(text: str) -> Month:
    period = parse_period(text)
    if not period.is_month:
        raise StatCompareError(f"window end {text!r} is not a month")
    assert period.year is not None and period.month is not None
    return Month(period.year, period.month)


def convert(
    shipped: dict[str, Any], first: Month, last: Month, source: str, sha256: str
) -> dict[str, Any]:
    """Every cell of the shipped document as a record; a month outside the window is an error."""
    if (first.year, first.month) > (last.year, last.month):
        raise StatCompareError(f"window {first}..{last} runs backwards")
    missing = [m for m in MEASURES if m not in shipped]
    if missing:
        raise StatCompareError(f"{source}: no {missing}; not a legacy stat file")
    cells: list[dict[str, Any]] = []
    outside: set[str] = set()
    for measure in MEASURES:
        for subtype, labs in shipped[measure].items():
            for lab, periods in labs.items():
                for period, regions in periods.items():
                    p = parse_period(period)
                    if p.is_month and not (
                        (first.year, first.month) <= (p.year, p.month) <= (last.year, last.month)
                    ):
                        outside.add(period)
                    for region, count in regions.items():
                        cell = {"measure": measure, "subtype": subtype, "lab": lab}
                        cell |= {"period": period, "region": region, "count": int(count)}
                        cells.append(cell)
    if outside:
        raise StatCompareError(
            f"{source}: months {sorted(outside)} outside the window {first}..{last}"
        )
    if not any(c["measure"] == "antigens" for c in cells):
        raise StatCompareError(f"{source}: no antigen cells")
    return {
        "format": REFERENCE_FORMAT,
        "source": {
            "path": source,
            "sha256": sha256,
            "tool": "hidb5-stat (legacy)",
            "date": shipped.get("date"),
        },  # fmt: skip
        "window": {"first": str(first), "last": str(last)},
        "cells": cells,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("shipped", type=Path, help="the round's stat/stat.json.xz")
    parser.add_argument("out", type=Path, help="the reference document to write (JSON)")
    parser.add_argument("--first", required=True, help="the round window's first month, YYYY-MM")
    parser.add_argument("--last", required=True, help="the round window's last month, YYYY-MM")
    args = parser.parse_args(argv)
    if args.out.exists():
        print(f"refusing to overwrite {args.out}", file=sys.stderr)
        return 1
    doc = convert(read_shipped(args.shipped), _month(args.first), _month(args.last),
                  str(args.shipped), sha256_path(args.shipped))  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    n = sum(1 for c in doc["cells"] if c["measure"] == "antigens")
    print(f"{args.out}: {len(doc['cells'])} cells ({n} antigen cells), window "
          f"{doc['window']['first']}..{doc['window']['last']}", file=sys.stderr)  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
