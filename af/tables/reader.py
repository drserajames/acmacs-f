"""The read loop every workbook reader shares, the file-name date and the dilution check.

Each lab's reader differs in how it reads one sheet (its ``SheetReader``) and in a few rules about
which sheets of a file are its tests. Everything around that is the same and lives here: hash the
file for provenance, open it (a broken file is an error and the rest are still read), try each
sheet, keep a sheet's error and go on, and check each table (``Table.check``, then the titre check
of any rename, :func:`af.tables.aliases.check_titres`).

A reader passes:

- ``sheet_table(book, sheet)``: the sheet's table. It raises :class:`NotATable` for a sheet that is
  not one of the file's tests (reported in ``skipped_tests``, or silent with no message), and one of
  :data:`SHEET_ERRORS` for a test it cannot read;
- ``select(book, result)``, optional: the sheets to try, when not all of them;
- ``finish(book, result)``, optional: checks over the whole file once its sheets are read;
- ``defer_errors``: keep a file's sheet errors on the book for ``finish`` to place, instead of
  reporting them at once (VIDRL: a file's extra sheets are comparisons, errors only when no sheet
  was the file's test).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import aliases, dates
from .cdc import ReadResult
from .model import Table
from .rules import Rules
from .sheet import Sheet, SheetError, load_or_error

#: what a sheet may raise for a test the reader cannot read: an error, and the next sheet is read
SHEET_ERRORS: tuple[type[Exception], ...] = (SheetError, dates.DateError, LookupError, ValueError)

_FILE_DATE = re.compile(r"(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)")


class NotATable(Exception):
    """A sheet that is not one of the file's tests. Its message goes to ``skipped_tests``; an
    empty message skips the sheet without a word (an empty sheet)."""


def file_date(path: Path) -> str | None:
    """The ISO date a file name carries as eight digits (whocc-tables: ``...-YYYYMMDD.xlsx``), or
    None when it has none or the digits are not a date. The digits must stand alone: a longer run
    of digits is a number, not a date."""
    m = _FILE_DATE.search(path.name)
    if m is None:
        return None
    try:
        return dt.date(int(m[1]), int(m[2]), int(m[3])).isoformat()
    except ValueError:
        return None


def is_dilution(n: int) -> bool:
    """10 x 2^k: an HI titre off the series is a typing error (604 for 640, 32 for 320)."""
    return n >= 10 and n % 10 == 0 and (n // 10) & (n // 10 - 1) == 0


@dataclass
class Book:
    """One workbook being read, for the reader's callbacks."""

    path: Path
    sheets: list[Sheet]
    #: errors already in the result when this file's sheets started: a file check that should
    #: speak only when its sheets raised nothing compares against it
    errors_before: int
    #: the names of the sheets that gave a table, in order
    read: list[str] = field(default_factory=list)
    #: the sheet errors held back (``defer_errors``)
    deferred: list[str] = field(default_factory=list)

    @property
    def date(self) -> str | None:
        return file_date(self.path)


def read_workbooks(
    paths: Iterable[Path],
    rules: Rules,
    *,
    reader: str,
    sheet_table: Callable[[Book, Sheet], Table],
    select: Callable[[Book, ReadResult], Iterable[Sheet]] | None = None,
    finish: Callable[[Book, ReadResult], None] | None = None,
    defer_errors: bool = False,
) -> ReadResult:
    """Read every sheet of every workbook in ``paths``. ``reader`` names the module, for
    provenance."""
    result = ReadResult(tables=[], rows=0)
    for path in paths:
        provenance = {
            "file": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "reader": reader,
        }
        sheets = load_or_error(path, result.errors)
        if sheets is None:
            continue
        book = Book(path, sheets, errors_before=len(result.errors))
        for sheet in sheets if select is None else select(book, result):
            try:
                table = sheet_table(book, sheet)
            except NotATable as skip:
                if str(skip):
                    result.skipped_tests.append(str(skip))
                continue
            except SHEET_ERRORS as err:
                (book.deferred if defer_errors else result.errors).append(str(err))
                continue
            book.read.append(sheet.name)
            _add(result, table, provenance, rules, sheet)
        if finish is not None:
            finish(book, result)
    return result


def _add(
    result: ReadResult, table: Table, provenance: dict[str, Any], rules: Rules, sheet: Sheet
) -> None:
    table.provenance = dict(provenance)
    result.dropped.update(table.dropped)
    result.rows += len(table.antigens)
    if problems := table.check() or aliases.check_titres(table, rules):
        result.errors.extend(f"{sheet.where(0)}: {p}" for p in problems)
    result.tables.append(table)
