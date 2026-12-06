"""The read loop the workbook readers share (af.tables.reader), on invented workbooks."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import openpyxl
import pytest

from af.tables import reader
from af.tables.cdc import ReadResult
from af.tables.model import Table
from af.tables.reader import Book, NotATable, file_date, is_dilution, read_workbooks
from af.tables.rules import Rules
from af.tables.sheet import Sheet, SheetError

from .broken import broken_workbooks

NO_RULES = cast(Rules, None)  # the loop hands rules on only to _add, replaced here


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("lab-20300102.xlsx", "2030-01-02"),
        ("20300102 lab.xlsx", "2030-01-02"),
        ("lab-20301302.xlsx", None),  # not a date
        ("lab-203001021.xlsx", None),  # nine digits: a number, not a date
        ("lab.xlsx", None),
    ],
)
def test_file_date(name, expected):
    assert file_date(Path(name)) == expected


@pytest.mark.parametrize(("n", "expected"), [(10, True), (640, True), (604, False), (5, False)])
def test_is_dilution(n, expected):
    assert is_dilution(n) is expected


def workbook(path: Path, *sheets: str) -> Path:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name in sheets:
        wb.create_sheet(name)["A1"] = name
    wb.save(path)
    return path


@pytest.fixture
def added(monkeypatch) -> list[tuple[str, str]]:
    """The (file, sheet) of each table the loop keeps, in order; the table checks are the
    readers' tests' business."""
    out: list[tuple[str, str]] = []

    def add(result, table, provenance, rules, sheet):
        out.append((Path(provenance["file"]).name, sheet.name))
        result.tables.append(table)

    monkeypatch.setattr(reader, "_add", add)
    return out


def by_name(book: Book, sheet: Sheet) -> Table:
    if sheet.name.startswith("skip"):
        raise NotATable(f"{sheet.where(0)}: not a test")
    if sheet.name.startswith("quiet"):
        raise NotATable("")
    if sheet.name.startswith("bad"):
        raise SheetError(f"{sheet.where(0)}: unreadable")
    return Table.__new__(Table)


def test_skips_and_errors_go_on_to_the_next_sheet_and_file(tmp_path, added):
    one = workbook(tmp_path / "one-20300102.xlsx", "skip", "quiet", "bad", "good")
    two = workbook(tmp_path / "two-20300103.xlsx", "good")
    (broken,) = broken_workbooks(one, "broken.xlsx")
    result = read_workbooks([one, broken, two], NO_RULES, reader="test", sheet_table=by_name)
    assert added == [("one-20300102.xlsx", "good"), ("two-20300103.xlsx", "good")]
    assert result.skipped_tests == [f"{one.name}[skip]!1: not a test"]
    assert result.errors == [
        f"{one.name}[bad]!1: unreadable",
        "broken.xlsx: not a readable workbook (BadZipFile)",
    ]


def test_finish_sees_the_files_sheets_read_and_deferred_errors(tmp_path, added):
    path = workbook(tmp_path / "one-20300102.xlsx", "bad", "good", "good2")
    seen = []

    def finish(book: Book, result: ReadResult) -> None:
        seen.append((book.date, book.read, book.deferred, book.errors_before, list(result.errors)))

    read_workbooks(
        [path],
        NO_RULES,
        reader="test",
        sheet_table=by_name,
        finish=finish,
        defer_errors=True,
    )
    assert seen == [("2030-01-02", ["good", "good2"], [f"{path.name}[bad]!1: unreadable"], 0, [])]


def test_select_chooses_the_sheets_to_try(tmp_path, added):
    path = workbook(tmp_path / "one.xlsx", "good", "bad")
    read_workbooks(
        [path],
        NO_RULES,
        reader="test",
        sheet_table=by_name,
        select=lambda book, result: [s for s in book.sheets if s.name == "good"],
    )
    assert added == [("one.xlsx", "good")]
