"""Warnings are sorted so the report can be read: counted when known, listed when not."""

from __future__ import annotations

import pytest

from af.tables import warnings
from af.tables.model import Serum

from .test_cdc import read, row


@pytest.mark.parametrize(
    ("warning", "expected"),
    [
        ("x.xlsx[S]!C9: name 'C130301388': expected type/location/isolate/year", "expected"),
        ("x.xlsx[S]!C9: name 'B/\\1': expected type/location/isolate/year", "review"),
        (
            "x.xlsx[S]!C9: name 'A/EXAMPLETOWN 9/2030': expected type/location/isolate/year",
            "review",
        ),
        ("x.xlsx[S]!E9: '32' fixed as '320' by cell_fixes.tsv:9", "applied"),
        ("x.xlsx[S]!1: indexes above 4 are test antigens (reference_panels.tsv:2)", "applied"),
        ("x.xlsx[S]!C15: row not read (dropped_rows.tsv:2)", "applied"),
        ("x.xlsx[S]!N9: passage 'EX9_1': cannot read '_1'", "tolerated"),
        ("x.xlsx[S]!N9: something no reader has said before", "review"),
    ],
)
def test_classify(warning, expected):
    assert warnings.classify(warning)[0] == expected


def test_report_counts_the_known_and_lists_the_rest(tmp_path):
    (table,) = read(tmp_path, [row()]).tables
    table.warnings = [
        "a.xlsx[S]!C9: name 'C1': expected type/location/isolate/year",
        "a.xlsx[S]!C10: name 'C2': expected type/location/isolate/year",
        "a.xlsx[S]!C11: name 'B/\\1': expected type/location/isolate/year",
    ]
    lines = warnings.report([table])
    assert lines[0] == "warnings: applied 0, expected 2, tolerated 0, review 1"
    assert any("B/\\1" in line for line in lines)  # listed in full
    assert not any("'C1'" in line for line in lines)  # counted only


def _table(tmp_path, warnings_list):
    (table,) = read(tmp_path, [row()]).tables
    table.warnings = warnings_list
    return table


def test_a_rule_written_name_that_does_not_parse_is_an_error(tmp_path):
    table = _table(
        tmp_path,
        [
            "name 'A/EXAMPLE/1/2030' rewritten 'B/\\1' by name_rewrites.tsv:7",
            "name 'B/\\1': expected type/location/isolate/year",
        ],
    )
    (error,) = warnings.curated_errors([table])
    assert "name_rewrites.tsv:7 wrote a name that does not parse" in error


def test_a_rule_written_cell_that_reads_badly_is_an_error(tmp_path):
    table = _table(
        tmp_path,
        [
            "f.xlsx[S]!E9: 'C1' fixed as 'C1Q' by cell_fixes.tsv:2",
            "f.xlsx[S]!E9: passage 'C1Q': cannot read 'Q'",
            "f.xlsx[S]!E10: passage 'C9Q': cannot read 'Q'",  # the lab's own cell: a warning only
        ],
    )
    (error,) = warnings.curated_errors([table])
    assert "cell_fixes.tsv:2 wrote a cell that reads badly" in error and "E9" in error


def test_clean_rule_outputs_are_not_errors(tmp_path):
    table = _table(
        tmp_path,
        [
            "name 'A/EXAMPLE/1/30' renamed 'A/EXAMPLE/1/2030' by strain_aliases.tsv:3",
            "f.xlsx[S]!E9: '32' fixed as '320' by cell_fixes.tsv:2",
            "name 'C1': expected type/location/isolate/year",
        ],
    )
    assert warnings.curated_errors([table]) == []


def test_a_harvest_before_its_collection_is_listed_for_review(tmp_path):
    (table,) = read(tmp_path, [row()]).tables
    antigen = table.antigens[0]
    antigen.date, antigen.passage_date = "2030-01-19", "2028-04-07"
    (line,) = warnings.date_contradictions([table])
    assert "harvested 2028-04-07, collected 2030-01-19" in line
    assert any("harvest date before the collection date (1)" in x for x in warnings.report([table]))


def _sera_table(tmp_path, table_id, sera):
    """A table whose sera are given, for the identity checks. One titre row per antigen."""
    (table,) = read(tmp_path, [row()]).tables
    table.table_id = table_id
    table.sera = sera
    table.titres = [[["40"] for _ in sera] for _ in table.antigens]
    return table


def test_serum_passage_splits_separates_one_table_from_across_tables(tmp_path):
    """Q449: one serum id with two passages inside ONE table is a collision (reported with its
    columns); the same id spelt differently in DIFFERENT tables is not, and is reported apart."""
    one = _sera_table(
        tmp_path,
        "g-20210101",
        [
            Serum("TEST-SR-1", "TEST-SR-1", serum_id="LOT1", passage="MDCK1"),
            Serum("TEST-SR-1", "TEST-SR-1", serum_id="LOT1", passage="E3"),
        ],
    )
    two = _sera_table(
        tmp_path, "g-20210202", [Serum("TEST-SR-2", "TEST-SR-2", serum_id="LOT2", passage="MDCK1")]
    )
    three = _sera_table(
        tmp_path, "g-20210303", [Serum("TEST-SR-2", "TEST-SR-2", serum_id="LOT2", passage="SIAT1")]
    )
    lines = warnings.serum_passage_splits([one, two, three])
    assert len(lines) == 2
    in_one = next(line for line in lines if line.startswith("in one table"))
    across = next(line for line in lines if line.startswith("across"))
    assert "g-20210101" in in_one and "LOT1" in in_one and "column 1" in in_one
    assert "LOT2" in across and "'MDCK1' in 1 table" in across
    assert "LOT1" not in across  # not reported a second time as an across-tables case


def test_serum_passage_splits_is_quiet_when_each_id_has_one_passage(tmp_path):
    one = _sera_table(
        tmp_path, "g-20210101", [Serum("TEST-SR-1", "TEST-SR-1", serum_id="LOT1", passage="MDCK1")]
    )
    two = _sera_table(
        tmp_path, "g-20210202", [Serum("TEST-SR-1", "TEST-SR-1", serum_id="LOT1", passage="MDCK1")]
    )
    assert warnings.serum_passage_splits([one, two]) == []
