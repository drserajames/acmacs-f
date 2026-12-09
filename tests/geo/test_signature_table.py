"""Reading and applying a report's own signature colouring table. Sequences here are invented."""

from __future__ import annotations

import pytest

from af.clades.sequence import AlignedSequence, GapSupport
from af.geo.signature_table import (
    Condition,
    SignatureTableError,
    read_table,
    read_tables,
)

# position:          1234567
PLAIN = AlignedSequence(amino_acids="KDEARNT")
DELETED = AlignedSequence(amino_acids="KD-ARNT")
UNREADABLE = AlignedSequence(amino_acids="KDXARNT")


def table(*rows: dict[str, str], default: dict[str, str] | None = None) -> dict[str, object]:
    full = [
        {"aa": "", "sequenced": "", "fill": "", "outline": "", "outline_width": "", "label": ""}
        | row
        for row in rows
    ]
    return {"N": "amino-acid", "apply": full, "default": default or {}}


def test_a_row_matches_when_every_locus_matches() -> None:
    read = read_table("x", table({"aa": "1K 3E", "fill": "#111111", "label": "one"}))
    assert read.row_for(PLAIN) is not None
    assert read.row_for(PLAIN).label == "one"


def test_a_row_does_not_match_when_one_locus_differs() -> None:
    read = read_table("x", table({"aa": "1K 3Q", "fill": "#111111", "label": "one"}))
    assert read.row_for(PLAIN) is None


def test_the_last_matching_row_wins_not_the_first() -> None:
    read = read_table(
        "x",
        table(
            {"aa": "1K", "fill": "#111111", "label": "early"},
            {"aa": "3E", "fill": "#222222", "label": "late"},
        ),
    )
    assert read.row_for(PLAIN).label == "late"


def test_a_deletion_is_a_residue_a_row_can_require() -> None:
    read = read_table("x", table({"aa": "3-", "fill": "#111111", "label": "deleted"}))
    assert read.row_for(DELETED).label == "deleted"
    assert read.row_for(PLAIN) is None


def test_a_negated_locus_matches_only_a_readable_other_residue() -> None:
    read = read_table("x", table({"aa": "!3-", "fill": "#111111", "label": "not deleted"}))
    assert read.row_for(PLAIN).label == "not deleted"
    assert read.row_for(DELETED) is None
    # X is "cannot say": absence is not established, so the row must not match
    assert read.row_for(UNREADABLE) is None


def test_an_unreadable_position_does_not_satisfy_a_plain_locus_either() -> None:
    read = read_table("x", table({"aa": "3E", "fill": "#111111", "label": "E"}))
    assert read.row_for(UNREADABLE) is None


def test_the_catch_all_row_matches_any_sequence_and_can_be_overridden() -> None:
    read = read_table(
        "x",
        table(
            {
                "aa": "",
                "sequenced": "true",
                "outline": "black",
                "outline_width": "3",
                "label": "sequenced",
            },
            {"aa": "1K", "fill": "#222222", "label": "specific"},
        ),
    )
    assert read.row_for(PLAIN).label == "specific"
    assert read.row_for(AlignedSequence(amino_acids="QQQQQQQ")).label == "sequenced"


def test_a_transparent_fill_means_outline_only() -> None:
    read = read_table(
        "x", table({"aa": "1K", "fill": "transparent", "outline": "black", "label": "ring"})
    )
    row = read.row_for(PLAIN)
    assert row.fill is None
    assert row.outline == "black"
    assert row.outline_width is None


def test_the_default_look_is_read_for_a_sequence_matching_no_row() -> None:
    read = read_table(
        "x",
        table(
            {"aa": "9W", "fill": "#111111", "label": "none"},
            default={"color": "transparent", "outline": "#A0A0A0", "outline_width": "0.5"},
        ),
    )
    assert read.row_for(PLAIN) is None
    assert read.default_fill is None
    assert read.default_outline == "#A0A0A0"
    assert read.default_outline_width == 0.5


def test_a_nucleotide_locus_is_tested_against_the_nucleotides() -> None:
    read = read_table("x", table({"nuc": "2T", "fill": "#111111", "label": "nuc"}))
    # AAA TTT -> K F; the nucleotide at position 2 is A, not T
    coding = AlignedSequence.from_nucleotides("AAATTT")
    assert read.row_for(coding) is None
    assert read.row_for(AlignedSequence.from_nucleotides("ATATTT")).label == "nuc"


def test_a_nucleotide_locus_is_unreadable_when_there_are_no_nucleotides() -> None:
    read = read_table("x", table({"nuc": "2T", "fill": "#111111", "label": "nuc"}))
    assert read.row_for(PLAIN) is None


def test_gap_blind_sequences_do_not_match_a_deletion() -> None:
    read = read_table("x", table({"aa": "3-", "fill": "#111111", "label": "deleted"}))
    blind = AlignedSequence(amino_acids="KD-ARNT", gaps=GapSupport.GAP_BLIND)
    assert read.row_for(blind) is None


def test_an_unreadable_token_is_an_error_not_a_skipped_row() -> None:
    with pytest.raises(SignatureTableError) as raised:
        read_table("x", table({"aa": "one-four-five", "fill": "#111111", "label": "bad"}))
    assert "is not a locus" in str(raised.value)


def test_a_row_with_neither_conditions_nor_the_catch_all_is_an_error() -> None:
    with pytest.raises(SignatureTableError):
        read_table("x", table({"aa": "", "fill": "#111111", "label": "empty"}))


def test_a_table_with_no_rows_is_an_error() -> None:
    with pytest.raises(SignatureTableError):
        read_table("x", {"apply": []})


def test_an_unreadable_outline_width_is_an_error() -> None:
    with pytest.raises(SignatureTableError):
        read_table("x", table({"aa": "1K", "outline_width": "thick", "label": "bad"}))


def test_every_subtype_of_a_file_is_read() -> None:
    read = read_tables(
        {
            "a": table({"aa": "1K", "fill": "#111111", "label": "one"}),
            "b": table({"aa": "2D", "fill": "#222222", "label": "two"}),
        }
    )
    assert sorted(read) == ["a", "b"]
    assert read["b"].subtype == "b"


def test_a_condition_prints_as_the_report_writes_it() -> None:
    assert str(Condition("aa", 163, "-", absent=True)) == "!163-"
    assert str(Condition("aa", 145, "R")) == "145R"
