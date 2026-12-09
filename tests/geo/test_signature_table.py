"""Reading and applying a report's own signature colouring table. Sequences here are invented."""

from __future__ import annotations

import datetime
from collections import Counter
from typing import Any

import pytest

from af.clades.sequence import AlignedSequence, GapSupport
from af.geo.colours import BASIS_CATCH_ALL, BASIS_SIGNATURE, NOT_SEQUENCED
from af.geo.signature_table import (
    STATE_NO_SIGNATURE_ROW,
    STATE_UNRESOLVED,
    Condition,
    SignatureRow,
    SignatureTable,
    SignatureTableError,
    legend_scheme,
    read_table,
    read_tables,
    signature_styles,
)
from af.map.style import ColourScheme
from af.serology.joins import PreparationSequence, TiedSequence
from af.serology.query import Preparation

# position:          1234567
PLAIN = AlignedSequence(amino_acids="KDEARNT")
DELETED = AlignedSequence(amino_acids="KD-ARNT")
UNREADABLE = AlignedSequence(amino_acids="KDXARNT")


def matched(read: SignatureTable, sequence: AlignedSequence) -> SignatureRow:
    """The row a sequence matches, where a test means it to match one."""
    row = read.row_for(sequence)
    assert row is not None
    return row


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
    assert matched(read, PLAIN).label == "one"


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
    assert matched(read, PLAIN).label == "late"


def test_a_deletion_is_a_residue_a_row_can_require() -> None:
    read = read_table("x", table({"aa": "3-", "fill": "#111111", "label": "deleted"}))
    assert matched(read, DELETED).label == "deleted"
    assert read.row_for(PLAIN) is None


def test_a_negated_locus_matches_only_a_readable_other_residue() -> None:
    read = read_table("x", table({"aa": "!3-", "fill": "#111111", "label": "not deleted"}))
    assert matched(read, PLAIN).label == "not deleted"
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
    assert matched(read, PLAIN).label == "specific"
    assert matched(read, AlignedSequence(amino_acids="QQQQQQQ")).label == "sequenced"


def test_a_transparent_fill_means_outline_only() -> None:
    read = read_table(
        "x", table({"aa": "1K", "fill": "transparent", "outline": "black", "label": "ring"})
    )
    row = matched(read, PLAIN)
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
    assert matched(read, AlignedSequence.from_nucleotides("ATATTT")).label == "nuc"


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


# --- styling preparations from a table (sequences, names and ids here are invented) ---


def prep(name: str) -> Preparation:
    day = datetime.date(2021, 1, 9)
    return Preparation("A(H3N2)", "", name, "", (), "E3", day, "LABX", day)


def key(p: Preparation) -> tuple[str, str, str, tuple[str, ...], str]:
    return (p.subtype, p.name, p.reassortant, p.annotations, p.passage)


ONE_ROW = {
    "apply": [
        {"aa": "1K", "fill": "#111111", "label": "one"},
        {"aa": "2D", "fill": "#222222", "label": "two"},
    ]
}


def styles_for(
    links: dict[Any, PreparationSequence], sequences: dict[str, AlignedSequence]
) -> tuple[Any, Any]:
    read = read_table("x", ONE_ROW)
    return signature_styles(links, lambda epi, acc: sequences.get(epi), read)


def test_a_dot_takes_its_row_label_fill_and_basis() -> None:
    p = prep("A-1")
    links = {key(p): PreparationSequence("EPI_1", "ACC1", None, "exact", conflict=False)}
    style, counts = styles_for(links, {"EPI_1": AlignedSequence("KDEARNT")})
    dot = style(p)
    assert (dot.label, dot.colour, dot.basis) == ("two", "#222222", BASIS_SIGNATURE)
    assert counts.coloured == Counter({"two": 1})
    assert counts.basis == Counter({BASIS_SIGNATURE: 1})


def test_a_preparation_with_no_sequence_is_counted_not_coloured() -> None:
    p = prep("A-1")
    style, counts = styles_for({}, {})
    assert style(p).state == NOT_SEQUENCED.state
    assert counts.uncoloured == Counter({"no sequence": 1})


def test_a_preparation_whose_sequence_is_not_aligned_is_counted() -> None:
    p = prep("A-1")
    links = {key(p): PreparationSequence("EPI_1", "ACC1", None, "exact", conflict=False)}
    style, counts = styles_for(links, {})
    assert style(p).label == ""
    assert counts.uncoloured == Counter({"no aligned sequence": 1})


def test_a_sequence_matching_no_row_is_counted_under_its_own_state() -> None:
    p = prep("A-1")
    links = {key(p): PreparationSequence("EPI_1", "ACC1", None, "exact", conflict=False)}
    style, counts = styles_for(links, {"EPI_1": AlignedSequence("QQQQQQQ")})
    assert style(p).state == STATE_NO_SIGNATURE_ROW
    assert counts.uncoloured == Counter({STATE_NO_SIGNATURE_ROW: 1})


def test_tied_candidates_reaching_one_row_colour_the_dot() -> None:
    p = prep("A-1")
    tied = (TiedSequence("EPI_1", "ACC1", None), TiedSequence("EPI_2", "ACC2", None))
    links = {key(p): PreparationSequence(None, None, None, "", conflict=False, tied=tied)}
    style, counts = styles_for(
        links, {"EPI_1": AlignedSequence("KDEARNT"), "EPI_2": AlignedSequence("ADEARNT")}
    )
    assert style(p).label == "two"
    assert counts.coloured == Counter({"two": 1})


def test_tied_candidates_reaching_different_rows_leave_the_dot_uncoloured() -> None:
    p = prep("A-1")
    tied = (TiedSequence("EPI_1", "ACC1", None), TiedSequence("EPI_2", "ACC2", None))
    links = {key(p): PreparationSequence(None, None, None, "", conflict=False, tied=tied)}
    style, counts = styles_for(
        links, {"EPI_1": AlignedSequence("KQQQQQQ"), "EPI_2": AlignedSequence("QDQQQQQ")}
    )
    assert style(p).state == STATE_UNRESOLVED
    assert counts.uncoloured == Counter({STATE_UNRESOLVED: 1})


def test_a_preparation_is_counted_once_however_often_it_is_styled() -> None:
    p = prep("A-1")
    links = {key(p): PreparationSequence("EPI_1", "ACC1", None, "exact", conflict=False)}
    style, counts = styles_for(links, {"EPI_1": AlignedSequence("KDEARNT")})
    for _ in range(3):
        assert style(p).label == "two"
    assert counts.coloured == Counter({"two": 1})


def test_a_key_may_be_given_instead_of_a_preparation() -> None:
    p = prep("A-1")
    links = {key(p): PreparationSequence("EPI_1", "ACC1", None, "exact", conflict=False)}
    style, _ = styles_for(links, {"EPI_1": AlignedSequence("KDEARNT")})
    assert style(key(p)).label == "two"


def test_the_legend_is_the_scheme_the_geo_key_reads() -> None:
    """clade_key walks scheme.rows: a scheme of another shape draws no key at all (it raised
    AttributeError on the first real render), so the type is pinned here."""
    read = read_table("x", ONE_ROW)
    scheme = legend_scheme("shipped", read)
    assert [(row.legend, row.colour, sorted(row.labels)) for row in scheme.rows] == [
        ("one", "#111111", ["one"]),
        ("two", "#222222", ["two"]),
    ]
    # the key is drawn from scheme.rows: this is the class af.geo.figures.clade_key walks
    assert isinstance(scheme, ColourScheme)


def test_a_row_that_only_outlines_a_dot_has_no_key_row() -> None:
    read = read_table(
        "x",
        table(
            {"aa": "", "sequenced": "true", "outline": "black", "label": "sequenced"},
            {"aa": "1K", "fill": "#222222", "label": "specific"},
        ),
    )
    assert [row.legend for row in legend_scheme("shipped", read).rows] == ["specific"]


def test_the_unlabelled_catch_all_paints_its_fill_with_no_label_and_no_key_row() -> None:
    """Q609: the shipped legend has no row for an unlabelled catch-all; its dots keep its fill
    and are marked so the key can name them (af.geo.figures.clade_key's as_shipped)."""
    read = read_table(
        "x",
        table(
            {"aa": "", "sequenced": "true", "fill": "#ffff80", "label": ""},
            {"aa": "1Q", "fill": "#111111", "label": "one"},
        ),
    )
    assert [row.legend for row in legend_scheme("shipped", read).rows] == ["one"]
    p = prep("A-1")
    links = {key(p): PreparationSequence("EPI_1", "ACC1", None, "exact", conflict=False)}
    style, counts = signature_styles(links, lambda epi, acc: AlignedSequence("KDEARNT"), read)
    dot = style(p)
    assert (dot.label, dot.colour, dot.basis) == ("", "#ffff80", BASIS_CATCH_ALL)
    assert counts.basis == Counter({BASIS_CATCH_ALL: 1})
    assert counts.coloured == Counter() and counts.uncoloured == Counter()


def test_a_row_a_later_same_label_row_always_overrides_has_no_key_row() -> None:
    """The key shows the colours drawn (Sarah, 9 Dec 2026): when two rows share a label and the
    later one matches whatever the earlier does, only the later fill is ever drawn."""
    read = read_table(
        "x",
        table(
            {"aa": "1K", "fill": "#aaaaaa", "label": "same"},
            {"aa": "1K", "fill": "#bbbbbb", "label": "same"},
        ),
    )
    assert matched(read, PLAIN).fill == "#bbbbbb"
    assert [(r.legend, r.colour) for r in legend_scheme("shipped", read).rows] == [
        ("same", "#bbbbbb")
    ]
    # a later row with the same label that requires MORE does not shadow: both can draw
    both = read_table(
        "x",
        table(
            {"aa": "1K", "fill": "#aaaaaa", "label": "same"},
            {"aa": "1K 2D", "fill": "#bbbbbb", "label": "same"},
        ),
    )
    assert [r.colour for r in legend_scheme("shipped", both).rows] == ["#aaaaaa", "#bbbbbb"]
    # nor does a later row with ANOTHER label: it is that label's row, not this one's
    other = read_table(
        "x",
        table(
            {"aa": "1K 2D", "fill": "#aaaaaa", "label": "one"},
            {"aa": "1K", "fill": "#bbbbbb", "label": "two"},
        ),
    )
    assert [r.legend for r in legend_scheme("shipped", other).rows] == ["one", "two"]


def test_the_catch_all_is_keyed_under_its_given_label() -> None:
    """Q618: given the key's word for the unlabelled catch-all, its dots carry it and the key
    has its row in the catch-all's fill."""
    read = read_table(
        "x",
        table(
            {"aa": "", "sequenced": "true", "fill": "#ffff80", "label": ""},
            {"aa": "1Q", "fill": "#111111", "label": "one"},
        ),
    )
    assert [(r.legend, r.colour) for r in legend_scheme("shipped", read, "word").rows] == [
        ("word", "#ffff80"),
        ("one", "#111111"),
    ]
    p = prep("A-1")
    links = {key(p): PreparationSequence("EPI_1", "ACC1", None, "exact", conflict=False)}
    style, counts = signature_styles(
        links, lambda epi, acc: AlignedSequence("KDEARNT"), read, "word"
    )
    dot = style(p)
    assert (dot.label, dot.colour, dot.basis) == ("word", "#ffff80", BASIS_SIGNATURE)
    assert counts.coloured == Counter({"word": 1})
