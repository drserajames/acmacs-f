"""Reading what is not a nucleotide in a deposited sequence (Q434). Synthetic sequences only."""

from __future__ import annotations

import pytest

from af.seq import gisaid
from af.seq.gisaid import Cleaned, clean_nucleotides, join

from .test_gisaid import DEFLINE, row

BODY = "ACGTTGCAACGTTGCAACGTTGCA" + "GGCCAATT" * 4  # starts with a run of 24 plain bases


def test_a_plain_sequence_is_unchanged() -> None:
    assert clean_nucleotides(BODY) == Cleaned(BODY)


def test_ambiguity_codes_and_gaps_are_nucleotides() -> None:
    text = "RYKMSWBDHVN-" + BODY
    assert clean_nucleotides(text) == Cleaned(text)


@pytest.mark.parametrize(
    ("lead", "label", "kept"),
    [
        ("HAEXAMPLELAND", "HAEXAMPLEL", "AND"),  # cut through the last non-nucleotide letter
        ("FS", "F", "S"),  # S is a nucleotide code (G or C): kept
        ("A MOCK TOWN CH", "AMOCKTO", "WNCH"),  # spaces go first; W, N, C, H are codes
        ("place 12 ", "PLACE12", ""),  # digits are not nucleotides
        ("Ubiquity", "TBIQTI", "TY"),  # U is read as T before the label is looked for
    ],
)
def test_a_label_before_the_sequence_is_dropped(lead: str, label: str, kept: str) -> None:
    got = clean_nucleotides(lead + BODY)
    assert got.label == label
    assert got.nucleotides == kept + BODY


def test_nothing_past_the_lead_is_dropped() -> None:
    got = clean_nucleotides(BODY + "LABEL" + BODY)
    assert got.label == ""
    assert got.nucleotides == BODY + "NABNN" + BODY  # L, E inside read as N; A, B are codes
    assert got.stray_as_n == 3


def test_without_a_run_of_plain_bases_there_is_no_label() -> None:
    got = clean_nucleotides("LABELACGTNACGT")
    assert got.label == ""
    assert got.nucleotides == "NABNNACGTNACGT"


def test_x_is_an_unknown_base() -> None:
    got = clean_nucleotides(BODY + "XXX" + BODY)
    assert (got.nucleotides, got.x_as_n, got.stray_as_n) == (BODY + "NNN" + BODY, 3, 0)


def test_x_in_the_lead_is_not_a_label() -> None:
    got = clean_nucleotides("XX" + BODY)
    assert (got.label, got.nucleotides, got.x_as_n) == ("", "NN" + BODY, 2)


def test_join_flags_and_counts_each_rule() -> None:
    records, counts = join(
        [
            (DEFLINE, "ZONE" + BODY),
            (DEFLINE.replace("EPI_ISL_1", "EPI_ISL_2"), BODY + "X" + BODY),
            (DEFLINE.replace("EPI_ISL_1", "EPI_ISL_3"), BODY + "J" + BODY),
            (DEFLINE.replace("EPI_ISL_1", "EPI_ISL_4"), BODY),
        ],
        [
            row(),
            row(Isolate_Id="EPI_ISL_2"),
            row(Isolate_Id="EPI_ISL_3"),
            row(Isolate_Id="EPI_ISL_4"),
        ],
    )
    rules = {gisaid.LABEL_DROPPED, gisaid.X_READ_AS_N, gisaid.STRAY_READ_AS_N}
    flags = [set(r.problems) & rules for r in records]
    assert flags == [{gisaid.LABEL_DROPPED}, {gisaid.X_READ_AS_N}, {gisaid.STRAY_READ_AS_N}, set()]
    assert records[0].nucleotides == BODY  # the whole lead "ZONE" ends in a non-nucleotide
    reported = counts.to_json()
    assert [reported[k] for k in ("label_dropped", "x_read_as_n", "stray_read_as_n")] == [1, 1, 1]


def test_a_pull_with_nothing_to_clean_reports_as_before() -> None:
    _, counts = join([(DEFLINE, BODY)], [row()])
    assert not {"label_dropped", "x_read_as_n", "stray_read_as_n"} & set(counts.to_json())
