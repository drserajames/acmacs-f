"""The one substitution reader. Synthetic tokens only."""

from __future__ import annotations

import pytest

from af.clades.coordinates import Position
from af.clades.substitution import parse_token


@pytest.mark.parametrize("token", ["145R", "163-", "1A", "10000-"])
def test_a_position_and_a_residue_is_read(token: str) -> None:
    locus = parse_token(token)
    assert locus == Position("aa", int(token[:-1]), token[-1])


@pytest.mark.parametrize(
    "token",
    ["0A", "007A", "-5A", "145", "A145", "145AA", " 145R", "145R\n", "", "*", "145r", "nuc123A"],
)
def test_anything_else_is_not_a_substitution(token: str) -> None:
    assert parse_token(token) is None


def test_a_stop_residue_only_when_asked() -> None:
    assert parse_token("145*") is None
    assert parse_token("145*", stop=True) == Position("aa", 145, "*")


def test_a_nucleotide_prefix_only_when_asked() -> None:
    assert parse_token("nuc123A") is None
    assert parse_token("nuc123A", nucleotide=True) == Position("nuc", 123, "A")
    assert parse_token("123A", nucleotide=True) == Position("aa", 123, "A")


def test_lower_case_only_when_asked_and_then_upper_cased() -> None:
    assert parse_token("145r") is None
    assert parse_token("145r", ignore_case=True) == Position("aa", 145, "R")
    assert parse_token("NUC123a", nucleotide=True, ignore_case=True) == Position("nuc", 123, "A")


def test_a_prefix_with_a_space_is_two_tokens_not_one() -> None:
    assert parse_token("nuc 123A", nucleotide=True) is None
