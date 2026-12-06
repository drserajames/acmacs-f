"""Passage and name normalisation, on invented values."""

from __future__ import annotations

import pytest

from af.tables import names
from af.tables.passage import PassageParser
from af.tables.rules import Rules


@pytest.fixture
def parser(rules: Rules) -> PassageParser:
    return PassageParser(rules.passage_tokens, "CDC")


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        ("C1", "MDCK1"),
        ("S1C4/C2", "SIAT1MDCK4/MDCK2"),
        ("E3E9/E1", "E3/E9/E1"),
        ("CXC4/C2", "MDCK?/MDCK4/MDCK2"),
        ("Spf2E1E10", "SPF2E1/E10"),
        ("E3D6/E2", "E3D6/E2"),
        ("QMCX", "QMC?"),
        ("X3/S1", "X3/SIAT1"),
        ("hCK2/C1", "HCK2/MDCK1"),
        ("AX41hCK2/S1", "AX41HCK2/SIAT1"),
        ("NC2NC2", "NC2/NC2"),
        ("", ""),
    ],
)
def test_passage_canonical_like_ae(parser, raw, canonical):
    p = parser.parse(raw)
    assert (p.text, p.problems) == (canonical, [])


def test_unreadable_passage_is_reported_not_guessed(parser):
    p = parser.parse("C1 ZZZ")
    assert p.text == "C1 ZZZ" and p.problems


def test_egg_class(parser):
    assert parser.parse("E3/E1").is_egg and not parser.parse("S1").is_egg


@pytest.mark.parametrize(
    ("raw", "subtype", "name", "reassortant", "annotations"),
    [
        ("A/EXAMPLETOWN/01/2029", "A(H1N1)", "A(H1N1)/EXAMPLETOWN/1/2029", "", []),
        ("B/EXAMPLEB/5/2029 BX-99C", "B", "B/EXAMPLEB/5/2029", "NYMC-99C", []),
        ("A/EXAMPLETOWN/9/2029 IVR-999", "A(H3N2)", "A(H3N2)/EXAMPLETOWN/9/2029", "IVR-999", []),
        ("B/EXAMPLETOWN/2/2029 (V1)", "B", "B/EXAMPLETOWN/2/2029", "", ["V1"]),
        ("B/EXAMPLETOWN/77/2029 (29/228)", "B", "B/EXAMPLETOWN/77/2029", "", ["29/228"]),
        (
            "A/EXAMPLETOWN/9/2029 CNIC-9999 (29/214)",
            "A(H3N2)",
            "A(H3N2)/EXAMPLETOWN/9/2029",
            "CNIC-9999",
            ["29/214"],
        ),
    ],
)
def test_names(rules, raw, subtype, name, reassortant, annotations):
    n = names.parse(raw, subtype, rules.reassortants, "CDC")
    assert (n.name, n.reassortant, n.annotations, n.problems) == (
        name,
        reassortant,
        annotations,
        [],
    )


def test_wrong_type_is_kept_and_reported_t40(rules):
    n = names.parse("A/EXAMPLETOWN/1/2029", "B", rules.reassortants, "CDC")
    assert n.name.startswith("A/") and n.problems


def test_cyrillic_type_and_two_digit_year(rules):
    n = names.parse("А/EXAMPLETOWN/5/29", "A(H3N2)", rules.reassortants, "CDC", not_after=2030)
    assert n.name == "A(H3N2)/EXAMPLETOWN/5/2029"
    assert any("Cyrillic" in p for p in n.problems) and any(
        "two-digit year" in p for p in n.problems
    )


def test_two_digit_year_pivots_on_the_test_year_and_is_reported_without_one(rules):
    assert names.parse(
        "A/EXAMPLETOWN/5/95", "A(H3N2)", rules.reassortants, "CDC", not_after=2030
    ).name.endswith("/1995")
    unpivoted = names.parse("A/EXAMPLETOWN/5/29", "A(H3N2)", rules.reassortants, "CDC")
    assert any("four-digit year" in p for p in unpivoted.problems)


@pytest.mark.parametrize(
    ("raw", "name"),
    [
        # zeros inside an alphanumeric code are part of the code: GISAID names keep them
        ("A/EXAMPLETOWN/06EXAMPLE/2029", "A(H3N2)/EXAMPLETOWN/06EXAMPLE/2029"),
        ("A/EXAMPLETOWN/0123EXAMPLE9/2029", "A(H3N2)/EXAMPLETOWN/0123EXAMPLE9/2029"),
        # an all-digit part loses its padding wherever it sits
        ("A/EXAMPLETOWN/EXAMPLELAB-007/2029", "A(H3N2)/EXAMPLETOWN/EXAMPLELAB-7/2029"),
        ("A/EXAMPLETOWN/02-03/2029", "A(H3N2)/EXAMPLETOWN/2-3/2029"),
        ("A/EXAMPLETOWN/00-17/2029", "A(H3N2)/EXAMPLETOWN/0-17/2029"),
    ],
)
def test_isolate_padding_is_the_sequence_normalisers(rules, raw, name):
    """The table reader and the sequence store must spell one virus the same way."""
    assert names.parse(raw, "A(H3N2)", rules.reassortants, "CDC").name == name


@pytest.mark.parametrize(
    "raw",
    [
        "A/EXAMPLETOWN/06EXAMPLE/2029",
        "A/EXAMPLE-TOWN/EXAMPLELAB-007/2029",
        "A/EXAMPLE-TOWN/12/2029 (X1)",
        "A / EXAMPLETOWN / 0012 / 2029",
        "A/EXAMPLETOWN/EXAMPLELAB/12/2029",
    ],
)
def test_table_name_is_the_sequence_name_but_for_the_prefix(rules, raw):
    """One normaliser: location, isolate and year are what af.seq.names gives."""
    from af.seq.names import normalise

    table = names.parse(raw, "A(H3N2)", rules.reassortants, "CDC").name.split("/")[1:]
    assert table == normalise(raw).name.split("/")[1:]


def test_underscore_in_a_location_is_a_space(rules):
    """Labs write one place with an underscore on one table and a space on another."""
    a = names.parse("B/EXAMPLEA_EXAMPLEB/5/2029", "B", rules.reassortants, "CDC")
    b = names.parse("B/EXAMPLEA EXAMPLEB/5/2029", "B", rules.reassortants, "CDC")
    assert a.name == b.name == "B/EXAMPLEA EXAMPLEB/5/2029"


def test_two_digit_year_with_a_reassortant_after_it(rules):
    n = names.parse("B/EXAMPLEB/5/29 BX-99C", "B", rules.reassortants, "CDC", not_after=2030)
    assert (n.name, n.reassortant) == ("B/EXAMPLEB/5/2029", "NYMC-99C")


def test_a_name_of_another_shape_keeps_its_bracket(rules):
    """Reported and kept as written, bracket and all: nothing of it is dropped."""
    n = names.parse("SHEEP#1 (EXAMPLETOWN/1/29 X)", "B", rules.reassortants, "CDC")
    assert n.name == "SHEEP#1 (EXAMPLETOWN/1/29 X)"
    assert any("expected type/location/isolate/year" in p for p in n.problems)


def test_fields_between_type_and_year_are_counted(rules):
    n = names.parse("A/EXAMPLETOWN/EXAMPLELAB/12/2029 (X1)", "A(H3N2)", rules.reassortants, "CDC")
    assert n.name == "A(H3N2)/EXAMPLETOWN/EXAMPLELAB-12/2029"
    assert any("3 fields between type and year" in p for p in n.problems)
