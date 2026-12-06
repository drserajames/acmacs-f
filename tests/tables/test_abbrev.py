"""Abbreviated serum names (af.tables.abbrev), shared by the Crick and VIDRL readers."""

from __future__ import annotations

from af.tables import abbrev
from af.tables.model import Antigen


def antigens(*names: str, reassortant: str = "") -> list[Antigen]:
    return [Antigen(name=n, raw_name=n, reassortant=reassortant) for n in names]


def test_a_prefix_under_any_reading_beats_letters_in_order_under_another():
    table = antigens("A/EXAMPLEVILLE/12/2030", "A/EXAMPLEVALE/12/2030")
    # "Exvl" names both by letters in order; "Examplevi" is a prefix of EXAMPLEVILLE alone
    assert len(abbrev.match_readings([("Exvl", "12")], "", table)) == 2
    found = abbrev.match_readings([("Exvl", "12"), ("Examplevi", "12")], "", table)
    assert list(found) == [("A/EXAMPLEVILLE/12/2030", "")]


def test_the_isolate_ignores_padding_hyphens_and_apostrophes():
    table = antigens("A/EXAMPLESVILLE/0012-EXAMPLE/2030")
    found = abbrev.match("Example's", "12EXAMPLE", "", table)
    assert list(found) == [("A/EXAMPLESVILLE/0012-EXAMPLE/2030", "")]


def test_the_plain_virus_wins_unless_a_reassortant_is_written():
    table = antigens("A/EXAMPLEVILLE/5/2030") + antigens(
        "A/EXAMPLEVILLE/5/2030", reassortant="EXAMPLE-1"
    )
    assert list(abbrev.match("Exa", "5", "", table)) == [("A/EXAMPLEVILLE/5/2030", "")]
    found = abbrev.match("Exa", "5", "", table, "EXAMPLE-1")
    assert list(found) == [("A/EXAMPLEVILLE/5/2030", "EXAMPLE-1")]


def test_a_matched_name_carries_its_antigen_and_annotations():
    (a,) = antigens("A/EXAMPLEVILLE/5/2030")
    a.annotations = ["EXAMPLETAG"]
    (named,) = abbrev.match("Exa", "5", "", [a]).values()
    assert named.antigen is a and named.annotations == ["EXAMPLETAG"]
    assert abbrev.Named("A/EXAMPLEVILLE/5/2030").annotations == []
