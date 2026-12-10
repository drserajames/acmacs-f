"""The comparison's passage key (af.report.compare.passage_key), on invented passages."""

import pytest

from af.chart.model import Antigen, Chart, Serum, Titres
from af.chart.titre import Titre
from af.report.compare.passage_key import GRAMMAR, passage_key
from af.report.compare.tables import compare

SPELLINGS = [
    ("MDCK1, SIAT1", "MDCK1/SIAT1"),  # separators
    ("MDCK#1, MDCK1", "MDCK1/MDCK1"),  # '#' dropped
    ("MDCK-SIAT1 2 +HCK1", "MDCK-SIAT1/MDCK-SIAT2/HCK1"),  # bare count repeats the name
    ("MDCK-MIX2/SIAT2, 1", "MDCK-MIX2/SIAT2/SIAT1"),
    ("MDCK-SIAT, SIAT1", "MDCK-SIAT?/SIAT1"),  # uncounted step
    ("X, MDCK-MIX2/SIAT2", "X?/MDCK-MIX2/SIAT2"),
    ("mdck1/siat2", "MDCK1/SIAT2"),  # case
    ("C1/S2", "MDCK1/SIAT2"),  # short forms
    ("E3 (2020-01-05)", "E3 (2020-01-05)"),
    ("OR", "OR"),  # no count needed
    ("MDCK1 +hck1", "MDCK1/HCK1"),
]


@pytest.mark.parametrize(("lab", "ae"), SPELLINGS)
def test_lab_spelling_becomes_aes(lab: str, ae: str) -> None:
    assert passage_key(lab) == ae


@pytest.mark.parametrize(("lab", "ae"), SPELLINGS)
def test_aes_own_output_is_a_fixed_point(lab: str, ae: str) -> None:
    assert passage_key(ae) == ae


def test_unparseable_text_is_kept_upper_case() -> None:
    assert passage_key("specimen id 42/b") == "SPECIMEN ID 42/B"
    assert passage_key("Specimen id 42/b") == passage_key("SPECIMEN ID 42/B")


def test_different_passages_stay_different() -> None:
    assert passage_key("MDCK1") != passage_key("MDCK2")
    assert passage_key("MDCK1/SIAT1") != passage_key("SIAT1/MDCK1")
    assert passage_key("E3") != passage_key("MDCK3")


def test_the_grammar_version_is_named() -> None:
    assert GRAMMAR


def _chart(passages: list[str]) -> Chart:
    antigens = [Antigen("A(H3N2)/EXAMPLETOWN/1/2020", p) for p in passages]
    sera = [Serum("A(H3N2)/EXAMPLETOWN/1/2020", "F1")]
    table = [[Titre.parse("40")] for _ in antigens]
    return Chart(info={}, antigens=antigens, sera=sera, titres=Titres(table))


def test_spelling_rows_pair_exactly_and_duplicates_stay_duplicates() -> None:
    ref = _chart(["MDCK1/SIAT1", "MDCK1/SIAT1", "E2"])
    new = _chart(["MDCK1, SIAT1", "MDCK#1, SIAT1", "E2"])
    a = compare(ref, new, lab="Example")["antigens"]
    assert (a["matched"], a["ref_only"], a["new_only"]) == (3, 0, 0)
    assert a["matched_by"] == {"exact": 3}
    assert a["fallback_passage_differs"] == 0


def test_a_real_passage_difference_still_separates_rows() -> None:
    a = compare(_chart(["MDCK1"]), _chart(["MDCK2"]), lab="Example")["antigens"]
    assert (a["matched"], a["ref_only"], a["new_only"]) == (0, 1, 1)


def test_letter_case_of_a_location_pairs_antigens_and_sera() -> None:
    def chart(name: str) -> Chart:
        table = [[Titre.parse("40")]]
        return Chart(
            info={},
            antigens=[Antigen(f"B/{name}/7/2024", "MDCK1")],
            sera=[Serum(f"B/{name}/7/2024", "F1/24")],
            titres=Titres(table),
        )

    res = compare(chart("Exampleton"), chart("EXAMPLETON"), lab="Example")
    assert res["antigens"]["matched_by"] == {"exact": 1}
    assert res["sera"]["matched_by"] == {"exact": 1}


def test_a_different_location_still_separates_rows_despite_case_folding() -> None:
    a = compare(_chart(["MDCK1"]), _chart(["MDCK1"]), lab="Example")["antigens"]
    assert a["matched"] == 1
    other = Chart(
        info={},
        antigens=[Antigen("A(H3N2)/EXAMPLEVILLE/1/2020", "MDCK1")],
        sera=[Serum("A(H3N2)/EXAMPLETOWN/1/2020", "F1")],
        titres=Titres([[Titre.parse("40")]]),
    )
    b = compare(_chart(["MDCK1"]), other, lab="Example")["antigens"]
    assert (b["matched"], b["ref_only"], b["new_only"]) == (0, 1, 1)


def test_the_uncounted_marker_is_kept_on_both_sides() -> None:
    assert passage_key("MDCK-MIX/MDCK1") == passage_key("MDCK-MIX?/MDCK1") == "MDCK-MIX?/MDCK1"
    assert passage_key("MDCK-SIAT, SIAT1") == "MDCK-SIAT?/SIAT1"
