"""The one spelling reduction used to pair points across tables (af.chart.identity).

These cover what the three former copies each cared about, so that moving them onto one function
cannot quietly lose a property: the CJK case the comparison harness's copy was written for, the
place-only reduction the reference pairing needs, and the ASCII punctuation the chain bridge drops.
Synthetic names throughout.
"""

from __future__ import annotations

from af.chart.identity import place_respelled, spelling_key


def test_punctuation_and_spacing_go_and_the_case_is_raised() -> None:
    assert (
        spelling_key("EXAMPLE-TOWN EXAMPLEONE")
        == spelling_key("example town exampleone")
        == "EXAMPLETOWNEXAMPLEONE"
    )
    assert (
        spelling_key("EXAMPLECOTE D'EXAMPLEAZUR")
        == spelling_key("EXAMPLECOTE DEXAMPLEAZUR")
        == "EXAMPLECOTEDEXAMPLEAZUR"
    )


def test_letters_of_every_script_are_kept() -> None:
    """The reason this replaced an ASCII-only `[^A-Z0-9]`: some places are known only by a name
    written in Chinese characters, and dropping them made one key of every such place."""
    one, two = "例示市", "例試市"  # invented names, not real places
    assert spelling_key(one) and spelling_key(two)
    assert spelling_key(one) != spelling_key(two)
    assert spelling_key(f"{one} EXAMPLETWO") == f"{one}EXAMPLETWO"


def test_digits_stay_and_a_leading_zero_is_not_a_separate_rule() -> None:
    assert spelling_key("A(H9N2)/EXAMPLETOWN/07/2026") == "AH9N2EXAMPLETOWN072026"


def test_the_place_alone_is_respelled() -> None:
    """An isolate number must not be merged into the place, so only field 2 is reduced."""
    assert place_respelled("A(H9N2)/EXAMPLE-TOWN/1/2026") == "A(H9N2)/EXAMPLETOWN/1/2026"
    assert (
        place_respelled("A(H9N2)/EXAMPLE EXAMPLETOWN/1/2026") == "A(H9N2)/EXAMPLEEXAMPLETOWN/1/2026"
    )


def test_a_respelled_place_keeps_every_other_field_byte_for_byte() -> None:
    assert (
        place_respelled("B/EXAMPLE-TOWN/0-17/2026-EXAMPLEEXTRA")
        == "B/EXAMPLETOWN/0-17/2026-EXAMPLEEXTRA"
    )


def test_two_isolates_of_one_place_stay_apart() -> None:
    a = place_respelled("A(H9N2)/EXAMPLE-TOWN/1/2026")
    b = place_respelled("A(H9N2)/EXAMPLE EXAMPLETOWN/2/2026")
    assert a != b


def test_a_name_with_no_place_field_is_returned_unchanged() -> None:
    """Guessing a place in a two-field name would key unrelated names together."""
    for name in ("", "EXAMPLE", "A/EXAMPLE", "   ", "/"):
        assert place_respelled(name) == name


def test_the_harness_copy_still_agrees_with_this_one() -> None:
    """af.report.compare.maps keeps its own copy on purpose (it is the harness that checks what af
    produced, so it must not import from it). This fails if the two ever diverge."""
    from af.report.compare import maps

    names = [
        "EXAMPLE-TOWN EXAMPLEONE",
        "EXAMPLECOTE D'EXAMPLEAZUR",
        "例示市 EXAMPLETWO",
        "A(H9N2)/EXAMPLETOWN/07/2026",
        "",
        "  spaced  out  ",
        "B/EXAMPLE EXAMPLETOWN/0-17/2026",
    ]
    assert [maps.spelling_key(n) for n in names] == [spelling_key(n) for n in names]
