"""A passage's harvest date (af.tables.passage.split_passage_date), the one reading."""

from __future__ import annotations

import pytest

from af.tables.passage import ISO_DATE, MDY_DATE, split_passage_date


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("MDCK1 (2020-01-31)", ("MDCK1", "2020-01-31")),
        ("E3/E2 (2024-12-02)", ("E3/E2", "2024-12-02")),
        ("SIAT2(2021-06-01)", ("SIAT2", "2021-06-01")),  # no space before the bracket
        ("SIAT2   (2021-06-01)", ("SIAT2", "2021-06-01")),  # several
        ("SIAT2 (2021-06-01) ", ("SIAT2", "2021-06-01")),  # trailing space (the bridge's case)
        ("(2021-06-01)", ("", "2021-06-01")),  # a date and no steps
    ],
)
def test_a_date_at_the_end_is_split_off(text: str, expected: tuple[str, str]) -> None:
    assert split_passage_date(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "MDCK1",
        "",
        "MDCK1 (2020-01-31) SIAT1",  # a date not at the end is not a harvest date
        "MDCK1 (31/01/2020)",  # not ISO: GISAID's spellings are read by af.seq.passage_match
        "MDCK1 (note)",
    ],
)
def test_text_that_does_not_end_in_a_date_is_unchanged(text: str) -> None:
    assert split_passage_date(text) == (text, None)


def test_only_the_last_of_two_dates_is_split_off() -> None:
    assert split_passage_date("E2 (2020-01-01) (2020-02-02)") == ("E2 (2020-01-01)", "2020-02-02")


# --- the opt-in second spelling (07, for the pairing de-dup) -------------------------------------
# af.chain.reference pairs against charts the older pipeline wrote, which carry a harvest date as
# M/D/Y. Only that caller asks for it; the default stays ISO-only so every other caller is
# unchanged. The month/day order is fixed in the pattern, never guessed from the values.

BOTH = (ISO_DATE, MDY_DATE)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("SIAT1 (01/31/2020)", ("SIAT1", "2020-01-31")),
        ("E3/E2 (12/16/2024)", ("E3/E2", "2024-12-16")),
        ("MDCK1 (10/05/2025)", ("MDCK1", "2025-10-05")),  # month-first, not 5 October
        ("SIAT1 (01/31/2020) ", ("SIAT1", "2020-01-31")),  # trailing space dropped
        ("SIAT1(01/31/2020)", ("SIAT1", "2020-01-31")),  # no space before the bracket
        ("SIAT1 (2020-01-31)", ("SIAT1", "2020-01-31")),  # ISO still read when both are asked for
    ],
)
def test_the_older_spelling_is_read_only_when_asked_for(
    text: str, expected: tuple[str, str]
) -> None:
    assert split_passage_date(text, BOTH) == expected
    assert split_passage_date(text) == (text, None) or text.endswith("(2020-01-31)")


def test_a_day_above_twelve_proves_the_order_is_month_first() -> None:
    """If the pattern ever became day-first this fails rather than silently re-reading five real
    dates: 31 cannot be a month."""
    assert split_passage_date("SIAT1 (01/31/2020)", BOTH)[1] == "2020-01-31"
    assert split_passage_date("SIAT1 (31/01/2020)", BOTH) == ("SIAT1 (31/01/2020)", None)


@pytest.mark.parametrize(
    "text",
    [
        "SIAT1 (13/40/2025)",  # no such month or day
        "SIAT1 (00/05/2025)",
        "SIAT1 (01/00/2025)",
        "SIAT1 (01/32/2025)",
        "SIAT1 (1/5/2025)",  # not zero-padded
        "SIAT1 (01/05/25)",  # two-digit year
        "SIAT1 (01/05/1899)",  # not a 19xx/20xx year
    ],
)
def test_an_impossible_or_half_written_date_leaves_the_text_alone(text: str) -> None:
    """It gives None rather than raising, exactly as the ISO path does for anything unmatched."""
    assert split_passage_date(text, BOTH) == (text, None)


def test_the_date_comes_back_iso_whichever_spelling_read_it() -> None:
    iso = split_passage_date("MDCK2/SIAT1 (2016-05-12)", BOTH)
    mdy = split_passage_date("MDCK2/SIAT1 (05/12/2016)", BOTH)
    assert iso == mdy == ("MDCK2/SIAT1", "2016-05-12")


def test_an_unknown_spelling_is_refused_rather_than_ignored() -> None:
    with pytest.raises(ValueError, match="expected some of"):
        split_passage_date("MDCK1 (2020-01-31)", ("d-m-y",))
    with pytest.raises(ValueError, match="expected some of"):
        split_passage_date("MDCK1 (2020-01-31)", ())
