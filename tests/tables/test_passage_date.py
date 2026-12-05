"""A passage's harvest date (af.tables.passage.split_passage_date): the one reading every caller uses."""

from __future__ import annotations

import pytest

from af.tables.passage import split_passage_date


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
