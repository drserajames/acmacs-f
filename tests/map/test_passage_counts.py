"""The count of points whose passage af could not read (00-v40, 8 December 2026)."""

from __future__ import annotations

from af.map.figure import PointIn, unparsed_passages


def _point(i: int, passage: str, cls: str | None, hide: str | None = None) -> PointIn:
    return PointIn(
        f"ag{i}",
        f"A(H9N9)/EXAMPLETOWN/{i}/2026",
        "antigen",
        (0.0, 0.0),
        passage=passage,
        passage_class=cls,
        hide=hide,
    )


def test_a_readable_passage_is_not_counted() -> None:
    counts = unparsed_passages([_point(1, "MDCK1", "cell"), _point(2, "E3", "egg")])
    assert counts == {"points": 2, "no_passage": 0, "unreadable": 0, "hidden": 0}


def test_the_two_causes_are_counted_apart() -> None:
    """Only one of them is a gap in af: a point with nothing recorded is not the same as a
    string af holds and did not classify."""
    counts = unparsed_passages(
        [_point(1, "MDCK1", "cell"), _point(2, "", None), _point(3, "2", None)]
    )
    assert counts == {"points": 3, "no_passage": 1, "unreadable": 1, "hidden": 0}


def test_whitespace_is_not_a_passage() -> None:
    assert unparsed_passages([_point(1, "   ", None)])["no_passage"] == 1


def test_a_hidden_point_is_counted_so_a_reader_knows_the_page_does_not_show_it() -> None:
    counts = unparsed_passages([_point(1, "2", None, hide="GV-5"), _point(2, "", None)])
    assert counts["unreadable"] == 1
    assert counts["no_passage"] == 1
    assert counts["hidden"] == 1  # only the first carries a hide rule
