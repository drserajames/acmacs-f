"""A round's own geo dots file (af.geo.dots), with every place invented."""

import json
from pathlib import Path
from typing import Any

import pytest

from af.geo.colours import BASIS_CATCH_ALL, BASIS_SIGNATURE, DotStyle
from af.geo.dots import DotsError, GeoDots
from af.geo.records import NOT_SEQUENCED, Month

H3 = "A(H3N2)"


def _doc(points: list[dict[str, Any]], period: str = "2021-01", where: str = "HARBOURTON") -> dict:
    return {
        "subtypes": {H3: {"periods": [{"period": period, "locations": [
            {"name": where, "points": points}]}]}},
        "coordinates": {"HARBOURTON": [-0.25, 51.5]},
    }  # fmt: skip


def _file(tmp_path: Path, doc: Any) -> Path:
    path = tmp_path / "dots.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_the_file_gives_the_dots_their_place_and_look(tmp_path: Path) -> None:
    points = [
        {"count": 3, "color": "#123456", "clade": "row-a"},
        {"count": 2, "color": "#abcdef", "catch_all": True},
        {"count": 4, "uncoloured": NOT_SEQUENCED},
    ]
    dots = GeoDots.read(_file(tmp_path, _doc(points)))
    jan = Month(2021, 1)
    assert dots.dots == {
        (H3, jan, "HARBOURTON", DotStyle("row-a", "#123456", BASIS_SIGNATURE)): 3,
        (H3, jan, "HARBOURTON", DotStyle("", "#abcdef", BASIS_CATCH_ALL)): 2,
        (H3, jan, "HARBOURTON", DotStyle("", None, state=NOT_SEQUENCED)): 4,
    }
    assert dots.coordinates("HARBOURTON") == (-0.25, 51.5)  # (longitude, latitude)
    assert dots.coordinates("ONEPORT") is None
    counts = dots.counts([jan, Month(2021, 2)], [H3])
    assert counts.dots == dots.dots and counts.months == [jan, Month(2021, 2)]
    record = dots.record()
    assert record["dots"] == {H3: 9} and record["locations"] == 1
    assert len(str(record["sha256"])) == 64


def test_the_window_and_the_subtypes_are_the_rounds(tmp_path: Path) -> None:
    """Design rule 1: a dot outside the window drawn, or of a subtype not drawn, is an error,
    never dropped."""
    dots = GeoDots.read(_file(tmp_path, _doc([{"count": 1, "uncoloured": NOT_SEQUENCED}])))
    with pytest.raises(DotsError, match=r"months outside the window drawn: \['2021-01'\]"):
        dots.counts([Month(2021, 2)], [H3])
    with pytest.raises(DotsError, match=r"subtypes the round does not draw: \['A\(H3N2\)'\]"):
        dots.counts([Month(2021, 1)], ["B"])


@pytest.mark.parametrize(
    ("doc", "message"),
    [
        ({"subtypes": {}}, "exactly the keys"),
        ({"subtypes": {}, "coordinates": {}}, "no dots"),
        (_doc([{"count": 1, "uncoloured": NOT_SEQUENCED}], where="ONEPORT"), "has no coordinates"),
        (_doc([{"count": 1, "uncoloured": "lost"}]), "uncoloured 'lost'"),
        (_doc([{"count": 1, "color": "#123456"}]), "one of clade, catch_all or uncoloured"),
        (_doc([{"count": 1, "color": "#1", "clade": "a", "catch_all": True}]), "one of clade"),
        (_doc([{"count": 1, "color": "transparent", "clade": "a"}]), "needs its colour"),
        (_doc([{"count": 1, "color": "#123456", "clade": ""}]), "names its key row"),
        (_doc([{"count": 1, "color": "#123456", "catch_all": 1}]), "catch_all is true"),
        (_doc([{"count": 0, "uncoloured": NOT_SEQUENCED}]), "count 0"),
        (_doc([{"count": True, "uncoloured": NOT_SEQUENCED}]), "count True"),
        (_doc([{"count": 1, "uncoloured": NOT_SEQUENCED}], period="2021"), "period '2021'"),
        (
            {
                **_doc([{"count": 1, "uncoloured": NOT_SEQUENCED}]),
                "coordinates": {"HARBOURTON": [200, 1]},
            },
            "out of range",
        ),  # fmt: skip
        (
            {
                **_doc([{"count": 1, "uncoloured": NOT_SEQUENCED}]),
                "coordinates": {"HARBOURTON": [1]},
            },
            r"\[longitude, latitude\]",
        ),  # fmt: skip
    ],
)
def test_a_malformed_file_is_refused(tmp_path: Path, doc: Any, message: str) -> None:
    with pytest.raises(DotsError, match=message):
        GeoDots.read(_file(tmp_path, doc))


def test_a_missing_or_unparsable_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(DotsError, match="not found"):
        GeoDots.read(tmp_path / "absent.json")
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(DotsError, match="not JSON"):
        GeoDots.read(tmp_path / "bad.json")
