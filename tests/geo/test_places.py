"""A round's places file (Q655), with every place and virus invented."""

from pathlib import Path

import pytest

from af.geo.places import NamedPlaces, PlacesError

HEADER = "name\tlocation\tlatitude\tlongitude\n"


def _file(tmp_path: Path, rows: str, header: str = HEADER) -> Path:
    path = tmp_path / "places.tsv"
    path.write_text(header + rows, encoding="utf-8")
    return path


def test_each_virus_is_where_the_file_puts_it(tmp_path: Path) -> None:
    rows = "virus-one\tHARBOURTON\t51.5\t-0.25\nvirus-two\tHARBOURTON\t51.5\t-0.25\n"
    places = NamedPlaces.read(_file(tmp_path, rows))
    assert places.location_of("virus-one") == "HARBOURTON"
    assert places.location_of("virus-three") is None  # not named: no location, no guess
    assert places.coordinates("HARBOURTON") == (-0.25, 51.5)  # (longitude, latitude)
    assert places.coordinates("ONEPORT") is None
    record = places.record()
    assert record["names"] == 2 and record["locations"] == 1
    assert record["names_asked"] == 2 and record["names_asked_not_in_file"] == 1
    assert len(str(record["sha256"])) == 64


@pytest.mark.parametrize(
    ("rows", "header", "message"),
    [
        ("", HEADER, "no places"),
        ("virus-x\tX\t1\t2\n", "name\tplace\tlat\tlon\n", "header"),
        ("virus-x\tX\t1\n", HEADER, "expected 4 non-empty fields"),
        ("virus-x\t\t1\t2\n", HEADER, "expected 4 non-empty fields"),
        ("virus-x\tX\tnorth\t2\n", HEADER, "latitude/longitude 'north'"),
        ("virus-x\tX\t91\t2\n", HEADER, "out of range"),
        ("virus-x\tX\t1\t2\nvirus-x\tX\t1\t2\n", HEADER, "given twice"),
        ("virus-x\tX\t1\t2\nvirus-y\tX\t1\t3\n", HEADER, "'X' at two points"),
    ],
)
def test_a_wrong_places_file_is_refused(
    tmp_path: Path, rows: str, header: str, message: str
) -> None:
    with pytest.raises(PlacesError, match=message):
        NamedPlaces.read(_file(tmp_path, rows, header))


def test_a_missing_places_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PlacesError, match="not found"):
        NamedPlaces.read(tmp_path / "absent.tsv")
