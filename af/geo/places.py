"""A round's own place for each virus, read from a file (``[geo] places``, Q655, 10 Dec 2026).

af places a geo dot by the location word of the virus's normalised name, through af's location
tables. A round that must draw where another system drew (a validation round reproducing a
shipped report: "V reports should use AD/ae data to plot the geo") names a file instead, which
gives each virus its location and that location's point. af reads only the file: how it was made
(which database, which link from a virus to that database's record) is the round's to declare.

The file is tab-separated with this header, one row per virus name:

    name	location	latitude	longitude

A name may appear once; a location has one point wherever it appears. A virus the file does not
name has no location (counted with the others not drawn for want of one, never placed by af's
own rule instead): the file is the whole rule, not a patch over af's.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path

from af.util.artefacts import sha256_path

HEADER = ("name", "location", "latitude", "longitude")


class PlacesError(ValueError):
    """The places file is missing, malformed or inconsistent."""


@dataclass(frozen=True)
class NamedPlaces:
    """Virus name -> location, and location -> (longitude, latitude), from one file."""

    path: Path
    sha256: str
    location: dict[str, str]
    point: dict[str, tuple[float, float]]  # (longitude, latitude), the shape af.geo takes
    asked: set[str] = field(default_factory=set, compare=False)

    @classmethod
    def read(cls, path: Path) -> NamedPlaces:
        if not path.is_file():
            raise PlacesError(f"places file not found: {path}")
        location: dict[str, str] = {}
        point: dict[str, tuple[float, float]] = {}
        with path.open(encoding="utf-8", newline="") as f:
            rows = csv.reader(f, delimiter="\t")
            header = tuple(next(rows, ()))
            if header != HEADER:
                raise PlacesError(f"{path}: header {list(header)}, expected {list(HEADER)}")
            for n, row in enumerate(rows, start=2):
                if len(row) != len(HEADER) or not all(row[:2]):
                    raise PlacesError(f"{path}:{n}: expected {len(HEADER)} non-empty fields")
                name, loc = row[0], row[1]
                where = _point(path, n, row[2], row[3])
                if name in location:
                    raise PlacesError(f"{path}:{n}: {name!r} given twice")
                if point.setdefault(loc, where) != where:
                    raise PlacesError(f"{path}:{n}: {loc!r} at two points")
                location[name] = loc
        if not location:
            raise PlacesError(f"{path}: no places")
        return cls(path, sha256_path(path), location, point)

    def location_of(self, name: str) -> str | None:
        """The virus's location, or None when the file does not name it."""
        self.asked.add(name)
        return self.location.get(name)

    def coordinates(self, location: str) -> tuple[float, float] | None:
        return self.point.get(location)

    def record(self, drawn: Collection[str] = ()) -> dict[str, object]:
        """For provenance: the file, its size, and how many of the names asked it placed."""
        asked = self.asked | set(drawn)
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "names": len(self.location),
            "locations": len(self.point),
            "names_asked": len(asked),
            "names_asked_not_in_file": len(asked - self.location.keys()),
        }


def _point(path: Path, n: int, latitude: str, longitude: str) -> tuple[float, float]:
    try:
        lat, lon = float(latitude), float(longitude)
    except ValueError:
        raise PlacesError(f"{path}:{n}: latitude/longitude {latitude!r}/{longitude!r}") from None
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
        raise PlacesError(f"{path}:{n}: latitude/longitude {lat}/{lon} out of range")
    return lon, lat
