"""A round's own geo dots, read from a file (``[geo] dots``, 10 Dec 2026).

A validation round reproducing a shipped report must draw the dots that report drew (Sarah: "V geo
should match shipped geo"): which dots there are, in which month, where, and in what colour, all
from the shipped system's own data. af then only draws. The file is made outside af (and declared
by the round); af reads nothing else for the dot set: not the serology store, not its locations,
not its colouring.

The file is JSON::

    {"subtypes": {"A(H3N2)": {"periods": [
        {"period": "2026-06", "locations": [
            {"name": "SOMEWHERE", "points": [
                {"count": 4, "color": "#94fc60", "clade": "K"},
                {"count": 2, "color": "#ffff80", "catch_all": true},
                {"count": 3, "uncoloured": "not_sequenced"}]}]}]}},
     "coordinates": {"SOMEWHERE": [longitude, latitude]}}

A coloured point names its key row (``clade``), or is a signature table's unlabelled catch-all
(``catch_all``); an uncoloured point names its class (:data:`af.geo.records.UNCOLOURED_CLASSES`).
Every location has coordinates. A month the file does not list has no dots; a month outside the
window drawn, or a subtype the round has no slot for, is an error (design rule 1).
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from af.geo.colours import BASIS_CATCH_ALL, BASIS_SIGNATURE, DotStyle
from af.geo.records import UNCOLOURED_CLASSES, GeoCounts, Month
from af.util.artefacts import sha256_path


class DotsError(ValueError):
    """The dots file is missing, malformed or inconsistent."""


@dataclass(frozen=True)
class GeoDots:
    """Every dot of a round's geo pages: (subtype, month, location, style) -> count."""

    path: Path
    sha256: str
    dots: Counter[tuple[str, Month, str, DotStyle]]
    point: dict[str, tuple[float, float]]  # location -> (longitude, latitude)

    @classmethod
    def read(cls, path: Path) -> GeoDots:
        if not path.is_file():
            raise DotsError(f"dots file not found: {path}")
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as err:
            raise DotsError(f"{path}: not JSON ({err})") from None
        if not isinstance(doc, dict) or set(doc) != {"subtypes", "coordinates"}:
            raise DotsError(f"{path}: expected exactly the keys 'subtypes' and 'coordinates'")
        point = {loc: _point(path, loc, xy) for loc, xy in doc["coordinates"].items()}
        dots: Counter[tuple[str, Month, str, DotStyle]] = Counter()
        for subtype, body in doc["subtypes"].items():
            for period in body["periods"]:
                month = _month(path, period["period"])
                for location in period["locations"]:
                    name = location["name"]
                    if name not in point:
                        raise DotsError(f"{path}: {subtype} {month}: {name!r} has no coordinates")
                    for p in location["points"]:
                        dots[subtype, month, name, _style(path, p)] += _count(path, p)
        if not dots:
            raise DotsError(f"{path}: no dots")
        return cls(path, sha256_path(path), dots, point)

    def counts(self, months: list[Month], subtypes: Collection[str]) -> GeoCounts:
        """The window's dots as af.geo.records counts them, for the same documents and pages."""
        if outside := sorted({str(m) for _, m, _, _ in self.dots} - {str(m) for m in months}):
            raise DotsError(f"{self.path}: months outside the window drawn: {outside}")
        if unknown := sorted({s for s, _, _, _ in self.dots} - set(subtypes)):
            raise DotsError(f"{self.path}: subtypes the round does not draw: {unknown}")
        return GeoCounts(dots=Counter(self.dots), months=list(months))

    def subtypes(self) -> set[str]:
        return {s for s, _, _, _ in self.dots}

    def coordinates(self, location: str) -> tuple[float, float] | None:
        return self.point.get(location)

    def record(self) -> dict[str, object]:
        """For provenance: the file, and what it holds."""
        per: Counter[str] = Counter()
        for (subtype, _, _, _), n in self.dots.items():
            per[subtype] += n
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "dots": dict(sorted(per.items())),
            "locations": len(self.point),
        }


def _style(path: Path, p: dict[str, Any]) -> DotStyle:
    kinds = [k for k in ("clade", "catch_all", "uncoloured") if k in p]
    if len(kinds) != 1:
        raise DotsError(f"{path}: a point is one of clade, catch_all or uncoloured: {p}")
    if "uncoloured" in p:
        if p["uncoloured"] not in UNCOLOURED_CLASSES:
            raise DotsError(f"{path}: uncoloured {p['uncoloured']!r}: one of {UNCOLOURED_CLASSES}")
        return DotStyle("", None, state=p["uncoloured"])
    colour = p.get("color")
    if not isinstance(colour, str) or not colour or colour == "transparent":
        raise DotsError(f"{path}: a coloured point needs its colour: {p}")
    if "catch_all" in p:
        if p["catch_all"] is not True:
            raise DotsError(f"{path}: catch_all is true or absent: {p}")
        return DotStyle("", colour, BASIS_CATCH_ALL)
    if not isinstance(p["clade"], str) or not p["clade"]:
        raise DotsError(f"{path}: a coloured point names its key row: {p}")
    return DotStyle(p["clade"], colour, BASIS_SIGNATURE)


def _count(path: Path, p: dict[str, Any]) -> int:
    n = p.get("count")
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise DotsError(f"{path}: count {n!r}: a positive whole number")
    return n


def _month(path: Path, text: str) -> Month:
    try:
        year, month = (int(x) for x in text.split("-"))
        return Month(year, month)
    except (ValueError, TypeError):
        raise DotsError(f"{path}: period {text!r}: YYYY-MM") from None


def _point(path: Path, location: str, xy: Any) -> tuple[float, float]:
    if not (isinstance(xy, list) and len(xy) == 2):
        raise DotsError(f"{path}: {location!r}: coordinates are [longitude, latitude]")
    lon, lat = float(xy[0]), float(xy[1])
    if not (math.isfinite(lon) and math.isfinite(lat) and -180 <= lon <= 180 and -90 <= lat <= 90):
        raise DotsError(f"{path}: {location!r}: {lon}, {lat} out of range")
    return lon, lat
