"""Abbreviated serum names resolved to a table's own antigens (Crick and VIDRL).

Labs write a serum's virus short (``B/Exa`` over ``60/08``, ``Sth Exa 272``). The serum is
the table's antigen whose isolate (and year, when written) is the abbreviation's and whose
location starts with its letters, or failing that has them in order ("Sth Exa" for SOUTH
EXAMPLELAND). Spaces, hyphens, dots, underscores and apostrophes are ignored, in the isolate
too. How an abbreviation splits into location and isolate is the lab's: Crick writes it over two
rows, VIDRL in one cell that may be read more than one way (``af.tables.vidrl._splits``), so
:func:`match_readings` takes every reading and prefers a prefix match over all of them.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from af.seq.names import strip_padding

from .model import Antigen


@dataclass(frozen=True)
class Named:
    """The name fields a serum takes from its antigen; ``antigen`` is the antigen matched, when
    the name came from one (VIDRL numbers a serum as its antigen and takes its annotations)."""

    name: str
    reassortant: str = ""
    antigen: Antigen | None = field(default=None, compare=False, repr=False)

    @classmethod
    def of(cls, antigen: Antigen) -> Named:
        return cls(antigen.name, antigen.reassortant, antigen)

    @property
    def annotations(self) -> list[str]:
        return list(self.antigen.annotations) if self.antigen is not None else []


def match(
    location: str, isolate: str, year: str, antigens: list[Antigen], reassortant: str = ""
) -> dict[tuple[str, str], Named]:
    """Distinct (name, reassortant) of the antigens the abbreviation can name. With no
    reassortant written, the plain virus wins when the table has it too."""
    return match_readings([(location, isolate)], year, antigens, reassortant)


def match_readings(
    readings: Iterable[tuple[str, str]],
    year: str,
    antigens: list[Antigen],
    reassortant: str = "",
) -> dict[tuple[str, str], Named]:
    """:func:`match` for an abbreviation with several (location, isolate) readings: a prefix
    match under any reading beats an in-order match under any other."""
    prefix: dict[tuple[str, str], Named] = {}
    ordered: dict[tuple[str, str], Named] = {}
    for location, isolate in readings:
        loc = squash(location)
        iso = _isolate(isolate)
        for a in antigens:
            parts = a.name.split("/")
            if len(parts) != 4 or _isolate(parts[2]) != iso or not _same_year(year, parts[3]):
                continue
            if reassortant and a.reassortant != reassortant:
                continue
            key = (a.name, a.reassortant)
            full = squash(parts[1])
            if full.startswith(loc):
                prefix[key] = Named.of(a)
            elif loc and full[:1] == loc[:1] and in_order(loc, full):
                ordered[key] = Named.of(a)
    found = prefix or ordered
    if reassortant:
        return found
    plain = {k: v for k, v in found.items() if not k[1]}
    return plain or found


def squash(text: str) -> str:
    return re.sub(r"[\s\-_.'’]", "", text.upper())


def in_order(letters: str, word: str) -> bool:
    it = iter(word)
    return all(ch in it for ch in letters)


def _isolate(text: str) -> str:
    """The isolate as both sides are compared: padding stripped from every all-digit part, the
    way the antigen's name was normalised (:func:`af.seq.names.strip_padding`), then squashed.
    Stripping only the front of the whole isolate left "12-0034" (a serum written as the lab
    pads it) apart from its antigen "12-34", and the table was refused."""
    t = squash(strip_padding(text.strip()))
    return t.lstrip("0") or t


def _same_year(written: str, full: str) -> bool:
    w = written.strip()
    if not w:
        return True
    if len(w) == 2:
        return full[-2:] == w
    return full == w
