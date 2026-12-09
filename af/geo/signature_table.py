"""Colour a geo dot from a report's own signature table, instead of from af's clade scheme.

A shipped VCM report colours its geographic pages from a table of amino-acid (or nucleotide)
signatures carried in the report itself, not from a clade database: the table IS the definition.
Reproducing such a report's pages therefore needs the table evaluated as the report evaluated it,
which is what this module does. It is opt-in: nothing here runs unless a round's config names a
table (Q567, Q587).

Three rules of the shipped form, each of which changes a page if got wrong:

* the LAST matching row wins, not the first, so rows are kept in file order;
* a row may require the absence of a residue (``!163-``), which an unreadable position does not
  satisfy: neither presence nor absence can be claimed of what cannot be seen;
* a row with no conditions and ``sequenced`` set matches every sequence, as a catch-all.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from af.clades.coordinates import Alphabet
from af.clades.sequence import AlignedSequence, Evidence
from af.clades.substitution import parse_token

#: a fill of this colour means "draw the outline only"
TRANSPARENT = "transparent"


class SignatureTableError(ValueError):
    """A table that cannot be read. Never softened into a default: it would silently recolour."""

    def __init__(self, source: str, problems: list[str]) -> None:
        self.problems = list(problems)
        listed = "\n".join(f"  - {problem}" for problem in self.problems)
        super().__init__(f"invalid signature table {source}:\n{listed}")


@dataclass(frozen=True)
class Condition:
    """One locus a row requires, or (``absent``) requires not to be there."""

    alphabet: Alphabet
    position: int
    state: str
    absent: bool = False

    def holds(self, sequence: AlignedSequence) -> bool:
        evidence = sequence.evidence(self.alphabet, self.position, self.state)
        if evidence is Evidence.UNOBSERVABLE:
            return False
        return (evidence is Evidence.CONTRADICTS) if self.absent else (evidence is Evidence.MATCHES)

    def __str__(self) -> str:
        return f"{'!' if self.absent else ''}{self.position}{self.state}"


@dataclass(frozen=True)
class SignatureRow:
    """One row: what it requires, and how it draws a dot that matches."""

    conditions: tuple[Condition, ...]
    label: str
    fill: str | None  # None: outline only
    outline: str | None = None
    outline_width: float | None = None
    any_sequence: bool = False  # the catch-all row

    def matches(self, sequence: AlignedSequence) -> bool:
        if self.any_sequence and not self.conditions:
            return True
        return bool(self.conditions) and all(
            condition.holds(sequence) for condition in self.conditions
        )

    def __str__(self) -> str:
        return " ".join(str(condition) for condition in self.conditions) or "<any sequence>"


@dataclass(frozen=True)
class SignatureTable:
    """One subtype's rows, in the report's order, with the look of a dot that matches none."""

    subtype: str
    rows: tuple[SignatureRow, ...]
    default_fill: str | None = None
    default_outline: str | None = None
    default_outline_width: float | None = None

    def row_for(self, sequence: AlignedSequence) -> SignatureRow | None:
        """The last row this sequence matches, or None for the table's default look."""
        for row in reversed(self.rows):
            if row.matches(sequence):
                return row
        return None


def _colour(value: Any) -> str | None:
    """A colour cell: an empty one says "not set", and transparent says "outline only"."""
    text = str(value or "").strip()
    return None if text in ("", TRANSPARENT) else text


def _width(value: Any, problems: list[str], where: str) -> float | None:
    text = str(value or "").strip()
    if text == "":
        return None
    try:
        return float(text)
    except ValueError:
        problems.append(f"{where}: outline width {text!r} is not a number")
        return None


def _conditions(row: Mapping[str, Any], problems: list[str], where: str) -> tuple[Condition, ...]:
    conditions: list[Condition] = []
    alphabets: tuple[tuple[Alphabet, str], ...] = (("aa", "aa"), ("nuc", "nuc"))
    for alphabet, key in alphabets:
        for token in str(row.get(key) or "").split():
            absent = token.startswith("!")
            locus = parse_token(token.removeprefix("!"), nucleotide=(alphabet == "nuc"))
            if locus is None:
                problems.append(f"{where}: {token!r} is not a locus like '145R', '163-' or '!163-'")
                continue
            conditions.append(Condition(alphabet, locus.position, locus.state, absent))
    return tuple(conditions)


def read_table(subtype: str, table: Mapping[str, Any], source: str = "") -> SignatureTable:
    """Read one subtype's table as extracted from a report. Any unreadable row is an error."""
    where = f"{source or 'table'} {subtype}"
    problems: list[str] = []
    rows: list[SignatureRow] = []
    apply = table.get("apply")
    if not isinstance(apply, list) or not apply:
        raise SignatureTableError(where, ["no rows to apply"])
    for index, row in enumerate(apply, start=1):
        at = f"{where} row {index}"
        conditions = _conditions(row, problems, at)
        any_sequence = str(row.get("sequenced") or "").strip().lower() == "true"
        if not conditions and not any_sequence:
            problems.append(f"{at}: no conditions and not the catch-all row")
        rows.append(
            SignatureRow(
                conditions=conditions,
                label=str(row.get("label") or "").strip(),
                fill=_colour(row.get("fill")),
                outline=_colour(row.get("outline")),
                outline_width=_width(row.get("outline_width"), problems, at),
                any_sequence=any_sequence,
            )
        )
    if problems:
        raise SignatureTableError(where, problems)
    default = table.get("default") or {}
    return SignatureTable(
        subtype=subtype,
        rows=tuple(rows),
        default_fill=_colour(default.get("color")),
        default_outline=_colour(default.get("outline")),
        default_outline_width=_width(default.get("outline_width"), [], where),
    )


def read_tables(tables: Mapping[str, Any], source: str = "") -> dict[str, SignatureTable]:
    """Every subtype's table from one extracted report file."""
    return {subtype: read_table(subtype, table, source) for subtype, table in tables.items()}
