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

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from af.clades.coordinates import Alphabet
from af.clades.sequence import AlignedSequence, Evidence
from af.clades.substitution import parse_token
from af.geo.colours import (
    BASIS_CATCH_ALL,
    BASIS_SIGNATURE,
    NOT_SEQUENCED,
    ColourCounts,
    DotStyle,
)
from af.map.style import ColourRow, ColourScheme
from af.serology.joins import PreparationKey, PreparationSequence, TiedSequence
from af.serology.query import Preparation
from af.util.artefacts import sha256_path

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


#: a preparation whose sequence is known but matches no row of the table
STATE_NO_SIGNATURE_ROW = "no signature row matches"
#: a preparation whose rows or tied candidates reach different rows of the table
STATE_UNRESOLVED = "rows or tied sequences reach different rows"


def signature_styles(
    sequences_of: Mapping[PreparationKey, PreparationSequence],
    aligned: Callable[[str, str], AlignedSequence | None],
    table: SignatureTable,
    catch_all_label: str | None = None,
) -> tuple[Callable[[Preparation | PreparationKey], DotStyle], ColourCounts]:
    """Each preparation's dot style from one signature table, and the counts kept on the way.

    Shaped like :func:`af.geo.colours.dot_styles` so a round can be drawn either way, but it
    resolves a preparation's candidates WITHOUT clade evidence: a table names no clade, so
    "which clade does the tree support" cannot decide anything here. Candidates that reach the
    same row agree; candidates that reach different rows leave the dot uncoloured and counted,
    rather than one being picked by a rule that belongs to the clade path.
    """
    counts = ColourCounts()
    cache: dict[PreparationKey, DotStyle] = {}

    def style(prep: Preparation | PreparationKey) -> DotStyle:
        key = prep if isinstance(prep, tuple) else prep.key()
        if key not in cache:
            cache[key], reason = _style(key)
            if cache[key].label:
                counts.coloured[cache[key].label] += 1
                counts.basis[cache[key].basis] += 1
            elif cache[key].basis == BASIS_CATCH_ALL:
                counts.basis[BASIS_CATCH_ALL] += 1
            elif reason:
                counts.uncoloured[reason] += 1
        return cache[key]

    def _style(key: PreparationKey) -> tuple[DotStyle, str]:
        linked = sequences_of.get(key)
        if linked is None:
            return NOT_SEQUENCED, "no sequence"
        candidates: tuple[PreparationSequence | TiedSequence, ...]
        if linked.tied:
            candidates = linked.tied
        elif linked.conflict:
            candidates = linked.alternatives
        else:
            candidates = (linked,)
        results = {_one(record) for record in candidates}
        if len(results) == 1:
            return results.pop()
        return DotStyle("", None, state=STATE_UNRESOLVED), STATE_UNRESOLVED

    def _one(record: PreparationSequence | TiedSequence) -> tuple[DotStyle, str]:
        if record.epi_isl is None or record.accession is None:
            return NOT_SEQUENCED, "no sequence"
        sequence = aligned(record.epi_isl, record.accession)
        if sequence is None:
            return NOT_SEQUENCED, "no aligned sequence"
        row = table.row_for(sequence)
        if row is None:
            return DotStyle("", None, state=STATE_NO_SIGNATURE_ROW), STATE_NO_SIGNATURE_ROW
        if _unlabelled_catch_all(row):
            if catch_all_label:  # the key's word for it (Q618), so its dots are keyed
                return DotStyle(catch_all_label, row.fill, BASIS_SIGNATURE), ""
            return DotStyle("", row.fill, BASIS_CATCH_ALL), ""
        return DotStyle(row.label, row.fill, BASIS_SIGNATURE), ""

    return style, counts


@dataclass(frozen=True)
class SignatureFile:
    """A round's signature tables as read from its own input file, with that file's hash.

    The hash goes into every figure's provenance: the table IS the colour definition here, so a
    figure that does not record which table painted it cannot be checked afterwards.
    """

    path: Path
    sha256: str
    tables: Mapping[str, SignatureTable]

    def table_for(self, row: str, key: str) -> SignatureTable:
        """The table a subtype row is coloured from. A missing key is an error (design rule 1)."""
        if key not in self.tables:
            raise SignatureTableError(
                f"{self.path} for {row}", [f"no table {key!r}; it has {sorted(self.tables)}"]
            )
        return self.tables[key]


def read_signature_file(path: Path) -> SignatureFile:
    """Read a round's signature tables: ``{"tables": {<key>: {"apply": [...], ...}}}``."""
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SignatureTableError(str(path), [str(error)]) from error
    tables = content.get("tables") if isinstance(content, dict) else None
    if not isinstance(tables, dict) or not tables:
        raise SignatureTableError(str(path), ["no 'tables' object"])
    return SignatureFile(
        path=path, sha256=sha256_path(path), tables=read_tables(tables, source=str(path))
    )


def _unlabelled_catch_all(row: SignatureRow) -> bool:
    return row.any_sequence and not row.conditions and not row.label


def _shadowed(rows: tuple[SignatureRow, ...], index: int) -> bool:
    """A row no sequence can reach because a LATER row with the same label matches whatever it
    matches (the last matching row wins): a fill that is never drawn has no key row."""
    row = rows[index]
    return any(
        later.label == row.label
        and ((later.any_sequence and not later.conditions)
             or (later.conditions and set(later.conditions) <= set(row.conditions)))
        for later in rows[index + 1 :]
    )  # fmt: skip


def legend_scheme(
    name: str, table: SignatureTable, catch_all_label: str | None = None
) -> ColourScheme:
    """The table as the key the geo pages draw (:func:`af.geo.figures.clade_key`): one row per
    row of the table, in the report's own order, labelled as the report labels it.

    The key shows the colours drawn (Sarah, 9 Dec 2026). A row with no fill (an outline-only
    catch-all) has no swatch and so no key row; its dots are still counted, under its label, by
    :func:`signature_styles`. An unlabelled catch-all with a fill is keyed only under
    ``catch_all_label``; without one its dots have no key row, and
    :func:`af.geo.figures.clade_key` refuses them unless the slot's look leaves them unkeyed
    (``catch_all_unkeyed``, Q618: as a shipped V key with no row for it). A row a later row
    with the same label always overrides (:func:`_shadowed`) never draws, so its fill is not in
    the key.
    """
    rows = []
    for index, row in enumerate(table.rows):
        label = row.label or (catch_all_label if _unlabelled_catch_all(row) else "") or ""
        if row.fill and label and not _shadowed(table.rows, index):
            rows.append(ColourRow(legend=label, colour=row.fill, labels=frozenset({label})))
    return ColourScheme(name=name, rows=tuple(rows))
