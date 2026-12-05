"""Joining the points of a chart af did not build (ae's, AD's) to af's preparations.

A map's colours and sequences come from af's serology store, keyed by preparation: (subtype,
name, reassortant, annotations, identity passage) (:func:`af.serology.joins.preparation_key`).
A chart af built from its own tables spells its points exactly so. A chart ae or AD built spells
them as ae did, and a point spelled differently finds no preparation, so it loses its sequence
and is drawn uncoloured (Sarah, Q417: "Fix af to handle names so sequences aren't lost").

The resolver tries, in order, and records which stage answered each point:

1. ``exact``: the point's key as written;
2. ``normalised``: the point's fields through af's own ae reader
   (:func:`af.tables.ace_import.antigen_fields`, the one normalisation of an ae antigen), so a
   point is spelled as the table row af read from the same ae table;
3. ``date``: the normalised key without the harvest date ae wrote after its passage, when af
   holds that preparation with no date. Two dates that differ never join;
4. ``lookup``: a row of the round's chart-names table (:class:`ChartNames`), named data keyed
   by the point as ae wrote it (design rule 9). A row is read only when no rule answers.

A point none of them answers has no af row (:data:`af.map.colouring.NO_AF_ROW`), which is not
the same as a preparation af holds and has no sequence for.

The table is checked against the store before any chart is joined. Each of these is fatal: a
row for a lab af does not know; a row whose af key is not an af preparation (stale); a row that
pairs the point with another passage of its strain while af holds the passage the point has
(the isolate, not the preparation); two rows for one point. So is a row that disagrees with a
rule's answer for a point it names.
"""

from __future__ import annotations

import csv
import hashlib
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from af.chart.model import Chart
from af.serology.joins import PreparationKey, preparation_key
from af.tables.ace_import import ANNOTATION_SEP, DATED_PASSAGE, antigen_fields, parse_passage
from af.tables.passage import PassageParser
from af.tables.rules import Rules

#: The stages, in the order they are tried (a point's ``stage``); "" for a point none answers.
EXACT, NORMALISED, DATE, LOOKUP = "exact", "normalised", "date", "lookup"
STAGES = (EXACT, NORMALISED, DATE, LOOKUP)

#: The table's columns: the point as ae wrote it (``ad_*``, annotations without ``DISTINCT``,
#: as :func:`preparation_key` drops it) and the af preparation it is (``af_*``).
CHART_COLUMNS = (
    "lab", "subtype", "ad_name", "ad_reassortant", "ad_annotations", "ad_passage_as_written",
)  # fmt: skip
AF_COLUMNS = ("af_name", "af_reassortant", "af_annotations", "af_key_passage")
REQUIRED = (*CHART_COLUMNS, *AF_COLUMNS, "kind", "tier")

# lab, then the preparation key's fields as the chart spells them
PointKey = tuple[str, str, str, str, tuple[str, ...], str]

_FIELDS = ("subtype", "name", "reassortant", "annotations", "passage")
_YEAR = re.compile(r"(\d{4})\d{4}")


class ChartJoinError(ValueError):
    """The chart-names table or a chart's join is wrong; nothing is drawn from it."""


def split_annotations(cell: str) -> tuple[str, ...]:
    """A table cell's annotations: whole, split on :data:`ANNOTATION_SEP` only ("ISOLATE 2" is
    one annotation, so a space never separates two)."""
    return tuple(a.strip() for a in cell.split(ANNOTATION_SEP.strip()) if a.strip())


@dataclass(frozen=True)
class NameRow:
    """One row of the chart-names table: a point as ae wrote it, and the af preparation it is."""

    line: int
    point: PointKey
    af: PreparationKey
    kind: str
    tier: str


@dataclass(frozen=True)
class ChartNames:
    """A round's chart-names table, read from the path and content hash its config names.

    Both are required, so the file read is the file reviewed: a table edited after review is
    refused, never read in its place (Sarah, Q417; 00, 5 Dec 2026)."""

    path: Path
    sha256: str
    rows: Mapping[PointKey, NameRow]

    @classmethod
    def read(cls, path: Path, sha256: str) -> ChartNames:
        if not path.is_file():
            raise ChartJoinError(f"chart names {path}: no such file")
        data = path.read_bytes()
        got = hashlib.sha256(data).hexdigest()
        if got != sha256:
            raise ChartJoinError(
                f"chart names {path}: sha256 {got}, the config names {sha256}; refusing a table "
                "other than the one named"
            )
        reader = csv.DictReader(data.decode().splitlines(), delimiter="\t")
        if missing := [c for c in REQUIRED if c not in (reader.fieldnames or ())]:
            raise ChartJoinError(f"chart names {path}: no column {', '.join(missing)}")
        rows: dict[PointKey, NameRow] = {}
        duplicates = []
        for line, r in enumerate(reader, start=2):
            point: PointKey = (
                r["lab"], r["subtype"], r["ad_name"], r["ad_reassortant"],
                split_annotations(r["ad_annotations"]), r["ad_passage_as_written"],
            )  # fmt: skip
            af: PreparationKey = (
                r["subtype"], r["af_name"], r["af_reassortant"],
                split_annotations(r["af_annotations"]), r["af_key_passage"],
            )  # fmt: skip
            if point in rows:
                duplicates.append(f"line {line} repeats line {rows[point].line}")
                continue
            rows[point] = NameRow(line, point, af, r["kind"], r["tier"])
        if duplicates:
            raise ChartJoinError(
                f"chart names {path}: {len(duplicates)} point(s) named twice: "
                + "; ".join(duplicates[:10])
            )
        if not rows:
            raise ChartJoinError(f"chart names {path}: no rows")  # design rule 1
        return cls(path, sha256, rows)

    def to_json(self) -> dict[str, Any]:
        return {"path": str(self.path), "sha256": self.sha256, "rows": len(self.rows)}


@dataclass(frozen=True)
class ChartNameRules:
    """What the resolver reads besides the store: the round's table and af's table rules (the
    parsers af's ae reader uses)."""

    names: ChartNames
    tables: Rules


@dataclass(frozen=True)
class ChartResolution:
    """One chart's antigens joined: per antigen the af preparation (``None``: no af row) and the
    stage that found it, with the counts the figure's provenance records."""

    keys: tuple[PreparationKey | None, ...]
    stages: tuple[str, ...]
    counts: dict[str, Any] = field(default_factory=dict)

    def key_or_point(self, chart: Chart, index: int) -> PreparationKey:
        """The preparation to colour by; an unresolved point keeps its own key, which no
        preparation has, so it is drawn as before and its reason says why."""
        return self.keys[index] or preparation_key(chart, "antigen", index)


def _strip_date(passage: str) -> tuple[str, str | None]:
    m = DATED_PASSAGE.fullmatch(passage)
    return (m[1], m[2]) if m else (passage, None)


def chart_lab(chart: Chart, lab_codes: Iterable[str]) -> str:
    """The lab code of a chart, from its own "l" (ae writes e.g. "Crick", a merge "CRICK+Crick"),
    matched to af's lab codes case-insensitively. A chart of no lab or of several is refused:
    the lab decides which naming rules apply."""
    codes = {c.upper(): c for c in lab_codes}
    written = {p.strip().upper() for p in str(chart.info.get("l", "")).split("+") if p.strip()}
    if len(written) != 1 or (code := codes.get(next(iter(written)))) is None:
        raise ChartJoinError(
            f"chart lab {chart.info.get('l', '')!r}: not one of af's lab codes "
            f"({', '.join(sorted(codes))})"
        )
    return code


def chart_year(chart: Chart) -> int | None:
    """The year of the chart's latest table (its "D", or its sources' "D"s): a two-digit year in
    a name is read as not later than this (design rule 7: never today's date)."""
    dates = [chart.info.get("D", "")] + [
        s.get("D", "") for s in chart.info.get("S", []) if isinstance(s, Mapping)
    ]
    years = [int(m[1]) for d in dates if (m := _YEAR.match(str(d)))]
    return max(years) if years else None


class ChartJoin:
    """The resolver, checked against the store's preparations once and then applied per chart."""

    def __init__(
        self, rules: ChartNameRules, lab_codes: Iterable[str], af_keys: Iterable[PreparationKey]
    ) -> None:
        self.names = rules.names
        self._tables = rules.tables
        self._lab_codes = frozenset(lab_codes)
        self._af = frozenset(af_keys)
        # (subtype, name, reassortant, annotations, passage without date) -> af keys
        self._undated: dict[tuple[Any, ...], list[PreparationKey]] = defaultdict(list)
        self._passages: dict[tuple[str, str], set[str]] = defaultdict(set)
        for k in self._af:
            self._undated[(*k[:4], _strip_date(k[4])[0])].append(k)
            self._passages[(k[0], k[1])].add(k[4])
        self._parsers: dict[str, PassageParser] = {}
        self.used: Counter[int] = Counter()  # table line -> points it answered, this run
        self._check()

    def _parser(self, lab: str) -> PassageParser:
        if lab not in self._parsers:
            self._parsers[lab] = PassageParser(self._tables.passage_tokens, lab)
        return self._parsers[lab]

    def _check(self) -> None:
        """Every row against the store, before any chart: all problems at once."""
        bad = []
        for row in self.names.rows.values():
            lab = row.point[0]
            if lab not in self._lab_codes:
                bad.append(f"line {row.line}: lab {lab!r} is not one of af's lab codes")
                continue
            if row.af not in self._af:
                bad.append(f"line {row.line}: its af key is not an af preparation (stale)")
                continue
            # 00 (5 Dec 2026): a row may name another passage of the strain only when af holds
            # none with the point's own; otherwise it pairs the isolate, not the preparation.
            passage, harvest = parse_passage(row.point[5], self._parser(lab), [])
            own = f"{passage} ({harvest})" if harvest else passage
            if row.af[4] != own and own in self._passages[(row.af[0], row.af[1])]:
                bad.append(
                    f"line {row.line}: names passage {row.af[4]!r} for a point af holds with its "
                    f"own passage {own!r}"
                )
        if bad:
            raise ChartJoinError(
                f"chart names {self.names.path}: {len(bad)} row(s) refused: " + "; ".join(bad[:20])
            )

    def resolve(self, chart: Chart) -> ChartResolution:
        lab = chart_lab(chart, self._lab_codes)
        year = chart_year(chart)
        counts: Counter[str] = Counter()
        keys: list[PreparationKey | None] = []
        stages: list[str] = []
        for i in range(chart.n_antigens):
            point = preparation_key(chart, "antigen", i)
            key, stage = self._resolve(point, lab, year, counts)
            keys.append(key)
            stages.append(stage)
            counts[stage or "no af row"] += 1
        by_stage = {s: counts.pop(s, 0) for s in (*STAGES, "no af row")}
        return ChartResolution(
            tuple(keys),
            tuple(stages),
            {
                "table": self.names.to_json(),
                "lab": lab,
                "year": year,
                "antigens": by_stage,  # units: chart antigens; sums to the chart's antigens
                "detail": dict(sorted(counts.items())),
            },
        )

    def _resolve(
        self, point: PreparationKey, lab: str, year: int | None, counts: Counter[str]
    ) -> tuple[PreparationKey | None, str]:
        if point in self._af:
            return point, EXACT
        answer, stage = self._by_rule(point, lab, year, counts)
        row = self.names.rows.get((lab, *point))
        if row is not None:
            self.used[row.line] += 1
            if answer is not None and answer != row.af:
                raise ChartJoinError(
                    f"chart names {self.names.path} line {row.line}: the row and the {stage} rule "
                    "name different af preparations for one point"
                )
            if answer is None:
                return row.af, LOOKUP
            counts["lookup row agrees with a rule"] += 1
        return answer, stage

    def _by_rule(
        self, point: PreparationKey, lab: str, year: int | None, counts: Counter[str]
    ) -> tuple[PreparationKey | None, str]:
        subtype, name, reassortant, annotations, passage = point
        try:
            fields = antigen_fields(
                name, reassortant, ANNOTATION_SEP.join(annotations), passage,
                subtype=subtype, lab=lab, rules=self._tables, passages=self._parser(lab),
                year=year, warnings=[],
            )  # fmt: skip
        except LookupError:
            counts["not normalisable (unmapped location)"] += 1
            return None, ""
        key: PreparationKey = (
            subtype, fields.name, fields.reassortant, fields.annotations, fields.identity_passage,
        )  # fmt: skip
        if key in self._af:
            for f, a, b in zip(_FIELDS, point, key, strict=True):
                if a != b:
                    counts[f"normalised: {f} changed"] += 1
            return key, NORMALISED
        if fields.passage_date is None:
            return None, ""
        # af keys equal but for the date: at most one of them has none (it is the whole key)
        found = self._undated.get((*key[:4], fields.passage), [])
        if (undated := [k for k in found if _strip_date(k[4])[1] is None]) != []:
            return undated[0], DATE
        if found:
            counts["date: refused, af dates differ"] += 1
        return None, ""

    def unused(self) -> list[int]:
        """Table lines no point has used in this run, in order."""
        return sorted(r.line for r in self.names.rows.values() if r.line not in self.used)


def chart_name_rules(af_data: Path, chart_names: Path, sha256: str) -> ChartNameRules:
    """The resolver's inputs: the named table, and af's table rules from the acmacs-f-data
    checkout (the same ``rules/tables`` af's ae reader parses with)."""
    return ChartNameRules(ChartNames.read(chart_names, sha256), Rules(af_data / "rules/tables"))
