"""Named per-source titre overrides: hand edits a round makes to one lab's own tables before they
are merged, kept as data with their reasons and counted (design rule 9; Q605).

The older pipeline blanked some titres of one serum in each source table before merging. That is
hand curation of real WHO CC data, so the decision (which serum, which threshold, why) lives in
the private data repo, as named rows in a TOML file, and this module is only the general
mechanism: read the rows, find the serum, apply the edit, count it. No lab, serum or threshold
is named here.

A row (`[[override]]` in the data repo's file)::

    name     = "<what it is counted and declared under>"
    tables   = "<the table group it applies to>"        # e.g. the last segment of [tables] dataset
    serum    = { name = "...", serum_id = "..." }       # identity, never a column index
    when     = { below = 320, non_regular = "missing" } # which titres (at least one condition)
    then     = "missing"
    reason   = "..."
    decided  = "who, when"
    optional = false

`when` has three conditions, each counted on its own so a reader sees what each did:

below        a REGULAR titre under N
above        a REGULAR titre over N
non_regular  the thresholded and dodgy titres (`<`, `>`, `~`), whatever their value: they carry no
             exact value to compare, so `below` never reaches them. The one accepted word is
             "missing" (the edit it asks for), so that a row says in words that it does this.

A missing titre is never changed and never counted. The serum is matched by name AND serum id, in
every source table of the round. A table may hold none of it (a serum belongs to the tables it
was titrated in), but a row that finds the serum in NO table is an error unless `optional`, and a
table that holds it twice is always an error: a designation is not unique, and picking one would
edit a serum the row did not name (design rule 1).

Applied to each listed source table, after the ferret-only policy and before the merge, so the
edit shows in the layer it belongs to and the merge arithmetic follows from it. The file is pinned
by its sha256 (as the sera markers file is) and recorded as an input of the published version; the
applicable rows key the merge step, so a changed threshold remakes it and a moved file does not.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from af.chart.model import Chart, Titres
from af.chart.titre import MISSING_TITRE, Titre, TitreType
from af.util.artefacts import sha256_path
from af.util.config import load_config

NON_REGULAR = (TitreType.LESS_THAN, TitreType.MORE_THAN, TitreType.DODGY)


class OverrideError(ValueError):
    pass


@dataclass(frozen=True)
class SerumIdentity:
    name: str
    serum_id: str


@dataclass(frozen=True)
class When:
    below: int | None = None
    above: int | None = None
    non_regular: str | None = None

    def __post_init__(self) -> None:
        if self.below is None and self.above is None and self.non_regular is None:
            raise OverrideError("override: `when` names no condition (below, above, non_regular)")
        for key in ("below", "above"):
            v = getattr(self, key)
            if v is not None and (isinstance(v, bool) or v < 1):
                raise OverrideError(f"override: when.{key} must be a whole number above 0")
        if self.non_regular not in (None, "missing"):
            raise OverrideError('override: when.non_regular must be "missing" when stated')

    def limb(self, titre: Titre) -> str | None:
        """Which condition of this row takes the titre, or None when none does."""
        if titre.type == TitreType.MISSING:
            return None
        if titre.type in NON_REGULAR:
            return "non_regular" if self.non_regular else None
        if self.below is not None and titre.value < self.below:
            return "below"
        if self.above is not None and titre.value > self.above:
            return "above"
        return None

    def to_json(self) -> dict[str, Any]:
        return {k: v for k, v in (("below", self.below), ("above", self.above),
                                  ("non_regular", self.non_regular)) if v is not None}  # fmt: skip


@dataclass(frozen=True)
class TitreOverride:
    """One `[[override]]` row."""

    name: str
    tables: str
    serum: SerumIdentity
    when: When
    reason: str
    decided: str
    then: str = "missing"
    optional: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.reason.strip() or not self.decided.strip():
            raise OverrideError("override: every row needs a name, a reason and decided")
        if self.then != "missing":
            raise OverrideError(f'override {self.name!r}: then must be "missing": {self.then!r}')
        if not self.serum.name.strip() or not self.serum.serum_id.strip():
            raise OverrideError(f"override {self.name!r}: serum needs both a name and a serum_id")

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tables": self.tables,
            "serum": {"name": self.serum.name, "serum_id": self.serum.serum_id},
            "when": self.when.to_json(),
            "then": self.then,
            "reason": self.reason,
            "decided": self.decided,
            "optional": self.optional,
        }


@dataclass(frozen=True)
class OverridesFile:
    """The data repo's file: only `[[override]]` rows."""

    override: list[TitreOverride]


@dataclass(frozen=True)
class TitreSettings:
    """`[titres]` of a round file: where the rows are."""

    overrides: Path | None = None


@dataclass(frozen=True)
class OverrideSet:
    """The rows that apply to one round, and the file they came from (pinned)."""

    path: Path
    sha256: str
    rows: tuple[TitreOverride, ...]  # applicable to this round's table group, in file order
    elsewhere: int  # rows of the file for other table groups (not this round's, not an error)

    def to_json(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "rows": [r.to_json() for r in self.rows],
            "rows_for_other_tables": self.elsewhere,
        }

    def step_parameters(self) -> list[dict[str, Any]]:
        """What keys the merge step: the rows, not the file's path or hash."""
        return [r.to_json() for r in self.rows]


def load(path: Path, group: str) -> OverrideSet:
    """Read the file and keep the rows for table group `group`. A file with no row for this round
    is an error: the round asked for overrides and would silently get none (design rule 1)."""
    path = Path(path)
    if not path.is_file():
        raise OverrideError(f"titre overrides file missing: {path}")
    rows = load_config(path, OverridesFile).override
    names = [r.name for r in rows]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise OverrideError(f"{path}: override names are not unique: {', '.join(dup)}")
    mine = tuple(r for r in rows if r.tables == group)
    if not mine:
        raise OverrideError(f"{path}: no override row is for table group {group!r}")
    return OverrideSet(path, sha256_path(path), mine, len(rows) - len(mine))


def apply(rows: tuple[TitreOverride, ...], chart: Chart) -> tuple[Chart, list[dict[str, Any]]]:
    """`chart` (one source table) with each row applied, and per row what it did there: sera
    matched, and titres changed by condition. A table holding the serum twice is an error."""
    reports = []
    for row in rows:
        hits = [
            j for j, s in enumerate(chart.sera)
            if s.name == row.serum.name and s.serum_id == row.serum.serum_id
        ]  # fmt: skip
        if len(hits) > 1:
            raise OverrideError(
                f"override {row.name!r}: {len(hits)} sera in one table match its identity;"
                " a serum must be named by something unique"
            )
        changed: dict[str, int] = {}
        if hits:
            chart, changed = _blank(chart, hits[0], row.when)
        reports.append(
            {
                "name": row.name,
                "sera_matched": len(hits),
                "titres_changed": sum(changed.values()),
                "by_condition": changed,
            }
        )
    return chart, reports


def _blank(chart: Chart, j: int, when: When) -> tuple[Chart, dict[str, int]]:
    """Missing the titres of serum `j` that `when` takes, in the table and in every layer."""
    counts: dict[str, int] = {}
    table = [list(row) for row in chart.titres.table]
    for row in table:
        limb = when.limb(row[j])
        if limb is not None:
            row[j] = MISSING_TITRE
            counts[limb] = counts.get(limb, 0) + 1
    layers = []
    for layer in chart.titres.layers:
        layers.append(
            {k: v for k, v in layer.items() if not (k[1] == j and when.limb(v) is not None)}
        )
    titres = Titres(table, layers)
    return replace(chart, titres=titres), counts


def total(per_table: list[list[dict[str, Any]]], rows: tuple[TitreOverride, ...]) -> list[dict]:
    """Per row, over every source table: the DISTINCT sera matched (identities, not table
    count), the tables holding it, and the titres changed by condition."""
    out = []
    for k, row in enumerate(rows):
        reports = [t[k] for t in per_table]
        by: dict[str, int] = {}
        for r in reports:
            for limb, n in r["by_condition"].items():
                by[limb] = by.get(limb, 0) + n
        held = sum(1 for r in reports if r["sera_matched"])
        out.append(
            {
                "name": row.name,
                "sera_matched": 1 if held else 0,  # one identity, however many tables hold it
                "tables_holding": held,
                "tables": len(reports),
                "titres_changed": sum(by.values()),
                "by_condition": by,
            }
        )
    return out


def check_matches(rows: tuple[TitreOverride, ...], totals: list[dict], where: str) -> None:
    """Design rule 1: a row that finds its serum in no table is an error unless optional."""
    empty = [
        r.name
        for r, t in zip(rows, totals, strict=True)
        if not t["sera_matched"] and not r.optional
    ]
    if empty:
        raise OverrideError(
            f"{where}: titre override row(s) match no serum in any source table: {', '.join(empty)}"
        )
