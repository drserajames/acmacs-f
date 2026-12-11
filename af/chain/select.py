"""Points a chain leaves out: named rules applied to every table as it enters the merge.

A round's map is often a selection of the lab's tables, not all of them (today's `0do` files
drop, e.g., every egg antigen and serum from an egg-free map). Here that selection is data in
the chain config, one rule per `[[select.remove]]` entry, each with its reason:

    [[select.remove]]
    what = "antigens"             # or "sera"
    passage = "egg"               # ANY passage step in eggs (af.map.vaccines.passage_class)
    reason = "egg-free map (Sarah, 29 Sep 2026)"

A rule has exactly one selector: `passage` (the class of the whole passage history, see below),
`name` (a substring of the virus name) or `designation` (a substring of the designation, which
adds the passage). `passage = "egg"` means ANY step was in eggs, so E3/E2SIAT1 is egg. ae's
`is_egg()` looks at the LAST step only and would call it cell; the two differ on egg-then-cell
passages (Sarah chose any-step, 29 Sep 2026).

`passage = "egg-last-step"` is ae's reading (af.chain.passage), for a validation round merge that
must keep the points the older pipeline kept (Sarah, 5 Dec 2026: "use AD's egg rule for feb
validation"). Only a round merge may name it (ROUND_ONLY_PASSAGES); a chain keeps any-step.

Why applied per table, before the merge: a removed point then never reaches the merged titres,
the column bases or the map, which is what the round's per-merge removal does. A rule that
matches nothing in any of the chain's tables is an error (a typo would otherwise remove
nothing, silently); the matches are counted per step.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from af.chain.passage import last_step_is_egg
from af.chain.sequence_select import SequenceRule
from af.chart.ace import read_chart
from af.chart.model import Antigen, Chart, Serum, Titres
from af.chart.sera import FERRET_ONLY, Marker, non_ferret
from af.chart.titre import MISSING_TITRE
from af.map.vaccines import passage_class

WHAT = ("antigens", "sera")


def _any_step(cls: str) -> Callable[[str], bool]:
    # the passage history alone: a reassortant grown in eggs is egg here, as in ae
    return lambda passage: passage_class(passage, "") == cls


# A rule's `passage` names one of these tests of a point's passage string.
PASSAGE_TESTS: dict[str, Callable[[str], bool]] = {
    "egg": _any_step("egg"),
    "cell": _any_step("cell"),
    "egg-last-step": last_step_is_egg,
}
PASSAGE_CLASSES = tuple(PASSAGE_TESTS)
# Classes for validation round merges only, never a chain (af.chain.config refuses them there)
ROUND_ONLY_PASSAGES = frozenset({"egg-last-step"})


class SelectError(ValueError):
    pass


@dataclass(frozen=True)
class RemoveRule:
    what: str  # "antigens" or "sera"
    reason: str
    passage: str | None = None  # a PASSAGE_TESTS key: "egg" (any step in eggs), "cell", ...
    name: str | None = None  # substring of the name
    designation: str | None = None  # substring of the designation

    def __post_init__(self) -> None:
        if self.what not in WHAT:
            raise SelectError(f"select.remove: what must be antigens or sera, not {self.what!r}")
        if not self.reason.strip():
            raise SelectError("select.remove: every rule needs a reason")
        chosen = [k for k in ("passage", "name", "designation") if getattr(self, k)]
        if len(chosen) != 1:
            raise SelectError(
                f"select.remove ({self.reason}): exactly one of passage, name, designation"
                f" (got {chosen or 'none'})"
            )
        if self.passage is not None and self.passage not in PASSAGE_CLASSES:
            raise SelectError(f"select.remove: passage must be one of {PASSAGE_CLASSES}")

    def matches(self, point: Antigen | Serum) -> bool:
        if self.passage is not None:
            return PASSAGE_TESTS[self.passage](point.passage)
        if self.name is not None:
            return self.name in point.name
        assert self.designation is not None
        return self.designation in point.designation()

    def to_json(self) -> dict[str, str]:
        return {k: v for k, v in vars(self).items() if v is not None}


@dataclass(frozen=True)
class DropCell:
    """One reading kept out of the MAP, the table keeping the lab's value: `[[select.drop_cell]]`
    {table, antigen, serum, reason, decided}. Antigen and serum are exact designations; the rule
    must match exactly one present reading in that one table, or the chain refuses to start
    (design rule 1). Sarah, 2 Oct 2026 (Q98): an implausible ">10240" set a serum's column basis
    ~2 units high; the lab is asked (LAB-QUESTIONS L11) and the rule goes when it answers."""

    table: str  # table id, e.g. <group>-20221208
    antigen: str
    serum: str
    reason: str
    decided: str

    def __post_init__(self) -> None:
        empty = [
            k
            for k in ("table", "antigen", "serum", "reason", "decided")
            if not getattr(self, k).strip()
        ]
        if empty:
            raise SelectError(f"select.drop_cell: empty {', '.join(empty)}")

    def to_json(self) -> dict[str, str]:
        return dict(vars(self))


def drop_cells(rules: list[DropCell], table_id: str, chart: Chart) -> tuple[Chart, list[dict]]:
    """`chart` (one table) with each rule for this table's reading made missing, and what each
    rule dropped (the reading as the lab wrote it)."""
    mine = [r for r in rules if r.table == table_id]
    if not mine:
        return chart, []
    table = [list(row) for row in chart.titres.table]
    report = []
    for rule in mine:
        i, j = _cell(rule, chart)
        report.append({**rule.to_json(), "titre": str(table[i][j])})
        table[i][j] = MISSING_TITRE
    layers = [{k: v for k, v in layer.items() if k != (i, j)} for layer in chart.titres.layers]
    return replace(chart, titres=Titres(table, layers)), report


def _cell(rule: DropCell, chart: Chart) -> tuple[int, int]:
    ags = [i for i, a in enumerate(chart.antigens) if a.designation() == rule.antigen]
    srs = [j for j, s in enumerate(chart.sera) if s.designation() == rule.serum]
    if len(ags) != 1 or len(srs) != 1:
        raise SelectError(
            f"select.drop_cell {rule.table}: antigen {rule.antigen!r} matches {len(ags)},"
            f" serum {rule.serum!r} matches {len(srs)}; each must match exactly one"
        )
    if chart.titres.table[ags[0]][srs[0]].is_missing:
        raise SelectError(f"select.drop_cell {rule.table}: that reading is already missing")
    return ags[0], srs[0]


def check_cells_match(rules: list[DropCell], tables: dict[str, Path]) -> None:
    """Every drop_cell rule names one of the chain's tables and one present reading in it,
    checked before any step runs."""
    for rule in rules:
        if rule.table not in tables:
            raise SelectError(
                f"select.drop_cell: table {rule.table} is not one of the chain's tables"
            )
        _cell(rule, read_chart(tables[rule.table]))


@dataclass(frozen=True)
class Selection:
    """The `[select]` table of a chain config."""

    remove: list[RemoveRule] = field(default_factory=list)
    drop_cell: list[DropCell] = field(default_factory=list)
    # Ferret sera only (af.chart.sera.FERRET_ONLY): "exclude" is the default for every map; a
    # map that needs other sera says "keep" and why.
    non_ferret_sera: str = "exclude"
    non_ferret_reason: str = ""
    # The markers file; default: <data repo>/rules/sera/non_ferret_markers.tsv next to chains/
    non_ferret_markers: Path | None = None
    # Points chosen by their sequence (af.chain.sequence_select), and the sequence versions they
    # are decided on: every sequence dataset, pinned (dataset -> version id).
    # `by_sequence` (Q610) is the spelling to use: each rule says sense = "keep" or "remove" for
    # the points its test matches. `remove_by_sequence` is the older spelling, kept working: it
    # takes no sense, because it HAS one - it removes the candidates the test does NOT match (the
    # vidrl B/Vic rule removes every candidate whose HA1 lacks the 162-164 deletion), which in the
    # newer vocabulary is sense = "keep". Read `sequence_rules`, never either field.
    by_sequence: list[SequenceRule] = field(default_factory=list)
    remove_by_sequence: list[SequenceRule] = field(default_factory=list)
    sequences: dict[str, str] = field(default_factory=dict)

    @property
    def sequence_rules(self) -> tuple[SequenceRule, ...]:
        """Both spellings as one list, every rule carrying the sense a human chose."""
        return (
            *(replace(r, sense=r.sense or "keep") for r in self.remove_by_sequence),
            *self.by_sequence,
        )

    def __post_init__(self) -> None:
        if self.by_sequence and self.remove_by_sequence:
            raise SelectError(
                "give select.by_sequence or the older select.remove_by_sequence, not both"
            )
        for rule in self.remove_by_sequence:
            if rule.sense:
                raise SelectError(
                    f"select.remove_by_sequence ({rule.reason}) takes no sense: it removes the"
                    " candidates the test does NOT match. Say select.by_sequence with sense ="
                    f' "{rule.sense}" instead.'
                )
        for rule in self.by_sequence:
            if not rule.sense:
                raise SelectError(
                    f'select.by_sequence ({rule.reason}) needs sense = "keep" (keep the points'
                    ' the test matches, remove the rest) or sense = "remove" (the other way)'
                )
        if self.sequence_rules and not self.sequences:
            raise SelectError("select.by_sequence needs [select.sequences] pinned")
        if self.sequences and not self.sequence_rules:
            raise SelectError("[select.sequences] pins sequences for no by_sequence rule")
        if self.non_ferret_sera not in ("exclude", "keep"):
            raise SelectError("select.non_ferret_sera must be exclude or keep")
        if self.non_ferret_sera == "keep" and not self.non_ferret_reason.strip():
            raise SelectError("select.non_ferret_sera = keep needs a non_ferret_reason")


@dataclass(frozen=True)
class SeraPolicy:
    """The ferret-only policy as one chain applies it."""

    mode: str = "exclude"  # or "keep" (with reason)
    reason: str = ""
    markers: tuple[Marker, ...] = ()  # empty: species only (a chain built in code, e.g. tests)
    markers_path: str | None = None
    markers_sha256: str | None = None

    def to_json(self) -> dict:
        out: dict[str, object] = {"mode": self.mode, "policy": FERRET_ONLY}
        if self.reason:
            out["reason"] = self.reason
        if self.markers_path:
            out["markers"] = {"path": self.markers_path, "sha256": self.markers_sha256}
        return out

    def key_json(self) -> dict:
        """As a step's key: `to_json` with the markers file by content only. Its path differs
        between data extracts and sites, and a path in the key remade every step that applied
        the policy (Q694). The records (`to_json`) still say where it was read."""
        out = self.to_json()
        if "markers" in out:
            out["markers"] = {"sha256": self.markers_sha256}
        return out


def apply_sera_policy(policy: SeraPolicy, chart: Chart) -> tuple[Chart, dict]:
    """`chart` without its non-ferret sera (unless the chain keeps them), and the report: what
    was removed and by which test, and how many sera are ferret only by default."""
    report = non_ferret(chart, list(policy.markers))
    out = {**report.to_json(), "removed": policy.mode == "exclude" and bool(report.non_ferret)}
    if policy.mode == "keep" or not report.non_ferret:
        return chart, out
    gone = {j for j, _, _ in report.non_ferret}
    return chart.select(
        range(chart.n_antigens), [j for j in range(chart.n_sera) if j not in gone]
    ), out


def removed_by(rules: list[RemoveRule], chart: Chart) -> list[dict]:
    """Per rule, the designations it removes from `chart` (empty lists included)."""
    out = []
    for rule in rules:
        points = chart.antigens if rule.what == "antigens" else chart.sera
        out.append(
            {**rule.to_json(), "points": [p.designation() for p in points if rule.matches(p)]}
        )
    return out


def apply(rules: list[RemoveRule], chart: Chart) -> tuple[Chart, list[dict]]:
    """`chart` without the points any rule removes, and what each rule removed.

    The removal itself is `Chart.select`, the one copy of how points are taken out of a chart
    (titres, layers, per-point map settings, plot styles). Chains apply rules to tables, before
    the merge; a chart with maps would come back with each map's stress unset (stale)."""
    report = removed_by(rules, chart)
    if not any(r["points"] for r in report):
        return chart, report
    keep_ag = [i for i, a in enumerate(chart.antigens) if not _removed(rules, "antigens", a)]
    keep_sr = [j for j, s in enumerate(chart.sera) if not _removed(rules, "sera", s)]
    return chart.select(keep_ag, keep_sr), report


def _removed(rules: list[RemoveRule], what: str, point: Antigen | Serum) -> bool:
    return any(r.what == what and r.matches(point) for r in rules)


def check_rules_match(
    rules: list[RemoveRule], tables: list[Path], seed_tables: list[Path] | None = None
) -> None:
    """Every rule must remove something from at least one of the tables a step merges (design
    rule 1). Checked before any step runs, so a typo fails in seconds, not after hours of maps.

    `seed_tables` are the tables a seed already holds, which no step merges: a rule matching only
    those can never fire, and the refusal says so rather than leaving it to look like a typo.
    The seed's own points are what was shipped and no rule removes them.
    """
    unmatched = _unmatched(rules, tables)
    if not unmatched:
        return
    in_seed = [r for r in _matched(unmatched, seed_tables or [])]
    detail = "; ".join(str(r.to_json()) for r in unmatched)
    if in_seed:
        raise SelectError(
            f"{len(in_seed)} select.remove rule(s) match only tables the seed already holds, so"
            " they can never remove anything: the chain steps the tables after the seed, and the"
            " seed's own points are the shipped map's. Remove the rule, or state it for the"
            f" tables that follow: {'; '.join(str(r.to_json()) for r in in_seed)}"
        )
    raise SelectError(f"select.remove rules match nothing in the chain's tables: {detail}")


def _unmatched(rules: list[RemoveRule], tables: list[Path]) -> list[RemoveRule]:
    left = list(rules)
    for path in tables:
        if not left:
            return []
        chart = read_chart(path)
        left = [rule for rule in left if not removed_by([rule], chart)[0]["points"]]
    return left


def _matched(rules: list[RemoveRule], tables: list[Path]) -> list[RemoveRule]:
    unmatched = _unmatched(rules, tables)
    return [r for r in rules if r not in unmatched]
