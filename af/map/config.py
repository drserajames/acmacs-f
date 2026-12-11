"""The per-round map configuration: which maps, and every named choice made about them.

Why a schema rather than a dict: each field here is a decision someone took about a published
figure, so it is declared, validated and carries its reason. A key the file sets that no field
declares is an error (a typo would otherwise silently leave a setting at its default), and a
rule that matches nothing is an error unless marked optional — the failure modes the per-folder
scripts this replaces were full of.

Only a round's own choices belong in the round's file. Rules live in code, and facts shared
between rounds (the curated vaccine list, colour schemes) live in the shared data repo.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, TypeVar, cast

from af.chart.sera import NON_FERRET_POLICIES, REPORT
from af.clades.snapshot import CladeTablesSource
from af.map.drawn import CARRIED, DRAWN_FRAMES
from af.map.new_antigens import SUPPRESS_GREYS, NewAntigenTier, OutlineGreys
from af.map.pins import PinnedChart
from af.map.region import RegionConfig
from af.map.style import LEGEND_COUNTS, LegendCounts


def _movers(
    name: str,
    inline: tuple[str, ...],
    path: Path | None,
    region: RegionConfig | None = None,
) -> tuple[str, ...]:
    """Designations given inline or in a file beside the config; exactly one of the two, or a
    ``mover_region`` instead of both (selected at build time on the map, so no names here)."""
    if region is not None:
        if inline or path:
            raise ValueError(f"{name!r}: give mover_region or movers/movers_file, not both")
        return ()
    if inline and path:
        raise ValueError(f"{name!r}: give movers or movers_file, not both")
    if path is not None:
        lines = path.read_text().splitlines()
        return tuple(ln.strip() for ln in lines if ln.strip() and not ln.startswith("#"))
    if not inline:
        raise ValueError(f"{name!r}: no movers")
    return inline


def parse_substitutions(who: str, substitutions: Sequence[str]) -> tuple[tuple[int, str], ...]:
    """Substitutions as ``(position, amino acid)``, positions counted from 1
    (:data:`af.map.colouring.AA_NUMBERING`). A repeat, two amino acids at one position, or
    anything that is not ``<position><letter>`` is an error: a predicate that cannot be read
    must not quietly become a predicate that matches nothing. ``who`` names the rule."""
    parsed: dict[int, str] = {}
    for s in substitutions:
        m = SUBSTITUTION.fullmatch(s.strip())
        if m is None:
            raise ValueError(
                f'{who}: substitution {s!r}: expected a position and an amino acid, e.g. "159Y"'
            )
        pos, aa = int(m.group(1)), m.group(2)
        if pos < 1:
            raise ValueError(f"{who}: substitution {s!r}: position starts at 1")
        if pos in parsed and parsed[pos] != aa:
            raise ValueError(
                f"{who}: substitutions name {parsed[pos]} and {aa} at position {pos}; no point "
                "can have both"
            )
        if pos in parsed:
            raise ValueError(f"{who}: substitution {s!r} is listed twice")
        parsed[pos] = aa
    return tuple(sorted(parsed.items()))


@dataclass(frozen=True)
class WindowConfig:
    """A time window of a map. ``since`` absent means "every antigen"."""

    name: str
    since: dt.date | None = None


@dataclass(frozen=True)
class FrameConfig:
    """Frame size for a subtype, optionally narrowed to one assay.

    A size is raised for the whole subtype (or subtype+assay), never for one map and never by
    hiding a recent antigen (Sarah, 25 Sep 2026). Omit ``assay`` to cover every assay of the
    subtype, which is what "keep all h3 maps at same scale" means.
    """

    subtype: str
    size: float
    assay: str | None = None


@dataclass(frozen=True)
class LegendConfig:
    """A subtype's legend, where it differs from the report's default (af.map.render.Look):
    the shipped B/Vic maps drew larger legend text at a wider pitch. Sizes in points of the
    800-point page. Like a frame size, set for a subtype (optionally one assay), never one map."""

    subtype: str
    text_size: float
    row_pitch: float
    text_left: float
    padding: float
    assay: str | None = None

    def look(self) -> dict[str, float]:
        """The Look fields this sets."""
        return {
            "legend_text_size": self.text_size,
            "legend_row_pitch": self.row_pitch,
            "legend_text_left": self.text_left,
            "legend_padding": self.padding,
        }


@dataclass(frozen=True)
class MoveConfig:
    """Move named antigens to the median of a colour-scheme row's points, then relax."""

    name: str
    reason: str
    decided: dt.date
    movers: tuple[str, ...]
    target_legend: str
    max_stress_rise: float
    max_from_target: float
    min_target_points: int = 5
    movers_file: Path | None = None
    region: RegionConfig | None = None  # selects the movers on the map instead
    # a refusal is a build error (design rule 3) unless the rule says it may be carried past
    optional: bool = False

    def load_movers(self) -> tuple[str, ...]:
        """The movers, inline or from a file beside the config: a long list is unreadable inline."""
        return _movers(self.name, self.movers, self.movers_file, self.region)


#: ``MoveToConfig.target`` naming the antigen's own position on the reference round's drawn map.
TARGET_SHIPPED = "shipped"

#: One substitution of a sequence hide: a position (from 1) and an amino acid, e.g. "159Y".
SUBSTITUTION = re.compile(r"(\d+)([A-Z])")

#: What a sequence hide does with a point the sequence join found no sequence for. Per map, by
#: config: "keep" draws it, "error" refuses the build, "designations" falls back to the rule's own
#: list for those points only (:class:`HideConfig`).
NO_SEQUENCE_CHOICES = ("keep", "error", "designations")


@dataclass(frozen=True)
class MoveToConfig:
    """Move named points to GIVEN positions, then optionally relax (Sarah, Q354, 24 Nov 2026:
    "need to implement ability to move to a given position").

    Movers may be antigens or SERA (Sarah, Q477, 6 Dec 2026: "af should be able to move sera,
    implement if not currently possible"). A stranded serum cannot be settled by moving antigens:
    where a serum and its own antigens sit apart together, moving the antigens alone is undone by
    the relax, which the sera hold. Sera are named as antigens are, with the serum id added where
    several sera share a designation (af.map.build.point_designations).

    Why a sibling of :class:`MoveConfig` rather than an option on it: a legend-row median is the
    only target ``moves`` can express, and it is often not the position that was decided. And the
    relax that ``moves`` always runs can walk the movers straight back. On one map, five antigens
    placed at their shipped positions cost +0.6% stress, while the legend-median move of the same
    five did nothing at all.

    ``target`` is one of two forms:

    * ``"shipped"``: each mover's own position on the DRAWN map of ``reference_round`` (a
      round directory, given explicitly). That map is its ``<folder>/styled.ace``, read y down
      as ae draws it. The position is carried into this map by a rigid fit to that map over the
      points both draw, the movers left out. This is often NOT the round the build orients to:
      a rebuilt round orients to the round before it but restores positions from the map it
      shipped (00-v21, Q354 Q1'). So it is never inferred from ``previous_round``.
    * ``(x, y)``: one position for every mover, in this map's drawn frame (y up, after
      orientation and rotations). ``reference`` must name the round the build orients to, and
      ``frame_rotations`` the rotations in force when the numbers were read. Coordinates read in
      one frame mean nothing in another, so the build refuses if either has changed since.

    ``relax`` has no default because the cost differs completely with and without it, so the
    record has to say which was used.
    """

    name: str
    reason: str
    decided: dt.date
    movers: tuple[str, ...]
    target: str | tuple[float, float]
    reference: str | None  # [x, y]: the previous round's name
    max_stress_rise: float
    max_from_target: float
    relax: bool
    movers_file: Path | None = None
    frame_rotations: tuple[str, ...] | None = None
    reference_round: Path | None = None  # "shipped": the round whose drawn map holds the targets
    region: RegionConfig | None = None  # selects the movers on the map instead

    def __post_init__(self) -> None:
        if isinstance(self.target, str):
            if self.region is not None:
                raise ValueError(
                    f"move_to {self.name!r}: a shipped target takes its movers by name; a region "
                    "moves to an [x, y] target in this map's own frame"
                )
            if self.target != TARGET_SHIPPED:
                raise ValueError(
                    f"move_to {self.name!r}: target {self.target!r}: expected "
                    f'"{TARGET_SHIPPED}" or [x, y]'
                )
            if self.frame_rotations is not None:
                raise ValueError(
                    f"move_to {self.name!r}: frame_rotations is for an [x, y] target only; a "
                    "shipped target follows the reference round's own drawing"
                )
            if self.reference_round is None or self.reference is not None:
                raise ValueError(
                    f"move_to {self.name!r}: a shipped target needs reference_round (the round "
                    "directory whose drawn map holds the positions) and no reference"
                )
        else:
            if len(self.target) != 2 or not all(math.isfinite(v) for v in self.target):
                raise ValueError(f"move_to {self.name!r}: target must be two finite numbers")
            if self.frame_rotations is None:
                raise ValueError(
                    f"move_to {self.name!r}: an [x, y] target needs frame_rotations, the map's "
                    "rotations (by name; [] for none) when the coordinates were read"
                )
            if self.reference is None or self.reference_round is not None:
                raise ValueError(
                    f"move_to {self.name!r}: an [x, y] target needs reference (the round this "
                    "map orients to, whose frame the numbers were read in) and no reference_round"
                )

    def load_movers(self) -> tuple[str, ...]:
        return _movers(self.name, self.movers, self.movers_file, self.region)


@dataclass(frozen=True)
class Preparation:
    """One preparation of a virus: its designation (passage date stripped) and its passage as the
    chart writes it, date included ("SIAT4 (2019-09-01)").

    Refines design rule 2 ("never select by index; use designations"): a designation is NOT a
    unique key for a preparation. Preparations of one virus can share it and differ only by the
    passage's date (Sarah, Q399, 30 Nov 2026: "af should be able to hide a particular virus, not
    just by name ... only one or two should be hidden"). This names one, without an index."""

    designation: str
    passage: str


@dataclass(frozen=True)
class HideConfig:
    """Hide points, by sequence or by name. A list must match exactly, so it cannot rot unnoticed.

    ``substitutions`` hide by SEQUENCE (Sarah, Q488, 7 December 2026: "af should hide by
    sequence"): each is a position and an amino acid in :data:`af.map.colouring.AA_NUMBERING`,
    e.g. ``"159Y"``, and a point is hidden when it has ALL of them, so one rule describes one
    group (``["135T", "145S"]`` is 135T *and* 145S). Several rules hide the union.

    ``designations`` hide every preparation sharing a designation (a hide by name);
    ``preparations`` hide exactly the named preparations (:class:`Preparation`), each of which
    must match exactly one antigen. A rule may give both kinds.

    ``no_sequence`` says what happens to a point the sequence join found none for, which is the
    whole difficulty of hiding by sequence: af resolves a sequence for a fraction of some charts,
    so a predicate alone draws viruses a transcribed list hides. **A rule that carries
    substitutions must say which**, and there is no default (design rule 4): the choice decides
    which viruses a page shows, so it is written in the round's config where a person can read
    it, not inherited from whatever the code happened to prefer.

    ``"keep"``
        draw them. The predicate is the only rule; what af cannot see, it does not hide.
    ``"error"``
        refuse to build when the predicate's rule has any unsequenced point, so the gap is loud
        rather than silent.
    ``"designations"``
        fall back to this rule's own ``designations``/``preparations`` for those points only. The
        list stays the authority where af has no sequence, and the build reports how the two
        agreed where it has one (the residue): a list entry on a sequenced point is counted as
        confirmed or contradicted, never silently applied.
    """

    name: str
    reason: str
    decided: dt.date
    designations: tuple[str, ...] = ()
    designations_file: Path | None = None
    preparations: tuple[Preparation, ...] = ()
    preparations_file: Path | None = None
    substitutions: tuple[str, ...] = ()
    no_sequence: str = ""

    def __post_init__(self) -> None:
        """A predicate without its no-sequence choice is refused here, not only at config load,
        so no caller can build one by leaving the argument out."""
        if self.substitutions and not self.no_sequence:
            raise ValueError(
                f"hide {self.name!r} hides by sequence, so it must say no_sequence: one of "
                + ", ".join(NO_SEQUENCE_CHOICES)
            )
        if self.no_sequence and not self.substitutions:
            raise ValueError(
                f"hide {self.name!r}: no_sequence is for a hide by sequence; this rule has no "
                "substitutions"
            )

    def load(self) -> tuple[str, ...]:
        """The designations, from the inline list or the file beside the config (may be empty
        when the rule names preparations or substitutions instead)."""
        if self.designations and self.designations_file:
            raise ValueError(
                f"hide {self.name!r}: give designations or designations_file, not both"
            )
        if self.designations_file is not None:
            lines = self.designations_file.read_text().splitlines()
            return tuple(ln.strip() for ln in lines if ln.strip() and not ln.startswith("#"))
        if (
            not self.designations
            and not self.preparations
            and self.preparations_file is None
            and not self.substitutions
        ):
            raise ValueError(f"hide {self.name!r}: no substitutions, designations or preparations")
        return self.designations

    def load_substitutions(self) -> tuple[tuple[int, str], ...]:
        """The substitutions as ``(position, amino acid)`` (:func:`parse_substitutions`)."""
        return parse_substitutions(f"hide {self.name!r}", self.substitutions)

    def load_preparations(self) -> tuple[Preparation, ...]:
        """The preparations, inline or from a tab-separated file beside the config (designation,
        TAB, passage as the chart writes it; '#' lines are comments). A repeat is an error."""
        if self.preparations and self.preparations_file:
            raise ValueError(
                f"hide {self.name!r}: give preparations or preparations_file, not both"
            )
        found = list(self.preparations)
        if self.preparations_file is not None:
            for n, line in enumerate(self.preparations_file.read_text().splitlines(), 1):
                if not line.strip() or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) != 2 or not all(x.strip() for x in parts):
                    raise ValueError(
                        f"hide {self.name!r}: {self.preparations_file.name} line {n}: "
                        "expected <designation> TAB <passage>"
                    )
                found.append(Preparation(parts[0].strip(), parts[1].strip()))
        if len(set(found)) != len(found):
            raise ValueError(f"hide {self.name!r}: a preparation is listed twice")
        return tuple(found)


@dataclass(frozen=True)
class BlockOffsetConfig:
    """Shift named points, keeping their shape, then relax: by a fixed offset, or (``to =
    "target-median"``) so their median lands on the target legend row's median.

    A fixed offset is round-bound — it is derived from one round's layout — so ``derived_from``
    says how it was obtained and must be re-derived when the map is rebuilt. A target needs no
    re-deriving (:class:`af.map.curate.BlockOffset`).
    """

    name: str
    reason: str
    decided: dt.date
    movers: tuple[str, ...]
    shift: tuple[float, float] | None
    derived_from: str | None
    target_legend: str
    max_stress_rise: float
    settled_within: float
    min_settled: int
    max_other_move: float
    movers_file: Path | None = None
    to: str | None = None
    # "start" (a fixed shift only): settled = the movers still within settled_within of where the
    # shift put them after the relax, for a block aimed at a place rather than at a legend row.
    settled_against: str = "target"
    region: RegionConfig | None = None  # selects the movers on the map instead
    # a refusal is a build error (design rule 3) unless the rule says it may be carried past
    optional: bool = False
    # a LOCATION to land the block's median on, in this map's drawn frame (needs a region, whose
    # frame it is stated in); the shift is computed at build time, so it re-derives on a rebuild
    to_position: tuple[float, float] | None = None

    def load_movers(self) -> tuple[str, ...]:
        return _movers(self.name, self.movers, self.movers_file, self.region)


@dataclass(frozen=True)
class ColumnBaseConfig:
    """Force the column base of named sera (log2 units: 8 is a titre of 2560)."""

    name: str
    reason: str
    decided: dt.date
    sera: tuple[str, ...]
    value: float


@dataclass(frozen=True)
class TableOnlyBasesConfig:
    """Every serum's column base from the table alone, every forced base dropped, then ONE relax of
    every point from the chain's layout: the older pipeline's post-download strip (a map
    decision, named, with its reason). See af.chart.column_bases.table_only_bases."""

    name: str
    reason: str
    decided: dt.date


@dataclass(frozen=True)
class RotationConfig:
    """A one-off turn applied after the automatic orientation. It turns the map from where the
    fit to ``reference`` (the previous round it was decided against) leaves it, so it is only
    right for that reference: against another, which may already carry the turn, it is refused."""

    name: str
    reason: str
    decided: dt.date
    degrees: float
    reference: str
    reflect: bool = False


@dataclass(frozen=True)
class FrameShiftConfig:
    """A one-off move of a map's frame after the frame search, by ``dx``, ``dy`` map units (y up):
    hand curation where the search's best frame reads worse than it counts (named, with its
    reason, recorded in every figure; design rule 9). The moved frame must still show every
    recent antigen."""

    name: str
    reason: str
    decided: dt.date
    dx: float
    dy: float
    # Recent antigens (designations) the moved frame may hide, under its edge or its furniture:
    # a round reproduced as it was drawn, whose own frame did (Sarah, Q394 b, 30 Nov 2026). Exact
    # both ways: each page may hide only these, and each must be hidden on some page of the map,
    # so the list cannot outlive the frame it was read from. Empty: today's refusal, unchanged.
    may_hide: tuple[str, ...] = ()


@dataclass(frozen=True)
class RecordedFrameConfig:
    """The map's frame as GIVEN, not searched for: a round's own recorded frame (Sarah, Q394 b,
    30 Nov 2026; Feb's frames read from each folder's styled chart). ``x``, ``y`` are its top-left
    corner in displayed map coordinates (y up), as an I7 viewport records it; its size is the
    subtype's frame rule, so the size has one copy. No search runs, so a frame the search would
    never offer is drawn as recorded. ``may_hide`` as for :class:`FrameShiftConfig`: exact both
    ways, recorded per page."""

    name: str
    reason: str
    decided: dt.date
    x: float
    y: float
    may_hide: tuple[str, ...] = ()


@dataclass(frozen=True)
class VaccineDisableConfig:
    name: str
    reason: str
    passage: str = "any"
    optional: bool = False
    decided: dt.date | None = None  # optional: older rules carry no date


@dataclass(frozen=True)
class VaccineChooseConfig:
    name: str
    reason: str
    passage_class: str
    passage: str
    optional: bool = False
    decided: dt.date | None = None  # optional: older rules carry no date


#: How much a map note may say: a line or two of small type, not a paragraph on the map.
NOTE_MAX_LINES = 2
NOTE_MAX_CHARS = 120


@dataclass(frozen=True)
class NoteConfig:
    """A short note printed small inside the map's frame, under the title, on every window page:
    what a reader must know to read the map, such as that no new data arrived since the last
    report (Q323). It is page furniture, so the frame and the labels keep clear of it."""

    text: tuple[str, ...]
    reason: str
    decided: dt.date

    def __post_init__(self) -> None:
        if not 1 <= len(self.text) <= NOTE_MAX_LINES:
            raise ValueError(f"note: {len(self.text)} lines; give 1 to {NOTE_MAX_LINES}")
        for line in self.text:
            if not line.strip():
                raise ValueError("note: an empty line")
            if len(line) > NOTE_MAX_CHARS:
                raise ValueError(
                    f"note: a line of {len(line)} characters; at most {NOTE_MAX_CHARS}"
                )
        if not self.reason.strip():
            raise ValueError("note: no reason")

    def record(self) -> dict[str, object]:
        """What each figure's provenance says about the note (rule 9: named, with its reason)."""
        return {"text": list(self.text), "reason": self.reason, "decided": self.decided.isoformat()}


@dataclass(frozen=True)
class ChainUntilConfig:
    """Draw the chain as it stood after one named table, not its latest step.

    For reproducing a past round: a chain rebuilt later has tables the round never saw, and
    comparing against it measures the calendar, not af. Named by table id, never by step index.
    """

    table: str
    reason: str
    decided: dt.date


@dataclass(frozen=True)
class MapConfig:
    """One map folder: where its chart comes from, and its named choices."""

    folder: str
    clade_scheme: str
    chain: str | None = None  # store dataset, resolved to CURRENT at run time
    chain_until: ChainUntilConfig | None = None  # the step after this table, not the last
    layout_stand_in: Path | None = None  # bring-up: a chart to take the layout from
    # A chart named, with its sha1, in the round's pin table (af.map.pins): a round reproduced
    # from the charts it was made from. Not a stand-in: checked, recorded, not a placeholder.
    pinned: PinnedChart | None = None
    # bring-up: where to read the colour rows, when the layout chart does not carry them all.
    # A chain's chart is unstyled, and a pre-curation chart can be missing rows that the round's
    # styling step added, so the scheme often comes from a different chart than the layout.
    scheme_stand_in: Path | None = None
    title: str | None = None  # default: built from the chart's own lab/subtype/assay
    # Steps run in the order a recipe needs: column bases first (they change what the stress
    # means), then moves, moves_to and block offsets in the order given, then hides.
    column_bases: tuple[ColumnBaseConfig, ...] = ()
    # the table's own bases and one relax, before the moves; not with column_bases
    # (TableOnlyBasesConfig)
    table_only_bases: TableOnlyBasesConfig | None = None
    moves: tuple[MoveConfig, ...] = ()
    # after moves, before blocks (00-v21, Q354 plan Q5)
    moves_to: tuple[MoveToConfig, ...] = ()
    blocks: tuple[BlockOffsetConfig, ...] = ()
    hides: tuple[HideConfig, ...] = ()
    rotations: tuple[RotationConfig, ...] = ()
    frame_shift: FrameShiftConfig | None = None
    # the frame as given (RecordedFrameConfig): no search; not with frame_shift
    frame: RecordedFrameConfig | None = None
    vaccine_disable: tuple[VaccineDisableConfig, ...] = ()
    vaccine_choose: tuple[VaccineChooseConfig, ...] = ()
    # Where this map's colours come from, overriding the round's [colouring] source. Maps switch
    # one at a time, each once its loss against the round's colours is within the agreed limit
    # (Sarah, 29 Sep: "map by map now").
    colouring: str | None = None
    # What this map does with a serum the markers say is not ferret (af.chart.sera), overriding
    # the round's non_ferret_sera. Per map because one round draws both af's own charts, where a
    # non-ferret serum means an upstream exclusion failed, and charts pinned to reproduce an AD
    # map, where AD's own sera must stay (Sarah, Q463).
    non_ferret_sera: str | None = None
    # This map's own clade-tables snapshot, overriding the round's [colouring] clade_tables: for
    # a past round whose shipped maps were styled from two acmacs-data commits (00-v34, 5 Dec;
    # opt-in by config, never a default). Store-coloured maps only; the report must declare it.
    clade_tables: CladeTablesSource | None = None
    # The map's labels placed by hand (af.map.hand): one file per map, beside the config. Named
    # means it must exist; a file of comments only has no rows.
    hand_labels: Path | None = None
    # A short note in the frame, under the title (NoteConfig).
    note: NoteConfig | None = None

    def __post_init__(self) -> None:
        sources = [n for n in ("chain", "layout_stand_in", "pinned") if getattr(self, n)]
        if len(sources) != 1:
            raise ValueError(
                f"map {self.folder!r}: needs exactly one of chain, layout_stand_in or pinned"
                + (f" (has {', '.join(sources)})" if sources else "")
            )
        if self.frame is not None and self.frame_shift is not None:
            raise ValueError(f"map {self.folder!r}: a given frame and a frame_shift: give one")
        if self.table_only_bases is not None and self.column_bases:
            raise ValueError(
                f"map {self.folder!r}: table_only_bases and column_bases: give one (both set the"
                " bases this map is relaxed and measured with)"
            )
        if self.chain_until is not None and not self.chain:
            raise ValueError(f"map {self.folder!r}: chain_until needs a chain")
        if self.table_only_bases is not None and not self.chain:
            raise ValueError(
                f"map {self.folder!r}: table_only_bases needs a chain (it relaxes from the chain's"
                " layout)"
            )
        if self.clade_tables is not None and self.clade_tables.snapshot is None:
            raise ValueError(
                f"map {self.folder!r}: its own clade_tables names a snapshot (a past commit); the "
                "live form is the round's"
            )
        if self.colouring is not None and self.colouring not in COLOUR_SOURCES:
            raise ValueError(
                f"map {self.folder!r}: colouring {self.colouring!r}: expected one of "
                + ", ".join(COLOUR_SOURCES)
            )
        if self.non_ferret_sera is not None and self.non_ferret_sera not in NON_FERRET_POLICIES:
            raise ValueError(
                f"map {self.folder!r}: non_ferret_sera {self.non_ferret_sera!r}: expected one of "
                + ", ".join(NON_FERRET_POLICIES)
            )


@dataclass(frozen=True)
class Defaults:
    must_show_since: dt.date
    windows: tuple[WindowConfig, ...]
    min_common_points: int = 50
    previous_round: Path | None = None
    orientation_reference: str = "previous-round"
    # How each map's saved chart (af.map.drawn, Q648) stores its frame: "carried", as AD stores
    # it (a transformation t, layout @ t = the drawn map), or "baked" (the drawn map itself).
    drawn_frame: str = CARRIED

    def __post_init__(self) -> None:
        if self.drawn_frame not in DRAWN_FRAMES:
            raise ValueError(
                f"defaults.drawn_frame {self.drawn_frame!r}: expected one of "
                + ", ".join(DRAWN_FRAMES)
            )
        if self.orientation_reference not in ORIENTATION_REFERENCES:
            raise ValueError(
                f"defaults.orientation_reference {self.orientation_reference!r}: expected one of "
                + ", ".join(ORIENTATION_REFERENCES)
            )
        if self.orientation_reference == RECORDED and self.previous_round is not None:
            raise ValueError(
                f"defaults: orientation_reference {RECORDED!r} draws each chart in the "
                "orientation it records; a previous_round to orient to as well would be ignored"
            )


#: How a map is oriented: fitted to the previous round's map, or as its own chart records it (the
#: chart's stored transformation: for a round's final chart, the round's hand orientation, a
#: replayed decision, not a fit).
RECORDED = "recorded"
ORIENTATION_REFERENCES = ("previous-round", RECORDED)


#: Where a map's colours come from.
COLOUR_SOURCES = ("stand-in", "store")


@dataclass(frozen=True)
class ColouringConfig:
    """Where the round's maps take their colours from, by default; a map may override it.

    ``"stand-in"`` (bring-up): the colour rows and clade labels a chart already carries, read
    from ``scheme_stand_in`` or the layout chart, painted in row order.

    ``"store"``: the shared clade colouring geo uses (Sarah, Q46). Each antigen is matched to
    its sequence, takes the store's clade, and is coloured by the user's scheme from
    ``clade_tables`` (a snapshot of one acmacs-data commit, Q435); which entry wins is decided
    by the shared rule (the scheme's row order, Sarah, Q80), not by the map. The join's rule
    tables come from the config's top-level ``af_data`` (one root for acmacs-f-data, used by
    everything that reads it).

    ``source`` is the default for every map; a map's own ``colouring`` overrides it, so maps can
    switch one at a time (Sarah, 29 Sep). A mixed round can draw one virus in two colours on
    facing pages, so each figure's provenance names the source it was coloured from.
    """

    source: str
    clade_tables: CladeTablesSource | None = None
    nomenclature: Path | None = None  # the influenza-clade-nomenclature clones
    # A past round's sequence pin manifest (af.seq.round_pin): store colouring uses only the
    # sequence records the round held. None: every stored record is a candidate.
    sequence_pin: Path | None = None
    # A round's chart-names table (af.map.chart_join): how the points of charts af did not build
    # (ae/AD's) are joined to af's preparations, named by path AND content hash, both required,
    # so the file read is the one reviewed (Sarah, Q417). None: charts are joined as written.
    chart_names: Path | None = None
    chart_names_sha256: str | None = None
    # Keep the user's dead colour rows (rows naming nothing) in the legend with a count of 0,
    # as ae's legends show them, instead of leaving them out. A fidelity setting, opt-in per
    # round (Sarah: fidelity fixes are opt-in by config, never a default); store colouring only.
    keep_dead_rows: bool = False
    # Paint each vaccine the stand-in chart's own vaccine layer fills explicitly (the
    # ``-vaccines*`` style ae draws last) as the scheme row of that colour, instead of the row its
    # clade labels select: ae draws the layer's fill, and the two can differ (an egg vaccine
    # whose labels carry an extra substitution). A fidelity setting, opt-in per round; stand-in
    # coloured maps only (:func:`af.map.build.vaccine_layer_fills`).
    vaccine_layer_fills: bool = False
    # What decides a tree-labelled virus's colour (Q455): "evidence" (the default, Sarah 8 Oct
    # 2026: an unobserved clade is drawn unsequenced, a contradicted one as its deepest supported
    # ancestor) or "placement" (the tree's clade, as the tree pages draw it; the evidence is
    # recorded and counted only). Opt-in per round; store colouring only.
    paint_clade: str = "evidence"
    # Store versions store colouring reads instead of CURRENT, ``(("clades/h1", version), ...)``:
    # a past round's rebuild pins the sequences and clades its figures were coloured from, so a
    # later sequence pull or relabel (a new nomenclature commit) does not recolour it. The
    # nomenclature commit follows from the clades versions (af.clades.store.clade_set_for).
    # Sequences and clades only, each all or none (af.map.colouring.pinned_refs); empty: CURRENT.
    versions: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.source not in COLOUR_SOURCES:
            raise ValueError(
                f"colouring.source {self.source!r}: expected one of {', '.join(COLOUR_SOURCES)}"
            )
        if (self.chart_names is None) != (self.chart_names_sha256 is None):
            raise ValueError("colouring: chart_names and chart_names_sha256 go together")
        sha = self.chart_names_sha256
        if sha is not None and not (isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha)):
            raise ValueError("colouring.chart_names_sha256: a sha256, 64 lower-case hex digits")
        if not isinstance(self.keep_dead_rows, bool):
            raise ValueError("colouring.keep_dead_rows: true or false")
        if not isinstance(self.vaccine_layer_fills, bool):
            raise ValueError("colouring.vaccine_layer_fills: true or false")
        for key, version in self.versions:
            kind = key.partition("/")[0]
            if kind not in ("sequences", "clades"):
                raise ValueError(
                    f"colouring.versions {key!r}: only sequences/* and clades/* are pinned here"
                )
            if not (isinstance(version, str) and re.fullmatch(r"[0-9a-f]{16}", version)):
                raise ValueError(f"colouring.versions {key!r}: a store version, 16 hex digits")
        if self.paint_clade not in ("evidence", "placement"):
            raise ValueError(
                f"colouring.paint_clade {self.paint_clade!r}: expected evidence or placement"
            )

    def missing_for_store(self) -> list[str]:
        """The inputs store colouring needs that are not configured."""
        return [k for k in ("clade_tables", "nomenclature") if getattr(self, k) is None]


@dataclass(frozen=True)
class TitlesConfig:
    """How a map's title names its lab and assay ("<lab> <subtype>[ <assay>] by clade").

    ``labs`` maps a chart's lab code to the name the title uses; a code not listed is used as it
    is. ``assay_subtypes`` are the subtypes whose maps come from more than one assay, so their
    titles name it, every one ("HI" included), from ``assays`` (chart assay -> word); an assay
    with no word there is an error (rule 1). Other subtypes' titles name no assay.
    """

    labs: dict[str, str] = field(default_factory=dict)
    assays: dict[str, str] = field(default_factory=dict)
    assay_subtypes: tuple[str, ...] = ()


@dataclass(frozen=True)
class VaccineMarksFrom:
    """Take each map's vaccine marks from the shipped round's styled chart,
    ``<round>/<folder>/styled.ace`` (af.map.shipped_vaccines), instead of af's own selection.
    For validation rounds that reproduce a shipped AD/ae round (Sarah, Q644)."""

    round: Path
    reason: str
    decided: dt.date

    def chart(self, folder: str) -> Path:
        return self.round / folder / "styled.ace"

    def record(self) -> dict[str, str]:
        return {
            "round": str(self.round),
            "reason": self.reason,
            "decided": self.decided.isoformat(),
        }


@dataclass(frozen=True)
class LegendCountsConfig:
    """``[legend_counts]``: what every map legend's numbers count in this round, where it is not
    af's default "painted" (af.map.style). A round-wide choice with its reason and who decided:
    the V rounds print AD/ae's own counts ("matched-all"; Sarah, Q653)."""

    rule: str
    reason: str
    decided: str

    def __post_init__(self) -> None:
        if self.rule not in LEGEND_COUNTS:
            raise ValueError(
                f"legend_counts.rule {self.rule!r}: expected one of {', '.join(LEGEND_COUNTS)}"
            )
        if not self.reason.strip() or not self.decided.strip():
            raise ValueError("legend_counts needs a reason and who decided it")


@dataclass(frozen=True)
class MapsConfig:
    defaults: Defaults
    frames: tuple[FrameConfig, ...]
    maps: tuple[MapConfig, ...]
    vaccine_defaults: Path | None = None  # shared subtype defaults (acmacs-f-data)
    # Vaccine marks as the shipped round drew them (V and V2 rounds); None: af selects them.
    vaccine_marks_from: VaccineMarksFrom | None = None
    colouring: ColouringConfig = ColouringConfig("stand-in")
    # The acmacs-f-data checkout: the one root for everything the maps read from it (the
    # matcher's rule tables for store colouring, the non-ferret sera markers). Required by the
    # round config loader; None only for a config built in code that reads nothing from it.
    af_data: Path | None = None
    # The round's default for what a map does with a serum the markers say is not ferret
    # (af.chart.sera): "report" counts it and builds, "refuse" builds no map. A map's own
    # non_ferret_sera overrides it. The default is "report", which is what every round built
    # before Q463 did, so loading an existing round's config changes nothing it produces.
    non_ferret_sera: str = REPORT
    # The round's figures.toml (af.util.fonts): the font files every figure is drawn in.
    # Required by the round config loader; None only for a config built in code, which then
    # draws in matplotlib's own default font.
    figures: Path | None = None
    # Required by the round config loader; the default (codes as they are, no assay words) only
    # for a config built in code.
    titles: TitlesConfig = TitlesConfig()
    legends: tuple[LegendConfig, ...] = ()
    # What the legend numbers count (af.map.style); None: af's default, "painted".
    legend_counts: LegendCountsConfig | None = None
    # The place abbreviations vaccine labels use (af.map.labels.LabelAbbreviations); None: no
    # table, every place is abbreviated by the fallback rule.
    label_abbreviations: Path | None = None
    # The interim reports' outlines for antigens newly titrated since cut-offs
    # (af.map.new_antigens); none: no map marks new antigens.
    new_antigen_outlines: tuple[NewAntigenTier, ...] = ()
    # Which grey points keep no new-antigen outline (af.map.new_antigens.OutlineGreys): by default
    # Sarah's rule of 26 Oct 2026, only what is drawn in a clade colour; ae outlined all (Q456a).
    new_antigen_outline_greys: OutlineGreys = SUPPRESS_GREYS

    def __post_init__(self) -> None:
        if self.non_ferret_sera not in NON_FERRET_POLICIES:
            raise ValueError(
                f"non_ferret_sera {self.non_ferret_sera!r}: expected one of "
                + ", ".join(NON_FERRET_POLICIES)
            )
        store = [m for m in self.maps if self.colour_source(m) == "store"]
        if store and (missing := self.colouring.missing_for_store()):
            raise ValueError(
                f"store colouring ({', '.join(m.folder for m in store)}) needs colouring."
                + ", colouring.".join(missing)
            )
        own = [m.folder for m in self.maps if m.clade_tables and self.colour_source(m) != "store"]
        if own:
            raise ValueError(
                "these maps set their own clade_tables but are not coloured from the store: "
                + ", ".join(own)
            )
        both = [m.folder for m in store if m.scheme_stand_in is not None]
        if both:
            raise ValueError(
                "these maps are coloured from the store but still set scheme_stand_in: "
                + ", ".join(both)
            )

    def colour_source(self, m: MapConfig) -> str:
        """The map's own colouring if it sets one, else the round's default."""
        return m.colouring or self.colouring.source

    def non_ferret_policy(self, m: MapConfig) -> str:
        """The map's own ``non_ferret_sera`` if it sets one, else the round's (Sarah, Q463)."""
        return m.non_ferret_sera or self.non_ferret_sera

    def frame_size(self, subtype: str, assay: str) -> float:
        """Most specific frame rule wins: subtype+assay (a merged assay through its parts, see
        :func:`by_assay`), then subtype alone."""
        rule = by_assay(self.frames, subtype, assay, lambda f: f.size, "frame size")
        if rule is not None:
            return rule.size
        for f in self.frames:
            if f.subtype == subtype and f.assay is None:
                return f.size
        raise ValueError(f"no frame size configured for subtype {subtype!r} assay {assay!r}")

    def legend_count_rule(self) -> LegendCounts:
        """What this round's legend numbers count: its [legend_counts] rule, else "painted"."""
        if self.legend_counts is None:
            return "painted"
        return cast(LegendCounts, self.legend_counts.rule)

    def legend(self, subtype: str, assay: str) -> LegendConfig | None:
        """Most specific legend rule wins, as for frames; None keeps the default legend."""
        rule = by_assay(self.legends, subtype, assay, lambda g: g, "legend")
        if rule is not None:
            return rule
        for g in self.legends:
            if g.subtype == subtype and g.assay is None:
                return g
        return None


class _AssayRule(Protocol):
    @property
    def subtype(self) -> str: ...

    @property
    def assay(self) -> str | None: ...


R = TypeVar("R", bound=_AssayRule)


def by_assay(
    rules: Sequence[R], subtype: str, assay: str, value: Callable[[R], object], what: str
) -> R | None:
    """The rule for ``subtype`` and exactly ``assay``, else for a merged assay's parts.

    A merged chart's assay field may join its source tables' spellings with '+'
    ("FOCUS REDUCTION+FRA"), as its lab field does: each part is one spelling of the chart's
    assay. A rule naming the whole field wins; otherwise the parts' rules are used if they agree,
    and parts that resolve to different values are an error, since nothing says which part the
    chart is (design rule 1). None when no rule names the assay or any of its parts.
    """
    for r in rules:
        if r.subtype == subtype and r.assay == assay:
            return r
    parts = [p for p in assay.split("+") if p] if "+" in assay else []
    matched = [r for p in parts for r in rules if r.subtype == subtype and r.assay == p]
    if not matched:
        return None
    if len({repr(value(r)) for r in matched}) > 1:
        raise ValueError(
            f"{what}: subtype {subtype!r} merged assay {assay!r}: its parts have different rules "
            f"({', '.join(sorted({str(r.assay) for r in matched}))}); configure the whole field"
        )
    return matched[0]


@dataclass
class VaccineDefaults:
    """Subtype-wide vaccine rules shared by every round (one editable copy, design rule 6)."""

    disable: dict[str, tuple[VaccineDisableConfig, ...]] = field(default_factory=dict)

    def for_subtype(self, subtype: str) -> tuple[VaccineDisableConfig, ...]:
        return self.disable.get(subtype, ())
