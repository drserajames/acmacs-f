"""Style a map: what each point looks like, which points are greyed or hidden, and the legend.

Why a separate, data-only step: today a map's look is spread over inherited plot-spec layers
(``-reset``, ``-clades``, ``-o12m-grey``, ``-vaccines``...) resolved at render time, so nobody can
say what a PDF shows without re-running the renderer. Here styling produces a :class:`Scene`, a
plain list of points with their final colour, visibility and reason. The renderer draws it and the
I7 JSON is written from it, so the picture and its description cannot disagree.

Colours come from a user colour scheme (workstream 4). A scheme is an ordered list of rows; a point
is painted by the *last* row whose labels it carries all of, as today's clade layers paint (later
wins). The legend lists rows last-first, as on today's report maps, and by default counts each
shown antigen once, under the colour it is drawn in (Sarah, 25 Sep 2026), so the counts add up to
the antigens shown. ``legend_counts="matched"`` counts every shown antigen carrying a row's
labels, so a parent clade's count includes its painted-over sub-clades. ``"matched-all"`` is AD/ae's
own count (ae ``cc/map-draw/styled-draw.cc``: a legend row counts every antigen its selector
matches): as "matched", but over all the chart's antigens, hidden and coordinate-less ones too, so
a row's number can exceed the dots drawn for it. The V rounds use it, to print the shipped
numbers (Sarah, Q653, 10 Dec 2026); V2 and N keep "painted".
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
PointKind = Literal["antigen", "serum"]
#: Marker shapes the renderer can draw. Shape names only: which points get which shape is decided
#: when the scene is built, never by the renderer.
Marker = Literal["circle", "egg", "box", "uglyegg"]
MARKERS: tuple[Marker, ...] = ("circle", "egg", "box", "uglyegg")
#: The shape a point gets when the scene names none.
PLAIN_MARKER: dict[str, Marker] = {"antigen": "circle", "serum": "box"}
#: What a legend row's number counts (module docstring): "painted" (the default, Sarah 25 Sep
#: 2026), "matched", or AD/ae's own "matched-all" (Q653).
LegendCounts = Literal["painted", "matched", "matched-all"]
LEGEND_COUNTS: tuple[LegendCounts, ...] = ("painted", "matched", "matched-all")


@dataclass(frozen=True)
class ColourRow:
    """One legend row: points carrying every label in ``labels`` are painted ``colour``."""

    legend: str
    colour: str
    labels: frozenset[str]


@dataclass(frozen=True)
class ColourScheme:
    name: str
    rows: tuple[ColourRow, ...]

    def paint(self, labels: frozenset[str]) -> ColourRow | None:
        """Last matching row wins (painting order); None = unpainted."""
        hit = None
        for row in self.rows:
            if row.labels <= labels:
                hit = row
        return hit


@dataclass(frozen=True)
class Window:
    """Time window of a map: antigens isolated before ``since`` are greyed. ``since`` None = all."""

    name: str
    since: dt.date | None


#: Why a serum has no SequenceLink: colouring joins preparations (antigens) only.
SERUM_NOT_RESOLVED = "serum: not resolved"


@dataclass(frozen=True)
class SequenceLink:
    """The one sequence a point is, or why it has none: what joins a map point to a tree leaf.

    Taken from the same join colouring paints from (:class:`af.serology.joins.PreparationSequence`),
    so a map and a figure joined to it by sequence cannot disagree about which virus a point is.
    ``why`` is empty exactly when there is a sequence."""

    epi_isl: str | None
    accession: str | None
    pairing: str  # "exact", "proxy" or "" as the lab's pairing was recorded
    why: str

    def __post_init__(self) -> None:
        if (self.epi_isl is None) != bool(self.why):
            raise ValueError(f"SequenceLink: a sequence xor a reason, got {self}")

    @classmethod
    def none(cls, why: str) -> SequenceLink:
        return cls(None, None, "", why)

    def record(self) -> dict[str, str] | None:
        """The I7 ``sequence`` value: the sequence, or None (then ``why`` says why)."""
        if self.epi_isl is None:
            return None
        return {"epi_isl": self.epi_isl, "accession": self.accession or "", "pairing": self.pairing}


@dataclass(frozen=True)
class PointIn:
    """What styling needs to know about one point (built by the caller from the chart)."""

    id: str
    name: str
    kind: PointKind
    xy: tuple[float, float] | None  # displayed coordinates; None = no coordinates
    labels: frozenset[str] = frozenset()  # clade / aa labels, for the colour scheme
    date: dt.date | None = None
    passage_class: str | None = None
    reference: bool = False
    serum_id: str | None = None
    sequenced: bool = False  # has a sequence, so the colour scheme could paint it
    # The full passage as the chart has it ("MDCK2/SIAT1"): the class alone cannot tell apart
    # several preparations of one virus with the same date (11-reports' point matching).
    passage: str | None = None
    hide: str | None = None  # a named hide rule that selected this point
    # The serum's column base, in log2 units (sera only): the quantity every table distance to
    # this serum is measured from, so two maps whose bases differ did not solve the same problem.
    # It is the base the map was OPTIMISED with, forced overrides included (Chart.column_bases).
    column_base: float | None = None
    # The marker shape, chosen when the scene is built (af side: af.map.vaccines.marker_for);
    # None draws the plain shape for the kind. The renderer draws what it is given.
    marker: Marker | None = None
    sequence: SequenceLink | None = None  # None: no join was made (a stand-in chart's colours)
    # A point with a sequence that still counts as unsequenced says why: the clade evidence's
    # state (af.geo.colours.STATE_*), e.g. a clade not observable in its sequence (Sarah, 8 Oct
    # 2026). Without it the I7 shows a sequence, sequenced false and no reason at all.
    unsequenced_why: str | None = None
    # A colour no scheme row has, drawn as it is with no legend row: ae's vaccine layer can fill
    # a vaccine so (af.map.build.vaccine_layer_fills). The labels still count in the legend.
    fill: str | None = None


@dataclass(frozen=True)
class ScenePoint:
    id: str
    name: str
    kind: PointKind
    xy: tuple[float, float] | None
    shown: bool
    hidden_reason: str | None
    legend: str | None
    colour: str | None
    greyed: bool
    date: dt.date | None
    passage_class: str | None
    reference: bool
    serum_id: str | None
    # A marked point is drawn enlarged with a black outline and labelled with this text. The
    # renderer knows marks, not what they mean; af marks its vaccines (af.map.vaccines).
    mark: str | None = None
    sequenced: bool = False
    marker: Marker = "circle"
    passage: str | None = None  # the full passage string (PointIn.passage)
    sequence: SequenceLink | None = None  # PointIn.sequence
    column_base: float | None = None  # sera only (PointIn.column_base)
    unsequenced_why: str | None = None  # PointIn.unsequenced_why

    @property
    def vaccine(self) -> str | None:
        """Deprecated name of :attr:`mark` (af marks vaccines), kept while callers move over."""
        return self.mark


@dataclass
class Scene:
    title: str
    window: Window
    scheme: str
    points: list[ScenePoint]
    legend: list[tuple[str, str, int]]  # (row text, colour, count)
    undated_antigens: int = 0
    # Shown antigens that are sequenced but that no scheme row paints: a gap in the colour scheme
    # (a new clade, or a row that no longer matches), reported so it is never silent.
    sequenced_unpainted: int = 0
    # Vaccines whose colour was taken from their cell counterpart, and vaccines that have no cell
    # counterpart in this chart and so keep their own clade colour (reported, never silent).
    vaccines_recoloured: int = 0
    vaccines_without_cell: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def xy(self) -> Array:
        return np.array([p.xy if p.xy is not None else (np.nan, np.nan) for p in self.points])


def _colour_vaccines_by_cell(
    points: Sequence[PointIn],
    vaccines: dict[str, str],
    rows: dict[str, ColourRow | None],
    scheme: ColourScheme,
) -> tuple[int, list[str]]:
    """Colour every vaccine by its CELL preparation's clade colour (Sarah, 25 Sep 2026).

    Why: a vaccine strain is one virus, and its egg-grown preparation often carries egg-adaptation
    substitutions that put it in a different clade, so the pair would be drawn in two colours and
    read as two different viruses. The cell preparation is the reference, so the egg one takes its
    colour. A vaccine with no cell preparation in this chart keeps its own clade colour, and is
    listed rather than passed over.

    Mutates ``rows`` in place; returns (how many were recoloured, which had no cell counterpart).
    """
    by_strain: dict[str, dict[str, list[PointIn]]] = {}
    for p in points:
        if p.id in vaccines and p.kind == "antigen":
            by_strain.setdefault(strain_of(p.name), {}).setdefault(
                p.passage_class or "none", []
            ).append(p)
    recoloured, no_cell = 0, []
    for _strain, by_class in sorted(by_strain.items()):
        cell = by_class.get("cell")
        if not cell:
            no_cell.extend(sorted(p.id for group in by_class.values() for p in group))
            continue
        cell_row = rows[cell[0].id]
        if cell_row is None:
            continue
        for cls, group in by_class.items():
            if cls == "cell":
                continue
            for p in group:
                if rows[p.id] is not cell_row:
                    rows[p.id] = cell_row
                    recoloured += 1
    return recoloured, no_cell


def strain_of(name: str) -> str:
    """Strain name without its subtype prefix (the curated vaccine list's key)."""
    from af.map.vaccines import strain_name

    return strain_name(name)


def style_points(
    points: Sequence[PointIn],
    scheme: ColourScheme,
    window: Window,
    *,
    title: str,
    vaccines: dict[str, str] | None = None,
    legend_counts: LegendCounts = "painted",
) -> Scene:
    """Build the :class:`Scene` for one map and window.

    ``vaccines`` maps point id to label text: the antigens af picked to represent each vaccine,
    drawn larger. A windowed map greys every OTHER antigen dated before the window, painted or not
    (style 08-25); a marked vaccine keeps its own colour in every window (Sarah, Q220: "There are
    some antigens that have been picked to represent the vaccine. They are larger in the maps.
    They should have their vaccine color. Other viruses take their clade color"). Another
    preparation of a vaccine strain is an ordinary antigen and follows the window. An antigen
    without an isolation date is greyed in a windowed map (it cannot be shown to be recent) and
    counted in ``Scene.undated_antigens``.
    """
    vaccines = vaccines or {}
    unknown = set(vaccines) - {p.id for p in points}
    if unknown:
        raise ValueError(f"vaccine ids not among the points: {sorted(unknown)}")
    rows = {p.id: (scheme.paint(p.labels) if p.kind == "antigen" else None) for p in points}
    recoloured, no_cell = _colour_vaccines_by_cell(points, vaccines, rows, scheme)
    out: list[ScenePoint] = []
    counts = {row.legend: 0 for row in scheme.rows}
    undated = 0
    for p in points:
        row = rows[p.id]
        shown = p.xy is not None and p.hide is None
        reason = None if shown else ("no_coordinates" if p.xy is None else f"override:{p.hide}")
        # Greyed means the window drew the antigen in its grey, whatever its own colour. A marked
        # vaccine never is (Q220).
        greyed = False
        if p.kind == "antigen" and window.since is not None and p.id not in vaccines:
            if p.date is None:
                undated += 1
                greyed = True
            else:
                greyed = p.date < window.since
        counted = shown or legend_counts == "matched-all"
        if counted and p.kind == "antigen":
            if legend_counts == "painted":
                if row is not None:
                    counts[row.legend] += 1
            else:
                for r in scheme.rows:
                    if r.labels <= p.labels:
                        counts[r.legend] += 1
        out.append(
            ScenePoint(
                id=p.id,
                name=p.name,
                kind=p.kind,
                xy=p.xy,
                shown=shown,
                hidden_reason=reason,
                # A point's own fill (ae's vaccine layer, a colour no row has) is drawn as it
                # is and belongs to no legend row; its labels still counted above.
                legend=None if p.fill else (row.legend if row else None),
                colour=p.fill or (row.colour if row else None),
                greyed=greyed,
                date=p.date,
                passage_class=p.passage_class,
                reference=p.reference,
                sequenced=p.sequenced,
                serum_id=p.serum_id,
                passage=p.passage,
                sequence=p.sequence,
                column_base=p.column_base,
                unsequenced_why=p.unsequenced_why,
                mark=vaccines.get(p.id),
                marker=p.marker or PLAIN_MARKER[p.kind],
            )
        )
    legend = [(row.legend, row.colour, counts[row.legend]) for row in reversed(scheme.rows)]
    scene_extra = (recoloured, no_cell)
    del scene_extra
    unpainted = sum(
        1 for q in out if q.kind == "antigen" and q.shown and q.sequenced and q.colour is None
    )
    return Scene(
        title,
        window,
        scheme.name,
        out,
        legend,
        undated,
        unpainted,
        vaccines_recoloured=recoloured,
        vaccines_without_cell=no_cell,
    )
