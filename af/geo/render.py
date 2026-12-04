"""Draw geo maps: one PDF per month, dots packed around each location.

Input is the I7 ``geo`` document (:func:`af.geo.records.to_i7`), so what is drawn and what
the comparison reads are the same data. The look is ae's ``geo-draw`` (the shipped report's
``geo/<st>-YYYY-MM.pdf``): an equirectangular world centred at 11.76 E with no frame, the month
top-left, and at each location its dots packed in ae's rings, the largest colour group at the
centre. Sizes are in the figure's own points at ae's map width, so a panel set at the shipped
width shows ae's sizes at ae's scale.

Two inputs are explicit rather than fetched or guessed:

- **The coastline** is a Natural Earth shapefile at a path from config. cartopy would
  otherwise download it on first use, a network input the pipeline cannot pin or check.
  A missing file is an error.
- **Coordinates** come from a function ``location -> (longitude, latitude)``, the sequence
  workstream's location lookup. A location it cannot place is not drawn and is reported,
  never dropped silently.

The returned :class:`RenderReport` says how many dots each month drew and which
locations had no coordinates, so a thin map says why. It also says how many of those dots
neighbouring locations are drawn over (:class:`Hiding`): at this scale a dot is 3.6 degrees
wide, so places closer than that overlap whatever is done, and a page that loses dots behind
their neighbours says so rather than looking complete (Q280).

A cluster that would cross the map's edge (a place near the seam at 168.24 W, such as the
central Pacific) is moved inward just far enough that every dot is drawn whole, and counted
per location in ``moved_inside``. Cut at the frame, part of it read as missing dots (R4
review, 18 Oct 2026); ae drew such a place off the canvas, so it showed even less.

Where the dots go is a named rule (:mod:`af.geo.placement`, Q280): each location's own pile,
as above, or one lattice shared by the whole page. A page drawn with no rule given is drawn as
it always was; a page given one reports what its placement cost (:class:`PeriodDrawn`).
"""

from __future__ import annotations

import functools
import math
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from af.geo.placement import LATTICE, Dot, Placement, displacement, lattice_positions
from af.geo.records import CLADE_NOT_DEFINED, CLADE_NOT_IN_SCHEME, NOT_SEQUENCED, UNCOLOURED_CLASSES

Coordinates = Callable[[str], "tuple[float, float] | None"]


class GeoRenderError(RuntimeError):
    """An input the renderer needs is missing or unusable."""


@dataclass(frozen=True)
class Look:
    """Drawing parameters, in the figure's points. The defaults are ae geo-draw's
    (ae cc/geo/geographic-map.cc, geo-draw-main.cc and the report's geographic settings)."""

    width_points: float = 800.0  # ae's time-series width
    aspect: float = 632.591 / 1261.3  # ae's world outline, height / width
    central_longitude: float = 11.762094  # ae's map spans 168.24 W to 191.76 E
    dot_diameter: float = 8.0  # ae point_size
    ring_step: float = 6.4  # ae point_size x density (0.8): ring r is r x ring_step out
    # "ae-rings" (ae's, overlapping into discs) or "honeycomb" (6r per ring, no overlap; af's
    # before 16 Oct): overlap hides minority colours on a big cluster's outer rings (Q208)
    packing: str = "ae-rings"
    outline_colour: str = "#a1a1a1"
    outline_width: float = 0.5  # ae: width / 1600
    uncoloured_edge: str = "#a0a0a0"
    # per subtype in the shipped report (ae's geographic settings; :mod:`af.geo.style` reads
    # them per slot): H1/H3 coloured dots "none" at 0, B/Vic "#808080" at 1.0; uncoloured
    # rings 0.5 (H1/H3) or 0.3 (B/Vic)
    coloured_edge: str = "#808080"  # or "none"
    coloured_edge_width: float = 0.6
    uncoloured_edge_width: float = 0.6
    # Q215: a sequenced virus whose clade is not defined, told apart from an unsequenced one (the
    # ring above, no fill); per slot too. Its fill is "#rrggbb" or "none".
    clade_not_defined_fill: str = "#ffffff"
    clade_not_defined_edge: str = "#606060"
    clade_not_defined_edge_width: float = 0.6
    title_size: float = 20.0  # ae: width / 40
    title_inset: float = 10.0  # ae: width x 0.0125, to the top-left of the title's ink


@dataclass(frozen=True)
class PlacedDot:
    """One dot as drawn, in figure points, with the location and draw order it belongs to."""

    location: str
    order: int  # the location's place in the period, which is the order the renderer draws in
    x: float
    y: float
    filled: bool  # a ring-only dot paints no disc, so it hides nothing


@dataclass(frozen=True)
class Hiding:
    """How much of a page's dots other locations' dots are drawn over.

    Dots of one location overlap by design (the ring step is smaller than the dot), so only
    other locations count here. ``worst`` is the most of any one dot that is covered, 0 to 1.
    """

    dots: int = 0
    half_covered: int = 0  # at least half the dot painted over
    mostly_covered: int = 0  # at least nine tenths: the dot cannot be read
    invisible_locations: int = 0  # every dot of the location mostly covered
    worst: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "dots": self.dots,
            "half_covered": self.half_covered,
            "mostly_covered": self.mostly_covered,
            "invisible_locations": self.invisible_locations,
            "worst": round(self.worst, 3),
        }


@dataclass(frozen=True)
class PeriodDrawn:
    """What one month's map drew: its dots, and how much of them is hidden."""

    dots: int = 0
    hiding: Hiding = field(default_factory=Hiding)
    # the rule's parameters and what it cost in position (af.geo.placement.displacement), when
    # a rule was given; None draws and records exactly as before Q280
    placement: dict[str, Any] | None = None


@dataclass
class RenderReport:
    drawn: dict[str, int] = field(default_factory=dict)  # period -> dots drawn
    hiding: dict[str, Hiding] = field(default_factory=dict)  # period -> dots hidden by neighbours
    no_coordinates: Counter[str] = field(default_factory=Counter)  # location -> dots
    # location -> dots in clusters moved inward so the map's edge cuts none of them
    moved_inside: Counter[str] = field(default_factory=Counter)
    files: list[Path] = field(default_factory=list)


def render_geo(
    doc: Mapping[str, Any],
    coordinates: Coordinates,
    coastline: Path,
    out_dir: Path,
    prefix: str,
    look: Look | None = None,
    placement: Placement | None = None,
) -> RenderReport:
    """Write ``<out_dir>/<prefix>-<YYYY-MM>.pdf`` for every period of ``doc``."""
    look = look if look is not None else Look()
    shapes = _coastline(coastline)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = RenderReport()
    for period in doc["periods"]:
        path = out_dir / f"{prefix}-{period['period']}.pdf"
        got = _render_period(
            period, coordinates, shapes, path, look, report.no_coordinates, report.moved_inside,
            placement,
        )  # fmt: skip
        report.drawn[period["period"]] = got.dots
        report.hiding[period["period"]] = got.hiding
        report.files.append(path)
    return report


def render_period(
    period: Mapping[str, Any],
    coordinates: Coordinates,
    coastline: Path,
    path: Path,
    look: Look | None = None,
    no_coordinates: Counter[str] | None = None,
    moved_inside: Counter[str] | None = None,
    placement: Placement | None = None,
) -> PeriodDrawn:
    """Draw one period of an I7 ``geo`` document to ``path``: the dots drawn, and how much of
    them neighbouring locations cover (:class:`Hiding`).

    For a caller that files each month separately (the report's one figure per folder).
    Locations it cannot place are added to ``no_coordinates``; the dots of a cluster moved in
    from the map's edge, to ``moved_inside``.
    """
    unplaced = no_coordinates if no_coordinates is not None else Counter()
    moved = moved_inside if moved_inside is not None else Counter()
    look = look if look is not None else Look()
    shapes = _coastline(coastline)
    return _render_period(period, coordinates, shapes, path, look, unplaced, moved, placement)


#: Samples across a dot when measuring how much of it several neighbours together cover. A
#: sunflower lattice, so the answer is the same every time (design rule 8) and good to ~2 %.
COVER_SAMPLES = 512
#: A dot at least this covered is counted as half covered, and as mostly covered (unreadable).
HALF_COVERED = 0.5
MOSTLY_COVERED = 0.9


def _covered(dot: PlacedDot, over: list[PlacedDot], radius: float) -> float:
    """What fraction of ``dot`` the dots in ``over`` together paint, by sampling its disc."""
    golden = math.pi * (3.0 - math.sqrt(5.0))
    hidden = 0
    for i in range(COVER_SAMPLES):
        r = radius * math.sqrt((i + 0.5) / COVER_SAMPLES)
        angle = i * golden
        px, py = dot.x + r * math.cos(angle), dot.y + r * math.sin(angle)
        if any(math.hypot(px - o.x, py - o.y) <= radius for o in over):
            hidden += 1
    return hidden / COVER_SAMPLES


def hiding(dots: list[PlacedDot], radius: float) -> Hiding:
    """How much of each dot the dots of other locations, drawn after it, paint over.

    The renderer draws one location at a time at one zorder, so every dot of a location drawn
    later is over every dot of one drawn earlier; a dot with no fill paints nothing. Within a
    location the dots overlap by design and are not counted. Reported because a map that drops
    a tenth of its locations behind their neighbours should say so rather than look complete
    (Q280; design rules 1 and 9).
    """
    filled = [d for d in dots if d.filled]
    covered: dict[str, list[bool]] = {}
    half = mostly = 0
    worst = 0.0
    for dot in dots:
        over = [
            d
            for d in filled
            if d.order > dot.order and math.hypot(d.x - dot.x, d.y - dot.y) < 2 * radius
        ]
        share = _covered(dot, over, radius) if over else 0.0
        worst = max(worst, share)
        half += share >= HALF_COVERED
        mostly += share >= MOSTLY_COVERED
        covered.setdefault(dot.location, []).append(share >= MOSTLY_COVERED)
    return Hiding(
        dots=len(dots),
        half_covered=half,
        mostly_covered=mostly,
        invisible_locations=sum(1 for flags in covered.values() if all(flags)),
        worst=worst,
    )


def ring_capacity(ring: int) -> int:
    """Dots on ring ``ring`` in ae's packing: floor(2 pi ring^2), so 6, 25, 56, 100 ... From ring 2
    on they overlap (about 0.4 of a diameter apart), which is what makes a big cluster a disc."""
    return int(2.0 * math.pi * ring * ring)


def packed_offsets(n: int, step: float) -> list[tuple[float, float]]:
    """ae's packing (geo-draw ``pack_colored_points``, a port of AD's): the centre first, then
    ring r at ``r * step`` holding :func:`ring_capacity` dots, evenly spaced from angle 0; the
    last ring holds what is left. The same for every n, in the units of ``step``."""
    offsets = [(0.0, 0.0)]
    ring = 1
    while len(offsets) < n:
        k = min(ring_capacity(ring), n - len(offsets))
        for i in range(k):
            angle = 2 * math.pi * i / k
            offsets.append((ring * step * math.cos(angle), ring * step * math.sin(angle)))
        ring += 1
    return offsets[:n]


def honeycomb_offsets(n: int, step: float) -> list[tuple[float, float]]:
    """The centre, then hexagonal rings of 6r dots ``r * step`` out: no dot hides another."""
    offsets = [(0.0, 0.0)]
    ring = 1
    while len(offsets) < n:
        for i in range(6 * ring):
            angle = 2 * math.pi * i / (6 * ring)
            offsets.append((ring * step * math.cos(angle), ring * step * math.sin(angle)))
        ring += 1
    return offsets[:n]


PACKINGS = {"ae-rings": packed_offsets, "honeycomb": honeycomb_offsets}


def uncoloured_style(look: Look, cls: str) -> tuple[str, str, float]:
    """(fill, ring colour, ring width) of an uncoloured dot of class ``cls`` (Q215); a fill of
    "none" is a ring only. A class with no clade (not sequenced) keeps ae's uncoloured ring; one
    that was sequenced has its own look, and a clade missing from the scheme is drawn as one whose
    clade is not defined (it is keyed apart, and counted by clade), so no dot's ink depends on
    which of the two the scheme gap came from."""
    if cls == NOT_SEQUENCED:
        return "none", look.uncoloured_edge, look.uncoloured_edge_width
    if cls in (CLADE_NOT_DEFINED, CLADE_NOT_IN_SCHEME):
        return (
            look.clade_not_defined_fill,
            look.clade_not_defined_edge,
            look.clade_not_defined_edge_width,
        )
    raise GeoRenderError(f"unknown uncoloured class {cls!r}: one of {list(UNCOLOURED_CLASSES)}")


def wrap_longitude(longitude: float, central: float) -> float:
    """Degrees east of the map's centre, in [-180, 180): a place west of the left edge is drawn
    at the right, never lost (ae drew it off the canvas)."""
    return (longitude - central + 180.0) % 360.0 - 180.0


def inward_shift(low: float, high: float, radius: float, limit: float) -> float:
    """How far to move a cluster whose dot centres span ``low``..``high`` so that every dot, of
    ``radius``, lies within -``limit``..``limit``: 0 when it already does. One shift for the whole
    cluster, so its packing is kept and it moves no further than the edge requires."""
    if high + radius > limit:
        return limit - radius - high
    if low - radius < -limit:
        return -limit + radius - low
    return 0.0


def _coastline(path: Path) -> list[Any]:
    return list(_read_coastline(str(Path(path).resolve())))


@functools.cache
def _read_coastline(path: str) -> tuple[Any, ...]:
    """Read once per process: every month of every subtype draws the same outline."""
    if not Path(path).is_file():
        raise GeoRenderError(f"coastline shapefile not found: {path}")
    from cartopy.io import shapereader

    geometries = list(shapereader.Reader(str(path)).geometries())
    if not geometries:
        raise GeoRenderError(f"coastline shapefile has no shapes: {path}")
    return tuple(geometries)


def _render_period(
    period: Mapping[str, Any],
    coordinates: Coordinates,
    shapes: list[Any],
    path: Path,
    look: Look,
    no_coordinates: Counter[str],
    moved_inside: Counter[str],
    placement: Placement | None = None,
) -> PeriodDrawn:
    import cartopy.crs as ccrs
    import matplotlib

    matplotlib.use("pdf")
    import matplotlib.pyplot as plt

    plate = ccrs.PlateCarree()
    # Dots are placed in the map's own coordinates (degrees from its centre), so a cluster is
    # packed in one piece and an edge cuts it rather than splitting it across the map.
    centred = ccrs.PlateCarree(central_longitude=look.central_longitude)
    height = look.width_points * look.aspect
    fig = plt.figure(figsize=(look.width_points / 72.0, height / 72.0))
    # figure points to degrees: the map fills the figure, as ae's does
    lon_per_point, lat_per_point = 360.0 / look.width_points, 180.0 / height
    try:
        # A GeoAxes: matplotlib's stubs type add_axes as plain Axes.
        ax: Any = fig.add_axes((0.0, 0.0, 1.0, 1.0), projection=centred)
        ax.spines["geo"].set_visible(False)
        ax.set_extent((-180.0, 180.0, -90.0, 90.0), crs=centred)
        ax.set_aspect("auto")  # ae's outline is 0.3 % taller than 2:1; fill the figure as it does
        ax.add_geometries(
            shapes, crs=plate, facecolor="none", edgecolor=look.outline_colour,
            linewidth=look.outline_width,
        )  # fmt: skip
        groups = _piles(period, coordinates, look, no_coordinates)
        lattice = placement is not None and placement.rule == LATTICE
        for group in groups:
            if group.shifted and not lattice:  # a lattice never hands out a cell the edge cuts
                moved_inside[group.name] += len(group.xs)
        kept = 0
        if lattice:
            assert placement is not None
            kept = _to_lattice(groups, placement, look)
        drawn = 0
        placed: list[PlacedDot] = []
        for group in groups:
            xs, ys, fills = group.xs, group.ys, group.fills
            ax.scatter(
                xs, ys, s=look.dot_diameter**2, c=fills, edgecolors=group.edges,
                linewidths=group.widths, transform=centred, zorder=3,
            )  # fmt: skip
            # the same dots in figure points, where a dot is a circle, for what hides what
            placed += [
                PlacedDot(group.name, group.order, x / lon_per_point, y / lat_per_point,
                          fill != "none")
                for x, y, fill in zip(xs, ys, fills, strict=True)
            ]  # fmt: skip
            drawn += len(xs)
        _title(fig, ax, period.get("title", period["period"]), look)
        # no wall-clock date in the PDF, as the trees: the same page must be the same bytes
        fig.savefig(path, metadata={"CreationDate": None, "Creator": "acmacs-f"})
    finally:
        plt.close(fig)
    if not path.is_file() or path.stat().st_size == 0:
        raise GeoRenderError(f"no map written: {path}")
    hidden = hiding(placed, look.dot_diameter / 2.0)
    record = None
    if placement is not None:
        record = {
            **placement.to_json(),
            "kept_by_cap": kept,
            "unreadable": hidden.mostly_covered,
            "invisible_locations": hidden.invisible_locations,
            **displacement(
                _dots(groups, look), {g.name: g.home[1] for g in groups},
                *_per_point(look), look.dot_diameter / 2.0,
            ),
        }  # fmt: skip
    return PeriodDrawn(drawn, hidden, record)


@dataclass
class _Pile:
    """One location's dots as its pile packs them, in degrees from the map's centre."""

    order: int
    name: str
    home: tuple[float, float]  # the location's point: (longitude from the centre, latitude)
    xs: list[float]
    ys: list[float]
    fills: list[str]
    edges: list[str]
    widths: list[float]
    shifted: bool  # moved inward so the map's edge cuts no dot


def _per_point(look: Look) -> tuple[float, float]:
    """Degrees per figure point, across and up: the map fills the figure, as ae's does."""
    return 360.0 / look.width_points, 180.0 / (look.width_points * look.aspect)


def _piles(
    period: Mapping[str, Any], coordinates: Coordinates, look: Look, no_coordinates: Counter[str]
) -> list[_Pile]:
    """Every location's dots packed around its own point, in the period's draw order."""
    if look.packing not in PACKINGS:
        raise GeoRenderError(f"unknown packing {look.packing!r}: one of {sorted(PACKINGS)}")
    pack = PACKINGS[look.packing]
    lon_per_point, lat_per_point = _per_point(look)
    out = []
    for order, location in enumerate(period["locations"]):
        dots = [p for p in location["points"] for _ in range(int(p["count"]))]
        where = coordinates(location["name"])
        if where is None:
            no_coordinates[location["name"]] += len(dots)
            continue
        x0 = wrap_longitude(where[0], look.central_longitude)
        xs, ys, fills, edges, widths = [], [], [], [], []
        for (dx, dy), point in zip(pack(len(dots), look.ring_step), dots, strict=True):
            xs.append(x0 + dx * lon_per_point)
            ys.append(where[1] + dy * lat_per_point)
            if "uncoloured" in point:
                fill, edge, width = uncoloured_style(look, point["uncoloured"])
            elif point["color"] == "transparent":  # no class: colours not joined
                fill, edge, width = uncoloured_style(look, NOT_SEQUENCED)
            else:
                fill, edge, width = point["color"], look.coloured_edge, look.coloured_edge_width
            fills.append(fill)
            edges.append(edge)
            widths.append(width)
        # the dot's outer edge: its fill and the outer half of its ring
        reach = look.dot_diameter / 2.0 + max(widths) / 2.0
        shift_x = inward_shift(min(xs), max(xs), reach * lon_per_point, 180.0)
        shift_y = inward_shift(min(ys), max(ys), reach * lat_per_point, 90.0)
        if shift_x or shift_y:
            xs = [x + shift_x for x in xs]
            ys = [y + shift_y for y in ys]
        out.append(
            _Pile(order, location["name"], (x0, where[1]), xs, ys, fills, edges, widths,
                  bool(shift_x or shift_y))
        )  # fmt: skip
    return out


def _dots(groups: list[_Pile], look: Look) -> list[Dot]:
    """Every dot in figure points, with its location's point, in draw order."""
    lon_per_point, lat_per_point = _per_point(look)
    return [
        Dot(g.name, x / lon_per_point, y / lat_per_point, g.home[0] / lon_per_point,
            g.home[1] / lat_per_point)
        for g in groups
        for x, y in zip(g.xs, g.ys, strict=True)
    ]  # fmt: skip


def _to_lattice(groups: list[_Pile], placement: Placement, look: Look) -> int:
    """Move every dot to its cell on the page's shared lattice, in place; returns how many
    dots a ``max_move`` cap kept in their piles."""
    assert placement.pitch is not None and placement.reserve_point is not None
    lon_per_point, lat_per_point = _per_point(look)
    half_w, half_h = look.width_points / 2.0, look.width_points * look.aspect / 2.0
    widest = max((w for g in groups for w in g.widths), default=0.0)
    reach = look.dot_diameter / 2.0 + widest / 2.0

    def inside(x: float, y: float) -> bool:
        return abs(x) + reach <= half_w and abs(y) + reach <= half_h

    positions, kept = lattice_positions(
        _dots(groups, look), placement.pitch, reserve_point=placement.reserve_point,
        max_move=placement.max_move, inside=inside,
    )  # fmt: skip
    at = iter(positions)
    for group in groups:
        moved = [next(at) for _ in group.xs]
        group.xs = [x * lon_per_point for x, _ in moved]
        group.ys = [y * lat_per_point for _, y in moved]
    return kept


def _title(fig: Any, ax: Any, title: str, look: Look) -> None:
    """The month, as ae places it: the top-left of its ink at ``title_inset`` from the map's
    top-left corner, whatever the font's side bearing and ascent."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    from matplotlib.transforms import offset_copy

    ink = TextPath((0, 0), title, size=look.title_size, prop=FontProperties()).get_extents()
    at = offset_copy(
        ax.transAxes, fig=fig, x=look.title_inset - ink.x0,
        y=-(look.title_inset + ink.y1), units="points",
    )  # fmt: skip
    ax.text(0.0, 1.0, title, transform=at, fontsize=look.title_size, ha="left", va="baseline")
