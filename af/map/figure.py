"""An af map figure from a chart, for any caller: the points, the styled scene, and a drawing.

This is the consumer entry point for drawing a chart the way af's report maps are drawn,
outside :mod:`af.map.build` (which adds a round's config, curation and orientation on top):

1. colours, optional: :class:`af.map.colouring.StoreColours` ``.for_chart(chart, scheme)`` gives
   the clade colouring of the reports (call :func:`af.serology.update.require_current` on the
   store first, as the build does);
2. :func:`chart_scene` turns the chart, a layout and those colours into a
   :class:`~af.map.style.Scene`;
3. :func:`frame_around` gives a square frame over the shown points (the build chooses frames by
   its own rules; this is the simple one);
4. :func:`draw_axes` draws the scene on a matplotlib Axes. It is the same code that draws the
   report PDF (:func:`af.map.render.draw_pdf` calls it), so a panel is the report page scaled,
   not a lookalike.

Also public: :func:`marker_for_passage`, a point's marker shape from its passage, for a caller
that builds points itself (:func:`chart_scene` already sets every point's ``marker``); and the
types those calls take, re-exported here so a caller pins to this module alone: ``Look`` and
``DEFAULT_LOOK`` (page sizes, fonts, line widths), ``ColourScheme`` and ``ColourRow`` (the
map's legend rows), ``ChartColours`` (what ``StoreColours.for_chart`` returns; imported only
when asked for, so drawing with your own colours does not load the stores), ``Scene``, ``Window``
and ``Frame``; and, for a legend drawn like the report's, the marker paths ``egg_path`` and
``ugly_egg_path`` and the colours ``GREY`` (an antigen with no colour), ``GREY_WINDOW`` (one
the map's window greys) and ``SERUM_OUTLINE``; and
``PointStyle``, one point's fill, outline and opacity for :func:`draw_axes`.

Displayed coordinates grow upwards, as in R (Q105): pass a chart's layout as stored, and the map
looks as R draws it.

Everything else in af.map is the build's own machinery; pin only to the names above.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from af.chart.merge import reference_antigens
from af.chart.model import Chart
from af.map.render import (
    DEFAULT_LOOK,
    GREY,
    GREY_WINDOW,
    SERUM_OUTLINE,
    Look,
    PointStyle,
    egg_path,
    ugly_egg_path,
)
from af.map.style import (
    SERUM_NOT_RESOLVED,
    ColourRow,
    ColourScheme,
    Marker,
    PointIn,
    Scene,
    SequenceLink,
    Window,
    style_points,
)
from af.map.vaccines import marker_for, passage_class
from af.map.viewport import Frame

if TYPE_CHECKING:
    from af.map.colouring import ChartColours
    from af.map.labels import Placed


__all__ = [
    "DEFAULT_LOOK",
    "GREY",
    "GREY_WINDOW",
    "SERUM_OUTLINE",
    "ChartColours",
    "ColourRow",
    "ColourScheme",
    "FigureError",
    "Frame",
    "Look",
    "PointStyle",
    "Scene",
    "Window",
    "chart_points",
    "reference_flags",
    "chart_scene",
    "draw_axes",
    "frame_around",
    "egg_path",
    "marker_for_passage",
    "ugly_egg_path",
]


def __getattr__(name: str) -> Any:
    """``ChartColours`` on first use: af.map.colouring loads the stores, which a caller drawing
    with its own colours never needs."""
    if name == "ChartColours":
        from af.map.colouring import ChartColours

        return ChartColours
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class FigureError(ValueError):
    """A figure cannot be drawn as asked: a layout of the wrong shape, a non-square Axes."""


def parse_date(text: str) -> dt.date | None:
    """An isolation date, parsed. Never inferred from anything else (design rule 7)."""
    try:
        return dt.date.fromisoformat(text[:10])
    except (ValueError, TypeError):
        return None


def marker_for_passage(kind: str, passage: str, reassortant: str = "") -> Marker:
    """The marker shape af draws for a point (public): ``kind`` is "antigen" or "serum",
    ``passage`` and ``reassortant`` as the chart records them. Egg-grown antigens are eggs and
    egg-grown sera ugly eggs; every other antigen is a circle, every other serum a box.

    Supported for callers: the same rule :func:`chart_scene` applies, decided in one place
    (:func:`af.map.vaccines.marker_for`).
    """
    if kind not in ("antigen", "serum"):
        raise FigureError(f"marker_for_passage: kind {kind!r} is not 'antigen' or 'serum'")
    return marker_for(kind, passage_class(passage, reassortant))


def reference_flags(chart: Chart) -> list[bool]:
    """Which antigens are reference antigens: the chart's own flags ("T" "R") where it carries
    any, else ae's rule (:func:`af.chart.merge.reference_antigens`).

    af's chain charts record no flag, and reading only the flag left every chain map with no
    reference antigen, so the draw order and the unpainted warning's count treated them all as
    test antigens. Hence the fallback.

    The flag branch is taken only where an antigen actually carries ``T.R``, not merely a ``T``:
    "T" is the semantic-attribute dict, and clades live in it too (``T = {"C": [...]}``). Asking
    whether the dict is present read every clade-bearing chart as one that records the flags, so
    all of them reported no reference antigen at all — measured on four charts, af's own Feb
    one-step h1-cdc and AD's shipped Feb h1-cdc alike: 6,240 of 6,505 antigens with a ``T``
    holding only ``C``, no ``R`` anywhere, against 276 reference antigens by ae's rule.
    """
    if any((a.extra.get("T") or {}).get("R") for a in chart.antigens):
        return [bool((a.extra.get("T") or {}).get("R")) for a in chart.antigens]
    flagged = set(reference_antigens(chart))
    return [i in flagged for i in range(chart.n_antigens)]


def chart_points(
    chart: Chart,
    xy: NDArray[np.float64],
    *,
    labels: Sequence[frozenset[str]] | None = None,
    sequenced: Sequence[bool] | None = None,
    hidden: Mapping[int, str] | None = None,
    sequences: Sequence[SequenceLink] | None = None,
    column_bases: Sequence[float] | None = None,
    dot_states: Sequence[str] | None = None,
) -> list[PointIn]:
    """One :class:`PointIn` per antigen then serum, ids "ag<i>" / "sr<j>".

    ``xy`` is the displayed layout (antigens then sera, NaN rows for points with no
    coordinates). ``labels`` are each antigen's colour labels (from
    :class:`~af.map.colouring.ChartColours` or a stand-in chart); none means unpainted.
    ``hidden`` names the rule that hides an antigen. ``sequences`` are each antigen's
    :class:`~af.map.style.SequenceLink` from the colouring join; none means no join was made.
    A serum is never a preparation the join resolves, so each says so.
    ``dot_states`` are each antigen's clade-evidence state (``DotStyle.state``): an antigen with
    a sequence that is not counted sequenced records it as its ``unsequenced_why``.

    ``column_bases``: one base per serum, the bases the map was optimised with
    (``Chart.column_bases`` for the drawn projection, so a forced override is included). They are
    recorded on the sera for the comparison, which gates on them per serum. None leaves them
    unrecorded rather than guessing: a base computed here from the chart alone would miss a
    projection's forced override, and a wrong base is worse than an absent one.
    """
    n = chart.n_antigens + chart.n_sera
    if xy.ndim != 2 or xy.shape[0] != n:
        raise FigureError(f"layout has shape {xy.shape} for {n} points")
    if column_bases is not None and len(column_bases) != chart.n_sera:
        raise FigureError(f"{len(column_bases)} column bases for {chart.n_sera} sera")
    labels = labels if labels is not None else [frozenset()] * chart.n_antigens
    if dot_states is not None and len(dot_states) != chart.n_antigens:
        raise FigureError(f"{len(dot_states)} dot states for {chart.n_antigens} antigens")
    if sequenced is None:
        sequenced = [bool(a.extra.get("A")) for a in chart.antigens]
    hidden = hidden or {}
    reference = reference_flags(chart)
    points: list[PointIn] = []
    for i, a in enumerate(chart.antigens):
        ok = bool(np.isfinite(xy[i]).all())
        points.append(
            PointIn(
                f"ag{i}",
                a.name,
                "antigen",
                (float(xy[i, 0]), float(xy[i, 1])) if ok else None,
                labels[i],
                parse_date(a.date),
                passage_class(a.passage, a.reassortant),
                reference[i],
                sequenced=sequenced[i],
                hide=hidden.get(i),
                passage=a.passage,
                sequence=sequences[i] if sequences is not None else None,
                unsequenced_why=_unsequenced_why(i, sequenced, sequences, dot_states),
                marker=marker_for("antigen", passage_class(a.passage, a.reassortant)),
            )
        )
    for j, s in enumerate(chart.sera):
        k = chart.n_antigens + j
        ok = bool(np.isfinite(xy[k]).all())
        points.append(
            PointIn(
                f"sr{j}",
                s.name,
                "serum",
                (float(xy[k, 0]), float(xy[k, 1])) if ok else None,
                passage_class=passage_class(s.passage, s.reassortant),
                serum_id=s.serum_id,
                marker=marker_for("serum", passage_class(s.passage, s.reassortant)),
                passage=s.passage,
                sequence=SequenceLink.none(SERUM_NOT_RESOLVED),
                column_base=None if column_bases is None else float(column_bases[j]),
            )
        )
    return points


def unparsed_passages(points: list[PointIn]) -> dict[str, int]:
    """How many of a map's points carry a passage af could not read, split by which it is.

    A point whose passage af never parsed can be neither coloured by passage nor paired with a
    serology row, so it is counted rather than left to be noticed on a page (design rule 1).
    Two causes, kept apart because only one is a gap in af: ``no_passage`` is a point with
    nothing recorded, and ``unreadable`` is a string af holds and did not classify.

    A count only: nothing here classifies a passage or changes what is drawn. It reports the
    classifier the map actually uses (:func:`af.map.vaccines.passage_class`), which is not the
    rule-driven one the stored tables record — 9 antigens of 75,085 differed over the December
    charts (00-v40, 8 December 2026: measure and count, do not reclassify before TC1).
    """
    counts = {"points": len(points), "no_passage": 0, "unreadable": 0, "hidden": 0}
    for p in points:
        if p.passage_class is not None:
            continue
        if (p.passage or "").strip():
            counts["unreadable"] += 1
        else:
            counts["no_passage"] += 1
        if p.hide is not None:
            counts["hidden"] += 1
    return counts


def _unsequenced_why(
    i: int,
    sequenced: Sequence[bool],
    sequences: Sequence[SequenceLink] | None,
    dot_states: Sequence[str] | None,
) -> str | None:
    """Why antigen ``i`` counts as unsequenced although the join found its sequence: the clade
    evidence's state. None for every other antigen, whose ``sequence_why`` already says why."""
    if sequences is None or dot_states is None or sequenced[i]:
        return None
    if sequences[i].epi_isl is None:
        return None
    return dot_states[i] or None


def chart_scene(
    chart: Chart,
    xy: NDArray[np.float64],
    colours: ChartColours,
    *,
    title: str,
    window: Window | None = None,
    vaccines: Mapping[str, str] | None = None,
) -> Scene:
    """The styled scene for a chart drawn at ``xy`` with ``colours``: the report maps' colours,
    greying (``window``; default: nothing greyed) and vaccine marks (point id -> label)."""
    points = chart_points(
        chart, xy, labels=colours.labels, sequenced=colours.sequenced,
        sequences=colours.sequences or None,
        dot_states=[d.state for d in colours.styles] if colours.styles else None,
    )  # fmt: skip
    return style_points(
        points,
        colours.scheme,
        window or Window("all", None),
        title=title,
        vaccines=dict(vaccines or {}),
    )


def frame_around(
    scene: Scene, *, margin: float = 1.0, size: float | None = None, square: bool = True
) -> Frame:
    """A square frame over every shown point, ``margin`` map units beyond them; or of a fixed
    ``size`` (the report maps' frame per subtype), centred on them. ``square=False`` fits the
    points' own extent instead, width and height separately (``size`` then does not apply)."""
    xy = np.array([p.xy for p in scene.points if p.shown and p.xy is not None], dtype=float)
    if len(xy) == 0:
        raise FigureError("no shown point has coordinates: nothing to frame")
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    if not square:
        if size is not None:
            raise FigureError("frame_around: size= is for a square frame")
        w, h = (hi - lo) + 2 * margin
        return Frame(float(lo[0] - margin), float(hi[1] + margin), float(w), float(h))
    side = float(size) if size is not None else float((hi - lo).max()) + 2 * margin
    centre = (lo + hi) / 2
    return Frame(float(centre[0] - side / 2), float(centre[1] + side / 2), side)  # top-left


def draw_axes(
    ax: Any,
    scene: Scene,
    frame: Frame,
    *,
    labels: Mapping[str, Placed] | None = None,
    look: Look | None = None,
    legend: bool = True,
    title: bool = True,
    styles: Mapping[str, PointStyle] | None = None,
) -> tuple[str, ...]:
    """Draw ``scene`` inside ``frame`` on a matplotlib Axes, exactly as the report PDF draws it.

    The Axes must have the frame's shape on the figure (square for a square frame): a stretched
    panel would misrepresent distances. Marker sizes, grid and legend box are fractions of the
    Axes' width; text sizes and line widths are the report page's, scaled by the Axes' width
    over the page's (``look.page_points``), so a panel is the report page shrunk. ``legend``
    and ``title`` can be left off for small panels; nothing else differs from the PDF.

    Opt-in, for figures in another style: ``look`` (:class:`Look`) sets every point's opacity and
    the grid colour; ``styles`` overrides single points by id (:class:`PointStyle`: fill, outline
    colour and width, opacity). Without them the drawing is the report's.

    Returns the ids of shown points outside the frame, which the Axes clips, so a caller can
    mark where they went (an arrowhead at the edge, say).
    """
    from af.map.render import draw_scene

    look = look or DEFAULT_LOOK
    fig = ax.get_figure()
    box = ax.get_position()
    w_in, h_in = box.width * fig.get_figwidth(), box.height * fig.get_figheight()
    if abs(h_in - w_in * frame.aspect) > 1e-3 * max(w_in, h_in):
        shape = "square" if frame.height is None else f"{frame.size:g} x {frame.tall:g} map units"
        raise FigureError(
            f"the Axes is {w_in:.3f} x {h_in:.3f} in: a map panel must have its frame's shape "
            f"({shape}), or distances would be stretched"
        )
    scale = w_in * 72.0 / look.page_points
    return draw_scene(
        ax, scene, frame, labels or {}, look, scale=scale, legend=legend, title=title, styles=styles
    )
