"""The printed page compared as drawing: what was painted, in which colours and line widths.

The text checks (``pagetext``) see captions, legends and counts. They cannot see a geographic
map's dot colours, a new antigen's bold outline, or a tree drawn wider than the shipped one.
Those are differences in the page's drawing instructions, so this module reads the drawing:
pdfminer.six interprets each page (graphics-state stack, transforms, embedded form XObjects,
which is how matplotlib draws every map marker) and reports every painted path. Q471 (Sarah,
6 Dec 2026) chose pdfminer.six for this.

Two checks fail on any difference, without tolerance, as the text checks do:

- **Fill colours**: per colour (as 8-bit RGB), how many shapes were filled with it. A clade
  drawn in another colour, or 138 more grey points, is a difference on both or one side.
- **Stroke widths**: per width as drawn on the page (to 0.01 pt), how many shapes were stroked
  with it. New-antigen outlines show as a width only one side draws.

A shape is a subpath that draws something: ae paints many points in one fill operation,
matplotlib one per operation, so counting operations would compare the producers rather than
the pages. A subpath that is only a moveto paints nothing and is not a shape: ae ends each of
its egg markers with one (measured on a shipped page, 7 Dec 2026: 1,439 operations written
"m c c h m", one curve and a stray moveto), which counted every egg twice. pdfminer
already scales a line width by the transform current when it is set (``do_w``), which is
right for both producers: neither changes the transform between setting a width and stroking.

**Transparency and forms**, two things pdfminer.six does not do and the page does: an
ExtGState's fill and stroke alpha (``ca``, ``CA``; its ``gs`` operator is a TODO), and a form
XObject inheriting the graphics state where it is drawn (it starts each from a fresh state). ae
paints its open markers with a fill of alpha 0 and the fill colour left at its default black
(``/ca 0 /CA 1``: the outline is drawn, the inside is not). Read without the alpha, a shipped
TC1 page showed 631 black-filled points, of which 127 are dark where drawn (300 dpi); the alpha
alone removes all 631, the form state alone none on that page (7 Dec 2026). So ``_Interpreter``
applies both: a fill or stroke of alpha 0 paints nothing and is not counted, a partial alpha is
counted with it (``"#cccccc at alpha 0.50"``), and a colour the reader cannot determine (a
pattern, a colour space it does not know) is ``"unknown"``, never a guessed one.

Each difference is an item (``"#cccccc x138"``), so a signed ``[[expected]]`` row can excuse
exactly it. Text is not read here; filled and stroked glyphs are text, not drawing.

**Labels drawn as outlines** are text too, painted as paths: af draws every map label that way
(matplotlib, for the white halo), and ae drew the Sep 2026 round's map labels that way, the
other rounds' as text. Counted as shapes, each af label read as about a dozen black shapes only
in af (1,066 on one TC1 page). Measured on every page of TC1 and Sep, both sides (7 Dec 2026):
each such label is two operations of 10-19 subpaths no taller than 12 pt, a white halo stroke
and a black glyph fill; nothing else falls in that band but two coloured tree-page shapes. So
an operation of ``LABEL_SUBPATHS`` subpaths no taller than ``LABEL_HEIGHT`` pt, inked only in
black fill and white or black stroke, is a label, not shapes: its black fill without a stroke
counts one label, and its halo nothing. The labels per page are compared like against like:
when both sides draw some as outlines the counts must be equal (a label one side drew and the
other did not); when only one side does, the other drew its labels as text, and the count is
reported, not gated -- the declared gap, which ``pagetext`` covers by comparing the shipped
page's words with the labels in af's own map records.

The drawn extent (the box holding every painted path, leaving out unstroked white fills,
which are page and panel backgrounds) is reported, not gated: two drawings
of the same tree differ by fractions of a point, and no exact rule separates that from a
wrong layout. The extent gives the whitespace and a long branch as numbers.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pdfminer.pdfdevice import PDFDevice
from pdfminer.pdfinterp import PDFGraphicState, PDFPageInterpreter, PDFResourceManager
from pdfminer.pdfpage import PDFPage
from pdfminer.pdftypes import dict_value, resolve1
from pdfminer.psparser import literal_name

FILLS_REF = "fill colours only in reference"
FILLS_NEW = "fill colours only in new"
STROKES_REF = "stroke widths only in reference"
STROKES_NEW = "stroke widths only in new"
LABELS = "labels drawn as outlines differ"
EXTENT = "drawn extent moved, pt (not gated)"
DRAW_CHECKS = (FILLS_REF, FILLS_NEW, STROKES_REF, STROKES_NEW, LABELS, EXTENT)
WHITE = "#ffffff"
BLACK = "#000000"
LABEL_SUBPATHS = (3, 29)
"""Subpaths of one label drawn as outlines (its glyphs' contours): 10-19 measured."""
LABEL_HEIGHT = 12.0
"""pt: the tallest label drawn as outlines (6-8.5 measured); ae's many-point operations span
the map (216 pt and up)."""
ONE_SIDED_LABELS = (
    "only one side draws labels as outlines (the other draws them as text): reported, not "
    "gated; pagetext compares the shipped words with af's map records"
)
WIDTH_STEP = 0.01  # pt: well below any width a reader can tell apart, above float noise
UNKNOWN = "unknown"
"""The fill colour of a shape whose colour the reader cannot determine."""


@dataclass
class Drawing:
    """What one page paints: shapes per fill colour, paths per stroke width, and the extent."""

    fills: Counter[str]
    strokes: Counter[str]
    extent: tuple[float, float, float, float] | None
    labels: int = 0
    """Labels drawn as outlines (see the module): not in ``fills`` or ``strokes``."""
    transparent: int = 0
    """Shapes painted with alpha 0 (fill and stroke): nothing on the page, so not counted."""


class _State(PDFGraphicState):
    """pdfminer's graphics state, with the ExtGState alphas it does not keep."""

    def __init__(self) -> None:
        super().__init__()
        self.fill_alpha = 1.0
        self.stroke_alpha = 1.0

    def copy(self) -> _State:
        obj = _State()
        obj.__dict__.update(self.__dict__)
        return obj


class _Interpreter(PDFPageInterpreter):
    """pdfminer's interpreter, applying ExtGState alphas and handing a form XObject the state
    it is drawn in (see the module)."""

    inherited: _State | None = None

    def init_resources(self, resources: dict[object, object]) -> None:
        super().init_resources(resources)
        found = dict_value(resources).get("ExtGState") if resources else None
        self.extgstate = {str(k): v for k, v in dict_value(found).items()} if found else {}

    def init_state(self, ctm: Any) -> None:
        super().init_state(ctm)
        self.graphicstate = self.inherited.copy() if self.inherited is not None else _State()

    def subinterp(self) -> PDFPageInterpreter:
        interp = super().subinterp()
        assert isinstance(interp, _Interpreter) and isinstance(self.graphicstate, _State)
        interp.inherited = self.graphicstate
        return interp

    def do_gs(self, name: Any) -> None:
        params = dict_value(resolve1(self.extgstate.get(literal_name(name))))
        state = self.graphicstate
        assert isinstance(state, _State)
        if "ca" in params:
            state.fill_alpha = float(resolve1(params["ca"]))
        if "CA" in params:
            state.stroke_alpha = float(resolve1(params["CA"]))
        if "LW" in params:
            state.linewidth = float(resolve1(params["LW"]))


def colour(value: Any) -> str | None:
    """A paint colour as ``#rrggbb``; None for a pattern or a colour space this cannot place.

    Grey, RGB and CMYK all arrive as numbers in [0, 1]. Rounding to 8 bits makes ae's
    six-digit and matplotlib's ten-digit writing of the same colour equal."""
    if isinstance(value, (int, float)):
        value = (value,)
    if not isinstance(value, (tuple, list)) or not all(isinstance(v, (int, float)) for v in value):
        return None
    if len(value) == 1:
        rgb = (value[0],) * 3
    elif len(value) == 3:
        rgb = tuple(value)
    elif len(value) == 4:
        c, m, y, k = value
        rgb = ((1 - c) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k))
    else:
        return None
    return "#" + "".join(f"{round(min(max(v, 0.0), 1.0) * 255):02x}" for v in rgb)


DRAWING = frozenset("lcvyh")
"""Path operators that draw: lines, curves and closepath (pdfminer writes ``re`` as m l l l h)."""


def drawn_subpaths(path: Sequence[tuple[Any, ...]]) -> int:
    """The subpaths of ``path`` that draw something. A subpath starts at a moveto (or at the
    first segment, if a path opens without one); one that is only a moveto paints nothing."""
    count, drawing = 0, False
    for segment in path:
        if segment[0] == "m":
            count += drawing
            drawing = False
        elif segment[0] in DRAWING:
            drawing = True
    return count + drawing


def _alpha(key: str, alpha: float) -> str:
    """A fill or stroke key, with its alpha when the ink is not opaque."""
    return key if alpha >= 1 else f"{key} at alpha {alpha:.2f}"


def _label(shapes: int, height: float, filled: str | None, stroked: str | None) -> bool:
    """Whether one paint operation is a label drawn as outlines (see the module)."""
    return (
        LABEL_SUBPATHS[0] <= shapes <= LABEL_SUBPATHS[1]
        and height <= LABEL_HEIGHT
        and filled in (None, BLACK)
        and stroked in (None, WHITE, BLACK)
        and (filled, stroked) != (None, None)
    )


class _Recorder(PDFDevice):
    """A device that keeps painted paths only: no text layout, which is the slow part."""

    def __init__(self, rsrcmgr: PDFResourceManager) -> None:
        super().__init__(rsrcmgr)
        self.fills: Counter[str] = Counter()
        self.strokes: Counter[str] = Counter()
        self.box: list[float] | None = None
        self.labels = 0
        self.transparent = 0

    def paint_path(
        self,
        graphicstate: PDFGraphicState,
        stroke: bool,
        fill: bool,
        evenodd: bool,
        path: Sequence[tuple[Any, ...]],
    ) -> None:
        assert self.ctm is not None, "pdfminer sets the transform before painting"
        a, b, c, d, e, f = self.ctm
        points = [
            (a * x + c * y + e, b * x + d * y + f)
            for segment in path
            for x, y in zip(segment[1::2], segment[2::2], strict=False)
        ]
        if not points:
            return
        shapes = drawn_subpaths(path)
        if not shapes:
            return  # only movetos: nothing is painted
        fill_alpha = getattr(graphicstate, "fill_alpha", 1.0)
        stroke_alpha = getattr(graphicstate, "stroke_alpha", 1.0)
        fill, stroke = fill and fill_alpha > 0, stroke and stroke_alpha > 0
        if not fill and not stroke:
            self.transparent += shapes
            return
        filled = _alpha(colour(graphicstate.ncolor) or UNKNOWN, fill_alpha) if fill else None
        ys = [p[1] for p in points]
        if _label(
            shapes, max(ys) - min(ys), filled, colour(graphicstate.scolor) if stroke else None
        ):
            self.labels += filled == BLACK and not stroke  # the glyphs; the halo is not counted
            self._extend(points)
            return
        if filled is not None:
            self.fills[filled] += shapes
        if stroke:
            width = round(graphicstate.linewidth / WIDTH_STEP) * WIDTH_STEP
            self.strokes[_alpha(f"{width:.2f}", stroke_alpha)] += shapes
        if not stroke and filled == WHITE:
            return  # a background: counted as a fill, but no part of what was drawn
        self._extend(points)

    def _extend(self, points: list[tuple[float, float]]) -> None:
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        box = [min(xs), min(ys), max(xs), max(ys)]
        if self.box is None:
            self.box = box
        else:
            self.box = [min(self.box[0], box[0]), min(self.box[1], box[1]),
                        max(self.box[2], box[2]), max(self.box[3], box[3])]  # fmt: skip


def read_drawing(pdf: Path, page: int) -> Drawing:
    """Everything page ``page`` (1-based) of ``pdf`` paints, through pdfminer's interpreter."""
    rsrcmgr = PDFResourceManager()
    device = _Recorder(rsrcmgr)
    interpreter = _Interpreter(rsrcmgr, device)
    with pdf.open("rb") as handle:
        for n, pdf_page in enumerate(PDFPage.get_pages(handle), start=1):
            if n == page:
                interpreter.process_page(pdf_page)
                box = device.box
                extent = None if box is None else (box[0], box[1], box[2], box[3])
                return Drawing(
                    device.fills, device.strokes, extent, device.labels, device.transparent
                )
    raise ValueError(f"{pdf}: no page {page}")


def read_drawings(pdf: Path) -> list[Drawing]:
    """Every page's drawing, reading the file once (page order, first page first)."""
    rsrcmgr = PDFResourceManager()
    drawings: list[Drawing] = []
    with pdf.open("rb") as handle:
        for pdf_page in PDFPage.get_pages(handle):
            device = _Recorder(rsrcmgr)
            _Interpreter(rsrcmgr, device).process_page(pdf_page)
            box = device.box
            extent = None if box is None else (box[0], box[1], box[2], box[3])
            drawings.append(
                Drawing(device.fills, device.strokes, extent, device.labels, device.transparent)
            )
    if not drawings:
        raise ValueError(f"{pdf}: no pages")
    return drawings


def _items(diff: Counter[str]) -> list[str]:
    return [f"{key} x{count}" for key, count in sorted(diff.items())]


def _listed(name: str, items: list[str]) -> dict[str, Any]:
    return {"check": name, "value": float(len(items)), "limit": 0, "ok": not items,
            "items": items}  # fmt: skip


def _side_counts(
    check: dict[str, Any], diff: Counter[str], new: Counter[str], ref: Counter[str]
) -> dict[str, Any]:
    """``check`` with both pages' whole counts for each key that differs: an item is only the
    excess ("#cccccc x138 only in reference" can be 18,631 against 18,493, not a colour one
    page lacks), so a reader sees what it measures. The items stay as they are: a signed
    ``[[expected]]`` row matches them."""
    check["counts"] = {key: {"reference": ref[key], "new": new[key]} for key in sorted(diff)}
    return check


def extent_moved(new: Drawing, ref: Drawing) -> float:
    """The furthest any edge of the drawn extent moved, in pt; NaN when one side paints nothing."""
    if new.extent is None or ref.extent is None:
        return math.nan if new.extent is not ref.extent else 0.0
    return max(abs(n - r) for n, r in zip(new.extent, ref.extent, strict=True))


def compare_labels(new: int, ref: int) -> dict[str, Any]:
    """Labels drawn as outlines, like against like: gated when both sides (or neither) draw
    them so; reported with the declared gap when only one side does."""
    items = [] if new == ref else [f"new {new}", f"reference {ref}"]
    check: dict[str, Any] = {"check": LABELS, "value": float(abs(new - ref)), "limit": 0,
                             "items": items}  # fmt: skip
    if (new > 0) != (ref > 0):
        return {**check, "limit": None, "ok": None, "declared": ONE_SIDED_LABELS}
    return {**check, "ok": new == ref}


def compare_drawings(new: Drawing, ref: Drawing) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The drawing checks for one page pair, and the detail a reader needs to see why."""
    moved = extent_moved(new, ref)
    checks = [
        *(
            _side_counts(_listed(name, _items(diff)), diff, a, b)
            for name, diff, a, b in (
                (FILLS_REF, ref.fills - new.fills, new.fills, ref.fills),
                (FILLS_NEW, new.fills - ref.fills, new.fills, ref.fills),
                (STROKES_REF, ref.strokes - new.strokes, new.strokes, ref.strokes),
                (STROKES_NEW, new.strokes - ref.strokes, new.strokes, ref.strokes),
            )
        ),
        compare_labels(new.labels, ref.labels),
        {"check": EXTENT, "value": moved, "limit": None, "ok": None},
    ]
    detail = {"extent_new": new.extent, "extent_reference": ref.extent,
              "labels_new": new.labels, "labels_reference": ref.labels,
              "transparent_new": new.transparent,
              "transparent_reference": ref.transparent}  # fmt: skip
    return checks, detail
