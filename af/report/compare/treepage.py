"""What a reader sees of a tree page's shape, measured on the drawn figure against shipped's.

The tree row's other checks compare leaves, order, clades and sections, and passed pages that
Sarah reviewed three times for the same faults (Q574): whitespace on the right, a tree that did
not fill its width, a long bare branch at the top. These measures read those faults off the two
figure PDFs (af's figure.pdf and the frozen shipped one the reference I7 names), so a page that
shows them fails its tree row:

- right margin: page width less the rightmost ink, by raster (the dash legend, the colour strip
  and the brackets all count: anything the reader sees);
- x extent: the drawn width of the tree's own branch strokes;
- tip depth p25: from the I7 leaf depths, each over the deepest drawn leaf, so how far across its
  width the tree's tips sit, whatever the page;
- bare top run: the longest stretch, across the tree, where only one or two branches cross the
  top band of rows: a long branch alone at the top.

Label text is not measured: its differences are expected (Sarah, 9 Dec 2026).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pdfminer.pdfinterp import PDFPageInterpreter, PDFResourceManager
from pdfminer.pdfpage import PDFPage

from af.util.artefacts import sha256_path

from . import pagedraw, pixels

# Rasterised for the right margin: 100 dpi is 0.72 pt a pixel, against a limit of points.
DPI = 100
# The tree's branches are drawn from the root at the left; the commonest stroke width among
# horizontal strokes starting in this share of the page width is the tree's own (the time-series
# ticks, which outnumber the branches on af's pages, start right of it).
TREE_STROKE_ZONE = 0.3
# A time-series grid line runs down at least this share of the tree's height.
PANEL_SPAN = 0.8
# The top band, as a share of the tree's height, and the crossings that make it bare.
TOP_BAND = 0.005
BARE_MAX = 2


# The tree row's checks these measures feed (run.tree_checks), in report order.
CHECKS = ("tree right margin (pt)", "tree fill x extent (frac)", "tree depth p25 (frac)",
          "tree top bare run (pt)")  # fmt: skip


class TreePageError(ValueError):
    """A figure the measures cannot read: not named, not found, or no tree drawn on it."""


class TreePageChanged(ValueError):
    """A figure whose bytes are not the ones its I7 recorded: never measured, always fatal."""


def figure_pdf(doc: dict[str, Any], i7: Path) -> Path:
    """The PDF an I7 tree document names, relative to the I7 file, checked against its sha256.

    A figure changed after its I7 was written would be measured as a different page, so a
    mismatch is fatal, never a pass (design rule 3)."""
    fig = doc.get("figure") or {}
    if not fig.get("pdf") or not fig.get("sha256"):
        raise TreePageError(f"{i7}: names no figure pdf and sha256")
    pdf = (i7.parent / fig["pdf"]).resolve()
    if not pdf.is_file():
        raise TreePageError(f"{i7}: figure {pdf} not found")
    if (found := sha256_path(pdf)) != fig["sha256"]:
        raise TreePageChanged(f"{pdf}: sha256 {found} is not the recorded {fig['sha256']}")
    return pdf


class _Strokes(pagedraw._Recorder):
    """Every horizontal stroked segment on the page, (width, x0, x1, y), and every vertical one,
    (width, x, y0, y1)."""

    def __init__(self, rsrc: PDFResourceManager) -> None:
        super().__init__(rsrc)
        self.horizontal: list[tuple[float, float, float, float]] = []
        self.vertical: list[tuple[float, float, float, float]] = []

    def paint_path(self, gs: Any, stroke: bool, fill: bool, evenodd: bool, path: Any) -> None:
        if stroke:
            assert self.ctm is not None, "pdfminer sets the transform before painting"
            a, b, c, d, e, f = self.ctm
            width = round(float(gs.linewidth), 4)
            cur: tuple[float, float] | None = None
            for seg in path:
                pts = list(zip(seg[1::2], seg[2::2], strict=False))
                if not pts:
                    continue
                x, y = pts[-1]
                here = (a * x + c * y + e, b * x + d * y + f)
                level = cur is not None and abs(cur[1] - here[1]) < 1e-3 and cur[0] != here[0]
                upright = cur is not None and abs(cur[0] - here[0]) < 1e-3 and cur[1] != here[1]
                if seg[0] == "l" and cur is not None and level:
                    lo, hi = sorted((cur[0], here[0]))
                    self.horizontal.append((width, lo, hi, here[1]))
                elif seg[0] == "l" and cur is not None and upright:
                    lo, hi = sorted((cur[1], here[1]))
                    self.vertical.append((width, here[0], lo, hi))
                cur = here
        super().paint_path(gs, stroke, fill, evenodd, path)


def _branches(pdf: Path) -> tuple[np.ndarray, float]:
    """The tree's horizontal branch strokes (x0, x1, y) and the page width."""
    rsrc = PDFResourceManager()
    device = _Strokes(rsrc)
    with pdf.open("rb") as handle:
        page = next(iter(PDFPage.get_pages(handle)))
        PDFPageInterpreter(rsrc, device).process_page(page)
    width = float(page.mediabox[2] - page.mediabox[0])
    left = [s[0] for s in device.horizontal if s[1] < TREE_STROKE_ZONE * width]
    if not left:
        raise TreePageError(f"{pdf}: no horizontal strokes in the left {TREE_STROKE_ZONE:.0%}")
    tree_width = Counter(left).most_common(1)[0][0]
    rows = np.array([(x0, x1, y) for w, x0, x1, y in device.horizontal if w == tree_width])
    # The time-series panel starts at its first grid line: a vertical running down most of the
    # tree, right of where its branches mostly end (a connector that long is near the root, at
    # the left). Strokes right of it, section rules and row ticks, are not the tree's, even where
    # af draws a small tree's branches at the rules' width.
    top, bottom = float(rows[:, 2].max()), float(rows[:, 2].min())
    mid = float(np.median(rows[:, 1]))
    grid = [x for _, x, y0, y1 in device.vertical
            if x > mid and y1 - y0 >= PANEL_SPAN * (top - bottom)]  # fmt: skip
    if not grid:
        raise TreePageError(f"{pdf}: no time-series panel: no vertical line spans the tree")
    rows = rows[rows[:, 1] <= min(grid)]
    return rows, width


def _bare_top_run(rows: np.ndarray) -> float:
    """The longest run, in 1 pt steps across the tree, crossed by 1 to BARE_MAX branches in the
    top band: a line alone at the top, whether before the first leaves or after them."""
    top, bottom = float(rows[:, 2].max()), float(rows[:, 2].min())
    band = rows[rows[:, 2] >= top - TOP_BAND * (top - bottom)]
    best = run = 0
    for x in np.arange(rows[:, 0].min(), rows[:, 1].max(), 1.0):
        crossing = int(((band[:, 0] <= x) & (band[:, 1] > x)).sum())
        run = run + 1 if 1 <= crossing <= BARE_MAX else 0
        best = max(best, run)
    return float(best)


def _right_margin(pdf: Path, width: float) -> float:
    ink = pixels.rasterise(pdf, 1, DPI).min(axis=2) < 255 - pixels.THRESHOLD
    columns = np.nonzero(ink.any(axis=0))[0]
    if columns.size == 0:
        raise TreePageError(f"{pdf}: no ink")
    return width - (int(columns.max()) + 1) * 72.0 / DPI


def _tip_depth_p25(leaves: Sequence[dict[str, Any]]) -> float:
    """The 25th percentile of the drawn leaves' depths, each over the deepest drawn leaf."""
    depths = sorted(
        float(x["depth"]) for x in leaves if x.get("shown") and x.get("depth") is not None
    )
    if not depths or depths[-1] <= 0:
        return float("nan")
    return depths[int(0.25 * (len(depths) - 1))] / depths[-1]


def page_shape(doc: dict[str, Any], pdf: Path) -> dict[str, float]:
    """The four measures of one tree figure."""
    rows, width = _branches(pdf)
    return {
        "page_width": width,
        "right_margin": _right_margin(pdf, width),
        "x_extent": float(rows[:, 1].max() - rows[:, 0].min()),
        "tip_depth_p25": _tip_depth_p25(doc["tree"]["leaves"]),
        "bare_top_run": _bare_top_run(rows),
    }


def compare(
    ref_doc: dict[str, Any], ref_i7: Path, new_doc: dict[str, Any], new_i7: Path
) -> dict[str, Any]:
    """Both pages' measures and the differences the tree row checks."""
    ref = page_shape(ref_doc, figure_pdf(ref_doc, ref_i7))
    new = page_shape(new_doc, figure_pdf(new_doc, new_i7))
    return {
        "tested": True,
        "ref": ref,
        "new": new,
        "right_margin_diff": abs(new["right_margin"] - ref["right_margin"]),
        "x_extent_rel_diff": abs(new["x_extent"] / ref["x_extent"] - 1.0),
        "tip_depth_p25_diff": abs(new["tip_depth_p25"] - ref["tip_depth_p25"]),
        "bare_top_run_excess": new["bare_top_run"] - ref["bare_top_run"],
    }


def measure(
    ref_doc: dict[str, Any], ref_i7: Path, new_doc: dict[str, Any], new_i7: Path
) -> dict[str, Any]:
    """:func:`compare`, or "not tested" with the reason when a figure cannot be read. A figure
    changed since its I7 was written raises (:class:`TreePageChanged`)."""
    try:
        return compare(ref_doc, ref_i7, new_doc, new_i7)
    except TreePageError as error:
        return {"tested": False, "why": str(error)}
