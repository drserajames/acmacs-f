"""Select the antigens that lie inside a polygon, for the hand moves (Sarah, Q695).

Why: a hand move that names its points by designation is a coordinate dump of one round. A move
that selects "the antigens in this part of the map" re-selects on the next, slightly different,
map and so reproduces for a similar but not identical map. That a region catches a slightly
different set there is the general rule working, not an error.

THE FRAME. A polygon is stated in THIS MAP'S OWN DRAWN FRAME: y up, after the map is oriented to
the round named by ``reference`` and turned by the rotations named in ``frame_rotations``. It is
not AD's viewport frame: AD's ``slot.path`` and ``to=`` numbers are viewport-relative and change
meaning after a ``plot()``, so they must be re-read here, in this frame, before they are used.
The record carries that sentence beside the vertices so that a pasted AD number is visible.

THE BOUNDARY CONVENTION (so that a vertex or an edge is decided the same on every run and
machine): an even-odd ray cast to +x with half-open edges. An edge counts for a point when exactly
one of its ends has ``y <= point.y``. A point is inside when the number of edges whose crossing
lies strictly to its right is odd. A point on a left or lower edge is therefore inside, and one
on a right or upper edge is outside; the same holds for a vertex. No tolerance is used.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

#: What a polygon may pick from.
SELECTS = ("antigens", "sera", "both")

#: What a region's vertices are, written beside them in every record.
FRAME_TEXT = (
    "this map drawn (y up, after orientation to the reference round and the named rotations); "
    "not AD's viewport frame"
)


@dataclass(frozen=True)
class RegionConfig:
    """A polygon and the frame it was read in. Shared by moves, moves_to and blocks."""

    vertices: tuple[tuple[float, float], ...]
    reference: str  # the round the build orients to, whose frame the vertices were read in
    frame_rotations: tuple[str, ...]  # the rotations in force when they were read; [] for none
    select: str = "antigens"  # "antigens", "sera" or "both": what the polygon picks from
    # ANDed with the polygon, antigens only: "189R" = position 189 is R, all must hold
    substitutions: tuple[str, ...] = ()
    # ANDed too: antigens the map's colour scheme paints as this legend row ("" = no test)
    legend: str = ""

    def __post_init__(self) -> None:
        if self.select not in SELECTS:
            raise ValueError(f"select must be one of {', '.join(SELECTS)}, not {self.select!r}")
        if (self.substitutions or self.legend) and self.select != "antigens":
            raise ValueError(
                "region_substitutions and region_legend test an antigen's sequence or colour; a "
                'serum has neither, so they need region_select = "antigens"'
            )
        if len(self.vertices) < 3:
            raise ValueError("a region needs at least 3 vertices")
        if not all(math.isfinite(v) for xy in self.vertices for v in xy):
            raise ValueError("region vertices must be finite numbers")
        if abs(_area(self.vertices)) == 0.0:
            raise ValueError("a region's vertices enclose no area")


def _area(vertices: Sequence[Sequence[float]]) -> float:
    pts = np.asarray(vertices, dtype=float)
    x, y = pts[:, 0], pts[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def inside(points: NDArray[np.float64], vertices: Sequence[Sequence[float]]) -> NDArray[np.bool_]:
    """For each row of ``points`` (n x 2), whether it is inside the polygon; the convention is in
    the module docstring. A point with a non-finite coordinate is never inside."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    poly = np.asarray(vertices, dtype=float)
    px, py = pts[:, 0], pts[:, 1]
    odd = np.zeros(len(pts), dtype=bool)
    n = len(poly)
    with np.errstate(invalid="ignore"):
        for k in range(n):
            ax, ay = poly[k]
            bx, by = poly[(k + 1) % n]
            straddles = (ay <= py) != (by <= py)
            if not straddles.any():
                continue
            cross_x = ax + (py - ay) * (bx - ax) / (by - ay) if by != ay else np.full(len(py), ax)
            odd ^= straddles & (px < cross_x)
    return odd & np.isfinite(pts).all(axis=1)


@dataclass(frozen=True)
class Selection:
    """What a region selected, for the record (design rule 1: counts are reported)."""

    rows: tuple[int, ...]  # chart rows (antigens first, then sera), ascending
    inside_antigens: int  # in the polygon, before the predicate and the eligibility check
    inside_sera: int
    skipped: int  # inside the polygon but left out: no coordinates, or not eligible
    shared_designation: int  # selected points whose designation another selected point shares


def select_rows(
    drawn: NDArray[np.float64],
    n_antigens: int,
    region: RegionConfig,
    designations: Sequence[str],
    *,
    passes: NDArray[np.bool_] | None = None,
    eligible: NDArray[np.bool_] | None = None,
) -> Selection:
    """The points of ``drawn`` (antigens then sera, drawn frame) that ``region`` selects.

    ``region.select`` says which kinds the polygon picks from. ``passes`` (antigens, from the
    sequence predicate) is ANDed with the polygon; ``inside_antigens`` is counted before it, so the
    difference between that count and ``len(rows)`` is what the predicate did. ``eligible`` (all
    points) leaves out any point that takes no part; those are counted in ``skipped``.
    Raises ``ValueError`` if nothing is selected (design rule 1): a region that matches nothing
    means the map is not the one the region was read on. A region that selects only sera is a
    selection, not an error.
    """
    pts = np.asarray(drawn, dtype=float)
    n = len(pts)
    hit = inside(pts, region.vertices)
    kind = np.arange(n) < n_antigens  # True: antigen
    want = np.ones(n, dtype=bool)
    if region.select == "antigens":
        want = kind
    elif region.select == "sera":
        want = ~kind
    hit &= want
    inside_antigens = int((hit & kind).sum())
    inside_sera = int((hit & ~kind).sum())
    ok = np.ones(n, dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    keep = hit & ok
    if passes is not None:
        keep[:n_antigens] &= np.asarray(passes, dtype=bool)
    skipped = int((hit & ~ok).sum())
    rows = tuple(int(i) for i in np.flatnonzero(keep))
    if not rows:
        raise ValueError(
            f"the region selects no points ({inside_antigens} antigens and {inside_sera} sera "
            "inside the polygon before the sequence test and eligibility)"
        )
    counts: dict[str, int] = {}
    for i in rows:
        counts[designations[i]] = counts.get(designations[i], 0) + 1
    shared = sum(c for c in counts.values() if c > 1)
    return Selection(rows, inside_antigens, inside_sera, skipped, shared)
