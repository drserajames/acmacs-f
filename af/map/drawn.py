"""The map a report draws, saved as a chart (Q648).

Sarah, 10 Dec 2026: "The map put in the report should be saved". AD keeps the chart each round
shipped (``adjusted.ace``), and the next round's chain starts from it. Before this module, af
drew its maps from a chain chart plus curation done in memory: moves, ``moves_to``, block offsets,
column-base overrides and the orientation. What the reader saw was recorded only as I7
coordinates, with no titres and no column bases, so nothing could seed a chain from it.

:func:`drawn_chart` builds that chart. It has the input chart's points and titres, and ONE
projection: the layout as curated, with the stress the figure records and the column bases it
was measured with. The frame is stored one of two ways, chosen per round by
``[defaults] drawn_frame``:

``"carried"`` (the default)
    As AD stores it. The projection carries a transformation ``t`` that turns the stored layout
    into the drawn map, and ``layout @ t`` is what ae and kateri draw (y down). A 2x2 ``t``
    cannot hold af's translation, so the translation is folded into the stored layout. That is a
    rigid shift, so it changes no distance and so no stress. af redraws the chart exactly with
    ``orientation_reference = "recorded"`` (:func:`af.map.orient.recorded`).
``"baked"``
    The stored layout IS the drawn map, in ae's y-down convention, with no transformation. That
    is exactly :func:`af.chain.seed.bake_transformation` applied to the carried chart. af's
    "recorded" orientation refuses a chart without ``t``, so this form is for seeding, not for
    redrawing.

Either way the map is the same: the same distances, the same stress, the same drawn positions.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np

from af.chart.ace import content_hash, write_chart
from af.chart.model import Chart, Projection
from af.map.orient import Orientation

DRAWN_CHART = "drawn.ace"
CARRIED = "carried"
BAKED = "baked"
DRAWN_FRAMES = (CARRIED, BAKED)

# af's displayed y grows upwards; ae and kateri draw a projection's layout @ t with y DOWN
# (af.map.orient.recorded reads a stored t back as t @ Y_DOWN, its own inverse).
Y_DOWN = np.diag([1.0, -1.0])
ORTHOGONAL_TOLERANCE = 1e-9


class DrawnChartError(ValueError):
    pass


def drawn_chart(
    chart: Chart,
    projection: Projection,
    layout: np.ndarray,
    orientation: Orientation | None,
    stress: float,
    frame: str = CARRIED,
) -> Chart:
    """The chart of the map as drawn: ``chart``'s points and titres, ``projection``'s column bases.

    ``layout`` is the curated layout, before the orientation. ``orientation`` turns it into
    the drawn map (``layout @ matrix + translation``); None means the map is drawn as laid out.
    ``stress`` is the figure's recorded stress of that layout. It is stored, not recomputed, so
    the chart says what the figure says. A test checks that the two agree.
    """
    if frame not in DRAWN_FRAMES:
        raise DrawnChartError(f"drawn_frame {frame!r}: expected one of {', '.join(DRAWN_FRAMES)}")
    layout = np.asarray(layout, dtype=float)
    if layout.ndim != 2 or layout.shape[1] != 2:
        raise DrawnChartError(f"a drawn map is 2-D, this layout is {layout.shape}")
    if layout.shape[0] != chart.n_antigens + chart.n_sera:
        raise DrawnChartError(
            f"layout has {layout.shape[0]} rows, the chart {chart.n_antigens + chart.n_sera} points"
        )
    if orientation is None:
        matrix, translation = np.eye(2), np.zeros(2)
    else:
        matrix = np.asarray(orientation.matrix, dtype=float)
        translation = np.asarray(orientation.translation, dtype=float)
    err = float(np.abs(matrix @ matrix.T - np.eye(2)).max())
    if err > ORTHOGONAL_TOLERANCE:
        # a scale or shear would change map distances: no stored frame then makes it the same map
        raise DrawnChartError(f"orientation is not orthogonal (|m m' - I| = {err:.3g})")
    # (layout + translation @ matrix.T) @ matrix == layout @ matrix + translation, as matrix is
    # orthogonal; a NaN row (a point with no coordinates) stays NaN
    stored = layout + translation @ matrix.T
    carried = dataclasses.replace(
        projection,
        layout=stored,
        stress=float(stress),
        transformation=matrix @ Y_DOWN,
        comment="the map as drawn (af.map.drawn)",
    )
    drawn = carried
    if frame == BAKED:
        drawn = dataclasses.replace(
            carried, layout=carried.transformed_layout(), transformation=None
        )
    return Chart(
        chart.info,
        chart.antigens,
        chart.sera,
        chart.titres,
        chart.forced_column_bases,
        [drawn],
        dict(chart.extra),
    )


def drawn_xy(chart: Chart) -> np.ndarray:
    """The drawn positions a saved chart holds, in af's displayed frame (y up)."""
    p = chart.projections[0]
    t = np.eye(2) if p.transformation is None else np.asarray(p.transformation, dtype=float)
    return np.asarray(p.layout @ t @ Y_DOWN, dtype=float)


def save_drawn_chart(chart: Chart, out_root: Path, folder: str) -> dict[str, Any]:
    """Write the map's drawn chart beside its windows and return its provenance record.

    One chart per map, because all the map's windows draw the same layout. The path is relative
    to the build's ``--out``, so a round that keeps its figures can keep the chart with them.
    """
    rel = Path("map") / folder / DRAWN_CHART
    # written before any figure, so the map's folder may not exist yet
    (Path(out_root) / rel).parent.mkdir(parents=True, exist_ok=True)
    path = write_chart(chart, Path(out_root) / rel)
    p = chart.projections[0]
    return {
        "path": str(rel),
        "sha256": content_hash(path),
        "frame": CARRIED if p.transformation is not None else BAKED,
        "projection": 0,
        "stress": p.stress,
    }
