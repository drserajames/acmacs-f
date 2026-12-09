"""The I7 JSON that describes a rendered map (interface I7, workstream 11).

Why beside the renderer and not in it: the report builder never looks inside a PDF. It embeds the
PDF the I7 names (by sha256), and the comparison reads only the I7. So the I7 is written from the
same :class:`Scene` the PDF is drawn from, and only after the PDF exists. It records what each
point is (passage class, vaccine, clade), which the renderer itself never reads.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from af.map.labels import Placed
from af.map.render import DEFAULT_LOOK, CircleMark, Look, PointStyle, grey_of, look_opt_ins
from af.map.style import Scene, ScenePoint
from af.map.viewport import Frame
from af.util.artefacts import sha256_path

#: The outline width a point is drawn with when its style sets none (af.map.render.draw_points;
#: ae's default, 1, as on the shipped report maps).
DEFAULT_OUTLINE_WIDTH = 1.0

#: sequence_why of a point no join looked up (a stand-in chart's colours, a scene built by hand)
NOT_JOINED = "not joined"


def drawn_fill(p: ScenePoint) -> str:
    """The fill actually drawn (I7 never has a null colour): sera are outline-only; a greyed or
    uncoloured antigen records the grey it is drawn in (:func:`af.map.render.grey_of`)."""
    if p.kind == "serum":
        return "transparent"
    fill = grey_of(p) or p.colour
    assert fill is not None  # grey_of returns a grey whenever the colour is None
    return fill


def check_provenance_inputs(inputs: Any) -> None:
    """Every input a figure was made from is named with its content hash (design rule 5)."""
    if not isinstance(inputs, dict) or not inputs:
        raise ValueError("provenance needs 'inputs': {name: {'sha256': ..., ...}}")
    for name, item in inputs.items():
        if not isinstance(item, dict) or len(str(item.get("sha256", ""))) != 64:
            raise ValueError(f"provenance input {name!r} has no sha256")


def i7_document(
    scene: Scene,
    frame: Frame,
    labels: Mapping[str, Placed],
    *,
    chart: str,
    pdf: Path,
    created: dt.datetime,
    provenance: dict[str, Any],
    orientation: dict[str, object] | None = None,
    flags: Sequence[str] = (),
    look: Look = DEFAULT_LOOK,
    styles: Mapping[str, PointStyle] | None = None,
    circles: Sequence[CircleMark] = (),
    caption: Sequence[str] = (),
    addendum: dict[str, Any] | None = None,
    hidden: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """The I7 JSON for a rendered map (eu-23's I7 draft v1). ``created`` must carry a time zone.

    A figure drawn in another style records it: ``map.look`` holds the opt-in Look settings that
    differ from the report's, and a point drawn with its own :class:`PointStyle` carries
    ``style``. Neither key is written for a report map."""
    if created.tzinfo is None:
        raise ValueError("I7 'created' needs a time zone")
    check_provenance_inputs(provenance.get("inputs"))
    digest = sha256_path(pdf)
    page = frame.page(scene.xy())
    inside = np.asarray((page >= 0).all(axis=1) & (page <= 1).all(axis=1), dtype=np.bool_)

    def point(i: int, p: ScenePoint) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": p.id,
            "name": p.name,
            "passage_class": p.passage_class,
            "passage": p.passage,
            "date": p.date.isoformat() if p.date else None,
            "xy": [round(p.xy[0], 4), round(p.xy[1], 4)] if p.xy is not None else None,
            "shown": p.shown,
            "in_viewport": bool(inside[i]) if p.xy is not None else False,
            "clade": p.legend,
            "colour": drawn_fill(p),
            "greyed": p.greyed,
            "vaccine": p.mark is not None,  # af's marks are its vaccines
            "reference": p.reference,
            "sequenced": p.sequenced,
        }
        # Which virus the point is, for joining it to a tree leaf (09's sig pages): null with
        # the reason when there is no one sequence; "not joined" when nothing was looked up.
        d["sequence"] = p.sequence.record() if p.sequence else None
        d["sequence_why"] = p.sequence.why if p.sequence else NOT_JOINED
        # Only on a point with a sequence that is still counted unsequenced (the clade evidence
        # left it so): every other point's sequenced/sequence_why already say why.
        if p.unsequenced_why:
            d["unsequenced_why"] = p.unsequenced_why
        if p.hidden_reason:
            d["hidden_reason"] = p.hidden_reason
        if p.kind == "antigen":
            # The outline width drawn (points on the report page; 1 unless the point's own style
            # sets one): what the comparison reads to see the new-antigen outlines (Q456)
            own = styles.get(p.id) if styles else None
            width = own.outline_width if own is not None else None
            d["outline_width"] = width if width is not None else DEFAULT_OUTLINE_WIDTH
        if p.kind == "serum":
            d["serum_id"] = p.serum_id
            # The base this map was optimised with (af.map.style.ScenePoint.column_base): the
            # comparison gates on it per serum, because a base difference means the two sides
            # did not solve the same problem, and it shows up otherwise only as displacement.
            d["column_base"] = p.column_base
        if p.id in labels:
            d["label"] = labels[p.id].text
            if labels[p.id].hand:
                d["label_hand"] = True  # held where af.map.hand put it
        if styles and p.id in styles and styles[p.id].recorded():
            d["style"] = styles[p.id].recorded()
        return d

    map_block: dict[str, Any] = {
        "chart": chart,
        "window": {
            "name": scene.window.name,
            "since": scene.window.since.isoformat() if scene.window.since else None,
        },
        # Displayed coordinates grow upwards (Q105); the viewport is [x, y, w, h] with (x, y) the
        # frame's top-left corner as drawn, i.e. its largest y.
        "y_axis": "up",
        "viewport": [frame.x, frame.y, frame.size, frame.tall],
        "clade_scheme": scene.scheme,
        "legend": [{"clade": t, "count": n} for t, _, n in scene.legend],
        "antigens": [point(i, p) for i, p in enumerate(scene.points) if p.kind == "antigen"],
        "sera": [point(i, p) for i, p in enumerate(scene.points) if p.kind == "serum"],
    }
    if circles:
        map_block["circles"] = [c.recorded() for c in circles]
    if caption:
        map_block["caption"] = list(caption)
    if addendum is not None:
        map_block["addendum"] = addendum
    if hidden is not None:  # a figure drawn in its map's frame: what its own furniture hides
        map_block["hidden"] = dict(hidden)
    if opt_ins := look_opt_ins(look):
        map_block["look"] = opt_ins
    shown_ag = [p for p in scene.points if p.kind == "antigen" and p.shown]
    map_block["colour_coverage"] = {
        "shown_antigens": len(shown_ag),
        "sequenced": sum(p.sequenced for p in shown_ag),
        "painted": sum(p.colour is not None for p in shown_ag),
        "sequenced_unpainted": scene.sequenced_unpainted,
        "unsequenced": sum(not p.sequenced for p in shown_ag),
        "vaccines_recoloured_from_cell": scene.vaccines_recoloured,
        "vaccines_without_cell_preparation": list(scene.vaccines_without_cell),
    }
    if flags:
        # Short notes about what happened while the map was made: a curation rule that refused,
        # a guard that fired. The comparison prints them, so a flagged map is never silently odd.
        map_block["flags"] = list(flags)
    if orientation is not None:
        map_block["orientation"] = orientation
    return {
        "i7_version": 1,
        "kind": "map",
        "title": scene.title,
        "placeholder": False,
        "figure": {"pdf": pdf.name, "sha256": digest, "pages": 1},
        "provenance": {"producer": "af.map.render", "created": created.isoformat(), **provenance},
        "map": map_block,
    }


def write_i7(document: dict[str, Any], out_pdf: Path) -> Path:
    """Write ``<pdf stem>.i7.json`` beside the PDF, after checking the PDF hash still matches."""
    digest = sha256_path(out_pdf)
    if document["figure"]["sha256"] != digest:
        raise RuntimeError(f"{out_pdf} changed after its I7 was built")
    target = out_pdf.with_name(out_pdf.stem + ".i7.json")
    target.write_text(json.dumps(document, indent=1, allow_nan=False) + "\n")
    return target
