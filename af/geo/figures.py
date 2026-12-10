"""Geo figures for a report: one ``figure.pdf`` + ``figure.i7.json`` per subtype and month.

The report reads figures from ``<figures>/geo/<slot>/<YYYY-MM>/<variant>/`` (the slot is the
report's name for the subtype: "h1", "h3", "bvic"), and the same-science comparison reads only
the I7 beside each PDF (:mod:`af.report.i7`). So each month is written as its own figure, from
the same I7 ``geo`` document the renderer draws (:func:`af.geo.records.to_i7`): what is drawn
and what is compared cannot drift apart.

The clade key is data, not a picture: per slot, every legend entry of the scheme with its
colour and its dots per month and over the window, plus the uncoloured dots by class (not
sequenced, clade not defined: Sarah, Q215), each with the fill and ring it is drawn in. The
report's geo intro page lays it out; the PDFs carry no legend, as the shipped geo pages carry none.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from af.geo.colours import placement_warning, scheme_gap_report, unpainted_warning
from af.geo.placement import Placement
from af.geo.records import CLADE_NOT_DEFINED, CLADE_NOT_IN_SCHEME, NOT_SEQUENCED
from af.geo.render import (
    Coordinates,
    Hiding,
    Look,
    group_order,
    render_period,
    uncoloured_style,
)
from af.geo.style import look_record
from af.map.style import ColourScheme as MapColourScheme
from af.report.i7 import I7_NAME, I7_VERSION, validate
from af.util.artefacts import sha256_path

UNCOLOURED_KEY = "uncoloured"
UNIT = ("virus", "viruses")  # a geo dot is a virus (DotRule.VIRUS), in the warning's words


def uncoloured_swatch(look: Look, cls: str) -> dict[str, Any]:
    """How an uncoloured class is drawn, in the I7's words: ``fill`` ("transparent" for none),
    ``edge`` and ``edge_width``. The figure's points and the key's swatches both take it."""
    fill, edge, width = uncoloured_style(look, cls)
    return {"fill": "transparent" if fill == "none" else fill, "edge": edge, "edge_width": width}


def _with_swatches(locations: Sequence[Mapping[str, Any]], look: Look) -> list[dict[str, Any]]:
    """The month's locations, each uncoloured point carrying its class's drawn colour and ring,
    and each location's points in the order they are packed (:func:`group_order`, Q620)."""
    out = []
    for location in locations:
        points = []
        for point in group_order(location["points"], look):
            if "uncoloured" in point:
                swatch = uncoloured_swatch(look, point["uncoloured"])
                point = {**point, "color": swatch["fill"], "edge": swatch["edge"],
                         "edge_width": swatch["edge_width"]}  # fmt: skip
            points.append(point)
        out.append({**location, "points": points})
    return out


def unpainted_records(unpainted: Sequence[Mapping[str, Any]], scheme: str) -> list[dict[str, Any]]:
    """Each unpainted group with its scheme and its warning, the sentence 11-reports copies
    verbatim (af.geo.colours.unpainted_warning; geo passes no reference count)."""
    return [
        {
            **u,
            "scheme": scheme,
            "warning": unpainted_warning(
                u["points"], u["clade"], u["tree_clades"], scheme, unit=UNIT
            ),
        }
        for u in unpainted
    ]


def placement_records(placed: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Each group of dots painted by tree placement alone, with its warning (Q183 b), the
    sentence 11-reports copies verbatim (af.geo.colours.placement_warning)."""
    return [
        {**u, "warning": placement_warning(u["points"], u["tree_clades"], unit=UNIT)}
        for u in placed
    ]


def page_scheme_gaps(
    gaps: Sequence[Mapping[str, Any]], drawn: int, unplaced: Mapping[str, int], scheme: str
) -> dict[str, Any]:
    """The page's clades-not-in-scheme record (Q408): always made, zero included. The share is of
    the dots DRAWN ON THIS MONTH PAGE, one per virus (00, 2 Dec 2026), never of the window's; a
    location the page could not place is in neither count."""
    clades: dict[str, tuple[int, int | None]] = {}
    for g in gaps:
        if g["location"] not in unplaced:
            n, _ = clades.get(g["clade"], (0, None))
            clades[g["clade"]] = (n + g["points"], None)
    return scheme_gap_report(clades, drawn, scheme, unit=UNIT, where="this month page")


@dataclass
class FiguresReport:
    files: list[Path] = field(default_factory=list)
    drawn: dict[str, int] = field(default_factory=dict)  # month -> dots drawn
    # month -> how many of those dots neighbouring locations cover (af.geo.render.Hiding)
    hiding: dict[str, Hiding] = field(default_factory=dict)
    # month -> the clades the scheme has no row for, and the share warned about (Q408)
    scheme_gaps: dict[str, dict[str, Any]] = field(default_factory=dict)
    # month -> the placement rule and what it cost (af.geo.placement), when one was given
    placement: dict[str, dict[str, Any]] = field(default_factory=dict)
    no_coordinates: Counter[str] = field(default_factory=Counter)  # location -> dots
    # location -> dots in clusters moved inward so the map's edge cuts none (af.geo.render)
    moved_inside: Counter[str] = field(default_factory=Counter)


def write_geo_figures(
    doc: Mapping[str, Any],
    slot: str,
    coordinates: Coordinates,
    coastline: Path,
    figures: Path,
    provenance: Mapping[str, Any],
    *,
    variant: str = "af",
    look: Look | None = None,
    scheme: str | None = None,
    placement: Placement | None = None,
) -> FiguresReport:
    """Write every period of one subtype's I7 ``geo`` document as a report figure.

    ``provenance`` goes into each I7 as given (the store versions and tables the dots and
    colours came from); the month's dot count, any locations it could not place, and how many
    of its dots neighbouring locations are drawn over are added, so a thin map says why on its
    own page and a crowded one does not look complete (``hidden_by_neighbours``, Q280).
    A month with dots left unpainted by clade evidence
    gets ``provenance.decisions.unpainted_clades`` with the warning, and the warning is printed
    (Sarah, 8 Oct 2026: a warning, never a silent count); ``scheme`` names the colour scheme.

    ``placement``: the rule that places the dots (Q280). Given, each I7 records it with what
    it cost (``provenance.placement``); None draws and records exactly as before Q280.
    """
    report = FiguresReport()
    for period in doc["periods"]:
        month = period["period"]
        folder = figures / "geo" / slot / month / variant
        folder.mkdir(parents=True, exist_ok=True)
        pdf = folder / "figure.pdf"
        unplaced: Counter[str] = Counter()
        moved: Counter[str] = Counter()
        got = render_period(period, coordinates, coastline, pdf, look, unplaced, moved, placement)
        report.drawn[month] = got.dots
        if got.placement is not None:
            report.placement[month] = got.placement
        report.hiding[month] = got.hiding
        report.no_coordinates.update(unplaced)
        report.moved_inside.update(moved)
        decisions: dict[str, Any] = {}
        if period.get("unpainted"):
            if scheme is None:
                raise ValueError(f"{slot} {month}: unpainted dots, but no scheme to name")
            decisions["unpainted_clades"] = unpainted_records(period["unpainted"], scheme)
            for u in decisions["unpainted_clades"]:
                print(f"{slot} {month}: {u['warning']}")
        if period.get("painted_by_placement"):
            decisions["painted_by_placement"] = placement_records(period["painted_by_placement"])
            for u in decisions["painted_by_placement"]:
                print(f"{slot} {month}: {u['warning']}")
        if period.get("scheme_gaps") and scheme is None:
            raise ValueError(f"{slot} {month}: dots the scheme has no row for, no scheme to name")
        gaps = page_scheme_gaps(period.get("scheme_gaps", ()), got.dots, unplaced, scheme or "")
        report.scheme_gaps[month] = gaps
        for g in gaps["clades"]:
            if g["warning"] is not None:
                print(f"{slot} {month}: {g['warning']}")
        i7 = {
            "i7_version": I7_VERSION,
            "kind": "geo",
            "title": f"{slot} {period.get('title', month)}",
            "placeholder": False,
            # the PDF's own name, as the maps record it (af.map.i7): af.report.i7.load_figure
            # resolves it against the I7's directory, where the PDF always is. A path built from
            # <figures> instead would only resolve from the directory the build ran in, and a
            # copied figure directory would point back at the original.
            "figure": {"pdf": pdf.name, "sha256": sha256_path(pdf), "pages": 1},
            "provenance": {
                **provenance,
                "producer": "af.geo.figures",
                "look": look_record(look if look is not None else Look()),
                "drawn": report.drawn[month],
                # dots a neighbouring location's dots are drawn over, counted not silent (Q280)
                "hidden_by_neighbours": got.hiding.to_json(),
                "no_coordinates": dict(sorted(unplaced.items())),
                # the clades the scheme has no row for, counted every month, even at 0 (Q408)
                "clades_not_in_scheme": gaps,
                # a cluster at the seam (168.24 W) moved inward until no dot is cut: its dots
                "moved_inside_edge": dict(sorted(moved.items())),
                # which rule placed the dots, and what it cost in position (Q280)
                **({"placement": got.placement} if got.placement is not None else {}),
                **({"decisions": decisions} if decisions else {}),
            },
            "geo": {
                "subtype": slot,
                "month": month,
                "locations": _with_swatches(period["locations"], look or Look()),
            },  # fmt: skip
        }
        validate(i7, str(folder / I7_NAME))
        (folder / I7_NAME).write_text(json.dumps(i7, indent=1, ensure_ascii=False) + "\n")
        report.files += [pdf, folder / I7_NAME]
    return report


def clade_key(
    doc: Mapping[str, Any], schemes: Sequence[MapColourScheme], look: Look | None = None
) -> dict[str, Any]:
    """One slot's key: each legend entry in scheme order with its dots per month and in total.

    Every entry of the scheme is listed, including ones with no dots in the window, so the
    intro page can choose what to show; ``window`` says which have any. A label on a dot that
    the schemes do not have is an error: the key would miss a colour the maps draw. A slot
    drawing several subtype rows (B: both lineages on one map) lists each row's scheme in turn.

    The uncoloured dots are listed by class (Q215) in print order with the swatch ``look``
    draws them in: not sequenced and clade not defined always, a clade the scheme lacks only when
    drawn. ``uncoloured`` stays as their total. A round whose geo window first draws that third
    class needs words for it in its report section (``clade_key_classes``), or the report build
    refuses: it will not print a key line it has no words for.

    A signature table's unlabelled catch-all dot has no key row unless the look leaves it unkeyed
    (``catch_all_unkeyed``, Q618: a V round whose shipped key has no row for it). Then its dots
    are listed by fill under ``catch_all_unkeyed`` with their count on every month's figure, 0
    included, which is all the report's key check lets through; the setting on a slot that draws
    none is an error (design rule 1).
    """
    unkeyed_on = look is not None and look.catch_all_unkeyed
    unkeyed: dict[str, Counter[str]] = {}  # catch-all fill -> dots per month
    per_label: dict[str, Counter[str]] = {}
    per_class: dict[str, Counter[str]] = {}
    drawn: dict[tuple[str, str], Counter[str]] = {}  # (label, drawn colour) -> dots per month
    undefined: Counter[str] = Counter()  # why the clade-not-defined dots are so, over the window
    for period in doc["periods"]:
        undefined.update(period.get("clade_not_defined", {}))
    for period in doc["periods"]:
        for location in period["locations"]:
            for point in location["points"]:
                if point.get("catch_all"):
                    if not unkeyed_on:
                        raise ValueError(
                            f"{doc.get('subtype')}: {point['count']} dot(s) drawn {point['color']} "
                            "by the signature table's unlabelled catch-all row, which has no key "
                            "row: give the catch-all its label (catch_all_label) or leave it "
                            "unkeyed (the slot's catch_all_unkeyed, Q618)"
                        )
                    fill_months = unkeyed.setdefault(point["color"], Counter())
                    fill_months[period["period"]] += point["count"]
                    continue
                if point.get("clade"):
                    pair = (point["clade"], point["color"])
                    drawn.setdefault(pair, Counter())[period["period"]] += point["count"]
                label = point.get("clade") or UNCOLOURED_KEY
                per_label.setdefault(label, Counter())[period["period"]] += point["count"]
                if not point.get("clade") and "uncoloured" in point:
                    months = per_class.setdefault(point["uncoloured"], Counter())
                    months[period["period"]] += point["count"]
    # Sarah, 9 Dec 2026: "key should show the colors drawn". A label's key row is in the fill its
    # dots are drawn in; rows sharing a legend and a fill are one entry; a label drawn in two
    # fills in the window gets a row for each; an undrawn label shows its first row's fill.
    fills: dict[str, list[str]] = {}
    keys: dict[str, set[str]] = {}
    for row in (r for scheme in schemes for r in scheme.rows):
        if row.colour not in fills.setdefault(row.legend, []):
            fills[row.legend].append(row.colour)
        keys.setdefault(row.legend, set()).update(row.labels)
    unknown = sorted(set(per_label) - set(fills) - {UNCOLOURED_KEY})
    if unknown:
        raise ValueError(f"{doc.get('subtype')}: dots labelled {unknown} are not in the scheme")
    if unkeyed_on and not unkeyed:
        raise ValueError(f"{doc.get('subtype')}: catch_all_unkeyed is set and no dot is drawn by "
                         "a catch-all row")  # fmt: skip
    if stray := sorted((c, f) for c, f in drawn if f not in fills[c]):
        raise ValueError(f"{doc.get('subtype')}: dots drawn in a fill no row of their label has: "
                         f"{stray}")  # fmt: skip
    entries = []
    for legend, legend_fills in fills.items():
        shown = [f for f in legend_fills if (legend, f) in drawn] or legend_fills[:1]
        for fill in shown:
            months = drawn.get((legend, fill), Counter())
            entries.append(
                {
                    "legend": legend,
                    "keys": sorted(keys[legend]),
                    "colour": fill,
                    "per_month": dict(sorted(months.items())),
                    "window": sum(months.values()),
                }
            )
    uncoloured = per_label.get(UNCOLOURED_KEY, Counter())
    window: dict[str | None, dict[str, Any]] = {}
    for period in doc["periods"]:
        for u in period.get("unpainted", ()):
            w = window.setdefault(
                u["clade"],
                {"clade": u["clade"], "tree_clades": Counter(), "points": 0, "preparations": 0,
                 "per_month": {}},
            )  # fmt: skip
            w["tree_clades"].update(u["tree_clades"])
            w["points"] += u["points"]
            w["preparations"] += u["preparations"]
            w["per_month"][period["period"]] = u["points"]
    unpainted = [
        {**w, "tree_clades": dict(sorted(w["tree_clades"].items()))}
        for _, w in sorted(window.items(), key=lambda kv: (kv[0] is None, kv[0] or ""))
    ]
    placed: dict[str, Any] = {"tree_clades": Counter(), "points": 0, "preparations": 0,
                              "per_month": {}}  # fmt: skip
    for period in doc["periods"]:
        for u in period.get("painted_by_placement", ()):
            placed["tree_clades"].update(u["tree_clades"])
            placed["points"] += u["points"]
            placed["preparations"] += u["preparations"]
            placed["per_month"][period["period"]] = u["points"]
    placement = (
        [{**placed, "tree_clades": dict(sorted(placed["tree_clades"].items()))}]
        if placed["points"]
        else []
    )
    return {
        "schemes": [scheme.name for scheme in schemes],
        "months": [p["period"] for p in doc["periods"]],
        "entries": entries,
        "uncoloured": {
            "per_month": dict(sorted(uncoloured.items())),
            "window": sum(uncoloured.values()),
        },
        "uncoloured_classes": [
            {
                "class": cls,
                **uncoloured_swatch(look or Look(), cls),
                "per_month": dict(sorted(per_class.get(cls, Counter()).items())),
                "window": sum(per_class.get(cls, Counter()).values()),
                # why (af.geo.records.UNDEFINED_STATES ids, and the two beside them), dots
                **({"states": dict(sorted(undefined.items()))} if cls == CLADE_NOT_DEFINED else {}),
            }
            for cls in (NOT_SEQUENCED, CLADE_NOT_DEFINED, CLADE_NOT_IN_SCHEME)
            if cls != CLADE_NOT_IN_SCHEME or per_class.get(cls)
        ],
        # the catch-all dots drawn with no key row (Q618), by fill, per month's figure
        **(
            {
                "catch_all_unkeyed": [
                    {
                        "colour": fill,
                        "per_month": {p["period"]: months[p["period"]] for p in doc["periods"]},
                        "window": sum(months.values()),
                    }
                    for fill, months in sorted(unkeyed.items())
                ]
            }
            if unkeyed_on
            else {}
        ),
        # dots left unpainted by clade evidence over the window, each with its warning
        "unpainted_clades": unpainted_records(unpainted, ", ".join(s.name for s in schemes)),
        # dots painted by tree placement alone over the window, flagged with its warning (Q183 b)
        "painted_by_placement": placement_records(placement),
    }
