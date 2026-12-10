"""Per-slot geo looks from the round's figure-style file (``config/figures.toml``).

The shipped report drew each subtype's dots differently (ae's geographic settings, per subtype):
H1 and H3 coloured dots with no outline, B/Vic's with a grey one, and the uncoloured dots' rings
in different widths. Those are round style, so they are config, one ``[geo.<slot>]`` table per
report slot, beside the fonts (08-maps' ``[fonts]``, read and checked by its own reader):

    [geo.h3]
    packing = "ae-rings"          # or "honeycomb" (Q208)
    group_order = "ad-colour"     # optional (Q620): AD's, unsequenced outermost; or
                                  # "largest-first", ae's and af's before 9 Dec 2026
    catch_all_unkeyed = true      # optional (Q618): a signature table's unlabelled catch-all
                                  # drawn with no key row, as a shipped key without one; its
                                  # dots are counted per figure in clade-key.json
    coloured_edge = "none"        # or a colour, e.g. "#808080"
    coloured_edge_width = 0.0     # figure points
    uncoloured_edge_width = 0.5   # figure points: a dot not sequenced, a ring only
    clade_not_defined_fill = "#ffffff"   # a sequenced dot whose clade is not defined (Q215),
    clade_not_defined_edge = "#606060"   # told apart from a not-sequenced one
    clade_not_defined_edge_width = 0.6

Where the dots go is a named rule (Q280, :mod:`af.geo.placement`), and the one optional part of
the table, so a round that does not name one draws exactly as it did before Q280:

    placement = "lattice"             # or "piles": each location's own pile (the default)
    lattice_pitch = 6.4               # figure points between cells: the ring step
    lattice_order = "nearest-offer-first"
    lattice_reserve_point = true      # each location takes one cell on its point first
    lattice_max_move = 20.0           # optional: no dot moved further (figure points); unset
                                      # is uncapped, the decided rule

Reverting is one line: ``placement = "piles"`` (recorded as such in every figure), or no
``placement`` key at all (drawn and recorded exactly as before). The ``lattice_*`` keys are
required with ``"lattice"`` and an error without it (design rule 1).

One setting is the round's, not a slot's: what a dot is (Q647, 10 Dec 2026). It sits in
``[geo]`` itself, before the slot tables:

    [geo]
    dot_rule = "preparation"   # AD/ae's rule: one dot per preparation, as shipped (V rounds)
                               # or "virus": af's, one per virus, egg and cell merged (Sarah,
                               # 7 Oct 2026); absent is "virus", as before Q647
    places = "../inputs/geo-places.tsv"   # optional (Q655): each virus's location and point from
                                          # this file (af.geo.places), relative to this one,
                                          # instead of af's location tables; absent is af's own
    dots = "../inputs/geo-dots-ad.json"   # optional: the round's whole dot set (af.geo.places'
                                          # successor for V: which dots, where, what colour), from
                                          # this file only; not with places

Every other key is required and an unknown one is an error (design rule 4: no silent
defaults), as is a slot drawn with no table or a table for a slot not drawn (rule 1), and a look
whose two kinds of uncoloured dot would draw alike (Sarah, Q215: they are keyed on different
lines). The look each slot was drawn with goes into its figures' provenance
(:func:`look_record`), with the file's hash.
"""

from __future__ import annotations

import dataclasses
import re
import tomllib
from collections.abc import Collection
from pathlib import Path
from typing import Any

from af.geo.placement import LATTICE, ORDERS, PILES, RULES, Placement
from af.geo.records import CLADE_NOT_DEFINED, NOT_SEQUENCED, DotRule
from af.geo.render import GROUP_ORDERS, PACKINGS, Look, uncoloured_style

KEYS = (
    "packing", "coloured_edge", "coloured_edge_width", "uncoloured_edge_width",
    "clade_not_defined_fill", "clade_not_defined_edge", "clade_not_defined_edge_width",
)  # fmt: skip
# Q620: absent is AD's ("ad-colour", the Look's default); Q618: absent keys the catch-all
OPTIONAL_KEYS = ("group_order", "catch_all_unkeyed")
PLACEMENT_KEYS = ("placement", "lattice_pitch", "lattice_order", "lattice_reserve_point",
                  "lattice_max_move")  # fmt: skip
LATTICE_REQUIRED = ("lattice_pitch", "lattice_order", "lattice_reserve_point")
# [geo]'s own settings, beside the [geo.<slot>] tables (Q647)
SETTINGS = ("dot_rule", "places", "dots")
DOT_RULES = {rule.value: rule for rule in DotRule}
UNLIKE = (NOT_SEQUENCED, CLADE_NOT_DEFINED)  # keyed on different lines, so drawn apart
WIDTHS = ("coloured_edge_width", "uncoloured_edge_width", "clade_not_defined_edge_width")
_COLOUR = re.compile(r"#[0-9a-fA-F]{6}")


class GeoStyleError(ValueError):
    """The figure-style file's geo tables are missing, incomplete or wrong."""


def read_geo_looks(path: Path, slots: Collection[str]) -> dict[str, Look]:
    """The look for each of ``slots`` from ``path``'s ``[geo.<slot>]`` tables."""
    tables = _tables(path, slots)
    return {slot: _look(path, slot, tables[slot]) for slot in sorted(slots)}


def read_geo_placements(path: Path, slots: Collection[str]) -> dict[str, Placement | None]:
    """The placement rule for each of ``slots``; None where the table names none, which draws
    and records exactly as before Q280."""
    tables = _tables(path, slots)
    return {slot: _placement(path, slot, tables[slot]) for slot in sorted(slots)}


def read_geo_dot_rule(path: Path) -> DotRule:
    """What one dot is, for every slot (``[geo] dot_rule``, Q647): one per preparation, AD/ae's
    rule and the shipped reports', or one per virus, af's; absent is af's, as before Q647."""
    value = _geo(path).get("dot_rule", DotRule.VIRUS.value)
    if not isinstance(value, str) or value not in DOT_RULES:
        raise GeoStyleError(f"{path} [geo]: dot_rule {value!r}: one of {sorted(DOT_RULES)}")
    return DOT_RULES[value]


def read_geo_dots(path: Path) -> Path | None:
    """The round's dots file (``[geo] dots``), relative to ``path``; None when the round names
    none and af counts and colours its own dots."""
    geo = _geo(path)
    value = geo.get("dots")
    if value is None:
        return None
    if "places" in geo:
        raise GeoStyleError(f"{path} [geo]: dots and places: a dots file places its own dots")
    if not isinstance(value, str) or not value:
        raise GeoStyleError(f"{path} [geo]: dots {value!r}: a file name")
    found = path.parent / value
    if not found.is_file():
        raise GeoStyleError(f"{path} [geo]: dots file not found: {found}")
    return found


def read_geo_places(path: Path) -> Path | None:
    """The round's places file (``[geo] places``, Q655), relative to ``path``; None when the round
    names none and af places each virus by its own location tables, as before Q655."""
    value = _geo(path).get("places")
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise GeoStyleError(f"{path} [geo]: places {value!r}: a file name")
    found = path.parent / value
    if not found.is_file():
        raise GeoStyleError(f"{path} [geo]: places file not found: {found}")
    return found


def _geo(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise GeoStyleError(f"figure-style file not found: {path}")
    with path.open("rb") as f:
        doc = tomllib.load(f)
    geo = doc.get("geo")
    if not isinstance(geo, dict):
        raise GeoStyleError(f"{path}: no [geo.<slot>] tables")
    if unknown := sorted(
        k for k, v in geo.items() if not isinstance(v, dict) and k not in SETTINGS
    ):
        raise GeoStyleError(f"{path} [geo]: unknown setting(s) {unknown}; known: {list(SETTINGS)}")
    return geo


def _tables(path: Path, slots: Collection[str]) -> dict[str, Any]:
    geo = _geo(path)
    tables = {k: v for k, v in geo.items() if k not in SETTINGS}
    if missing := sorted(set(slots) - set(tables)):
        raise GeoStyleError(f"{path}: no [geo.<slot>] table for drawn slots {missing}")
    if unused := sorted(set(tables) - set(slots)):
        raise GeoStyleError(f"{path}: [geo.<slot>] tables for slots not drawn: {unused}")
    return tables


def _number(where: str, key: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        raise GeoStyleError(f"{where}: {key} {value!r}: a distance in points, more than 0")
    return float(value)


def _placement(path: Path, slot: str, table: Any) -> Placement | None:
    where = f"{path} [geo.{slot}]"
    if not isinstance(table, dict):
        raise GeoStyleError(f"{where}: not a table")
    lattice_keys = sorted(k for k in table if k.startswith("lattice_"))
    if "placement" not in table:
        if lattice_keys:
            raise GeoStyleError(f'{where}: {lattice_keys} given without placement = "lattice"')
        return None
    rule = table["placement"]
    if rule not in RULES:
        raise GeoStyleError(f"{where}: placement {rule!r}: one of {list(RULES)}")
    if rule == PILES:
        if lattice_keys:
            raise GeoStyleError(f'{where}: {lattice_keys} given with placement = "piles"')
        return Placement(PILES)
    assert rule == LATTICE
    if missing := [k for k in LATTICE_REQUIRED if k not in table]:
        raise GeoStyleError(f'{where}: placement = "lattice" needs {missing}')
    order, reserve = table["lattice_order"], table["lattice_reserve_point"]
    if order not in ORDERS:
        raise GeoStyleError(f"{where}: lattice_order {order!r}: one of {list(ORDERS)}")
    if not isinstance(reserve, bool):
        raise GeoStyleError(f"{where}: lattice_reserve_point {reserve!r}: true or false")
    cap = table.get("lattice_max_move")
    return Placement(
        LATTICE,
        pitch=_number(where, "lattice_pitch", table["lattice_pitch"]),
        order=order,
        reserve_point=reserve,
        max_move=None if cap is None else _number(where, "lattice_max_move", cap),
    )


def _look(path: Path, slot: str, table: Any) -> Look:
    where = f"{path} [geo.{slot}]"
    if not isinstance(table, dict):
        raise GeoStyleError(f"{where}: not a table")
    if unknown := sorted(set(table) - set(KEYS) - set(PLACEMENT_KEYS) - set(OPTIONAL_KEYS)):
        known = ", ".join(KEYS + PLACEMENT_KEYS + OPTIONAL_KEYS)
        raise GeoStyleError(f"{where}: unknown keys {unknown} (known: {known})")
    if missing := [k for k in KEYS if k not in table]:
        raise GeoStyleError(f"{where}: missing keys {missing}")
    packing, edge = table["packing"], table["coloured_edge"]
    if packing not in PACKINGS:
        raise GeoStyleError(f"{where}: packing {packing!r}: one of {sorted(PACKINGS)}")
    if not isinstance(edge, str) or not (edge == "none" or _COLOUR.fullmatch(edge)):
        raise GeoStyleError(f"{where}: coloured_edge {edge!r}: '#rrggbb' or 'none'")
    widths = {k: table[k] for k in WIDTHS}
    for key, value in widths.items():
        if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
            raise GeoStyleError(f"{where}: {key} {value!r}: a width in points, 0 or more")
    if widths["uncoloured_edge_width"] == 0:
        # an uncoloured dot is only its ring: at 0 it would vanish from the map
        raise GeoStyleError(f"{where}: uncoloured_edge_width 0 would hide uncoloured dots")
    width = widths["coloured_edge_width"]
    if (edge == "none") != (width == 0):
        raise GeoStyleError(f"{where}: coloured_edge {edge!r} with width {width}")
    fill, ring = table["clade_not_defined_fill"], table["clade_not_defined_edge"]
    if not isinstance(fill, str) or not (fill == "none" or _COLOUR.fullmatch(fill)):
        raise GeoStyleError(f"{where}: clade_not_defined_fill {fill!r}: '#rrggbb' or 'none'")
    if not isinstance(ring, str) or not _COLOUR.fullmatch(ring):
        raise GeoStyleError(f"{where}: clade_not_defined_edge {ring!r}: '#rrggbb'")
    if fill == "none" and widths["clade_not_defined_edge_width"] == 0:
        raise GeoStyleError(f"{where}: clade_not_defined with no fill and no ring would vanish")
    order = table.get("group_order", Look().group_order)
    if order not in GROUP_ORDERS:
        raise GeoStyleError(f"{where}: group_order {order!r}: one of {list(GROUP_ORDERS)}")
    unkeyed = table.get("catch_all_unkeyed", False)
    if not isinstance(unkeyed, bool):
        raise GeoStyleError(f"{where}: catch_all_unkeyed {unkeyed!r}: true or false")
    look = dataclasses.replace(
        Look(), packing=packing, group_order=order, catch_all_unkeyed=unkeyed,
        coloured_edge=edge,
        coloured_edge_width=float(widths["coloured_edge_width"]),
        uncoloured_edge_width=float(widths["uncoloured_edge_width"]),
        clade_not_defined_fill=fill, clade_not_defined_edge=ring,
        clade_not_defined_edge_width=float(widths["clade_not_defined_edge_width"]),
    )  # fmt: skip
    alike = [tuple(str(v).lower() for v in uncoloured_style(look, c)) for c in UNLIKE]
    if alike[0] == alike[1]:
        raise GeoStyleError(
            f"{where}: a dot whose clade is not defined would draw as a not-sequenced one"
        )
    return look


def look_record(look: Look) -> dict[str, Any]:
    """Every drawing parameter a figure was drawn with, for its provenance (design rule 5)."""
    return dataclasses.asdict(look)
