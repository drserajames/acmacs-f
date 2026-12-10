"""The report's geo figures for a window: ``python -m af.geo.build``.

Reads the stores under one guarded read (:meth:`af.store.Store.reading`), colours every
preparation by its clade through the same join and user tables as the maps, and writes per
subtype and month ``<figures>/geo/<slot>/<YYYY-MM>/af/figure.{pdf,i7.json}``, the clade key
``<figures>/geo/clade-key.json`` for the report's geo intro page, and the run record
``<figures>/geo/af-build.json``. Every input is an explicit argument (design rule 4): the
stores, the data checkouts, the coastline, the window, the scheme per subtype row, the
report slot per table subtype, and the round's figure-style file (fonts and per-slot looks).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from af.clades.snapshot import CladeTablesError, CladeTablesSource
from af.geo.dots import GeoDots
from af.geo.figures import clade_key, write_geo_figures
from af.geo.places import NamedPlaces
from af.geo.records import Month, partial_title
from af.geo.signature_table import read_signature_file
from af.geo.style import (
    read_geo_dot_rule,
    read_geo_dots,
    read_geo_looks,
    read_geo_placements,
    read_geo_places,
)
from af.map.colouring import StoreColours
from af.map.config import ColouringConfig
from af.seq.matching_rules import matching_rules
from af.serology.outputs import OutputsReport, make_geo_and_stat
from af.store import Store, StoreError
from af.util.artefacts import sha256_path
from af.util.fonts import load_fonts
from af.util.subtypes import subtypes

# what a geo build reads: tables (the serology staleness guard), serology, sequences, clades
KINDS_READ = frozenset({"tables", "serology", "sequences", "clades"})
# what each figure says of where its colours came from (the run record has the rest)
COLOUR_SOURCE = ("source", "scheme", "user_tables", "clade_tables")


def build_geo(
    store: Store,
    af_data: Path,
    clones: Path | None,
    clade_tables: CladeTablesSource | None,
    coastline: Path,
    first: Month,
    last: Month,
    figures: Path,
    work: Path,
    schemes: Mapping[str, str],
    slots: Mapping[str, str],
    figure_config: Path,
    *,
    ignore_busy: bool = False,
    created: dt.datetime | None = None,
    cutoff: dt.date | None = None,
    allow_empty: Collection[str] = (),
    sequence_pin: Path | None = None,
    signatures: Path | None = None,
    signature_rows: Mapping[str, str] | None = None,
    catch_all_label: str | None = None,
    colour_config: Path | None = None,
    keep_dead_rows: bool = False,
    paint_clade: str = "evidence",
    versions: tuple[tuple[str, str], ...] = (),
) -> dict[str, Any]:
    """Write the geo figures, key and run record; returns the run record.

    Every figure's provenance carries what the report requires of each figure
    (:mod:`af.report.figures`, :mod:`af.report.provenance`): ``created`` (time-zoned; the
    report's "latest" figure per slot is chosen by it) and ``store_refs``, the store versions
    the slot's dots and colours were READ from: serology, and the sequences and clades its
    colours can come from (:meth:`StoreColours.store_refs`), so a stale geo input is refused by
    the report rather than unchecked.

    ``clade_tables``: where the user's clade schemes and groups come from, a snapshot of one
    acmacs-data commit (:mod:`af.clades.snapshot`, Q435); every figure records the commit.

    ``schemes``: subtype row -> scheme name (``{"h3": "clades-v10", ...}``). ``slots``: table
    subtype -> report slot (``{"A(H3N2)": "h3", "B": "bvic", ...}``). A table subtype drawn
    without a slot is an error, as is a slot for one that has no dots (design rule 1).
    ``figure_config``: the round's figure-style file, read before the store is. Each slot is
    drawn with its ``[geo.<slot>]`` look (:func:`af.geo.style.read_geo_looks`), and every
    figure in the round's ``[fonts]`` (:func:`af.util.fonts.load_fonts`), as the maps are; the
    font files go into each figure's provenance. What one dot is comes from its ``[geo]
    dot_rule`` (:func:`af.geo.style.read_geo_dot_rule`, Q647): one per virus, af's rule, unless the
    round asks for AD/ae's one per preparation; recorded as each figure's ``dot_rule``. Where a
    dot goes is af's location tables unless ``[geo] places`` names the round's own file
    (:mod:`af.geo.places`, Q655), recorded with its hash as the figure's ``places``. ``[geo]
    dots`` names the round's whole dot set instead (:mod:`af.geo.dots`), recorded as ``dots``.
    ``sequence_pin``: a past round's pin manifest (:mod:`af.seq.round_pin`), so its geo and stat
    count and colour only the sequence records that round held; its files join the matcher's
    provenance inputs, as the maps' do.

    ``signatures`` with ``signature_rows`` (subtype row -> table key) colours from a round's own
    signature tables instead of from clades (opt-in, Q567/Q587), and then no clade store is read
    at all: ``schemes`` must be empty, and the file and its hash go into every figure's
    provenance. The dots drawn and their placement are unchanged by it; only their colours and
    the key's labels are. ``catch_all_label`` (with ``signatures`` only): the key's word for a
    table's unlabelled catch-all row; without it a slot drawing such dots is refused, as the key
    must show every colour drawn (Sarah, 9 Dec 2026), unless the slot's look leaves the catch-all
    unkeyed (``catch_all_unkeyed``, Q618: "as shipped", for a V round whose shipped key has no
    row for it). That look needs ``signatures`` and no ``catch_all_label``.

    ``colour_config``: the round's ``maps.toml`` when the colour source above was taken from it
    (:func:`maps_colour_source`, ``--maps-config``); recorded with its content hash.
    ``keep_dead_rows``: the maps' ``[colouring] keep_dead_rows`` (opt-in; recorded when on).
    ``paint_clade``: the maps' ``[colouring] paint_clade`` (Q455; ``placement`` opt-in, recorded
    when set), so a virus is painted on a geo page as on the round's maps.
    ``versions``: the maps' ``[colouring] versions``, the sequences and clades versions a past
    round's colours are pinned to (recorded in each figure's ``store_refs`` as read).

    ``cutoff``: the day the data were fetched, for a window whose last month is not over (a
    monthly report, Q243). That month's page says so ("October 2026 (to 21 October)"); a cut-off
    before the last month is refused, since the months after it would be drawn empty.

    ``allow_empty``: slots the round expects even when their subtype has no dots in the window
    (a monthly report's month can have none): drawn as blank maps and recorded as empty. Any
    other slot with no dots is still an error (design rule 1).
    """
    if cutoff is not None and (cutoff.year, cutoff.month) < (last.year, last.month):
        raise ValueError(f"cut-off {cutoff.isoformat()} is before the window's last month {last}")
    if unknown := sorted(set(allow_empty) - set(slots.values())):
        raise ValueError(f"allow_empty names slots that are not drawn: {unknown}")
    if signatures is not None and schemes:
        raise ValueError("a signature table replaces the clade schemes: give one or the other")
    if signatures is not None and not signature_rows:
        raise ValueError("a signature table needs the rows it colours (row -> table key)")
    if signatures is None and (clade_tables is None or clones is None):
        raise ValueError("colouring by clade needs the clade tables and the nomenclature clones")
    if catch_all_label is not None and signatures is None:
        raise ValueError("a catch-all label is a signature table's: give --signature-table too")
    signature_file = read_signature_file(signatures) if signatures is not None else None
    empty_ok = sorted(s for s, slot in slots.items() if slot in allow_empty)
    looks = read_geo_looks(figure_config, set(slots.values()))
    if unkeyed := sorted(s for s, look in looks.items() if look.catch_all_unkeyed):
        if signatures is None:
            raise ValueError(f"catch_all_unkeyed on {unkeyed} is a signature table's catch-all "
                             "row: give --signature-table")  # fmt: skip
        if catch_all_label is not None:
            raise ValueError(f"catch_all_unkeyed on {unkeyed} and a catch-all label: the "
                             "catch-all is either keyed under the label or unkeyed")  # fmt: skip
    placements = read_geo_placements(figure_config, set(slots.values()))
    dot_rule = read_geo_dot_rule(figure_config)  # Q647: V rounds per preparation, as shipped
    places_file = read_geo_places(figure_config)  # Q655: V rounds where AD/ae placed them
    places = NamedPlaces.read(places_file) if places_file is not None else None
    dots_file = read_geo_dots(figure_config)  # V: the shipped system's own dot set
    dots = GeoDots.read(dots_file) if dots_file is not None else None
    fonts = load_fonts(figure_config)
    with store.reading("geo-build", kinds=KINDS_READ, override=ignore_busy) as guard:
        colours = None
        if signature_file is not None:
            report = make_geo_and_stat(
                store, af_data / "rules" / "locations", first, last, work,
                dot_rule=dot_rule, matching=matching_rules(af_data, sequence_pin),
                signatures=signature_file, signature_rows=signature_rows,
                catch_all_label=catch_all_label, empty_subtypes=empty_ok, places=places,
                dots=dots,
            )  # fmt: skip
        else:
            # the maps' one read of the join and the user's tables (design rule 6): a virus is
            # the colour on a geo page that it is on a map
            colours = StoreColours(
                store,
                ColouringConfig(
                    "store", clade_tables, clones, sequence_pin, keep_dead_rows=keep_dead_rows,
                    paint_clade=paint_clade, versions=versions,
                ),
                matching_rules(af_data, sequence_pin), versions=dict(versions) or None,
                ignore_busy=ignore_busy,
            )  # fmt: skip
            report = make_geo_and_stat(
                store, af_data / "rules" / "locations", first, last, work,
                dot_rule=dot_rule, store_colours=colours, schemes=schemes,
                empty_subtypes=empty_ok, places=places, dots=dots,
            )  # fmt: skip
    created = created or dt.datetime.now(dt.UTC)
    if created.tzinfo is None:
        raise ValueError(f"created {created.isoformat()} has no time zone")
    drawn = set(report.geo_docs)
    if missing := sorted(drawn - set(slots)):
        raise ValueError(f"no report slot given for {missing}")
    if unused := sorted(set(slots) - drawn):
        raise ValueError(f"slots given for subtypes with no geo dots: {unused}")
    assert report.coordinates is not None  # set whenever a subtype has a document
    links = report.links
    provenance = {
        "store_read": guard.to_json(),
        "colours_store_read": colours.store_read if colours is not None else None,
        "serology": report.serology.to_json(),
        "refs": links.refs if links is not None else {},
        "clades_behind": {d: list(v) for d, v in links.clades_behind.items()} if links else {},
        "clades_same_content": (
            {d: list(v) for d, v in links.clades_same_content.items()} if links else {}
        ),
        "schemes": dict(schemes),
        "colour_inputs": report.colour_inputs,
        "matching_inputs": report.matching_inputs,
        "location_tables": report.location_tables,
        **({"places": report.places} if report.places else {}),
        **({"dots": report.dots} if report.dots else {}),
        "coastline": {"path": str(coastline), "sha256": sha256_path(coastline)},
        "figure_config": {"path": str(figure_config), "sha256": sha256_path(figure_config)},
        "fonts": fonts.inputs(),
        **(
            {"colour_config": {"path": str(colour_config), "sha256": sha256_path(colour_config)}}
            if colour_config is not None
            else {}
        ),
        **(
            {
                "signature_table": {
                    "path": str(signature_file.path),
                    "sha256": signature_file.sha256,
                    "rows": dict(signature_rows or {}),
                    **({"catch_all_label": catch_all_label} if catch_all_label else {}),
                }
            }
            if signature_file is not None
            else {}
        ),
        **({"keep_dead_rows": True} if keep_dead_rows else {}),
        **({"paint_clade": paint_clade} if paint_clade != "evidence" else {}),
        "dot_rule": report.geo_rule,
        "merges": report.geo_merges,
        "merged_preparations": report.geo_merged_preparations,
    }
    if links is not None and links.withheld:  # records no antigen could match, by rule
        provenance["withheld"] = dict(links.withheld)
    files: list[Path] = []
    key: dict[str, Any] = {}
    record: dict[str, Any] = {"provenance": provenance, "created": created.isoformat(), "slots": {}}
    for subtype, doc in sorted(report.geo_docs.items()):
        slot = slots[subtype]
        all_rows = [r.key for r in subtypes().for_table(subtype, "")]
        rows = [r for r in all_rows if r in report.colour_schemes]
        slot_schemes = [report.colour_schemes[r] for r in rows]
        # the sequence datasets this slot read: every row of its table subtype (a B dot of
        # unknown lineage is placed in a row by the dataset it matched in, and B/Yam dots are
        # drawn uncoloured from their own), plus any dataset its colours came from
        datasets = sorted(
            {d for r in rows for d in report.colour_provenance[r]["datasets"]} | set(all_rows)
        )
        # the slot's own facts, so its how-made note reads them from its figures alone
        slot_provenance = {
            **provenance,
            "created": created.isoformat(),
            "store_refs": (
                colours.store_refs(datasets)
                if colours is not None
                else _signature_store_refs(report, datasets)
            ),
            "table_subtype": subtype,
            "colour_source": {
                r: {k: report.colour_provenance[r].get(k) for k in COLOUR_SOURCE} for r in rows
            },
            "undated": doc["undated"],
            "no_location": len(doc["no_location"]),
            "cutoff": cutoff.isoformat() if cutoff else None,
            "allowed_empty": slot in allow_empty,
        }
        for period in doc["periods"]:
            year, month = (int(x) for x in period["period"].split("-"))
            period["title"] = partial_title(Month(year, month), cutoff)
        with fonts.context():  # the whole drawing: the title's placement measures its ink
            written = write_geo_figures(
                doc, slot, report.coordinates, coastline, figures, slot_provenance,
                look=looks[slot], scheme=", ".join(s.name for s in slot_schemes),
                placement=placements[slot],
            )  # fmt: skip
        files += written.files
        key[slot] = clade_key(doc, slot_schemes, looks[slot])
        record["slots"][slot] = {
            "subtype": subtype,
            "store_refs": slot_provenance["store_refs"],
            "drawn": written.drawn,
            # per month, the dots neighbouring locations cover (af.geo.render.Hiding, Q280)
            "hidden_by_neighbours": {m: h.to_json() for m, h in sorted(written.hiding.items())},
            "no_coordinates": dict(sorted(written.no_coordinates.items())),
            # per month page, the clades its scheme has no row for: drawn dots, gap, warned (Q408)
            "clades_not_in_scheme": dict(sorted(written.scheme_gaps.items())),
            "moved_inside_edge": dict(sorted(written.moved_inside.items())),
            # per month, the placement rule and its cost, when the slot names one (Q280)
            **({"placement": dict(sorted(written.placement.items()))} if written.placement else {}),
            "undated": doc["undated"],
            "no_location": len(doc["no_location"]),
            "empty": not any(written.drawn.values()),
        }
    record["colours"] = {
        row: {"coloured": dict(c.coloured), "uncoloured": dict(c.uncoloured)}
        for row, c in sorted(report.colours.items())
    }
    record["colour_provenance"] = report.colour_provenance
    record["unknown_lineage"] = report.unknown_lineage
    record["coloured_from_partial"] = report.coloured_from_partial
    out = figures / "geo"
    (out / "clade-key.json").write_text(json.dumps(key, indent=1, ensure_ascii=False) + "\n")
    record["files"] = sorted(str(f.relative_to(figures)) for f in files)
    (out / "af-build.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    return record


def _signature_store_refs(report: OutputsReport, datasets: Collection[str]) -> list[dict[str, str]]:
    """The store versions a signature-coloured figure was drawn from: serology, and the sequence
    datasets its dots and colours came from. No clades version: this source reads none."""
    if report.links is None:
        raise StoreError("a signature-coloured figure has no sequence join to cite")
    sequences = report.links.refs["sequences"]
    refs = [report.serology.to_json()]
    return refs + [sequences[d] for d in sorted(sequences) if d in datasets]


@dataclass(frozen=True)
class MapsColourSource:
    """The colour source a round's maps read, for geo to read the same (``--maps-config``)."""

    clade_tables: CladeTablesSource
    clones: Path
    sequence_pin: Path | None
    config: Path
    keep_dead_rows: bool = False
    paint_clade: str = "evidence"
    versions: tuple[tuple[str, str], ...] = ()


def maps_colour_source(
    maps_toml: Path, schemes: Mapping[str, str], af_data: Path, clones: Path | None = None
) -> MapsColourSource:
    """Geo's colours from the place the round's maps take theirs (Sarah, 6 Dec 2026: "Geo maps
    should use colors from the same place as the maps for af"): ``maps.toml``'s ``[colouring]``
    clade tables, nomenclature, sequence pin, ``keep_dead_rows``, ``paint_clade`` and
    ``versions``, one copy of each fact (design rule 6), rather than the same facts repeated on
    geo's command line, where they can drift apart.

    Refused, rather than guessed: a round with no store-coloured map (stand-in maps take their
    colours from charts, which geo has none of); a store map with its own clade tables (geo has
    one source per round); scheme names that are not exactly the store maps' ``clade_scheme``
    set; and an ``af_data`` or nomenclature given to geo that differs from the maps'. A map's
    subtype is known only from its chart, so the schemes are checked as a set, not per subtype.
    """
    from af.map.roundconfig import load_maps_config

    config, _ = load_maps_config(maps_toml)
    colouring = config.colouring
    store_maps = [m for m in config.maps if config.colour_source(m) == "store"]
    if not store_maps:
        raise ValueError(
            f"{maps_toml}: no map is coloured from the store, so there is no maps colour source "
            "for geo to follow (stand-in maps take their colours from their charts)"
        )
    if missing := colouring.missing_for_store():
        raise ValueError(f"{maps_toml}: [colouring] has no {', '.join(missing)}")
    if own := [m.folder for m in store_maps if m.clade_tables is not None]:
        raise ValueError(
            f"{maps_toml}: these maps set their own clade_tables, and geo has one source per "
            f"round: {', '.join(own)}"
        )
    map_schemes = sorted({m.clade_scheme for m in store_maps})
    if sorted(set(schemes.values())) != map_schemes:
        raise ValueError(
            f"geo schemes {sorted(set(schemes.values()))} are not the store-coloured maps' "
            f"{map_schemes} ({maps_toml})"
        )
    if config.af_data is not None and config.af_data.resolve() != Path(af_data).resolve():
        raise ValueError(f"--af-data {af_data} is not the maps' af_data {config.af_data}")
    assert colouring.clade_tables is not None and colouring.nomenclature is not None
    if clones is not None and Path(clones).resolve() != colouring.nomenclature.resolve():
        raise ValueError(
            f"--clones {clones} is not the maps' [colouring] nomenclature {colouring.nomenclature}"
        )
    return MapsColourSource(
        colouring.clade_tables,
        colouring.nomenclature,
        colouring.sequence_pin,
        Path(maps_toml),
        colouring.keep_dead_rows,
        colouring.paint_clade,
        colouring.versions,
    )


def _pairs(values: Sequence[str], what: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for value in values:
        name, sep, target = value.partition("=")
        if not sep or not name or not target:
            raise SystemExit(f"--{what} {value!r}: expected NAME=VALUE")
        if name in out:
            raise SystemExit(f"--{what} {name!r} given twice")
        out[name] = target
    return out


def _month(text: str) -> Month:
    year, sep, month = text.partition("-")
    if not sep or not (year.isdigit() and month.isdigit()):
        raise argparse.ArgumentTypeError(f"{text!r}: expected YYYY-MM")
    return Month(int(year), int(month))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--af-data", type=Path, required=True, help="acmacs-f-data checkout")
    parser.add_argument(
        "--clones", type=Path,
        help="clade nomenclature clones (with --maps-config: the maps' own, or the same path)",
    )  # fmt: skip
    tables = parser.add_mutually_exclusive_group(required=True)
    tables.add_argument(
        "--maps-config", type=Path, metavar="MAPS_TOML",
        help="colour as the round's maps do: [colouring] clade tables, nomenclature and sequence "
        "pin from this maps.toml; --scheme must name the store-coloured maps' schemes",
    )  # fmt: skip
    tables.add_argument(
        "--clade-tables", type=Path,
        help="a past round: the clade-tables snapshot it names (acmacs-f-data/clade-tables/<c>)",
    )  # fmt: skip
    tables.add_argument(
        "--clade-tables-live", type=Path, metavar="ACMACS_DATA",
        help="the live round: snapshot acmacs-data's HEAD into --clade-tables-into",
    )  # fmt: skip
    tables.add_argument(
        "--signature-table", type=Path, metavar="JSON",
        help="colour from a round's own signature table instead of from clades (Q567/Q587): "
        "no clade store is read, and --scheme must be left out",
    )  # fmt: skip
    parser.add_argument(
        "--signature", action="append", default=[], metavar="ROW=KEY",
        help="with --signature-table: the table each subtype row is coloured from",
    )  # fmt: skip
    parser.add_argument(
        "--catch-all-label", metavar="WORDS",
        help="with --signature-table: the key's word for the table's unlabelled catch-all "
        "row (Q618)",
    )  # fmt: skip
    parser.add_argument("--clade-tables-into", type=Path, help="with --clade-tables-live")
    parser.add_argument("--coastline", type=Path, required=True, help="Natural Earth .shp")
    parser.add_argument("--first", type=_month, required=True, help="YYYY-MM")
    parser.add_argument("--last", type=_month, required=True, help="YYYY-MM")
    parser.add_argument("--figures", type=Path, required=True, help="the report's figure root")
    parser.add_argument("--work", type=Path, required=True, help="scratch for records and stat")
    parser.add_argument("--scheme", action="append", default=[], help="ROW=SCHEME, per row")
    parser.add_argument("--slot", action="append", default=[], help="TABLE_SUBTYPE=SLOT")
    parser.add_argument(
        "--figure-config", type=Path, required=True,
        help="the round's figures.toml: [fonts] and [geo.<slot>] looks",
    )  # fmt: skip
    parser.add_argument(
        "--cutoff", type=dt.date.fromisoformat,
        help="YYYY-MM-DD the data were fetched, when the last month is not over",
    )  # fmt: skip
    parser.add_argument(
        "--allow-empty", action="append", default=[], metavar="SLOT",
        help="a slot drawn as blank maps when its subtype has no dots in the window",
    )  # fmt: skip
    parser.add_argument(
        "--sequence-pin", type=Path,
        help="a past round's sequence pin manifest (af.seq.round_pin): colour only by the "
        "sequence records that round held",
    )  # fmt: skip
    parser.add_argument("--ignore-busy", action="store_true", help="diagnosis only")
    args = parser.parse_args(argv)
    schemes = _pairs(args.scheme, "scheme")
    clones, sequence_pin, colour_config, keep_dead = args.clones, args.sequence_pin, None, False
    paint_clade = "evidence"
    versions: tuple[tuple[str, str], ...] = ()
    signature_rows = _pairs(args.signature, "signature")
    if args.signature_table is not None:
        source = None
        if schemes:
            parser.error("--signature-table replaces the clade schemes: drop --scheme")
        if not signature_rows:
            parser.error("--signature-table needs --signature ROW=KEY for each row it colours")
    elif args.signature or args.catch_all_label is not None:
        parser.error("--signature and --catch-all-label are for --signature-table")
    elif args.maps_config is not None:
        if args.sequence_pin is not None or args.clade_tables_into is not None:
            parser.error("with --maps-config the sequence pin and clade tables are the maps'")
        try:
            maps = maps_colour_source(args.maps_config, schemes, args.af_data, args.clones)
        except ValueError as exc:
            parser.error(str(exc))
        source, clones, sequence_pin = maps.clade_tables, maps.clones, maps.sequence_pin
        colour_config, keep_dead = maps.config, maps.keep_dead_rows
        paint_clade, versions = maps.paint_clade, maps.versions
    else:
        if clones is None:
            parser.error("--clones is required without --maps-config")
        try:
            source = CladeTablesSource(
                args.clade_tables, args.clade_tables_live, args.clade_tables_into
            )
        except CladeTablesError as exc:
            parser.error(f"{exc} (--clade-tables-live needs --clade-tables-into, and only it does)")
    record = build_geo(
        Store.open(args.store), args.af_data, clones, source, args.coastline,
        args.first, args.last, args.figures, args.work, schemes,
        _pairs(args.slot, "slot"), args.figure_config, ignore_busy=args.ignore_busy,
        cutoff=args.cutoff, allow_empty=args.allow_empty, sequence_pin=sequence_pin,
        colour_config=colour_config, keep_dead_rows=keep_dead, paint_clade=paint_clade,
        versions=versions, signatures=args.signature_table, signature_rows=signature_rows,
        catch_all_label=args.catch_all_label,
    )  # fmt: skip
    for slot, info in record["slots"].items():
        print(f"{slot:6s} {sum(info['drawn'].values()):6d} dots  {info['drawn']}")
        if "placement" in info:
            first = next(iter(info["placement"].values()))
            print(f"{'':6s} placed by {first['rule']}: " + ", ".join(
                f"{m} {p['locations_off_point']} off their point, p90 {p['move_km']['p90']:,.0f} km"
                for m, p in info["placement"].items()
            ))  # fmt: skip
        hidden = info["hidden_by_neighbours"].values()
        unreadable = sum(h["mostly_covered"] for h in hidden)
        if unreadable:  # said out loud, as the unpainted clades are: never a silent count
            places = sum(h["invisible_locations"] for h in hidden)
            print(
                f"{'':6s} {unreadable:6d} of those dots are covered by a neighbouring "
                f"location's, {places} location(s) entirely"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
