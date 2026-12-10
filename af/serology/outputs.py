"""Geo maps and stat tables for one window, from the stores: the entry point reports call.

Everything is read from published store versions (serology, sequences) and explicit
files (the coastline, af's own location tables through :mod:`af.seq.locations`), so a report
built from the same refs and tables gets the same figures. Where a dot is drawn, and which
region an antigen counts under, both come from the sequence workstream's location lookup,
keyed by the location part of the strain name: one vocabulary (GISAID's regions) for geo and
stat. af no longer reads locationdb here (Sarah: "af should not use locationdb"); the
content hash of each location table is recorded in the report, so a map can be traced to the
table version it was drawn from.

Colours: ``colouring`` gives, per subtype row of the subtype table (``af/subtypes.toml``:
"h1", "h3", "bvic"), a colour scheme with its clade set and groups (:mod:`af.clades.colours`).
A preparation's row is its table subtype and lineage; a B preparation whose tables leave the
lineage unknown takes the lineage of the sequence it matched. A row without clade labels
(B/Yam) is uncoloured with that reason. Each antigen is matched to its sequence
(:mod:`af.serology.joins`, the sequence workstream's matcher, told by ``matching``: the rule
tables :func:`af.seq.matching_rules.matching_rules` reads, the same ones the maps read, with
their hashes in the report), the clade comes from the clade
store, and the aligned sequence from the sequence store, so groups defined by substitutions
are tested on the virus's own sequence. Without ``colouring`` every dot is uncoloured, on
purpose; a subtype missing from it is uncoloured too, and the report says so.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from af.clades.colours import ColourScheme
from af.clades.groups import GroupSet
from af.clades.importer import UserClades
from af.clades.nomenclature import CladeSet
from af.clades.sequence import AlignedSequence, GapSupport
from af.geo.colours import (
    NOT_SEQUENCED,
    STATE_NO_ASSIGNMENT,
    STATE_NOMENCLATURE_NONE,
    STATE_UNRESOLVED,
    UNCOLOURED,
    ColourCounts,
    DotStyle,
    dot_styles,
)
from af.geo.dots import GeoDots
from af.geo.places import NamedPlaces
from af.geo.records import DotRule, Month, geo_counts, months, to_i7
from af.geo.signature_table import SignatureFile, legend_scheme, signature_styles
from af.seq import locations
from af.seq.matching_rules import MatchingRules
from af.serology import query
from af.serology.joins import (
    LinkCounts,
    PreparationSequence,
    link_from_store,
    preparation_sequences,
)
from af.serology.query import Preparation
from af.serology.rows import IdentityRules
from af.serology.update import require_current
from af.stat.counts import stat_counts
from af.stat.output import Previous, write_stat
from af.store import ExternalInput, Store, StoreError, StoreRef
from af.util.artefacts import sha256_path
from af.util.subtypes import Subtype, SubtypeError, subtypes

if TYPE_CHECKING:
    from af.clades.snapshot import CladeTables
    from af.map.colouring import StoreColours


@dataclass(frozen=True)
class SubtypeColouring:
    """How one subtype's dots are coloured: a scheme and the clade set (and groups) it uses."""

    scheme: ColourScheme
    clade_set: CladeSet
    group_set: GroupSet | None = None
    inputs: tuple[ExternalInput, ...] = ()  # the user's tables the scheme was read from
    source: str = ""  # "acmacs-data@<commit>": the clade-tables snapshot the scheme came from


@dataclass
class OutputsReport:
    serology: StoreRef
    files: list[Path] = field(default_factory=list)
    # table subtype -> its I7 geo document (af.geo.records.to_i7), for the caller that draws
    # each month as a report figure (af.geo.figures); nothing is drawn here
    geo_docs: dict[str, dict[str, Any]] = field(default_factory=dict)
    # subtype row -> the provenance StoreColours.for_preparations gave (store colouring only)
    colour_provenance: dict[str, dict[str, Any]] = field(default_factory=dict)
    colour_schemes: dict[str, Any] = field(default_factory=dict)  # row -> af.map.style.ColourScheme
    geo_rule: str = ""  # af.geo.records.DotRule value the dots were counted under
    # DotRule.VIRUS: subtype -> how each drawn virus's colour was decided -> viruses
    geo_merges: dict[str, dict[str, int]] = field(default_factory=dict)
    geo_merged_preparations: dict[str, int] = field(default_factory=dict)  # subtype -> preps
    # where each location was drawn (the sequence workstream's lookup), for the same caller
    coordinates: Callable[[str], tuple[float, float] | None] | None = None
    geo_not_counted: dict[str, Any] = field(default_factory=dict)  # undated / no location
    places: dict[str, object] = field(default_factory=dict)  # NamedPlaces.record(), Q655
    dots: dict[str, object] = field(default_factory=dict)  # GeoDots.record(): V's own dot set
    stat_unknown_region: dict[str, int] = field(default_factory=dict)
    lookup: dict[str, object] = field(default_factory=dict)
    location_tables: dict[str, str] = field(default_factory=dict)  # file -> sha256
    colour_inputs: dict[str, str] = field(default_factory=dict)  # scheme source -> sha256
    matching_inputs: dict[str, str] = field(default_factory=dict)  # matcher's table -> sha256
    matching_rules: dict[str, int] = field(default_factory=dict)  # rows per matcher table
    links: LinkCounts | None = None  # antigen -> sequence matching, when colouring
    colours: dict[str, ColourCounts] = field(default_factory=dict)  # subtype row -> counts
    uncoloured_subtypes: list[str] = field(default_factory=list)  # rows given no colouring
    # subtype row -> coloured dots judged from a partially translated protein (aa_partial):
    # their chosen sequence, or, with none chosen (a tie, two records), one of the candidates
    coloured_from_partial: dict[str, int] = field(default_factory=dict)
    # table subtype -> preparations left uncoloured because no row could be told: a B
    # preparation of unknown lineage with no matched sequence to say which
    unknown_lineage: dict[str, int] = field(default_factory=dict)


def _table_subtypes(names: Collection[str]) -> list[str]:
    """Those of ``names`` that are table subtypes af knows (the rest a caller refuses)."""
    known = []
    for name in names:
        try:
            subtypes().table_subtype(name)
        except SubtypeError:
            continue
        known.append(name)
    return known


def make_geo_and_stat(
    store: Store,
    location_tables: Path,
    first: Month,
    last: Month,
    out_dir: Path,
    *,
    previous_stat: Previous | None = None,
    colouring: Mapping[str, SubtypeColouring] | None = None,
    matching: MatchingRules | None = None,
    split_by_lineage: tuple[str, ...] | None = None,
    identity_rules: IdentityRules | None = None,
    dot_rule: DotRule = DotRule.PREPARATION,
    store_colours: StoreColours | None = None,
    schemes: Mapping[str, str] | None = None,
    signatures: SignatureFile | None = None,
    signature_rows: Mapping[str, str] | None = None,
    catch_all_label: str | None = None,
    empty_subtypes: Collection[str] = (),
    places: NamedPlaces | None = None,
    dots: GeoDots | None = None,
) -> OutputsReport:
    """Write ``geo/<st>-records.json`` and ``stat/`` for a window, and return each subtype's geo
    document for :mod:`af.geo.build` to draw. The pages are drawn there only, once, with the
    slot's look and fonts (:func:`af.geo.figures.write_geo_figures`).

    ``signatures`` with ``signature_rows`` (subtype row -> table key) colours from a round's own
    signature tables instead of from clades (opt-in, Q567/Q587): the only colour source here
    that reads no clade store at all. It needs ``matching``, and excludes the other two.
    ``catch_all_label``: the key's word for a table's unlabelled catch-all row (Q618), whose
    dots are otherwise drawn with no key row and refused by the key.

    ``places``: the round's own place for each virus (Q655, :mod:`af.geo.places`) instead of the
    location word of its name through ``location_tables``. Geo only: stat's regions are af's.

    ``dots``: the round's own geo dots (:mod:`af.geo.dots`): which dots, where, in what colour,
    from the file alone; the serology store still gives stat and the key's rows, never a dot.

    ``empty_subtypes``: table subtypes drawn even when the window has no dots for them (blank
    maps, as ae drew an empty month), for a caller that expects a page whatever the data; any
    other subtype appears only when it has dots.

    Refuses when ``serology/all`` is behind the tables store (:func:`require_current`; the
    identity rules it must have been built with default to the chain rules).
    """
    require_current(store, identity_rules)
    serology = store.current("serology", "all")
    con = query.connect(store.resolve(serology))
    tables = locations.LocationTables.read(location_tables)
    lookup = locations.places_from_store(store, subtypes().keys(), tables)
    preps, uses = query.preparations(con), query.serum_uses(con)
    report = OutputsReport(
        serology=serology,
        lookup=lookup.counts.to_json(),
        location_tables={
            name: sha256_path(location_tables / name)
            for name in ("countries.tsv", "regions.tsv", "places.tsv")
        },
    )

    style_of = None
    if signatures is not None:
        if store_colours is not None or colouring is not None:
            raise ValueError("signatures is a colour source of its own, not with the clade ones")
        if matching is None or signature_rows is None:
            raise ValueError("signatures needs matching rules and signature_rows (row -> table)")
        style_of = _signature_styles(
            store, con, preps, signatures, signature_rows, matching, report, catch_all_label
        )
    elif store_colours is not None:
        # the maps' one read of the join and the user's tables (design rule 6)
        if colouring is not None or schemes is None:
            raise ValueError("store_colours needs schemes (row -> scheme name), not colouring")
        if store_colours.serology != serology:
            raise StoreError(
                f"store colours read serology {store_colours.serology}, geo reads {serology}"
            )
        style_of = _store_styles(store_colours, schemes, preps, report)
    elif colouring is not None:
        if matching is None:
            raise ValueError("colouring needs matching rules (af.seq.matching_rules)")
        style_of = _styles(store, con, preps, colouring, matching, report)
    if dots is not None and places is not None:
        raise ValueError("a dots file places its own dots: give it or a places file, not both")
    location_of = places.location_of if places is not None else locations.name_location
    if dots is not None:
        geo = dots.counts(months(first, last), _table_subtypes(dots.subtypes()))
        report.dots = dots.record()
    else:
        geo = geo_counts(
            preps, first, last, location_of, dot_rule, style_of=style_of,
            class_of=_passage_classes(con) if dot_rule is DotRule.VIRUS else None,
        )  # fmt: skip
    report.geo_rule = dot_rule.value
    if places is not None:
        report.places = places.record()
        if places.asked and not places.asked & places.location.keys():  # design rule 1
            raise ValueError(f"{places.path} names none of the {len(places.asked)} viruses asked")
    report.geo_merges = {s: dict(c) for s, c in sorted(geo.merges.items())}
    report.geo_merged_preparations = dict(geo.merged_preparations)
    geo_dir = out_dir / "geo"
    geo_dir.mkdir(parents=True, exist_ok=True)
    for subtype in sorted({s for s, _, _, _ in geo.dots} | set(empty_subtypes)):
        prefix = subtypes().table_subtype(subtype).geo
        doc = to_i7(geo, subtype)
        report.geo_docs[subtype] = doc
        records = geo_dir / f"{prefix}-records.json"
        records.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        report.coordinates = (
            dots.coordinates
            if dots is not None
            else places.coordinates
            if places is not None
            else lookup.coordinates
        )
        report.files.append(records)
    report.geo_not_counted = {
        "undated": dict(geo.undated),
        "no_location": len(geo.no_location),
    }

    def region(location: str) -> str | None:
        found = lookup.lookup(location)
        return found.region if found is not None else None

    counts = stat_counts(
        preps, uses, first, last, locations.name_location, region,
        split_by_lineage=(
            subtypes().split_by_lineage() if split_by_lineage is None else split_by_lineage
        ),
    )  # fmt: skip
    report.files += write_stat(counts, first, last, out_dir / "stat", previous_stat)
    report.stat_unknown_region = dict(counts.unknown_continent)
    return report


def _passage_classes(con: Any) -> Any:
    """Each preparation's passage class, as the tables store gives its rows; a preparation's
    rows share one passage, so they share one class."""
    classes = {
        (subtype, name, reassortant or "", tuple(annotations or ()), passage): kind
        for subtype, name, reassortant, annotations, passage, kind in con.execute(
            "SELECT t.subtype, a.name, a.reassortant, a.annotations, a.identity_passage, "
            "min(coalesce(a.passage_class, 'unknown')) FROM antigens a "
            "JOIN tables t USING (table_id) GROUP BY ALL"
        ).fetchall()
    }

    def class_of(prep: Preparation) -> str:
        return classes.get(prep.key(), "unknown")

    return class_of


def _store_styles(
    colours: StoreColours,
    schemes: Mapping[str, str],
    preps: list[Preparation],
    report: OutputsReport,
) -> Any:
    """Each preparation's dot style from the maps' StoreColours: per subtype row, every
    preparation of that row through :meth:`StoreColours.for_preparations`, so a virus is the
    colour on a geo page that it is on a map (Sarah, Q46; one copy of the rule)."""
    report.links = colours.links
    report.matching_inputs = colours.rules.provenance()
    report.matching_rules = colours.rules.counts()
    links = colours.sequences
    rows = {p.key(): _row_of(p, links) for p in preps}
    by_row: dict[str, list[Any]] = {}
    for key, row in rows.items():
        if row is not None:
            by_row.setdefault(row, []).append(key)
    styles: dict[Any, DotStyle] = {}
    for row, keys in sorted(by_row.items()):
        if row not in schemes or row not in labelled_rows():
            continue
        found = colours.for_preparations(keys, row, schemes[row])
        styles.update(zip(keys, found.styles, strict=True))
        p = found.provenance
        report.colours[row] = ColourCounts(Counter(p["coloured"]), Counter(p["uncoloured"]))
        report.colour_provenance[row] = p
        report.colour_schemes[row] = found.scheme
    report.uncoloured_subtypes = sorted(set(by_row) - set(schemes))
    counted: set[Any] = set()

    def uncoloured(row: str, reason: str, key: Any) -> DotStyle:
        if key not in counted:  # once per preparation, as for_preparations counts
            counted.add(key)
            report.colours.setdefault(row, ColourCounts()).uncoloured[reason] += 1
        return UNCOLOURED

    def style(prep: Preparation) -> DotStyle:
        key = prep.key()
        return sequence_state(styled(prep, key), links.get(key))

    def styled(prep: Preparation, key: Any) -> DotStyle:
        row = rows[key]
        if row is None:
            if key not in counted:
                counted.add(key)
                report.unknown_lineage[prep.subtype] = (
                    report.unknown_lineage.get(prep.subtype, 0) + 1
                )
            return UNCOLOURED
        if key in styles:
            return styles[key]
        if row not in labelled_rows():
            return uncoloured(row, f"no clade labels for {subtypes().by_key(row).name}", key)
        return uncoloured(row, "no colour scheme given", key)

    return style


def sequence_state(dot: DotStyle, linked: PreparationSequence | None) -> DotStyle:
    """``dot``, or :data:`NOT_SEQUENCED` when it is uncoloured and its preparation reached no
    sequence: no matched record, no rows naming different ones, no tie (Sarah, Q215: "mark
    unsequenced & clade not defined on different lines"). An uncoloured dot that did reach one
    is a clade not defined; where its style gives no reason, the record's own is added (no clade
    row, the nomenclature names none, not resolved to one record), so the key can say why."""
    if dot.colour is not None or dot.state:
        return dot
    if linked is None or not (
        linked.epi_isl is not None or linked.conflict or linked.tied or linked.alternatives
    ):
        return NOT_SEQUENCED
    if linked.epi_isl is None:
        return DotStyle("", None, state=STATE_UNRESOLVED)
    if linked.clade is None:
        return DotStyle("", None, state=STATE_NO_ASSIGNMENT)
    if linked.clade == "":
        return DotStyle("", None, state=STATE_NOMENCLATURE_NONE)
    return dot  # another reason (no aligned sequence, proxy pairing unused, no labels)


def _styles(
    store: Store,
    con: Any,
    preps: list[Preparation],
    colouring: Mapping[str, SubtypeColouring],
    matching: MatchingRules,
    report: OutputsReport,
) -> Any:
    """Match antigens to sequences and clades, and give each preparation its dot style."""
    report.links = link_from_store(con, store, matching, with_clades=True)
    report.matching_inputs = matching.provenance()
    report.matching_rules = matching.counts()
    links = preparation_sequences(con, matching.passages)
    aligned = aligned_sequences(store, con, report.links)
    styles = {}
    for row, setting in colouring.items():
        styles[row], report.colours[row] = dot_styles(
            links, aligned.get_pair, setting.scheme, setting.clade_set, setting.group_set
        )
    rows = {p.key(): _row_of(p, links) for p in preps}
    report.uncoloured_subtypes = sorted({r for r in rows.values() if r} - set(colouring))
    report.colour_inputs = {
        str(item.path): item.sha256 for setting in colouring.values() for item in setting.inputs
    }
    seen: set[tuple[str, str, str, tuple[str, ...], str]] = set()
    partial_seen: set[tuple[str, str, str, tuple[str, ...], str]] = set()

    def uncoloured(row: str, reason: str, key: Any) -> DotStyle:
        if key not in seen:  # counted once per preparation, as dot_styles counts
            seen.add(key)
            report.colours.setdefault(row, ColourCounts()).uncoloured[reason] += 1
        return UNCOLOURED

    def style(prep: Preparation) -> DotStyle:
        key = prep.key()
        return sequence_state(styled(prep, key), links.get(key))

    def styled(prep: Preparation, key: Any) -> DotStyle:
        row = rows[key]
        if row is None:
            if key not in seen:
                seen.add(key)
                report.unknown_lineage[prep.subtype] = (
                    report.unknown_lineage.get(prep.subtype, 0) + 1
                )
            return UNCOLOURED
        found = styles.get(row)
        if found is not None:
            dot = found(prep)
            linked = links.get(key)
            if dot.label and key not in partial_seen and _uses_partial(linked, aligned.partial):
                partial_seen.add(key)
                report.coloured_from_partial[row] = report.coloured_from_partial.get(row, 0) + 1
            return dot
        if row not in labelled_rows():
            return uncoloured(row, f"no clade labels for {subtypes().by_key(row).name}", key)
        return uncoloured(row, "no colour scheme given", key)

    return style


def _signature_styles(
    store: Store,
    con: Any,
    preps: list[Preparation],
    signatures: SignatureFile,
    signature_rows: Mapping[str, str],
    matching: MatchingRules,
    report: OutputsReport,
    catch_all_label: str | None = None,
) -> Any:
    """Match antigens to sequences, and give each preparation its style from its row's table.

    The join is the sequences-only one: no clade store is read, because a signature table names
    no clade. The aligned nucleotides come too, since a table may test nucleotide loci.
    """
    report.links = link_from_store(con, store, matching, with_clades=False)
    report.matching_inputs = matching.provenance()
    report.matching_rules = matching.counts()
    links = preparation_sequences(con, matching.passages)
    aligned = aligned_sequences(store, con, report.links, with_nucleotides=True)
    styles = {}
    for row, table_key in signature_rows.items():
        table = signatures.table_for(row, table_key)
        styles[row], report.colours[row] = signature_styles(
            links, aligned.get_pair, table, catch_all_label
        )
        report.colour_schemes[row] = legend_scheme(table_key, table, catch_all_label)
        report.colour_provenance[row] = {
            "source": "signature_table",
            "scheme": table_key,
            "user_tables": None,
            "clade_tables": None,
            "signature_table": {"path": str(signatures.path), "sha256": signatures.sha256},
            "datasets": [row],
            "rows_in_table": len(table.rows),
            **({"catch_all_label": catch_all_label} if catch_all_label else {}),
        }
    rows = {p.key(): _row_of(p, links) for p in preps}
    report.uncoloured_subtypes = sorted({r for r in rows.values() if r} - set(signature_rows))
    report.colour_inputs = {str(signatures.path): signatures.sha256}
    unknown: set[Any] = set()

    def style(prep: Preparation) -> DotStyle:
        key = prep.key()
        row = rows[key]
        if row is None:
            if key not in unknown:
                unknown.add(key)
                report.unknown_lineage[prep.subtype] = (
                    report.unknown_lineage.get(prep.subtype, 0) + 1
                )
            return UNCOLOURED
        found = styles.get(row)
        return found(prep) if found is not None else UNCOLOURED

    return style


def _uses_partial(linked: PreparationSequence | None, partial: frozenset[tuple[str, str]]) -> bool:
    """Whether a dot's colour rests on a partially translated protein: its chosen sequence is
    one, or, with none chosen (a refused tie, rows naming two records), one of the candidates
    whose agreement or rank coloured it is."""
    if linked is None:
        return False
    if linked.epi_isl is not None:
        return (linked.epi_isl, linked.accession) in partial
    return any((c.epi_isl, c.accession) in partial for c in linked.tied or linked.alternatives)


def _row_of(prep: Preparation, links: Mapping[Any, PreparationSequence]) -> str | None:
    """The subtype row a preparation is: from its table subtype and lineage, or, for a B
    preparation whose tables leave the lineage unknown, the sequence dataset it matched in.
    None when neither tells (no such subtype, or no match to say which lineage)."""
    try:
        rows = subtypes().for_table(prep.subtype, prep.lineage)
    except SubtypeError:
        return None
    if len(rows) == 1:
        return rows[0].key
    found = links.get(prep.key())
    matched = [r.key for r in rows if found is not None and r.key in found.datasets]
    return matched[0] if len(matched) == 1 else None


class AlignedSequences(dict[tuple[str, str], AlignedSequence]):
    """(epi_isl, accession) -> aligned sequence, with the two-argument lookup dot_styles takes.

    ``partial`` names the sequences whose protein is only part translated (the sequence
    store's ``aa_partial``: a CDS that failed is all "X", unobservable), so a report can say
    how many dots were coloured from one.
    """

    def __init__(
        self,
        items: Mapping[tuple[str, str], AlignedSequence] = {},  # noqa: B006 (read only)
        partial: frozenset[tuple[str, str]] = frozenset(),
    ) -> None:
        super().__init__(items)
        self.partial = partial

    def get_pair(self, epi_isl: str, accession: str) -> AlignedSequence | None:
        return self.get((epi_isl, accession))


def aligned_sequences(
    store: Store, con: Any, links: LinkCounts, *, with_nucleotides: bool = False
) -> AlignedSequences:
    """Aligned amino acids of every sequence an antigen matched (doubtful matches included:
    colouring uses those ae uses) or tied on, from the sequence store (Q81).

    Nextclade alignments of observed sequences: a gap there is a deletion. Needs the
    ``antigen_sequences`` view (:func:`af.serology.joins.link_sequences`). Public because
    the antigenic maps colour through the same path as geo (Q46). ``links`` is that join's
    result: the alignments come from the sequence versions it read (``links.refs``), pinned
    or CURRENT, never from a version the join did not see.

    ``with_nucleotides`` (opt-in) reads the aligned nucleotides too, for a caller whose colour
    definition tests nucleotide loci (:mod:`af.geo.signature_table`). It is off by default
    because a clade locus that is unobservable without them must stay unobservable: switching
    it on for the clade path would silently recolour maps and pages already drawn.
    """
    if "sequences" not in links.refs:
        raise StoreError("aligned_sequences needs the refs of a link_from_store join")
    paths = [
        path.as_posix()
        for ref in (StoreRef.from_json(r) for r in links.refs["sequences"].values())
        for path in sorted((store.resolve(ref) / "sequences").glob("*/*.parquet"))
    ]
    described = con.execute(
        "DESCRIBE SELECT * FROM read_parquet(?, union_by_name = true)", [paths]
    ).fetchall()
    columns = {row[0] for row in described}
    # versions built before aa_partial existed have no partial proteins: none was stored
    partial = "coalesce(s.aa_partial, false)" if "aa_partial" in columns else "false"
    nucleotides = "s.nuc_aligned" if with_nucleotides and "nuc_aligned" in columns else "NULL"
    if with_nucleotides and nucleotides == "NULL":
        raise StoreError(f"sequence versions {sorted(links.refs['sequences'])}: no nuc_aligned")
    rows = con.execute(
        f"SELECT s.epi_isl, s.accession, s.aa_aligned, {partial}, {nucleotides} "
        "FROM read_parquet(?, union_by_name = true) s "
        "JOIN (SELECT epi_isl, accession FROM antigen_sequences "
        "      WHERE status IN ('matched', 'doubtful') "
        "      UNION SELECT unnest(tied, recursive := true) FROM antigen_sequences) m "
        "USING (epi_isl, accession) WHERE s.aa_aligned IS NOT NULL",
        [paths],
    ).fetchall()
    return AlignedSequences(
        {
            (e, a): AlignedSequence(aa, nucleotides=nuc, gaps=GapSupport.OBSERVED)
            for e, a, aa, _, nuc in rows
        },
        partial=frozenset((e, a) for e, a, _, part, _nuc in rows if part),
    )


def labelled_rows() -> tuple[str, ...]:
    """The subtype rows (``af/subtypes.toml`` keys) that have clade labels, in table order."""
    from af.clades.subtypes import clade_facts

    return tuple(row.key for row in subtypes() if clade_facts(row.name).labels)


def clade_colouring(
    store: Store,
    clones: Path,
    tables: CladeTables,
    schemes: Mapping[str, str],
) -> dict[str, SubtypeColouring]:
    """Per subtype row, the clade colouring geo uses (Sarah, Q46: by clade for now).

    ``schemes`` names the scheme per subtype row (``af/subtypes.toml`` key: ``{"h3":
    "clades-v10", "bvic": "clades-v2"}``). A row without clade labels (B/Yam) is an error
    naming the reason, never an empty scheme. The user's schemes and groups are read once, from
    the clade-tables snapshot ``tables``, on this run (:func:`af.clades.importer.read_user_clades`),
    the same path the antigenic maps use, so geo and maps cannot colour a clade differently; see
    :func:`subtype_colouring`.

    This is the seam for other colourings later (the antigenic maps' extra colouring):
    anything that yields a :class:`SubtypeColouring`.
    """
    user = read_clade_tables(store, clones, tables, list(schemes))
    return {row: subtype_colouring(store, clones, user, row, name) for row, name in schemes.items()}


def read_clade_tables(
    store: Store,
    clones: Path,
    tables: CladeTables,
    rows: Sequence[str],
    clade_refs: Mapping[str, StoreRef] | None = None,
    *,
    keep_dead_rows: bool = False,
) -> UserClades:
    """The user's schemes and groups, read once, for the clade sets of these subtype rows.

    Read once per run and handed to :func:`subtype_colouring` for every figure (geo per
    subtype, maps per map), so every figure of a run is coloured from the same read.
    ``clade_refs`` (row -> clades version) are the versions to judge by, e.g. the ones a join
    read; a row without one reads CURRENT. ``keep_dead_rows``: see
    :func:`af.clades.importer.read_user_clades` (opt-in; maps only, by their config).
    """
    from af.clades.importer import read_user_clades

    refs = clade_refs or {}
    return read_user_clades(
        tables,
        {_labelled(row).name: clade_set_of(store, clones, row, refs.get(row)) for row in rows},
        keep_dead_rows=keep_dead_rows,
    )


def subtype_colouring(
    store: Store,
    clones: Path,
    user: UserClades,
    row: str,
    scheme_name: str,
    clade_ref: StoreRef | None = None,
) -> SubtypeColouring:
    """One subtype row's colouring with one named scheme from ``user``.

    The clade set is the one the current ``clades/<row>`` table was labelled with
    (:func:`clade_set_of`), so "is this within that clade?" is answered by the nomenclature
    revision that assigned the label. The user's tables' content hashes travel with the
    result, into whatever report the figure goes to.
    """
    name = _labelled(row).name
    return SubtypeColouring(
        user.scheme(name, scheme_name),
        clade_set_of(store, clones, row, clade_ref),
        user.group_set(name),
        inputs=user.inputs,
        source=user.source,
    )


def clade_set_of(store: Store, clones: Path, row: str, ref: StoreRef | None = None) -> CladeSet:
    """The clade set the ``clades/<row>`` table was labelled with: the one set every colouring
    path (named schemes and a caller's own) judges keys by. ``ref`` is the table version (the
    one a join read, or a pinned one); without it, CURRENT."""
    from af.clades.store import clade_set_for

    dataset = _labelled(row).key  # refused before the store is read
    if ref is not None and ref.dataset != dataset:
        raise ValueError(f"clade_set_of({row!r}): ref is for clades/{ref.dataset}")
    return clade_set_for(store, ref or store.current("clades", dataset), clones)


def _labelled(row: str) -> Subtype:
    """The subtype row ``row``; an unknown row, or one without clade labels, is an error."""
    from af.clades.subtypes import labelled

    found = subtypes().by_key(row)
    labelled(found.name)  # B/Yam: "B/Yam has no clade labels: <the table's reason>"
    return found
