"""Map colours from the shared clade colouring: the same path geo uses (Sarah, Q46).

Which entry of a user colour scheme colours a virus is decided once, in
:meth:`af.clades.colours.ColourScheme.entry_for` (reached through
:func:`af.geo.colours.dot_styles`), from the virus's store clade and its aligned sequence. The
map does not decide it again. This module only turns that decision into the map's own terms:

- the scheme becomes the map's legend rows, in the scheme's order, one row per entry, each keyed
  by the entry's key alone;
- each antigen gets the single key of the entry chosen for it, so the map's "last matching row
  wins" painting has exactly one row to find and cannot overrule the shared choice.

Why not paint by the chart's clade labels as the stand-in does: those labels are the old system's,
and painting them in row order is a second precedence rule. Two rules would let a map and a geo
dot draw the same virus in different colours.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from af.chart.model import Chart
from af.clades.colours import ColourScheme as CladeColourScheme
from af.clades.colours import ColourSchemeError, scheme_from_rows, shadowed_entries
from af.geo.colours import BASIS_GROUP_NO_CLADE, STATE_UNOBSERVED, DotStyle
from af.map.chart_join import ChartJoin, ChartJoinError, ChartNameRules, ChartResolution
from af.map.config import ColouringConfig
from af.map.style import ColourRow, ColourScheme, SequenceLink
from af.seq.matching_rules import MatchingRules
from af.serology.joins import PreparationKey, PreparationSequence, preparation_key
from af.store.ref import StoreRef
from af.store.store import Store
from af.util.subtypes import Subtype

if TYPE_CHECKING:
    from af.clades.groups import GroupSet
    from af.clades.nomenclature import CladeSet
    from af.clades.sequence import AlignedSequence
    from af.clades.snapshot import CladeTables
    from af.map.vaccine_colours import StrainRecord, VaccineColour
    from af.seq.passage_match import PassageMatcher
    from af.serology.outputs import AlignedSequences, SubtypeColouring


class MapColouringError(ValueError):
    """A scheme cannot be drawn on a map, or a colour names no legend row."""


def map_scheme(scheme: CladeColourScheme) -> ColourScheme:
    """The map's legend rows for a user scheme, in the scheme's order.

    A legend text shared by two entries is an error: the map resolves a chosen colour back to its
    row by legend text, and a shared one would count two entries' antigens under one row.
    """
    entries = sorted(scheme.entries, key=lambda entry: entry.order)
    seen: dict[str, str] = {}
    for entry in entries:
        if entry.legend in seen:
            raise MapColouringError(
                f"colour scheme {scheme.name!r} ({scheme.subtype}): legend {entry.legend!r} "
                f"is used by both {seen[entry.legend]!r} and {entry.key!r}"
            )
        seen[entry.legend] = entry.key
    rows = tuple(ColourRow(e.legend, e.colour, frozenset({e.key})) for e in entries)
    return ColourScheme(f"{scheme.subtype} {scheme.name}", rows)


def key_for_legend(scheme: CladeColourScheme) -> Mapping[str, str]:
    """Legend text -> entry key, to turn a chosen dot style back into the row that drew it."""
    return {entry.legend: entry.key for entry in scheme.entries}


def labels_for(legend: str, keys: Mapping[str, str]) -> frozenset[str]:
    """The one label an antigen carries on the map: the key of the entry chosen for it.

    An empty legend is the shared path's "uncoloured" (no sequence, no clade, not in the
    scheme); the antigen then carries no label and the map leaves it unpainted.
    """
    if not legend:
        return frozenset()
    if legend not in keys:
        raise MapColouringError(f"chosen colour {legend!r} is not a row of the colour scheme")
    return frozenset({keys[legend]})


def groups_sha256(groups: GroupSet) -> str:
    """A content hash of a caller's groups (name, anchor, substitutions), as for its scheme."""
    rows = [[g.name, g.anchor, [str(s) for s in g.substitutions]] for g in groups.groups]
    text = json.dumps({"subtype": groups.subtype, "groups": rows})
    return hashlib.sha256(text.encode()).hexdigest()


def scheme_sha256(scheme: CladeColourScheme) -> str:
    """A content hash of a scheme's rows (order, key, legend, colour, group or clade), so a
    figure coloured by a scheme with no file of its own still says exactly what coloured it."""
    # a kept dead row (opt-in) is marked, so a scheme with it never hashes as one without it;
    # a scheme with none hashes exactly as before
    rows = [
        [e.order, e.key, e.legend, e.colour, e.is_group]
        + (["matches nothing"] if e.matches_nothing else [])
        for e in scheme.entries
    ]
    text = json.dumps({"subtype": scheme.subtype, "name": scheme.name, "rows": rows})
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class ChartColours:
    """One chart's colours from the shared path, in the map's terms, with what they came from."""

    scheme: ColourScheme
    labels: tuple[frozenset[str], ...]  # per antigen: the chosen entry's key, or nothing
    sequenced: tuple[bool, ...]  # per antigen: matched to a sequence (so it could be painted)
    provenance: dict[str, Any]
    # per antigen: how it got its colour (af.geo.colours.BASIS_*), "" when uncoloured
    basis: tuple[str, ...] = ()
    # per antigen: the shared path's style, with the clade-evidence state of an unpainted one
    styles: tuple[DotStyle, ...] = ()
    # per antigen: the one sequence it is (sequence_link), from the join the colours came from
    sequences: tuple[SequenceLink, ...] = ()


#: SequenceLink reasons: no usable row matched a sequence; the rows refused a name tie (a tie's
#: candidates may agree on a colour, never on which virus it is); or the rows name records that
#: passage could not choose between (followed by the PreparationSequence resolution).
NO_SEQUENCE = "no sequence"
TIE = "tie"
CONFLICT = "conflict"
#: A point of a chart af did not build that the chart-names join (:mod:`af.map.chart_join`)
#: found no af preparation for: not a preparation af holds unsequenced, so counted apart.
NO_AF_ROW = "no af row"


#: A further :class:`PointSequence` reason: the chosen record is in the join, but the sequence
#: version it came from holds no aligned protein for it (``aa_aligned`` null: an unaligned or
#: untranslated deposit). The point has a record and still no amino acids.
NO_AMINO_ACIDS = "no amino acids"

#: A serum whose strain no record in the sequence version is named after (:meth:`for_sera`).
NO_RECORD = "no sequence record"

#: How :class:`ChartSequences` numbers a sequence: af aligns every protein to mature HA and
#: counts its positions from 1, so position ``p`` is ``amino_acids[p - 1]`` (0-based ``p - 1``).
AA_NUMBERING = "aligned mature HA, positions from 1"


@dataclass(frozen=True)
class PointSequence:
    """One chart point's aligned amino acids, or why it has none.

    ``amino_acids`` is the whole aligned protein (:data:`AA_NUMBERING`) or ``None``; exactly one
    of it and ``reason`` is set, so a caller cannot read an absent sequence as an empty one.
    ``how`` says how the record was reached, for a point that has one.

    ``candidates`` holds the aligned proteins of a refused name tie's candidate records
    (:data:`TIE`), and is empty for every other point. A tie has **no** ``amino_acids``: af
    declines to say which virus the point is, and that is not a question one position can
    settle. But a *position* often needs no record chosen, because every candidate carries the
    same residue there, and :meth:`ChartSequences.residues_at` answers from them. The proteins
    are kept, not a residue, because the caller names the positions, not this join.
    """

    epi_isl: str | None
    accession: str | None
    amino_acids: str | None
    reason: str  # "" when amino_acids is set
    how: str = ""
    candidates: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (self.amino_acids is None) == (not self.reason):
            raise MapColouringError(
                f"point sequence: amino_acids {self.amino_acids!r} and reason {self.reason!r}: "
                "exactly one of a sequence and a reason"
            )
        if self.candidates and self.amino_acids is not None:
            raise MapColouringError(
                "point sequence: a point with a sequence has no tie candidates "
                f"({len(self.candidates)} given)"
            )


@dataclass(frozen=True)
class Residues:
    """What one point's sequences say at the positions a caller asked about.

    A position lands in exactly one of three places, so a caller never has to guess which it
    was: ``at`` when every source carries the same residue there, ``disputed`` when they
    differ, ``short`` when a source's protein does not reach the position. A predicate is
    answered for this point when every position it names is in ``at``.

    ``candidates`` is how many sequences answered: 1 for a point with a matched record, and 1
    for a tie whose candidate records hold one sequence between them, so a caller needs one
    path for all of them and can still tell them apart for a count. ``how`` is the point's own
    (``"matched"``, ``"tie"``, a pairing).
    """

    at: Mapping[int, str]
    disputed: tuple[int, ...] = ()
    short: tuple[int, ...] = ()
    candidates: int = 0
    how: str = ""

    def answers(self, positions: Iterable[int]) -> bool:
        """Whether every one of ``positions`` has an agreed residue here."""
        return all(p in self.at for p in positions)


@dataclass(frozen=True)
class ChartSequences:
    """One chart's aligned amino acids, antigens and sera, with what they were read from.

    ``numbering`` is :data:`AA_NUMBERING` for every sequence here. ``provenance`` carries the
    store versions read (``store_refs``, as a figure cites them) and the counted reasons
    (design rule 1): a caller can say how many points it tested and why the rest were skipped.
    """

    numbering: str
    antigens: tuple[PointSequence, ...]
    sera: tuple[PointSequence, ...]
    provenance: dict[str, Any]

    def counts(self) -> dict[str, dict[str, int]]:
        """``{"antigens": {reason or "sequence": n}, "sera": ...}``, as the provenance records."""
        return {k: dict(self.provenance[k]) for k in ("antigens", "sera")}

    def residues_at(self, positions: Iterable[int]) -> tuple[Residues | None, ...]:
        """What each antigen's sequences say at ``positions``: one :class:`Residues`, or ``None``
        where nothing is known.

        The one way to test a chart's viruses at named positions, for a caller that asks about
        positions rather than about records (a hide by substitution, a glycosylation site). It
        reads the same join every map is coloured through, so a point tested here is the point
        the map painted.

        Three kinds of point answer, by the one rule "every source agrees":

        - a point with a sequence: its own protein (``candidates = 1``);
        - a point whose rows **refused a name tie**: the candidate records' proteins. af declines
          to say which virus such a point is, and a position needs no such choice when every
          candidate carries the same residue — the honest answer, and the one
          :func:`af.serology.joins.preparation_clade` already gives for a clade. Where the
          candidates differ the position is ``disputed``, never guessed and never ranked;
        - ``None``: no sequence and no candidates (:data:`NO_SEQUENCE`, :data:`NO_AF_ROW`,
          :data:`NO_RECORD`, :data:`NO_AMINO_ACIDS`, an unresolved :data:`CONFLICT`). What a
          caller does with those is its own rule, not this join's.

        Sera are not tested: a serum's record is chosen by name and passage, so it has no
        candidates, and no predicate in af asks about one.
        """
        wanted = tuple(dict.fromkeys(positions))
        return tuple(_residues_of(point, wanted) for point in self.antigens)


@dataclass(frozen=True)
class _SerumRecord:
    """The record :meth:`StoreColours._serum_record` chose for one serum, with its alignment."""

    record: StrainRecord
    passage: str
    aligned: AlignedSequences
    sequence: AlignedSequence | None
    rank: int
    of: int


def sequence_link(found: PreparationSequence | None) -> SequenceLink:
    """The one sequence a preparation is, as the colouring join found it, or why none.

    A conflict that passage resolved (or records of one sequence) has a chosen record and so a
    sequence; only an unresolved one is a reason."""
    if found is None:
        return SequenceLink.none(NO_SEQUENCE)
    if found.epi_isl is not None:
        return SequenceLink(found.epi_isl, found.accession, found.pairing, "")
    if found.conflict:
        return SequenceLink.none(f"{CONFLICT}:{found.resolution}")
    if found.tied:
        return SequenceLink.none(TIE)
    return SequenceLink.none(NO_SEQUENCE)


def _residues_of(point: PointSequence, positions: tuple[int, ...]) -> Residues | None:
    """:meth:`ChartSequences.residues_at` for one point: agreement over its sources."""
    sources = (point.amino_acids,) if point.amino_acids is not None else point.candidates
    if not sources:
        return None
    at: dict[int, str] = {}
    disputed: list[int] = []
    short: list[int] = []
    for position in positions:
        if any(len(aa) < position for aa in sources):
            # A protein that does not reach the position cannot answer; counted apart rather
            # than read as "not this residue" (which would hide or draw a point on no evidence).
            short.append(position)
            continue
        residues = {aa[position - 1] for aa in sources}
        if len(residues) == 1:
            at[position] = residues.pop()
        else:
            disputed.append(position)
    return Residues(
        at=MappingProxyType(at),
        disputed=tuple(disputed),
        short=tuple(short),
        candidates=len(sources),
        how=point.how or point.reason,
    )


@dataclass(frozen=True)
class PreparationColours:
    """Colours for a list of preparations (:data:`af.serology.joins.PreparationKey`), in order.

    The shared rule behind :meth:`StoreColours.for_chart`, for callers whose points are
    preparations rather than chart antigens (geo: one dot per virus, from its preparations).
    """

    scheme: ColourScheme
    labels: tuple[frozenset[str], ...]  # per preparation: the chosen entry's key, or nothing
    sequenced: tuple[bool, ...]  # per preparation: matched to a sequence
    provenance: dict[str, Any]
    basis: tuple[str, ...]  # per preparation: af.geo.colours.BASIS_*, "" when uncoloured
    styles: tuple[DotStyle, ...]  # per preparation: legend text and colour, as geo draws them
    datasets: frozenset[str]  # the sequence datasets these colours can come from


@dataclass(frozen=True)
class Pins:
    """The store versions a caller pinned for :class:`StoreColours`; None: read CURRENT.

    Sequences and clades are pinned all or none: the join reads every ``sequences/*`` and every
    ``clades/*`` dataset, and a partial pin would mix pinned and CURRENT versions in one join.
    """

    serology: StoreRef | None = None
    sequences: Mapping[str, StoreRef] | None = None  # dataset -> ref, every dataset the join reads
    clades: tuple[StoreRef, ...] | None = None  # every clades dataset in the store

    def to_json(self) -> dict[str, str]:
        sequences = self.sequences or {}
        refs = [self.serology] if self.serology else []
        refs += [sequences[d] for d in sorted(sequences)]
        refs += list(self.clades or ())
        return {f"{r.kind}/{r.dataset}": r.version for r in refs}

    def check_clades_labelled(
        self,
        behind: Mapping[str, tuple[str | None, str]],
        datasets: Collection[str] | None = None,
    ) -> None:
        """Refuse a PINNED clades version behind the sequences the join read: its clade calls
        would change if it were relabelled from them. ``behind`` is the join's content-based
        ``clades_behind`` (dataset -> (labelled, read)). A table labelled from another version
        with identical call inputs is not behind, so it is read (and recorded in provenance as
        ``clades_same_content``): refusing it would guard against nothing (ruling, 5 Oct 2026).
        ``datasets``, when given, limits the check to the clades a chart colours with: a B/Vic
        chart is not refused over a behind H1 table it never reads (7 Oct 2026)."""
        wrong = [
            f"clades/{r.dataset}@{r.version} was labelled from "
            + (f"sequences/{r.dataset}@{behind[r.dataset][0]}" if behind[r.dataset][0]
               else "no single sequences version")
            + f", not the sequences/{r.dataset}@{behind[r.dataset][1]} read"
            for r in self.clades or ()
            if r.dataset in behind and (datasets is None or r.dataset in datasets)
        ]  # fmt: skip
        if wrong:
            raise MapColouringError(
                "pinned clades and sequences were not produced together: " + "; ".join(wrong)
            )


PINNABLE = ("serology", "sequences", "clades")


def pinned_refs(store: Store, versions: Mapping[str, str]) -> Pins:
    """Turn ``{"kind/dataset": version}`` into store refs for :class:`StoreColours`.

    Refused (design rule 1): a key StoreColours does not read (another kind, a serology dataset
    other than ``all``, a dataset the store does not hold), a version the store does not hold,
    and a partial pin of sequences or of clades (see :class:`Pins`).
    """
    from af.store.manifest import MANIFEST, Manifest
    from af.store.store import VERSIONS
    from af.util.subtypes import subtypes

    refs: dict[str, dict[str, StoreRef]] = {kind: {} for kind in PINNABLE}
    readable = {
        "serology": ["all"],
        "sequences": sorted(subtypes().keys()),
        "clades": [ref.dataset for ref in store.list_datasets("clades")],
    }
    for key, version in versions.items():
        kind, _, dataset = key.partition("/")
        if kind not in PINNABLE or dataset not in readable[kind]:
            raise MapColouringError(
                f"versions: StoreColours does not read {key!r} (it reads "
                + ", ".join(f"{k}/{d}" for k in PINNABLE for d in readable[k])
                + ")"
            )
        manifest = store.dataset_dir(kind, dataset) / VERSIONS / version / MANIFEST
        if not re.fullmatch(r"[0-9a-f]{16}", version) or not manifest.is_file():
            raise MapColouringError(f"versions: {key}@{version} is not in the store")
        sha = Manifest.from_bytes(manifest.read_bytes()).sha256()
        refs[kind][dataset] = StoreRef(kind, dataset, version, sha)
    for kind in ("sequences", "clades"):
        missing = sorted(set(readable[kind]) - set(refs[kind]))
        if refs[kind] and missing:
            raise MapColouringError(
                f"versions: {kind} are pinned all or none; not pinned: "
                + ", ".join(f"{kind}/{d}" for d in missing)
            )
    return Pins(
        serology=refs["serology"].get("all"),
        sequences=refs["sequences"] or None,
        clades=tuple(refs["clades"][d] for d in sorted(refs["clades"])) or None,
    )


class StoreColours:
    """Colours for every map of one run, read from the stores and the user's tables ONCE.

    The antigen -> sequence join and the user's colour tables are the same ones geo uses, so a
    virus is the same colour on a map and on a geo figure (Sarah, Q46). Built once per run: every
    figure of the run is coloured from the same read of the user's tables and the same join.
    """

    store_read: dict[str, Any] | None = None  # the guarded read, set by the constructor
    pins: Pins = Pins()  # the caller's pinned versions (none: everything read from CURRENT)
    _join: ChartJoin | None = None  # the chart-names join, when the config names a table
    _keep_dead_rows: bool = False  # ColouringConfig.keep_dead_rows (opt-in), set by _read
    _paint_clade: str = "evidence"  # ColouringConfig.paint_clade (Q455), set by _read

    def __init__(
        self,
        store: Store,
        cfg: ColouringConfig,
        rules: MatchingRules,
        *,
        versions: Mapping[str, str] | None = None,
        ignore_busy: bool = False,
        chart_names: ChartNameRules | None = None,
    ) -> None:
        """``rules`` are the matcher's tables, loaded once by the caller
        (:func:`af.seq.matching_rules.matching_rules`), the same loader geo uses.

        Every read happens under one guard (:meth:`af.store.Store.reading`): no colouring while
        a batch is writing the store, and none whose inputs moved while it read. ``ignore_busy``
        reads anyway, for diagnosis; ``store_read`` records the guarded read for provenance.

        ``versions`` pins what is read instead of CURRENT, so a caller can reproduce its colours
        after CURRENT moves (design rule 5): ``{"serology/all": v, "sequences/h3": v,
        "clades/h3": v, ...}``. See :func:`pinned_refs` for what is refused. af's own round
        builds never pin: they colour from CURRENT behind the serology staleness guard
        (:func:`af.serology.update.require_current`), which a pinned serology skips.

        ``chart_names`` (:func:`af.map.chart_join.chart_name_rules`) joins the points of charts
        af did not build to af's preparations; it is checked against the serology read here.
        Without it a chart's points are looked up as written.
        """
        self.pins = pinned_refs(store, versions or {})
        with store.reading("map-colours", override=ignore_busy) as guard:
            self._read(store, cfg, rules, chart_names)
        self.store_read = guard.to_json()

    def _read(
        self,
        store: Store,
        cfg: ColouringConfig,
        rules: MatchingRules,
        chart_names: ChartNameRules | None = None,
    ) -> None:
        from af.serology import query
        from af.serology.joins import link_from_store, preparation_sequences
        from af.serology.outputs import aligned_sequences, labelled_rows, read_clade_tables

        assert cfg.nomenclature and cfg.clade_tables  # checked by the config
        self._store = store
        self._clones = cfg.nomenclature
        self.rules = rules
        self.serology = self.pins.serology or store.current("serology", "all")
        con = query.connect(store.resolve(self.serology))
        self.links = link_from_store(
            con,
            store,
            rules,
            with_clades=True,
            sequences=self.pins.sequences,
            clades=self.pins.clades,
        )
        # The clade tables the join read: clade sets are judged by these same versions, never by
        # a CURRENT re-read a moment later (it may have moved).
        self._clade_refs = {
            ref.dataset: ref for ref in (StoreRef.from_json(r) for r in self.links.refs["clades"])
        }
        self._con = con  # its clade_rows view also serves vaccines' strain records (Q184)
        self._sequences = preparation_sequences(con, rules.passages)
        if chart_names is not None:
            try:
                self._join = ChartJoin(
                    chart_names, rules.lab_codes, (p.key() for p in query.preparations(con))
                )
            except ChartJoinError as exc:
                raise MapColouringError(str(exc)) from exc
        self._aligned = aligned_sequences(store, con, self.links)
        self._rows = labelled_rows()  # the subtype rows the user's tables are read for
        self._keep_dead_rows = cfg.keep_dead_rows
        self._paint_clade = cfg.paint_clade
        self._user = read_clade_tables(
            store,
            cfg.nomenclature,
            cfg.clade_tables.resolve(),
            self._rows,
            self._clade_refs,
            keep_dead_rows=cfg.keep_dead_rows,
        )
        self._colourings: dict[tuple[str, str], SubtypeColouring] = {}
        self._sets: dict[str, tuple[CladeSet, GroupSet | None]] = {}
        # sequence dataset -> name key -> (epi_isl, accession, passage), read on first need
        self._strains: dict[str, dict[tuple[str, str, str], list[tuple[str, str, str]]]] = {}

    def with_clade_tables(self, tables: CladeTables) -> StoreColours:
        """These colours with another clade-tables snapshot: a map's own ``clade_tables``
        (opt-in by config, for a past round styled from two commits). The store join is shared;
        only the user's schemes and groups are read again, from ``tables``."""
        import copy

        from af.serology.outputs import read_clade_tables

        other = copy.copy(self)
        other._user = read_clade_tables(
            self._store,
            self._clones,
            tables,
            self._rows,
            self._clade_refs,
            keep_dead_rows=self._keep_dead_rows,
        )
        other._colourings = {}
        other._sets = {}
        return other

    def _colouring(self, row: str, scheme_name: str) -> SubtypeColouring:
        from af.serology.outputs import subtype_colouring

        key = (row, scheme_name)
        if key not in self._colourings:
            self._colourings[key] = subtype_colouring(
                self._store, self._clones, self._user, row, scheme_name, self._clade_refs.get(row)
            )
        return self._colourings[key]

    def _caller_colouring(
        self, row: str, scheme: CladeColourScheme, groups: GroupSet | None
    ) -> SubtypeColouring:
        """A scheme the caller built, checked exactly as a scheme from the user's tables is.

        Its keys are judged against the same clade set a named scheme is (the one the current
        ``clades/<subtype>`` table was labelled with), by af.clades' one validator, so a row
        naming no known clade or group is an error here too, never a row that silently colours
        nothing (design rule 1). Keys are taken as given: no legacy-name resolution.

        ``groups``, when given, are the caller's own and the only groups its rows may name
        (Sarah, 2 Oct 2026: a caller's groups stay in the caller's config); each anchor must be a
        clade of that same set. Without them, the rows may name the user's groups.
        """
        from af.serology.outputs import SubtypeColouring
        from af.util.subtypes import subtypes

        clade_subtype = subtypes().by_key(row).name  # the scheme names it: "B/Vic"
        if scheme.subtype != clade_subtype:
            raise MapColouringError(
                f"colour scheme {scheme.name!r} is for {scheme.subtype}, the chart is "
                f"{clade_subtype}"
            )
        clade_set, group_set = self._clade_sets(row)
        if groups is not None:
            unknown = [g.name for g in groups.groups if g.anchor and g.anchor not in clade_set]
            if groups.subtype != clade_subtype or unknown:
                raise MapColouringError(
                    f"groups for colour scheme {scheme.name!r}: "
                    + (
                        f"for {groups.subtype}, the chart is {clade_subtype}"
                        if groups.subtype != clade_subtype
                        else f"anchors of {', '.join(unknown)} are not clades of {clade_subtype} "
                        f"at {clade_set.version}"
                    )
                )
            group_set = groups
        rows = [
            (
                f"entry {n} ({entry.key!r})",
                {"order": str(entry.order), "key": entry.key, "legend": entry.legend,
                 "colour": entry.colour},
            )
            for n, entry in enumerate(scheme.entries, 1)
        ]  # fmt: skip
        try:
            checked = scheme_from_rows(
                rows, scheme.subtype, scheme.name, clade_set, group_set, scheme.source
            )
        except ColourSchemeError as exc:
            raise MapColouringError(str(exc)) from exc
        # The user's tables are an input only if a row names one of THEIR groups.
        uses_groups = groups is None and any(entry.is_group for entry in checked.entries)
        return SubtypeColouring(
            checked,
            clade_set,
            group_set,
            self._user.inputs if uses_groups else (),
            source=self._user.source if uses_groups else "",
        )

    def _clade_sets(self, row: str) -> tuple[CladeSet, GroupSet | None]:
        """The row's clade set (the one its ``clades`` table was labelled with) and the user's
        groups for it, read once per run."""
        from af.serology.outputs import clade_set_of
        from af.util.subtypes import subtypes

        if row not in self._sets:  # clade_set_of refuses a row without clade labels (B/Yam)
            self._sets[row] = (
                clade_set_of(self._store, self._clones, row, self._clade_refs.get(row)),
                self._user.group_set(subtypes().by_key(row).name),
            )
        return self._sets[row]

    def for_chart(
        self,
        chart: Chart,
        scheme: str | CladeColourScheme,
        *,
        groups: GroupSet | None = None,
    ) -> ChartColours:
        """Colour each antigen of ``chart`` with a scheme: a name from the user's tables, or a
        :class:`af.clades.colours.ColourScheme` the caller built (chain-pages-af's own rows),
        optionally with the caller's own ``groups`` (an :class:`af.clades.groups.GroupSet`).

        The subtype is the chart's own ("V"), never the folder name's (design rule 10).
        Antigens are looked up by preparation (name, reassortant, annotations, passage), the key
        the serology store groups them by. A caller's scheme is checked as a named one is, and
        its provenance says it came from the caller, with a hash of its rows (and of its groups).

        Each antigen's ``basis`` says how it got its colour: by its clade, or by a group needing
        no clade where the nomenclature names none (:mod:`af.geo.colours`).
        """
        row = chart_subtype(chart)
        minority = Counter(
            str(a.extra.get("L", "")) or "none"
            for a in chart.antigens
            if str(a.extra.get("L", "")) != row.ace_lineage
        )
        keys, joined = self._chart_keys(chart)
        found = self.for_preparations(
            keys, row.key, scheme, groups=groups, lineage_minority=dict(sorted(minority.items()))
        )
        provenance = found.provenance
        if joined is not None:
            provenance = {**provenance, "chart_join": joined.counts}
        return ChartColours(
            found.scheme, found.labels, found.sequenced, provenance, found.basis,
            found.styles, self._chart_links(keys, joined),
        )  # fmt: skip

    def _chart_keys(self, chart: Chart) -> tuple[list[PreparationKey], ChartResolution | None]:
        """The preparation each antigen of ``chart`` is: as written, or through the chart-names
        join when the config names a table (an unresolved point keeps its own key)."""
        if self._join is None:
            return [preparation_key(chart, "antigen", i) for i in range(chart.n_antigens)], None
        try:
            joined = self._join.resolve(chart)
        except ChartJoinError as exc:
            raise MapColouringError(str(exc)) from exc
        return [joined.key_or_point(chart, i) for i in range(chart.n_antigens)], joined

    def _chart_links(
        self, keys: Sequence[PreparationKey], joined: ChartResolution | None
    ) -> tuple[SequenceLink, ...]:
        """Each antigen's sequence, or why none; a point the join found no af row for says so."""
        return tuple(
            SequenceLink.none(NO_AF_ROW)
            if joined is not None and joined.keys[i] is None
            else sequence_link(self._sequences.get(k))
            for i, k in enumerate(keys)
        )

    def for_preparations(
        self,
        keys: Sequence[PreparationKey],
        row_key: str,
        scheme: str | CladeColourScheme,
        *,
        groups: GroupSet | None = None,
        lineage_minority: Mapping[str, int] | None = None,
    ) -> PreparationColours:
        """Colour preparations of one subtype row (``"h3"``, ``"bvic"``) with a scheme.

        The one copy of the rule: :meth:`for_chart` keys a chart's antigens and calls this.
        Scheme and groups as for :meth:`for_chart`. A pinned clades table behind its sequences
        refuses the call only if these preparations' datasets read it. ``lineage_minority``
        (antigens of another lineage than a chart's, by code) is a chart's, recorded as given;
        ``coloured_without_clade`` names preparations by their index in ``keys`` (``ag<i>``,
        the chart's antigen index when a chart called).
        """
        from af.geo.colours import dot_styles

        datasets = self.preparation_datasets(keys, row_key)
        # A pinned clades table behind its sequences refuses only the calls that colour from it.
        self.pins.check_clades_labelled(self.links.clades_behind, datasets)
        if isinstance(scheme, str):
            if groups is not None:
                raise MapColouringError(
                    f"groups= is for a caller's own scheme; the named scheme {scheme!r} uses the "
                    "user's groups"
                )
            colouring = self._colouring(row_key, scheme)
        else:
            colouring = self._caller_colouring(row_key, scheme, groups)
        style, counts = dot_styles(
            self._sequences,
            self._aligned.get_pair,
            colouring.scheme,
            colouring.clade_set,
            colouring.group_set,
            paint_clade=self._paint_clade,
        )
        legend_keys = key_for_legend(colouring.scheme)
        labels, sequenced, basis, styles = [], [], [], []
        for key in keys:
            dot = style(key)
            labels.append(labels_for(dot.label, legend_keys))
            # An unobserved tree clade is not known: drawn and counted as an unsequenced antigen
            # (Sarah, 8 Oct 2026), not as a sequenced one the scheme failed to paint.
            sequenced.append(key in self._sequences and dot.state != STATE_UNOBSERVED)
            basis.append(dot.basis)
            styles.append(dot)
        rows = map_scheme(colouring.scheme)
        # Rows a later row always overrides can never colour anything (trap T9). Not an error:
        # row order is the user's (Q80). Listed so a dead legend row is visible, not silent.
        shadowed = shadowed_entries(colouring.scheme, colouring.clade_set, colouring.group_set)
        provenance: dict[str, Any] = {
            "source": "store",
            "scheme": rows.name,
            "user_tables": {str(i.path): i.sha256 for i in colouring.inputs},
            # the acmacs-data commit the scheme came from (Q435); None: the clade tables were
            # not read (the caller's own scheme, and none of the user's groups)
            "clade_tables": colouring.source or None,
            "matching_rules": self.rules.provenance(),
            "store_read": self.store_read,
            "coloured": dict(counts.coloured),
            "uncoloured": dict(counts.uncoloured),
            # How the join reached some of those colours, as geo reports them: refused name ties
            # coloured anyway, doubtful matches used, and preparations whose rows disagreed.
            "ties": dict(counts.ties),
            "doubtful": dict(counts.doubtful),
            "rows": dict(counts.rows),
            "shadowed_rows": [str(s) for s in shadowed],
            **(
                {
                    "kept_dead_rows": [
                        e.key for e in colouring.scheme.in_order() if e.matches_nothing
                    ]
                }
                if self._keep_dead_rows
                else {}
            ),
            # clade tables labelled from another sequences version than the join read: dataset
            # -> [the version they labelled, the version read]. Empty when they agree.
            "clades_behind": {
                d: list(v) for d, v in sorted(self.links.clades_behind.items()) if d in datasets
            },
            # clade tables labelled from another sequences version whose calls' inputs are
            # identical: not behind, recorded so the version pair stays visible
            "clades_same_content": {
                d: list(v)
                for d, v in sorted(self.links.clades_same_content.items())
                if d in datasets
            },
            # the sequence datasets this chart's colours come from (its own row, plus any other
            # its antigens matched in): the only ones its figure cites (store_refs(datasets))
            "datasets": sorted(datasets),
            # stored records no antigen could match, by withholding selection rule; only when
            # some rule withholds, so a configuration without one records what it did before
            **({"withheld": dict(self.links.withheld)} if self.links.withheld else {}),
            # antigens of another lineage than the map's (coloured by the map's row), by code
            **(
                {"lineage_minority": dict(lineage_minority)} if lineage_minority is not None else {}
            ),
            # how the coloured antigens got their colour, and which had no clade to go by
            "basis": dict(sorted(counts.basis.items())),
            # tree-derived clades: each matched record's clade_evidence, and the supported clades
            # the scheme has no row for (preparations); empty for Nextclade-derived clades
            "clade_evidence": dict(sorted(counts.evidence.items())),
            "unpainted_clades": dict(sorted(counts.unpainted_clades.items())),
            # tree clades painted by placement alone, flagged (Q183 b): preparations
            "placement_clades": dict(sorted(counts.placement_clades.items())),
            # paint_clade = "placement" (opt-in, Q455): the evidence states painted over by the
            # tree's clade (preparations); absent under the default, which records what it did
            **(
                {
                    "paint_clade": self._paint_clade,
                    "evidence_painted_over": dict(sorted(counts.evidence_overridden.items())),
                }
                if self._paint_clade != "evidence"
                else {}
            ),
            "coloured_without_clade": [
                f"ag{i}" for i, b in enumerate(basis) if b == BASIS_GROUP_NO_CLADE
            ],
            # the caller's pinned versions ("kind/dataset" -> version); empty: all CURRENT
            "pins": self.pins.to_json(),
        }
        if self.pins.serology is not None:
            # The staleness guard compares serology CURRENT with tables CURRENT; a pinned
            # serology is the caller's choice of what to read, so it is not applied.
            provenance["serology_guard"] = "pinned: guard not applied"
        if not isinstance(scheme, str):
            provenance["scheme_origin"] = "caller-supplied"
            provenance["scheme_file"] = str(scheme.source) if scheme.source else None
            provenance["scheme_sha256"] = scheme_sha256(colouring.scheme)
        if groups is not None:
            provenance["groups_origin"] = "caller-supplied"
            provenance["groups_sha256"] = groups_sha256(groups)
        return PreparationColours(
            rows, tuple(labels), tuple(sequenced), provenance, tuple(basis), tuple(styles),
            datasets,
        )  # fmt: skip

    @property
    def chart_join(self) -> ChartJoin | None:
        """The chart-names join this run applies, if its config names a table."""
        return self._join

    @property
    def sequences(self) -> Mapping[PreparationKey, PreparationSequence]:
        """Each preparation's sequence as the run's one join found it (read-only): geo reads it to
        tell which subtype row a B preparation of unknown lineage is, from the record it matched."""
        return MappingProxyType(self._sequences)

    def for_vaccines(
        self,
        chart: Chart,
        vaccines: Sequence[tuple[int, str]],
        own: Sequence[DotStyle],
        scheme: str | CladeColourScheme,
        *,
        groups: GroupSet | None = None,
    ) -> list[VaccineColour]:
        """Each vaccine antigen's colour from its named strain's original record, else its cell
        record, never an egg one (Sarah, Q184; :mod:`af.map.vaccine_colours`).

        ``vaccines`` are (antigen index, the vaccine's passage class) as the map marked them;
        ``own`` is every antigen's style from :meth:`for_chart`, kept when the strain's records
        cannot colour it. The records are the sequence version and clade table this run's join
        read, styled exactly as a preparation matched to each would be.
        """
        from af.geo.colours import dot_styles
        from af.map.vaccine_colours import (
            VaccineColour,
            original_records,
            resolve,
            vaccine_warning,
        )
        from af.seq.matching import passage_class

        row = chart_subtype(chart).key
        if isinstance(scheme, str):
            colouring = self._colouring(row, scheme)
        else:
            colouring = self._caller_colouring(row, scheme, groups)
        legend_keys = key_for_legend(colouring.scheme)
        strains = self._strain_index(row)
        out = []
        for antigen, vaccine_class in vaccines:
            name = chart.antigens[antigen].name
            key = _strain_key(name)
            found = strains.get(key, []) if key is not None else []
            records = self._strain_records(
                [(e, a, passage_class(p, self.rules.passage)) for e, a, p in found]
            )
            source, chosen = original_records(records)
            style, reason = None, "its strain has no original or cell sequence record"
            if chosen:
                fake = {
                    _record_key(i): PreparationSequence(
                        r.epi_isl, r.accession, r.clade, "exact", False,
                        clade_evidence=r.clade_evidence, supported_clade=r.supported_clade,
                    )
                    for i, r in enumerate(chosen)
                }  # fmt: skip
                style_of, _ = dot_styles(
                    fake,
                    self._strain_aligned(row, chosen).get_pair,
                    colouring.scheme,
                    colouring.clade_set,
                    colouring.group_set,
                    paint_clade=self._paint_clade,
                )
                styled = [(r, style_of(_record_key(i))) for i, r in enumerate(chosen)]
                style, why = resolve(styled)
                reason = f"its strain's {source} {why}"
            before = own[antigen]
            if style is None:
                out.append(
                    VaccineColour(
                        antigen, name, vaccine_class, before,
                        labels_for(before.label, legend_keys), "", len(chosen), False,
                        vaccine_warning(name, vaccine_class, reason),
                    )
                )  # fmt: skip
                continue
            changed = (style.label, style.colour) != (before.label, before.colour)
            out.append(
                VaccineColour(
                    antigen, name, vaccine_class, style, labels_for(style.label, legend_keys),
                    source, len(chosen), changed,
                )
            )  # fmt: skip
        return out

    def for_sera(
        self,
        chart: Chart,
        residues: Collection[int] = (),
        scheme: str | CladeColourScheme | None = None,
    ) -> list[SerumStrain]:
        """Each serum's strain as a sequence says it: the clade, its lineage and the amino acids
        at ``residues`` (mature HA numbering) of one sequence record of the serum's strain.

        A serum is not a preparation the tables pair with a sequence, so, as ae does (its seqdb
        lookup by name, cc/chart/v3/chart-seqdb.cc), the strain's records are found by name in
        the sequence version this run's join read, and the one whose passage is closest to the
        serum's is taken (:func:`serum_record_rank`); among equals, one with an alignment, then
        the fewest unread amino acids (gaps, X: a partial sequence), then the lowest EPI_ISL. The
        serum-coverage addenda select their sections with these (af.chart.serum_selection).

        With ``scheme`` (the map's, as :meth:`for_chart` takes it), each strain's record is also
        styled as a preparation matched to it would be, exactly as :meth:`for_vaccines` styles a
        strain's records, and ``labels`` are the legend labels it paints with: the row of the
        map's legend the serum's strain belongs to (Sarah, Q255 b).
        """
        from af.clades.nomenclature import lineage
        from af.geo.colours import dot_styles

        row = chart_subtype(chart).key
        strains = self._strain_index(row)
        clade_set, _ = self._clade_sets(row)
        colouring = None
        if scheme is not None:
            colouring = (
                self._colouring(row, scheme)
                if isinstance(scheme, str)
                else self._caller_colouring(row, scheme, None)
            )
        out = []
        for sr, serum in enumerate(chart.sera):
            key = _strain_key(serum.name)
            found = strains.get(key, []) if key is not None else []
            if not found:
                out.append(SerumStrain(sr, None, None, None, None, None, {}, "no sequence record"))
                continue
            chosen = self._serum_record(row, serum.passage, found)
            record, aligned = chosen.record, chosen.aligned
            epi_isl, accession = record.epi_isl, record.accession
            passage, seq = chosen.passage, chosen.sequence
            aa = {}
            if seq is not None:
                for pos in residues:
                    if 0 < pos <= len(seq.amino_acids):
                        aa[pos] = seq.amino_acids[pos - 1]
            rank = chosen.rank
            labels = None
            if colouring is not None:
                fake = {
                    _record_key(0): PreparationSequence(
                        epi_isl, accession, record.clade, "exact", False,
                        clade_evidence=record.clade_evidence,
                        supported_clade=record.supported_clade,
                    )
                }  # fmt: skip
                style_of, _ = dot_styles(
                    fake, aligned.get_pair, colouring.scheme, colouring.clade_set,
                    colouring.group_set, paint_clade=self._paint_clade,
                )  # fmt: skip
                labels = labels_for(
                    style_of(_record_key(0)).label, key_for_legend(colouring.scheme)
                )
            out.append(
                SerumStrain(
                    sr, epi_isl, accession, passage, record.clade,
                    lineage(clade_set, record.clade), aa,
                    f"record by name, passage rank {rank} of {len(found)} record(s)",
                    labels,
                )
            )  # fmt: skip
        return out

    def for_sequences(self, chart: Chart) -> ChartSequences:
        """Each antigen's and each serum strain's aligned amino acids, or why it has none.

        The public accessor for a caller that tests a chart's viruses at named positions (a
        glycosylation site, say) rather than colouring them: it reads the same join every map
        and geo figure is coloured through (Sarah, Q46), so a virus tested here is the virus
        the map painted, and no caller needs the sequence store's files.

        Antigens are the chart's preparations, matched as :meth:`for_chart` matches them; a
        serum is not a preparation the tables pair with a sequence, so its strain's record is
        found by name exactly as :meth:`for_sera` finds it. Every sequence is numbered
        :data:`AA_NUMBERING`.

        A point with no sequence carries a reason instead, and the reasons are counted in the
        provenance (design rule 1): :data:`NO_SEQUENCE` (no row matched), :data:`TIE` (the rows
        refused a name tie), :data:`CONFLICT` (rows naming records passage could not choose
        between), :data:`NO_RECORD` (a serum strain no record is named after) and
        :data:`NO_AMINO_ACIDS` (a record whose version holds no aligned protein for it).
        """
        row = chart_subtype(chart).key
        keys, joined = self._chart_keys(chart)
        antigens = tuple(
            self._point_sequence(link, candidates=self._tie_candidates(link, key))
            for key, link in zip(keys, self._chart_links(keys, joined), strict=True)
        )
        strains = self._strain_index(row) if chart.sera else {}
        sera = []
        for serum in chart.sera:
            key = _strain_key(serum.name)
            found = strains.get(key, []) if key is not None else []
            if not found:
                sera.append(PointSequence(None, None, None, NO_RECORD))
                continue
            chosen = self._serum_record(row, serum.passage, found)
            record = chosen.record
            how = f"record by name, passage rank {chosen.rank} of {chosen.of} record(s)"
            sera.append(
                self._point_sequence(
                    SequenceLink(record.epi_isl, record.accession, "", ""),
                    chosen.sequence,
                    how,
                )
            )
        datasets = self.chart_datasets(chart, row)
        provenance: dict[str, Any] = {
            "source": "store",
            "numbering": AA_NUMBERING,
            "store_refs": self.store_refs(datasets),
            "store_read": self.store_read,
            "matching_rules": self.rules.provenance(),
            "datasets": sorted(datasets),
            "antigens": dict(_reason_counts(antigens)),
            "sera": dict(_reason_counts(sera)),
            # Points a position can be answered for without a record being chosen (design rule
            # 1). Not an agreement count: agreement is per position, and only the caller that
            # names the positions can count it (:meth:`ChartSequences.residues_at`).
            "tie_candidates": {
                "points": sum(1 for p in antigens if p.candidates),
                "records": sum(len(p.candidates) for p in antigens),
            },
            "pins": self.pins.to_json(),
        }
        if joined is not None:
            provenance["chart_join"] = joined.counts
        return ChartSequences(AA_NUMBERING, antigens, tuple(sera), provenance)

    def _tie_candidates(self, link: SequenceLink, key: PreparationKey) -> tuple[str, ...]:
        """The aligned proteins of a refused name tie's candidate records, else nothing.

        Only for a tie: every other point either has the one sequence its rows chose or has no
        candidate to offer. The records come from the same join entry the tie was decided from,
        and each protein from the run's one read of the alignments, so a residue read here is a
        residue of the version the map was coloured by. A candidate the version holds no aligned
        protein for is left out, and a tie whose candidates are all unaligned answers nothing
        (:meth:`ChartSequences.residues_at` then returns ``None``, as for any point with no
        sequence).
        """
        if link.why != TIE:
            return ()
        found = self._sequences.get(key)
        proteins = []
        for candidate in found.tied if found is not None else ():
            sequence = self._aligned.get_pair(candidate.epi_isl, candidate.accession or "")
            if sequence is not None and sequence.amino_acids:
                proteins.append(sequence.amino_acids)
        return tuple(proteins)

    def _point_sequence(
        self,
        link: SequenceLink,
        sequence: AlignedSequence | None = None,
        how: str = "",
        candidates: tuple[str, ...] = (),
    ) -> PointSequence:
        """One point's aligned amino acids from the record its join chose, or the reason.

        ``sequence`` is the serum side's already-read alignment; an antigen's comes from the
        run's one read of the alignments (:func:`af.serology.outputs.aligned_sequences`).
        ``candidates`` are a refused tie's candidate proteins (:meth:`_tie_candidates`), kept on
        the point so a caller can ask about a position without a record being chosen.
        """
        if link.epi_isl is None:
            return PointSequence(None, None, None, link.why, candidates=candidates)
        if sequence is None:
            sequence = self._aligned.get_pair(link.epi_isl, link.accession or "")
        if sequence is None or not sequence.amino_acids:
            return PointSequence(link.epi_isl, link.accession, None, NO_AMINO_ACIDS)
        return PointSequence(
            link.epi_isl, link.accession, sequence.amino_acids, "", how or link.pairing or "matched"
        )

    def _serum_record(
        self, row: str, serum_passage: str, found: Sequence[tuple[str, str, str]]
    ) -> _SerumRecord:
        """The one record of a serum's strain this run takes, with its aligned sequence.

        The one copy of the rule :meth:`for_sera` documents: of the strain's records in the
        sequence version the join read, the one whose passage is closest to the serum's
        (:func:`serum_record_rank`), then aligned-first, fewest unread, lowest EPI_ISL.
        ``found`` must not be empty: a strain with no record has no record to choose.
        """
        if not found:
            raise MapColouringError("no sequence record to choose between")
        records = self._strain_records([(e, a, "") for e, a, _ in found])
        aligned = self._strain_aligned(row, records)
        passage_of = {(e, a): p for e, a, p in found}
        record = min(
            records,
            key=lambda r: _serum_record_order(
                serum_passage,
                passage_of[(r.epi_isl, r.accession)],
                aligned.get_pair(r.epi_isl, r.accession),
                r.epi_isl,
                self.rules.passages,
            ),
        )
        passage = passage_of[(record.epi_isl, record.accession)]
        return _SerumRecord(
            record,
            passage,
            aligned,
            aligned.get_pair(record.epi_isl, record.accession),
            serum_record_rank(serum_passage, passage, self.rules.passages),
            len(found),
        )

    def _strain_index(self, row: str) -> dict[tuple[str, str, str], list[tuple[str, str, str]]]:
        """Every record of the row's sequence version the join read, by strain name key."""
        import duckdb

        if row not in self._strains:
            ref = StoreRef.from_json(self.links.refs["sequences"][row])
            files = sorted((self._store.resolve(ref) / "isolates").glob("*/*.parquet"))
            if not files:
                raise MapColouringError(f"sequences/{row}@{ref.version}: no isolates to read")
            rows = duckdb.execute(
                "SELECT epi_isl, accession, name, coalesce(passage, '') "
                "FROM read_parquet(?, union_by_name = true)",
                [[f.as_posix() for f in files]],
            ).fetchall()
            index: dict[tuple[str, str, str], list[tuple[str, str, str]]] = {}
            for epi_isl, accession, name, passage in rows:
                key = _strain_key(name or "")
                if key is not None:
                    index.setdefault(key, []).append((epi_isl, accession, passage))
            self._strains[row] = index
        return self._strains[row]

    def _strain_records(self, found: Sequence[tuple[str, str, str]]) -> list[StrainRecord]:
        """The records with their clade rows (and evidence), from the clade tables the join read."""
        from af.map.vaccine_colours import StrainRecord

        if not found:
            return []
        pairs = [f"{e}|{a}" for e, a, _ in found]
        clades = {
            (e, a): (c, x, s)
            for e, a, c, x, s in self._con.execute(
                "SELECT epi_isl, accession, clade, clade_evidence, supported_clade "
                "FROM clade_rows WHERE list_contains(?, epi_isl || '|' || accession)",
                [pairs],
            ).fetchall()
        }
        return [
            StrainRecord(e, a, cls, *clades.get((e, a), (None, None, None))) for e, a, cls in found
        ]

    def _strain_aligned(self, row: str, records: Sequence[StrainRecord]) -> AlignedSequences:
        """The records' aligned amino acids, from the sequence version the join read."""
        import duckdb

        from af.clades.sequence import AlignedSequence, GapSupport
        from af.serology.outputs import AlignedSequences

        ref = StoreRef.from_json(self.links.refs["sequences"][row])
        files = sorted((self._store.resolve(ref) / "sequences").glob("*/*.parquet"))
        pairs = [f"{r.epi_isl}|{r.accession}" for r in records]
        rows = duckdb.execute(
            "SELECT epi_isl, accession, aa_aligned FROM read_parquet(?, union_by_name = true) "
            "WHERE aa_aligned IS NOT NULL AND list_contains(?, epi_isl || '|' || accession)",
            [[f.as_posix() for f in files], pairs],
        ).fetchall()
        return AlignedSequences(
            {(e, a): AlignedSequence(aa, gaps=GapSupport.OBSERVED) for e, a, aa in rows}
        )

    def store_refs(self, datasets: Collection[str] | None = None) -> list[dict[str, str]]:
        """The store versions a store-coloured figure was drawn from: exactly the ones READ
        (serology, and the sequences and clades the join read), never CURRENT at the time of
        asking, which may have moved since.

        ``datasets`` limits sequences and clades to the ones a chart colours with (its
        provenance ``datasets``, :meth:`chart_datasets`): a figure cites what its colours
        depend on, so a B/Vic figure is not held stale by an H1 clade table (7 Oct 2026).
        Without it, every dataset the run's join read."""
        wanted = (lambda d: True) if datasets is None else (lambda d: d in datasets)
        sequences = self.links.refs["sequences"]
        refs = [self.serology.to_json()]
        refs += [sequences[d] for d in sorted(sequences) if wanted(d)]
        refs += sorted(
            (r for r in self.links.refs["clades"] if wanted(r["dataset"])),
            key=lambda r: r["dataset"],
        )
        return refs

    def chart_datasets(self, chart: Chart, row: str) -> frozenset[str]:
        """The sequence datasets a chart's colours can come from: its own subtype row, plus
        every dataset its antigens' preparations matched a sequence in.

        A preparation is matched only within its own table subtype and lineage
        (:mod:`af.serology.joins`), so this is the chart's row today; a Yamagata-lineage antigen
        on a B/Victoria chart would add byam. The row is always in, so a chart with no
        sequenced antigen still names what it was coloured against."""
        keys, _ = self._chart_keys(chart)
        return self.preparation_datasets(keys, row)

    def preparation_datasets(self, keys: Sequence[PreparationKey], row: str) -> frozenset[str]:
        """:meth:`chart_datasets` for a list of preparations: the row, plus every dataset they
        matched a sequence in."""
        found: set[str] = {row}
        for key in keys:
            prep = self._sequences.get(key)
            if prep is not None:
                found |= prep.datasets
        return frozenset(found)


def chart_subtype(chart: Chart) -> Subtype:
    """The chart's row in af's subtype table, from its own data: the chart's virus type ("V")
    and the lineage code ("L", e.g. "V"; none for A subtypes) most of its antigens carry.

    The one copy of this rule: the map build (titles, vaccines, lineage-minority report) and
    the store colouring both call it. Never from the folder name (design rule 10), and never a
    "B means B/Vic" default: a B chart whose antigens carry no lineage, or two lineages
    equally, is an error. A few antigens of another lineage (a lab testing an old B/Yamagata
    strain against B/Victoria sera) do not change the map's lineage; the build reports them
    (:func:`af.map.build.lineage_minority`), and the store colours them by the map's row.
    """
    from af.util.subtypes import SubtypeError, subtypes

    ranked = Counter(str(a.extra.get("L", "")) for a in chart.antigens).most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        counts = {c or "none": n for c, n in ranked}
        raise MapColouringError(
            f"chart carries antigen lineages equally {counts}: which map is this?"
        )
    try:
        return subtypes().for_chart(str(chart.info.get("V", "")), ranked[0][0] if ranked else "")
    except SubtypeError as exc:
        raise MapColouringError(str(exc)) from exc


def chart_row(chart: Chart) -> str:
    """The subtype row key (``af/subtypes.toml``) a chart is coloured by: :func:`chart_subtype`."""
    return chart_subtype(chart).key


def _strain_key(name: str) -> tuple[str, str, str] | None:
    """A strain's location/isolate/year key, the same for a table's antigen name and a sequence
    record's name (af.seq.names normalises both as the matcher does). A chart's name may come from
    ae or AD, or from an af table stored before table names went through the same normaliser, so
    it is normalised here rather than trusted."""
    from af.seq.matching import name_key
    from af.seq.names import normalise

    return name_key(normalise(name).name)


@dataclass(frozen=True)
class SerumStrain:
    """A serum's strain as one of its sequence records says it (:meth:`StoreColours.for_sera`).
    ``clade`` None: unknown (no record, or no clade row); ``lineage`` as
    :func:`af.clades.nomenclature.lineage` gives it, root first."""

    serum: int  # chart index: internal, never a selector
    epi_isl: str | None
    accession: str | None
    record_passage: str | None
    clade: str | None
    lineage: tuple[str, ...] | None
    aa: dict[int, str]
    why: str
    # the legend labels its record paints with on a map of the scheme given (Q255 b); None
    # when no scheme was given or the strain has no record
    labels: frozenset[str] | None = None


def serum_record_rank(serum_passage: str, record_passage: str, passages: PassageMatcher) -> int:
    """How far a sequence record's passage is from a serum's, as ae ranks seqdb records: ae's
    ladder, :func:`af.seq.matching.ae_rank_ladder`, which antigen ties use too. Here the passages
    are compared written canonically (:class:`af.seq.passage_match.PassageMatcher`), and the egg
    test is the last step's, as ae's; a passage that is not canonical ranks 90. Antigen ties
    read passages differently, on purpose and after measurement: see ``ae_rank_ladder``."""
    from af.chart.serum_circles import last_step_is_egg
    from af.seq.matching import ae_rank_ladder

    mine = _canonical_passage(serum_passage, passages)
    theirs = _canonical_passage(record_passage, passages)
    if not mine or not theirs:
        return 90
    a, b = _STEPS.findall(mine), _STEPS.findall(theirs)
    return ae_rank_ladder(
        mine == theirs,
        a[-1] if a else None,
        b[-1] if b else None,
        last_step_is_egg(mine) == last_step_is_egg(theirs),
    )


def _canonical_passage(text: str, passages: PassageMatcher) -> str | None:
    """A passage written canonically; a count of "?" (a serum's "SIAT?", "E?") is read as the
    tables write an unknown count, "X"."""
    if not text.strip():
        return None
    steps, _ = passages.canonical(re.sub(r"(?<=[A-Za-z])\?", "X", text))
    return steps


_STEPS = re.compile(r"([A-Z]+)(\d+|\?)?")


def _reason_counts(points: Sequence[PointSequence]) -> Counter[str]:
    """Each reason once, with ``"sequence"`` for the points that have one (design rule 1): a
    caller reports how many it could test and why the rest it could not."""
    return Counter(p.reason or "sequence" for p in points)


def _serum_record_order(
    serum_passage: str,
    record_passage: str,
    seq: AlignedSequence | None,
    epi_isl: str,
    passages: PassageMatcher,
) -> tuple[int, bool, int, int]:
    """Closest passage first; among equals one with an alignment, then the fewest unread amino
    acids (a partial sequence reads as gaps), then the lowest EPI_ISL."""
    rank = serum_record_rank(serum_passage, record_passage, passages)
    unread = 0 if seq is None else _unread(seq.amino_acids)
    return (rank, seq is None, unread, _epi_number(epi_isl))


def _unread(amino_acids: str) -> int:
    return sum(1 for a in amino_acids if a in "-X")


def _epi_number(epi_isl: str) -> int:
    digits = "".join(ch for ch in epi_isl if ch.isdigit())
    return int(digits) if digits else 0


def _record_key(i: int) -> PreparationKey:
    """A stand-in preparation key for the i-th record of a vaccine's strain, styled as if a
    preparation had matched it (af.geo.colours.dot_styles takes preparations)."""
    return ("vaccine strain", f"record {i}", "", (), "")
