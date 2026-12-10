"""Colour geo dots by clade: one rule set, the clade workstream's colour schemes.

Today's geo maps carry a second copy of the clade rules (``conference_data.py``'s
``geographic_coloring``: aa substitutions per colour, "the later row wins"), separate
from the tables that colour trees and maps. Here a dot takes its colour from the same
:class:`af.clades.colours.ColourScheme` everything else uses, through its
:meth:`~af.clades.colours.ColourScheme.entry_for` (the last matching row wins, as in the
round's tables; Sarah, Q80). There is no geo-specific rule table.

A preparation gets a colour only when it has one sequence (:mod:`af.serology.joins`),
that sequence has a clade assignment, and the scheme has an entry for it. Every other
case is drawn with the uncoloured style and counted by reason, so a thin map says why.
Proxy pairings (the lab paired the antigen with a related isolate's sequence) are used
by default and counted; ``use_proxies=False`` leaves them uncoloured instead.

A preparation whose name found several different sequences (a refused tie, no sequence
chosen) is coloured when every tied sequence gives the same style, and otherwise by the one
ae's rank takes (Sarah, Q81: "Agree + ae's rank for splits"). Both are counted in
``ColourCounts.ties``, so a figure says how many of its dots came from ties. Dots coloured
through a doubtful match ae uses (egg antigen with only a cell sequence, reassortant, lab
EPI_ISL whose name differs; Sarah, Q81 D) are counted per doubt in ``ColourCounts.doubtful``.

A preparation whose table rows name two GISAID records of one virus is coloured by the record
whose passage matches its own; when none or several match, by the records only if they agree
(Sarah, Q81, 30 Sep: "Passage-matched record"). Counted in ``ColourCounts.rows``. Passage stays
part of antigen identity: egg and cell preparations are never merged; this chooses only among
the records one preparation's rows already name.

A sequence the nomenclature names no clade for can still be coloured by a GROUP that needs no
clade (one with an empty anchor: substitutions alone), because the scheme's own rows may say so
(Sarah, 2 Oct 2026: "af will need to fix this going forward"). No clade row and no anchored
group can match such a virus, and the scheme's row order still decides (Q80). Each coloured dot
records its ``basis``: by its clade, or by a group with no clade named.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from af.clades.colours import ColourScheme
from af.clades.groups import GroupSet
from af.clades.nomenclature import CladeSet
from af.clades.sequence import AlignedSequence
from af.seq.matching import TIE_AGREES, TIE_RANKED
from af.serology.joins import (
    ROWS_PASSAGE_MATCHED,
    ROWS_SAME_SEQUENCE,
    PreparationKey,
    PreparationSequence,
    TiedSequence,
)
from af.serology.query import Preparation

#: How a coloured dot got its colour: the virus's clade (any row matched with a clade named) ...
BASIS_CLADE = "clade"
#: ... or a group needing no clade, for a sequence the nomenclature names no clade for.
BASIS_GROUP_NO_CLADE = "group, no clade named"
#: ... or the deepest clade its sequence supports, where the tree's clade is contradicted by
#: the sequence at that clade's own loci (Sarah, 8 Oct 2026: clade_evidence "contradicted").
BASIS_SUPPORTED_CLADE = "supported clade, tree clade contradicted"
#: ... or, where the tree's clade is contradicted and its sequence supports no clade on its
#: lineage (the hierarchy's root), the tree's clade by placement alone, flagged with a warning
#: (Sarah, Q183 b, 14 Oct 2026). A dot painted so is never silent: see placement_warning().
BASIS_PLACEMENT = "tree placement only, no clade supported by its sequence"
#: ... or, with ``paint_clade = "placement"`` (opt-in per round, Q455), the tree's clade by
#: placement although its own loci are contradicted or unobserved: painted as the tree pages draw
#: it, the evidence recorded and counted (ColourCounts.evidence_overridden), never acted on.
BASIS_PLACEMENT_BY_CONFIG = "tree placement, clade evidence recorded only"
#: ... or a row of the round's own signature table (opt-in per round, Q567/Q587): no clade enters
#: it, so a dot painted this way carries the table's label and nothing from af's clade store.
BASIS_SIGNATURE = "signature table row"
#: ... or that table's unlabelled catch-all row (any sequence): drawn in its fill, as shipped, but
#: with no label, so no key row and no uncoloured class (Q609: the shipped legend has no row for
#: it). The I7 point carries ``catch_all``; the key counts it under ``catch_all_unkeyed`` when the
#: slot's look leaves it unkeyed (Q618), and refuses it otherwise.
BASIS_CATCH_ALL = "signature table catch-all row"

#: What decides a tree-labelled record's colour (``[colouring] paint_clade``). ``evidence`` (the
#: default, Sarah 8 Oct 2026, Q124/Q124c): unobserved -> unsequenced, contradicted -> the deepest
#: supported clade. ``placement`` (opt-in per round, Q455): the tree's clade, as the tree pages
#: draw it; the evidence is still recorded and counted.
PAINT_EVIDENCE, PAINT_PLACEMENT = "evidence", "placement"
CLADE_PAINTS = (PAINT_EVIDENCE, PAINT_PLACEMENT)

# Why an uncoloured dot is uncoloured, beyond "no sequence" (states carried on the DotStyle so
# the maps can act on them; reasons counted in ColourCounts.uncoloured). Tree-derived clades
# only: 04-clades' clade_evidence on method="tree" rows (Sarah, 8 Oct 2026).
#: The tree's clade cannot be shown from the sequence (an own locus unobserved, strict): the
#: clade is not known, so the dot is drawn as an unsequenced one.
STATE_UNOBSERVED = "clade not observable in its sequence"
#: The tree's clade is contradicted, its sequence supports no clade it descends from, and the
#: colour scheme has no row for the tree's clade either, so placement cannot paint it (Q183 b).
STATE_NO_SUPPORTED = "contradicted, no supported clade"
#: The supported clade has no row in the colour scheme: a scheme gap, reported as a warning.
STATE_NO_SCHEME_ROW = "supported clade not in the colour scheme"
#: The record's own clade has no row in the colour scheme, the tree's clade not having been
#: contradicted: the same gap on the ordinary path (Q395, 1 Dec 2026). Kept apart from
#: :data:`STATE_NO_SCHEME_ROW` and so OUT of :data:`af.geo.records.UNPAINTED_STATES`, because
#: :func:`unpainted_warning`'s sentence speaks of a supported clade and contradicted loci, which
#: these points do not have. They are keyed as a clade the scheme lacks and counted by clade
#: (ColourCounts.unpainted_clades), and have a sentence of their own (:func:`scheme_gap_warning`)
#: above :data:`SCHEME_GAP_WARNING_SHARE` of a map's drawn antigens (Sarah, Q408).
STATE_NO_SCHEME_ROW_OWN_CLADE = "own clade not in the colour scheme"
#: Both ways a dot can be left uncoloured by a gap in the scheme; each names the clade the scheme
#: has no row for in ``DotStyle.clade``, and both are counted in ``ColourCounts.unpainted_clades``.
SCHEME_GAP_STATES = frozenset({STATE_NO_SCHEME_ROW, STATE_NO_SCHEME_ROW_OWN_CLADE})
#: A map, or a geo month page, warns about ordinary-path scheme gaps when they are MORE than this
#: share of what it draws: a map's antigens, a page's dots (one per virus) (Sarah, 2 Dec 2026, Q408
#: b: above 1%; 00, same day, for geo: "one page is one map, one dot is one virus"). At or below it
#: they are only counted per clade. The contradicted path's warnings (Sarah, 8 Oct 2026) have no
#: threshold and are not touched.
SCHEME_GAP_WARNING_SHARE = 0.01
#: ColourCounts.evidence for a preparation whose tied or several-row candidates differ in evidence.
EVIDENCE_MIXED = "mixed"
#: A tie whose observed candidates disagree while ae's ranked one is unobserved (it abstains).
TIE_RANKED_UNOBSERVED = "tie: observed sequences disagree, the ranked one is unobserved"
#: Geo only (Sarah, Q215): the preparation reached no sequence at all (no record, rows naming
#: different ones, or a tie), so its dot is "not sequenced", not "clade not defined". Set by the
#: geo build on top of these styles (af.serology.outputs), never by dot_styles, so maps keep
#: drawing every uncoloured antigen alike.
STATE_NO_SEQUENCE = "no sequence"
#: Geo only (Q215), likewise: why a sequenced preparation shows no clade where dot_styles leaves no
#: state: its record has no clade row, the nomenclature names no clade for it, or its rows or tied
#: candidates were not resolved to one record.
STATE_NO_ASSIGNMENT = "no clade assignment"
STATE_NOMENCLATURE_NONE = "nomenclature names no clade"
STATE_UNRESOLVED = "rows or tied sequences not resolved"


@dataclass(frozen=True)
class DotStyle:
    """How a dot is drawn. ``label`` is the legend text; the uncoloured style has none.

    ``basis`` says how a coloured dot got its colour (a ``BASIS_*``); it is part of equality,
    so tied sequences reaching one colour by different routes do not count as agreeing. A dot
    painted with :data:`BASIS_PLACEMENT` carries the tree's label in ``tree_clade``: it is
    painted, but flagged (:func:`placement_warning`).
    """

    label: str
    colour: str | None  # None: outline only
    basis: str = ""
    # for an uncoloured dot, a STATE_* when clade evidence left it so; with a SCHEME_GAP_STATES
    # one, ``clade`` names the clade the scheme has no row for
    state: str = ""
    clade: str = ""
    # with STATE_NO_SCHEME_ROW / STATE_NO_SUPPORTED / BASIS_PLACEMENT: the tree's label
    tree_clade: str = ""


UNCOLOURED = DotStyle(label="", colour=None)
NOT_SEQUENCED = DotStyle(label="", colour=None, state=STATE_NO_SEQUENCE)


@dataclass
class ColourCounts:
    coloured: Counter[str] = field(default_factory=Counter)  # legend label -> preparations
    uncoloured: Counter[str] = field(default_factory=Counter)  # reason -> preparations
    ties: Counter[str] = field(default_factory=Counter)  # TIE_AGREES / TIE_RANKED -> preparations
    doubtful: Counter[str] = field(default_factory=Counter)  # doubt flag -> coloured preparations
    rows: Counter[str] = field(default_factory=Counter)  # ROWS_* resolution -> preparations
    basis: Counter[str] = field(default_factory=Counter)  # BASIS_* -> coloured preparations
    # clade_evidence of each preparation's records ("supported", "unobserved", "contradicted";
    # EVIDENCE_MIXED when tied or several-row candidates differ); tree-derived records only
    evidence: Counter[str] = field(default_factory=Counter)
    # supported clade -> preparations left unpainted because the scheme has no row for it
    unpainted_clades: Counter[str] = field(default_factory=Counter)
    # tree clade -> preparations painted by tree placement alone, flagged (Q183 b)
    placement_clades: Counter[str] = field(default_factory=Counter)
    # paint_clade = "placement" (Q455): evidence state -> records painted by their tree clade
    # although that evidence would have changed their colour under the default
    evidence_overridden: Counter[str] = field(default_factory=Counter)


def dot_styles(
    sequences_of: Mapping[PreparationKey, PreparationSequence],
    aligned: Callable[[str, str], AlignedSequence | None],
    scheme: ColourScheme,
    clade_set: CladeSet,
    group_set: GroupSet | None = None,
    *,
    use_proxies: bool = True,
    paint_clade: str = PAINT_EVIDENCE,
) -> tuple[Callable[[Preparation | PreparationKey], DotStyle], ColourCounts]:
    """A function giving each preparation its style, and the counts it keeps as it goes.

    The function takes a serology :class:`~af.serology.query.Preparation` (geo) or its key
    directly (:func:`af.serology.joins.preparation_key`, the maps): one key, one copy.

    ``aligned(epi_isl, accession)`` returns the sequence the groups are tested against
    (from the sequence store); None means the sequence store has no aligned sequence.

    ``paint_clade`` (:data:`CLADE_PAINTS`): whether a tree-labelled record's clade evidence
    decides its colour (the default) or is only recorded (``placement``, Q455).
    """
    if paint_clade not in CLADE_PAINTS:
        raise ValueError(f"paint_clade {paint_clade!r}: expected one of {', '.join(CLADE_PAINTS)}")
    counts = ColourCounts()
    cache: dict[PreparationKey, DotStyle] = {}

    def style(prep: Preparation | PreparationKey) -> DotStyle:
        key = prep if isinstance(prep, tuple) else prep.key()
        if key not in cache:
            cache[key], reason = _style(key)
            linked = sequences_of.get(key)
            evidence = _evidence(linked) if linked is not None else ""
            if evidence:
                counts.evidence[evidence] += 1
            if cache[key].state in SCHEME_GAP_STATES:  # both paths name the clade they lack
                counts.unpainted_clades[cache[key].clade] += 1
            if cache[key].basis == BASIS_PLACEMENT_BY_CONFIG and evidence:
                counts.evidence_overridden[evidence] += 1
            if cache[key].basis == BASIS_PLACEMENT:
                counts.placement_clades[cache[key].tree_clade] += 1
            if reason:
                counts.uncoloured[reason] += 1
            else:
                counts.coloured[cache[key].label] += 1
                counts.basis[cache[key].basis] += 1
                linked = sequences_of.get(key)
                counts.doubtful.update(linked.doubts if linked is not None else ())
        return cache[key]

    def _style(key: PreparationKey) -> tuple[DotStyle, str]:
        linked = sequences_of.get(key)
        if linked is None:
            return UNCOLOURED, "no sequence"
        if linked.conflict:
            return _rows(linked)
        if linked.pairing == "proxy" and not use_proxies:
            return UNCOLOURED, "proxy pairing not used"
        if linked.tied:
            return _tie(linked)
        if linked.resolution == ROWS_SAME_SEQUENCE:  # rows naming copies of one sequence
            counts.rows[ROWS_SAME_SEQUENCE] += 1
        return _sequence_style(linked)

    def _evidence(linked: PreparationSequence) -> str:
        """The preparation's evidence: its own record's, or its candidates' when tied or named by
        rows (whose own field is empty); EVIDENCE_MIXED when the candidates differ."""
        if linked.tied:
            candidates = linked.tied
        elif linked.conflict and linked.resolution != ROWS_PASSAGE_MATCHED:
            candidates = linked.alternatives
        else:
            return linked.clade_evidence or ""
        found = {c.clade_evidence for c in candidates if c.clade_evidence}
        return found.pop() if len(found) == 1 else EVIDENCE_MIXED if found else ""

    def _observed(candidates: Sequence[TiedSequence]) -> Sequence[TiedSequence]:
        """Sarah, Q135 (11 Oct 2026): "observed record wins". An unobserved candidate abstains
        when another is observed; with none observed, all stay (and agree on unobserved)."""
        observed = [c for c in candidates if c.clade_evidence != "unobserved"]
        return observed or candidates

    def _rows(linked: PreparationSequence) -> tuple[DotStyle, str]:
        """Rows naming different records: the passage-matched one, else only if they agree."""
        if linked.resolution == ROWS_PASSAGE_MATCHED:
            counts.rows[ROWS_PASSAGE_MATCHED] += 1
            return _sequence_style(linked)
        results = {_sequence_style(a) for a in _observed(linked.alternatives)}
        if len(results) == 1 and linked.resolution:
            counts.rows[linked.resolution] += 1
            return results.pop()
        return UNCOLOURED, "rows name different sequences"

    def _tie(linked: PreparationSequence) -> tuple[DotStyle, str]:
        """Every tied sequence styled as if it were the match; agree, or ae's rank decides."""
        candidates = _observed(linked.tied)
        results = {_sequence_style(t) for t in candidates}
        if len(results) == 1:
            counts.ties[TIE_AGREES] += 1
            return results.pop()
        if linked.ranked is None:
            return UNCOLOURED, "tie with no ranked sequence"
        if linked.ranked not in candidates:
            return UNCOLOURED, TIE_RANKED_UNOBSERVED
        counts.ties[TIE_RANKED] += 1
        return _sequence_style(linked.ranked)

    def _sequence_style(record: PreparationSequence | TiedSequence) -> tuple[DotStyle, str]:
        """One record's style. Its clade evidence (tree-derived clades) decides which clade
        paints it: unobserved, none; contradicted, the deepest supported clade, or with none
        supported, the tree's own clade by placement, flagged (Q183 b); else its own.
        The evidence is 04-clades' and is read, never recomputed here."""
        epi_isl, accession, clade = record.epi_isl, record.accession, record.clade
        assert epi_isl is not None and accession is not None
        basis, tree_clade, evidence = BASIS_CLADE, "", record.clade_evidence
        if paint_clade == PAINT_PLACEMENT and evidence in ("unobserved", "contradicted") and clade:
            # the tree placed it: paint that clade; the evidence is counted, not acted on
            basis, evidence = BASIS_PLACEMENT_BY_CONFIG, None
        if evidence == "unobserved":
            return DotStyle("", None, state=STATE_UNOBSERVED), STATE_UNOBSERVED
        if evidence == "contradicted":
            if not record.supported_clade:
                if not clade:  # nothing placed it either
                    return DotStyle("", None, state=STATE_NO_SUPPORTED), STATE_NO_SUPPORTED
                tree_clade, basis = clade, BASIS_PLACEMENT
            else:
                tree_clade, clade = clade or "", record.supported_clade
                basis = BASIS_SUPPORTED_CLADE
        if clade is None:
            return UNCOLOURED, "no clade assignment"
        if clade == "":
            # Known to have no clade: only a group needing none can colour it. The reason for
            # one that stays uncoloured is unchanged, so earlier counts stay comparable.
            no_clade = aligned(epi_isl, accession)
            found = scheme.entry_for(None, no_clade, clade_set, group_set) if no_clade else None
            if found is None:
                return UNCOLOURED, "nomenclature names no clade"
            return DotStyle(found.legend, found.colour, BASIS_GROUP_NO_CLADE), ""
        sequence = aligned(epi_isl, accession)
        if sequence is None:
            return UNCOLOURED, "no aligned sequence"
        entry = scheme.entry_for(clade, sequence, clade_set, group_set)
        if entry is None:
            if basis == BASIS_SUPPORTED_CLADE:
                gap = DotStyle(
                    "", None, state=STATE_NO_SCHEME_ROW, clade=clade, tree_clade=tree_clade
                )
                return gap, STATE_NO_SCHEME_ROW
            if basis == BASIS_PLACEMENT:
                none = DotStyle("", None, state=STATE_NO_SUPPORTED, tree_clade=tree_clade)
                return none, STATE_NO_SUPPORTED
            # The record's own clade has no row either: the same scheme gap, reached by the
            # ordinary path (Q395). It carries a state of its own so the dot is keyed as a clade
            # the scheme lacks and the clade is counted; without one it was keyed "clade not
            # defined", under no clade, so one gap was named on one path and nowhere on the
            # other. The reason string is unchanged, so the uncoloured counts stay comparable.
            gap = DotStyle("", None, state=STATE_NO_SCHEME_ROW_OWN_CLADE, clade=clade)
            return gap, "not in the colour scheme"
        if basis == BASIS_PLACEMENT:  # the tree's label rides along for the flag's sentence
            return DotStyle(entry.legend, entry.colour, basis, tree_clade=tree_clade), ""
        return DotStyle(entry.legend, entry.colour, basis), ""

    return style, counts


def unpainted_warning(
    count: int,
    clade: str | None,
    tree_clades: Mapping[str, int],
    scheme: str,
    *,
    reference: int | None = None,
    unit: tuple[str, str] = ("antigen", "antigens"),
) -> str:
    """The one sentence for points left unpainted by tree-clade evidence (Sarah, 8 Oct 2026:
    "Please give a warning when antigens are unpainted because the scheme does not have a
    color for them"). Composed here only; maps, geo and the report copy it verbatim.

    ``clade`` is the supported clade the scheme has no row for, or None when the sequences
    support no clade on their lineage and the scheme has no row for the tree's label either
    (with a row, they are painted by placement: :func:`placement_warning`). ``tree_clades``
    counts the tree's labels of those points.
    ``reference`` (maps) is how many are reference antigens; geo, whose dots are viruses, passes
    none and its own ``unit``.
    """
    noun = unit[0] if count == 1 else unit[1]
    verb = "is" if count == 1 else "are"
    refs = f", {reference} of them reference antigens," if reference is not None else ""
    labels = ", ".join(
        f"{t} {n}" for t, n in sorted(tree_clades.items(), key=lambda kv: (-kv[1], kv[0]))
    )
    if clade is None:  # placement could not paint them either (Q183 b)
        return (
            f"WARNING: {count} {noun}{refs} {verb} not painted: no clade on their lineage is "
            f"supported by their own sequence (tree labels: {labels}; own loci contradicted), "
            f"and colour scheme {scheme} has no row for their tree labels."
        )
    return (
        f"WARNING: {count} {noun}{refs} {verb} not painted: their sequences support clade "
        f"{clade} (tree labels: {labels}; own loci contradicted), and colour scheme {scheme} "
        f"has no row for {clade}."
    )


def scheme_gap_warning(
    count: int,
    clade: str,
    scheme: str,
    *,
    gap: int,
    drawn: int,
    reference: int | None = None,
    unit: tuple[str, str] = ("antigen", "antigens"),
    where: str = "this map",
) -> str:
    """The one sentence for points of one clade the scheme has no row for, their tree's clade
    not contradicted (Sarah, Q402 a and Q408 b, 2 Dec 2026). Not :func:`unpainted_warning`'s
    sentence, which speaks of a supported clade and contradicted loci: these points have neither.
    Composed here only; maps, geo and the report copy it verbatim.

    ``gap`` of the ``drawn`` points have such a clade, over all its clades: the share the threshold
    is on (:data:`SCHEME_GAP_WARNING_SHARE`). ``reference`` and ``unit`` as in
    :func:`unpainted_warning`; ``where`` names the map or page the share is of.
    """
    noun, verb = (unit[0], "is") if count == 1 else (unit[1], "are")
    refs = f", {reference} of them reference antigens," if reference is not None else ""
    return (
        f"WARNING: {count} {noun}{refs} {verb} not painted: colour scheme {scheme} has no row "
        f"for their clade, {clade} (clades without a row: {gap} of the {drawn} {unit[1]} drawn on "
        f"{where}, {100 * gap / drawn:.1f}%)."
    )


def scheme_gap_report(
    clades: Mapping[str, tuple[int, int | None]],
    drawn: int,
    scheme: str,
    *,
    unit: tuple[str, str] = ("antigen", "antigens"),
    where: str = "this map",
) -> dict[str, Any]:
    """What one map or page says of the clades its scheme has no row for (Q408): always the
    counts, zero included, with the unit of the share stated; per clade the warning sentence, or
    null when the share is at or below the threshold. ``clades``: clade -> (points, reference
    antigens, None where the unit has none). The share is over all the clades together."""
    gap = sum(n for n, _ in clades.values())
    warn = gap > SCHEME_GAP_WARNING_SHARE * drawn
    found = []
    for clade, (n, reference) in sorted(clades.items()):
        entry: dict[str, Any] = {"clade": clade, "points": n}
        if reference is not None:
            entry["reference_antigens"] = reference
        entry["warning"] = (
            scheme_gap_warning(
                n, clade, scheme, gap=gap, drawn=drawn, reference=reference, unit=unit, where=where
            )
            if warn
            else None
        )
        found.append(entry)
    return {
        "unit": f"{unit[1]} drawn on {where}",
        "warn_above_share": SCHEME_GAP_WARNING_SHARE,
        "drawn": drawn,
        "gap": gap,
        "warned_clades": len(found) if warn else 0,
        "scheme": scheme,
        "clades": found,
    }


def placement_warning(
    count: int,
    tree_clades: Mapping[str, int],
    *,
    reference: int | None = None,
    unit: tuple[str, str] = ("antigen", "antigens"),
) -> str:
    """The one sentence for points painted by tree placement alone: their tree clade is
    contradicted and their sequences support no clade on its lineage (Sarah, Q183 b, 14 Oct
    2026: colour by placement, flagged). The sibling of :func:`unpainted_warning`, composed
    here only; maps, geo and the report copy it verbatim. ``tree_clades`` counts the tree's
    labels, which are the clades they are painted as; ``reference`` and ``unit`` as there.
    """
    noun = unit[0] if count == 1 else unit[1]
    verb = "is" if count == 1 else "are"
    refs = f", {reference} of them reference antigens," if reference is not None else ""
    labels = ", ".join(
        f"{t} {n}" for t, n in sorted(tree_clades.items(), key=lambda kv: (-kv[1], kv[0]))
    )
    return (
        f"WARNING: {count} {noun}{refs} {verb} painted by tree placement only: no clade on their "
        f"lineage is supported by their own sequence (painted as tree labels: {labels}; own loci "
        f"contradicted)."
    )
