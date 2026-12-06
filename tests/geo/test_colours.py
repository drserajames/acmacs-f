"""Dot colours from a colour scheme, with every uncoloured dot counted by reason."""

import datetime
from dataclasses import replace
from pathlib import Path

from af.clades.colours import ColourEntry, ColourScheme
from af.clades.sequence import AlignedSequence
from af.geo.colours import BASIS_CLADE, BASIS_GROUP_NO_CLADE, UNCOLOURED, DotStyle, dot_styles
from af.geo.records import Month, geo_counts, to_i7
from af.serology.joins import PreparationSequence
from af.serology.outputs import sequence_state
from af.serology.query import Preparation
from tests.clades.synthetic import build_clone, load_synthetic

SUBTYPE = "A(H3N2)"


def prep(name: str) -> Preparation:
    day = datetime.date(2021, 1, 9)
    return Preparation(SUBTYPE, "", name, "", (), "E3", day, "LABX", day)


def key(p: Preparation) -> tuple[str, str, str, tuple[str, ...], str]:
    return (p.subtype, p.name, p.reassortant, p.annotations, p.passage)


def linked(
    clade: str | None, pairing: str = "exact", conflict: bool = False
) -> PreparationSequence:
    if conflict:
        return PreparationSequence(None, None, None, pairing, conflict=True)
    return PreparationSequence("EPI_ISL_1", "ACC1", clade, pairing, conflict=False)


SCHEME = ColourScheme(
    subtype=SUBTYPE,
    name="test",
    entries=(
        ColourEntry(order=1, key="P", legend="Clade P", colour="#aa0000", is_group=False),
        ColourEntry(order=2, key="P.1", legend="Clade P.1", colour="#0000aa", is_group=False),
    ),
)


def test_styles_and_reasons(tmp_path: Path) -> None:
    clade_set = load_synthetic(build_clone(tmp_path / "clone").parent)
    preps = {n: prep(n) for n in ("A-1", "B-2", "C-3", "D-4", "E-5", "F-6", "G-7", "H-8")}
    links = {
        key(preps["A-1"]): linked("P.1.1"),  # deepest entry it lies within: P.1
        key(preps["B-2"]): linked("P.2"),  # only within P
        key(preps["C-3"]): linked(""),  # nomenclature names no clade
        key(preps["E-5"]): linked(None, conflict=True),
        key(preps["F-6"]): linked("P.1", pairing="proxy"),
        key(preps["G-7"]): linked(None),  # sequence, but no clade row
        key(preps["H-8"]): linked("P.1"),  # no aligned sequence (below)
    }  # D-4 has no sequence at all

    def aligned(epi: str, acc: str) -> AlignedSequence | None:
        return None if style_calls["H-8"] else AlignedSequence("K" * 30)

    style_calls = {"H-8": False}
    style, counts = dot_styles(links, aligned, SCHEME, clade_set, use_proxies=False)
    got = {}
    for name, p in preps.items():
        style_calls["H-8"] = name == "H-8"
        got[name] = style(p)
    assert got["A-1"] == DotStyle("Clade P.1", "#0000aa", BASIS_CLADE)
    assert got["B-2"] == DotStyle("Clade P", "#aa0000", BASIS_CLADE)
    assert all(got[n] == UNCOLOURED for n in ("C-3", "D-4", "E-5", "F-6", "G-7", "H-8"))
    assert counts.coloured == {"Clade P.1": 1, "Clade P": 1}
    assert counts.uncoloured == {
        "nomenclature names no clade": 1,
        "no sequence": 1,
        "rows name different sequences": 1,
        "proxy pairing not used": 1,
        "no clade assignment": 1,
        "no aligned sequence": 1,
    }
    # styled dots reach the I7 document with their legend label as the clade; the uncoloured
    # ones by class (Q215): only D-4 reached no sequence, the rest were sequenced
    geo = geo_counts(
        list(preps.values()), Month(2021, 1), Month(2021, 1), lambda n: "Place",
        style_of=lambda p: sequence_state(style(p), links.get(key(p))),
    )  # fmt: skip
    (period,) = to_i7(geo, SUBTYPE)["periods"]
    points = period["locations"][0]["points"]
    assert points[0] == {"color": "transparent", "count": 5, "uncoloured": "clade_not_defined"}
    assert period["clade_not_defined"] == {  # why, by stable id: the record's own reason
        "nomenclature_none": 1, "unresolved_match": 1, "no_assignment": 1, "other": 2
    }  # fmt: skip
    assert {"color": "transparent", "count": 1, "uncoloured": "not_sequenced"} in points
    assert {"color": "#0000aa", "count": 1, "clade": "Clade P.1"} in points


def test_a_refused_tie_is_coloured_when_its_sequences_agree_else_by_aes_rank(
    tmp_path: Path,
) -> None:
    """Sarah, Q81: "Agree + ae's rank for splits". No sequence is chosen for an agreeing tie."""
    from af.seq.matching import TIE_AGREES, TIE_RANKED
    from af.serology.joins import TiedSequence

    clade_set = load_synthetic(build_clone(tmp_path / "clone").parent)
    one, two, three = (TiedSequence(f"EPI_ISL_{n}", f"ACC{n}", c)
                       for n, c in ((1, "P.1"), (2, "P.1.1"), (3, "P.2")))  # fmt: skip

    def tie(*seqs: TiedSequence, ranked: TiedSequence | None) -> PreparationSequence:
        return PreparationSequence(None, None, None, "", conflict=False, tied=seqs, ranked=ranked)

    preps = {n: prep(n) for n in ("agree", "split", "split-unranked")}
    links = {
        key(preps["agree"]): tie(one, two, ranked=two),  # P.1 and P.1.1 both colour as P.1
        key(preps["split"]): tie(one, three, ranked=three),  # P.1 vs P: ae's pick decides
        key(preps["split-unranked"]): tie(one, three, ranked=None),
    }
    style, counts = dot_styles(links, lambda e, a: AlignedSequence("K" * 30), SCHEME, clade_set)
    assert style(preps["agree"]) == DotStyle("Clade P.1", "#0000aa", BASIS_CLADE)
    assert style(preps["split"]) == DotStyle("Clade P", "#aa0000", BASIS_CLADE)
    assert style(preps["split-unranked"]) == UNCOLOURED
    assert counts.ties == {TIE_AGREES: 1, TIE_RANKED: 1}
    assert counts.uncoloured == {"tie with no ranked sequence": 1}
    assert counts.coloured == {"Clade P.1": 1, "Clade P": 1}


def test_dots_coloured_through_a_doubtful_match_are_counted_per_doubt(tmp_path: Path) -> None:
    """Sarah, Q81 D: flagged + counted. An uncoloured dot counts no doubt: it was not used."""
    clade_set = load_synthetic(build_clone(tmp_path / "clone").parent)
    egg, both, lost = prep("egg"), prep("both"), prep("lost")
    links = {
        key(egg): PreparationSequence("EPI_ISL_1", "ACC1", "P.1", "", conflict=False,
                                      doubts=("match.egg-antigen-non-egg-sequence",)),
        key(both): PreparationSequence("EPI_ISL_2", "ACC2", "P.2", "", conflict=False,
                                       doubts=("match.epi-name-differs", "match.reassortant")),
        key(lost): PreparationSequence("EPI_ISL_3", "ACC3", "", "", conflict=False,
                                       doubts=("match.reassortant",)),  # no clade: uncoloured
    }  # fmt: skip
    style, counts = dot_styles(links, lambda e, a: AlignedSequence("K" * 30), SCHEME, clade_set)
    assert [style(p).label for p in (egg, both, lost)] == ["Clade P.1", "Clade P", ""]
    assert counts.doubtful == {
        "match.egg-antigen-non-egg-sequence": 1, "match.epi-name-differs": 1,
        "match.reassortant": 1,
    }  # fmt: skip


def test_rows_naming_two_records_colour_by_the_passage_matched_one_else_by_agreement(
    tmp_path: Path,
) -> None:
    """Sarah, Q81 (30 Sep): the passage-matched record colours; with none or several matching,
    the records colour only if they agree. Counted in ColourCounts.rows."""
    from af.serology.joins import (
        ROWS_NONE_MATCH,
        ROWS_PASSAGE_MATCHED,
        ROWS_SAME_SEQUENCE,
        ROWS_SEVERAL_MATCH,
        TiedSequence,
    )

    clade_set = load_synthetic(build_clone(tmp_path / "clone").parent)
    p1, p11, p2 = (TiedSequence(f"EPI_ISL_{n}", f"ACC{n}", c)
                   for n, c in ((1, "P.1"), (2, "P.1.1"), (3, "P.2")))  # fmt: skip

    def rows(
        chosen: TiedSequence | None, resolution: str, *alts: TiedSequence
    ) -> PreparationSequence:
        return PreparationSequence(
            chosen.epi_isl if chosen else None, chosen.accession if chosen else None,
            chosen.clade if chosen else None, "", conflict=True, alternatives=alts,
            resolution=resolution,
        )  # fmt: skip

    preps = {n: prep(n) for n in ("matched", "agree", "disagree", "same")}
    copy = TiedSequence("EPI_ISL_4", "ACC4", "P.1.1")  # p11's sequence, deposited again
    links = {
        key(preps["matched"]): rows(p2, ROWS_PASSAGE_MATCHED, p1, p2),  # P, not P.1
        key(preps["agree"]): rows(None, ROWS_SEVERAL_MATCH, p1, p11),  # both colour as P.1
        key(preps["disagree"]): rows(None, ROWS_NONE_MATCH, p1, p2),
        # one sequence's records: no conflict, coloured by the one carrying it, counted
        key(preps["same"]): replace(rows(p11, ROWS_SAME_SEQUENCE, p11, copy), conflict=False),
    }
    style, counts = dot_styles(links, lambda e, a: AlignedSequence("K" * 30), SCHEME, clade_set)
    assert style(preps["matched"]) == DotStyle("Clade P", "#aa0000", BASIS_CLADE)
    assert style(preps["agree"]) == DotStyle("Clade P.1", "#0000aa", BASIS_CLADE)
    assert style(preps["disagree"]) == UNCOLOURED
    assert style(preps["same"]) == DotStyle("Clade P.1", "#0000aa", BASIS_CLADE)
    assert counts.rows == {ROWS_PASSAGE_MATCHED: 1, ROWS_SEVERAL_MATCH: 1, ROWS_SAME_SEQUENCE: 1}
    assert counts.uncoloured == {"rows name different sequences": 1}


def test_a_group_needing_no_clade_colours_a_virus_with_none(tmp_path: Path) -> None:
    """A sequence the nomenclature names no clade for is tested against groups with no anchor
    (Sarah, 2 Oct 2026). Row order still decides (Q80): a group row placed first is the lowest
    precedence, so a virus WITH a clade keeps its clade's colour."""
    from af.clades.groups import Group, GroupSet, Substitution

    clade_set = load_synthetic(build_clone(tmp_path / "clone").parent)
    groups = GroupSet(
        SUBTYPE,
        (
            Group(SUBTYPE, "5K", None, (Substitution(5, "K"),)),
            Group(SUBTYPE, "P 5K", "P", (Substitution(5, "K"),)),
        ),
    )
    scheme = ColourScheme(
        SUBTYPE,
        "test",
        (
            ColourEntry(1, "5K", "5K, no clade", "#00aa00", True),  # first: lowest precedence
            ColourEntry(2, "P", "Clade P", "#aa0000", False),
            ColourEntry(3, "P 5K", "P with 5K", "#aa00aa", True),
        ),
    )
    preps = {n: prep(n) for n in ("carries", "lacks", "clade")}
    links = {
        key(preps["carries"]): PreparationSequence("EPI_ISL_1", "C1", "", "exact", False),
        key(preps["lacks"]): PreparationSequence("EPI_ISL_2", "C2", "", "exact", False),
        key(preps["clade"]): PreparationSequence("EPI_ISL_3", "C3", "P.2", "exact", False),
    }
    sequences = {"C1": "K" * 30, "C2": "A" * 30, "C3": "K" * 30}
    style, counts = dot_styles(
        links, lambda epi, acc: AlignedSequence(sequences[acc]), scheme, clade_set, groups
    )
    assert style(preps["carries"]) == DotStyle("5K, no clade", "#00aa00", BASIS_GROUP_NO_CLADE)
    # the anchored "P 5K" needs a clade, so it never colours a virus with none
    assert style(preps["lacks"]) == UNCOLOURED  # no group matches: the old reason, unchanged
    assert style(preps["clade"]) == DotStyle("P with 5K", "#aa00aa", BASIS_CLADE)
    assert counts.uncoloured == {"nomenclature names no clade": 1}
    assert counts.basis == {BASIS_GROUP_NO_CLADE: 1, BASIS_CLADE: 1}


def test_tree_clade_evidence_decides_which_clade_paints(tmp_path: Path) -> None:
    """Sarah, 8 Oct 2026, for tree-derived clades (04-clades' clade_evidence, read, never
    recomputed): unobserved, not painted (drawn as unsequenced); contradicted, painted by the
    deepest supported clade; no scheme row for it, not painted, the supported clade counted so the
    scheme gap is reported. No supported clade: painted by the tree's own clade by placement,
    flagged (Q183 b), or not painted when the scheme has no row for that either."""
    from af.geo.colours import (
        BASIS_PLACEMENT,
        BASIS_SUPPORTED_CLADE,
        STATE_NO_SCHEME_ROW,
        STATE_NO_SUPPORTED,
        STATE_UNOBSERVED,
    )

    clade_set = load_synthetic(build_clone(tmp_path / "clone").parent)
    only_p1 = ColourScheme(
        SUBTYPE, "only-p1",
        (ColourEntry(order=1, key="P.1", legend="Clade P.1", colour="#0000aa", is_group=False),),
    )  # fmt: skip

    def tree(clade: str, evidence: str, supported: str | None = None) -> PreparationSequence:
        return PreparationSequence(
            "EPI_ISL_1", "ACC1", clade, "exact", conflict=False,
            clade_evidence=evidence, supported_clade=supported,
        )  # fmt: skip

    names = ("supported", "unobserved", "to-p1", "to-p2", "none-supported", "none-no-row",
             "fallback")  # fmt: skip
    preps = {n: prep(n) for n in names}
    links = {
        key(preps["supported"]): tree("P.1.1", "supported"),
        key(preps["unobserved"]): tree("P.1.1", "unobserved"),
        key(preps["to-p1"]): tree("P.1.1", "contradicted", "P.1"),  # paints as P.1
        key(preps["to-p2"]): tree("P.1.1", "contradicted", "P.2"),  # P.2: no row in only-p1
        key(preps["none-supported"]): tree("P.1.1", "contradicted", None),  # placed: P.1 row
        key(preps["none-no-row"]): tree("P.2", "contradicted", None),  # placed, but no P.2 row
        key(preps["fallback"]): linked("P.1.1"),  # a Nextclade row: no evidence, as before
    }
    style, counts = dot_styles(links, lambda e, a: AlignedSequence("K" * 30), only_p1, clade_set)
    assert style(preps["supported"]) == DotStyle("Clade P.1", "#0000aa", BASIS_CLADE)
    assert style(preps["fallback"]) == DotStyle("Clade P.1", "#0000aa", BASIS_CLADE)
    assert style(preps["to-p1"]) == DotStyle("Clade P.1", "#0000aa", BASIS_SUPPORTED_CLADE)
    assert style(preps["unobserved"]).state == STATE_UNOBSERVED
    assert style(preps["unobserved"]).colour is None
    gap = style(preps["to-p2"])
    assert (gap.colour, gap.state, gap.clade, gap.tree_clade) == (
        None, STATE_NO_SCHEME_ROW, "P.2", "P.1.1"
    )  # fmt: skip
    placed = style(preps["none-supported"])
    assert placed == DotStyle("Clade P.1", "#0000aa", BASIS_PLACEMENT, tree_clade="P.1.1")
    assert placed != style(preps["supported"])  # same look, but flagged: not the same route
    none = style(preps["none-no-row"])
    assert (none.colour, none.state, none.tree_clade) == (None, STATE_NO_SUPPORTED, "P.2")
    assert counts.uncoloured == {STATE_UNOBSERVED: 1, STATE_NO_SCHEME_ROW: 1, STATE_NO_SUPPORTED: 1}
    assert counts.unpainted_clades == {"P.2": 1}
    assert counts.placement_clades == {"P.1.1": 1}
    assert counts.evidence == {"supported": 1, "unobserved": 1, "contradicted": 4}
    assert counts.basis == {BASIS_CLADE: 2, BASIS_SUPPORTED_CLADE: 1, BASIS_PLACEMENT: 1}


def test_paint_clade_placement_paints_the_tree_clade_and_only_counts_the_evidence(
    tmp_path: Path,
) -> None:
    """Q455, opt-in per round: with paint_clade = "placement" a tree-labelled record is painted
    by its tree clade whatever its evidence, as the tree pages draw it; the evidence is still
    counted, and each record it would have repainted is counted by state. A tree clade the scheme
    has no row for stays a scheme gap; a Nextclade row is unchanged; the default is unchanged."""
    import pytest

    from af.geo.colours import BASIS_PLACEMENT_BY_CONFIG, STATE_NO_SCHEME_ROW_OWN_CLADE

    clade_set = load_synthetic(build_clone(tmp_path / "clone").parent)
    only_p1 = ColourScheme(
        SUBTYPE, "only-p1",
        (ColourEntry(order=1, key="P.1", legend="Clade P.1", colour="#0000aa", is_group=False),),
    )  # fmt: skip

    def tree(clade: str, evidence: str, supported: str | None = None) -> PreparationSequence:
        return PreparationSequence(
            "EPI_ISL_1", "ACC1", clade, "exact", conflict=False,
            clade_evidence=evidence, supported_clade=supported,
        )  # fmt: skip

    names = ("supported", "unobserved", "demoted", "none-supported", "no-row", "fallback")
    preps = {n: prep(n) for n in names}
    links = {
        key(preps["supported"]): tree("P.1.1", "supported"),
        key(preps["unobserved"]): tree("P.1.1", "unobserved"),
        key(preps["demoted"]): tree("P.1.1", "contradicted", "P.1"),
        key(preps["none-supported"]): tree("P.1.1", "contradicted", None),
        key(preps["no-row"]): tree("P.2", "contradicted", None),
        key(preps["fallback"]): linked("P.1.1"),
    }
    aligned = lambda e, a: AlignedSequence("K" * 30)  # noqa: E731
    style, counts = dot_styles(links, aligned, only_p1, clade_set, paint_clade="placement")
    painted = DotStyle("Clade P.1", "#0000aa", BASIS_PLACEMENT_BY_CONFIG)
    for name in ("unobserved", "demoted", "none-supported"):
        assert style(preps[name]) == painted, name
    assert style(preps["supported"]) == DotStyle("Clade P.1", "#0000aa", BASIS_CLADE)
    assert style(preps["fallback"]) == DotStyle("Clade P.1", "#0000aa", BASIS_CLADE)
    gap = style(preps["no-row"])
    assert (gap.colour, gap.state, gap.clade) == (None, STATE_NO_SCHEME_ROW_OWN_CLADE, "P.2")
    assert counts.evidence == {"supported": 1, "unobserved": 1, "contradicted": 3}
    assert counts.evidence_overridden == {"unobserved": 1, "contradicted": 2}
    assert counts.basis == {BASIS_CLADE: 2, BASIS_PLACEMENT_BY_CONFIG: 3}
    assert not counts.placement_clades  # not the Q183 b flag: nothing is warned about
    with pytest.raises(ValueError, match="paint_clade"):
        dot_styles(links, aligned, only_p1, clade_set, paint_clade="tree")


def test_tied_candidates_painted_by_placement_agree(tmp_path: Path) -> None:
    """Q183 b in a tie: candidates whose tree clade is contradicted with nothing supported are
    each painted by placement; when they agree, so does the tie, and the dot stays flagged."""
    from af.geo.colours import BASIS_PLACEMENT
    from af.serology.joins import TiedSequence

    clade_set = load_synthetic(build_clone(tmp_path / "clone").parent)
    a = TiedSequence("EPI_ISL_1", "ACC1", "P.1", clade_evidence="contradicted")
    b = TiedSequence("EPI_ISL_2", "ACC2", "P.1", clade_evidence="contradicted")
    tied = prep("tied")
    links = {
        key(tied): PreparationSequence(None, None, None, "", conflict=False, tied=(a, b), ranked=a)
    }
    style, counts = dot_styles(links, lambda e, x: AlignedSequence("K" * 30), SCHEME, clade_set)
    assert style(tied) == DotStyle("Clade P.1", "#0000aa", BASIS_PLACEMENT, tree_clade="P.1")
    assert counts.placement_clades == {"P.1": 1}


def test_an_observed_candidate_wins_over_an_unobserved_one(tmp_path: Path) -> None:
    """Sarah, Q135 (11 Oct 2026): "observed record wins". In a tie or several rows, an
    unobserved candidate abstains when another is observed, so the dot paints from the observed
    one whichever ae ranked. Observed candidates that disagree still split as before; with all
    candidates unobserved the dot stays unobserved."""
    from af.geo.colours import STATE_UNOBSERVED, TIE_RANKED_UNOBSERVED
    from af.serology.joins import ROWS_SEVERAL_MATCH, TiedSequence

    clade_set = load_synthetic(build_clone(tmp_path / "clone").parent)
    seen = TiedSequence("EPI_ISL_1", "ACC1", "P.1", clade_evidence="supported")
    unseen = TiedSequence("EPI_ISL_2", "ACC2", "P.1", clade_evidence="unobserved")
    unseen2 = TiedSequence("EPI_ISL_3", "ACC3", "P.1", clade_evidence="unobserved")
    other = TiedSequence("EPI_ISL_4", "ACC4", "P.2", clade_evidence="supported")
    names = ("ranked-seen", "ranked-unseen", "all-unseen", "observed-disagree",
             "observed-disagree-ranked", "rows-one-observed", "rows-observed-disagree")  # fmt: skip
    preps = {n: prep(n) for n in names}

    def tie(*tied: TiedSequence, ranked: TiedSequence) -> PreparationSequence:
        return PreparationSequence(None, None, None, "", conflict=False, tied=tied, ranked=ranked)

    def rows(*alts: TiedSequence) -> PreparationSequence:
        return PreparationSequence(
            None, None, None, "", conflict=True, alternatives=alts, resolution=ROWS_SEVERAL_MATCH
        )

    links = {
        key(preps["ranked-seen"]): tie(seen, unseen, ranked=seen),
        key(preps["ranked-unseen"]): tie(seen, unseen, ranked=unseen),
        key(preps["all-unseen"]): tie(unseen, unseen2, ranked=unseen),
        key(preps["observed-disagree"]): tie(seen, other, unseen, ranked=unseen),
        key(preps["observed-disagree-ranked"]): tie(seen, other, unseen, ranked=other),
        key(preps["rows-one-observed"]): rows(seen, unseen),
        key(preps["rows-observed-disagree"]): rows(seen, other, unseen),
    }
    style, counts = dot_styles(links, lambda e, a: AlignedSequence("K" * 30), SCHEME, clade_set)
    assert style(preps["ranked-seen"]).label == "Clade P.1"
    assert style(preps["ranked-unseen"]).label == "Clade P.1"
    assert style(preps["all-unseen"]).state == STATE_UNOBSERVED
    assert style(preps["observed-disagree"]) == UNCOLOURED
    assert style(preps["observed-disagree-ranked"]).label == "Clade P"
    assert style(preps["rows-one-observed"]).label == "Clade P.1"
    assert style(preps["rows-observed-disagree"]) == UNCOLOURED
    assert counts.uncoloured == {
        STATE_UNOBSERVED: 1,
        TIE_RANKED_UNOBSERVED: 1,
        "rows name different sequences": 1,
    }


def test_tied_and_row_named_preparations_count_their_candidates_evidence(tmp_path: Path) -> None:
    """A tie or several rows leave the preparation's own clade_evidence empty, so its candidates'
    evidence is counted: one value when they agree, EVIDENCE_MIXED when they differ."""
    from af.geo.colours import EVIDENCE_MIXED, STATE_UNOBSERVED
    from af.serology.joins import ROWS_PASSAGE_MATCHED, ROWS_SEVERAL_MATCH, TiedSequence

    clade_set = load_synthetic(build_clone(tmp_path / "clone").parent)
    seen = TiedSequence("EPI_ISL_1", "ACC1", "P.1", clade_evidence="supported")
    unseen = TiedSequence("EPI_ISL_2", "ACC2", "P.1", clade_evidence="unobserved")
    unseen2 = TiedSequence("EPI_ISL_3", "ACC3", "P.1", clade_evidence="unobserved")
    preps = {n: prep(n) for n in ("tie-unseen", "tie-mixed", "rows-mixed", "rows-matched")}
    links = {
        key(preps["tie-unseen"]): PreparationSequence(
            None, None, None, "", conflict=False, tied=(unseen, unseen2), ranked=unseen
        ),
        key(preps["tie-mixed"]): PreparationSequence(
            None, None, None, "", conflict=False, tied=(seen, unseen), ranked=seen
        ),
        key(preps["rows-mixed"]): PreparationSequence(
            None, None, None, "", conflict=True, alternatives=(seen, unseen),
            resolution=ROWS_SEVERAL_MATCH,
        ),
        key(preps["rows-matched"]): PreparationSequence(
            "EPI_ISL_2", "ACC2", "P.1", "", conflict=True, alternatives=(seen, unseen),
            resolution=ROWS_PASSAGE_MATCHED, clade_evidence="unobserved",
        ),
    }  # fmt: skip
    style, counts = dot_styles(links, lambda e, a: AlignedSequence("K" * 30), SCHEME, clade_set)
    assert style(preps["tie-unseen"]).state == STATE_UNOBSERVED
    assert style(preps["tie-mixed"]).label == "Clade P.1"
    assert style(preps["rows-mixed"]).label == "Clade P.1"  # observed record wins (Q135)
    assert style(preps["rows-matched"]).state == STATE_UNOBSERVED
    assert counts.evidence == {"unobserved": 2, EVIDENCE_MIXED: 2}


def test_the_unpainted_warning_is_one_sentence_composed_once() -> None:
    from af.geo.colours import unpainted_warning

    assert unpainted_warning(43, "A", {"C.1": 3, "C.1.9": 40}, "clades", reference=11) == (
        "WARNING: 43 antigens, 11 of them reference antigens, are not painted: their sequences "
        "support clade A (tree labels: C.1.9 40, C.1 3; own loci contradicted), and colour "
        "scheme clades has no row for A."
    )
    assert unpainted_warning(2, None, {"C.1.9": 2}, "clades", reference=0) == (
        "WARNING: 2 antigens, 0 of them reference antigens, are not painted: no clade on their "
        "lineage is supported by their own sequence (tree labels: C.1.9 2; own loci "
        "contradicted), and colour scheme clades has no row for their tree labels."
    )
    geo = unpainted_warning(1, "A", {"B": 1}, "clades", unit=("virus", "viruses"))
    assert geo.startswith("WARNING: 1 virus is not painted: their sequences support clade A")


def test_the_placement_warning_is_its_sibling_sentence() -> None:
    """Q183 b: painted by placement, flagged, in one sentence composed once (11 copies it)."""
    from af.geo.colours import placement_warning

    assert placement_warning(13, {"P": 12, "P.1": 1}, reference=2) == (
        "WARNING: 13 antigens, 2 of them reference antigens, are painted by tree placement "
        "only: no clade on their lineage is supported by their own sequence (painted as tree "
        "labels: P 12, P.1 1; own loci contradicted)."
    )
    geo = placement_warning(1, {"P": 1}, unit=("virus", "viruses"))
    assert geo.startswith("WARNING: 1 virus is painted by tree placement only: ")


def test_a_scheme_gap_on_the_ordinary_path_is_keyed_and_counted_not_warned(
    tmp_path: Path,
) -> None:
    """Q395 (Sarah, 1 Dec 2026: "please look into why"). A clade the scheme has no row for was
    reported two ways: found on the contradicted path it was keyed apart and named, found on the
    ordinary path it left a bare uncoloured dot, keyed "clade not defined" and counted under no
    clade. Both now carry a state and name their clade, and the reason string is unchanged so
    earlier uncoloured counts stay comparable. Only the contradicted one is warned about:
    unpainted_warning's sentence speaks of a supported clade and contradicted loci, which the
    other has not (Sarah's Q402 decides whether and how to warn about it).
    """
    from af.geo.colours import STATE_NO_SCHEME_ROW
    from af.geo.records import CLADE_NOT_IN_SCHEME, UNPAINTED_STATES, uncoloured_class

    clade_set = load_synthetic(build_clone(tmp_path / "clone").parent)
    only_p1 = ColourScheme(
        SUBTYPE, "only-p1",
        (ColourEntry(order=1, key="P.1", legend="Clade P.1", colour="#0000aa", is_group=False),),
    )  # fmt: skip
    own, contradicted = prep("own-clade"), prep("contradicted")
    tree = PreparationSequence(
        "EPI_ISL_2", "ACC2", "P.1.1", "exact", conflict=False,
        clade_evidence="contradicted", supported_clade="P.2",
    )  # fmt: skip
    links = {
        key(own): linked("P.2"),  # its own clade, no row in only-p1
        key(contradicted): tree,  # contradicted, and the supported clade has no row either
    }
    style, counts = dot_styles(links, lambda e, a: AlignedSequence("K" * 30), only_p1, clade_set)
    gap, supported = style(own), style(contradicted)
    # what the dot says of itself, in observable terms: the state constants are imported below,
    # after these, so this fails on the old behaviour rather than on a missing name
    assert gap.colour is None
    assert gap.clade == "P.2"  # it names the clade the scheme lacks
    assert gap.state and gap.state != supported.state  # a state of its own, not the other's
    assert uncoloured_class([gap]) == CLADE_NOT_IN_SCHEME  # not CLADE_NOT_DEFINED
    assert counts.unpainted_clades == {"P.2": 2}  # both paths name the clade they lack
    assert gap.state not in UNPAINTED_STATES  # ... and only the other one is warned about
    assert supported.state in UNPAINTED_STATES
    assert counts.uncoloured == {"not in the colour scheme": 1, STATE_NO_SCHEME_ROW: 1}
    assert (supported.colour, supported.state, supported.clade) == (
        None, STATE_NO_SCHEME_ROW, "P.2"
    )  # fmt: skip

    from af.geo.colours import SCHEME_GAP_STATES, STATE_NO_SCHEME_ROW_OWN_CLADE

    assert gap.state == STATE_NO_SCHEME_ROW_OWN_CLADE
    assert {gap.state, supported.state} == set(SCHEME_GAP_STATES)
