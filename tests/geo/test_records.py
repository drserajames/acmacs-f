import datetime

import pytest

from af.geo.colours import UNCOLOURED
from af.geo.records import Month, geo_counts, months, partial_title, to_i7
from af.report.compare import geo as compare_geo
from af.serology.query import Preparation


def prep(
    name: str, passage: str, collected: datetime.date | None, lab: str = "LABX"
) -> Preparation:
    return Preparation(
        subtype="A(H3N2)",
        lineage="",
        name=name,
        reassortant="",
        annotations=(),
        passage=passage,
        collection_date=collected,
        first_lab=lab,
        first_table_date=datetime.date(2021, 6, 1),
    )


def place(name: str) -> str | None:
    """Invented names are 'Place-N'; 'Nowhere-N' has no location."""
    return None if name.startswith("Nowhere") else name.split("-")[0]


def test_months_cross_a_year_and_refuse_backwards() -> None:
    assert [str(m) for m in months(Month(2020, 11), Month(2021, 2))] == [
        "2020-11",
        "2020-12",
        "2021-01",
        "2021-02",
    ]
    with pytest.raises(ValueError):
        months(Month(2021, 2), Month(2020, 11))


def test_one_dot_per_preparation_and_nothing_dropped_silently() -> None:
    d = datetime.date
    preps = [
        prep("Alpha-1", "E3", d(2021, 1, 9)),
        prep("Alpha-1", "MDCK1", d(2021, 1, 9)),  # same virus, second preparation: second dot
        prep("Beta-2", "MDCK1", d(2021, 2, 1)),
        prep("Beta-3", "MDCK1", d(2020, 12, 31)),  # before the window
        prep("Nowhere-4", "MDCK1", d(2021, 1, 2)),  # no location
        prep("Alpha-5", "MDCK1", None),  # no date
    ]
    result = geo_counts(preps, Month(2021, 1), Month(2021, 3), place)
    assert result.dots == {
        ("A(H3N2)", Month(2021, 1), "Alpha", UNCOLOURED): 2,
        ("A(H3N2)", Month(2021, 2), "Beta", UNCOLOURED): 1,
    }
    assert [str(m) for m in result.months] == ["2021-01", "2021-02", "2021-03"]
    assert result.undated == {"A(H3N2)": 1}
    assert result.no_location == {("A(H3N2)", "Nowhere-4"): 1}


def test_i7_lists_every_month_and_compares_equal_to_itself() -> None:
    d = datetime.date
    preps = [prep("Alpha-1", "E3", d(2021, 1, 9)), prep("Alpha-2", "E3", d(2021, 1, 10))]
    doc = to_i7(geo_counts(preps, Month(2021, 1), Month(2021, 2), place), "A(H3N2)")
    assert [p["period"] for p in doc["periods"]] == ["2021-01", "2021-02"]
    assert doc["periods"][0]["locations"] == [
        {"name": "Alpha", "points": [{"color": "transparent", "count": 2}]}
    ]
    assert doc["periods"][1]["locations"] == []
    result = compare_geo.compare(doc, doc)
    assert result["per_month"]["2021-01"]["location"]["abs_diff"] == 0


def test_one_dot_per_virus_merges_its_preparations_and_says_how() -> None:
    """Sarah, 7 Oct: one dot per virus (egg and cell merged), in the month of the earliest
    date any preparation reports; its colour is the one its coloured preparations agree on,
    else its cell preparations', else none. Every case is counted."""
    from af.geo.colours import DotStyle
    from af.geo.records import (
        AGREE,
        CELL_CHOSEN,
        COLOURED_OVER_UNCOLOURED,
        DISAGREE,
        SINGLE,
        DotRule,
    )  # fmt: skip

    d = datetime.date
    red, blue = DotStyle("Clade R", "#aa0000"), DotStyle("Clade B", "#0000aa")
    preps = [
        prep("Alpha-1", "E3", d(2021, 2, 9)),  # egg and cell, same clade: one red dot
        prep("Alpha-1", "MDCK1", d(2021, 1, 20)),  # ... dated by the earlier, January
        prep("Beta-2", "E3", d(2021, 2, 1)),  # egg red, cell blue: the cell's colour
        prep("Beta-2", "MDCK1", d(2021, 2, 1)),
        prep("Gamma-3", "MDCK1", d(2021, 2, 1)),  # two cell preparations disagree: none
        prep("Gamma-3", "SIAT1", d(2021, 2, 1)),
        prep("Delta-4", "MDCK1", d(2021, 3, 1)),  # coloured + uncoloured: the colour
        prep("Delta-4", "SIAT1", d(2021, 3, 1)),
        prep("Eps-5", "SIAT1", d(2021, 3, 1)),  # a single preparation
    ]
    colour = {
        ("Alpha-1", "E3"): red, ("Alpha-1", "MDCK1"): red,
        ("Beta-2", "E3"): red, ("Beta-2", "MDCK1"): blue,
        ("Gamma-3", "MDCK1"): red, ("Gamma-3", "SIAT1"): blue,
        ("Delta-4", "MDCK1"): blue, ("Delta-4", "SIAT1"): UNCOLOURED,
        ("Eps-5", "SIAT1"): red,
    }  # fmt: skip

    def style_of(p: Preparation) -> DotStyle:
        return colour[p.name, p.passage]

    def class_of(p: Preparation) -> str:
        return "egg" if p.passage.startswith("E") else "cell"

    result = geo_counts(
        preps, Month(2021, 1), Month(2021, 3), place, DotRule.VIRUS, style_of, class_of
    )
    assert result.dots == {
        ("A(H3N2)", Month(2021, 1), "Alpha", red): 1,
        ("A(H3N2)", Month(2021, 2), "Beta", blue): 1,
        # sequenced preparations that disagree: drawn as a clade not defined (Q215)
        ("A(H3N2)", Month(2021, 2), "Gamma", DotStyle("", None, state="clade_not_defined")): 1,
        ("A(H3N2)", Month(2021, 3), "Delta", blue): 1,
        ("A(H3N2)", Month(2021, 3), "Eps", red): 1,
    }
    assert result.merges == {
        "A(H3N2)": {AGREE: 1, CELL_CHOSEN: 1, DISAGREE: 1, COLOURED_OVER_UNCOLOURED: 1, SINGLE: 1}
    }
    assert result.merged_preparations == {"A(H3N2)": 9}
    with pytest.raises(ValueError, match="class_of"):
        geo_counts(preps, Month(2021, 1), Month(2021, 3), place, DotRule.VIRUS, style_of)


def test_unpainted_viruses_are_counted_per_month_and_clade_not_drawn_apart() -> None:
    """Sarah, 8 Oct: dots left unpainted by clade evidence are warned about, never silent.
    Counted per virus dot: a virus is unpainted when none of its preparations is coloured and
    at least one was left so by clade evidence; its other preparations are not counted as such.
    On the map an unpainted dot looks like any uncoloured one, so they are one point group."""
    from af.geo.colours import NOT_SEQUENCED, STATE_NO_SCHEME_ROW, STATE_NO_SUPPORTED, DotStyle
    from af.geo.records import DotRule

    d = datetime.date
    red = DotStyle("Clade R", "#aa0000")
    gap = DotStyle("", None, state=STATE_NO_SCHEME_ROW, clade="Q.1", tree_clade="Q.1.2")
    none = DotStyle("", None, state=STATE_NO_SUPPORTED, tree_clade="Q.3")
    preps = [
        prep("Alpha-1", "E3", d(2021, 1, 9)),  # both preparations unpainted for Q.1: 1 dot
        prep("Alpha-1", "MDCK1", d(2021, 1, 9)),
        prep("Alpha-2", "MDCK1", d(2021, 1, 9)),  # unpainted Q.1 + no sequence: 1 dot, 1 prep
        prep("Alpha-2", "E3", d(2021, 1, 9)),
        prep("Alpha-3", "MDCK1", d(2021, 1, 9)),  # no sequence at all: not unpainted
        prep("Beta-4", "E3", d(2021, 1, 9)),  # unpainted, but its cell preparation is red
        prep("Beta-4", "MDCK1", d(2021, 1, 9)),
        prep("Beta-5", "MDCK1", d(2021, 2, 9)),  # no supported clade, in February
        prep("Nowhere-6", "MDCK1", d(2021, 2, 9)),  # not drawn: not counted
        prep("Gamma-7", "MDCK1", d(2021, 1, 9)),  # sequenced, no clade and no reason: "other"
    ]
    colour = {
        ("Alpha-1", "E3"): gap, ("Alpha-1", "MDCK1"): gap,
        ("Alpha-2", "MDCK1"): gap, ("Alpha-2", "E3"): NOT_SEQUENCED,
        ("Alpha-3", "MDCK1"): NOT_SEQUENCED,
        ("Beta-4", "E3"): gap, ("Beta-4", "MDCK1"): red,
        ("Beta-5", "MDCK1"): none, ("Nowhere-6", "MDCK1"): gap,
        ("Gamma-7", "MDCK1"): UNCOLOURED,
    }  # fmt: skip
    result = geo_counts(
        preps, Month(2021, 1), Month(2021, 2), place, DotRule.VIRUS,
        lambda p: colour[p.name, p.passage], lambda p: "egg" if p.passage[0] == "E" else "cell",
    )  # fmt: skip
    doc = to_i7(result, "A(H3N2)")
    january, february = doc["periods"]
    # why the clade-not-defined dots are so (Q215), per month: Beta-5's has no supported clade
    assert (january["clade_not_defined"], february["clade_not_defined"]) == (
        {"other": 1}, {"no_supported_clade": 1}
    )  # fmt: skip
    assert january["unpainted"] == [
        {"clade": "Q.1", "tree_clades": {"Q.1.2": 2}, "points": 2, "preparations": 3}
    ]
    assert february["unpainted"] == [
        {"clade": None, "tree_clades": {"Q.3": 1}, "points": 1, "preparations": 1}
    ]
    alpha = next(loc for loc in january["locations"] if loc["name"] == "Alpha")
    # drawn by class (Q215), not by evidence state: Alpha-1 and -2 are a clade the scheme lacks
    assert alpha["points"] == [
        {"color": "transparent", "count": 2, "uncoloured": "clade_not_in_scheme"},
        {"color": "transparent", "count": 1, "uncoloured": "not_sequenced"},
    ]


def test_viruses_painted_by_placement_are_counted_per_month() -> None:
    """Q183 b: a dot painted by tree placement alone is drawn in its colour and counted for the
    flag; a virus whose other preparation is painted by evidence is not flagged."""
    from af.geo.colours import BASIS_PLACEMENT, DotStyle
    from af.geo.records import DotRule

    d = datetime.date
    placed = DotStyle("Clade R", "#aa0000", BASIS_PLACEMENT, tree_clade="R")
    red = DotStyle("Clade R", "#aa0000")
    preps = [
        prep("Alpha-1", "MDCK1", d(2021, 1, 9)),  # placed: flagged
        prep("Alpha-2", "E3", d(2021, 1, 9)),  # egg placed, cell by evidence: cell chosen
        prep("Alpha-2", "MDCK1", d(2021, 1, 9)),
    ]
    colour = {("Alpha-1", "MDCK1"): placed, ("Alpha-2", "E3"): placed,
              ("Alpha-2", "MDCK1"): red}  # fmt: skip
    result = geo_counts(
        preps, Month(2021, 1), Month(2021, 1), place, DotRule.VIRUS,
        lambda p: colour[p.name, p.passage], lambda p: "egg" if p.passage[0] == "E" else "cell",
    )  # fmt: skip
    (january,) = to_i7(result, "A(H3N2)")["periods"]
    assert january["painted_by_placement"] == [
        {"tree_clades": {"R": 1}, "points": 1, "preparations": 1}
    ]
    assert january["unpainted"] == []
    alpha = next(loc for loc in january["locations"] if loc["name"] == "Alpha")
    assert alpha["points"] == [{"clade": "Clade R", "color": "#aa0000", "count": 2}]


def test_a_placement_painted_preparation_abstains_beside_evidence() -> None:
    """Q183 b: a virus whose preparations are painted alike, one by evidence and one by tree
    placement alone, takes the evidence's dot (unflagged); it does not become a disagreement.
    With only placement-painted preparations, the dot keeps the flag."""
    from af.geo.colours import BASIS_PLACEMENT, BASIS_SUPPORTED_CLADE, DotStyle
    from af.geo.records import AGREE, merged_style

    placed = DotStyle("Clade R", "#aa0000", BASIS_PLACEMENT, tree_clade="R")
    supported = DotStyle("Clade R", "#aa0000", BASIS_SUPPORTED_CLADE)
    assert merged_style([(placed, "egg"), (supported, "egg"), (placed, "cell")]) == (
        supported, AGREE
    )  # fmt: skip
    assert merged_style([(placed, "egg"), (placed, "cell")]) == (placed, AGREE)


def test_an_uncoloured_virus_is_not_sequenced_or_its_clade_not_defined() -> None:
    """Sarah, Q215: a virus none of whose preparations reached a sequence is "not sequenced";
    one that was sequenced but shows no clade is "clade not defined", whatever the reason; a
    supported clade with no scheme row is its own class (already warned about)."""
    from af.geo.colours import NOT_SEQUENCED, STATE_NO_SCHEME_ROW, STATE_UNOBSERVED, DotStyle
    from af.geo.records import (
        CLADE_NOT_DEFINED,
        CLADE_NOT_IN_SCHEME,
        uncoloured_class,
    )
    from af.geo.records import (
        NOT_SEQUENCED as NOT_SEQUENCED_CLASS,
    )

    unobserved = DotStyle("", None, state=STATE_UNOBSERVED)
    gap = DotStyle("", None, state=STATE_NO_SCHEME_ROW, clade="Q.1")
    assert uncoloured_class([NOT_SEQUENCED, NOT_SEQUENCED]) == NOT_SEQUENCED_CLASS
    assert uncoloured_class([NOT_SEQUENCED, unobserved]) == CLADE_NOT_DEFINED
    assert uncoloured_class([UNCOLOURED]) == CLADE_NOT_DEFINED  # sequenced, no clade row
    assert uncoloured_class([NOT_SEQUENCED, gap, unobserved]) == CLADE_NOT_IN_SCHEME


def test_why_a_clade_is_not_defined_has_a_stable_id() -> None:
    """11-reports guards its sentence by these ids: the first reason a virus's preparations
    give, preparations that disagree on a colour, or "other"."""
    from af.geo.colours import STATE_NO_ASSIGNMENT, STATE_UNOBSERVED, DotStyle
    from af.geo.records import undefined_state

    unobserved = DotStyle("", None, state=STATE_UNOBSERVED)
    unassigned = DotStyle("", None, state=STATE_NO_ASSIGNMENT)
    assert undefined_state([unassigned, unobserved]) == "not_observable"
    assert undefined_state([unassigned]) == "no_assignment"
    assert undefined_state([DotStyle("Clade R", "#aa0000"), unobserved]) == "preparations_disagree"
    assert undefined_state([UNCOLOURED]) == "other"


def test_a_month_cut_off_before_its_end_says_so_in_its_title() -> None:
    """Q243: a monthly report's data are fetched mid-month; its page says to which day."""
    oct26 = Month(2026, 10)
    assert partial_title(oct26, None) == "October 2026"
    assert partial_title(oct26, datetime.date(2026, 10, 21)) == "October 2026 (to 21 October)"
    assert partial_title(oct26, datetime.date(2026, 10, 31)) == "October 2026"  # its last day
    assert partial_title(oct26, datetime.date(2026, 11, 2)) == "October 2026"  # after it
    assert partial_title(Month(2026, 2), datetime.date(2026, 2, 28)) == "February 2026"


def test_a_gap_found_on_the_ordinary_path_is_keyed_apart_and_counted_apart() -> None:
    """Q395, Q408: on a geo page, a virus whose own clade the scheme has no row for is drawn and
    keyed as a clade the scheme lacks (not as a clade that is not defined, which is what it said
    before), and adds no "unpainted" record: that warning's sentence is for the contradicted path.
    It is counted on its own, with its location; whether the page warns is the figure's.
    """
    from af.geo.colours import (
        NOT_SEQUENCED,
        STATE_NO_SCHEME_ROW,
        STATE_NO_SCHEME_ROW_OWN_CLADE,
        DotStyle,
    )
    from af.geo.records import DotRule

    d = datetime.date
    own = DotStyle("", None, state=STATE_NO_SCHEME_ROW_OWN_CLADE, clade="Q.2")
    supported = DotStyle("", None, state=STATE_NO_SCHEME_ROW, clade="Q.1", tree_clade="Q.1.2")
    preps = [
        prep("Alpha-1", "MDCK1", d(2021, 1, 9)),  # own clade has no row: keyed, not warned
        prep("Beta-2", "MDCK1", d(2021, 1, 9)),  # the contradicted path's gap: warned, as before
        prep("Gamma-3", "MDCK1", d(2021, 1, 9)),  # no sequence: a different key line
    ]
    colour = {"Alpha-1": own, "Beta-2": supported, "Gamma-3": NOT_SEQUENCED}
    result = geo_counts(
        preps, Month(2021, 1), Month(2021, 1), place, DotRule.VIRUS,
        lambda p: colour[p.name], lambda p: "cell",
    )  # fmt: skip
    (january,) = to_i7(result, "A(H3N2)")["periods"]
    classes = {
        loc["name"]: [p.get("uncoloured") for p in loc["points"]] for loc in january["locations"]
    }
    assert classes == {
        "Alpha": ["clade_not_in_scheme"],
        "Beta": ["clade_not_in_scheme"],
        "Gamma": ["not_sequenced"],
    }
    assert january["clade_not_defined"] == {}  # neither dot is one, so no reason to give
    # the contradicted path's gap is its own record, and the ordinary one's is counted apart
    assert january["unpainted"] == [
        {"clade": "Q.1", "tree_clades": {"Q.1.2": 1}, "points": 1, "preparations": 1}
    ]
    assert january["scheme_gaps"] == [{"clade": "Q.2", "location": "Alpha", "points": 1}]


def test_a_virus_is_counted_once_as_a_scheme_gap_and_not_when_it_is_painted() -> None:
    """Q408: the dot's unit is the virus, so its preparations are not added up; a painted
    preparation makes it no gap, and a contradicted one makes it an "unpainted" dot instead."""
    from af.geo.colours import STATE_NO_SCHEME_ROW, STATE_NO_SCHEME_ROW_OWN_CLADE, DotStyle
    from af.geo.records import DotRule

    d = datetime.date
    own = DotStyle("", None, state=STATE_NO_SCHEME_ROW_OWN_CLADE, clade="Q.2")
    supported = DotStyle("", None, state=STATE_NO_SCHEME_ROW, clade="Q.1", tree_clade="Q.1.2")
    painted = DotStyle("Clade R", "#aa0000", "clade")
    styles = {
        ("Alpha-1", "E3"): own, ("Alpha-1", "MDCK1"): own,  # one virus, one dot
        ("Alpha-2", "E3"): own, ("Alpha-2", "MDCK1"): painted,  # painted: no gap
        ("Alpha-3", "E3"): own, ("Alpha-3", "MDCK1"): supported,  # the other path's dot
        ("Nowhere-4", "E3"): own,  # not drawn: no location
    }  # fmt: skip
    preps = [prep(n, p, d(2021, 1, 9)) for n, p in styles]
    result = geo_counts(
        preps, Month(2021, 1), Month(2021, 2), place, DotRule.VIRUS,
        lambda p: styles[p.name, p.passage], lambda p: "cell",
    )  # fmt: skip
    january, february = to_i7(result, "A(H3N2)")["periods"]
    assert january["scheme_gaps"] == [{"clade": "Q.2", "location": "Alpha", "points": 1}]
    assert february["scheme_gaps"] == []


def test_a_catch_all_dot_is_marked_in_its_point() -> None:
    """Q609: the I7 point of a dot the signature table's catch-all painted says so."""
    from collections import Counter

    from af.geo.colours import BASIS_CATCH_ALL, BASIS_SIGNATURE, DotStyle
    from af.geo.records import _points

    points = _points(
        Counter(
            {
                DotStyle("", "#ffff80", BASIS_CATCH_ALL): 2,
                DotStyle("one", "#111111", BASIS_SIGNATURE): 1,
            }
        )
    )
    assert points == [
        {"color": "#ffff80", "count": 2, "catch_all": True},
        {"color": "#111111", "count": 1, "clade": "one"},
    ]
