"""Maps under tree-clade evidence (Sarah, 8 Oct 2026): unobserved antigens count as unsequenced,
and antigens the scheme cannot paint are reported by one warning per clade."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from af.chart.model import Antigen, Chart, Titres
from af.clades.colours import ColourEntry
from af.clades.colours import ColourScheme as CladeColourScheme
from af.geo.colours import STATE_NO_SCHEME_ROW, STATE_NO_SUPPORTED, STATE_UNOBSERVED, DotStyle
from af.map.build import placement_clades, unpainted_clades
from af.map.style import PointIn
from tests.map.test_colouring import caller_setup


def test_an_unobserved_antigen_counts_as_unsequenced(tmp_path: Path) -> None:
    colours, chart, clade_subtype = caller_setup(tmp_path)
    key = next(iter(colours._sequences))
    colours._sequences[key] = dataclasses.replace(
        colours._sequences[key], clade_evidence="unobserved"
    )
    own = CladeColourScheme(
        clade_subtype, "caller", (ColourEntry(1, "P", "Clade P", "#aa0000", False),)
    )
    got = colours.for_chart(chart, own)
    assert got.sequenced[0] is False  # its clade is not known: not a scheme gap
    assert got.styles[0].state == STATE_UNOBSERVED
    assert got.provenance["clade_evidence"] == {"unobserved": 1}
    assert got.provenance["uncoloured"][STATE_UNOBSERVED] == 1


def test_unpainted_antigens_are_reported_once_per_clade_over_drawn_points() -> None:
    names = ["/".join(("A", "PLACE", str(n), "2021")) for n in range(6)]
    chart = Chart({"V": "A(H1N1)"}, [Antigen(n) for n in names], [], Titres([[]] * 6))
    gap = DotStyle("", None, state=STATE_NO_SCHEME_ROW, clade="A", tree_clade="C.1.9")
    none = DotStyle("", None, state=STATE_NO_SUPPORTED, tree_clade="C.1.9")
    painted = DotStyle("Clade P", "#aa0000", "clade")
    styles = [gap, gap, gap, none, painted, gap]
    points = [
        PointIn("ag0", names[0], "antigen", (0.0, 0.0), reference=True),
        PointIn("ag1", names[1], "antigen", (1.0, 0.0)),
        PointIn("ag2", names[2], "antigen", None),  # not drawn: no coordinates
        PointIn("ag3", names[3], "antigen", (2.0, 0.0)),
        PointIn("ag4", names[4], "antigen", (3.0, 0.0)),
        PointIn("ag5", names[5], "antigen", (4.0, 0.0), hide="H-1"),  # hidden: not drawn
    ]
    got = unpainted_clades(chart, points, styles, "clades")
    assert [(r["clade"], r["points"], r["reference_antigens"]) for r in got] == [
        ("A", 2, 1),
        (None, 1, 0),
    ]
    assert got[0]["warning"] == (
        "WARNING: 2 antigens, 1 of them reference antigens, are not painted: their sequences "
        "support clade A (tree labels: C.1.9 2; own loci contradicted), and colour scheme "
        "clades has no row for A."
    )
    assert got[1]["warning"].startswith("WARNING: 1 antigen, 0 of them reference antigens, is ")
    assert unpainted_clades(chart, points, [painted] * 6, "clades") == []  # nothing to report


def test_antigens_painted_by_placement_get_one_flag_over_drawn_points() -> None:
    """Q183 b: painted by placement, and flagged by one record whose sentence is copied
    verbatim downstream; undrawn and hidden antigens are not counted."""
    from af.geo.colours import BASIS_PLACEMENT, placement_warning

    names = ["/".join(("A", "PLACE", str(n), "2021")) for n in range(5)]
    chart = Chart({"V": "A(H1N1)"}, [Antigen(n) for n in names], [], Titres([[]] * 5))
    placed = DotStyle("Clade P", "#aa0000", BASIS_PLACEMENT, tree_clade="P")
    evidence = DotStyle("Clade P", "#aa0000", "clade")
    styles = [placed, placed, placed, evidence, placed]
    points = [
        PointIn("ag0", names[0], "antigen", (0.0, 0.0), reference=True),
        PointIn("ag1", names[1], "antigen", (1.0, 0.0)),
        PointIn("ag2", names[2], "antigen", None),  # not drawn
        PointIn("ag3", names[3], "antigen", (2.0, 0.0)),
        PointIn("ag4", names[4], "antigen", (3.0, 0.0), hide="H-1"),  # hidden
    ]
    assert placement_clades(chart, points, styles) == [
        {"tree_clades": {"P": 2}, "points": 2, "reference_antigens": 1,
         "warning": placement_warning(2, {"P": 2}, reference=1)}
    ]  # fmt: skip
    assert unpainted_clades(chart, points, styles, "clades") == []  # painted: not unpainted
    assert placement_clades(chart, points, [evidence] * 5) == []


def test_a_gap_on_the_ordinary_path_is_not_an_unpainted_warning() -> None:
    """Q395: a map antigen whose own clade the scheme has no row for is not in unpainted_clades,
    whose sentence says "their sequences support clade X ... own loci contradicted", untrue of
    it. It has records and a sentence of its own (scheme_gap_clades, Q408).
    """
    from af.geo.colours import STATE_NO_SCHEME_ROW_OWN_CLADE

    names = ["/".join(("A", "PLACE", str(n), "2021")) for n in range(3)]
    chart = Chart({"V": "A(H1N1)"}, [Antigen(n) for n in names], [], Titres([[]] * 3))
    own = DotStyle("", None, state=STATE_NO_SCHEME_ROW_OWN_CLADE, clade="A")
    gap = DotStyle("", None, state=STATE_NO_SCHEME_ROW, clade="A", tree_clade="C.1.9")
    points = [
        PointIn("ag0", names[0], "antigen", (0.0, 0.0), reference=True),
        PointIn("ag1", names[1], "antigen", (1.0, 0.0)),
        PointIn("ag2", names[2], "antigen", (2.0, 0.0)),
    ]
    assert unpainted_clades(chart, points, [own, own, own], "clades") == []
    # the contradicted path's gap still warns, and the two do not merge into one record
    (record,) = unpainted_clades(chart, points, [own, gap, own], "clades")
    assert (record["clade"], record["points"], record["reference_antigens"]) == ("A", 1, 0)


def _gap_map(
    n_drawn: int, gaps: dict[str, int], reference: int = 0, hidden: int = 0, undrawn: int = 0
) -> tuple[Chart, list[PointIn], list[DotStyle]]:
    """A map drawing ``n_drawn`` antigens, ``gaps`` of them with a clade the scheme lacks (the
    first ``reference`` of the gap antigens are reference antigens), and ``hidden`` / ``undrawn``
    further gap antigens the map does not draw."""
    from af.geo.colours import STATE_NO_SCHEME_ROW_OWN_CLADE

    def gap(clade: str) -> DotStyle:
        return DotStyle("", None, state=STATE_NO_SCHEME_ROW_OWN_CLADE, clade=clade)

    styles = [gap(clade) for clade, n in gaps.items() for _ in range(n)]
    n_gap = len(styles)
    styles += [DotStyle("Clade P", "#aa0000", "clade")] * (n_drawn - n_gap)
    points = [
        PointIn(f"ag{i}", f"n{i}", "antigen", (float(i), 0.0), reference=i < reference)
        for i in range(n_drawn)
    ]
    for i in range(hidden + undrawn):
        styles.append(gap("Z"))
        points.append(
            PointIn(f"x{i}", f"x{i}", "antigen", (0.0, 1.0), hide="H-1")
            if i < hidden
            else PointIn(f"x{i}", f"x{i}", "antigen", None)
        )
    chart = Chart({"V": "A(H1N1)"}, [Antigen(p.name) for p in points], [],
                  Titres([[]] * len(points)))  # fmt: skip
    return chart, points, styles


def test_warned_above_one_percent_of_the_antigens_drawn_on_the_map() -> None:
    """Sarah, Q408 b, 2 Dec 2026: warn above 1% of a map's drawn antigens; below, only counted."""
    from af.map.build import scheme_gap_clades

    chart, points, styles = _gap_map(199, {"A": 2, "B.1": 1}, reference=1)  # 3 of 199: 1.5%
    got = scheme_gap_clades(chart, points, styles, "test scheme")
    assert got["unit"] == "antigens drawn on this map"
    assert (got["drawn"], got["gap"], got["warned_clades"]) == (199, 3, 2)
    assert [(r["clade"], r["points"], r["reference_antigens"]) for r in got["clades"]] == [
        ("A", 2, 1),
        ("B.1", 1, 0),
    ]
    first, second = (r["warning"] for r in got["clades"])
    assert first == (
        "WARNING: 2 antigens, 1 of them reference antigens, are not painted: colour scheme test "
        "scheme has no row for their clade, A (clades without a row: 3 of the 199 antigens drawn "
        "on this map, 1.5%)."
    )
    assert second.startswith("WARNING: 1 antigen, 0 of them reference antigens, is ")


def test_only_counted_at_one_percent_or_less_of_the_antigens_drawn_on_the_map() -> None:
    from af.map.build import scheme_gap_clades

    for n_drawn, n_gap in ((100, 1), (300, 3), (1000, 2)):  # exactly 1%, 1%, and below
        got = scheme_gap_clades(*_gap_map(n_drawn, {"A": n_gap}), "clades")
        assert [(r["clade"], r["points"], r["warning"]) for r in got["clades"]] == [
            ("A", n_gap, None)
        ]
        assert (got["gap"], got["warned_clades"]) == (n_gap, 0)
    above = scheme_gap_clades(*_gap_map(99, {"A": 1}), "clades")  # 1.01%
    assert above["warned_clades"] == 1


def test_a_map_with_no_gap_still_states_its_zero_counts() -> None:
    from af.map.build import scheme_gap_clades

    got = scheme_gap_clades(*_gap_map(50, {}), "clades")
    assert got["clades"] == [] and (got["drawn"], got["gap"], got["warned_clades"]) == (50, 0, 0)


def test_the_share_is_the_maps_over_all_its_gap_clades() -> None:
    """Two clades of 0.6% each are 1.2% together: both are named, as 5 maps' were measured."""
    from af.map.build import scheme_gap_clades

    got = scheme_gap_clades(*_gap_map(500, {"A": 3, "B.1": 3}), "clades")
    assert got["gap"] == 6 and got["warned_clades"] == 2


def test_only_drawn_antigens_count_towards_the_share() -> None:
    """Hidden antigens and ones with no coordinates are in neither the numerator nor the
    denominator; the contradicted path's gap (Sarah, 8 Oct) is not counted here at all."""
    from af.map.build import scheme_gap_clades

    chart, points, styles = _gap_map(200, {"A": 2}, hidden=5, undrawn=5)
    got = scheme_gap_clades(chart, points, styles, "clades")
    assert (got["drawn"], got["gap"], got["warned_clades"]) == (200, 2, 0)
    contradicted = DotStyle("", None, state=STATE_NO_SCHEME_ROW, clade="A", tree_clade="C.1")
    styles = [contradicted if s.state else s for s in styles]
    assert scheme_gap_clades(chart, points, styles, "clades")["gap"] == 0
