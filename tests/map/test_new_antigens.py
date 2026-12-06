"""af.map.new_antigens: interim reports' outlines for antigens new since the previous reports."""

import dataclasses
import datetime as dt
from typing import Any

import numpy as np
import pytest

from af.chart.model import Antigen, Chart, Serum, Titres
from af.chart.titre import Titre
from af.map.new_antigens import (
    SUPPRESS_GREYS,
    NewAntigenTier,
    OutlineGreys,
    first_titrated,
    new_antigen_styles,
    outlines_on_page,
    stored_flags,
    stored_new,
)

D = dt.date
VCM = NewAntigenTier("since the VCM", D(2026, 9, 21), 3.0, "Sarah, M2: thin, since the VCM")
INTERIM = NewAntigenTier("since the last interim", D(2026, 10, 10), 6.0, "Sarah, M2: thick")


def chart() -> Chart:
    """Four antigens first titrated in 2025 (old), September (just before the VCM cut-off),
    October 5th (between the cut-offs, the interim's being October 10th) and October 20th
    (after both); the old one is titrated again in October, which does not make it new."""
    t = Titre.parse
    antigens = [Antigen(f"A(H3N2)/EXAMPLETOWN/{i}/2025") for i in range(4)]
    table = [[t("40")] for _ in antigens]
    layers = [
        {(0, 0): t("40")},
        {(1, 0): t("40")},
        {(2, 0): t("80"), (0, 0): t("40")},
        {(3, 0): t("160"), (2, 0): t("*")},
    ]
    sources = [{"D": "20250105"}, {"D": "20260915"}, {"D": "20261005-002"}, {"D": "20261020"}]
    return Chart({"S": sources}, antigens, [Serum("A(H3N2)/EXAMPLETOWN/9/2025", "F9")],
                 Titres(table, layers))  # fmt: skip


def points(c: Chart) -> list[Any]:
    pytest.importorskip("matplotlib")
    from af.map.figure import chart_points

    return chart_points(c, np.zeros((c.n_points, 2)))


def test_first_titrated_is_the_earliest_table_with_a_titre() -> None:
    assert first_titrated(chart()) == [
        D(2025, 1, 5),
        D(2026, 9, 15),
        D(2026, 10, 5),
        D(2026, 10, 20),
    ]
    single = Chart({"D": "20240301"}, chart().antigens, chart().sera, Titres(chart().titres.table))
    assert first_titrated(single) == [D(2024, 3, 1)] * 4


def previous(c: Chart, n: int) -> Chart:
    """The previous report's map: the first n antigens of ``c``."""
    return Chart(c.info, c.antigens[:n], c.sera, Titres(c.titres.table[:n]))


def test_an_antigen_is_new_when_the_previous_reports_map_lacks_it() -> None:
    """Q264 b: new to the reader, against the previous reports' maps; the first-table date is
    recorded beside (ag1's table is dated before the VCM cut-off but the VCM map lacks it)."""
    c = chart()
    vcm_map, interim_map = previous(c, 1), previous(c, 3)  # the interim map has ag0..ag2
    styles, record = new_antigen_styles(c, points(c), (VCM, INTERIM), (vcm_map, interim_map))
    assert set(styles) == {"ag1", "ag2", "ag3"}
    assert {k: s.outline_width for k, s in styles.items()} == {"ag1": 3.0, "ag2": 3.0, "ag3": 6.0}
    assert styles["ag3"].outline == "black" and styles["ag3"].raise_rank == 1
    assert [
        (r["new_since_previous_map"], r["drawn_new"], r["first_titrated_after"]) for r in record
    ] == [
        (3, 2, 2),  # ag1 is new to the reader though titrated before the cut-off
        (1, 1, 1),
    ]
    # the first interim: both tiers compare with the VCM's map; the thick one (listed last) wins
    same = NewAntigenTier("since the last interim", VCM.since, 6.0, "first interim")
    styles, _ = new_antigen_styles(c, points(c), (VCM, same), (vcm_map, vcm_map))
    assert {k: s.outline_width for k, s in styles.items()} == {"ag1": 6.0, "ag2": 6.0, "ag3": 6.0}
    # a vaccine mark keeps its own outline; a quiet month is counted, not refused
    styles, _ = new_antigen_styles(c, points(c), (VCM,), (vcm_map,), frozenset({"ag3"}))
    assert set(styles) == {"ag1", "ag2"}
    styles, record = new_antigen_styles(c, points(c), (VCM,), (c,))
    assert styles == {} and record[0]["new_since_previous_map"] == 0
    with pytest.raises(ValueError, match="previous maps for"):
        new_antigen_styles(c, points(c), (VCM, INTERIM), (vcm_map,))


def flagged(c: Chart, flags: dict[int, int]) -> Chart:
    """``c`` as ae stores it after comparing with the previous reports: ``T.new`` per antigen."""
    import dataclasses

    antigens = [
        dataclasses.replace(a, extra={**a.extra, "T": {"new": flags[i]}}) if i in flags else a
        for i, a in enumerate(c.antigens)
    ]
    return Chart(c.info, antigens, c.sera, c.titres)


def test_a_pinned_tier_takes_the_flag_the_chart_stores() -> None:
    """Q456 (00-v36, 6 Dec 2026): a pinned round's chart carries ae's own new flag (1: not in the
    previous report's chart; 2: not in the one before), which is what the shipped page outlined.
    No previous map is read for such a tier, and the latest cut-off's tier still wins."""
    c = flagged(chart(), {1: 2, 2: 2, 3: 1})
    thin = NewAntigenTier("since the VCM", VCM.since, 3.0, "ae -new-2", stored_new=2)
    thick = NewAntigenTier("since the last report", INTERIM.since, 6.0, "ae -new-1", stored_new=1)
    assert stored_new(c, 1) == {3} and stored_new(c, 2) == {1, 2}
    assert stored_new(chart(), 1) == set()
    styles, record = new_antigen_styles(c, points(c), (thin, thick), (None, None))
    assert {k: s.outline_width for k, s in styles.items()} == {"ag1": 3.0, "ag2": 3.0, "ag3": 6.0}
    assert [r["stored_new"] for r in record] == [2, 1]
    assert [r["new_since_previous_map"] for r in record] == [2, 1]
    # a stored tier and a compared one in the same round
    styles, _ = new_antigen_styles(c, points(c), (VCM, thick), (previous(c, 1), None))
    assert {k: s.outline_width for k, s in styles.items()} == {"ag1": 3.0, "ag2": 3.0, "ag3": 6.0}
    with pytest.raises(ValueError, match="no previous map"):
        new_antigen_styles(c, points(c), (VCM,), (None,))
    # the flags on another chart (a pinned round's styled chart), matched by designation
    styles, _ = new_antigen_styles(chart(), points(c), (thin, thick), (None, None), flags=c)
    assert {k: s.outline_width for k, s in styles.items()} == {"ag1": 3.0, "ag2": 3.0, "ag3": 6.0}
    with pytest.raises(ValueError, match="not in the chart that stores the new flags"):
        stored_new(chart(), 1, previous(c, 2))
    # ae rewrote one passage between the drawn chart and the styled one: paired by name,
    # reassortant and date, one-to-one, and counted
    drawn = chart()
    drawn.antigens[3] = dataclasses.replace(drawn.antigens[3], passage="XYXY", date="2025-04-01")
    styled = flagged(chart(), {3: 1})
    when = "2025-04-01"
    styled.antigens[3] = dataclasses.replace(styled.antigens[3], passage="XYXYXY", date=when)
    assert stored_flags(drawn, styled) == ([None, None, None, 1], 1)
    # two preparations told apart only by the rewritten run: the group pairs when its flags agree
    drawn.antigens[2] = dataclasses.replace(drawn.antigens[3], passage="XYXYZ")
    styled.antigens[2] = dataclasses.replace(styled.antigens[3], passage="XYXYXYZ")
    assert stored_flags(drawn, styled) == ([None, None, 1, 1], 2)
    styled.antigens[2] = flagged(
        Chart(styled.info, [styled.antigens[2]], [], styled.titres), {0: 2}
    ).antigens[0]
    with pytest.raises(ValueError, match="as a group alike by name, reassortant and date"):
        stored_flags(drawn, styled)  # flagged two ways: which is which would matter
    with pytest.raises(ValueError, match="give one"):
        NewAntigenTier("x", VCM.since, 3.0, "r", {"lab-a-hi": "lab/a-hi/m@0123"}, stored_new=1)
    with pytest.raises(ValueError, match="1 or more"):
        NewAntigenTier("x", VCM.since, 3.0, "r", stored_new=0)


def test_a_tier_names_each_maps_previous_report_by_chain_version() -> None:
    t = NewAntigenTier(
        "since the VCM", VCM.since, 3.0, "r", {"lab-a-hi": "lab/a-hi/merged@0123456789abcdef"}
    )
    assert t.previous_map("lab-a-hi") == ("lab/a-hi/merged", "0123456789abcdef")
    with pytest.raises(ValueError, match="names no previous map for lab-b-hi"):
        t.previous_map("lab-b-hi")
    with pytest.raises(ValueError, match="not dataset@version"):
        NewAntigenTier("x", VCM.since, 3.0, "r", {"lab-a-hi": "lab/a-hi/merged"})


def test_a_raised_new_antigen_is_drawn_over_antigens_and_under_the_marks() -> None:
    import matplotlib.pyplot as plt

    from af.map.render import DEFAULT_LOOK, PointStyle, draw_scene
    from af.map.style import Window, style_points
    from af.map.viewport import Frame

    from .test_finish import SCHEME, synthetic_points

    scene = style_points(synthetic_points(), SCHEME, Window("all", None), title="t",
                         vaccines={"ag100": "Te/25-cell"})  # fmt: skip
    fig = plt.figure(figsize=(4, 4), dpi=72)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    styles = {"ag101": PointStyle(outline="black", outline_width=6.0, raise_rank=1)}
    draw_scene(ax, scene, Frame(-7.0, 7.0, 14.0), {}, DEFAULT_LOOK, styles=styles)
    z = sorted({p.get_zorder() for p in ax.patches})
    thick = [p for p in ax.patches if p.get_linewidth() == 6.0]
    assert len(thick) == 1 and 4 < thick[0].get_zorder() < 5  # over plain (4), under marks (5)
    assert 5 in z
    plt.close(fig)


def page_points() -> list[Any]:
    """New antigens drawn in colour (ag0), dated before the window (ag1), with no clade colour
    (ag2, unsequenced), undated (ag3), both before the window and uncoloured (ag4), and one of
    the older tier (ag5, coloured)."""
    from af.map.style import PointIn

    def p(i: int, date: dt.date | None, labels: frozenset[str]) -> PointIn:
        return PointIn(f"ag{i}", f"ag{i}", "antigen", (float(i), 0.0), labels, date=date,
                       sequenced=bool(labels))  # fmt: skip

    a = frozenset({"A"})
    return [p(0, D(2026, 10, 1), a), p(1, D(2026, 1, 1), a), p(2, D(2026, 10, 2), frozenset()),
            p(3, None, a), p(4, D(2026, 1, 1), frozenset()), p(5, D(2026, 10, 3), a)]  # fmt: skip


def test_a_page_outlines_only_the_new_antigens_it_draws_in_colour() -> None:
    """Sarah, 26 Oct 2026: "Only show the bold outline if the antigen would be colored." Grey
    from the window and grey for want of a clade colour are counted apart, and either can be
    switched back on alone."""
    pytest.importorskip("matplotlib")
    from af.map.render import PointStyle
    from af.map.style import Window

    from .test_finish import SCHEME

    thick = PointStyle(outline="black", outline_width=6.0, raise_rank=1)
    styles = {f"ag{i}": thick for i in range(5)}
    styles["ag5"] = PointStyle(outline="black", outline_width=3.0, raise_rank=0)
    record = [{"name": "since the VCM", "drawn_new": 1}, {"name": "since the last interim",
                                                          "drawn_new": 5}]  # fmt: skip
    since_sep = Window("since-sep", D(2026, 9, 22))

    def page(
        window: Window, greys: OutlineGreys = SUPPRESS_GREYS
    ) -> tuple[set[str], list[tuple[int, int, int]]]:
        kept, rec = outlines_on_page(page_points(), SCHEME, window, {}, styles, record, greys)
        counts = [(r["outlined"], r["suppressed_window_grey"], r["suppressed_unpainted"])
                  for r in rec]  # fmt: skip
        return set(kept), counts

    assert page(since_sep) == ({"ag0", "ag5"}, [(1, 0, 0), (1, 3, 1)])  # ag4 counts as window
    assert page(Window("all", None)) == ({"ag0", "ag1", "ag3", "ag5"}, [(1, 0, 0), (3, 0, 2)])
    kept, rec = outlines_on_page(page_points(), SCHEME, since_sep, {}, styles, record)
    assert (
        kept["ag0"] is thick
        and rec[1]["drawn_new"] == 5
        and record[1].keys() == {"name", "drawn_new"}
    )
    window_only = OutlineGreys(unpainted=False)  # the window alone
    assert page(since_sep, window_only) == ({"ag0", "ag2", "ag5"}, [(1, 0, 0), (2, 3, 0)])
    colour_only = OutlineGreys(window_grey=False)  # no clade colour alone
    assert page(since_sep, colour_only) == ({"ag0", "ag1", "ag3", "ag5"}, [(1, 0, 0), (3, 0, 2)])
    # ae's TC reports: every new antigen the page draws, grey or not (Q456a)
    everything = OutlineGreys(window_grey=False, unpainted=False)
    assert page(since_sep, everything) == (set(styles), [(1, 0, 0), (5, 0, 0)])
    assert rec[0]["greys"] == {"window_grey": "suppress", "unpainted": "suppress"}
    _, rec_all = outlines_on_page(page_points(), SCHEME, since_sep, {}, styles, record, everything)
    assert rec_all[0]["greys"] == {"window_grey": "outline", "unpainted": "outline"}
