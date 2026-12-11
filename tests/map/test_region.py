"""Region selection for the hand moves (Sarah, Q695): points inside a polygon in the map's own drawn
frame, shared by moves, moves_to and blocks.

Every chart is synthetic (invented names), reusing test_move_to's plane of antigens and sera.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from af.chart.model import Chart
from af.map.build import BuildError, RegionPicker, apply_moves_to, relaxer_for
from af.map.config import MapConfig, MapsConfig
from af.map.curate import BlockOffset, apply_block_offset
from af.map.region import FRAME_TEXT, RegionConfig, inside, select_rows
from af.map.roundconfig import ConfigError, load_maps_config

from .test_move_to import (
    C_PREV,
    CORE,
    MOVERS,
    PREVIOUS,
    Q_PREV,
    TRUE,
    _chart,
    _configs,
)
from .test_roundconfig import BLOCK, GOOD, MOVE_TO, write

N_CORE = len(CORE)
UNIT = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]


# --- the polygon test and its boundary convention ---------------------------------------------


def test_inside_a_square_and_a_concave_polygon() -> None:
    pts = np.array([[2.0, 2.0], [5.0, 2.0], [-1.0, 2.0], [2.0, 5.0], [2.0, -1.0]])
    assert inside(pts, UNIT).tolist() == [True, False, False, False, False]
    ell = [(0, 0), (4, 0), (4, 1), (1, 1), (1, 4), (0, 4)]  # an L: the notch is outside
    assert inside(np.array([[0.5, 3.0], [3.0, 0.5], [3.0, 3.0]]), ell).tolist() == [
        True,
        True,
        False,
    ]


def test_the_boundary_is_half_open_and_the_same_every_time() -> None:
    """Left and lower edges are inside, right and upper are outside, vertices likewise: no
    tolerance, so a point on the boundary is decided identically on every run and machine."""
    pts = np.array(
        [[0.0, 2.0], [4.0, 2.0], [2.0, 0.0], [2.0, 4.0], [0.0, 0.0], [4.0, 4.0], [4.0, 0.0]]
    )
    want = [True, False, True, False, True, False, False]
    assert inside(pts, UNIT).tolist() == want
    assert inside(pts[::-1], UNIT).tolist() == want[::-1]  # order of the points changes nothing
    assert inside(pts, UNIT[::-1]).tolist() == want  # nor does the polygon's winding


def test_a_point_without_coordinates_is_never_inside() -> None:
    assert inside(np.array([[np.nan, 2.0], [2.0, np.inf]]), UNIT).tolist() == [False, False]


def test_a_region_needs_an_area_and_a_valid_kind() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        RegionConfig(((0.0, 0.0), (1.0, 1.0)), "r", ())
    with pytest.raises(ValueError, match="no area"):
        RegionConfig(((0.0, 0.0), (1.0, 1.0), (2.0, 2.0)), "r", ())
    with pytest.raises(ValueError, match="select must be"):
        RegionConfig(tuple(UNIT), "r", (), select="all")
    with pytest.raises(ValueError, match="a serum has neither"):
        RegionConfig(tuple(UNIT), "r", (), select="both", substitutions=("189R",))


# --- selecting: kinds, the predicate, counts -------------------------------------------------

DRAWN = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [9.0, 9.0], [1.5, 1.5], [8.0, 8.0]])
DESIG = ["a", "a", "b", "c", "s1", "s2"]  # 4 antigens (two share "a"), 2 sera


def region(**kw) -> RegionConfig:
    return RegionConfig(tuple(UNIT), "r", (), **kw)


def test_antigens_only_by_default_and_the_shared_designation_is_counted() -> None:
    sel = select_rows(DRAWN, 4, region(), DESIG)
    assert sel.rows == (0, 1, 2)  # the serum at (1.5, 1.5) is inside but not asked for
    assert (sel.inside_antigens, sel.inside_sera, sel.shared_designation) == (3, 0, 2)


def test_sera_can_be_selected_alone_or_with_antigens() -> None:
    assert select_rows(DRAWN, 4, region(select="sera"), DESIG).rows == (4,)
    both = select_rows(DRAWN, 4, region(select="both"), DESIG)
    assert both.rows == (0, 1, 2, 4) and both.inside_sera == 1


def test_the_predicate_is_anded_and_both_counts_are_kept() -> None:
    passes = np.array([True, False, True, True])
    sel = select_rows(DRAWN, 4, region(substitutions=("189R",)), DESIG, passes=passes)
    assert sel.rows == (0, 2) and sel.inside_antigens == 3  # 3 in the polygon, 2 after the test


def test_a_region_that_selects_nothing_is_an_error_with_the_counts() -> None:
    far = RegionConfig(((20.0, 20.0), (21.0, 20.0), (21.0, 21.0)), "r", ())
    with pytest.raises(ValueError, match=r"selects no points \(0 antigens and 0 sera"):
        select_rows(DRAWN, 4, far, DESIG)
    with pytest.raises(ValueError, match=r"\(3 antigens and 0 sera inside the polygon"):
        select_rows(DRAWN, 4, region(), DESIG, passes=np.zeros(4, dtype=bool))


def test_points_with_no_coordinates_are_skipped_and_counted() -> None:
    eligible = np.array([True, False, True, True, True, True])
    sel = select_rows(DRAWN, 4, region(), DESIG, eligible=eligible)
    assert sel.rows == (0, 2) and sel.skipped == 1


# --- through the build ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def relaxed() -> tuple[Chart, np.ndarray]:
    chart = _chart(TRUE)
    relax, _ = relaxer_for(chart)
    layout, _ = relax(chart.projections[0].layout, np.ones(len(chart.projections[0].layout), bool))
    return _chart(TRUE, layout), layout


def _drawn(layout: np.ndarray) -> np.ndarray:
    return layout @ Q_PREV + C_PREV


def _box(centre: np.ndarray, half: float = 0.8) -> tuple[tuple[float, float], ...]:
    x, y = float(centre[0]), float(centre[1])
    return ((x - half, y - half), (x + half, y - half), (x + half, y + half), (x - half, y + half))


def _round_them(points: np.ndarray, pad: float = 0.2) -> tuple[tuple[float, float], ...]:
    """A box just round ``points``: the core antigens sit a unit or so from the strays."""
    (x0, y0), (x1, y1) = points.min(axis=0) - pad, points.max(axis=0) + pad
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def _region_cfg(tmp_path: Path, layout: np.ndarray, vertices, **kw):
    reg = RegionConfig(tuple(vertices), kw.pop("reference", PREVIOUS), kw.pop("rotations", ()))
    return _configs(
        tmp_path, layout, movers=(), region=reg, target=(0.0, 3.0), frame_rotations=(), **kw
    )


def _run(chart: Chart, layout: np.ndarray, cfg: MapConfig, config: MapsConfig):
    relax, stress = relaxer_for(chart)
    picker = RegionPicker(chart, cfg, config, lambda: pytest.fail("no sequence test here"), layout)
    moved, pending = apply_moves_to(chart, layout, cfg, config, relax, stress, picker)
    return moved, pending, picker


def test_a_moves_to_region_selects_on_the_map_and_records_the_frame(tmp_path, relaxed) -> None:
    chart, layout = relaxed
    strays = _drawn(layout)[N_CORE : len(TRUE)]
    # a box round the three strays; the core points are elsewhere on the plane
    box = _round_them(strays)
    cfg, config = _region_cfg(tmp_path, layout, box)
    moved, pending, picker = _run(chart, layout, cfg, config)
    (rec,) = picker.records
    assert rec["selected"] == len(MOVERS) and rec["inside_polygon"]["antigens"] == len(MOVERS)
    assert rec["designations"] == list(MOVERS) or len(rec["designations"]) == len(MOVERS)
    assert rec["frame"] == FRAME_TEXT and "not AD's viewport frame" in rec["frame"]
    assert rec["reference"] == PREVIOUS and rec["vertices"] == [list(v) for v in box]
    assert len(pending[0].movers) == len(MOVERS)
    # the same rule by name does the same move: the region only chose the movers
    named, _ = _configs(tmp_path / "named", layout, target=(0.0, 3.0), reference=PREVIOUS,
                        frame_rotations=(), reference_round=None, movers=MOVERS)  # fmt: skip
    again, _, _ = _run(chart, layout, named, config)
    np.testing.assert_allclose(moved, again, atol=1e-8)


def test_a_region_that_catches_a_different_set_on_a_different_map_is_the_rule_working(
    tmp_path, relaxed
) -> None:
    chart, layout = relaxed
    strays = _drawn(layout)[N_CORE : len(TRUE)]
    one = _box(strays[0], half=0.3)  # only the first stray lies in this small box
    cfg, config = _region_cfg(tmp_path, layout, one)
    _, _, picker = _run(chart, layout, cfg, config)
    assert picker.records[0]["selected"] == 1


def test_a_region_selecting_nothing_is_a_build_error(tmp_path, relaxed) -> None:
    chart, layout = relaxed
    cfg, config = _region_cfg(tmp_path, layout, _box(np.array([40.0, 40.0])))
    with pytest.raises(BuildError, match="selects no points"):
        _run(chart, layout, cfg, config)


@pytest.mark.parametrize(
    "kw, message",
    [
        (dict(reference="2024-0101-other"), "decided against 2024-0101-other"),
        (dict(rotations=("turned",)), "re-read them in the current frame"),
    ],
)
def test_a_region_read_in_another_frame_is_refused(tmp_path, relaxed, kw, message) -> None:
    chart, layout = relaxed
    strays = _drawn(layout)[N_CORE : len(TRUE)]
    cfg, config = _region_cfg(tmp_path, layout, _round_them(strays), **kw)
    with pytest.raises(BuildError, match=message):
        _run(chart, layout, cfg, config)


def test_the_second_region_selects_on_the_layout_the_first_left(tmp_path, relaxed) -> None:
    """Steps compose: rule 2's polygon sits where rule 1 puts the points, so on the unmoved map
    it selects nothing, and after rule 1 it selects exactly the points rule 1 moved."""
    chart, layout = relaxed
    strays = _drawn(layout)[N_CORE : len(TRUE)]
    cfg, config = _region_cfg(tmp_path, layout, _round_them(strays))
    first = cfg.moves_to[0]
    landing = (0.0, 3.0)
    second = dataclasses.replace(
        first,
        name="second step",
        region=RegionConfig(_box(np.array(landing), 1.2), PREVIOUS, ()),
        target=(0.0, 3.0 + 2.0),
    )
    # alone, the second polygon catches nothing on the map as it stands
    alone = dataclasses.replace(cfg, moves_to=(second,))
    with pytest.raises(BuildError, match="selects no points"):
        _run(chart, layout, alone, config)
    both = dataclasses.replace(cfg, moves_to=(first, second))
    _, pending, picker = _run(chart, layout, both, config)
    assert [r["selected"] for r in picker.records] == [len(MOVERS), len(MOVERS)]
    assert pending[0].movers == pending[1].movers


def test_a_predicate_without_the_sequence_join_is_refused(tmp_path, relaxed) -> None:
    chart, layout = relaxed
    strays = _drawn(layout)[N_CORE : len(TRUE)]
    reg = RegionConfig(_round_them(strays), PREVIOUS, (), substitutions=("189R",))
    cfg, config = _configs(tmp_path, layout, movers=(), region=reg, target=(0.0, 3.0),
                           frame_rotations=())  # fmt: skip
    relax, stress = relaxer_for(chart)

    def no_join():
        raise BuildError("no store colouring")

    picker = RegionPicker(chart, cfg, config, no_join, layout)
    with pytest.raises(BuildError, match="no store colouring"):
        apply_moves_to(chart, layout, cfg, config, relax, stress, picker)


# --- a block can take rows from a region ------------------------------------------------------


def test_a_block_takes_its_movers_by_rows_so_a_shared_designation_is_no_ambiguity() -> None:
    layout = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 5.0], [6.0, 5.0], [9.0, 9.0]])
    names = ["twin", "twin", "other", "far", "target"]  # rows 0 and 1 share a designation
    painted = [None, None, None, None, "#ff0000"]
    rule = BlockOffset(
        "region block", "test", "2026-01-01", (), (2.0, 0.0), "test", "scheme", "#ff0000",
        1e9, 20.0, 1, 1e9,
    )  # fmt: skip
    with pytest.raises(Exception, match="no movers"):
        apply_block_offset(rule, layout, names, painted, stress_before=0.0,
                           relax=lambda s, m: (s, 0.0))  # fmt: skip
    out = apply_block_offset(rule, layout, names, painted, stress_before=0.0,
                             relax=lambda s, m: (s, 0.0), rows=[0, 1])  # fmt: skip
    np.testing.assert_allclose(out.layout[:2], layout[:2] + [2.0, 0.0])
    assert out.mover_rows == (0, 1)


# --- the config -------------------------------------------------------------------------------


MOVERS_ROW = 'movers = ["ONE", "TWO"]\n'
REGION_ROW = (
    "  mover_region = [[0, 0], [4, 0], [4, 4]]\n"
    '  region_reference = "2025-0825-previous"\n'
    "  region_frame_rotations = []\n"
)
XY = (
    MOVE_TO.replace('movers = ["ONE"]\n', REGION_ROW)
    .replace('target = "shipped"', "target = [1.5, -2]\n  frame_rotations = []")
    .replace('reference_round = "rounds/2025-0921-example"', 'reference = "2025-0825-previous"')
)


def test_the_config_reads_a_region_in_all_three_rule_kinds(tmp_path: Path) -> None:
    config, _ = load_maps_config(write(tmp_path, GOOD + XY))
    (m,) = config.maps[0].moves_to
    assert m.region == RegionConfig(((0.0, 0.0), (4.0, 0.0), (4.0, 4.0)), "2025-0825-previous", ())
    assert m.load_movers() == ()  # the movers are chosen on the map at build time
    sera = XY.replace("[]\n", '[]\n  region_select = "both"\n', 1)
    config, _ = load_maps_config(write(tmp_path, GOOD + sera))
    assert config.maps[0].moves_to[0].region.select == "both"  # type: ignore[union-attr]
    # moves and blocks read the same fragment
    config, _ = load_maps_config(write(tmp_path, GOOD.replace(MOVERS_ROW, REGION_ROW)))
    assert config.maps[0].moves[0].region is not None
    block = BLOCK.replace(MOVERS_ROW, REGION_ROW) + 'to = "target-median"\n'
    config, _ = load_maps_config(write(tmp_path, GOOD + block))
    assert config.maps[0].blocks[0].region is not None


FRAME_ROW = "  region_frame_rotations = []\n"


@pytest.mark.parametrize(
    "old, new, message",
    [
        ('region_reference = "2025-0825-previous"\n', "", "needs region_reference"),
        ("  region_frame_rotations = []\n", "", "needs region_frame_rotations"),
        ("[[0, 0], [4, 0], [4, 4]]", "[[0, 0], [4, 0]]", "at least 3"),
        ("[[0, 0], [4, 0], [4, 4]]", "[[0, 0], [4, 0], [8, 0]]", "no area"),
        ("[[0, 0], [4, 0], [4, 4]]", "[[0, 0], [4], [4, 4]]", "list of \\[x, y\\] vertices"),
        (
            "  region_frame_rotations = []\n",
            FRAME_ROW + '  region_select = "all"\n',
            "select must be",
        ),
        (
            "  region_frame_rotations = []\n",
            FRAME_ROW + '  region_select = "both"\n  region_substitutions = ["189R"]\n',
            "a serum has neither",
        ),
        (
            "  region_frame_rotations = []\n",
            '  region_frame_rotations = []\n  region_substitutions = ["189"]\n',
            "expected a position",
        ),
        (
            "  region_frame_rotations = []\n",
            '  region_frame_rotations = []\n  movers = ["ONE"]\n',
            "not both",
        ),
    ],
)
def test_a_region_is_refused_when_it_cannot_say_what_it_means(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        load_maps_config(write(tmp_path, GOOD + XY.replace(old, new)))


def test_a_region_row_key_without_a_region_is_refused(tmp_path: Path) -> None:
    text = MOVE_TO.replace("relax = false", 'relax = false\n  region_select = "both"')
    with pytest.raises(ConfigError, match="region_select without mover_region"):
        load_maps_config(write(tmp_path, GOOD + text))


def test_only_moves_to_may_select_sera_and_a_shipped_target_has_no_region(tmp_path: Path) -> None:
    move = GOOD.replace(MOVERS_ROW, REGION_ROW + '  region_select = "sera"\n')
    with pytest.raises(ConfigError, match="only moves_to moves sera"):
        load_maps_config(write(tmp_path, move))
    shipped = MOVE_TO.replace('movers = ["ONE"]\n', REGION_ROW)
    with pytest.raises(ConfigError, match="shipped target takes its movers by name"):
        load_maps_config(write(tmp_path, GOOD + shipped))


# --- the chart's own recorded frame (orientation_reference = "recorded") ---------------------


def _recorded(tmp_path: Path, relaxed, **region_kw):
    """A build that draws each chart as it records itself: no previous round, and a region read in
    that frame. The chart carries a transformation, as a round's final chart does."""
    from af.map.build import orientation_for
    from af.map.orient import rotation

    _, layout = relaxed
    chart = _chart(TRUE, layout, transformation=rotation(35.0))
    cfg, config = _configs(tmp_path, layout, movers=(), target=(0.0, 3.0), frame_rotations=())
    config = dataclasses.replace(
        config,
        defaults=dataclasses.replace(
            config.defaults, previous_round=None, orientation_reference="recorded"
        ),
    )
    ori = orientation_for(chart, layout, cfg, config, cfg.clade_scheme)
    assert ori is not None
    strays = (layout @ ori.matrix + ori.translation)[N_CORE : len(TRUE)]
    # a triangle round the strays, grown a little: a box would swell when the frame is turned
    centre = strays.mean(axis=0)
    triangle = tuple((float(x), float(y)) for x, y in centre + 1.3 * (strays - centre))
    reg = RegionConfig(triangle, region_kw.pop("reference", "recorded"), ())
    move = dataclasses.replace(cfg.moves_to[0], region=reg, reference="recorded")
    return chart, layout, dataclasses.replace(cfg, moves_to=(move,)), config


def test_a_region_in_the_recorded_frame_selects_where_the_chart_draws_the_points(
    tmp_path, relaxed
) -> None:
    chart, layout, cfg, config = _recorded(tmp_path, relaxed)
    _, pending, picker = _run(chart, layout, cfg, config)
    (rec,) = picker.records
    assert rec["reference"] == "recorded" and rec["selected"] == len(MOVERS)
    assert len(pending[0].movers) == len(MOVERS)


def test_a_region_read_against_a_round_is_refused_in_the_recorded_frame(tmp_path, relaxed) -> None:
    """Negative control: the same polygon, stated against a round's fitted frame, means nothing in
    the chart's recorded frame and must be refused, not read there."""
    chart, layout, cfg, config = _recorded(tmp_path, relaxed, reference=PREVIOUS)
    with pytest.raises(BuildError, match="orientation it records: state a region with reference"):
        _run(chart, layout, cfg, config)


def test_the_recorded_reference_is_refused_where_the_build_orients_to_a_round(
    tmp_path, relaxed
) -> None:
    """And the other way: "recorded" is not a round's name, so a build that fits to the previous
    round refuses a region that claims the recorded frame."""
    chart, layout = relaxed
    strays = _drawn(layout)[N_CORE : len(TRUE)]
    cfg, config = _region_cfg(tmp_path, layout, _round_them(strays), reference="recorded")
    with pytest.raises(BuildError, match="decided against recorded"):
        _run(chart, layout, cfg, config)


# --- a refused hand move is a build error unless the rule is optional -------------------------


def _moves_cfg(optional: bool) -> MapConfig:
    from af.map.config import MoveConfig

    move = MoveConfig("pull strays in", "t", dt.date(2026, 1, 1), ("ONE",), "a clade", 5.0, 2.5,
                      optional=optional)  # fmt: skip
    return MapConfig(folder="h9-example", clade_scheme="clades", layout_stand_in=Path("x"),
                     moves=(move,))  # fmt: skip


REFUSED = [{"override": "pull strays in", "applied": False, "why": "move 'x': stress rose 9"}]
APPLIED = [{"override": "pull strays in", "applied": True}]


def test_a_refused_rule_stops_the_build_unless_it_is_optional() -> None:
    from af.map.build import refuse_unless_optional

    with pytest.raises(BuildError, match=r"move 'pull strays in' was refused \(move 'x': stress"):
        refuse_unless_optional(_moves_cfg(False), REFUSED)
    refuse_unless_optional(_moves_cfg(True), REFUSED)  # carried past on purpose
    refuse_unless_optional(_moves_cfg(False), APPLIED)  # an applied rule is no refusal


def test_the_counts_say_applied_refused_and_changed_nothing() -> None:
    from af.map.build import hand_move_counts

    decisions = {
        "moves": [*APPLIED, {"override": "b", "applied": True, "no_op": True}, *REFUSED],
        "blocks": [{"override": "k", "applied": True}],
    }
    assert hand_move_counts(decisions) == {
        "moves": {"applied": 2, "refused": 1, "no_op": 1},
        "blocks": {"applied": 1, "refused": 0, "no_op": 0},
    }
    assert hand_move_counts({}) == {}


def test_optional_is_read_from_the_config_and_must_be_a_bool(tmp_path: Path) -> None:
    config, _ = load_maps_config(write(tmp_path, GOOD))
    assert config.maps[0].moves[0].optional is False
    on = GOOD.replace("max_from_target = 2.5", "max_from_target = 2.5\n  optional = true")
    config, _ = load_maps_config(write(tmp_path, on))
    assert config.maps[0].moves[0].optional is True
    bad = GOOD.replace("max_from_target = 2.5", 'max_from_target = 2.5\n  optional = "yes"')
    with pytest.raises(ConfigError, match="optional must be true or false"):
        load_maps_config(write(tmp_path, bad))
    block = BLOCK + 'to = "target-median"\noptional = true\n'
    config, _ = load_maps_config(write(tmp_path, GOOD + block))
    assert config.maps[0].blocks[0].optional is True


# --- a block lands on a LOCATION (to_position) -------------------------------------------------


def test_shift_to_lands_the_blocks_drawn_median_on_the_position(tmp_path, relaxed) -> None:
    """The shift is worked out where the position is stated (the drawn frame, turned and moved
    from the raw layout), so shifting the raw layout by it puts the block's DRAWN median on the
    target."""
    from af.map.build import orientation_for

    chart, layout = relaxed
    strays = _drawn(layout)[N_CORE : len(TRUE)]
    cfg, config = _region_cfg(tmp_path, layout, _round_them(strays))
    picker = RegionPicker(chart, cfg, config, lambda: pytest.fail("no sequence test here"), layout)
    region = cfg.moves_to[0].region
    assert region is not None
    rows = picker.pick("block", "b", region, layout)
    target = (1.5, -3.0)
    shift = picker.shift_to("b", region, layout, rows, target)
    moved = layout.copy()
    moved[rows] += shift
    ori = orientation_for(chart, layout, cfg, config, cfg.clade_scheme, exclude=rows)
    assert ori is not None
    drawn = moved[rows] @ ori.matrix + ori.translation
    np.testing.assert_allclose(np.median(drawn, axis=0), target, atol=1e-9)
    # the block keeps its shape: it was shifted, not placed point by point
    np.testing.assert_allclose(np.ptp(moved[rows], axis=0), np.ptp(layout[rows], axis=0))


def test_shift_to_refuses_a_region_read_in_another_frame(tmp_path, relaxed) -> None:
    chart, layout = relaxed
    strays = _drawn(layout)[N_CORE : len(TRUE)]
    cfg, config = _region_cfg(tmp_path, layout, _round_them(strays), reference="2024-0101-other")
    picker = RegionPicker(chart, cfg, config, lambda: pytest.fail("no sequence test here"), layout)
    region = cfg.moves_to[0].region
    assert region is not None
    with pytest.raises(BuildError, match="decided against 2024-0101-other"):
        picker.shift_to("b", region, layout, [N_CORE], (0.0, 0.0))


POSITION_BLOCK = (
    BLOCK.replace(MOVERS_ROW, REGION_ROW)
    .replace('target_legend = "a clade"\n', "")
    .replace("  min_settled = 2", "  to_position = [1.5, -3.0]\n  min_settled = 2")
)


def test_the_config_reads_to_position_and_settles_against_the_start(tmp_path: Path) -> None:
    config, _ = load_maps_config(write(tmp_path, GOOD + POSITION_BLOCK))
    (b,) = config.maps[0].blocks
    assert b.to_position == (1.5, -3.0) and b.settled_against == "start"
    assert b.shift is None and b.to is None and b.region is not None


@pytest.mark.parametrize(
    "change, message",
    [
        (("to_position = [1.5, -3.0]", "to_position = [1.5]"), "to_position must be"),
        (("to_position = [1.5, -3.0]", 'to_position = [1.5, -3.0]\n  to = "target-median"'),
         "give mover_region, and no to, shift or derived_from"),
        (("to_position = [1.5, -3.0]", "to_position = [1.5, -3.0]\n  shift = [1.0, 1.0]"),
         "give mover_region, and no to, shift or derived_from"),
    ],
)  # fmt: skip
def test_to_position_is_refused_when_it_is_not_alone(tmp_path: Path, change, message) -> None:
    with pytest.raises(ConfigError, match=message):
        load_maps_config(write(tmp_path, GOOD + POSITION_BLOCK.replace(*change)))


def test_to_position_needs_a_region_for_its_frame(tmp_path: Path) -> None:
    named = BLOCK + "to_position = [1.5, -3.0]\n"
    with pytest.raises(ConfigError, match="give mover_region"):
        load_maps_config(write(tmp_path, GOOD + named))


# --- one frame for the whole recipe: a target goes through the fit its region was read in -----


def _grown_hull(points: np.ndarray, grow: float = 1.1) -> tuple[tuple[float, float], ...]:
    pts = sorted(map(tuple, points.tolist()))

    def half(seq):
        h: list[tuple[float, float]] = []
        for p in seq:
            while (
                len(h) >= 2
                and (
                    (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                    - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])
                )
                <= 0
            ):
                h.pop()
            h.append(p)
        return h[:-1]

    hull = np.array(half(pts) + half(pts[::-1]))
    centre = hull.mean(axis=0)
    return tuple((float(x), float(y)) for x, y in centre + grow * (hull - centre))


def _large_share_cfg(tmp_path: Path, layout: np.ndarray):
    """A rule whose region is most of the map's antigens (the core: 15 of 18), moved to a target."""
    core = _drawn(layout)[:N_CORE]
    return _region_cfg(tmp_path, layout, _grown_hull(core))


def test_a_target_lands_where_stated_in_the_frame_its_region_was_read_in(tmp_path, relaxed) -> None:
    chart, layout = relaxed
    cfg, config = _large_share_cfg(tmp_path, layout)
    moved, pending, picker = _run(chart, layout, cfg, config)
    assert picker.records[0]["selected"] == N_CORE
    ori = picker.frame("t", cfg.moves_to[0].region)  # the one frame
    drawn = moved[:N_CORE] @ ori.matrix + ori.translation
    np.testing.assert_allclose(drawn, np.tile([0.0, 3.0], (N_CORE, 1)), atol=1e-9)


def test_the_old_path_refitted_without_the_movers_and_drifted(tmp_path, relaxed) -> None:
    """Negative control: the path this replaces fitted the frame again with the step's movers left
    out. On a map that is not an exact copy of the previous round's (every real map), a fit over
    the few points that stay is another frame, and the same target stated in it is a different raw
    point: the drift 08 measured (2.42 u on a real map)."""
    from af.map.build import orientation_for

    chart, layout = relaxed
    cfg, config = _large_share_cfg(tmp_path, layout)  # the previous round holds `layout`
    noisy = layout + np.random.default_rng(1).normal(scale=0.3, size=layout.shape)
    picker = RegionPicker(chart, cfg, config, lambda: pytest.fail("no sequence test"), noisy)
    new = picker.frame("t", cfg.moves_to[0].region)
    old = orientation_for(chart, noisy, cfg, config, cfg.clade_scheme, exclude=list(range(N_CORE)))
    assert old is not None
    target = np.array([0.0, 3.0])
    raw_new = (target - new.translation) @ new.matrix.T
    raw_old = (target - old.translation) @ old.matrix.T
    assert np.linalg.norm(raw_new - raw_old) > 0.05  # the control can fail: the paths disagree


def test_every_step_reads_the_same_frame_after_a_step_that_moves_most_points(
    tmp_path, relaxed
) -> None:
    """Step 2's polygon is read in the frame read before step 1, not a fit refitted on the map
    step 1 left: step 1 moves 15 of 18 antigens, so a refit would turn the frame."""
    chart, layout = relaxed
    cfg, config = _large_share_cfg(tmp_path, layout)
    first = cfg.moves_to[0]
    second = dataclasses.replace(
        first,
        name="second",
        region=RegionConfig(_box(np.array([0.0, 3.0]), 0.5), PREVIOUS, ()),
        target=(1.0, 4.0),
    )
    both = dataclasses.replace(cfg, moves_to=(first, second))
    moved, pending, picker = _run(chart, layout, both, config)
    assert [r["selected"] for r in picker.records] == [N_CORE, N_CORE]
    ori = picker.frame("t", first.region)  # the same object at every step
    drawn = moved[:N_CORE] @ ori.matrix + ori.translation
    np.testing.assert_allclose(drawn, np.tile([1.0, 4.0], (N_CORE, 1)), atol=1e-9)


# --- region_legend: the antigens the colour scheme paints as a legend row ----------------------


def _scheme(*rows: tuple[str, str]):
    from types import SimpleNamespace

    return SimpleNamespace(rows=[SimpleNamespace(legend=lg, colour=c) for lg, c in rows])


def _legend_picker(chart, cfg, config, layout, painted):
    scheme = _scheme(("189R", "#03569B"), ("K", "#94fc60"))
    return RegionPicker(
        chart, cfg, config, lambda: pytest.fail("no sequence test"), layout, scheme, painted
    )


def _region_legend_cfg(tmp_path, layout, legend: str):
    core = _drawn(layout)[:N_CORE]
    strays = _drawn(layout)[N_CORE : len(TRUE)]
    box = _grown_hull(np.vstack([core, strays]), grow=1.2)  # core and strays together
    cfg, config = _region_cfg(tmp_path, layout, box)
    reg = dataclasses.replace(cfg.moves_to[0].region, legend=legend)
    move = dataclasses.replace(cfg.moves_to[0], region=reg)
    return dataclasses.replace(cfg, moves_to=(move,)), config


def test_painted_as_reads_the_legend_rows_colour_whatever_its_case(relaxed) -> None:
    chart, layout = relaxed
    painted = ["#03569b"] * 2 + [None] * 14 + ["#94FC60"] * 2
    picker = _legend_picker(chart, None, None, layout, painted)
    ok, record = picker.painted_as("t", "189R")
    assert ok.sum() == 2 and ok[:2].all()
    assert record == {"legend": "189R", "painted_as_legend": 2}
    ok, _ = picker.painted_as("t", "K")
    assert ok.sum() == 2 and ok[-2:].all()


def test_an_unknown_legend_row_is_a_build_error(relaxed) -> None:
    chart, layout = relaxed
    picker = _legend_picker(chart, None, None, layout, [None] * len(TRUE))
    with pytest.raises(BuildError, match="'no such row' is not a legend row of the scheme"):
        picker.painted_as("t", "no such row")


def test_a_region_and_a_legend_select_only_the_painted_points_inside(tmp_path, relaxed) -> None:
    chart, layout = relaxed
    painted: list[str | None] = [None] * N_CORE + ["#03569b"] * len(MOVERS)  # only the strays
    cfg, config = _region_legend_cfg(tmp_path, layout, "189R")
    relax, stress = relaxer_for(chart)
    picker = _legend_picker(chart, cfg, config, layout, painted)
    apply_moves_to(chart, layout, cfg, config, relax, stress, picker)
    (rec,) = picker.records
    assert rec["selected"] == len(MOVERS) and rec["inside_polygon"]["antigens"] > rec["selected"]
    assert rec["predicate"] == {"legend": "189R", "painted_as_legend": len(MOVERS)}
    assert set(rec["designations"]) == set(MOVERS)


def test_a_legend_that_paints_nothing_inside_selects_nothing(tmp_path, relaxed) -> None:
    """Negative control: the same polygon with a legend row none of its points is painted as."""
    chart, layout = relaxed
    painted: list[str | None] = [None] * N_CORE + ["#03569b"] * len(MOVERS)
    cfg, config = _region_legend_cfg(tmp_path, layout, "K")
    relax, stress = relaxer_for(chart)
    picker = _legend_picker(chart, cfg, config, layout, painted)
    with pytest.raises(BuildError, match="selects no points"):
        apply_moves_to(chart, layout, cfg, config, relax, stress, picker)


def test_the_config_reads_region_legend_and_refuses_it_with_sera(tmp_path: Path) -> None:
    text = XY.replace(FRAME_ROW, FRAME_ROW + '  region_legend = "189R"\n')
    config, _ = load_maps_config(write(tmp_path, GOOD + text))
    region = config.maps[0].moves_to[0].region
    assert region is not None and region.legend == "189R"
    sera = XY.replace(FRAME_ROW, FRAME_ROW + '  region_legend = "189R"\n  region_select = "both"\n')
    with pytest.raises(ConfigError, match="a serum has neither"):
        load_maps_config(write(tmp_path, GOOD + sera))
    bad = XY.replace(FRAME_ROW, FRAME_ROW + "  region_legend = 4\n")
    with pytest.raises(ConfigError, match="region_legend must be a legend row's name"):
        load_maps_config(write(tmp_path, GOOD + bad))
