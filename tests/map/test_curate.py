"""Named moves and continuity layouts, with stand-in relaxers (the optimiser has its own tests)."""

import json

import numpy as np
import pytest

from af.map.curate import (
    BlockOffset,
    CurationError,
    MoveOverride,
    MoveToOverride,
    apply_block_offset,
    apply_move,
    apply_moves,
    apply_moves_to,
    continuity_layout,
    match_movers,
    near_cap_flags,
)
from af.map.orient import rotation

BLUE, RED = "#0000ff", "#ff0000"


def no_relax(start: np.ndarray, movable: np.ndarray) -> tuple[np.ndarray, float]:
    """Stand-in: keeps the start; stress = squared distance of every point from the origin."""
    return start.copy(), float(np.nansum(start**2))


def rule(**changes: object) -> MoveOverride:
    base: dict[str, object] = dict(
        name="pull strays in",
        reason="test",
        decided="2026-01-01",
        movers=("STRAY A", "STRAY B"),
        colour_scheme="scheme-1",
        target_colour=BLUE,
        max_stress_rise=1e9,
        max_from_target=0.5,
        min_target_points=3,
    )
    base.update(changes)
    return MoveOverride(**base)  # type: ignore[arg-type]


LAYOUT = np.array(
    [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [10.0, 10.0], [9.0, 9.0], [5.0, 5.0], [np.nan, np.nan]]
)
NAMES = ["IN 1", "IN 2", "IN 3", "STRAY A", "STRAY B", "OTHER", "NOCOORDS"]
PAINTED = [BLUE, BLUE, BLUE, BLUE, BLUE, RED, BLUE]


def test_movers_go_to_median_of_painted_group() -> None:
    result = apply_move(rule(), LAYOUT, NAMES, PAINTED, stress_before=0.0, relax=no_relax)
    assert result.target == (1.0, 0.0)  # median of IN 1-3; movers and NaN rows excluded
    assert result.target_points == 3
    np.testing.assert_allclose(result.layout[[3, 4]], [[1.0, 0.0], [1.0, 0.0]])
    assert result.largest_other_move == 0.0
    report = result.report(rule())
    assert report["movers"] == 2
    assert json.loads(json.dumps(report)) == report  # plain JSON
    assert [c["guard"] for c in json.loads(json.dumps(report["checks"]))] == [
        "stress_rise",
        "from_target",
    ]


def test_mover_must_match_exactly_one() -> None:
    with pytest.raises(CurationError, match="matches 0") as none:
        apply_move(
            rule(movers=("GHOST",)), LAYOUT, NAMES, PAINTED, stress_before=0.0, relax=no_relax
        )
    assert none.value.fields() == {
        "guard": "mover_match",
        "measured": 0,
        "limit": 1,
        "bound": "exact",
    }
    with pytest.raises(CurationError, match="matches 2"):
        apply_move(
            rule(movers=("IN 1",)),
            LAYOUT,
            [*NAMES[:1], "IN 1", *NAMES[2:]],
            PAINTED,
            stress_before=0.0,
            relax=no_relax,
        )


def test_target_group_too_small() -> None:
    with pytest.raises(CurationError, match="need at least 3") as small:
        apply_move(
            rule(target_colour=RED), LAYOUT, NAMES, PAINTED, stress_before=0.0, relax=no_relax
        )
    assert small.value.guard == "target_points" and small.value.bound == "min"
    assert small.value.limit == 3 and small.value.measured < 3


def test_guards() -> None:
    with pytest.raises(CurationError, match="stress rose"):
        apply_move(
            rule(max_stress_rise=0.0), LAYOUT, NAMES, PAINTED, stress_before=0.0, relax=no_relax
        )

    def springs_back(start: np.ndarray, movable: np.ndarray) -> tuple[np.ndarray, float]:
        return LAYOUT.copy(), 0.0

    with pytest.raises(CurationError, match="relaxed back") as back:
        apply_move(rule(), LAYOUT, NAMES, PAINTED, stress_before=0.0, relax=springs_back)
    # The refusal as data, so a report states it without parsing the message.
    fields = back.value.fields()
    assert fields["guard"] == "from_target" and fields["bound"] == "max"
    assert fields["limit"] == rule().max_from_target
    assert isinstance(fields["measured"], float) and fields["measured"] > fields["limit"]


def test_continuity_starts_from_previous_positions() -> None:
    rng = np.random.default_rng(5)
    previous = rng.normal(size=(30, 2)) * [3.0, 1.0]
    # this round: the old points drifted a little and were rotated; two new points appended
    chain = np.vstack(
        [
            (previous + rng.normal(scale=0.3, size=previous.shape)) @ rotation(70.0),
            [[4.0, 4.0], [-4.0, 4.0]],
        ]
    )
    pairs = np.stack([np.arange(30), np.arange(30)], axis=1)
    result = continuity_layout(chain, previous, pairs, stress_chain=100.0, relax=no_relax)
    np.testing.assert_allclose(result.layout[:30], previous)  # identity relax: old points as drawn
    assert result.rmsd_continuity_to_previous == pytest.approx(0.0, abs=1e-9)
    assert result.rmsd_chain_to_previous == pytest.approx(0.3 * np.sqrt(2), rel=0.35)
    report = result.report()
    assert report["common_points"] == 30
    assert set(report) >= {"stress_delta_pct", "rmsd_continuity_to_chain"}


def block_rule(**changes: object) -> BlockOffset:
    base: dict[str, object] = dict(
        name="shift the stray cluster in",
        reason="reviewed at the meeting",
        decided="2026-09-23",
        movers=("STRAY A", "STRAY B"),
        shift=(-9.0, -9.0),
        derived_from="median of the blue group minus the mean of the strays, 22 Sep layout",
        colour_scheme="scheme-1",
        target_colour=BLUE,
        max_stress_rise=1e9,
        settled_within=1.0,
        min_settled=2,
        max_other_move=1e9,
    )
    base.update(changes)
    return BlockOffset(**base)  # type: ignore[arg-type]


def test_block_offset_shifts_the_group_and_keeps_its_shape() -> None:
    result = apply_block_offset(
        block_rule(), LAYOUT, NAMES, PAINTED, stress_before=0.0, relax=no_relax
    )
    # the two movers keep their separation: a block move, not a move to a point
    before = LAYOUT[4] - LAYOUT[3]
    after = result.layout[4] - result.layout[3]
    np.testing.assert_allclose(after, before)
    np.testing.assert_allclose(result.layout[3], LAYOUT[3] + [-9.0, -9.0])
    assert result.settled == 2
    report = result.report(block_rule())
    assert report["shift"] == [-9.0, -9.0]
    assert "derived_from" in report  # the number is round-bound; say where it came from
    assert all(type(v) in (str, int, float, list) for v in report.values())


def test_block_offset_guards() -> None:
    with pytest.raises(CurationError, match="stress rose"):
        apply_block_offset(
            block_rule(max_stress_rise=0.0),
            LAYOUT,
            NAMES,
            PAINTED,
            stress_before=-1000.0,
            relax=no_relax,
        )
    with pytest.raises(CurationError, match="settled within"):
        apply_block_offset(
            block_rule(shift=(0.0, 0.0)),
            LAYOUT,
            NAMES,
            PAINTED,
            stress_before=0.0,
            relax=no_relax,
        )
    with pytest.raises(CurationError, match="matches 0"):
        apply_block_offset(
            block_rule(movers=("GHOST",)),
            LAYOUT,
            NAMES,
            PAINTED,
            stress_before=0.0,
            relax=no_relax,
        )


def test_block_offset_ignores_a_rotation_when_measuring_collateral() -> None:
    """A relax can turn the whole map; unfitted, that reads as every point having moved."""

    def turns_the_map(start: np.ndarray, movable: np.ndarray) -> tuple[np.ndarray, float]:
        return start @ rotation(25.0), 0.0

    result = apply_block_offset(
        block_rule(max_other_move=1e-6, settled_within=1e9),
        LAYOUT,
        NAMES,
        PAINTED,
        stress_before=0.0,
        relax=turns_the_map,
    )
    assert result.largest_other_move < 1e-6  # the rotation is fitted out, not counted as movement
    assert abs(result.rotation_degrees) == pytest.approx(25.0, abs=0.01)


def target_rule(**changes: object) -> BlockOffset:
    return block_rule(shift=None, derived_from=None, to="target-median", **changes)


def test_a_target_block_lands_its_median_on_the_target_median() -> None:
    """Sarah, 7 Oct 2026: the shift comes from the layout, so the block lands on its target."""
    result = apply_block_offset(
        target_rule(), LAYOUT, NAMES, PAINTED, stress_before=0.0, relax=no_relax
    )
    # target = median of IN 1-3 = (1, 0); movers' median = (9.5, 9.5)
    np.testing.assert_allclose(result.shift, (-8.5, -9.5))
    np.testing.assert_allclose(np.median(result.layout[[3, 4]], axis=0), (1.0, 0.0))
    np.testing.assert_allclose(result.layout[4] - result.layout[3], LAYOUT[4] - LAYOUT[3])
    report = result.report(target_rule())
    assert report["shift"] == [-8.5, -9.5] and report["to"] == "target-median"
    assert "derived_from" not in report  # nothing round-bound to explain


def test_a_target_block_survives_a_re_layout_a_fixed_offset_does_not() -> None:
    """The same map turned and moved (a from-scratch re-layout): the fixed offset, derived on
    the old layout, sends the block elsewhere; the target still lands it."""
    moved = LAYOUT @ rotation(120.0) + np.array([30.0, -4.0])
    fixed = block_rule(shift=(-8.5, -9.5), derived_from="the old layout")
    with pytest.raises(CurationError, match="settled within"):
        apply_block_offset(fixed, moved, NAMES, PAINTED, stress_before=0.0, relax=no_relax)
    result = apply_block_offset(
        target_rule(), moved, NAMES, PAINTED, stress_before=0.0, relax=no_relax
    )
    assert result.settled == 2


def test_a_block_is_a_fixed_shift_or_a_target_never_both() -> None:
    with pytest.raises(ValueError, match="computes the shift"):
        block_rule(to="target-median")  # still has shift and derived_from
    with pytest.raises(ValueError, match="needs shift and derived_from"):
        block_rule(shift=None)
    with pytest.raises(ValueError, match="to must be"):
        block_rule(shift=None, derived_from=None, to="somewhere")


def relax_movers_back(by: float):
    """Stand-in relax that leaves the two movers (rows 3, 4) ``by`` units from where they start."""

    def relax(start: np.ndarray, movable: np.ndarray) -> tuple[np.ndarray, float]:
        out = start.copy()
        out[[3, 4], 0] += by
        return out, float(np.nansum(out**2))

    return relax


@pytest.mark.parametrize(
    ("back", "applied", "flagged"),
    [
        (0.49, True, True),
        (0.476, True, True),
        (0.47, True, False),
        (0.51, False, True),
        (0.6, False, False),
    ],
)
def test_a_move_within_5_percent_of_a_cap_is_flagged_applied_or_refused(
    back: float, applied: bool, flagged: bool
) -> None:
    """The cap is 0.5 u from the target: 0.475-0.525 is near it, on either side."""
    relax = relax_movers_back(back)
    try:
        result = apply_move(rule(), LAYOUT, NAMES, PAINTED, stress_before=0.0, relax=relax)
        checks, done = result.checks, True
    except CurationError as exc:
        checks, done = exc.checks, False
        assert exc.fields()["checks"] == [c.fields() for c in checks]
    assert done is applied
    flags = near_cap_flags("move", "pull strays in", done, checks)
    if flagged:
        state = "applied" if applied else "refused"
        assert flags == [
            f"move 'pull strays in' {state} within 5% of its from_target cap: "
            f"{back:.4f} against 0.5"
        ]
    else:
        assert flags == []
    # the measured value always sits beside its cap in the record
    (target,) = [c for c in checks if c.guard == "from_target"]
    assert (round(target.measured, 4), target.limit) == (back, 0.5)


def test_a_check_before_the_relax_carries_no_guard_list() -> None:
    with pytest.raises(CurationError) as none:
        apply_move(
            rule(movers=("NOBODY",)), LAYOUT, NAMES, PAINTED, stress_before=0.0, relax=no_relax
        )
    assert none.value.checks == () and "checks" not in none.value.fields()


def test_a_block_records_every_guard_and_flags_one_near_its_cap() -> None:
    result = apply_block_offset(
        block_rule(min_settled=2), LAYOUT, NAMES, PAINTED,
        stress_before=0.0, relax=no_relax,
    )  # fmt: skip
    assert [c.guard for c in result.checks] == ["stress_rise", "settled", "other_move"]
    assert json.loads(json.dumps(result.report(block_rule())["checks"]))[1] == {
        "guard": "settled", "measured": 2, "limit": 2, "bound": "min", "near_cap": True,
    }  # fmt: skip
    # both movers settled, against a minimum of 2: on the cap, so flagged; the others are far
    flags = near_cap_flags("block", "b", True, result.checks)
    assert flags == ["block 'b' applied within 5% of its settled cap: 2.0000 against 2"]


def test_a_block_aimed_at_a_place_counts_movers_that_stayed_where_they_were_put() -> None:
    """settled_against = "start" (Sarah, Q284 b): a group moved whole has no other points of its
    colour to aim at; settled counts the movers still where the shift put them after the relax,
    and a relax that pulls them back is refused."""
    whole = block_rule(target_colour="", settled_against="start", shift=(-4.0, 3.0))
    painted = [BLUE, BLUE, BLUE, RED, RED, BLUE, BLUE]  # no other point has the movers' colour
    with pytest.raises(CurationError, match="no points painted"):  # the legend guard, as before
        apply_block_offset(block_rule(target_colour=RED), LAYOUT, NAMES, painted,
                           stress_before=0.0, relax=no_relax)  # fmt: skip
    kept = apply_block_offset(whole, LAYOUT, NAMES, painted, stress_before=0.0, relax=no_relax)
    assert kept.settled == 2 and kept.report(whole)["settled_against"] == "start"

    def drift_back(start: np.ndarray, movable: np.ndarray) -> tuple[np.ndarray, float]:
        out = start.copy()
        out[[3, 4]] = LAYOUT[[3, 4]]  # the relax returns the movers to where they were
        return out, 0.0

    with pytest.raises(CurationError, match="0 of 2 movers settled"):
        apply_block_offset(whole, LAYOUT, NAMES, painted, stress_before=0.0, relax=drift_back)
    with pytest.raises(ValueError, match="needs a fixed shift"):
        block_rule(settled_against="start", shift=None, derived_from=None, to="target-median")


# --- the lists: a map's moves and moves_to, in order (af.map.build hands its rules over here) ---


def test_a_moves_list_runs_in_order_flags_a_refusal_and_carries_on() -> None:
    refused = rule(name="too far", movers=("OTHER",), target_colour=RED, min_target_points=3)
    out = apply_moves([refused, rule()], LAYOUT, NAMES, PAINTED, stress_before=0.0, relax=no_relax)
    assert [r["override"] for r in out.reports] == ["too far", "pull strays in"]
    assert [r["applied"] for r in out.reports] == [False, True]
    assert out.reports[0]["guard"] == "target_points"
    assert out.flags[0] == f"move 'too far': 0 points painted {RED} by scheme-1, need at least 3"
    np.testing.assert_allclose(out.layout[[3, 4]], [[1.0, 0.0], [1.0, 0.0]])


def test_a_move_that_changes_nothing_is_flagged_and_marked() -> None:
    at_target = LAYOUT.copy()
    at_target[[3, 4]] = [1.0, 0.0]
    out = apply_moves([rule()], at_target, NAMES, PAINTED, stress_before=0.0, relax=no_relax)
    assert out.reports[0]["no_op"] is True
    assert out.flags == ["move 'pull strays in' changed nothing (furthest mover 0.0000 u)"]


def test_an_empty_moves_list_changes_nothing() -> None:
    out = apply_moves([], LAYOUT, NAMES, PAINTED, stress_before=0.0, relax=no_relax)
    assert out.layout is LAYOUT and out.flags == [] and out.reports == []


def _to(**changes: object) -> MoveToOverride:
    base: dict[str, object] = dict(name="put", reason="test", decided="2026-01-01",
                                   movers=("STRAY A",), max_stress_rise=1e9,
                                   max_from_target=0.5, relax=False)  # fmt: skip
    base.update(changes)
    return MoveToOverride(**base)  # type: ignore[arg-type]


def _stress(layout: np.ndarray) -> float:
    return float(np.nansum(layout**2))


def test_moves_to_asks_for_each_target_from_the_layout_the_rule_before_left() -> None:
    seen: list[tuple[int, list[int], float]] = []

    def targets_for(k: int, rows, layout: np.ndarray) -> np.ndarray:
        seen.append((k, list(rows), float(layout[3, 0])))
        return np.array([[3.0 + k, 3.0]])

    out, results = apply_moves_to(
        [_to(), _to(name="again")], LAYOUT, NAMES, targets_for=targets_for, stress=_stress,
        relax=no_relax,
    )  # fmt: skip
    assert seen == [(0, [3], 10.0), (1, [3], 3.0)]
    np.testing.assert_allclose(out[3], [4.0, 3.0])
    assert [r.rows for r in results] == [(3,), (3,)]


@pytest.mark.parametrize(
    ("kwargs", "movers", "message"),
    [
        (dict(moved_by_moves={"STRAY A"}), ("STRAY A",), "'STRAY A' is also moved by a moves rule"),
        ({}, ("GHOST",), "mover 'GHOST' matches 0 points"),
        ({}, ("STRAY A", "STRAY A"), "a mover is listed twice"),
    ],
)
def test_moves_to_checks_its_movers_before_asking_for_targets(kwargs, movers, message) -> None:
    def targets_for(k: int, rows, layout: np.ndarray) -> np.ndarray:
        raise AssertionError("asked for targets of a rule that should have been refused")

    with pytest.raises(CurationError, match=message):
        apply_moves_to(
            [_to(movers=movers)], LAYOUT, NAMES, targets_for=targets_for, stress=_stress,
            relax=no_relax, **kwargs,
        )  # fmt: skip


def test_a_moves_rule_still_refuses_a_serum_by_name() -> None:
    """moves_to may move sera (Q477); the rules that take antigens alone still say so."""
    with pytest.raises(CurationError, match="'SERUM X' is a serum; moves moves antigens only"):
        match_movers("move", "r", ("SERUM X",), NAMES, sera={"SERUM X"})


def test_moves_to_records_each_movers_kind() -> None:
    """With n_antigens given, every mover's row is reported as an antigen or a serum."""
    results = apply_moves_to(
        [_to(movers=("IN 1", "STRAY B"))], LAYOUT, NAMES,
        targets_for=lambda k, rows, layout: np.zeros((len(rows), 2)),
        stress=_stress, relax=no_relax, n_antigens=4,
    )[1]  # fmt: skip
    assert results[0].mover_kinds == ("antigen", "serum")


def test_one_matcher_for_both_kinds_names_the_kind() -> None:
    assert match_movers("move", "r", ("STRAY B", "IN 1"), NAMES) == [4, 0]
    with pytest.raises(CurationError, match="^move 'r': mover 'GHOST' matches 0 points$"):
        match_movers("move", "r", ("GHOST",), NAMES)
    with pytest.raises(CurationError, match="^move_to 'r': no movers$"):
        match_movers("move_to", "r", (), NAMES)
