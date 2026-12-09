"""Each arm's map, and the comparison between the arms.

The control running through all of this: an empty variant must give the base's map back exactly,
because the optimiser is deterministic when seeded. Every other test here is only readable
because that one holds.
"""

import copy
import dataclasses

import numpy as np
import pytest

from af.chart.model import Projection
from af.explore.maps import (
    FAR,
    THRESHOLD,
    column_base_changes,
    compare_maps,
    map_arm,
    paired_layouts,
    read_seed_map,
)
from af.explore.merge import ExploreError, timed_merges
from af.explore.overlay import overlay

from ..chain.sera_markers import write_markers
from ..chain.synthetic import make_tables

GROUP = "h9-hi-example-lab"

BASE = """\
name = "h9-hi-example-lab"
seed = 1
[tables]
directory = "tables"
group = "h9-hi-example-lab"
[options]
minimum_column_basis = "none"
merge_all = true
scratch_starts = 2
"""


@pytest.fixture
def base(tmp_path):
    pytest.importorskip("af.map.optimise")
    write_markers(tmp_path / "data" / "rules" / "sera" / "non_ferret_markers.tsv")
    path = tmp_path / "data" / "chains" / "examplelab" / GROUP / "merged.toml"
    path.parent.mkdir(parents=True)
    path.write_text(BASE)
    make_tables(path.parent / "tables", GROUP, n_tables=4)
    return path


def _variant(tmp_path, text, name="variant.toml"):
    path = tmp_path / "v" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _arms(base, tmp_path, variant_text="", work="work"):
    result = overlay(base, _variant(tmp_path, variant_text))
    return timed_merges(result, tmp_path / work, tmp_path / "store")


def _seed_map(arm):
    """A stand-in for the published map: this arm's own problem, solved from scratch once.

    A real explore run seeds from the production `.ace`; here the seed is made the same way the
    production map was (a scratch search), so the test exercises the same path without needing
    a real chart. The chart is copied, because a seed map is an input and an arm's chart is not.
    """
    from af.map.optimise import MapProblem, relax

    chart = copy.deepcopy(arm.merged.chart)
    arrays = arm.merged.arrays
    problem = MapProblem(
        titre_value=arrays["titre_value"],
        titre_type=arrays["titre_type"],
        column_bases=np.asarray(arrays["column_bases"], float),
        disconnected=np.asarray(arrays["disconnected"], bool),
        dodgy_is_regular=bool(arrays.get("dodgy_is_regular", False)),
    )
    result = relax(problem, n_starts=2, seed=7, threads=1)
    chart.projections = [
        Projection(
            layout=np.asarray(result.projections[0].layout, float),
            stress=float(result.projections[0].stress),
        )
    ]
    return chart


# ----------------------------------------------------------------------
# the control


def test_an_empty_variant_gives_the_base_map_back_exactly(base, tmp_path):
    """The null case. If this fails, no number any other variant produces means anything."""
    base_arm, var_arm, _ = _arms(base, tmp_path)
    seed = _seed_map(base_arm)
    b = map_arm(base_arm, seed, starts=1, seed=3, threads=1)
    v = map_arm(var_arm, seed, starts=1, seed=3, threads=1)
    cmp = compare_maps(base_arm, var_arm, b, v)
    assert cmp["stress_change"] == 0.0
    assert cmp["procrustes_rmsd"] < 1e-9
    assert cmp[f"moved_gt_{THRESHOLD:g}"] == 0
    assert cmp[f"moved_gt_{FAR:g}"] == 0
    assert column_base_changes(base_arm, var_arm)["sera_changed"] == 0


def test_an_arm_seeded_from_a_solved_map_stays_on_it(base, tmp_path):
    """Seeding from a map already minimised for this very problem must not move it.

    This is what makes the control a floor rather than a number: the arm's distance from its
    seed is the optimiser's own residual, and it is reported on every run.
    """
    base_arm, _, _ = _arms(base, tmp_path)
    seed = _seed_map(base_arm)
    mapped = map_arm(base_arm, seed, starts=1, seed=3, threads=1)
    assert mapped.rmsd_to_seed < 0.01
    assert mapped.placement == "seeded"
    assert mapped.seeded_points == mapped.points
    assert mapped.seed_stress_is_comparable


def test_the_seed_stress_is_flagged_when_a_point_was_not_seeded(base, tmp_path):
    """A point the seed map does not place has no coordinates, so the seed's stress on this
    arm's problem is not a before/after number, and the page must not print it as one."""
    base_arm, _, _ = _arms(base, tmp_path)
    seed = _seed_map(base_arm)
    seed.projections[0].layout[0] = np.nan  # one point the seed map does not place
    mapped = map_arm(base_arm, seed, starts=1, seed=3, threads=1)
    assert mapped.seeded_points == mapped.points - 1
    assert not mapped.seed_stress_is_comparable
    assert mapped.to_json()["unseeded_points"] == 1


# ----------------------------------------------------------------------
# pairing


def test_points_are_paired_by_name_not_by_index(base, tmp_path):
    """Design rule 2. A variant that drops rows shifts every index after them; the comparison
    must still put each virus against itself, so the rows that did not change show no movement."""
    dropped = """\
[[select.remove]]
what = "antigens"
reason = "explore: a row removed so the indices after it shift"
name = "TEST-101"
"""
    base_arm, var_arm, _ = _arms(base, tmp_path, dropped)
    assert var_arm.record["antigens"] == base_arm.record["antigens"] - 1
    seed = _seed_map(base_arm)
    b = map_arm(base_arm, seed, starts=1, seed=3, threads=1)
    v = map_arm(var_arm, seed, starts=1, seed=3, threads=1)
    paired = paired_layouts(base_arm, var_arm, b, v)
    assert len(paired.names) == base_arm.record["points"] - 1
    assert "TEST-101" not in paired.names
    # index-paired rows would be offset by one after the removal and move wholesale
    assert compare_maps(base_arm, var_arm, b, v)[f"moved_gt_{FAR:g}"] < len(paired.names) // 2


def test_antigens_and_sera_are_told_apart_in_the_pairing(base, tmp_path):
    base_arm, var_arm, _ = _arms(base, tmp_path)
    seed = _seed_map(base_arm)
    b = map_arm(base_arm, seed, starts=1, seed=3, threads=1)
    paired = paired_layouts(base_arm, var_arm, b, b)
    assert paired.is_serum.sum() == base_arm.record["sera"]
    assert (~paired.is_serum).sum() == base_arm.record["antigens"]
    assert all(
        n.startswith("SERUM ") for n, s in zip(paired.names, paired.is_serum, strict=True) if s
    )


def test_two_arms_that_share_almost_nothing_are_refused(base, tmp_path):
    """Better no comparison than a fit on three points presented as a map comparison."""
    base_arm, var_arm, _ = _arms(base, tmp_path)
    seed = _seed_map(base_arm)
    b = map_arm(base_arm, seed, starts=1, seed=3, threads=1)
    chart = copy.deepcopy(var_arm.merged.chart)
    for i, antigen in enumerate(chart.antigens):
        antigen.name = f"NOTHING-IN-COMMON-{i}"
    for i, serum in enumerate(chart.sera):
        serum.name = f"NOTHING-IN-COMMON-{i}"
        serum.serum_id = f"X{i:03d}"
    stranger = dataclasses.replace(var_arm, merged=dataclasses.replace(var_arm.merged, chart=chart))
    with pytest.raises(ExploreError, match="too few to fit"):
        paired_layouts(base_arm, stranger, b, b)


def test_an_arm_sharing_no_point_with_the_seed_map_is_refused(base, tmp_path):
    base_arm, _, _ = _arms(base, tmp_path)
    seed = _seed_map(base_arm)
    for i, antigen in enumerate(seed.antigens):
        antigen.name = f"ANOTHER-DATASET-{i}"
    for i, serum in enumerate(seed.sera):
        serum.name = f"ANOTHER-DATASET-{i}"
        serum.serum_id = f"Z{i:03d}"
    with pytest.raises(ExploreError, match="shares no point with the seed map"):
        map_arm(base_arm, seed, starts=1, seed=3, threads=1)


def test_a_seed_map_without_a_projection_is_refused(base, tmp_path):
    base_arm, _, _ = _arms(base, tmp_path)
    chart = copy.deepcopy(base_arm.merged.chart)
    path = tmp_path / "seed.ace"
    from af.chart.ace import write_chart

    write_chart(chart, path)
    with pytest.raises(ExploreError, match="no projection to seed from"):
        read_seed_map(path)


# ----------------------------------------------------------------------
# what the comparison reports


def test_a_column_basis_change_is_reported_per_serum_by_name(base, tmp_path):
    """Column bases decide every distance, so a variant that moves them is read first and by
    name — and `lower` is a variant whose answer is known before it runs: every serum, exactly
    the stated amount."""
    lower = """\
[[adjust_column_bases]]
rule = "lower"
by = 1.0
reason = "explore: a change whose size is known in advance"
decided = "test"
"""
    base_arm, var_arm, _ = _arms(base, tmp_path, lower)
    changes = column_base_changes(base_arm, var_arm)
    assert changes["sera_changed"] == changes["sera_paired"] == base_arm.record["sera"]
    for row in changes["changes"]:
        assert row["change"] == pytest.approx(-1.0)
        assert row["serum"]  # named, never a bare count


def test_the_comparison_reports_movers_by_name_with_distances(base, tmp_path):
    lower = """\
[[adjust_column_bases]]
rule = "lower"
by = 1.0
reason = "explore: a change that must move the map"
decided = "test"
"""
    base_arm, var_arm, _ = _arms(base, tmp_path, lower)
    seed = _seed_map(base_arm)
    b = map_arm(base_arm, seed, starts=1, seed=3, threads=1)
    v = map_arm(var_arm, seed, starts=1, seed=3, threads=1)
    cmp = compare_maps(base_arm, var_arm, b, v)
    assert cmp["procrustes_rmsd"] > b.rmsd_to_seed  # above the control's own movement
    assert cmp["above_control"] is True
    assert cmp["top_movers"], "movers must be named, not only counted"
    assert all(m["name"] and m["distance"] >= 0 for m in cmp["top_movers"])
    # sorted largest first, and the largest agrees with the reported maximum
    distances = [m["distance"] for m in cmp["top_movers"]]
    assert distances == sorted(distances, reverse=True)
    assert cmp["largest_move"] == pytest.approx(distances[0], abs=1e-3)


def test_the_control_floor_is_reported_with_every_comparison(base, tmp_path):
    """The number the page prints beside the variant's: without it no RMSD can be read."""
    base_arm, var_arm, _ = _arms(base, tmp_path)
    seed = _seed_map(base_arm)
    b = map_arm(base_arm, seed, starts=1, seed=3, threads=1)
    v = map_arm(var_arm, seed, starts=1, seed=3, threads=1)
    cmp = compare_maps(base_arm, var_arm, b, v)
    assert cmp["control_rmsd_to_seed_map"] == b.rmsd_to_seed
    assert cmp["variant_rmsd_to_seed_map"] == v.rmsd_to_seed
    assert cmp["above_control"] is False  # an empty variant cannot beat the control


def test_the_rmedsd_is_reported_beside_the_rmsd(base, tmp_path):
    base_arm, var_arm, _ = _arms(base, tmp_path)
    seed = _seed_map(base_arm)
    b = map_arm(base_arm, seed, starts=1, seed=3, threads=1)
    cmp = compare_maps(base_arm, var_arm, b, b)
    assert cmp["procrustes_rmedsd"] == pytest.approx(0.0, abs=1e-9)
    assert cmp["common_points"] == base_arm.record["points"]
    assert cmp["points_without_distance"] == 0


def test_a_scratch_arm_follows_the_chain_options_not_its_own(base, tmp_path):
    """A chain relaxes its scratch starts rough and refines the best few; a scratch arm that
    ran every start fine would be performing a search no chain performs, so promoting the
    variant would not give the answer explore showed."""
    base_arm, _, _ = _arms(base, tmp_path)
    seed = _seed_map(base_arm)
    assert base_arm.cfg.options.scratch_precision == "rough"  # production's default
    mapped = map_arm(base_arm, seed, starts=2, seed=3, threads=1, scratch=True)
    assert mapped.placement == "scratch rough+refine"
    assert mapped.seeded_points == 0


def test_a_chain_that_asks_for_fine_scratch_starts_gets_them(base, tmp_path):
    """The option is the chain's to state, and a variant may change it like any other key."""
    base_arm, var_arm, _ = _arms(base, tmp_path, '[options]\nscratch_precision = "fine"\n')
    seed = _seed_map(base_arm)
    assert var_arm.cfg.options.scratch_precision == "fine"
    mapped = map_arm(var_arm, seed, starts=1, seed=3, threads=1, scratch=True)
    assert mapped.placement == "scratch"
