"""An explore arm's merge: production's own merge, with what it merged recorded and checked
before a relax is paid for."""

import dataclasses

import pytest

from af.explore.merge import (
    ExploreError,
    check_one_layer_per_table,
    effective_configs,
    merge_arm,
    timed_merges,
)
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


def _variant(tmp_path, text):
    path = tmp_path / "v" / "variant.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_a_merged_arm_records_what_it_merged(base, tmp_path):
    result = overlay(base, _variant(tmp_path, ""))
    base_path, _ = effective_configs(result, tmp_path / "work")
    arm = merge_arm("base", base_path, tmp_path / "work" / "base", tmp_path / "store")
    assert arm.record["n_tables"] == 4
    assert arm.record["layers"] == 4  # one layer per merged table
    assert arm.record["points"] == arm.record["antigens"] + arm.record["sera"]
    assert arm.record["antigens"] >= 6  # the shared reference antigens at least
    assert arm.cpu_seconds >= 0
    check_one_layer_per_table(arm)


def test_a_layer_count_that_does_not_match_the_tables_is_refused(base, tmp_path):
    result = overlay(base, _variant(tmp_path, ""))
    base_path, _ = effective_configs(result, tmp_path / "work")
    arm = merge_arm("base", base_path, tmp_path / "work" / "base", tmp_path / "store")
    wrong = dataclasses.replace(arm, record={**arm.record, "layers": arm.record["layers"] - 1})
    with pytest.raises(ExploreError, match="expected one layer per table"):
        check_one_layer_per_table(wrong)


def test_a_window_variant_merges_fewer_tables_and_the_comparison_says_so(base, tmp_path):
    """The synthetic tables are dated 2021-01 onwards, one a month."""
    variant = _variant(tmp_path, '[tables]\ndate_from = "2021-03-01"\n')
    result = overlay(base, variant)
    base_arm, var_arm, cmp = timed_merges(result, tmp_path / "work", tmp_path / "store")
    assert base_arm.record["n_tables"] == 4
    assert var_arm.record["n_tables"] < base_arm.record["n_tables"]
    assert cmp["same_tables"] is False
    assert cmp["tables_only_base"]  # named, not just counted
    assert cmp["tables_only_variant"] == []
    assert cmp["n_tables"] == {"base": 4, "variant": var_arm.record["n_tables"]}


def test_an_empty_variant_merges_exactly_what_the_base_merges(base, tmp_path):
    """The control arm. If this ever differs, every variant number is suspect."""
    result = overlay(base, _variant(tmp_path, ""))
    base_arm, var_arm, cmp = timed_merges(result, tmp_path / "work", tmp_path / "store")
    assert cmp["same_tables"] is True
    assert cmp["tables_only_base"] == [] and cmp["tables_only_variant"] == []
    assert base_arm.record["points"] == var_arm.record["points"]
    assert cmp["points_changed"] is False
    assert base_arm.record == var_arm.record


def test_a_stepped_chain_is_refused(base, tmp_path):
    variant = _variant(tmp_path, "[options]\nmerge_all = false\nincremental_starts = 2\n")
    result = overlay(base, variant)
    with pytest.raises(ExploreError, match="merge_all"):
        timed_merges(result, tmp_path / "work", tmp_path / "store")


def test_both_arms_configs_are_written_under_the_work_area_only(base, tmp_path):
    """Nothing an explore run writes goes near the data repo (it is read-only to explore)."""
    before = sorted(p.name for p in base.parent.iterdir())
    result = overlay(base, _variant(tmp_path, "[options]\nscratch_starts = 3\n"))
    work = tmp_path / "work"
    base_path, variant_path = effective_configs(result, work)
    assert work in base_path.parents and work in variant_path.parents
    assert sorted(p.name for p in base.parent.iterdir()) == before


def test_rows_both_arms_hold_but_cannot_pair_are_counted(base, tmp_path):
    """On real data a few antigens share an identity key with others, so the pairing refuses
    them: 2 of 13,075 on the vidrl h1pdm map, one key shared by 8. They are neither paired nor
    unique to an arm, so without this count a reader is left to find the missing rows."""
    from af.explore.merge import compare_tables

    result = overlay(base, _variant(tmp_path, ""))
    base_arm, var_arm, _ = timed_merges(result, tmp_path / "work", tmp_path / "store")
    tbl = compare_tables(base_arm, var_arm)
    # the synthetic tables have distinct designations, so nothing is ambiguous here
    assert tbl["antigens_unpairable"] == 0
    assert tbl["sera_unpairable"] == 0
    # and the three counts account for every row of the base arm
    assert (
        tbl["antigens_paired"] + tbl["antigen_rows_only_base"]["count"] + tbl["antigens_unpairable"]
        == base_arm.record["antigens"]
    )
