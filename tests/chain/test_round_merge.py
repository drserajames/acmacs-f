"""Round merge (af.chain.roundmerge): an optional previous map plus an explicit, ordered list of
store tables (repeats allowed), merged at once and relaxed, published as one variant.

Synthetic store tables and a previous map made by a chain of the first two, respelled as another
program might spell them. Invented names only (acmacs-f is public).
"""

import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from af.chain.config import ChainConfig, ChainConfigError, MapOptions
from af.chain.engine import BRIDGE_RECORD, CHOSEN, run_chain
from af.chain.roundmerge import (
    MODE,
    acceptance,
    load_round_config,
    main,
    run_round_merge,
)
from af.chain.tables import tables_from_store
from af.chart.ace import read_chart, write_chart
from af.chart.merge import MergeOptions, MergeType, merge_many
from af.store.store import Store
from af.store.work import Work
from af.tables.model import Serum

from .sera_markers import write_markers
from .stub_optimiser import StubOptimiser
from .test_tables import DATASET, make_table, publish

GROUP = DATASET.split("/")[1]
PREFIX = "TESTLAB"  # a lab code the previous map writes in front of serum ids, the store does not
OPTS = MapOptions(scratch_starts=4, incremental_starts=3, grid_test=False)


def tid(k: int) -> str:
    return f"{GROUP}-2021{k + 1:02d}15"


@pytest.fixture
def area(tmp_path):
    """Five published tables, a work area, the markers file, and a previous map of the first two
    tables whose serum ids carry a lab code and whose passages lack their harvest dates."""
    publish(tmp_path / "store", [make_table(k) for k in range(5)])
    Work.create(tmp_path / "work")
    write_markers(tmp_path / "rules" / "sera" / "non_ferret_markers.tsv")
    _, refs = tables_from_store(tmp_path / "store", DATASET, tmp_path / "pre-inputs", set())
    run_chain(ChainConfig("pre", refs[:2], OPTS, seed=1), tmp_path / "pre", StubOptimiser())
    previous = read_chart(tmp_path / "pre" / "pre" / "steps" / "0001" / CHOSEN)
    for s in previous.sera:
        s.serum_id = f"{PREFIX} {s.serum_id}"
    for a in previous.antigens:
        a.passage = re.sub(r"\s*\(\d{4}-\d{2}-\d{2}\)$", "", a.passage)
    write_chart(previous, tmp_path / "previous.ace")
    run = tmp_path / "run.toml"
    run.write_text(
        f'optimiser = "stub"\npublish = true\n[paths]\nstore = "{tmp_path / "store"}"\n'
        f'work = "{tmp_path / "work"}"\n[runner]\nkind = "local"\n'
    )
    return SimpleNamespace(root=tmp_path, previous=tmp_path / "previous.ace", run=run)


def write_round(
    a, variant, shape, sources, expected, *, previous=True, bridge=True, extra="", table_lines=""
):
    path = a.root / "chains" / DATASET / f"{variant}.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = f'name = "{variant}"\nseed = 3\nshape = "{shape}"\n'
    if previous:
        text += f'previous = "{a.previous}"\n'
    text += f'[tables]\ndataset = "{DATASET}"\nsources = {json.dumps(sources)}\n' + table_lines
    text += '[options]\nstarts = 3\nminimum_column_basis = "none"\ngrid_test = false\n' + extra
    text += f"[acceptance]\nexpected_sources = {expected}\n"
    if previous:
        text += f"[previous_chart]\nbridge = {'true' if bridge else 'false'}\n"
        if bridge:
            text += f'drop_serum_id_prefix = "{PREFIX}"\n'
    path.write_text(text)
    return path


def load(a, path):
    return load_round_config(path, a.root / "inputs", a.root / "store")


def run(a, path, root="out"):
    return run_round_merge(load(a, path), a.root / root, optimiser=StubOptimiser())


# the previous map holds tables 0 and 1; the list re-merges table 1 and repeats table 2
REPEATING = [tid(1), tid(2), tid(3), tid(2)]


# ----------------------------------------------------------------------
# (a) the three shapes, end to end, published


@pytest.mark.parametrize(
    "shape, sources, expected, previous",
    [
        ("tables-scratch", [tid(0), tid(1), tid(2), tid(1)], 4, False),
        ("previous-incremental", REPEATING, 6, True),
        ("previous-simple", [tid(2), tid(3)], 4, True),
    ],
)
def test_each_shape_runs_and_publishes(area, shape, sources, expected, previous):
    path = write_round(area, f"round-{shape}", shape, sources, expected, previous=previous)
    assert main([str(path), str(area.run)]) == 0
    store = Store.open(area.root / "store")
    ref = store.current("chains", f"{DATASET}/round-{shape}")
    doc = json.loads((store.resolve(ref) / "chain.json").read_text())
    assert doc["mode"] == MODE and doc["complete"]
    assert doc["config"]["shape"] == shape
    assert [t["table_id"] for t in doc["config"]["tables"]] == sources
    assert doc["acceptance"]["passed"] and doc["acceptance"]["sources"] == expected
    assert len(doc["steps"]) == (2 if previous else 1)
    assert doc["config"]["first_map"] == (str(area.previous) if previous else None)
    last_dir = store.resolve(ref) / doc["steps"][-1]["directory"]
    last = json.loads((last_dir / "step.json").read_text())
    relax = "incremental" if shape == "previous-incremental" else "scratch"
    assert last["chosen"] == relax and len(last["start_stresses"][relax]) == 3
    assert last["round_merge"]["merge"] == ("incremental" if relax == "incremental" else "simple")
    assert "round merge" in (store.resolve(ref) / "review" / "index.html").read_text()
    provenance = json.loads((store.resolve(ref) / "PROVENANCE.json").read_text())
    assert provenance["parameters"]["tables"] == sources  # in order, the repeat kept
    launch = provenance["launch"]  # what launched it, so the store keeps its scripts' record
    assert launch["launcher"] == "af.chain.roundmerge"
    assert launch["run_config"]["text"] == area.run.read_text()


def test_an_unchanged_round_reruns_nothing(area):
    path = write_round(area, "round-pi", "previous-incremental", REPEATING, 6)
    assert [r.reused for r in run(area, path)] == [False, False]
    assert [r.reused for r in run(area, path)] == [True, True]


# ----------------------------------------------------------------------
# (b) acceptance: the merged sources are the configured list, in order, repeats included


def test_the_merged_sources_are_the_list_in_order_with_its_repeats(area):
    path = write_round(area, "round-pi", "previous-incremental", REPEATING, 6)
    results = run(area, path)
    acc = results[-1].record["acceptance"]
    assert acc["passed"] and acc["problems"] == [] and acc["differing"] == []
    assert acc["previous_sources"] == 2 and acc["listed"] == 4 and acc["layers"] == 6
    assert acc["repeats"] == {tid(2): 2}
    merged = read_chart(results[-1].directory / "merge.ace")
    dates = [s["D"] for s in merged.info["S"]]
    assert dates == ["20210115", "20210215", "20210215", "20210315", "20210415", "20210315"]


def test_a_listed_id_the_store_lacks_is_fatal_and_named(area):
    missing = f"{GROUP}-20211215"
    path = write_round(area, "round-pi", "previous-incremental", [tid(2), missing, "nope"], 5)
    with pytest.raises(ChainConfigError, match=f"2 of 3 listed table ids.*{missing}, nope"):
        load(area, path)


def test_a_source_count_other_than_the_expected_is_refused_before_running(area):
    path = write_round(area, "round-pi", "previous-incremental", REPEATING, 5)
    with pytest.raises(ChainConfigError, match="expected_sources = 5.*would have 6"):
        load(area, path)


def test_acceptance_lists_every_source_out_of_place():
    tables = [_chart(d) for d in ("20210115", "20210215", "20210315")]
    merged, _ = merge_many(tables, MergeOptions(merge_type=MergeType.SIMPLE))
    ok = acceptance(merged, None, tables, ["a", "b", "c"], 3)
    assert ok["passed"]
    swapped = acceptance(merged, None, [tables[1], tables[0], tables[2]], ["b", "a", "c"], 3)
    assert not swapped["passed"]
    assert [d["position"] for d in swapped["differing"]] == [0, 1]
    assert not acceptance(merged, None, tables, ["a", "b", "c"], 4)["passed"]


def _chart(date):
    from af.chart.model import Antigen, Chart, Serum, Titres, empty_table
    from af.chart.titre import Titre

    table = empty_table(2, 1)
    table[0][0], table[1][0] = Titre.parse("40"), Titre.parse("160")
    return Chart(
        {"V": "A(H9N2)", "A": "HI", "l": "TEST", "D": date},
        [Antigen(name="TEST-A", passage="E1"), Antigen(name=f"TEST-{date}", passage="E1")],
        [Serum(name="TEST-S", serum_id="S1", passage="E1")],
        Titres(table),
    )


# ----------------------------------------------------------------------
# (c) the bridged previous map's points keep their identities


def test_the_bridged_previous_points_are_the_store_points(area):
    path = write_round(area, "round-pi", "previous-incremental", REPEATING, 6)
    results = run(area, path)
    bridged = json.loads((results[0].directory / BRIDGE_RECORD).read_text())
    assert bridged["counts"]["serum"]["converted"] == 4
    previous = read_chart(area.previous)
    seed = read_chart(results[0].directory / CHOSEN)
    merged = read_chart(results[-1].directory / "merge.ace")
    # every serum and antigen of the previous map is one point of the merge, under the store's id
    assert merged.n_sera == previous.n_sera == 4
    assert [s.serum_id for s in merged.sera] == [f"LOT{j}" for j in range(4)]
    assert [a.name for a in merged.antigens[: previous.n_antigens]] == [
        a.name for a in previous.antigens
    ]
    assert [a.passage for a in merged.antigens[: seed.n_antigens]] == [
        a.passage for a in seed.antigens
    ]
    # tables 2 and 3 add only their own three test antigens each
    assert merged.n_antigens == previous.n_antigens + 6


def test_without_the_bridge_the_previous_points_come_in_again(area):
    """The contrast that makes the bridge necessary: unconverted, the store's sera are new."""
    path = write_round(area, "round-pi", "previous-incremental", REPEATING, 6, bridge=False)
    merged = read_chart(run(area, path)[-1].directory / "merge.ace")
    assert merged.n_sera == 8


# ----------------------------------------------------------------------
# (d) deterministic when seeded


@pytest.mark.parametrize("shape", ["previous-incremental", "previous-simple"])
def test_the_same_round_makes_the_same_map(area, shape):
    path = write_round(area, "round-x", shape, REPEATING, 6)
    one, two = run(area, path, "a"), run(area, path, "b")
    assert one[-1].record["start_stresses"] == two[-1].record["start_stresses"]
    l1 = read_chart(one[-1].directory / CHOSEN).projections[0].layout
    l2 = read_chart(two[-1].directory / CHOSEN).projections[0].layout
    np.testing.assert_array_equal(l1, l2)


# ----------------------------------------------------------------------
# (e) incremental: the previous layout is kept for the previous points before the relax


def test_incremental_starts_from_the_previous_layout(area):
    path = write_round(area, "round-pi", "previous-incremental", REPEATING, 6)
    results = run(area, path)
    seed = read_chart(results[0].directory / CHOSEN)
    merged = read_chart(results[-1].directory / "merge.ace")
    [start] = merged.projections
    old = seed.projections[0].layout
    n_ag = seed.n_antigens
    np.testing.assert_array_equal(start.layout[:n_ag], old[:n_ag])
    sera_at = merged.n_antigens
    np.testing.assert_array_equal(start.layout[sera_at : sera_at + seed.n_sera], old[n_ag:])
    assert np.isnan(start.layout[n_ag : merged.n_antigens]).all()  # new antigens: random starts


def test_a_simple_merge_carries_no_layout(area):
    path = write_round(area, "round-ps", "previous-simple", [tid(2), tid(3)], 4)
    merged = read_chart(run(area, path)[-1].directory / "merge.ace")
    assert merged.projections == []


# ----------------------------------------------------------------------
# config refusals


def test_a_shape_and_its_previous_map_must_agree(area):
    with pytest.raises(ChainConfigError, match="takes no previous map"):
        load(area, write_round(area, "r", "tables-scratch", [tid(2)], 3))
    with pytest.raises(ChainConfigError, match="needs `previous`"):
        load(area, write_round(area, "r", "previous-simple", [tid(2)], 1, previous=False))
    with pytest.raises(ChainConfigError, match="shape must be one of"):
        load(area, write_round(area, "r", "everything", [tid(2)], 1, previous=False))


def test_the_chains_start_counts_are_refused(area):
    path = write_round(area, "r", "previous-simple", [tid(2)], 3, extra="scratch_starts = 5\n")
    with pytest.raises(ChainConfigError, match="scratch_starts"):
        load(area, path)


def test_a_previous_map_sharing_no_table_cannot_be_bridged(area):
    chart = read_chart(area.previous)
    chart.info["S"] = [{**s, "D": "20301115"} for s in chart.info["S"]]
    write_chart(chart, area.previous)
    with pytest.raises(ChainConfigError, match="shares no table"):
        load(area, write_round(area, "r", "previous-simple", [tid(2)], 3))


# ----------------------------------------------------------------------
# [[select.remove]]: applied to the merged chart, previous map included (the older pipeline's
# order); a rule must remove something from some source, and is counted per source


def rule(selector: str, what: str = "antigens") -> str:
    return f'[[select.remove]]\nwhat = "{what}"\n{selector}\nreason = "test"\n'


# TEST-100..102 are table 1's own antigens: in the previous map (tables 0 and 1) and in table 1
ONLY_TABLE_1 = 'name = "TEST-10"'


def _step(results):
    return json.loads((results[-1].directory / "step.json").read_text())


def test_a_rule_removes_points_the_previous_map_holds(area):
    # the listed tables lack them: only the previous map does (a chain would refuse this rule)
    path = write_round(area, "r", "previous-simple", [tid(2), tid(3)], 4, extra=rule(ONLY_TABLE_1))
    results = run(area, path)
    merged = read_chart(results[-1].directory / "merge.ace")
    assert not [a for a in merged.antigens if a.name.startswith("TEST-10")]
    record = _step(results)
    [removed] = record["removed"]
    assert sorted(removed["points"]) == [f"TEST-10{i} E2" for i in range(3)]
    assert [(s["source"], s["points"]) for s in removed["per_source"]] == [
        ("previous", 3),
        (tid(2), 0),
        (tid(3), 0),
    ]
    assert record["acceptance"]["passed"]  # acceptance reads the merge before the removal
    assert record["merge"]["antigens"] == merged.n_antigens + 3
    assert record["after_select"] == {"antigens": merged.n_antigens, "sera": merged.n_sera}


def test_a_rule_is_counted_in_every_repeat_and_the_previous_map(area):
    path = write_round(area, "r", "previous-incremental", REPEATING, 6, extra=rule(ONLY_TABLE_1))
    [removed] = _step(run(area, path))["removed"]
    assert [(s["source"], s["points"]) for s in removed["per_source"]] == [
        ("previous", 3),
        (tid(1), 3),
        (tid(2), 0),
        (tid(3), 0),
        (tid(2), 0),  # a repeat, counted as listed
    ]


def test_the_incremental_start_keeps_the_previous_layout_of_the_points_kept(area):
    path = write_round(area, "r", "previous-incremental", REPEATING, 6, extra=rule(ONLY_TABLE_1))
    results = run(area, path)
    seed = read_chart(results[0].directory / CHOSEN)
    merged = read_chart(results[-1].directory / "merge.ace")
    [start] = merged.projections
    old = seed.projections[0].layout
    keep = [i for i, a in enumerate(seed.antigens) if not a.name.startswith("TEST-10")]
    assert len(keep) == seed.n_antigens - 3
    np.testing.assert_array_equal(start.layout[: len(keep)], old[keep])
    sera_at = merged.n_antigens
    n_ag = seed.n_antigens
    np.testing.assert_array_equal(start.layout[sera_at : sera_at + seed.n_sera], old[n_ag:])
    assert np.isnan(start.layout[len(keep) : merged.n_antigens]).all()


def test_a_rule_matching_nothing_in_any_source_is_refused_before_running(area):
    path = write_round(area, "r", "previous-simple", [tid(2)], 3, extra=rule('name = "NOWHERE"'))
    with pytest.raises(ChainConfigError, match="match nothing in any source"):
        load(area, path)


def test_a_rule_matching_only_a_spelling_the_bridge_converts_is_refused_before_running(area):
    # 06's review (5 Dec 2026): the previous map's serum ids carry the lab code and step 0's bridge
    # drops it, so a rule matching only that spelling removes nothing from the merged chart. Until
    # then it passed the load (checked on the raw file) and failed after the merge.
    extra = rule(f'designation = "{PREFIX}"', "sera")
    path = write_round(area, "r", "previous-simple", [tid(2), tid(3)], 4, extra=extra)
    with pytest.raises(ChainConfigError, match="match nothing in any source"):
        load(area, path)


def test_a_rule_matching_only_a_serum_the_ferret_policy_removes_is_refused_before_running(area):
    pooled = make_table(5)
    pooled.sera.append(Serum("TESTPOOL-1", "TESTPOOL-1", serum_id="LOT9", passage="E3"))
    for row in pooled.titres:
        row.append(["80"])
    publish(area.root / "store", [make_table(k) for k in range(5)] + [pooled])
    path = write_round(
        area, "r", "previous-simple", [tid(2), tid(5)], 4, extra=rule('name = "TESTPOOL-1"', "sera")
    )
    with pytest.raises(ChainConfigError, match="match nothing in any source"):
        load(area, path)


def test_cell_drops_and_sequence_rules_stay_a_chains(area):
    drop = (
        '[[select.drop_cell]]\ntable = "x"\nantigen = "a"\nserum = "s"\nreason = "r"\n'
        'decided = "d"\n'
    )
    path = write_round(area, "r", "previous-simple", [tid(2)], 3, extra=drop)
    with pytest.raises(ChainConfigError, match="drop_cell and by_sequence are a chain's"):
        load(area, path)


def test_adding_a_rule_remakes_the_merge_step_only(area):
    plain = write_round(area, "r", "previous-incremental", REPEATING, 6)
    assert [r.reused for r in run(area, plain)] == [False, False]
    ruled = write_round(area, "r", "previous-incremental", REPEATING, 6, extra=rule(ONLY_TABLE_1))
    assert [r.reused for r in run(area, ruled)] == [True, False]


def test_the_last_step_egg_class_is_a_round_files(area):
    # every serum is E3 and the tables' own antigens are E2: last step in eggs, so removed
    path = write_round(
        area, "r", "previous-simple", [tid(2)], 3, extra=rule('passage = "egg-last-step"')
    )
    merged = read_chart(run(area, path)[-1].directory / "merge.ace")
    assert all(not a.passage.startswith("E") for a in merged.antigens)
    with pytest.raises(ChainConfigError, match="validation round merges only"):
        ChainConfig("c", load(area, path).sources[:1], OPTS, seed=1, remove=load(area, path).remove)


def test_the_diagnostics_pair_the_kept_previous_points_with_the_map(area):
    # the diagnostics pair the previous map with the new one by position; a rule that removes
    # previous points must not shift the pairing, and the stress change is still measured
    from af.chain.roundmerge import _previous_kept

    path = write_round(area, "r", "previous-incremental", REPEATING, 6, extra=rule(ONLY_TABLE_1))
    results = run(area, path)
    cfg = load(area, path)
    kept = _previous_kept(cfg, read_chart(results[0].directory / CHOSEN))
    chosen = read_chart(results[-1].directory / CHOSEN)
    assert kept is not None and kept.projections[0].stress is not None
    assert [a.designation() for a in kept.antigens] == [
        a.designation() for a in chosen.antigens[: kept.n_antigens]
    ]
    assert [s.designation() for s in kept.sera] == [
        s.designation() for s in chosen.sera[: kept.n_sera]
    ]
    assert "stress_per_term_change" in _step(results)["diagnostics"]


# ----------------------------------------------------------------------
# [tables] directory: AD/ae's own .ace tables instead of the store's (V2, Q562)


def _table_directory(a):
    """The store's tables as files `<group>-<date>.ace` in a directory, byte for byte."""
    _, refs = tables_from_store(a.root / "store", DATASET, a.root / "copy-inputs", set())
    directory = a.root / "ae-tables"
    directory.mkdir()
    for t in refs:
        (directory / f"{t.table_id}.ace").write_bytes(t.path.read_bytes())
    return directory


def test_a_round_read_from_a_directory_is_the_store_round(area):
    store_round = write_round(area, "round-store", "previous-incremental", REPEATING, 6)
    directory = _table_directory(area)
    dir_round = write_round(
        area, "round-dir", "previous-incremental", REPEATING, 6,
        table_lines=f'directory = "{directory}"\n',
    )  # fmt: skip
    from_store, from_dir = run(area, store_round, "a"), run(area, dir_round, "b")
    for s, d in zip(from_store, from_dir, strict=True):
        assert (s.directory / CHOSEN).read_bytes() == (d.directory / CHOSEN).read_bytes()
        assert s.record.get("start_stresses") == d.record.get("start_stresses")
    assert from_dir[-1].record["start_stresses"]  # the merge step relaxed, and was compared
    cfg = load(area, dir_round)
    assert cfg.tables_source is None and cfg.tables_directory == directory
    assert [t.path.parent for t in cfg.sources] == [directory] * len(REPEATING)
    doc = json.loads((area.root / "b" / "chain.json").read_text())
    assert doc["config"]["tables_directory"] == str(directory)
    assert doc["config"]["tables_source"] is None
    # a round read from the store keeps the record it always had
    store_doc = json.loads((area.root / "a" / "chain.json").read_text())
    assert "tables_directory" not in store_doc["config"]


def test_an_id_the_directory_lacks_is_fatal_and_named(area):
    directory = _table_directory(area)
    (directory / f"{tid(3)}.ace").unlink()
    path = write_round(
        area, "round-dir", "previous-incremental", REPEATING, 6,
        table_lines=f'directory = "{directory}"\n',
    )  # fmt: skip
    with pytest.raises(ChainConfigError, match=rf"1 of 3 listed table ids are not in {directory}"):
        load(area, path)


# ----------------------------------------------------------------------
# the previous map alone, and column-basis adjustments (07, 10 Dec 2026)


def _older_pipeline_previous(a):
    """A previous map as an older pipeline's incremental merge leaves one: three layers, but two
    sources, the first undated and holding the first two tables' layers (the map it merged onto)."""
    _, refs = tables_from_store(a.root / "store", DATASET, a.root / "pre-inputs", set())
    run_chain(ChainConfig("pre3", refs[:3], OPTS, seed=1), a.root / "pre3", StubOptimiser())
    chart = read_chart(a.root / "pre3" / "pre3" / "steps" / "0002" / CHOSEN)
    sources = chart.info["S"]
    assert len(sources) == 3 == len(chart.titres.layers)
    chart.info["S"] = [{k: v for k, v in sources[0].items() if k != "D"}, sources[2]]
    path = a.root / "previous-older.ace"
    write_chart(chart, path)
    return path


def lower(serum: str, by: float = 1.0) -> str:
    return (
        f'[[adjust_column_bases]]\nrule = "lower"\nby = {by}\nsera = [{json.dumps(serum)}]\n'
        'reason = "test"\ndecided = "test"\n'
    )


REMOVE_FORCED = (
    '[[adjust_column_bases]]\nrule = "remove_forced"\nreason = "test"\ndecided = "test"\n'
)


def test_the_previous_map_alone_is_mapped_again_in_one_step(area):
    path = write_round(area, "alone", "previous-simple", [], 2, bridge=False)
    cfg = load(area, path)
    assert cfg.previous_only and cfg.previous_sources == 2
    [step] = run(area, path)
    record = json.loads((step.directory / "step.json").read_text())
    assert record["table_id"] == area.previous.name and record["chosen"] == "scratch"
    assert record["acceptance"]["passed"] and record["acceptance"]["previous_sources"] == 2
    previous, merged = read_chart(area.previous), read_chart(step.directory / "merge.ace")
    assert merged.projections == [] and merged.titres.table == previous.titres.table
    doc = json.loads((area.root / "out" / "chain.json").read_text())
    assert doc["complete"] and len(doc["steps"]) == 1


def test_the_previous_map_alone_may_hold_more_layers_than_sources(area):
    older = _older_pipeline_previous(area)
    area.previous = older
    path = write_round(area, "older", "previous-simple", [], 2, bridge=False)
    cfg = load(area, path)
    assert cfg.previous_sources == 2 and [t.table_id for t in cfg.engine_view().tables] == [tid(2)]
    [step] = run(area, path)
    accepted = json.loads((step.directory / "step.json").read_text())["acceptance"]
    assert accepted["passed"] and accepted["sources"] == 2 and accepted["layers"] == 3


def test_a_layer_count_other_than_the_sources_own_is_refused():
    tables = [_chart(d) for d in ("20210115", "20210215")]
    merged, _ = merge_many(tables, MergeOptions(merge_type=MergeType.SIMPLE))
    merged.titres.layers = merged.titres.layers[:1]
    assert not acceptance(merged, None, tables, ["a", "b"], 2)["passed"]


def test_the_previous_map_alone_is_never_bridged(area):
    path = write_round(area, "alone", "previous-simple", [], 2, bridge=True)
    with pytest.raises(ChainConfigError, match="nothing to bridge"):
        load(area, path)


@pytest.mark.parametrize(
    "shape, previous", [("tables-scratch", False), ("previous-incremental", True)]
)
def test_only_previous_simple_may_list_no_table(area, shape, previous):
    path = write_round(area, "none", shape, [], 2, previous=previous, bridge=False)
    with pytest.raises(ChainConfigError, match="lists no table"):
        load(area, path)


def test_a_merge_that_lowers_a_base_maps_with_it(area):
    serum = read_chart(area.previous).sera[0].designation()
    path = write_round(area, "low", "previous-simple", [], 2, bridge=False, extra=lower(serum))
    [step] = run(area, path)
    merged, chosen = read_chart(step.directory / "merge.ace"), read_chart(step.directory / CHOSEN)
    before = np.asarray(merged.column_bases("none"), float)
    after = np.asarray(chosen.column_bases("none", chosen.projections[0]), float)
    assert after[0] == before[0] - 1.0 and np.array_equal(after[1:], before[1:])
    [report] = json.loads((step.directory / "step.json").read_text())["column_basis_adjustments"]
    assert report["rule"] == "lower" and report["sera_changed"] == 1
    assert report["changed"] == [{"serum": serum, "before": before[0], "after": before[0] - 1.0}]
    doc = json.loads((area.root / "out" / "chain.json").read_text())
    assert doc["config"]["column_basis_adjustments"][0]["sera"] == [serum]


def test_a_merge_without_adjustments_maps_with_the_merged_bases(area):
    path = write_round(area, "plain", "previous-simple", [tid(2), tid(3)], 4)
    step = run(area, path)[-1]
    merged, chosen = read_chart(step.directory / "merge.ace"), read_chart(step.directory / CHOSEN)
    assert np.array_equal(
        np.asarray(chosen.column_bases("none", chosen.projections[0]), float),
        np.asarray(merged.column_bases("none"), float),
    )
    record = json.loads((step.directory / "step.json").read_text())
    assert "column_basis_adjustments" not in record
    assert (
        "column_basis_adjustments"
        not in json.loads((area.root / "out" / "chain.json").read_text())["config"]
    )


def test_a_serum_matching_nothing_is_an_error_not_a_silent_no_op(area):
    path = write_round(
        area, "low", "previous-simple", [], 2, bridge=False, extra=lower("NO SUCH SERUM")
    )
    with pytest.raises(Exception, match="matches 0 sera"):
        run(area, path)


def test_adding_an_adjustment_remakes_the_merge_step_only(area):
    plain = write_round(area, "r", "previous-simple", [tid(2), tid(3)], 4)
    assert [r.reused for r in run(area, plain)] == [False, False]
    adjusted = write_round(area, "r", "previous-simple", [tid(2), tid(3)], 4, extra=REMOVE_FORCED)
    assert [r.reused for r in run(area, adjusted)] == [True, False]


# ----------------------------------------------------------------------
# Q645: an undated previous map (more layers than sources) with listed tables


@pytest.mark.parametrize("shape", ["previous-incremental", "previous-simple"])
def test_an_unbridged_round_takes_an_undated_previous_map_by_its_sources(area, shape):
    area.previous = _older_pipeline_previous(area)  # 2 sources, 3 layers
    path = write_round(area, "older", shape, [tid(3), tid(4)], 4, bridge=False)
    cfg = load(area, path)
    assert cfg.previous_sources == 2
    assert (
        cfg.previous_undated is not None and "2 sources but 3 titre layers" in cfg.previous_undated
    )
    step0, last = run(area, path)
    seeded = json.loads((step0.directory / "step.json").read_text())
    assert seeded["source_dates_from"]["undated_layers"] == cfg.previous_undated
    assert seeded["layers"] == {
        "layers": 3,
        "source_tables": 2,
        "per_table": False,
        "single_table": False,
    }
    accepted = json.loads((last.directory / "step.json").read_text())["acceptance"]
    assert accepted["passed"] and accepted["sources"] == 4 and accepted["layers"] == 5
    doc = json.loads((area.root / "out" / "chain.json").read_text())
    assert doc["complete"] and doc["config"]["previous_undated"] == cfg.previous_undated


def test_a_bridged_round_still_needs_a_date_per_layer(area):
    area.previous = _older_pipeline_previous(area)
    path = write_round(area, "older", "previous-incremental", [tid(3), tid(4)], 4, bridge=True)
    with pytest.raises(
        ChainConfigError, match="previous map's sources: .*2 sources but 3 titre layers"
    ):
        load(area, path)


def test_a_dated_previous_map_keeps_its_step_record(area):
    path = write_round(area, "dated", "previous-incremental", REPEATING, 6, bridge=False)
    cfg = load(area, path)
    assert cfg.previous_undated is None
    step0, _ = run(area, path)
    seeded = json.loads((step0.directory / "step.json").read_text())
    assert seeded["source_dates_from"] == {"file": area.previous.name, "the_seed_itself": True}
    doc = json.loads((area.root / "out" / "chain.json").read_text())
    assert "previous_undated" not in doc["config"]
