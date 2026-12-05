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

from af.chain.backend import StubOptimiser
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

from .sera_markers import write_markers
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


def write_round(a, variant, shape, sources, expected, *, previous=True, bridge=True, extra=""):
    path = a.root / "chains" / DATASET / f"{variant}.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = f'name = "{variant}"\nseed = 3\nshape = "{shape}"\n'
    if previous:
        text += f'previous = "{a.previous}"\n'
    text += f'[tables]\ndataset = "{DATASET}"\nsources = {json.dumps(sources)}\n'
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
