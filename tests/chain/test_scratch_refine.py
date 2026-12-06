"""MapOptions.scratch_refine (Q458): how many of a rough scratch map's best starts are refined
fine. AD's chart-relax-grid refines one; af refined five from 2 Oct 2026, and five stays the
default so that no published chain changes. New chains set 1."""

import dataclasses
import json

import numpy as np
import pytest

from af.chain import backend
from af.chain.config import (
    ChainConfig,
    ChainConfigError,
    MapOptions,
    option_parameters,
    tables_from_directory,
)
from af.chain.engine import run_chain
from af.chain.starts import problem_digest, read_problem, write_problem

from .test_engine import GROUP, OPTS, tables  # noqa: F401  (tables is a fixture)


@pytest.fixture
def arrays():
    rng = np.random.default_rng(11)
    n_ag, n_sr = 9, 5
    return {
        "titre_value": rng.uniform(1.0, 8.0, size=(n_ag, n_sr)),
        "titre_type": np.ones((n_ag, n_sr), dtype=np.int8),
        "column_bases": np.full(n_sr, 8.0),
        "disconnected": np.zeros(n_ag + n_sr, dtype=np.bool_),
        "scratch_precision": "rough",
    }


def test_five_is_the_default_and_leaves_every_record_as_it_was():
    assert MapOptions().scratch_refine == 5
    assert "scratch_refine" not in option_parameters(MapOptions())  # nothing published reruns
    assert option_parameters(MapOptions(scratch_refine=1))["scratch_refine"] == 1


@pytest.mark.parametrize("n", [0, 6])
def test_the_count_is_one_to_five(n):
    with pytest.raises(ChainConfigError, match="scratch_refine must be 1 to 5"):
        MapOptions(scratch_refine=n)


def test_the_trapped_point_loop_never_runs_on_a_layout_left_rough():
    with pytest.raises(ChainConfigError, match="resolve_best = 3 needs scratch_refine >= it"):
        MapOptions(scratch_refine=1, resolve_best=3)
    MapOptions(scratch_refine=3, resolve_best=3)
    # every start is fine without the rough stage, so the pair does not bind
    MapOptions(scratch_precision="fine", resolve_best=3)


def test_a_count_that_would_refine_nothing_is_refused():
    """With every start fine the count changes no map, but it would still enter the step
    parameters and rerun steps (07's review)."""
    with pytest.raises(ChainConfigError, match='needs scratch_precision = "rough"'):
        MapOptions(scratch_precision="fine", scratch_refine=1)
    MapOptions(scratch_precision="fine", scratch_refine=5)  # the default, which every chain has


def test_a_split_map_is_the_unsplit_map_through_the_problem_file(arrays, tmp_path):
    """Split chunks read their settings back from the problem file as text; the count must
    survive that, or the split map would refine 5 where the unsplit one refines 1."""
    pytest.importorskip("af.map.optimise")
    core = backend.CoreOptimiser(threads=1)
    given = {**arrays, "scratch_refine": 1}
    whole = core.optimise(given, 8, 2, 3, None)
    path = tmp_path / "problem.npz"
    write_problem(
        path, given, seed=3, dimensions=2, optimiser="core", numerics=None, start_layout=None
    )
    read = read_problem(path)[0]
    assert read["scratch_refine"] == "1"  # text, as every setting is
    chunks = [
        *core.relax_chunk(read, 0, 3, 2, 3, None),
        *core.relax_chunk(read, 3, 5, 2, 3, None),
    ]
    split = core.combine(read, chunks, incremental=False)
    assert split[0]["refine_best"] == whole[0]["refine_best"] == 1
    assert split[0]["fine_starts"] == whole[0]["fine_starts"] == 1
    assert [m["stress"] for m in split] == [m["stress"] for m in whole]
    assert np.array_equal(split[0]["layout"], whole[0]["layout"])


def test_the_problem_file_carries_the_count_and_keeps_old_digests(arrays, tmp_path):
    def digest(a):
        return problem_digest(
            a, seed=3, dimensions=2, optimiser="core", numerics=None, start_layout=None
        )

    base = {k: v for k, v in arrays.items() if k != "scratch_refine"}
    assert digest({**base, "scratch_refine": 5}) == digest(base)  # chunks written before resume
    assert digest({**base, "scratch_refine": 1}) != digest(base)
    path = tmp_path / "problem.npz"
    write_problem(
        path, {**base, "scratch_refine": 1}, seed=3, dimensions=2, optimiser="core",
        numerics=None, start_layout=None,
    )  # fmt: skip
    assert backend._scratch_refine(read_problem(path)[0]) == 1


def test_a_rough_scratch_map_refines_the_count_it_is_given(arrays):
    pytest.importorskip("af.map.optimise")
    core = backend.CoreOptimiser(threads=1)
    for n in (1, 3, 5):
        maps = core.optimise({**arrays, "scratch_refine": n}, 8, 2, 3, None)
        assert maps[0]["fine_starts"] == n and maps[0]["refine_best"] == n
        chunks = core.relax_chunk({**arrays, "scratch_refine": n}, 0, 8, 2, 3, None)
        split = core.combine({**arrays, "scratch_refine": n}, chunks, incremental=False)
        assert split[0]["fine_starts"] == n and split[0]["refine_best"] == n
        assert split[0]["stress_before_resolve"] == maps[0]["stress_before_resolve"]
    # the incremental arm keeps ae relax_incremental's five whatever the scratch arm refines
    start = core.optimise(arrays, 4, 2, 3, None)[0]["layout"]
    inc = core.combine(
        {**arrays, "scratch_refine": 1},
        core.relax_chunk({**arrays, "scratch_refine": 1}, 0, 8, 2, 3, start),
        incremental=True,
    )
    assert inc[0]["refine_best"] == 5


def test_a_step_records_each_arms_count(tables, tmp_path):  # noqa: F811
    pytest.importorskip("af.map.optimise")
    opts = dataclasses.replace(OPTS, scratch_refine=1)
    cfg = ChainConfig(GROUP, tables_from_directory(tables, GROUP), opts, seed=3)
    run_chain(cfg, tmp_path / "c", optimiser=backend.CoreOptimiser(threads=1))
    steps = [json.loads(p.read_text()) for p in sorted((tmp_path / "c").rglob("step.json"))]
    first, *later = steps
    assert first["fine_starts"] == {"scratch": 1} and first["refine_best"] == 1
    for step in later:
        assert step["fine_starts"] == {"incremental": 3, "scratch": 1}
        assert step["refine_best"] == {"incremental": 5, "scratch": 1}
