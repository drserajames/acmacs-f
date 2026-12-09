"""A chain made as separate jobs (each arm, then the choice: af.chain.arms) is the chain
run_chain makes in one process, byte for byte; and what the jobs refuse."""

import dataclasses
import json
import shutil
from pathlib import Path

import pytest

from af.chain import arms
from af.chain.config import ChainConfig, MapOptions, tables_from_directory
from af.chain.engine import ChainError, SplitStarts, run_chain

from .stub_optimiser import StubOptimiser
from .synthetic import make_tables

GROUP = "h9-hi-test-lab"
OPTS = MapOptions(scratch_starts=4, incremental_starts=3, grid_test=False)


@pytest.fixture
def tables(tmp_path):
    make_tables(tmp_path / "tables", GROUP, n_tables=4)
    return tmp_path / "tables"


def config(d, options=OPTS):
    return ChainConfig(GROUP, tables_from_directory(d, GROUP), options, seed=3)


def files(root: Path) -> dict[str, bytes]:
    """Every file a version publishes from the work area: the steps and chain.json. A
    provenance sidecar names when its step ran and the absolute paths, which differ between
    ANY two runs (two single jobs too): those three fields alone are blanked, all else kept."""
    steps = [p for p in (root / "steps").rglob("*") if p.is_file()]
    out = {str(p.relative_to(root)): p.read_bytes() for p in steps}
    out["chain.json"] = (root / "chain.json").read_bytes()
    for name in [k for k in out if k.endswith(".provenance.json")]:
        doc = json.loads(out[name])
        assert {"started", "finished"} <= doc.keys()
        doc["started"] = doc["finished"] = None
        out[name] = json.dumps(doc, sort_keys=True).replace(str(root), "<root>").encode()
    return out


def in_jobs(cfg, store, root, optimiser, order=("scratch", "incremental")):
    """Step 0 as one job, then per merge step each arm and the choice, as af.ops would."""
    run_chain(cfg, store, optimiser, until_step=0, root=root)
    for k in range(1, arms.n_steps(cfg)):
        for arm in order:
            arms.run_arm_job(cfg, root, k, arm, optimiser=optimiser)
        arms.choose_job(cfg, store, root, k, optimiser=optimiser)
    # the publishing job's run: everything made, so nothing remade (as a single job's rerun)
    return run_chain(cfg, store, optimiser, root=root)


def single(cfg, store, root, optimiser):
    run_chain(cfg, store, optimiser, root=root)
    return run_chain(cfg, store, optimiser, root=root)  # its rerun, to compare like with like


def test_jobs_make_the_single_job_chain_byte_for_byte(tables, tmp_path):
    cfg = config(tables)
    one = tmp_path / "one"
    jobs = tmp_path / "jobs"
    single(cfg, tmp_path / "s1", one, StubOptimiser())
    results = in_jobs(cfg, tmp_path / "s2", jobs, StubOptimiser())
    assert all(r.reused for r in results)
    a, b = files(one), files(jobs)
    assert sorted(a) == sorted(b)
    assert [k for k in a if a[k] != b[k]] == []
    # chain.json; an unseeded step 0's chosen and scratch maps and record; five per merge step
    assert len([k for k in a if not k.endswith(".provenance.json")]) == 1 + 3 + 5 * 3


def test_the_core_with_every_record_option_gives_the_same_bytes(tables, tmp_path):
    """The real optimiser with the options whose maps carry nested records (groups, the
    move-lower rounds, refined ranks): the recorded arms must hand all of it back unchanged."""
    pytest.importorskip("af.map.optimise")
    from af.chain.backend import CoreOptimiser

    options = dataclasses.replace(
        OPTS, move_groups=True, move_lower=True, resolve_best=2, scratch_starts=6
    )
    cfg = config(tables, options)
    single(cfg, tmp_path / "s1", tmp_path / "one", CoreOptimiser(threads=1))
    in_jobs(cfg, tmp_path / "s2", tmp_path / "jobs", CoreOptimiser(threads=1))
    a, b = files(tmp_path / "one"), files(tmp_path / "jobs")
    assert sorted(a) == sorted(b)
    assert [k for k in a if a[k] != b[k]] == []


def test_made_jobs_names_what_the_work_area_holds(tables, tmp_path):
    cfg = config(tables)
    root, store, opt = tmp_path / "w", tmp_path / "s", StubOptimiser()
    assert arms.n_steps(cfg) == 4
    assert arms.made_jobs(cfg, root) == set()
    run_chain(cfg, store, opt, until_step=0, root=root)
    assert arms.made_jobs(cfg, root) == {"first-0000"}
    arms.run_arm_job(cfg, root, 1, "scratch", optimiser=opt)
    assert arms.made_jobs(cfg, root) == {"first-0000", "scr-0001"}
    arms.run_arm_job(cfg, root, 1, "incremental", optimiser=opt)
    arms.choose_job(cfg, store, root, 1, optimiser=opt)
    assert arms.made_jobs(cfg, root) == {"first-0000", "inc-0001", "scr-0001", "choose-0001"}
    assert not any((root / "steps" / "0001").glob("*.npz"))  # arms stay out of the step


def test_an_arm_of_another_table_is_not_made_and_is_not_chosen(tables, tmp_path):
    cfg = config(tables)
    root, store, opt = tmp_path / "w", tmp_path / "s", StubOptimiser()
    run_chain(cfg, store, opt, until_step=0, root=root)
    for arm in arms.ARMS:
        arms.run_arm_job(cfg, root, 1, arm, optimiser=opt)
    # step 1's table changes after its arms were made (a re-delivered table)
    first, second = sorted(tables.glob("*.ace"))[1:3]
    shutil.copyfile(second, first)
    changed = config(tables)
    assert arms.made_jobs(changed, root) == {"first-0000"}
    with pytest.raises(ChainError, match="of another problem"):
        arms.choose_job(changed, store, root, 1, optimiser=opt)


def test_an_arm_of_other_options_is_refused(tables, tmp_path):
    cfg = config(tables)
    root, store, opt = tmp_path / "w", tmp_path / "s", StubOptimiser()
    run_chain(cfg, store, opt, until_step=0, root=root)
    more = config(tables, dataclasses.replace(OPTS, scratch_starts=5))
    arms.run_arm_job(more, root, 1, "scratch", optimiser=opt)
    arms.run_arm_job(cfg, root, 1, "incremental", optimiser=opt)
    with pytest.raises(ChainError, match=r"of another problem \(starts\)"):
        arms.choose_job(cfg, store, root, 1, optimiser=opt)


def test_the_jobs_refuse_out_of_order_and_twice(tables, tmp_path):
    cfg = config(tables)
    root, store, opt = tmp_path / "w", tmp_path / "s", StubOptimiser()
    with pytest.raises(ChainError, match="step 0 is not made"):
        arms.run_arm_job(cfg, root, 1, "scratch", optimiser=opt)
    run_chain(cfg, store, opt, until_step=0, root=root)
    with pytest.raises(ChainError, match="no merge step 4"):
        arms.run_arm_job(cfg, root, 4, "scratch", optimiser=opt)
    with pytest.raises(ChainError, match="unknown arm"):
        arms.run_arm_job(cfg, root, 1, "both", optimiser=opt)
    arms.run_arm_job(cfg, root, 1, "scratch", optimiser=opt)
    with pytest.raises(ChainError, match="no recorded arm"):
        arms.choose_job(cfg, store, root, 1, optimiser=opt)
    arms.run_arm_job(cfg, root, 1, "incremental", optimiser=opt)
    lock = arms.arm_dir(root, 1) / arms.CHOOSE_LOCK
    lock.write_text("1\n")
    with pytest.raises(ChainError, match="another choice of this step"):
        arms.choose_job(cfg, store, root, 1, optimiser=opt)
    lock.unlink()
    arms.choose_job(cfg, store, root, 1, optimiser=opt)
    assert not lock.exists()
    with pytest.raises(ChainError, match="step 1 is already made"):
        arms.choose_job(cfg, store, root, 1, optimiser=opt)
    with pytest.raises(ChainError, match="step 1 is already made: its arms are not run again"):
        arms.run_arm_job(cfg, root, 1, "scratch", optimiser=opt)


def test_a_merge_all_chain_has_no_arms(tables, tmp_path):
    cfg = config(tables, dataclasses.replace(OPTS, merge_all=True))
    assert arms.n_steps(cfg) == 1
    with pytest.raises(ChainError, match="merge_all chain is one step"):
        arms.run_arm_job(cfg, tmp_path / "w", 1, "scratch", optimiser=StubOptimiser())


def test_run_chain_refuses_a_mapper_with_a_split(tables, tmp_path):
    cfg, opt = config(tables), StubOptimiser()
    with pytest.raises(ChainError, match="a mapper is given"):
        run_chain(
            cfg,
            tmp_path / "s",
            opt,
            split=SplitStarts(chunks=2, work_dir=tmp_path / "x"),
            mapper=arms.RecordedArms(opt, tmp_path / "w"),
        )


def test_the_command_line_makes_the_chain_in_parts(tmp_path):
    """`python -m af.chain CHAIN RUN --step K --arm ...` per job, then the whole run, which
    remakes nothing and publishes; without --step the command line is unchanged."""
    from af.chain.__main__ import main
    from af.store.ref import NoSuchDataset
    from af.store.store import Store
    from af.store.work import Work

    from .test_engine import RUN_TOML, chain_toml

    make_tables(tmp_path / "tables", GROUP, n_tables=4)
    Work.create(tmp_path / "work")
    Store.create(tmp_path / "store")
    chain, run = str(chain_toml(tmp_path)), tmp_path / "run.toml"
    run.write_text(RUN_TOML)
    root = tmp_path / "work" / "chains" / "testlab" / "h9" / "main"
    assert main([chain, str(run), "--step", "0", "--arm", "first"]) == 0
    for k in range(1, 4):
        for part in ("scratch", "incremental", "choose"):
            assert main([chain, str(run), "--step", str(k), "--arm", part]) == 0
    cfg_steps = sorted(p.name for p in (root / "steps").iterdir())
    assert cfg_steps == ["0000", "0001", "0002", "0003"]
    assert not (root / "review").exists()  # a part neither reviews nor publishes
    with pytest.raises(NoSuchDataset):
        Store.open(tmp_path / "store").current("chains", "testlab/h9/main")
    assert main([chain, str(run)]) == 0
    doc = json.loads((root / "chain.json").read_text())
    assert doc["complete"] and all(s["reused"] for s in doc["steps"])
    Store.open(tmp_path / "store").current("chains", "testlab/h9/main")  # published


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--step", "1"], "--step and --arm go together"),
        (["--arm", "choose"], "--step and --arm go together"),
        (["--step", "1", "--arm", "first"], "not a part of step 1"),
        (["--step", "0", "--arm", "scratch"], "not a part of step 0"),
    ],
)
def test_the_command_line_refuses_a_part_that_is_not_one(tmp_path, capsys, extra, message):
    from af.chain.__main__ import main
    from af.store.store import Store
    from af.store.work import Work

    from .test_engine import RUN_TOML, chain_toml

    make_tables(tmp_path / "tables", GROUP, n_tables=4)
    Work.create(tmp_path / "work")
    Store.create(tmp_path / "store")
    (tmp_path / "run.toml").write_text(RUN_TOML)
    with pytest.raises(SystemExit) as error:
        main([str(chain_toml(tmp_path)), str(tmp_path / "run.toml"), *extra])
    assert message in str(error.value) + capsys.readouterr().err
