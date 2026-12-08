"""A chain job carries on where the last job in its work area stopped (synthetic, invented names).

The cases the season depends on: a published chain extended by a new table makes only the new
step; a job killed mid-chain is resubmitted and makes only what is missing; two jobs never write
one work area at once, and a dead job's lock never blocks its own resubmission.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import subprocess
from pathlib import Path

import pytest

from af.chain import engine, gates
from af.ops import chainjob, job, worklock
from af.store import Store
from af.store.work import Work
from af.util.artefacts import sha256_path

from ..chain.test_tables import DATASET as TABLES
from ..chain.test_tables import make_table, publish
from .test_chainjob import CHAIN, make_chain

pytest.importorskip("af.map.optimise")


@pytest.fixture(autouse=True)
def _outside_slurm(monkeypatch) -> None:
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)


def _steps_line(caplog) -> str:
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("STEPS ")]
    assert len(lines) == 1, lines
    caplog.clear()
    return lines[0]


def _launch(root: Path) -> dict:
    store = Store.open(root / "store")
    ref = store.current("chains", CHAIN)
    return json.loads((store.version_dir(ref) / "PROVENANCE.json").read_text())["launch"]


def _step_hashes(root: Path) -> dict[str, str]:
    steps = root / "work" / "chains" / CHAIN / "steps"
    return {p.parent.name: sha256_path(p) for p in sorted(steps.glob("*/step.json"))}


def _next_spec(spec_path: Path, previous: str, tables: int) -> None:
    """The spec of the next job on the same dataset: the tables pulled since, CURRENT moved on."""
    version = Store.open(spec_path.parent / "store").current("tables", TABLES).version
    ids = [make_table(k).table_id for k in range(tables)]
    lines = []
    for text in spec_path.read_text().splitlines():
        key = text.split(" = ")[0]
        if key in ("target", "previous"):
            text = f'previous = "{previous}"'
        elif key == "sources":
            text = f"sources = {tables}"
        elif key == "selection_digest":
            text = f'selection_digest = "{gates.selection_digest(ids)}"'
        elif key == "version":
            text = f'version = "{version}"'
        lines.append(text)
    spec_path.write_text("\n".join(lines) + "\n")


def _dead_pid() -> int:
    done = subprocess.Popen(["true"])
    done.wait()
    return done.pid


def test_a_new_table_makes_only_its_own_step_and_publishes(tmp_path, caplog) -> None:
    """Late data, AD's normal mode: publish, append a table (one with a non-ferret serum, so the
    serum policy changes for the NEW step only), run again in the same work area."""
    caplog.set_level(logging.INFO)
    spec_path = make_chain(tmp_path)
    first = chainjob.run(chainjob.load_chain_spec(spec_path), spec_path)
    assert ": 3 steps, adopted 0, reused 0, remade 0, new 3;" in _steps_line(caplog)
    made = _step_hashes(tmp_path)
    assert sorted(made) == ["0000", "0001", "0002"]

    late = make_table(3)
    late.sera[1].species = "MOUSE"  # a non-ferret serum: the policy removes it from step 3 only
    late.sera[1].serum_id = "M001"
    publish(tmp_path / "store", [make_table(k) for k in range(3)] + [late])
    _next_spec(spec_path, first, 4)

    second = chainjob.run(chainjob.load_chain_spec(spec_path), spec_path)
    line = _steps_line(caplog)
    assert ": 4 steps, adopted 0, reused 3, remade 0, new 1;" in line, line
    assert second != first
    assert Store.open(tmp_path / "store").current("chains", CHAIN).version == second
    # the earlier steps are the same steps, at the same indices: nothing renumbered or remade
    after = _step_hashes(tmp_path)
    assert {k: after[k] for k in made} == made and "0003" in after
    chain = json.loads((tmp_path / "work" / "chains" / CHAIN / "chain.json").read_text())
    assert [(s["index"], s["reused"]) for s in chain["steps"]] == [
        (0, True),
        (1, True),
        (2, True),
        (3, False),
    ]
    record = json.loads(
        (tmp_path / "work" / "chains" / CHAIN / "steps" / "0003" / "step.json").read_text()
    )
    assert record["non_ferret_sera"]["removed"]
    resume = _launch(tmp_path)["resume"]
    assert (resume["steps"], resume["reused"], resume["remade"], resume["new"]) == (4, 3, 0, 1)
    assert len(resume["releases"]) == 1


def test_a_killed_job_is_resubmitted_and_makes_only_what_is_missing(
    tmp_path, caplog, monkeypatch
) -> None:
    caplog.set_level(logging.INFO)
    spec_path = make_chain(tmp_path)
    spec = chainjob.load_chain_spec(spec_path)
    real = engine._merge_step

    def killed_at_step_2(*args, **kwargs):
        if kwargs["index"] == 2:
            raise RuntimeError("killed: the time limit")
        return real(*args, **kwargs)

    monkeypatch.setattr(engine, "_merge_step", killed_at_step_2)
    with pytest.raises(RuntimeError, match="killed"):
        chainjob.run(spec, spec_path)
    monkeypatch.setattr(engine, "_merge_step", real)
    # a killed job never removes its lock: leave one from a process that is gone
    work = tmp_path / "work"
    gone = worklock.Holder(None, socket.gethostname(), _dead_pid(), "x", "earlier")
    (work / worklock.LOCK).write_text(json.dumps(gone.__dict__))

    caplog.clear()
    version = chainjob.run(chainjob.load_chain_spec(spec_path), spec_path)
    assert "taking over the stale lock" in caplog.text
    assert "RESUMING in" in caplog.text
    line = _steps_line(caplog)
    assert ": 3 steps, adopted 0, reused 2, remade 0, new 1;" in line, line
    assert Store.open(tmp_path / "store").current("chains", CHAIN).version == version
    assert not (work / worklock.LOCK).exists()  # released at the end


def test_a_second_job_on_a_live_work_area_refuses(tmp_path) -> None:
    spec_path = make_chain(tmp_path)
    work = tmp_path / "work"
    Work.create(work)
    live = worklock.Holder(
        None, socket.gethostname(), os.getpid(), worklock.process_start(os.getpid()), "now"
    )
    (work / worklock.LOCK).write_text(json.dumps(live.__dict__))
    with pytest.raises(job.JobError, match="in use by pid"):
        chainjob.run(chainjob.load_chain_spec(spec_path), spec_path)
    assert not (work / "chains").exists()  # it wrote nothing
    assert worklock.read(work) == live  # and left the holder's lock alone


def test_only_this_chains_work_area_is_carried_on_in(tmp_path) -> None:
    spec_path = make_chain(tmp_path)
    spec = chainjob.load_chain_spec(spec_path)
    work = tmp_path / "work"
    work.mkdir()
    (work / "stray").write_text("x")
    with pytest.raises(job.JobError, match="is not an af work area"):
        chainjob.check(spec)
    (work / "stray").unlink()
    chainjob.check(spec)  # an empty directory is as good as none
    Work.create(work)
    Work.open(work).dataset("chains", "otherlab/h9-hi-turkey-otherlab/main")
    with pytest.raises(job.JobError, match="holds chains/otherlab/h9-hi-turkey-otherlab/main"):
        chainjob.check(spec)


# ---- the lock on its own: SLURM jobs, through a stand-in queue -------------------------------


def _slurm(job_id: str) -> worklock.Holder:
    return worklock.Holder(job_id, "node-a", 1, None, "then")


def _queue(states: dict[str, str]):
    return lambda job_id: states.get(job_id)


def test_a_running_jobs_lock_refuses(tmp_path) -> None:
    (tmp_path / worklock.LOCK).write_text(json.dumps(_slurm("100").__dict__))
    queue = _queue({"100": "RUNNING", "200": "RUNNING"})
    with pytest.raises(worklock.LockError, match="in use by SLURM job 100"):
        worklock.take(tmp_path, queue=queue, myself=_slurm("200"))
    queue = _queue({"100": "PENDING", "200": "RUNNING"})  # requeued: it may still write
    with pytest.raises(worklock.LockError, match="in use"):
        worklock.take(tmp_path, queue=queue, myself=_slurm("200"))


@pytest.mark.parametrize("states", [{"200": "RUNNING"}, {"100": "TIMEOUT", "200": "RUNNING"}])
def test_a_gone_jobs_lock_is_taken_over(tmp_path, states) -> None:
    (tmp_path / worklock.LOCK).write_text(json.dumps(_slurm("100").__dict__))
    me = _slurm("200")
    assert worklock.take(tmp_path, queue=_queue(states), myself=me) == me
    assert worklock.read(tmp_path) == me
    worklock.release(tmp_path, me)
    assert not (tmp_path / worklock.LOCK).exists()


def test_a_queue_that_cannot_see_this_job_decides_nothing(tmp_path) -> None:
    """squeue -u printed nothing on o's compute nodes: every lock would have looked stale."""
    (tmp_path / worklock.LOCK).write_text(json.dumps(_slurm("100").__dict__))
    with pytest.raises(worklock.LockError, match="does not list this job"):
        worklock.take(tmp_path, queue=_queue({}), myself=_slurm("200"))
    assert worklock.read(tmp_path) == _slurm("100")


def test_the_same_job_requeued_takes_its_own_lock(tmp_path) -> None:
    (tmp_path / worklock.LOCK).write_text(json.dumps(_slurm("100").__dict__))
    me = _slurm("100")
    assert worklock.take(tmp_path, queue=_queue({"100": "RUNNING"}), myself=me) == me


def test_a_lock_from_another_host_outside_slurm_is_not_judged(tmp_path) -> None:
    other = worklock.Holder(None, "elsewhere", 1, None, "then")
    (tmp_path / worklock.LOCK).write_text(json.dumps(other.__dict__))
    with pytest.raises(worklock.LockError, match="on another host"):
        worklock.take(tmp_path, queue=_queue({}), myself=worklock.me())


def test_release_leaves_a_lock_that_is_not_ours(tmp_path) -> None:
    (tmp_path / worklock.LOCK).write_text(json.dumps(_slurm("100").__dict__))
    worklock.release(tmp_path, _slurm("200"))
    assert worklock.read(tmp_path) == _slurm("100")


def test_a_chain_made_by_two_releases_says_so(tmp_path, caplog) -> None:
    """A step's key holds no af commit: a chain carried on under a later release mixes them."""
    for index, release in enumerate(["aaaa", "aaaa", "bbbb"]):
        d = tmp_path / "steps" / f"{index:04d}"
        d.mkdir(parents=True)
        (d / "step.json").write_text(json.dumps({"platform": {"release": release}}))
    steps = [{"index": i, "directory": f"steps/{i:04d}", "reused": i < 2} for i in range(3)]
    (tmp_path / "chain.json").write_text(json.dumps({"steps": steps}))
    summary = chainjob.resume_summary(tmp_path, {"step-0000", "step-0001", "step-0002"})
    assert summary == {
        "steps": 3,
        "adopted": 0,
        "reused": 2,
        "remade": 1,
        "new": 0,
        "releases": ["aaaa", "bbbb"],
    }


def test_two_takers_of_one_stale_lock_never_both_hold_it(tmp_path) -> None:
    """A and B both judge job 100's lock stale. A moves it aside and takes the area; B, late,
    must not remove A's fresh lock (unlink-then-create let it: 00-v38's review). B's move finds
    A's lock, not the one it judged, puts it back, and B then meets A at the create."""
    stale = _slurm("100")
    (tmp_path / worklock.LOCK).write_text(json.dumps(stale.__dict__))
    a, b = _slurm("200"), _slurm("300")
    queue = _queue({"200": "RUNNING", "300": "RUNNING"})  # 100 is gone
    assert worklock.take(tmp_path, queue=queue, myself=a) == a
    worklock._set_aside(tmp_path, stale, "judged before A took it", b)  # B, late
    assert worklock.read(tmp_path) == a
    with pytest.raises(worklock.LockError, match="in use by SLURM job 200"):
        worklock.take(tmp_path, queue=queue, myself=b)
    kept = sorted(p.name for p in tmp_path.glob(f"{worklock.LOCK}.stale-*"))
    assert len(kept) == 1 and kept[0].endswith("-200")  # the record of A's takeover
    assert json.loads((tmp_path / kept[0]).read_text())["job"] == "100"


def test_a_stale_lock_already_moved_is_left_to_the_other_taker(tmp_path) -> None:
    worklock._set_aside(tmp_path, _slurm("100"), "gone", _slurm("300"))  # nothing there: no-op
    assert not list(tmp_path.iterdir())
