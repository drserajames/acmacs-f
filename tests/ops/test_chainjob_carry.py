"""A chain continued in an EMPTY work area carries its published steps instead of remaking them,
and stops before remaking a published step unless told to (af.chain.carry; synthetic, invented
names).

Sarah, 8 Dec 2026: "A chain should not re-run already run steps", and "give a warning before
starting a chain earlier if a table has been revised". The work-area resume
(test_chainjob_resume) needs the work area a previous job left; these runs have none, as on
another machine.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import pytest

from af.chain import carry, gates
from af.chain.__main__ import main as chain_main
from af.ops import chainjob, job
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


def _respec(root: Path, tables: int, previous: str | None, work: str) -> None:
    """The next job's spec and run config: today's tables version, `tables` sources, and a
    work area of its own (`work`, empty): nothing left by the job before."""
    spec = root / "chain-job.toml"
    version = Store.open(root / "store").current("tables", TABLES).version
    ids = [make_table(k).table_id for k in range(tables)]
    lines = []
    for text in spec.read_text().splitlines():
        key = text.split(" = ")[0]
        if key in ("target", "previous"):
            text = 'target = "new"' if previous is None else f'previous = "{previous}"'
        elif key == "sources":
            text = f"sources = {tables}"
        elif key == "selection_digest":
            text = f'selection_digest = "{gates.selection_digest(ids)}"'
        elif key == "version":
            text = f'version = "{version}"'
        lines.append(text)
    spec.write_text("\n".join(lines) + "\n")
    run = root / "run.toml"
    run.write_text(re.sub(r'work = "[^"]*"', f'work = "{root / work}"', run.read_text()))


def _run(root: Path) -> str:
    spec = root / "chain-job.toml"
    return chainjob.run(chainjob.load_chain_spec(spec), spec)


def _chosen(root: Path, version: str) -> list[str]:
    """sha256 of each step's chosen map in a published version, in step order."""
    vdir = Store.open(root / "store").dataset_dir("chains", CHAIN) / "versions" / version
    doc = json.loads((vdir / "chain.json").read_text())
    return [sha256_path(vdir / s["directory"] / s["chosen_file"]) for s in doc["steps"]]


def _from_scratch(root: Path, tables: list) -> list[str]:
    """The same chain made in one go from `tables`, in a store of its own."""
    make_chain(root)
    publish(root / "store", tables)
    _respec(root, len(tables), None, "work")
    return _chosen(root, _run(root))


def _revised() -> list:
    """Four tables, the second one REVISED: one titre column doubled."""
    return [make_table(0), make_table(1, titre_shift=1), make_table(2), make_table(3)]


def _computed(work: Path) -> list[str]:
    """Steps whose maps this run computed: those with a record but no carried counterpart."""
    steps = work / "chains" / CHAIN / "steps"
    return sorted(p.parent.name for p in steps.glob("*/step.json")) if steps.is_dir() else []


def test_an_empty_work_area_carries_every_published_step(tmp_path, caplog) -> None:
    """(a) published 3 steps, new work area, 1 table appended: adopted 3, remade 0, new 1, and
    the chain equals one made from scratch, step for step, byte for byte."""
    caplog.set_level(logging.INFO)
    root = tmp_path / "carried"
    make_chain(root)
    first = _run(root)
    assert "adopted 0, reused 0, remade 0, new 3;" in _steps_line(caplog)

    publish(root / "store", [make_table(k) for k in range(4)])
    _respec(root, 4, first, "work2")  # another machine: no step records
    chainjob.check(chainjob.load_chain_spec(root / "chain-job.toml"))
    assert "PLAN: chains/" in caplog.text
    assert "carry 3 of 3 step(s) (every published step carried), remake 0, new 1" in caplog.text
    second = _run(root)
    assert "CARRIED 3 of 3 published step(s)" in caplog.text
    line = _steps_line(caplog)
    assert ": 4 steps, adopted 3, reused 0, remade 0, new 1;" in line, line

    scratch = _from_scratch(tmp_path / "scratch", [make_table(k) for k in range(4)])
    assert _chosen(root, second) == scratch
    assert _chosen(root, second)[:3] == _chosen(root, first)

    store = Store.open(root / "store")
    vdir = store.dataset_dir("chains", CHAIN) / "versions" / second
    doc = json.loads((vdir / "chain.json").read_text())
    assert doc["continued_from"]["plan"]["version"] == first
    assert doc["continued_from"]["adopted"] == 3
    assert [s["reused"] for s in doc["steps"]] == [True, True, True, False]
    prov = json.loads((vdir / "PROVENANCE.json").read_text())
    assert prov["parameters"]["continued_from"]["adopted"] == 3
    assert any(first in json.dumps(i) for i in prov["inputs"])  # the carried version is an input


def test_a_revised_middle_table_stops_before_anything_is_computed(tmp_path, caplog) -> None:
    """(b) table 1 revised: the preflight and the job STOP, saying which table, which step, how
    many steps a re-run makes, their recorded wall and what changed; nothing is computed."""
    make_chain(tmp_path)
    first = _run(tmp_path)
    publish(tmp_path / "store", _revised())
    _respec(tmp_path, 4, first, "work2")
    spec = tmp_path / "chain-job.toml"
    with pytest.raises(job.JobError) as stopped:
        chainjob.check(chainjob.load_chain_spec(spec))
    text = str(stopped.value)
    table = make_table(1).table_id
    assert f"table {table} (step 1) was REVISED" in text
    assert "changed: cells changed" in text
    assert "A re-run from it makes 3 step(s), 2 of them already published" in text
    assert re.search(r"took [0-9.]+ h \([0-9]+ s\) wall as recorded \(CPU is not recorded\)", text)
    assert "[[tables.rerun_from]]" not in text and "rerun_from = [" in text
    with pytest.raises(job.JobError, match="was REVISED"):
        chainjob.run(chainjob.load_chain_spec(spec), spec)
    assert _computed(tmp_path / "work2") == []
    # the chain itself stops too, before its pipeline runs, whoever starts it
    Work.create(tmp_path / "work2")
    with pytest.raises(carry.EarlierStartError, match="was REVISED"):
        chain_main([str(tmp_path / "chains" / f"{CHAIN}.toml"), str(tmp_path / "run.toml")])
    assert _computed(tmp_path / "work2") == []


def test_an_acknowledged_revision_carries_up_to_it_and_remakes_from_it(tmp_path, caplog) -> None:
    """(c) with [[tables.rerun_from]] naming the revised table at its new hash: step 0 carried,
    steps 1-2 remade, step 3 new; equal to a from-scratch run on the revised tables."""
    caplog.set_level(logging.INFO)
    root = tmp_path / "carried"
    make_chain(root)
    first = _run(root)
    caplog.clear()
    publish(root / "store", _revised())
    _respec(root, 4, first, "work2")
    spec = root / "chain-job.toml"
    with pytest.raises(job.JobError) as stopped:
        chainjob.check(chainjob.load_chain_spec(spec))
    sha = re.search(r'table_sha256 = "([0-9a-f]{64})"', str(stopped.value))
    assert sha is not None
    chain = root / "chains" / f"{CHAIN}.toml"
    chain.write_text(
        chain.read_text() + f'\n[[tables.rerun_from]]\ntable = "{make_table(1).table_id}"\n'
        f'table_sha256 = "{sha.group(1)}"\ndecided = "test, 8 Dec: the revision matters"\n'
    )
    second = _run(root)
    line = _steps_line(caplog)
    assert ": 4 steps, adopted 1, reused 0, remade 2, new 1;" in line, line
    scratch = _from_scratch(tmp_path / "scratch", _revised())
    assert _chosen(root, second) == scratch
    assert _chosen(root, second)[0] == _chosen(root, first)[0]
    vdir = Store.open(root / "store").dataset_dir("chains", CHAIN) / "versions" / second
    carried = json.loads((vdir / "chain.json").read_text())["continued_from"]
    assert carried["plan"]["acknowledged"]["decided"] == "test, 8 Dec: the revision matters"
    assert carried["plan"]["divergence"]["kind"] == "revised"


def test_an_acknowledgement_that_matches_nothing_is_refused(tmp_path) -> None:
    make_chain(tmp_path)
    first = _run(tmp_path)
    publish(tmp_path / "store", [make_table(k) for k in range(4)])
    _respec(tmp_path, 4, first, "work2")
    chain = tmp_path / "chains" / f"{CHAIN}.toml"
    chain.write_text(
        chain.read_text() + f'\n[[tables.rerun_from]]\ntable = "{make_table(1).table_id}"\n'
        f'table_sha256 = "{"0" * 64}"\ndecided = "test"\n'
    )
    with pytest.raises(job.JobError, match="matches nothing is an error"):
        chainjob.check(chainjob.load_chain_spec(tmp_path / "chain-job.toml"))


def test_a_published_step_without_its_record_is_refused(tmp_path) -> None:
    """(d) the published version lacks step 1's provenance (its key): refused, naming it; never
    silently recomputed. The preflight checks every key as carrying will (Q694), so it refuses
    before anything is carried or run."""
    make_chain(tmp_path)
    first = _run(tmp_path)
    vdir = Store.open(tmp_path / "store").dataset_dir("chains", CHAIN) / "versions" / first
    gone = vdir / "steps" / "0001" / "step.json.provenance.json"
    gone.parent.chmod(0o755)
    gone.unlink()
    publish(tmp_path / "store", [make_table(k) for k in range(4)])
    _respec(tmp_path, 4, first, "work2")
    with pytest.raises(job.JobError, match=r"step 1: no steps/0001/step.json.provenance.json"):
        _run(tmp_path)
    assert _computed(tmp_path / "work2") == []  # stopped at the preflight: nothing carried or run


def test_a_new_dataset_carries_nothing(tmp_path, caplog) -> None:
    """target = new: no published version, so the plan and the carry stay out of the way."""
    caplog.set_level(logging.INFO)
    make_chain(tmp_path)
    _run(tmp_path)
    assert "adopted 0, reused 0, remade 0, new 3;" in _steps_line(caplog)
    assert "PLAN:" not in caplog.text and "CARRIED" not in caplog.text


# marks one of the synthetic sera, so the ferret-only policy acts and keys the steps
MARKS_ONE = (
    "field\tpattern\tkind\treason\tevidence\nname\tTEST-SR-3\tpooled test serum\tsynthetic\ttests\n"
)


def _markers_keyed(root: Path, version: str) -> int:
    """How many published steps key on the non-ferret markers (the test's positive control)."""
    vdir = Store.open(root / "store").dataset_dir("chains", CHAIN) / "versions" / version
    provs = sorted(vdir.glob("steps/*/step.json.provenance.json"))
    return sum("non_ferret_sera" in json.loads(p.read_text())["parameters"] for p in provs)


def test_a_moved_markers_file_carries_every_published_step(tmp_path, caplog) -> None:
    """Q694: the markers file read from another folder (another data extract, another site) is
    the same key, so every published step is carried; the PLAN says so before the run."""
    caplog.set_level(logging.INFO)
    make_chain(tmp_path)
    (tmp_path / "markers.tsv").write_text(MARKS_ONE)  # so the policy removes a serum
    first = _run(tmp_path)
    assert _markers_keyed(tmp_path, first) > 0  # the markers are in the keys at all
    moved = tmp_path / "another-extract" / "rules" / "markers.tsv"
    moved.parent.mkdir(parents=True)
    moved.write_text(MARKS_ONE)
    chain = tmp_path / "chains" / f"{CHAIN}.toml"
    chain.write_text(chain.read_text().replace(str(tmp_path / "markers.tsv"), str(moved)))
    (tmp_path / "markers.tsv").unlink()  # the old path is gone, as after a rename
    publish(tmp_path / "store", [make_table(k) for k in range(4)])
    _respec(tmp_path, 4, first, "work2")
    caplog.clear()
    chainjob.check(chainjob.load_chain_spec(tmp_path / "chain-job.toml"))
    assert "carry 3 of 3 step(s) (every published step carried), remake 0, new 1" in caplog.text
    _run(tmp_path)
    assert "CARRIED 3 of 3 published step(s)" in caplog.text
    line = _steps_line(caplog)
    assert ": 4 steps, adopted 3, reused 0, remade 0, new 1;" in line, line


def test_a_stop_no_acknowledgement_covers_fails_the_preflight(tmp_path, caplog) -> None:
    """Changed step parameters stop carrying at step 0. The tables-only plan saw nothing; the
    key check sees it, says how many steps the run would carry, and the preflight fails before
    any allocation is spent remaking published steps (Q694)."""
    caplog.set_level(logging.INFO)
    make_chain(tmp_path)
    first = _run(tmp_path)
    chain = tmp_path / "chains" / f"{CHAIN}.toml"
    chain.write_text(chain.read_text().replace("scratch_starts = 3", "scratch_starts = 4"))
    publish(tmp_path / "store", [make_table(k) for k in range(4)])
    _respec(tmp_path, 4, first, "work2")
    stop = r"would carry 0 of 3 .*step 0: parameters changed \(options\)"
    with pytest.raises(job.JobError, match=stop):
        chainjob.check(chainjob.load_chain_spec(tmp_path / "chain-job.toml"))
    assert not (tmp_path / "work2" / "chains").exists()  # nothing was carried or run
