"""af.ops.job: the checks before a tree build, the gates before publish, the spec on record."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from af.ops import job
from af.store import Store
from af.tree import gates

from .jobs import write_scratch, write_seeded, write_spec


def test_the_checks_pass_on_a_ready_run(weekly) -> None:
    job.check(job.load_spec(write_spec(weekly)))


def test_every_failed_check_is_reported_at_once(weekly) -> None:
    (weekly["root"] / "work-next").mkdir()
    spec = job.load_spec(write_spec(weekly, pins={"export/export.json": "0" * 64}))
    spec = job.TreeJobSpec(**{**spec.__dict__, "previous": "ffffffffffffffff"})
    with pytest.raises(job.JobError) as refusal:
        job.check(spec)
    text = str(refusal.value)
    assert text.startswith("3 check(s) failed")
    assert "work area" in text and "CURRENT is" in text and "pinned 0000" in text


def test_a_clone_away_from_the_pin_or_changed_is_refused(weekly) -> None:
    clone = weekly["root"] / "clones" / "synthetic_HA"
    (clone / "stray.txt").write_text("local change\n")
    with pytest.raises(job.JobError, match="has local changes"):
        job.check(job.load_spec(write_spec(weekly)))


def test_a_trunk_pair_failing_on_the_previous_tree_stops_the_run(weekly) -> None:
    pair = '[[trunk_previous]]\nparent = "P"\nchild = "P.9"\nstates = ["1A"]\nlimit = 0\n'
    path = write_spec(weekly)
    path.write_text(path.read_text().replace("trunk_previous = []\n", "") + pair)
    spec = job.load_spec(path)
    with pytest.raises(job.JobError, match=r"trunk P > P\.9"):
        job.check(spec)
    assert not (weekly["root"] / "work-next").exists()  # nothing ran


def test_a_tree_the_populate_gate_refuses_is_not_published(weekly) -> None:
    """Five synthetic leaves record no clock slope or placement: MISSING is a failure."""
    path = write_spec(weekly)
    with pytest.raises(job.JobError, match=r"(?s)not published:.*clock slope/yr: not recorded"):
        job.run(job.load_spec(path), path)
    store = Store.open(weekly["root"] / "store")
    assert store.current("trees", "h3/weekly").version == weekly["previous"]


def test_the_job_publishes_and_records_its_spec(weekly, monkeypatch) -> None:
    seen = []

    def passing(i6: Path, *args: object, **kwargs: object) -> gates.Report:
        seen.append((i6, args, kwargs))
        return gates.Report(verdict="GATE PASS")

    monkeypatch.setattr(job.gates, "gate_populate", passing)
    path = write_spec(weekly)
    version = job.run(job.load_spec(path), path)
    store = Store.open(weekly["root"] / "store")
    assert version != weekly["previous"]
    assert store.current("trees", "h3/weekly").version == version
    # the gate read the populate directory, with the config's own pin and placement limit
    (i6, args, kwargs) = seen[0]
    assert i6.name == "weekly" and i6.parent.name == "populate"
    assert args[2] == weekly["pin"] and kwargs == {"placement": -1.0}
    provenance = store.version_dir(store.current("trees", "h3/weekly")) / "PROVENANCE.json"
    launch = json.loads(provenance.read_text())["launch"]
    assert launch["launcher"] == "af.ops.job"
    assert launch["spec"]["text"] == path.read_text()
    assert launch["run_config"]["path"] == str(weekly["config"].resolve())


def test_the_command_line_stops_with_one_line(weekly, capsys) -> None:
    path = write_spec(weekly)
    assert job.main([str(path), "--check"]) == 0
    assert "CHECK ONLY" in capsys.readouterr().out
    (weekly["root"] / "work-next").mkdir()
    assert job.main([str(path), "--check"]) == 1
    assert capsys.readouterr().out.startswith("STOP: 1 check(s) failed")


def _passing(monkeypatch) -> None:
    monkeypatch.setattr(
        job.gates, "gate_populate", lambda *a, **k: gates.Report(verdict="GATE PASS")
    )


def test_a_build_seeded_from_another_datasets_version(weekly, monkeypatch) -> None:
    """00-v35, 6 Dec: a shipped-leaf-set tree seeds from its round's fidelity tree."""
    _passing(monkeypatch)
    path = write_seeded(weekly)
    version = job.run(job.load_spec(path), path)
    store = Store.open(weekly["root"] / "store")
    seeded = store.current("trees", "h3/seeded")
    assert seeded.version == version
    assert store.current("trees", "h3/weekly").version == weekly["previous"]  # untouched
    # the seed is a store input of the published version: the chain survives in the store
    provenance = json.loads((store.version_dir(seeded) / "PROVENANCE.json").read_text())
    stored = [i["store"] for i in provenance["inputs"] if i.get("store", {}).get("kind") == "trees"]
    assert [(i["dataset"], i["version"]) for i in stored] == [("h3/weekly", weekly["previous"])]
    # a second build must name the CURRENT it supersedes
    shutil.rmtree(weekly["root"] / "work-next")
    with pytest.raises(job.JobError, match=r"target is new, but .* exists \(CURRENT"):
        job.check(job.load_spec(path))
    with pytest.raises(job.JobError, match="not the target 0000"):
        job.check(job.load_spec(write_seeded(weekly, target="0" * 16)))
    job.check(job.load_spec(write_seeded(weekly, target=version)))


def test_new_refuses_a_dataset_directory_left_by_a_failed_publish(weekly) -> None:
    (weekly["root"] / "store" / "trees" / "h3" / "seeded").mkdir(parents=True)
    with pytest.raises(job.JobError, match=r"target is new, but .* exists \(CURRENT none\)"):
        job.check(job.load_spec(write_seeded(weekly)))


def test_a_seed_is_named_in_full_and_must_be_present(weekly) -> None:
    with pytest.raises(job.JobError, match="is not the prefix of its manifest hash"):
        job.check(job.load_spec(write_seeded(weekly, seed={"manifest_sha256": "f" * 64})))
    wrong = Store.open(weekly["root"] / "store").current("trees", "h3/weekly").version + "0" * 48
    with pytest.raises(job.JobError, match="manifest hash .* does not match the reference"):
        job.check(job.load_spec(write_seeded(weekly, seed={"manifest_sha256": wrong})))
    absent = {"version": "a" * 16, "manifest_sha256": "a" * 64}
    with pytest.raises(job.JobError, match="version not in this store"):
        job.check(job.load_spec(write_seeded(weekly, seed=absent)))


def test_previous_and_seed_are_exclusive(weekly) -> None:
    path = write_seeded(weekly)
    path.write_text(f'previous = "{weekly["previous"]}"\n' + path.read_text())
    with pytest.raises(Exception, match="at most one of previous"):
        job.load_spec(path)
    path = write_spec(weekly)
    path.write_text('target = "new"\n' + path.read_text())
    with pytest.raises(Exception, match="target goes with seed"):
        job.load_spec(path)


def test_the_store_marker_busy_and_cmaple_are_checked(weekly) -> None:
    from af.store import busy

    path = write_spec(weekly)
    text = path.read_text().replace("cmaple_in_release = false", "cmaple_in_release = true")
    path.write_text('store_marker = "FIDELITY-STORE"\n' + text)
    store = weekly["root"] / "store"
    with busy.batch(store, "another", ["trees/h3/weekly"]), pytest.raises(job.JobError) as refusal:
        job.check(job.load_spec(path))
    text = str(refusal.value)
    assert text.startswith("3 check(s) failed")
    assert "has no FIDELITY-STORE" in text and "another (BUSY)" in text
    assert "not this release's" in text


def test_the_notes_are_printed_first(weekly, caplog) -> None:
    import logging

    path = write_spec(weekly)
    path.write_text('notes = ["DECLARED: a difference"]\n' + path.read_text())
    with caplog.at_level(logging.INFO):
        job.check(job.load_spec(path))
    assert caplog.messages[0] == "NOTE: DECLARED: a difference"


def test_a_seed_of_another_subtype_is_refused(weekly) -> None:
    """05, 6 Dec: an h1 spec pointing at a B/Vic tree must stop at the checks."""
    with pytest.raises(job.JobError, match="seed trees/h1/weekly is not a h3 tree"):
        job.check(job.load_spec(write_seeded(weekly, seed={"dataset": "h1/weekly"})))


def test_a_damaged_seed_is_reported_with_the_other_failures(weekly) -> None:
    store = Store.open(weekly["root"] / "store")
    tree = store.version_dir(store.current("trees", "h3/weekly")) / "tree.nwk"
    tree.chmod(0o644)
    tree.write_text("(a,b);\n")
    spec = job.load_spec(write_seeded(weekly))
    spec = job.TreeJobSpec(**{**spec.__dict__, "pins": [job.Pin(spec.pins[0].path, "0" * 64)]})
    with pytest.raises(job.JobError) as refusal:
        job.check(spec)
    text = str(refusal.value)
    assert text.startswith("2 check(s) failed") and "does not match its manifest" in text
    assert "pinned 0000" in text


def test_a_skipped_stage_in_a_fresh_work_area_stops_the_job(weekly, monkeypatch) -> None:
    """05, 6 Dec: nothing can be legitimately skipped there; a skip means a stale record."""
    from types import SimpleNamespace

    from af.tree import stages

    def outcomes(*args: object, until: str, **kwargs: object) -> dict:
        names = ["build", "asr", "populate"] + (["publish"] if until == "publish" else [])
        status = {"asr": "skipped"} if until == "populate" else {"publish": "skipped"}
        return {"h3": [SimpleNamespace(name=n, status=status.get(n, "ran")) for n in names]}

    monkeypatch.setattr(stages, "run", outcomes)
    spec = job.load_spec(write_spec(weekly))
    with pytest.raises(job.JobError, match="until populate: asr skipped"):
        job._stages(spec, "populate", ran=None)
    with pytest.raises(job.JobError, match="until publish: publish skipped"):
        job._stages(spec, "publish", ran={"publish"})


def test_a_renamed_version_directory_records_no_store_ref(weekly) -> None:
    from af.tree.stages import store_version_of

    store = Store.open(weekly["root"] / "store")
    version = store.version_dir(store.current("trees", "h3/weekly"))
    assert store_version_of(store, version / "tree.nwk") is not None
    renamed = version.parent / ("f" * 16)
    shutil.copytree(version, renamed)
    assert store_version_of(store, renamed / "tree.nwk") is None
    assert store_version_of(store, weekly["root"] / "export" / "export.json") is None


def test_a_tree_built_from_scratch_is_published_with_no_tree_input(weekly, monkeypatch) -> None:
    """Sarah, Q505 (7 Dec 2026): a tree rebuilt without inheriting an earlier one's topology."""
    _passing(monkeypatch)
    path = write_scratch(weekly)
    spec = job.load_spec(path)
    assert spec.from_scratch
    version = job.run(spec, path)
    store = Store.open(weekly["root"] / "store")
    built = store.current("trees", "h3/scratch")
    assert built.version == version
    assert store.current("trees", "h3/weekly").version == weekly["previous"]  # untouched
    provenance = json.loads((store.version_dir(built) / "PROVENANCE.json").read_text())
    stored = [i["store"] for i in provenance["inputs"] if i.get("store", {}).get("kind") == "trees"]
    assert stored == []  # no tree it started from
    shutil.rmtree(weekly["root"] / "work-next")
    with pytest.raises(job.JobError, match=r"target is new, but .* exists \(CURRENT"):
        job.check(job.load_spec(path))
    job.check(job.load_spec(write_scratch(weekly, target=version)))


def test_from_scratch_refuses_a_run_config_that_names_a_previous_tree(weekly) -> None:
    with pytest.raises(job.JobError, match="from scratch, but the run config's previous is"):
        job.check(job.load_spec(write_scratch(weekly, keep_previous=True)))


def test_from_scratch_needs_a_target_and_no_trunk_pairs_on_a_starting_tree() -> None:
    def spec(trunk: list[job.TrunkPair], **named: Any) -> job.TreeJobSpec:
        return job.TreeJobSpec(Path("run.toml"), "h3", [], trunk, [], **named)

    with pytest.raises(ValueError, match="target goes with seed or from scratch"):
        spec([])
    pair = job.TrunkPair(parent="P", child="C", states=["1A"], limit=0)
    with pytest.raises(ValueError, match="trunk_previous must be empty"):
        spec([pair], target="new")
    assert spec([], target="new").from_scratch
    with pytest.raises(ValueError, match="never with previous"):
        spec([], previous="a" * 16, target="new")


@pytest.mark.parametrize("inner", ["none", "chain"])
def test_a_terminated_job_exits_143_through_run_main(tmp_path, inner: str) -> None:
    """SIGTERM (a scheduler cancel or time limit) stops ``python -m af.ops.job`` as it stops
    ``python -m af.chain``: "Exiting with 143" and that status. Before, with the chain's own
    handler active ("chain"), it was a bare Terminated traceback and status 1; outside it
    ("none"), an instant kill that ran no ``finally``."""
    import subprocess
    import sys

    sleep = (
        "    with signals_as_exceptions():\n        time.sleep(30)\n"
        if inner == "chain"
        else "    time.sleep(30)\n"
    )
    script = (
        "import os, signal, time\n"
        "import af.ops.job as job\n"
        "from af.run.job import signals_as_exceptions\n"
        "def main(argv=None):\n"
        "  try:\n"
        "    os.kill(os.getpid(), signal.SIGTERM)\n"
        f"{sleep}"
        "    return 0\n"
        "  finally:\n"
        "    print('FINALLY RAN', flush=True)\n"
        "job.main = main\n"
        "job.entry()\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 143, done.stdout + done.stderr
    assert "FINALLY RAN" in done.stdout
    assert "terminated by SIGTERM" in done.stderr and "Exiting with 143" in done.stderr
    assert "Traceback" not in done.stderr
