"""af.ops.job: the checks before a tree build, the gates before publish, the spec on record."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from af.ops import job
from af.store import Store
from af.tree import gates, stages

from ..tree.test_stages import exported_project, with_clades


def head(clone: Path) -> str:
    done = subprocess.run(
        ["git", "-C", str(clone), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


@pytest.fixture
def weekly(tmp_path: Path) -> dict[str, Path | str]:
    """A weekly h3 tree published from a pinned clone, and a run config for the next one."""
    root = tmp_path / "p"
    config = exported_project(root, purpose=stages.WEEKLY_PURPOSE)
    with_clades(config)
    pin = head(root / "clones" / "synthetic_HA")
    config.write_text(config.read_text() + f'clade_pin = "{pin}"\n')
    stages.run(config)
    previous = Store.open(root / "store").current("trees", "h3/weekly").version
    nxt = root / "next.toml"
    text = config.read_text().replace('work = "work"\n', 'work = "work-next"\n', 1)
    nxt.write_text(text + f'previous = "store/trees/h3/weekly/versions/{previous}/tree.nwk"\n')
    return {"root": root, "config": nxt, "previous": previous, "pin": pin}


def write_spec(weekly: dict, *, pins: dict[str, str] | None = None, trunk: str = "") -> Path:
    root = weekly["root"]
    if pins is None:
        export = root / "export" / "export.json"
        pins = {"export/export.json": hashlib.sha256(export.read_bytes()).hexdigest()}
    lines = [
        f'run_config = "{weekly["config"].name}"',
        'subtype = "h3"',
        f'previous = "{weekly["previous"]}"',
        "trunk_previous = []",
        "trunk_new = []",
    ]
    lines += [f'[[pins]]\npath = "{p}"\nsha256 = "{s}"' for p, s in pins.items()]
    spec = root / "weekly-job.toml"
    spec.write_text("\n".join(lines) + "\n" + trunk)
    return spec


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
