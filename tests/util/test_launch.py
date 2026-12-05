"""af.util.launch: a publish names its run config, command, job and host."""

import datetime
import hashlib
import json
from pathlib import Path

from af.store import Provenance, Store
from af.util.launch import launch_record

T0 = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)


def test_the_record_keeps_the_config_whole_and_the_job_when_there_is_one(tmp_path: Path) -> None:
    run = tmp_path / "run.toml"
    run.write_text('[paths]\nstore = "s"\n')
    site = tmp_path / "site.toml"
    site.write_text("host = 'x'\n")
    record = launch_record("af.test", run, site=site, environ={"SLURM_JOB_ID": "12", "HOME": "/h"})
    assert record["launcher"] == "af.test"
    assert record["run_config"] == {
        "path": str(run.resolve()),
        "sha256": hashlib.sha256(run.read_bytes()).hexdigest(),
        "text": run.read_text(),
    }
    assert record["slurm"] == {"SLURM_JOB_ID": "12"}  # the scheduler's facts only
    assert "text" not in record["site"]  # a site file holds HPC specifics: by hash only
    assert launch_record("af.test", run, environ={})["slurm"] is None


def test_a_launch_record_changes_no_version_id(tmp_path: Path) -> None:
    def publish(root: Path, launch: dict | None) -> tuple[str, dict]:
        store = Store.create(root)
        with store.build("trees", "h3/x") as build:
            (build.path / "tree.nwk").write_text("(a,b);")
            prov = Provenance("s", (), {}, T0, T0, launch=launch)
            ref = build.publish(prov)
        return ref.version, json.loads((store.version_dir(ref) / "PROVENANCE.json").read_text())

    run = tmp_path / "run.toml"
    run.write_text("x = 1\n")
    plain, plain_prov = publish(tmp_path / "a", None)
    launched, prov = publish(tmp_path / "b", launch_record("af.test", run, environ={}))
    assert plain == launched
    assert "launch" not in plain_prov and prov["launch"]["run_config"]["text"] == "x = 1\n"
