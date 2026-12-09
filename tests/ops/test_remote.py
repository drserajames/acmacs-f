"""af.ops.remote status: the probe runs here with bash on a fake site tree, with stand-ins for
the scheduler's commands, so what it finds, what it shows and what it refuses are all real."""

from __future__ import annotations

import os
import stat
import subprocess
import time
from pathlib import Path

import pytest

from af.ops.line import Site, load_site
from af.ops.remote import STATUS_END, RemoteError, parse, probe, shown, status

SACCT = """#!/bin/bash
# sacct -n -X -P -j <id> -o ...
while [ $# -gt 0 ]; do [ "$1" = -j ] && j=$2; shift; done
case $j in
  101) echo 'RUNNING|node1|01:02:03|1-02:00:00|0:0|Unknown' ;;
  102) echo 'COMPLETED|node2|05:00:00|1-02:00:00|0:0|2026-12-01T10:00:00' ;;
esac
"""

SQUEUE = """#!/bin/bash
echo 'tester|101|af-ops-a|RUNNING|node1'
echo 'tester|555|merge-x|PENDING|'
echo 'someone|777|theirs|RUNNING|node3'
"""


def _exe(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _site_tree(tmp: Path) -> tuple[Site, Path]:
    root, bin_ = tmp / "site", tmp / "bin"
    bin_.mkdir()
    _exe(bin_ / "sacct", SACCT)
    _exe(bin_ / "squeue", SQUEUE)
    now = time.time()
    for name, job, age_days in (("a", "101", 0.1), ("b", "102", 10), ("c", "103", 1)):
        d = root / "ops" / name
        d.mkdir(parents=True)
        (d / "JOB").write_text(job + "\n")
        work = root / f"work-{name}"
        (d / "run.toml").write_text(f'threads = 2\n[paths]\nwork = "{work}"  # a comment\n')
        os.utime(d / "JOB", (now - age_days * 86400,) * 2)
    for n in (1, 2):  # a's work area: two steps done
        step = root / "work-a" / "chains" / "x" / "steps" / f"{n:03d}"
        step.mkdir(parents=True)
        (step / "step.json").write_text("{}")
    (root / "work-a" / "chains" / "x" / "step.json").write_text("{}")  # not under steps/
    (root / "ops" / "b" / "job-102.out").write_text(
        "starting\nPUBLISHED chains/x/y@abcdef0123456789\nJOB EXIT=0\n"
    )
    (root / "ops" / "batch-z").mkdir()  # a batch's control files: no JOB, not a job
    site = Site(host="h", root=str(root), release="0" * 12, partition="p", exclude=[], jobs={})
    return site, bin_


def _local(bin_: Path):  # noqa: ANN202
    def run(script: str, root: str) -> subprocess.CompletedProcess[str]:
        env = {"PATH": f"{bin_}:/usr/bin:/bin", "USER": "tester", "HOME": str(bin_)}
        return subprocess.run(["bash", "-s", "--", root], input=script, capture_output=True,
                              text=True, check=False, env=env)  # fmt: skip

    return run


def test_status_finds_every_job_without_a_list_and_shows_the_live_and_recent_ones(
    tmp_path: Path,
) -> None:
    site, bin_ = _site_tree(tmp_path)
    table, raw, found = status(site, "testsite", _local(bin_))
    assert raw.splitlines()[-1] == STATUS_END
    by = {job.name: job for job in found.jobs}
    assert sorted(by) == ["a", "b", "c"]  # batch-z has no JOB: not a job
    assert by["a"].state["state"] == "RUNNING" and by["a"].steps == "2"
    assert by["b"].log == ["PUBLISHED chains/x/y@abcdef0123456789", "JOB EXIT=0"]
    assert by["c"].state == {} and by["c"].steps == "-"  # no accounting record, no work area yet
    assert [j.name for j in shown(found, 3, False)] == ["c", "a"]  # b ended 10 days ago
    assert [j.name for j in shown(found, 3, True)] == ["b", "c", "a"]
    assert "testsite (" in table and "2 of 3 af.ops jobs" in table
    assert "no record" in table and "RUNNING" in table
    assert "555  merge-x  PENDING" in table  # ours, not af.ops's: shown apart
    assert "777" not in table  # someone else's


def test_a_finished_job_shows_its_own_last_word(tmp_path: Path) -> None:
    site, bin_ = _site_tree(tmp_path)
    table, _, _ = status(site, "testsite", _local(bin_), show_all=True)
    row = next(line for line in table.splitlines() if line.startswith("b "))
    assert "COMPLETED" in row and "05:00:00 / 1-02:00:00" in row
    assert row.endswith("PUBLISHED chains/x/y@abcdef0123456789 | JOB EXIT=0")


def test_the_run_config_is_the_one_the_spec_names_not_a_fixed_run_toml(tmp_path: Path) -> None:
    """A tree spec names ``run-<job>.toml``: its work and store come from that file, for the
    job and for its check-only twin, even beside a ``run.toml`` that says otherwise."""
    site, bin_ = _site_tree(tmp_path)
    root = Path(site.root)
    for name in ("tree-x", "tree-x-check"):
        d = root / "ops" / name
        d.mkdir()
        (d / "JOB").write_text("104\n")
        (d / "tree-x.toml").write_text('subtype = "h3"\nrun_config = "run-tree-x.toml"\n')
        (d / "run-tree-x.toml").write_text(
            f'[paths]\nwork = "{root}/work-tree"\nstore = "{root}/store-trees"\n'
        )
        (d / "run.toml").write_text(f'[paths]\nwork = "{root}/wrong"\nstore = "{root}/wrong"\n')
    (root / "work-tree" / "trees" / "steps" / "001").mkdir(parents=True)
    (root / "work-tree" / "trees" / "steps" / "001" / "step.json").write_text("{}")
    _, _, found = status(site, "testsite", _local(bin_))
    by = {job.name: job for job in found.jobs}
    for name in ("tree-x", "tree-x-check"):
        assert by[name].work == f"{root}/work-tree" and by[name].steps == "1"
        assert by[name].store == f"{root}/store-trees"


def test_the_probe_only_reads(tmp_path: Path) -> None:
    site, bin_ = _site_tree(tmp_path)
    root = Path(site.root)

    def snapshot() -> dict[str, tuple[int, float]]:
        return {str(p): (p.stat().st_size, p.stat().st_mtime) for p in root.rglob("*")}

    before = snapshot()
    status(site, "testsite", _local(bin_))
    assert snapshot() == before


def test_a_probe_that_stops_early_is_an_error_not_a_short_table(tmp_path: Path) -> None:
    site, bin_ = _site_tree(tmp_path)

    def cut(script: str, root: str) -> subprocess.CompletedProcess[str]:
        done = _local(bin_)(script, root)
        done.stdout = done.stdout.replace(STATUS_END, "")
        return done

    with pytest.raises(RemoteError, match="did not finish"):
        status(site, "testsite", cut)
    with pytest.raises(RemoteError, match="unknown probe record"):
        parse(f"H\th\t1\nX\tnonsense\n{STATUS_END}\n")

    def failed(script: str, root: str) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess([], 255, "", "ssh: connect to host h: refused")

    with pytest.raises(RemoteError, match="exited 255"):
        status(site, "testsite", failed)


def test_ours_only_when_the_site_says_its_queue_can_be_asked_for_ours() -> None:
    site = Site(host="h", root="/r", release="0" * 12, partition="p", exclude=[], jobs={},
                queue_lists_all_users=False)  # fmt: skip
    script = probe(site)
    assert 'squeue -h -u "$USER"' in script and "%u|" not in script


def test_the_site_names_its_scheduler_and_an_unknown_one_is_refused(tmp_path: Path) -> None:
    text = 'host = "h"\nroot = "/r"\nrelease = "{}"\npartition = "p"\nexclude = []\n'.format(
        "0" * 12
    )
    good, bad = tmp_path / "good.toml", tmp_path / "bad.toml"
    good.write_text(text + "[jobs]\n")
    bad.write_text(text + 'scheduler = "pbs"\n[jobs]\n')
    assert load_site(good).scheduler == "slurm"
    with pytest.raises(ValueError, match="scheduler 'pbs'"):
        load_site(bad)
