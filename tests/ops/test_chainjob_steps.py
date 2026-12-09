"""A chain sent as per-step jobs (af.ops.steps, Q533) publishes what one job publishes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from af.ops import job, steps
from af.store import Store

from .test_chainjob import CHAIN, make_chain

pytest.importorskip("af.map.optimise")


def published(base: Path) -> dict[str, bytes]:
    """Every file of the chain's current version. The provenance sidecars name when a step ran
    and the absolute paths, which differ between any two runs (two single jobs too): those
    fields are blanked and the base directory named ``<base>``, all else kept (as 07's
    tests/chain/test_arms.py compares)."""
    store = Store.open(base / "store")
    ref = store.current("chains", CHAIN)
    root = store.root / "chains" / CHAIN / ref.version
    out = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    for name in [k for k in out if k.endswith(".provenance.json")]:
        doc = json.loads(out[name])
        doc["started"] = doc["finished"] = None
        out[name] = json.dumps(doc, sort_keys=True).replace(str(base), "<base>").encode()
    return out


def test_the_jobs_publish_the_single_jobs_chain(tmp_path) -> None:
    jobs, one = make_chain(tmp_path / "jobs"), make_chain(tmp_path / "one")
    plan = steps.plan_steps(2)  # three tables: step 0 and two merge steps
    for node in plan:
        assert job.main([str(jobs), *steps.job_args(node)]) == 0, node.name
    # the single job, rerun as the publishing job reruns, so chain.json's "reused" flags agree
    from af.chain.__main__ import main as chain_main
    from af.store.work import Work

    Work.create(tmp_path / "one" / "work")
    chain, run = tmp_path / "one" / "chains" / f"{CHAIN}.toml", tmp_path / "one" / "run.toml"
    assert chain_main([str(chain), str(run)]) == 0
    assert job.main([str(one)]) == 0
    a, b = published(tmp_path / "jobs"), published(tmp_path / "one")
    assert sorted(a) == sorted(b)
    differ = sorted(k for k in a if a[k] != b[k])
    assert differ == [], differ


def test_a_step_job_refuses_out_of_order_with_a_stop_line(tmp_path, capsys) -> None:
    spec = make_chain(tmp_path)
    assert job.main([str(spec), "--step", "1", "--arm", "inc"]) == 1
    assert "STOP: " in (out := capsys.readouterr().out) and "first job has not run" in out, out
    first = ["--step", "0", "--arm", "first"]
    assert job.main([str(spec), *first]) == 0
    assert job.main([str(spec), "--step", "2", "--arm", "inc"]) == 1  # step 1 is not made
    assert "STOP: step 2 inc:" in capsys.readouterr().out


@pytest.mark.parametrize(
    "args",
    [
        ["--step", "1"],
        ["--arm", "inc"],
        ["--step", "1", "--arm", "publish"],
        ["--step", "0", "--arm", "first", "--check"],
    ],
)
def test_bad_step_arguments_are_refused(tmp_path, args) -> None:
    spec = make_chain(tmp_path)
    with pytest.raises(SystemExit):
        job.main([str(spec), *args])


def test_submit_plans_on_the_site_and_a_resubmission_is_the_rest(tmp_path, monkeypatch) -> None:
    """``python -m af.ops.steps submit`` as the site runs it, under a fake sbatch: the recorded
    jobs are then run in order as the scheduler would. Half way, the rest are lost (as when an
    arm fails and the scheduler cancels what needed it); submitted again, the plan is what the
    work area does not hold (af.chain.arms.made_jobs, Q532), and the chain publishes."""
    import os
    import subprocess
    import sys

    spec = make_chain(tmp_path)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "sbatch").write_text(
        f"#!/bin/bash\ncd {tmp_path}\n"
        "c=$(cat count 2>/dev/null || echo 100); c=$((c + 1)); echo $c > count\n"
        'for a in "$@"; do printf "%s\\0" "$a"; done > "argv-$c"\necho "$c"\n'
    )
    (bin_dir / "squeue").write_text("#!/bin/bash\n")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.chdir(tmp_path)
    args = [
        "submit", str(spec), "--scheduler", "slurm", "--prefix", "t", "--python", sys.executable,
        "--order", "together", "--arm-options", "-c 1", "--choose-options", "-c 1",
    ]  # fmt: skip
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": os.pathsep.join(sys.path)}

    def run_recorded(first: int, last: int) -> list[str]:
        names = []
        for c in range(first, last + 1):
            argv = (tmp_path / f"argv-{c}").read_bytes().split(b"\0")[:-1]
            wrap = argv[argv.index(b"--wrap") + 1].decode()
            names.append(next(a.decode() for a in argv if a.startswith(b"--job-name=")))
            done = subprocess.run(["/bin/bash", "-c", wrap], cwd=tmp_path, env=env, check=False,
                                  capture_output=True, text=True)  # fmt: skip
            assert done.returncode == 0 and "JOB EXIT=0" in done.stdout, done.stdout[-2000:]
        return names

    assert steps.main(args) == 0
    jobs = steps.read_jobs(tmp_path / steps.JOBS_FILE)
    assert [n for n, _ in jobs][:4] == ["first-0000", "scr-0001", "inc-0001", "choose-0001"]
    run_recorded(101, 104)  # step 0 and step 1 made; the rest never ran
    assert steps.main(args) == 0
    again = [n for n, _ in steps.read_jobs(tmp_path / steps.JOBS_FILE)]
    assert again == ["scr-0002", "inc-0002", "choose-0002", "publish"]
    assert run_recorded(109, 112)[-1] == "--job-name=t-publish"
    assert Store.open(tmp_path / "store").current("chains", CHAIN) is not None


SHAPES = (
    "[jobs.chains]\ncpus = 4\nmemory_gb = 2\ntime_minutes = 9\n"
    "[jobs.chain-choose]\ncpus = 1\nmemory_gb = 1\ntime_minutes = 5\n"
)
RECORDING_SBATCH = """#!/bin/bash
c=$(cat {d}/count 2>/dev/null || echo 500); c=$((c + 1)); echo $c > {d}/count
for a in "$@"; do printf "%s\\0" "$a"; done > {d}/argv-$c
echo "$c"
"""


def test_the_line_sends_checks_once_and_submits_every_job(tmp_path) -> None:
    """af.ops.stepline on a mock site (tests/ops/sites.py), its sbatch only recording: the files
    are sent, the job's checks run once, the plan is made on the site, and every job is
    submitted with its shape and its dependencies; the line returns and runs once."""
    from af.ops import line, stepline

    from .sites import make_site, run

    spec = make_chain(tmp_path / "a")
    site_path, env = make_site(tmp_path / "s")
    site_path.write_text(site_path.read_text() + SHAPES)
    (tmp_path / "s" / "stubs" / "sbatch").write_text(RECORDING_SBATCH.replace("{d}", str(tmp_path)))
    site = line.load_site(site_path)
    text = stepline.steps_line(spec, site, order="together")
    assert "choices 1 CPU, 1G, limit 5 min" in text and "excluding n1,n2" in text
    command = text.rstrip("\n").rsplit("\n", 1)[-1]
    done = run(command, env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "CHECKED chain-job" in done.stdout
    assert "PLAN 8 job(s): steps 0..2, 0 made, order together" in done.stdout
    assert "STEP JOBS SUBMITTED 8 of 8" in done.stdout
    calls = [(tmp_path / f"argv-{c}").read_bytes().split(b"\0")[:-1] for c in range(501, 509)]
    names = [next(a for a in c if a.startswith(b"--job-name=")).decode() for c in calls]
    assert names[0] == "--job-name=af-ops-chain-job-first-0000"
    choose = calls[names.index("--job-name=af-ops-chain-job-choose-0001")]
    assert b"-c" in choose and choose[choose.index(b"-c") + 1] == b"1"
    assert b"--dependency=afterok:503:502" in choose or b"--dependency=afterok:502:503" in choose
    assert all(b"--exclude=n1,n2" in c and b"--kill-on-invalid-dep=yes" in c for c in calls)
    again = run(command, env)
    assert again.returncode != 0 and "this line already ran" in again.stdout
    status = run(stepline.status_line(spec, site).rstrip("\n").rsplit("\n", 1)[-1], env)
    # the mock site has no accounting command: a query that cannot run STOPs, never reads as done
    assert status.returncode == 2 and "sacct" in status.stdout, status.stdout


def test_the_steps_line_sets_no_time_limit_unless_a_shape_names_one(tmp_path) -> None:
    from af.ops import line, stepline

    from .sites import make_site

    spec = make_chain(tmp_path / "a")
    site_path, _ = make_site(tmp_path / "s")
    site_path.write_text(
        site_path.read_text() + "[jobs.chains]\ncpus = 4\nmemory_gb = 2\n"
        "[jobs.chain-choose]\ncpus = 1\nmemory_gb = 1\n"
    )
    text = stepline.steps_line(spec, line.load_site(site_path), order="together")
    assert " -t " not in text and "--time" not in text
    assert "Arms 4 CPU, 2G, NO time limit; choices 1 CPU, 1G, NO time limit" in text


def test_the_line_needs_a_choose_shape_and_a_chain(tmp_path) -> None:
    from af.ops import line, stepline

    from .sites import make_site

    spec = make_chain(tmp_path / "a")
    site_path, _ = make_site(tmp_path / "s")
    site_path.write_text(site_path.read_text() + SHAPES.split("[jobs.chain-choose]")[0])
    with pytest.raises(ValueError, match="chain-choose"):
        stepline.steps_line(spec, line.load_site(site_path), order="together")
