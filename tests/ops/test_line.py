"""af.ops.line: the printed command, run end to end against local stand-ins for the site.

ssh runs its command here with bash, scp copies, squeue reads a file, sbatch runs --wrap and
writes job-<id>.out. Everything else in the line is what a person would run.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from af.ops import line

from .jobs import write_spec

STUBS = {
    "ssh": """#!/bin/bash
while [ "$1" = -o ]; do shift 2; done
shift  # the host
exec bash -c "$1"
""",
    "scp": """#!/bin/bash
while [ "$1" = -o ]; do shift 2; done
dest="${@: -1}"; set -- "${@:1:$(($# - 1))}"
cp "$@" "${dest#*:}"
""",
    "squeue": f"""#!{sys.executable}
import os, sys
args = sys.argv[1:]
jobs = "{{jobs}}"
if "-j" in args:  # is this job still queued or running?
    job = args[args.index("-j") + 1]
    started = os.path.exists(os.path.join(jobs, job))
    if started and not os.path.exists(os.path.join(jobs, job + ".done")):
        print(job if "%i" in args else "RUNNING")
    sys.exit(0)
fmt = args[args.index("-o") + 1]
for line in open("{{queue}}").read().splitlines():
    user, name, node = (line.split() + [""] * 3)[:3]
    print(user, name if fmt == "%u %j" else node)
""",
    "sbatch": f"""#!{sys.executable}
import os, subprocess, sys
args = sys.argv[1:]
out = args[args.index("-o") + 1] if "-o" in args else "job-%j.out"
wrap = args[args.index("--wrap") + 1]
with open("{{argv}}", "a") as record:
    record.write(" ".join(args) + "\\n")
jobs = "{{jobs}}"
os.makedirs(jobs, exist_ok=True)
job = str(4242 + len([f for f in os.listdir(jobs) if "." not in f]))
delay = os.environ.get("STUB_JOB_DELAY", "0")
done = os.path.join(jobs, job + ".done")
script = f"sleep {{delay}}; {{wrap}}; rc=$?; touch {{done}}; exit $rc"
# Detached, as SLURM runs it: its own session, so the submitting connection can die.
proc = subprocess.Popen(
    ["bash", "-c", script], stdout=open(out.replace("%j", job), "w"),
    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
)
open(os.path.join(jobs, job), "w").write(str(proc.pid))
print(job)
""",
}
HASH = f"""#!{sys.executable}
import hashlib, sys
args = [a for a in sys.argv[1:] if not a.startswith("-") and a != "256"]
for a in args:
    print(hashlib.sha256(open(a, "rb").read()).hexdigest() + "  " + a)
"""


def make_site(tmp_path: Path, queue: str = "") -> tuple[Path, dict[str, str]]:
    root = tmp_path / "site"
    python = root / "releases" / "abcdef012345" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    bin_dir = tmp_path / "stubs"
    bin_dir.mkdir()
    (tmp_path / "queue").write_text(queue)
    stubs = dict(STUBS)
    if shutil.which("shasum") is None:
        stubs["shasum"] = HASH
    for name, text in stubs.items():
        path = bin_dir / name
        for key in ("queue", "jobs", "argv"):
            text = text.replace("{" + key + "}", str(tmp_path / key))
        path.write_text(text)
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    site = tmp_path / "site.toml"
    site.write_text(
        f'host = "testsite"\nroot = "{root}"\nrelease = "abcdef012345"\npartition = "p"\n'
        'exclude = ["n1", "n2"]\nrefuse_nodes = ["n9"]\n'
        "poll_seconds = 1\n[jobs.trees]\ncpus = 2\nmemory_gb = 1\ntime_minutes = 5\n"
    )
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "USER": "me"}
    return site, env


def absolute(weekly: dict) -> Path:
    """The run config and spec with absolute paths, as on a site (they are copied away)."""
    root = weekly["root"]
    config = weekly["config"]
    keys = "store|work|nomenclature|alignment|leaves|export|placement_limits|clade_agreement"
    keys += "|clade_conflicts|previous"
    text = re.sub(rf'^({keys}) = "(?!/)', rf'\1 = "{root}/', config.read_text(), flags=re.M)
    config.write_text(text)
    spec = write_spec(weekly)
    spec.write_text(spec.read_text().replace('path = "export/', f'path = "{root}/export/'))
    return spec


def run(command: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", "-c", command], env=env, capture_output=True, text=True)


def test_the_printed_check_line_runs_the_job_checks_on_the_site(weekly, tmp_path) -> None:
    spec = absolute(weekly)
    site, env = make_site(tmp_path)
    text = line.launch_line(spec, line.load_site(site), check_only=True)
    comment, command = text.rstrip("\n").rsplit("\n", 1)
    assert comment.startswith("# af.ops line for weekly-job.toml on testsite: checks only")
    assert "--exclude=n1,n2" in command and "-J af-ops-weekly-job-check" in command
    done = run(command, env)
    assert "CHECK ONLY: every precondition holds" in done.stdout, done.stdout + done.stderr
    assert "SBATCH EXIT=0 job=4242" in done.stdout
    remote = tmp_path / "site" / "ops" / "weekly-job-check"
    assert (remote / "weekly-job.toml").read_bytes() == spec.read_bytes()
    # a line runs once: the log and the remote directory now exist
    assert "STOP" not in done.stdout and done.returncode == 0
    again = run(command, env)
    assert again.returncode != 0 and "CHECK ONLY" not in again.stdout
    assert "STOP: weekly-job-check.log exists: this line already ran" in again.stdout


@pytest.mark.skipif(shutil.which("zsh") is None, reason="no zsh here")
def test_the_line_runs_in_zsh_too(weekly, tmp_path) -> None:
    """The line is pasted into the user's shell, which may be zsh."""
    spec = absolute(weekly)
    site, env = make_site(tmp_path)
    command = line.launch_line(spec, line.load_site(site), check_only=True).rsplit("\n", 2)[-2]
    done = subprocess.run(["zsh", "-f", "-c", command], env=env, capture_output=True, text=True)
    assert "CHECK ONLY: every precondition holds" in done.stdout, done.stdout + done.stderr
    assert done.returncode == 0


def test_an_edit_after_printing_stops_the_line_before_any_copy(weekly, tmp_path) -> None:
    spec = absolute(weekly)
    site, env = make_site(tmp_path)
    command = line.launch_line(spec, line.load_site(site), check_only=True).rsplit("\n", 2)[-2]
    spec.write_text(spec.read_text() + "# edited\n")
    done = run(command, env)
    assert done.returncode != 0 and "STOP: a file changed" in done.stdout
    assert not (tmp_path / "site" / "ops").exists()


def test_a_queued_job_of_the_same_name_stops_the_line(weekly, tmp_path) -> None:
    spec = absolute(weekly)
    site, env = make_site(
        tmp_path, queue="other af-ops-weekly-job-check\nme af-ops-weekly-job-check\n"
    )
    command = line.launch_line(spec, line.load_site(site), check_only=True).rsplit("\n", 2)[-2]
    done = run(command, env)
    assert "STOP: af-ops-weekly-job-check is already queued or running" in done.stdout
    assert not list((tmp_path / "site" / "ops" / "weekly-job-check").glob("job-*.out"))


def test_the_site_and_node_are_checked(weekly, tmp_path) -> None:
    spec = absolute(weekly)
    site, _ = make_site(tmp_path)
    with pytest.raises(ValueError, match="kept free"):
        line.launch_line(spec, line.load_site(site), node="n9")
    assert "--nodelist=n3" in line.launch_line(spec, line.load_site(site), node="n3")
    bad = tmp_path / "bad.toml"
    bad.write_text(site.read_text().replace('release = "abcdef012345"', 'release = "latest"'))
    with pytest.raises(ValueError, match="sha12"):
        line.load_site(bad)
    assert line.main([str(spec), "--site", str(bad)]) == 1


def _wait_for(predicate, what: str, seconds: float = 60) -> None:
    import time

    end = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() > end:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.2)


def test_a_dropped_connection_leaves_the_job_running(weekly, tmp_path) -> None:
    """00-v35, 6 Dec (a MUST): a sleeping laptop drops the ssh; the job must run on, and the
    status line must read its result afterwards."""
    import signal

    spec = absolute(weekly)
    site, env = make_site(tmp_path)
    command = line.launch_line(spec, line.load_site(site), check_only=True).rsplit("\n", 2)[-2]
    remote = tmp_path / "site" / "ops" / "weekly-job-check"
    env = {**env, "STUB_JOB_DELAY": "3"}
    waiting = subprocess.Popen(
        ["bash", "-c", command], env=env, start_new_session=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )  # fmt: skip
    _wait_for(lambda: (remote / line.JOB_FILE).is_file(), "the job to be submitted")
    os.killpg(waiting.pid, signal.SIGKILL)  # the connection, and everything the line started
    waiting.wait()
    status = line.status_line(spec, line.load_site(site), check_only=True).rsplit("\n", 2)[-2]
    early = run(status, env)
    assert "job 4242 (af-ops-weekly-job-check): RUNNING" in early.stdout, early.stdout
    assert early.returncode != 0 and "JOB EXIT" not in early.stdout
    _wait_for(lambda: (tmp_path / "jobs" / "4242.done").exists(), "the job to finish")
    late = run(status, env)
    assert "not in the queue" in late.stdout
    assert "CHECK ONLY: every precondition holds" in late.stdout and "JOB EXIT=0" in late.stdout
    assert late.returncode == 0


def test_a_failed_job_is_a_failed_line(weekly, tmp_path) -> None:
    spec = absolute(weekly)
    (weekly["root"] / "work-next").mkdir()  # a check fails on the site
    site, env = make_site(tmp_path)
    command = line.launch_line(spec, line.load_site(site), check_only=True).rsplit("\n", 2)[-2]
    done = run(command, env)
    assert "STOP: 1 check(s) failed" in done.stdout and "JOB EXIT=1" in done.stdout
    assert done.returncode != 0


def test_pinned_files_under_the_spec_are_sent_and_rehashed(weekly, tmp_path) -> None:
    spec = absolute(weekly)
    site, env = make_site(tmp_path)
    text = line.launch_line(spec, line.load_site(site), check_only=True)
    assert "export/export.json (" in text.splitlines()[1]
    done = run(text.rsplit("\n", 2)[-2], env)
    assert done.returncode == 0, done.stdout
    sent = tmp_path / "site" / "ops" / "weekly-job-check" / "export" / "export.json"
    assert sent.read_bytes() == (weekly["root"] / "export" / "export.json").read_bytes()
    # a pinned file whose hash is already wrong is refused before a line is printed
    (weekly["root"] / "export" / "export.json").write_text("{}\n")
    with pytest.raises(ValueError, match="export.json: sha256 .* pinned"):
        line.launch_line(spec, line.load_site(site))


def test_free_space_and_our_busy_nodes(weekly, tmp_path) -> None:
    spec = absolute(weekly)
    site, env = make_site(tmp_path, queue="me another-job n5\nother theirs n6\n")
    loaded = line.load_site(site)
    command = line.launch_line(spec, loaded, check_only=True).rsplit("\n", 2)[-2]
    done = run(command, env)
    assert done.returncode == 0, done.stdout
    assert "--exclude=n1,n2,n5 " in (tmp_path / "argv").read_text()  # ours, not theirs
    pinned = line.launch_line(spec, loaded, node="n5").rsplit("\n", 2)[-2]
    shutil.rmtree(tmp_path / "site" / "ops")
    refused = run(pinned, env)
    assert "STOP: n5 already runs a job of ours" in refused.stdout
    full = tmp_path / "full.toml"
    full.write_text(
        site.read_text().replace("poll_seconds", "min_free_gb = 99999999\npoll_seconds")
    )
    shutil.rmtree(tmp_path / "site" / "ops")
    (spec.parent / "weekly-job.log").unlink()
    command = line.launch_line(spec, line.load_site(full)).rsplit("\n", 2)[-2]
    refused = run(command, env)
    assert re.search(r"STOP: \d+ GB free under .*, below 99999999", refused.stdout), refused.stdout


def test_the_shape_must_hold_the_largest_stage(weekly, tmp_path) -> None:
    spec = absolute(weekly)
    config = weekly["config"]
    config.write_text(config.read_text().replace("threads = 1\n", "threads = 8\n", 1))
    site, _ = make_site(tmp_path)
    with pytest.raises(ValueError, match="asks for 8 threads; the job shape has 2 CPUs"):
        line.launch_line(spec, line.load_site(site))
