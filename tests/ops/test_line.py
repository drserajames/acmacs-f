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
    "squeue": """#!/bin/bash
cat "{queue}" 2>/dev/null
""",
    "sbatch": """#!/bin/bash
out=job-%j.out
while [ $# -gt 0 ]; do
  case "$1" in -o) out=$2; shift 2 ;; --wrap) wrap=$2; shift 2 ;; *) shift ;; esac
done
out=${out//%j/4242}
bash -c "$wrap" > "$out" 2>&1; rc=$?
echo 4242; exit $rc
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
    (tmp_path / "queue.txt").write_text(queue)
    stubs = dict(STUBS)
    if shutil.which("shasum") is None:
        stubs["shasum"] = HASH
    for name, text in stubs.items():
        path = bin_dir / name
        path.write_text(text.replace("{queue}", str(tmp_path / "queue.txt")))
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    site = tmp_path / "site.toml"
    site.write_text(
        f'host = "testsite"\nroot = "{root}"\nrelease = "abcdef012345"\npartition = "p"\n'
        'exclude = ["n1", "n2"]\nrefuse_nodes = ["n9"]\n'
        "[jobs.trees]\ncpus = 2\nmemory_gb = 1\ntime_minutes = 5\n"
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
