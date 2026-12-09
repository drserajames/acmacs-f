"""A mock site for af.ops: ssh runs its command here with bash, scp and rsync copy locally,
squeue reads a file or the stub jobs, sbatch runs --wrap detached and writes job-<id>.out."""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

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
    "rsync": f"""#!/bin/bash
args=()
while [ $# -gt 0 ]; do
  case "$1" in -e) shift 2 ;; *) args+=("${{1#testsite:}}"); shift ;; esac
done
exec {shutil.which("rsync")} "${{args[@]}}"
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
# SLURM runs the wrap as its own script, so its exit ends only the wrap (a subshell here), and
# its exit status is what SLURM records (sacct ExitCode): kept in <job>.done.
script = f"sleep {{delay}}; ( {{wrap}} ); rc=$?; echo $rc > {{done}}; exit $rc"
# Detached, as SLURM runs it: its own session, so the submitting connection can die.
proc = subprocess.Popen(
    ["bash", "-c", script], stdout=open(out.replace("%j", job), "w"),
    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
)
open(os.path.join(jobs, job), "w").write(str(proc.pid))
print(job)
""",
}
STUBS["sinfo"] = """#!/bin/bash
echo "n3 16 64000 idle"
echo "n4 16 64000 mixed"
"""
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
