"""Print the one command that sends a job spec to a site and runs it there. Never run it.

    python -m af.ops.line SPEC --site SITE [--check] [--node NAME]

The command is for a person to read and run: it is printed, with a comment saying what it
does, and nothing here opens a connection. It is made from the files, not by editing a
previous wave's text, so every line has the same guards:

- the spec and its run config are refused unless their sha256 is what was printed (an edit
  after review stops the line before anything is copied);
- the remote directory for this spec must not exist (a line runs once);
- no job of ours with the same name may be queued or running (read from every user's
  queue, filtered on ours: on some login nodes ``squeue -u`` prints nothing);
- the copies are re-hashed on the site before the job is submitted;
- the job runs ``python -m af.ops.job`` with the site's release, and the line ends by
  printing the job's output and exiting with the job's own status.

The site file (:class:`Site`) holds the host, its directories, release, partition, node
excludes and job shapes. It is kept outside the public repository.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path

from af.ops.job import load_spec
from af.util.artefacts import sha256_path
from af.util.config import load_config


@dataclass(frozen=True)
class JobShape:
    cpus: int
    memory_gb: int
    time_minutes: int


@dataclass(frozen=True)
class Site:
    host: str
    root: str
    """The site's af directory (absolute, on the site): releases/, ops/ and logs live here."""
    release: str
    """The release directory under ``<root>/releases`` whose python runs the job."""
    partition: str
    exclude: list[str]
    jobs: dict[str, JobShape]
    refuse_nodes: list[str] = field(default_factory=list)
    """Nodes a job may never be pinned to (kept free for logins)."""


def load_site(path: Path) -> Site:
    site = load_config(Path(path), Site)
    if not site.root.startswith("/"):
        raise ValueError(f"{path}: root must be absolute on the site, not {site.root!r}")
    if len(site.release) != 12 or any(c not in "0123456789abcdef" for c in site.release):
        raise ValueError(f"{path}: release must be a sha12, not {site.release!r}")
    return site


def launch_line(
    spec_path: Path, site: Site, *, check_only: bool = False, node: str | None = None
) -> str:
    """The comment block and the command, as text to print."""
    spec_path = Path(spec_path).resolve()
    spec = load_spec(spec_path)
    run_config = spec.run_config.resolve()
    if run_config.parent != spec_path.parent:
        raise ValueError(f"the run config must sit beside the spec: {run_config}")
    if node is not None and node in site.refuse_nodes:
        raise ValueError(f"node {node} is kept free on {site.host}")
    shape = site.jobs["trees"]
    name = f"af-ops-{spec_path.stem}" + ("-check" if check_only else "")
    remote = f"{site.root}/ops/{spec_path.stem}" + ("-check" if check_only else "")
    files = {spec_path.name: sha256_path(spec_path), run_config.name: sha256_path(run_config)}
    python = f"{site.root}/releases/{site.release}/bin/python"
    job = f"{python} -m af.ops.job {shlex.quote(spec_path.name)}" + (
        " --check" if check_only else ""
    )
    sbatch = [
        "sbatch", "--wait", "--parsable", "-p", site.partition,
        "-c", str(shape.cpus), f"--mem={shape.memory_gb}G", "-t", str(shape.time_minutes),
        f"--exclude={','.join(site.exclude)}", "-J", name, "-o", "job-%j.out",
    ]  # fmt: skip
    if node is not None:
        sbatch.append(f"--nodelist={node}")
    sbatch += ["--wrap", job]
    hashes = "".join(f"{sha}  {file}\\n" for file, sha in files.items())
    on_site = (
        f"cd {shlex.quote(remote)} || exit 2; "
        f"printf {shlex.quote(hashes)} | sha256sum -c --quiet "
        "|| { echo 'STOP: copies differ'; exit 3; }; "
        "q=$(squeue -h -o '%u %j' | awk -v u=\"$USER\" '$1 == u {print $2}' "
        f"| grep -x {shlex.quote(name)}); "
        f'if [ -n "$q" ]; then echo "STOP: {name} is already queued or running"; exit 4; fi; '
        f'j=$({shlex.join(sbatch)}); rc=$?; echo "SBATCH EXIT=$rc job=$j"; '
        'test -n "$j" && cat "job-$j.out"; exit $rc'
    )
    fresh = (
        f"if test -e {shlex.quote(remote)}; then echo 'STOP: {remote} exists; nothing copied'; "
        f"exit 3; fi; mkdir -p {shlex.quote(remote)}"
    )
    local = " && ".join(
        f"shasum -a 256 {shlex.quote(file)} | grep -q '^{sha}'" for file, sha in files.items()
    )
    log = f"{spec_path.stem}{'-check' if check_only else ''}.log"
    ssh = "ssh -o ServerAliveInterval=30"
    quoted_log = shlex.quote(log)
    # Every refusal says STOP; nothing after a refusal runs, and the summary is read only from
    # the log this run wrote (a refused re-run must not print the last run's result). The
    # status is the job's own (SBATCH EXIT=0), read from the log: no bash-only $PIPESTATUS,
    # since the line runs in the user's shell.
    command = (
        f"cd {shlex.quote(str(spec_path.parent))} "
        f"&& {{ {local} || {{ echo 'STOP: a file changed since this line was printed'; "
        "false; }; } "
        f"&& {{ test ! -e {quoted_log} || {{ echo 'STOP: {log} exists: this line already ran'; "
        "false; }; } "
        f"&& {ssh} {site.host} {shlex.quote(fresh)} </dev/null "
        f"&& scp -o ServerAliveInterval=30 {' '.join(shlex.quote(f) for f in files)} "
        f"{site.host}:{shlex.quote(remote)}/ "
        f"&& {{ {ssh} {site.host} {shlex.quote(on_site)} </dev/null 2>&1 | tee {quoted_log}; "
        f"grep -E '^(PUBLISHED|CHECK ONLY|CHECKS PASS|STOP|SBATCH EXIT)' {quoted_log}; "
        f"grep -q '^SBATCH EXIT=0 ' {quoted_log}; }}"
    )
    what = "checks only, nothing built" if check_only else "build, gate and publish"
    comment = [
        f"# af.ops line for {spec_path.name} on {site.host}: {what}.",
        f"# Sends {', '.join(f'{f} ({s[:16]})' for f, s in files.items())} to {remote}/,",
        f"# then ONE SLURM job {name}: {shape.cpus} CPU, {shape.memory_gb}G, "
        f"limit {shape.time_minutes} min, partition {site.partition}, "
        f"excluding {','.join(site.exclude)}{', on ' + node if node else ''}.",
        f"# Runs release {site.release}: python -m af.ops.job. Refuses if {remote} exists, "
        f"a job {name} is queued, or a file changed since this was printed.",
    ]
    return "\n".join([*comment, command]) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("spec", type=Path)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="a job that runs the checks only")
    parser.add_argument("--node", help="pin the job to this node")
    args = parser.parse_args(argv)
    try:
        text = launch_line(args.spec, load_site(args.site), check_only=args.check, node=args.node)
    except ValueError as error:
        print(f"REFUSE: {error}", file=sys.stderr)
        return 1
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
