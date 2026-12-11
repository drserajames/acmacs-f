"""Print the one command that sends a job spec to a site and runs it there. Never run it.

    python -m af.ops.line SPEC --site SITE [--check] [--node NAME] [--status]

The command is for a person to read and run: it is printed, with a comment saying what it
does, and nothing here opens a connection. It is made from the files, not by editing a
previous wave's text, so every line has the same guards:

- the spec, its run config and every pinned file under the spec's directory (the export a
  job reads, pinned by a relative path) are sent; each is refused unless its sha256 is what
  was printed (an edit after review stops the line before anything is copied);
- the remote directory for this spec must not exist (a line runs once);
- no job of ours with the same name may be queued or running (read from every user's
  queue, filtered on ours: on some login nodes ``squeue -u`` prints nothing);
- the site's filesystem has the site's free-space floor; nodes already running a job of
  ours are excluded (and a node pinned with ``--node`` that runs one is refused);
- the copies are re-hashed on the site before the job is submitted;
- the job runs ``python -m af.ops.job`` with the site's release, and ends its output with
  ``JOB EXIT=<its status>``, then exits with that status, so the scheduler's record (sacct
  ``FAILED 1:0``) agrees with the output: a job that STOPs is never ``COMPLETED 0:0``.

The job is submitted **detached** (no ``sbatch --wait``): its life never depends on the
connection, which a sleeping laptop drops. The line then waits for it over that connection
and prints its output; if the connection drops, the job runs on, and ``--status`` prints a
read-only command that says whether it is still queued or running and shows its result.

The site file (:class:`Site`) holds the host, its directories, release, partition, node
excludes, free-space floor and job shapes. It is kept outside the public repository.
"""

from __future__ import annotations

import argparse
import shlex
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from af.ops.chainjob import ChainJobSpec, load_chain_spec
from af.ops.job import TreeJobSpec, load_spec, spec_kind
from af.ops.scheduler import SCHEDULERS
from af.util.artefacts import sha256_path
from af.util.config import load_config

JOB_FILE = "JOB"
"""The submitted job's id, in the remote directory: what ``--status`` reads."""


@dataclass(frozen=True)
class JobShape:
    cpus: int
    memory_gb: int
    time_minutes: int | None = None
    """The scheduler's wall-time limit; None (the default) sets none. A partition with no
    MaxTime then runs the job to its end: a limit guessed too short kills a good job (a chain
    stopped at its own -t while the partition had no limit). Set one only for a stated reason."""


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
    min_free_gb: int = 0
    """Free space ``root``'s filesystem must have before a job is submitted."""
    poll_seconds: int = 60
    """How often the line asks whether the job has left the queue."""
    scheduler: str = "slurm"
    """The site's batch scheduler (:mod:`af.ops.scheduler`); an unknown one is refused."""
    queue_lists_all_users: bool = True
    """Read every user's queue and keep ours, because ``squeue -u`` prints nothing on some login
    nodes; False asks for ours only (the polite choice on a large shared site)."""
    store: str | None = None
    """The site's one store (absolute, on the site). When set, every job's run config must name
    it as ``[paths] store``: jobs read their parents from it and publish into it, never into a
    store of their own (Sarah, Q713: "All the chains should be in the main chain store on the
    server")."""


def load_site(path: Path) -> Site:
    site = load_config(Path(path), Site)
    if not site.root.startswith("/"):
        raise ValueError(f"{path}: root must be absolute on the site, not {site.root!r}")
    if len(site.release) != 12 or any(c not in "0123456789abcdef" for c in site.release):
        raise ValueError(f"{path}: release must be a sha12, not {site.release!r}")
    if site.scheduler not in SCHEDULERS:
        raise ValueError(f"{path}: scheduler {site.scheduler!r}: known {sorted(SCHEDULERS)}")
    if site.store is not None and not site.store.startswith("/"):
        raise ValueError(f"{path}: store must be absolute on the site, not {site.store!r}")
    return site


def check_store(run_config: Path, site: Site) -> None:
    """A job publishes into the site's one store (Q713), so its run config must name it."""
    if site.store is None:
        return
    paths = tomllib.loads(Path(run_config).read_text()).get("paths", {})
    named = paths.get("store")
    if named is None:
        raise ValueError(
            f"{run_config}: [paths] store is not set; the site's store is {site.store}"
        )
    if str(named).rstrip("/") != site.store.rstrip("/"):
        raise ValueError(
            f"{run_config}: [paths] store is {named}, not the site's store {site.store}: every"
            " job reads its parent from that store and publishes into it (Q713)"
        )


def _files(spec_path: Path, spec: TreeJobSpec | ChainJobSpec) -> dict[str, str]:
    """What is sent, by path relative to the spec's directory, with its sha256."""
    base = spec_path.parent
    run_config = spec.run_config.resolve()
    if run_config.parent != base:
        raise ValueError(f"the run config must sit beside the spec: {run_config}")
    files = {spec_path.name: sha256_path(spec_path), run_config.name: sha256_path(run_config)}
    if isinstance(spec, ChainJobSpec):
        chain = spec.chain.resolve()
        if not chain.is_relative_to(base):
            raise ValueError(f"the chain file must sit under the spec's directory: {chain}")
        files[str(chain.relative_to(base))] = sha256_path(chain)
        for path in _table_directory(chain, base):  # a chain of table files under the spec
            files[str(path.relative_to(base))] = sha256_path(path)
    for pin in spec.pins:
        path = pin.path.resolve()
        if not path.is_relative_to(base):
            continue  # on the site already; the job checks its hash there
        if not path.is_file():
            raise ValueError(f"pinned file {path} is missing")
        actual = sha256_path(path)
        if actual != pin.sha256:
            raise ValueError(f"{path}: sha256 {actual}, pinned {pin.sha256}")
        files[str(path.relative_to(base))] = actual
    return files


def _table_directory(chain: Path, base: Path) -> list[Path]:
    """Every file of the chain's ``[tables] directory`` when it lies under the spec's directory
    (sent and re-hashed on the site); none when it is elsewhere (on the site already: the job's
    tables_dir_digest check reads it there)."""
    import tomllib

    from af.chain.config import ChainSettings

    directory = load_config(chain, ChainSettings).tables.directory
    if directory is None or not directory.resolve().is_relative_to(base):
        return []
    written = tomllib.loads(chain.read_text())["tables"]["directory"]
    if Path(written).is_absolute():  # a path on this machine: the site's copy is elsewhere
        raise ValueError(
            f"{chain}: [tables] directory {written} is sent with the spec, so write it relative "
            "to the chain file; an absolute path names this machine's copy, not the site's"
        )
    return sorted(p.resolve() for p in directory.rglob("*") if p.is_file())


def _shape(site: Site, kind: str) -> JobShape:
    if kind not in site.jobs:
        raise ValueError(f"the site file has no [jobs.{kind}] shape")
    return site.jobs[kind]


def _shape_fits(spec: TreeJobSpec, cpus: int) -> None:
    """The local runner gives each stage the threads its config asks for and ignores memory and
    time: the allocation itself must hold the largest thread count."""
    from af.tree.config import JOB_STAGES
    from af.tree.stages import load_run_config

    settings = load_run_config(spec.run_config).trees
    threads = max(settings.resources_for(spec.subtype, stage).threads for stage in JOB_STAGES)
    if threads > cpus:
        raise ValueError(f"a stage asks for {threads} threads; the job shape has {cpus} CPUs")


def _chain_fits(spec: ChainJobSpec, cpus: int) -> None:
    """A chain's optimiser runs ``threads`` threads inside the job's allocation: more threads
    than CPUs is oversubscribed, and slower than the spec's time limit was sized for. ``threads
    = 0`` (all cores) takes what it is given."""
    from af.chain.__main__ import RunSettings

    threads = load_config(spec.run_config, RunSettings).threads
    if threads > cpus:
        raise ValueError(
            f"{spec.run_config} asks for {threads} threads; the job shape has {cpus} CPUs"
            " (set the spec's cpus, or the run config's threads)"
        )


def _remote(site: Site, spec_path: Path, check_only: bool) -> tuple[str, str]:
    suffix = "-check" if check_only else ""
    return f"{site.root}/ops/{spec_path.stem}{suffix}", f"af-ops-{spec_path.stem}{suffix}"


@dataclass(frozen=True)
class Plan:
    """One spec's job, as a line (or a batch) sends and submits it."""

    spec_path: Path
    files: dict[str, str]
    """What is sent, by path relative to the spec's directory, with its sha256."""
    remote: str
    name: str
    shape: JobShape
    sbatch: list[str]
    """``sbatch`` and its options, without ``--exclude``, ``--nodelist`` or ``--wrap``."""
    wrap: str
    check: str
    """The job's own checks (``af.ops.job SPEC --check``), run in its remote directory: a batch
    runs it for every spec on the site before submitting any."""


def time_limit(shape: JobShape) -> list[str]:
    """The sbatch time option: none unless the shape names a limit."""
    return [] if shape.time_minutes is None else ["-t", str(shape.time_minutes)]


def limit_words(shape: JobShape) -> str:
    return "NO time limit" if shape.time_minutes is None else f"limit {shape.time_minutes} min"


def plan(spec_path: Path, site: Site, *, check_only: bool = False) -> Plan:
    """Load and check one spec (shape, pins, files) and say what its job is."""
    spec_path = Path(spec_path).resolve()
    spec: TreeJobSpec | ChainJobSpec
    if spec_kind(spec_path) == "chain":
        spec = load_chain_spec(spec_path)
        shape = _shape(site, "chains")
        shape = JobShape(  # the spec's own CPUs and limit, over the site's
            spec.cpus if spec.cpus is not None else shape.cpus,
            shape.memory_gb,
            None
            if spec.no_time_limit
            else spec.time_minutes
            if spec.time_minutes is not None
            else shape.time_minutes,
        )
        _chain_fits(spec, shape.cpus)
    else:
        spec = load_spec(spec_path)
        shape = _shape(site, "trees")
        _shape_fits(spec, shape.cpus)
    files = _files(spec_path, spec)
    check_store(spec.run_config, site)
    remote, name = _remote(site, spec_path, check_only)
    python = f"{site.root}/releases/{site.release}/bin/python"
    check = f"{python} -m af.ops.job {shlex.quote(spec_path.name)} --check"
    job = check if check_only else f"{python} -m af.ops.job {shlex.quote(spec_path.name)}"
    sbatch = [
        "sbatch", "--parsable", "-p", site.partition,
        "-c", str(shape.cpus), f"--mem={shape.memory_gb}G", *time_limit(shape),
        "-J", name, "-o", "job-%j.out",
    ]  # fmt: skip
    wrap = f'{job}; rc=$?; echo "JOB EXIT=$rc"; exit $rc'  # SLURM records the job's own status
    return Plan(spec_path, files, remote, name, shape, sbatch, wrap, check)


def sending(files: dict[str, str], remote: str, site: Site) -> tuple[str, str, str]:
    """Shell for sending a spec's files, run from the spec's directory: the local re-hash (each
    file must still be what was printed), the site command that makes the remote directory (it
    must not exist: a line runs once), and the copies."""
    directories = sorted({str(Path(f).parent) for f in files} - {"."})
    made = " ".join(shlex.quote(f"{remote}/{d}") for d in [".", *directories])
    fresh = (
        f"if test -e {shlex.quote(remote)}; then echo 'STOP: {remote} exists; nothing copied'; "
        f"exit 3; fi; mkdir -p {made}"
    )
    local = " && ".join(
        f"shasum -a 256 {shlex.quote(file)} | grep -q '^{sha}'" for file, sha in files.items()
    )
    copies = " && ".join(
        f"scp -o ServerAliveInterval=30 "
        f"{' '.join(shlex.quote(f) for f in files if str(Path(f).parent) == d)} "
        f"{site.host}:{shlex.quote(f'{remote}/{d}')}/"
        for d in [".", *directories]
    )
    return local, fresh, copies


def launch_line(
    spec_path: Path, site: Site, *, check_only: bool = False, node: str | None = None
) -> str:
    """The comment block and the command, as text to print."""
    if node is not None and node in site.refuse_nodes:
        raise ValueError(f"node {node} is kept free on {site.host}")
    job = plan(spec_path, site, check_only=check_only)
    spec_path, files, remote, name = job.spec_path, job.files, job.remote, job.name
    shape, sbatch, wrap = job.shape, list(job.sbatch), job.wrap
    if node is not None:
        sbatch.append(f"--nodelist={node}")
    hashes = "".join(f"{sha}  {file}\\n" for file, sha in files.items())
    exclude = ",".join(site.exclude)
    pinned = (
        f'case ",$ours," in *,{node},*) echo "STOP: {node} already runs a job of ours"; '
        "exit 6;; esac; "
        if node is not None
        else ""
    )
    on_site = (
        f"cd {shlex.quote(remote)} || exit 2; "
        f"printf {shlex.quote(hashes)} | sha256sum -c --quiet --strict "
        "|| { echo 'STOP: copies differ'; exit 3; }; "
        "q=$(squeue -h -o '%u %j' | awk -v u=\"$USER\" '$1 == u {print $2}' "
        f"| grep -x {shlex.quote(name)}); "
        f'if [ -n "$q" ]; then echo "STOP: {name} is already queued or running"; exit 4; fi; '
        f"free=$(df -Pk {shlex.quote(site.root)} | awk 'NR == 2 {{print int($4 / 1048576)}}'); "
        f'if [ "${{free:-0}}" -lt {site.min_free_gb} ]; then '
        f'echo "STOP: $free GB free under {site.root}, below {site.min_free_gb}"; exit 5; fi; '
        "ours=$(squeue -h -o '%u %N' | awk -v u=\"$USER\" '$1 == u && $2 != \"\" {print $2}' "
        "| sort -u | paste -sd, -); "
        f"{pinned}"
        f"j=$({shlex.join(sbatch)} --exclude={exclude}${{ours:+,$ours}} "
        f"{shlex.join(['--wrap', wrap])}); rc=$?; "
        f'echo "SBATCH EXIT=$rc job=$j"; test "$rc" = 0 && test -n "$j" || exit 7; '
        f'echo "$j" > {JOB_FILE}; '
        'echo "SUBMITTED job $j (detached: if this connection drops, it runs on)"; '
        f'while squeue -h -j "$j" -o %i 2>/dev/null | grep -q .; do sleep {site.poll_seconds}; '
        'done; cat "job-$j.out"'
    )
    local, fresh, copies = sending(files, remote, site)
    log = f"{spec_path.stem}{'-check' if check_only else ''}.log"
    ssh = "ssh -o ServerAliveInterval=30"
    quoted_log = shlex.quote(log)
    # Every refusal says STOP; nothing after a refusal runs, and the summary is read only from
    # the log this run wrote (a refused re-run must not print the last run's result). The
    # status is the job's own (JOB EXIT=0), read from the log: no bash-only $PIPESTATUS,
    # since the line runs in the user's shell.
    command = (
        f"cd {shlex.quote(str(spec_path.parent))} "
        f"&& {{ {local} || {{ echo 'STOP: a file changed since this line was printed'; "
        "false; }; } "
        f"&& {{ test ! -e {quoted_log} || {{ echo 'STOP: {log} exists: this line already ran'; "
        "false; }; } "
        f"&& {ssh} {site.host} {shlex.quote(fresh)} </dev/null "
        f"&& {copies} "
        f"&& {{ {ssh} {site.host} {shlex.quote(on_site)} </dev/null 2>&1 | tee {quoted_log}; "
        f"grep -E '^(NOTE|PUBLISHED|CHECK ONLY|CHECKS PASS|STOP|SBATCH EXIT|JOB EXIT)' "
        f"{quoted_log}; grep -q '^JOB EXIT=0$' {quoted_log}; }}"
    )
    what = "checks only, nothing built" if check_only else "build, gate and publish"
    sent = ", ".join(f"{f} ({s[:16]})" for f, s in files.items())
    comment = [
        f"# af.ops line for {spec_path.name} on {site.host}: {what}.",
        f"# Sends {sent} to {remote}/,",
        f"# then ONE SLURM job {name}, detached: {shape.cpus} CPU, {shape.memory_gb}G, "
        f"{limit_words(shape)}, partition {site.partition}, "
        f"excluding {exclude} and nodes running a job of ours{', on ' + node if node else ''}.",
        f"# Runs release {site.release}: python -m af.ops.job. Refuses if {remote} exists, "
        f"a job {name} is queued, under {site.min_free_gb} GB free, or a file changed since "
        "this was printed.",
        "# If the connection drops, the job runs on: read it with af.ops.line ... --status.",
    ]
    return "\n".join([*comment, command]) + "\n"


def status_line(spec_path: Path, site: Site, *, check_only: bool = False) -> str:
    """A read-only command: the job's state in the queue, and its result once it has one."""
    spec_path = Path(spec_path).resolve()
    remote, name = _remote(site, spec_path, check_only)
    on_site = (
        f"cd {shlex.quote(remote)} || {{ echo 'STOP: no {remote}: the line never ran'; exit 2; }}; "
        f"j=$(cat {JOB_FILE} 2>/dev/null); "
        'test -n "$j" || { echo "STOP: no job was submitted"; exit 3; }; '
        's=$(squeue -h -j "$j" -o %T 2>/dev/null); '
        f'echo "job $j ({name}): ${{s:-not in the queue}}"; '
        'tail -n 20 "job-$j.out" 2>/dev/null; '
        "grep -E '^(PUBLISHED|CHECK ONLY|STOP|JOB EXIT)' \"job-$j.out\" 2>/dev/null; "
        'test -z "$s" && grep -q "^JOB EXIT=0$" "job-$j.out"'
    )
    comment = (
        f"# af.ops status of {spec_path.name} on {site.host}: read-only. Exits 0 only when the "
        "job has left the queue with JOB EXIT=0."
    )
    command = f"ssh -o ServerAliveInterval=30 {site.host} {shlex.quote(on_site)} </dev/null"
    return f"{comment}\n{command}\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("spec", type=Path)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="a job that runs the checks only")
    parser.add_argument("--node", help="pin the job to this node")
    parser.add_argument("--status", action="store_true", help="the read-only status command")
    args = parser.parse_args(argv)
    try:
        site = load_site(args.site)
        if args.status:
            text = status_line(args.spec, site, check_only=args.check)
        else:
            text = launch_line(args.spec, site, check_only=args.check, node=args.node)
    except ValueError as error:
        print(f"REFUSE: {error}", file=sys.stderr)
        return 1
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
