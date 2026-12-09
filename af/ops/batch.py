"""Print the one command that sends many job specs to a site and submits them all. Never run it.

    python -m af.ops.batch SPEC... --site SITE --batch-dir DIR [--check]

For a person to run before leaving the jobs to the queue: every spec is checked here as
af.ops.line checks one (shape, pins, files), all of them are sent, and all of them are
submitted, detached; the command prints each job id and **returns**, without waiting. Each
spec's job then lives in the same remote directory a single line would give it, so
``af.ops.line SPEC --status`` and af.ops.fetch read it as they read any other.

Hundreds of table files will not fit in one ssh argument, so the hashes go in files: DIR (new)
holds ``<spec>.files`` and ``<spec>.sha256`` per spec (paths relative to the spec's directory),
the site script ``submit.sh``, and ``BATCH.sha256`` over those. The printed command:

- stops unless ``BATCH.sha256`` is what was printed, the control files match it, and every
  spec's files match their list (an edit after printing stops it before anything is copied);
- stops if the batch's or any spec's remote directory exists (a batch runs once; nothing is
  copied unless all are new);
- copies the control files and each spec's files (rsync, one call per spec);
- runs ``submit.sh`` on the site, which prints the partition (sinfo, for the record), then
  checks every spec before submitting any: the copies re-hashed, no job of ours with the same
  name queued or running, the free-space floor, and the job's own checks (``af.ops.job SPEC
  --check``, with the site's release, in the spec's remote directory: pins, stores, options),
  which must end ``CHECK ONLY: every precondition holds``. One failure and nothing is
  submitted; a refused check prints its output, so the reason is in the log, not in a job
  that would have failed in the queue.
  Then one ``sbatch`` per spec, excluding only the site's ``exclude`` nodes: no busy-node
  exclusion, since a batch would exclude every node; SLURM packs and queues them by CPU and
  memory. A full partition means pending jobs, not a refusal.
- ends ``BATCH SUBMITTED <n> of <N>``; its status is 0 only when every spec was submitted.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from collections import Counter
from pathlib import Path

from af.ops.line import JOB_FILE, Plan, Site, load_site, plan
from af.util.artefacts import sha256_path

MANIFEST = "BATCH.sha256"
SCRIPT = "submit.sh"
LOG = "submit.log"
DONE = "BATCH SUBMITTED"
CHECKED = "CHECK ONLY: every precondition holds; nothing run"
"""The last line of a passing ``af.ops.job --check`` (af.ops.job.main)."""


def batch_line(
    spec_paths: list[Path], site: Site, batch_dir: Path, *, check_only: bool = False
) -> str:
    """Write the batch directory and return the comment block and the command."""
    if not spec_paths:
        raise ValueError("no specs")
    batch_dir = Path(batch_dir).resolve()
    if batch_dir.exists():
        raise ValueError(f"{batch_dir} exists: a batch is made once")
    jobs = [plan(p, site, check_only=check_only) for p in spec_paths]
    stems = [job.spec_path.stem for job in jobs]
    twice = sorted({s for s in stems if stems.count(s) > 1})
    if twice:
        raise ValueError(f"two specs share a name (one remote directory): {', '.join(twice)}")
    remote_batch = f"{site.root}/ops/{batch_dir.name}"
    if remote_batch in {job.remote for job in jobs}:
        raise ValueError(f"the batch directory's name {batch_dir.name} is a spec's")
    batch_dir.mkdir(parents=True)
    for job in jobs:
        stem = job.spec_path.stem
        (batch_dir / f"{stem}.files").write_text("".join(f"{f}\n" for f in job.files))
        (batch_dir / f"{stem}.sha256").write_text(
            "".join(f"{sha}  {f}\n" for f, sha in job.files.items())
        )
    (batch_dir / SCRIPT).write_text(_script(jobs, site, remote_batch))
    controls = sorted(p.name for p in batch_dir.iterdir())
    (batch_dir / MANIFEST).write_text(
        "".join(f"{sha256_path(batch_dir / n)}  {n}\n" for n in controls)
    )
    return _command(jobs, site, batch_dir, remote_batch, check_only)


def _script(jobs: list[Plan], site: Site, remote_batch: str) -> str:
    """The site side: every check for every spec, then every submit."""
    q = shlex.quote
    exclude = ",".join(site.exclude)
    lines = [
        "set -u",
        f"echo '== sinfo -p {site.partition}:'",
        f"sinfo -p {q(site.partition)} -N -o '%N %c %m %T' || echo '(sinfo failed)'",
        "fail=0",
        f"free=$(df -Pk {q(site.root)} | awk 'NR == 2 {{print int($4 / 1048576)}}')",
        f'if [ "${{free:-0}}" -lt {site.min_free_gb} ]; then '
        f'echo "STOP: $free GB free under {site.root}, below {site.min_free_gb}"; fail=1; fi',
        "queued=$(squeue -h -o '%u %j' | awk -v u=\"$USER\" '$1 == u {print $2}')",
    ]
    for job in jobs:
        stem = job.spec_path.stem
        sums = q(f"{remote_batch}/{stem}.sha256")
        lines += [
            f"( cd {q(job.remote)} && {_lines_are(sums, len(job.files))} "
            f"&& sha256sum -c --quiet --strict {sums} ) "
            f"|| {{ echo {q(f'STOP: {stem}: the copies differ')}; fail=1; }}",
            f"if printf '%s\\n' \"$queued\" | grep -qx {q(job.name)}; then "
            f"echo {q(f'STOP: {job.name} is already queued or running')}; fail=1; fi",
            f"out=$(cd {q(job.remote)} && {job.check} 2>&1); rc=$?",
            f"if [ $rc != 0 ] || ! printf '%s\\n' \"$out\" | grep -qx {q(CHECKED)}; then "
            f"printf '%s\\n' \"$out\" | sed {q(f's/^/  {stem}: /')}; "
            f'echo {q(f"STOP: {stem}: af.ops.job --check refused")} "(exit $rc)"; fail=1; '
            f"else echo {q(f'CHECKED {stem}')}; fi",
        ]
    lines += [
        "if [ $fail != 0 ]; then echo 'STOP: nothing submitted'; exit 3; fi",
        "n=0",
    ]
    for job in jobs:
        sbatch = shlex.join([*job.sbatch, f"--exclude={exclude}", "--wrap", job.wrap])
        lines += [
            f"j=$(cd {q(job.remote)} && {sbatch}); rc=$?",
            f'if [ $rc = 0 ] && [ -n "$j" ]; then echo "$j" > {q(job.remote + "/" + JOB_FILE)}; '
            f'echo "SUBMITTED {job.name} job $j"; n=$((n + 1)); '
            f'else echo "STOP: {job.name}: sbatch exit $rc"; fi',
        ]
    lines += [f'echo "{DONE} $n of {len(jobs)}"', f'[ "$n" = {len(jobs)} ]', ""]
    return "\n".join(lines)


def _lines_are(path: str, n: int) -> str:
    """A shell test that the checksum list ``path`` (already quoted) has exactly ``n`` lines.
    ``-c`` checks only the lines it can read: a list cut short, or one with a line it cannot
    parse, would pass for the files it still names. ``--strict`` refuses the unreadable line;
    the count refuses the missing one (07, 9 Dec, stub-proved)."""
    return f'[ "$(grep -c . {path})" = {n} ]'


def _command(
    jobs: list[Plan], site: Site, batch_dir: Path, remote_batch: str, check_only: bool
) -> str:
    q = shlex.quote
    ssh = "ssh -o ServerAliveInterval=30"
    manifest = sha256_path(batch_dir / MANIFEST)
    controls = len((batch_dir / MANIFEST).read_text().splitlines())
    local = [
        f"shasum -a 256 {MANIFEST} | grep -q '^{manifest} '",
        f"{_lines_are(MANIFEST, controls)} && shasum -a 256 -c --strict {MANIFEST} >/dev/null",
        *(
            f"( cd {q(str(job.spec_path.parent))} && "
            f"{_lines_are(q(str(batch_dir / (job.spec_path.stem + '.sha256'))), len(job.files))} "
            f"&& shasum -a 256 -c --strict "
            f"{q(str(batch_dir / (job.spec_path.stem + '.sha256')))} >/dev/null )"
            for job in jobs
        ),
    ]
    remotes = [remote_batch, *(job.remote for job in jobs)]
    made = sorted(
        {remote_batch}
        | {f"{job.remote}/{Path(f).parent}".removesuffix("/.") for job in jobs for f in job.files}
    )
    fresh = (
        f'for d in {" ".join(q(r) for r in remotes)}; do if test -e "$d"; then '
        'echo "STOP: $d exists; nothing copied"; exit 3; fi; done; '
        f"mkdir -p {' '.join(q(d) for d in made)}"
    )
    copies = [f"rsync -a -e {q(ssh)} ./ {site.host}:{q(remote_batch + '/')}"]
    copies += [
        f"rsync -a -e {q(ssh)} --files-from={q(job.spec_path.stem + '.files')} "
        f"{q(str(job.spec_path.parent) + '/')} {site.host}:{q(job.remote + '/')}"
        for job in jobs
    ]
    submit = f"bash {q(remote_batch + '/' + SCRIPT)}"
    command = (
        f"cd {q(str(batch_dir))} "
        f"&& {{ {' && '.join(local)} || {{ echo 'STOP: a file changed since this was printed'; "
        "false; }; } "
        f"&& {{ test ! -e {LOG} || {{ echo 'STOP: {LOG} exists: this batch already ran'; "
        "false; }; } "
        f"&& {ssh} {site.host} {q(fresh)} </dev/null "
        f"&& {' && '.join(copies)} "
        f"&& {{ {ssh} {site.host} {q(submit)} </dev/null 2>&1 | tee {LOG}; "
        f"grep -qx '{DONE} {len(jobs)} of {len(jobs)}' {LOG}; }}"
    )
    what = "checks only, nothing built" if check_only else "build, gate and publish"
    shapes = Counter((j.shape.cpus, j.shape.memory_gb, j.shape.time_minutes) for j in jobs)
    cpus = sum(j.shape.cpus for j in jobs)
    files = sum(len(j.files) for j in jobs)
    comment = [
        f"# af.ops batch {batch_dir.name} on {site.host}: {len(jobs)} job(s), {what}; "
        f"{files} file(s) sent.",
        f"# Jobs: {', '.join(j.name for j in jobs)}.",
        "# Shapes (CPU, GB, min): "
        + "; ".join(
            f"{c}/{m}/{'none' if t is None else t} x{n}"
            for (c, m, t), n in sorted(
                shapes.items(), key=lambda s: (s[0][0], s[0][1], s[0][2] or 0)
            )
        )
        + f"; {cpus} CPUs in all. Partition {site.partition}, excluding {','.join(site.exclude)}"
        " only: SLURM packs and queues them.",
        f"# Runs release {site.release}: python -m af.ops.job per spec. Every spec is checked "
        "before any is submitted; the command prints each job id and returns (no wait).",
        "# Then, per spec: af.ops.line SPEC --site ... --status, and af.ops.fetch.",
    ]
    return "\n".join([*comment, command]) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("specs", type=Path, nargs="+")
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--batch-dir", type=Path, required=True, help="new: the control files")
    parser.add_argument("--check", action="store_true", help="jobs that run the checks only")
    args = parser.parse_args(argv)
    try:
        text = batch_line(args.specs, load_site(args.site), args.batch_dir, check_only=args.check)
    except ValueError as error:
        print(f"REFUSE: {error}", file=sys.stderr)
        return 1
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
