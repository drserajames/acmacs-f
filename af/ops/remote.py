"""Standing commands for a remote site, reviewed once and then run whenever needed.

    python -m af.ops.remote --site SITE status [--days N] [--all] [--out DIR]

af.ops.line and af.ops.batch print a new command for every job, so every use is a new review.
The commands here are the same every time: what varies is only what they find on the site, and
everything about the site (host, root, scheduler, partition, nodes) is in its site file. A
person runs them; nothing in af connects on its own.

``status`` is read-only. One ssh runs a probe on the site (sent on stdin, so it needs nothing
from the site's release) that walks ``<root>/ops/*/``: every directory with a ``JOB`` file is a
job af.ops submitted. For each it reports the scheduler's record (state, node, elapsed, limit,
exit code), the last ``PUBLISHED`` / ``STOP`` / ``JOB EXIT`` lines of the job's output, and the
steps its work area holds (the work area is read from the run config beside the spec, so a job
on any store is found the same way). Then every job of ours still queued, so work that af.ops
did not submit shows too. The probe ends with a marker; a probe that stops early is an error,
never a short table.

Shown by default: jobs queued or running, and jobs submitted within ``--days`` (default 3) by
the site's own clock; ``--all`` shows every one. No job list to keep up to date.
"""

from __future__ import annotations

import argparse
import datetime as dt
import shlex
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from af.ops.line import Site, load_site
from af.ops.scheduler import STATE_FIELDS, scheduler_for

STATUS_END = "END af.ops.remote status"

ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "REQUEUED", "RESIZING", "SUSPENDED"}
"""Scheduler states of a job that has not ended."""

Runner = Callable[[str, str], "subprocess.CompletedProcess[str]"]
"""Runs a probe script on the site with the site's root as ``$1``; returns its output."""

PROBE = r"""set -u
R=$1
printf 'H\t%s\t%s\n' "$(hostname -s)" "$(date -u +%s)"
for d in "$R"/ops/*/; do
  d=${d%/}; n=${d##*/}
  [ -f "$d/JOB" ] || continue
  j=$(head -1 "$d/JOB" | tr -d '[:space:]')
  printf 'J\t%s\t%s\t%s\n' "$n" "$j" "$(date -r "$d/JOB" +%s)"
  s=$(@JOB_STATE@)
  [ -z "$s" ] || printf 'S\t%s\t%s\n' "$n" "$s"
  grep -E '^(PUBLISHED|STOP|JOB EXIT)' "$d/job-$j.out" 2>/dev/null | tail -3 \
    | while IFS= read -r line; do printf 'L\t%s\t%s\n' "$n" "$line"; done
  w=$(sed -n 's/^work *= *"\([^"]*\)".*/\1/p' "$d/run.toml" 2>/dev/null | head -1)
  if [ -n "$w" ] && [ -d "$w" ]; then
    k=$(find "$w" -name step.json -path '*/steps/*' 2>/dev/null | wc -l | tr -d ' ')
    printf 'W\t%s\t%s\t%s\n' "$n" "$w" "$k"
  elif [ -n "$w" ]; then
    printf 'W\t%s\t%s\t-\n' "$n" "$w"
  fi
done
@OUR_QUEUE@ | while IFS= read -r line; do printf 'Q\t%s\n' "$line"; done
echo '@END@'
"""


class RemoteError(Exception):
    pass


@dataclass
class Job:
    name: str
    """The spec's directory under ``<root>/ops``."""
    job: str
    submitted: int
    """When ``JOB`` was written, seconds since the epoch, by the site's clock."""
    state: dict[str, str] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)
    work: str = ""
    steps: str = ""


@dataclass
class Status:
    host: str
    now: int
    jobs: list[Job]
    queue: list[tuple[str, str, str, str]]
    """Our queued and running jobs: id, name, state, node."""


def probe(site: Site) -> str:
    sched = scheduler_for(site.scheduler, queue_lists_all_users=site.queue_lists_all_users)
    return (
        PROBE.replace("@JOB_STATE@", sched.job_state("j"))
        .replace("@OUR_QUEUE@", sched.our_queue())
        .replace("@END@", STATUS_END)
    )


def ssh_runner(site: Site) -> Runner:
    def run(script: str, root: str) -> subprocess.CompletedProcess[str]:
        remote = f"bash -s -- {shlex.quote(root)}"
        command = ["ssh", "-o", "ServerAliveInterval=30", site.host, remote]
        return subprocess.run(command, input=script, capture_output=True, text=True, check=False)

    return run


def parse(text: str) -> Status:
    """The probe's records; an unknown record, or no end marker, is an error."""
    lines = text.splitlines()
    if STATUS_END not in lines:
        raise RemoteError(f"the probe did not finish (no {STATUS_END!r} line)")
    host, now = "", 0
    jobs: dict[str, Job] = {}
    queue: list[tuple[str, str, str, str]] = []
    for line in lines[: lines.index(STATUS_END)]:
        kind, _, rest = line.partition("\t")
        parts = rest.split("\t")
        if kind == "H":
            host, now = parts[0], int(parts[1])
        elif kind == "J":
            jobs[parts[0]] = Job(parts[0], parts[1], int(parts[2]))
        elif kind == "S":
            jobs[parts[0]].state = dict(zip(STATE_FIELDS, parts[1:], strict=False))
        elif kind == "L":
            jobs[parts[0]].log.append(rest.partition("\t")[2])
        elif kind == "W":
            jobs[parts[0]].work, jobs[parts[0]].steps = parts[1], parts[2]
        elif kind == "Q":
            queue.append(tuple((parts + [""] * 4)[:4]))  # type: ignore[arg-type]
        else:
            raise RemoteError(f"unknown probe record: {line!r}")
    if not host:
        raise RemoteError("the probe printed no host line")
    return Status(host, now, list(jobs.values()), queue)


def shown(status: Status, days: float, show_all: bool) -> list[Job]:
    """Jobs not ended, by the scheduler or the queue, and jobs submitted within ``days``."""
    queued = {q[0] for q in status.queue}
    out = []
    for job in status.jobs:
        active = job.state.get("state", "").split(" ")[0] in ACTIVE or job.job in queued
        recent = status.now - job.submitted <= days * 86400
        if show_all or active or recent:
            out.append(job)
    return sorted(out, key=lambda j: (j.submitted, j.name))


def _result(job: Job) -> str:
    """The job's own last word: PUBLISHED or STOP, and its JOB EXIT."""
    said = [line for line in job.log if not line.startswith("JOB EXIT")]
    exits = [line for line in job.log if line.startswith("JOB EXIT")]
    return " | ".join(x for x in (said[-1] if said else "", exits[-1] if exits else "") if x)


def render(status: Status, jobs: list[Job], site_name: str) -> str:
    when = dt.datetime.fromtimestamp(status.now, dt.UTC).strftime("%Y-%m-%d %H:%M:%SZ")
    rows = [("spec", "job", "state", "node", "elapsed / limit", "steps", "result")]
    for job in jobs:
        s = job.state
        state = s.get("state", "") or ("in queue" if any(q[0] == job.job for q in status.queue)
                                       else "no record")  # fmt: skip
        timing = f"{s['elapsed']} / {s['limit']}" if "limit" in s else ""
        rows.append((job.name, job.job, state, s.get("node", ""), timing, job.steps, _result(job)))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]) - 1)]
    lines = [
        f"{site_name} ({status.host}) at {when}: {len(jobs)} of {len(status.jobs)} af.ops jobs"
    ]
    lines += ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=False)) + "  " + r[-1]
              for r in rows]  # fmt: skip
    ours = {job.job for job in status.jobs}
    others = [q for q in status.queue if q[0] not in ours]
    if others:
        lines += ["", f"{len(others)} other job(s) of ours in the queue (not submitted by af.ops):"]
        lines += [f"  {q[0]}  {q[1]}  {q[2]}  {q[3]}" for q in others]
    return "\n".join(lines) + "\n"


def status(site: Site, site_name: str, runner: Runner, days: float = 3,
           show_all: bool = False) -> tuple[str, str, Status]:  # fmt: skip
    """The table, the probe's raw output (kept beside it), and what it parsed to."""
    done = runner(probe(site), site.root)
    if done.returncode != 0:
        raise RemoteError(f"the probe exited {done.returncode}: {done.stderr.strip()}")
    result = parse(done.stdout)
    return render(result, shown(result, days, show_all), site_name), done.stdout, result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--site", type=Path, required=True, help="the site file")
    sub = parser.add_subparsers(dest="command", required=True)
    st = sub.add_parser("status", help="read-only: every af.ops job on the site")
    st.add_argument("--days", type=float, default=3, help="also show jobs submitted this recently")
    st.add_argument("--all", action="store_true", help="every job, however old")
    st.add_argument("--out", type=Path, help="keep the table and the raw probe output here")
    args = parser.parse_args(argv)
    site = load_site(args.site)
    try:
        table, raw, found = status(site, args.site.stem, ssh_runner(site), args.days, args.all)
    except RemoteError as error:
        print(f"STOP: {error}")
        return 1
    print(table, end="")
    if args.out:
        stamp = dt.datetime.fromtimestamp(found.now, dt.UTC).strftime("%Y%m%d-%H%M%S")
        kept = args.out / f"{args.site.stem}-status-{stamp}.txt"
        if kept.exists():
            print(f"STOP: {kept} exists")
            return 1
        args.out.mkdir(parents=True, exist_ok=True)
        kept.write_text(table + "\n# raw probe output\n" + raw)
        print(f"kept: {kept}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
