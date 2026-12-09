"""Plan a chain as one scheduler job per step and per arm, ordered by dependencies (Q533).

Sarah, 9 Dec 2026: the incremental arm must not hold a node while it waits for the next step,
and a busy site must be able to take every from-scratch arm first and the incremental ones
after. So each arm of each step is its own job. It starts when the jobs it needs have finished
(``afterok``) and frees its node when it ends. No job waits or polls for another; the scheduler
holds the order. A job whose dependency failed is cancelled by the scheduler
(``--kill-on-invalid-dep=yes``), not left pending.

The jobs of a chain (``first`` is step 0, made in one job; steps 1..n have three each):

- ``inc(k)``: step k's incremental arm, after step k-1 is chosen;
- ``scr(k)``: step k's from-scratch arm, after step k-1 is chosen. With ``scratch_ahead_from``
  (mode B) it has no dependency from that step on, so every one may be submitted first. That
  needs the chain's recorded seed list and a merge from the tables alone (af.chain, P2): today
  both the seed and the merged chart follow step k-1's chosen map;
- ``choose(k)``: reads both arms and applies the chain's rule. It always waits for both, even
  under ``step_choice = "incremental"``: the step record holds the scratch arm's stresses and
  search either way, and a record that differs from run_chain's is out of scope (07, 9 Dec);
- ``publish``: the gate and publish, after every other job of the chain.

A step whose map is made is not planned again, and a made arm of an unfinished step is kept
(Q532): pass what the work area holds as ``made``.

``order`` says which of two jobs that could both start goes in first. On a FIFO site (o) that is
the order they run in, because jobs that become eligible together run in submission order:

- ``together``: step by step, scratch then incremental then choose;
- ``incremental-first``: step by step, the incremental arm before the scratch arm;
- ``scratch-first``: every scratch arm as early as its dependencies allow. With mode B that is
  all of them, before any incremental arm.
"""

from __future__ import annotations

import argparse
import heapq
import shlex
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from af.ops.scheduler import Slurm, scheduler_for

FIRST, INC, SCR, CHOOSE, PUBLISH = "first", "inc", "scr", "choose", "publish"
ARMS = (FIRST, INC, SCR, CHOOSE, PUBLISH)
ORDERS = ("together", "incremental-first", "scratch-first")


@dataclass(frozen=True)
class Node:
    """One job: an arm of a step, and the names of the jobs it runs after."""

    arm: str
    step: int | None
    after: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        return PUBLISH if self.arm == PUBLISH else f"{self.arm}-{self.step:04d}"


def node_name(arm: str, step: int | None = None) -> str:
    return Node(arm, step).name


def plan_steps(
    last: int,
    *,
    made: frozenset[str] = frozenset(),
    scratch_ahead_from: int | None = None,
    order: str = "together",
) -> list[Node]:
    """The jobs still to run for steps 0..``last``, in an order a scheduler can take them in.

    ``made``: names of jobs whose output the work area already holds (``choose-0007`` for a
    chosen step, ``scr-0008`` for a made arm, ``first-0000`` for step 0). Every name it holds
    must be one this chain plans: anything else is refused (design rule 1)."""
    if last < 0:
        raise ValueError(f"last step {last}: a chain has at least step 0")
    if order not in ORDERS:
        raise ValueError(f"order {order!r}: known {', '.join(ORDERS)}")
    if scratch_ahead_from is not None and not 1 <= scratch_ahead_from <= last:
        raise ValueError(f"scratch_ahead_from {scratch_ahead_from}: not a step in 1..{last}")
    every = _every_node(last, scratch_ahead_from)
    unknown = sorted(made - {n.name for n in every})
    if unknown:
        raise ValueError(f"made names no job of this chain: {', '.join(unknown)}")
    made = made | _made_by_choice(made, last)
    todo = [
        Node(n.arm, n.step, tuple(a for a in n.after if a not in made))
        for n in every
        if n.name not in made
    ]
    return _submission_order(todo, order)


def _every_node(last: int, ahead: int | None) -> list[Node]:
    nodes = [Node(FIRST, 0)]
    previous = node_name(FIRST, 0)
    for k in range(1, last + 1):
        scr_after = () if ahead is not None and k >= ahead else (previous,)
        inc, scr = Node(INC, k, (previous,)), Node(SCR, k, scr_after)
        choose = Node(CHOOSE, k, (inc.name, scr.name))
        nodes += [inc, scr, choose]
        previous = choose.name
    sinks = {n.name for n in nodes} - {a for n in nodes for a in n.after}
    nodes.append(Node(PUBLISH, None, tuple(sorted(sinks))))
    return nodes


def _made_by_choice(made: frozenset[str], last: int) -> set[str]:
    """A chosen step has both arms, whatever the work area kept of them: neither is re-run."""
    return {
        node_name(arm, k)
        for k in range(1, last + 1)
        if node_name(CHOOSE, k) in made
        for arm in (INC, SCR)
    }


def job_args(node: Node) -> list[str]:
    """What ``python -m af.ops.job SPEC`` takes to run this job (af.ops.job.main)."""
    if node.arm == PUBLISH:
        return ["--arm", PUBLISH]
    return ["--step", str(node.step), "--arm", node.arm]


JOBS_FILE = "STEP-JOBS"
"""``<job name> <job id>`` per submitted job, in the chain's remote directory: what the check line
reads."""
SUBMITTED = "STEP JOBS SUBMITTED"


class SubmitError(Exception):
    """A submission stopped; every job it had submitted is cancelled."""


def submit_jobs(
    plan: list[Node],
    *,
    prefix: str,
    options: Callable[[Node], list[str]],
    command: Callable[[Node], str],
    jobs_file: Path,
) -> list[str]:
    """Run on the site: one ``sbatch`` per job, in plan order, each naming its dependencies' ids.

    All or nothing: if any submission fails, every job submitted here is cancelled and
    :class:`SubmitError` says so, so the queue never holds half a chain whose missing jobs
    nothing would make. The ids go to ``jobs_file`` as they are given."""
    ids: dict[str, str] = {}
    jobs_file.write_text("")
    lines = []
    for node in plan:
        argv = [
            "sbatch",
            "--parsable",
            f"--job-name={prefix}-{node.name}",
            "--kill-on-invalid-dep=yes",
            *options(node),
        ]
        if node.after:
            argv.append("--dependency=afterok:" + ":".join(ids[a] for a in node.after))
        done = subprocess.run(
            [*argv, "--wrap", command(node)], capture_output=True, text=True, check=False
        )
        job_id = done.stdout.strip().split(";")[0]
        if done.returncode != 0 or not job_id.isdigit():
            if ids:
                subprocess.run(["scancel", *ids.values()], check=False)
            said = (done.stdout + done.stderr).strip()
            raise SubmitError(
                f"{node.name}: sbatch exit {done.returncode}, output: {said}; cancelled the"
                f" {len(ids)} job(s) submitted: nothing of this chain is queued"
            )
        ids[node.name] = job_id
        with jobs_file.open("a") as out:
            out.write(f"{node.name} {job_id}\n")
        lines.append(f"SUBMITTED {node.name} job {job_id}")
    return [*lines, f"{SUBMITTED} {len(ids)} of {len(plan)}"]


FAILED_STATES = frozenset(
    {"FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "PREEMPTED"}
)
RUNNING_STATES = frozenset({"RUNNING", "COMPLETING", "CONFIGURING"})
"""A job in any state outside these, ``PENDING``, ``COMPLETED`` and ``CANCELLED`` is reported as
UNKNOWN: an answer that is not understood is not read as progress."""
DONE, WAITING, FAILED, STOPPED, UNKNOWN = "CHAIN DONE", "WAITING", "FAILED", "STOPPED", "UNKNOWN"
EXIT = {DONE: 0, FAILED: 1, STOPPED: 1, WAITING: 4, UNKNOWN: 5}


def read_jobs(path: Path) -> list[tuple[str, str]]:
    """``(job name, id)`` per line of :data:`JOBS_FILE`."""
    rows = [line.split() for line in Path(path).read_text().splitlines() if line.strip()]
    bad = [" ".join(r) for r in rows if len(r) != 2 or not r[1].isdigit()]
    if bad or not rows:
        raise ValueError(f"{path}: not a list of '<job> <id>' lines: {bad or 'empty'}")
    return [(name, job_id) for name, job_id in rows]


def verdict(jobs: list[tuple[str, str]], states: dict[str, str]) -> tuple[list[str], str]:
    """One line per job, then the chain's state, worst first: a failure; a cancel with no failure
    (someone stopped it); a job the scheduler has no record of; done; else waiting."""
    seen = {name: states.get(job_id, UNKNOWN) for name, job_id in jobs}
    rows = [f"{name} job {job_id}: {seen[name]}" for name, job_id in jobs]

    def having(match: Callable[[str], bool]) -> list[str]:
        return [name for name, state in seen.items() if match(state)]

    failed = having(lambda s: s in FAILED_STATES)
    cancelled = having(lambda s: s == "CANCELLED")
    known = FAILED_STATES | RUNNING_STATES | {"PENDING", "COMPLETED", "CANCELLED"}
    unknown = having(lambda s: s not in known)
    done = having(lambda s: s == "COMPLETED")
    if failed:
        line = f"{FAILED}: {', '.join(failed)}; {len(cancelled)} job(s) cancelled after it"
        return [*rows, line], FAILED
    if cancelled:
        return [*rows, f"{STOPPED}: cancelled with no failure: {', '.join(cancelled)}"], STOPPED
    if unknown:
        return [*rows, f"{UNKNOWN}: no state understood for {', '.join(unknown)}"], UNKNOWN
    if len(done) == len(jobs):
        return [*rows, f"{DONE}: {len(jobs)} of {len(jobs)} job(s) completed"], DONE
    running = having(lambda s: s in RUNNING_STATES)
    line = (
        f"{WAITING}: {len(running)} running, {len(jobs) - len(running) - len(done)} pending,"
        f" {len(done)} completed of {len(jobs)}"
    )
    return [*rows, line], WAITING


def status(path: Path, scheduler: Slurm, run: Callable[[list[str]], str]) -> tuple[list[str], str]:
    """Ask the scheduler about every job in ``path`` (read-only) and give :func:`verdict`."""
    jobs = read_jobs(path)
    outputs = [run(argv) for argv in scheduler.states_argv([j for _, j in jobs])]
    return verdict(jobs, scheduler.parse_states(outputs))


def _run(argv: list[str]) -> str:
    """A query that fails prints nothing: its jobs then show as UNKNOWN, never as done."""
    done = subprocess.run(argv, capture_output=True, text=True, check=False)
    return done.stdout if done.returncode == 0 else ""


def main(argv: list[str] | None = None) -> int:
    """Run on the site, by the release's python, in the chain spec's remote directory.

    ``status STEP-JOBS --scheduler S``: read-only. Exit 0 when the chain is done, 4 while it
    waits, 1 when it failed or was stopped, 5 when a job's state is not known.

    ``submit SPEC --scheduler S --prefix P --python PY --order O [--scratch-ahead-from K]
    --arm-options "..." --choose-options "..."``: plans the jobs still to run from the work area
    (af.ops.chainjob.step_state) and submits them (:func:`submit_jobs`). Refuses while any job
    named ``P-*`` of ours is queued or running: a second submission would map the same arms
    twice. Exit 0 when every job was submitted, 3 when it stopped."""
    parser = argparse.ArgumentParser(prog="python -m af.ops.steps")
    sub = parser.add_subparsers(dest="command", required=True)
    st = sub.add_parser("status")
    st.add_argument("jobs", type=Path)
    st.add_argument("--scheduler", required=True)
    su = sub.add_parser("submit")
    su.add_argument("spec", type=Path)
    su.add_argument("--scheduler", required=True)
    su.add_argument("--prefix", required=True)
    su.add_argument("--python", required=True)
    su.add_argument("--order", required=True, choices=ORDERS)
    su.add_argument("--scratch-ahead-from", type=int)
    su.add_argument("--arm-options", required=True, help="sbatch options of first/inc/scr/publish")
    su.add_argument("--choose-options", required=True, help="sbatch options of choose")
    args = parser.parse_args(argv)
    if args.command == "status":
        try:
            lines, state = status(args.jobs, scheduler_for(args.scheduler), _run)
        except (OSError, ValueError) as error:
            print(f"STOP: {error}")
            return 2
        print("\n".join(lines))
        return EXIT[state]
    try:
        lines = _submit(args)
    except (SubmitError, ValueError) as error:
        print(f"STOP: {error}")
        return 3
    print("\n".join(lines))
    return 0


def _submit(args: argparse.Namespace) -> list[str]:
    from af.ops import chainjob

    queued = [
        row.split("\t")[1]
        for row in _run(["/bin/sh", "-c", scheduler_for(args.scheduler).our_queue()]).splitlines()
        if "\t" in row and row.split("\t")[1].startswith(f"{args.prefix}-")
    ]
    if queued:
        raise SubmitError(f"jobs of this chain are queued or running: {', '.join(queued)}")
    spec = chainjob.load_chain_spec(args.spec)
    n, made = chainjob.step_state(spec)
    plan = plan_steps(
        n - 1, made=made, scratch_ahead_from=args.scratch_ahead_from, order=args.order
    )
    arm, choose = shlex.split(args.arm_options), shlex.split(args.choose_options)

    def options(node: Node) -> list[str]:
        return [*(choose if node.arm == CHOOSE else arm), "-o", f"{node.name}-%j.out"]

    def command(node: Node) -> str:
        job = shlex.join([args.python, "-m", "af.ops.job", args.spec.name, *job_args(node)])
        return f'{job}; rc=$?; echo "JOB EXIT=$rc"; exit $rc'  # the scheduler records it

    head = f"PLAN {len(plan)} job(s): steps 0..{n - 1}, {len(made)} made, order {args.order}"
    return [head, *submit_jobs(plan, prefix=args.prefix, options=options, command=command,
                               jobs_file=Path(JOBS_FILE))]  # fmt: skip


def _submission_order(nodes: list[Node], order: str) -> list[Node]:
    """A topological order (a job's dependencies are submitted before it, as afterok needs
    their ids), choosing among ready jobs by ``order``."""
    within_step = {FIRST: 0, SCR: 1, INC: 1, CHOOSE: 2, PUBLISH: 3}
    within_step[INC if order == "incremental-first" else SCR] = 0

    def key(n: Node) -> tuple[int, int, int]:
        """(scratch-first's early class, step, place within the step); publish goes last."""
        early = 0 if order == "scratch-first" and n.arm == SCR else 1
        step = len(nodes) if n.step is None else n.step
        return (early, step, within_step[n.arm])

    by_name = {n.name: n for n in nodes}
    waiting = {n.name: {a for a in n.after if a in by_name} for n in nodes}
    ready = [(key(n), n.name) for n in nodes if not waiting[n.name]]
    heapq.heapify(ready)
    out: list[Node] = []
    while ready:
        _, name = heapq.heappop(ready)
        out.append(by_name[name])
        for other, needs in waiting.items():
            if name in needs:
                needs.discard(name)
                if not needs:
                    heapq.heappush(ready, (key(by_name[other]), other))
    if len(out) != len(nodes):  # cannot happen for a plan made here; a guard, not a path
        raise ValueError("the jobs' dependencies form a cycle")
    return out


if __name__ == "__main__":
    sys.exit(main())
