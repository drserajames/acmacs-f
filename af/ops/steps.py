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
- ``choose(k)``: reads both arms and applies the chain's rule. It waits for ``scr(k)`` only when
  the scratch arm can win (``scratch_decides``); otherwise the scratch arm is measured, not used;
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

import heapq
import shlex
from collections.abc import Callable
from dataclasses import dataclass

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
    scratch_decides: bool = True,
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
    every = _every_node(last, scratch_ahead_from, scratch_decides)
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


def _every_node(last: int, ahead: int | None, scratch_decides: bool) -> list[Node]:
    nodes = [Node(FIRST, 0)]
    previous = node_name(FIRST, 0)
    for k in range(1, last + 1):
        scr_after = () if ahead is not None and k >= ahead else (previous,)
        inc, scr = Node(INC, k, (previous,)), Node(SCR, k, scr_after)
        choose_after = (inc.name, scr.name) if scratch_decides else (inc.name,)
        choose = Node(CHOOSE, k, choose_after)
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


JOBS_FILE = "STEP-JOBS"
"""``<job name> <job id>`` per submitted job, in the chain's remote directory: what the check line
reads."""
SUBMITTED = "STEP JOBS SUBMITTED"


def submit_script(
    plan: list[Node],
    *,
    prefix: str,
    options: Callable[[Node], list[str]],
    command: Callable[[Node], str],
) -> str:
    """The site side: one ``sbatch`` per job, in plan order, each naming its dependencies' ids.

    All or nothing: if any submission fails, every job this script submitted is cancelled and it
    stops, so the queue never holds half a chain whose missing jobs nothing would make. The ids
    go to :data:`JOBS_FILE` as they are given."""
    q = shlex.quote
    lines = [
        "set -u",
        f": > {JOBS_FILE}",
        'submitted=""',
        "n=0",
    ]
    for node in plan:
        var = _var(node.name)
        dependency = (
            [f"--dependency=afterok:{':'.join(f'${_var(a)}' for a in node.after)}"]
            if node.after
            else []
        )
        argv = [
            "sbatch",
            "--parsable",
            f"--job-name={prefix}-{node.name}",
            "--kill-on-invalid-dep=yes",
            *options(node),
        ]
        # the dependency holds shell variables, so it is quoted apart from the rest
        sbatch = " ".join([shlex.join(argv), *(f'"{d}"' for d in dependency)])
        lines += [
            f"out=$({sbatch} --wrap {q(command(node))}); rc=$?",
            f"{var}=${{out%%;*}}",
            f'case "${var}" in ""|*[!0-9]*) '
            f'echo "STOP: {node.name}: sbatch exit $rc, output: $out"; '
            '[ -n "$submitted" ] && scancel $submitted; '
            'echo "STOP: cancelled the $n job(s) submitted: nothing of this chain is queued"; '
            "exit 3;; esac",
            f'submitted="$submitted ${var}"; n=$((n + 1))',
            f'echo "{node.name} ${var}" >> {JOBS_FILE}',
            f'echo "SUBMITTED {node.name} job ${var}"',
        ]
    lines += [f'echo "{SUBMITTED} $n of {len(plan)}"', ""]
    return "\n".join(lines)


def _var(name: str) -> str:
    return "j_" + name.replace("-", "_")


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
