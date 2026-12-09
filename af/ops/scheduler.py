"""What af.ops asks a site's batch scheduler, in one place, chosen by the site file.

A site names its scheduler (``scheduler = "slurm"``); nothing else in af.ops should spell a
scheduler command. Each method returns a shell fragment for a script that runs on the site,
and the fragments print plain fields the caller parses, so a second scheduler is a second class
here, not edits across the package. Only SLURM exists today (o and CSD3 both run it); the
commands that af.ops.line, batch and worklock still spell themselves move here as they are
next changed.
"""

from __future__ import annotations

from dataclasses import dataclass

STATE_FIELDS = ("state", "node", "elapsed", "limit", "exit_code", "end")
"""What :meth:`Slurm.job_state` prints for one job, tab-separated, in this order."""


@dataclass(frozen=True)
class Slurm:
    queue_lists_all_users: bool = True
    """List every user's queue and keep ours: on some login nodes ``squeue -u $USER`` prints
    nothing (o's does). On a large shared site, False asks for ours only."""

    def job_state(self, job_var: str) -> str:
        """One line for the job whose id is in shell variable ``job_var``: :data:`STATE_FIELDS`,
        tab-separated, or nothing when accounting has no record of it (purged, or none kept).
        ``-X``: the allocation only, not its steps; ``-P``: '|'-separated, never padded."""
        return (
            f'sacct -n -X -P -j "${job_var}" -o State,NodeList,Elapsed,Timelimit,ExitCode,End '
            "2>/dev/null | head -1 | tr '|' '\\t'"
        )

    def our_queue(self) -> str:
        """Our queued and running jobs, one per line: id, name, state, node (tab-separated)."""
        if self.queue_lists_all_users:
            return (
                "squeue -h -o '%u|%i|%j|%T|%N' 2>/dev/null "
                '| awk -F\'|\' -v u="$USER" \'$1 == u {print $2 "\\t" $3 "\\t" $4 "\\t" $5}\''
            )
        return "squeue -h -u \"$USER\" -o '%i|%j|%T|%N' 2>/dev/null | tr '|' '\\t'"

    def states_argv(self, ids: list[str]) -> list[list[str]]:
        """Commands whose output :meth:`parse_states` reads: the queue first (what is pending or
        running now), then accounting (what has ended), each printing ``id|STATE`` lines."""
        joined = ",".join(ids)
        return [
            ["squeue", "-h", "-j", joined, "-o", "%i|%T"],
            ["sacct", "-n", "-X", "-P", "-j", joined, "-o", "JobID,State"],
        ]

    @staticmethod
    def parse_states(outputs: list[str]) -> dict[str, str]:
        """``id -> STATE``; the queue's answer wins over accounting's (it is the newer).
        ``CANCELLED by 123`` is read as ``CANCELLED``."""
        states: dict[str, str] = {}
        for text in reversed(outputs):
            for row in text.splitlines():
                job_id, _, state = row.strip().partition("|")
                if job_id and state:
                    states[job_id] = state.split()[0]
        return states


SCHEDULERS = {"slurm": Slurm}


def scheduler_for(name: str, *, queue_lists_all_users: bool = True) -> Slurm:
    """The site file's ``scheduler``; an unknown name is an error (no default)."""
    if name not in SCHEDULERS:
        raise ValueError(f"scheduler {name!r}: known {sorted(SCHEDULERS)}")
    return SCHEDULERS[name](queue_lists_all_users=queue_lists_all_users)
