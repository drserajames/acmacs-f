"""One job at a time in a chain work area.

A chain job carries on in the work area a previous job left (af.ops.chainjob: resume is the
default, as AD's chains always did), so two jobs pointed at one area must never run at once:
both would write the same steps. The job takes ``JOB.lock`` in the area with an exclusive
create before it touches anything, names itself in it, and removes it when it ends.

A job killed by its time limit cannot remove its lock, and that job's own resubmission must not
be blocked by it for ever. So a lock whose holder is GONE is taken over, with a warning:

- held by a SLURM job: gone when the queue no longer lists that job, or lists it as ended.
  The queue is asked one job at a time (``squeue -h -j <id> -o %T``), never by user: ``squeue
  -u`` prints nothing, exit 0, on some compute nodes (o, 18 Nov 2026), which would make every
  lock look stale. As a positive control the queue must list THIS job, when it is one: if it
  does not, the queue cannot be read here and the job refuses rather than guess.
- held by a process outside SLURM: gone when, on this host, that process is gone (pid plus its
  start time, as af.store.busy decides). A lock from another host is never judged from here.

Anything that cannot be decided refuses, naming the lock to remove by hand once its holder is
known to be gone.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import socket
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from af.store.busy import process_start

log = logging.getLogger(__name__)

LOCK = "JOB.lock"

# squeue's states for a job that may still write (anything else has ended)
LIVE_STATES = frozenset(
    {
        "PENDING",
        "CONFIGURING",
        "RUNNING",
        "COMPLETING",
        "SUSPENDED",
        "REQUEUED",
        "REQUEUE_HOLD",
        "REQUEUE_FED",
        "RESIZING",
        "SIGNALING",
        "STAGE_OUT",
        "STOPPED",
    }
)


class LockError(Exception):
    """The work area is held, or whether it is held cannot be decided."""


@dataclass(frozen=True)
class Holder:
    """Who holds the lock: a SLURM job id, or a process (host, pid, its start time)."""

    job: str | None
    host: str
    pid: int
    process_started: str | None
    taken: str

    def describe(self) -> str:
        who = f"SLURM job {self.job}" if self.job else f"pid {self.pid} on {self.host}"
        return f"{who} (took it {self.taken})"


# The queue as af reads it: a job id -> its state, or None when the queue does not list it.
# Raises LockError when the queue cannot be asked at all.
Queue = Callable[[str], str | None]


def squeue_state(job: str) -> str | None:
    """``squeue -h -j <job> -o %T``: the job's state, or None once the queue has forgotten it."""
    try:
        done = subprocess.run(
            ["squeue", "-h", "-j", job, "-o", "%T"], capture_output=True, text=True, check=False
        )
    except OSError as error:
        raise LockError(f"cannot ask the queue about job {job}: {error}") from error
    if done.returncode != 0:
        if "Invalid job id" in done.stderr:
            return None  # ended long enough ago that the queue no longer knows it
        raise LockError(f"squeue -j {job} failed ({done.returncode}): {done.stderr.strip()}")
    state = done.stdout.strip().split("\n")[0].strip()
    return state or None


def me() -> Holder:
    """This process as a lock holder."""
    pid = os.getpid()
    return Holder(
        job=os.environ.get("SLURM_JOB_ID") or None,
        host=socket.gethostname(),
        pid=pid,
        process_started=process_start(pid),
        taken=datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
    )


def read(work: Path) -> Holder | None:
    path = work / LOCK
    try:
        doc = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        raise LockError(
            f"{path} is unreadable ({error}): remove it by hand if no job holds it"
        ) from error
    return Holder(**doc)


def gone(holder: Holder, myself: Holder, queue: Queue) -> str | None:
    """Why ``holder`` can no longer write (the lock is stale), or None while it may."""
    if holder.job is not None:
        if myself.job is not None:
            if holder.job == myself.job:
                return f"it is this job ({holder.job}), requeued"
            if queue(myself.job) is None:  # the positive control
                raise LockError(
                    f"the queue does not list this job ({myself.job}), so it cannot be read here:"
                    f" not judging {holder.describe()}"
                )
        state = queue(holder.job)
        if state is None:
            return f"the queue no longer lists job {holder.job}"
        if state.split()[0] not in LIVE_STATES:
            return f"job {holder.job} is {state}"
        return None
    if holder.host != myself.host:
        raise LockError(
            f"{holder.describe()} is on another host: its process cannot be checked from here"
        )
    started = process_start(holder.pid)
    if started is None:
        return f"its process {holder.pid} is gone"
    if holder.process_started and started != holder.process_started:
        return f"pid {holder.pid} is now a different process"
    return None


def take(work: Path, *, queue: Queue = squeue_state, myself: Holder | None = None) -> Holder:
    """Hold ``work`` for this job, taking over a stale lock; LockError if another job holds it."""
    myself = myself or me()
    path = work / LOCK
    for _ in range(3):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            holder = read(work)
            if holder is None:
                continue  # released between our create and our read: try again
            why = gone(holder, myself, queue)
            if why is None:
                raise LockError(
                    f"{work} is in use by {holder.describe()}: one job at a time in a work area"
                ) from None
            _set_aside(work, holder, why, myself)
            continue
        with os.fdopen(fd, "w") as f:
            json.dump(asdict(myself), f, indent=1)
            f.write("\n")
        log.info("LOCK %s held by %s", path, myself.describe())
        return myself
    raise LockError(f"could not take {path}: another job took it at the same moment")


def _set_aside(work: Path, stale: Holder, why: str, myself: Holder) -> None:
    """Move the stale lock of ``stale`` out of the way, so that only one taker can.

    Unlinking it let two jobs that both judged it stale race: A unlinks and creates its own
    lock, then B unlinks A's fresh lock and creates its own, and both run (00-v38's review).
    A rename is atomic and moves one file: of two takers one moves the stale lock and the other
    finds it gone, and both then meet at the exclusive create, which only one wins. A taker that
    moved a lock other than the one it judged (a newer one, taken since) puts it back.
    The moved lock is kept beside the live one, as the record of the takeover.
    """
    path = work / LOCK
    taken = myself.job or f"{myself.host}-{myself.pid}"
    aside = work / f"{LOCK}.stale-{datetime.datetime.now(datetime.UTC):%Y%m%dT%H%M%S%f}-{taken}"
    try:
        path.rename(aside)
    except FileNotFoundError:
        return  # another taker moved it first
    try:
        moved = Holder(**json.loads(aside.read_text()))
    except (OSError, ValueError, TypeError) as error:
        raise LockError(f"{aside}: cannot read the lock it moved aside ({error})") from error
    if moved != stale:
        try:
            os.link(aside, path)  # back where it was, never over a lock taken since
        except FileExistsError:
            raise LockError(
                f"{path}: a third job took the lock while two took over a stale one; the lock of "
                f"{moved.describe()} is in {aside}: decide by hand which job holds the work area"
            ) from None
        aside.unlink()
        return
    log.warning(
        "taking over the stale lock of %s: %s (kept as %s)", stale.describe(), why, aside.name
    )


def release(work: Path, myself: Holder) -> None:
    """Drop the lock, if it is still ours (a stale-lock takeover may have replaced it)."""
    try:
        if read(work) == myself:
            (work / LOCK).unlink(missing_ok=True)
    except LockError:
        pass
