"""Chain-test fixtures: the numpy stand-in, registered for the tests only.

af ships one optimiser, the core (af.chain.backend.BACKENDS). The tests also run chains on a
numpy stand-in (tests/chain/stub_optimiser.py), which is fast and needs no compiled core, and
some name it by key: `optimiser = "stub"` in a run config, or a chunk problem file written for
it. This fixture registers that key for the length of each chain test and no longer.

A split map's chunks run as child processes (`python -m af.chain.starts`), which see only what
af ships, so a chunk written for the stand-in is run in this process instead: the same entry
point, the same log file and the same artefact checks (af.run.job.finish). Every other job,
the core's chunks among them, still runs as a child process.
"""

from __future__ import annotations

import contextlib
import traceback
from pathlib import Path

import pytest

from af.chain import backend, starts
from af.run.job import Job, finish, now
from af.run.local import LocalRunner

from .stub_optimiser import StubOptimiser

STARTS = ["-m", "af.chain.starts"]


def _stand_in_chunk(job: Job) -> bool:
    argv = job.argv()
    if argv[1:3] != STARTS:
        return False
    key = starts.read_problem(Path(argv[3]))[3]
    return key != "core" and key in backend.BACKENDS


def _run_in_process(job: Job):  # -> JobResult | Failure
    job.log.parent.mkdir(parents=True, exist_ok=True)
    started = now()
    with job.log.open("w") as stream, contextlib.redirect_stdout(stream):
        try:
            returncode = starts.main(job.argv()[3:])
        except Exception:  # what the child would print before exiting non-zero
            stream.write(traceback.format_exc())
            returncode = 1
    return finish(job, returncode, started)


@pytest.fixture(autouse=True)
def stub_backend(monkeypatch: pytest.MonkeyPatch) -> type[StubOptimiser]:
    """Make the key "stub" name the stand-in, as a run config or problem file would."""
    monkeypatch.setitem(backend.BACKENDS, "stub", StubOptimiser)
    child = LocalRunner._run_one

    def run_one(self: LocalRunner, job: Job):
        return _run_in_process(job) if _stand_in_chunk(job) else child(self, job)

    monkeypatch.setattr(LocalRunner, "_run_one", run_one)
    return StubOptimiser
