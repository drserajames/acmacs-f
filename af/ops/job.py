"""One tree build, start to finish, inside its allocation: checks, stages, gates, publish.

    python -m af.ops.job SPEC [--check]

The spec (:class:`TreeJobSpec`, TOML) names the tree run config and only what that config
cannot say: which version must be CURRENT when the build starts, the sha256 of each file the
run reads, and the trunk pairs to check before and after. Everything else (store, work area,
export, clade pin, limits) is read from the run config, so the two cannot disagree.

Order, each step stopping the job on failure:

1. **checks** (all of them run, then all failures are reported together):
   the run config parses and names the subtype; the work area is new; the store's CURRENT
   is ``previous`` and that version passes a deep Store.verify; the config's ``previous`` is
   that version's tree.nwk; every pinned file has its sha256; the nomenclature clone is at
   the clade pin with no local changes; the trunk pairs pass on the previous tree.
2. ``af.tree.stages --until populate``;
3. the populate gate and the trunk pairs on the new tree (:mod:`af.tree.gates`);
4. ``af.tree.stages --until publish``, which records this spec in PROVENANCE.

``--check`` runs step 1 only. Queue and node rules belong to whoever submits the job.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from af.store import Store
from af.store.work import Work
from af.tree import gates
from af.util.config import load_config
from af.util.launch import launch_record

log = logging.getLogger(__name__)

LAUNCHER = "af.ops.job"
PREVIOUS_TREE = "tree.nwk"
DONE = ("ran", "skipped")  # a failed step raises in the pipeline; these are the only outcomes


class JobError(RuntimeError):
    """A precondition or a gate failed: nothing after it ran."""


@dataclass(frozen=True)
class TrunkPair:
    """A clade, its parent, states its leaves carry, and how many may contradict one."""

    parent: str
    child: str
    states: list[str]
    limit: int


@dataclass(frozen=True)
class Pin:
    path: Path
    sha256: str


@dataclass(frozen=True)
class TreeJobSpec:
    run_config: Path
    subtype: str
    previous: str
    """The version that must be CURRENT when the build starts: the tree it supersedes."""
    pins: list[Pin]
    trunk_previous: list[TrunkPair]
    """Checked on ``previous`` before anything runs (at the pin it was labelled at)."""
    trunk_new: list[TrunkPair]
    """Checked on the populated tree before publish (at this run's pin)."""
    notes: list[str] = field(default_factory=list)


def load_spec(path: Path) -> TreeJobSpec:
    return load_config(Path(path), TreeJobSpec)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _trunk(directory: Path, pairs: list[TrunkPair], failed: list[str]) -> None:
    for pair in pairs:
        report = gates.trunk_check(
            directory, pair.parent, pair.child, gates.parse_states(pair.states), limit=pair.limit
        )
        log.info("%s", report.text().rstrip())
        if not report.passed:
            failed.append(f"trunk {pair.parent} > {pair.child} on {directory}: {report.verdict}")


def check(spec: TreeJobSpec) -> None:
    """Step 1. Raises :class:`JobError` listing every failure."""
    from af.tree.stages import _inputs, clade_source, load_run_config

    failed: list[str] = []
    config = load_run_config(spec.run_config)
    inputs = _inputs(config, spec.subtype)
    if config.paths.work.exists():
        failed.append(f"the work area {config.paths.work} exists: a run starts afresh")
    store = Store.open(config.paths.store)
    dataset = f"{spec.subtype}/{inputs.purpose}"
    current = store.current("trees", dataset)
    if current.version != spec.previous:
        failed.append(f"trees/{dataset} CURRENT is {current.version}, not {spec.previous}")
    else:
        store.verify(current)
        log.info("trees/%s@%s is CURRENT and verifies", dataset, current.version)
        expected = store.version_dir(current) / PREVIOUS_TREE
        if inputs.previous is None or inputs.previous.resolve() != expected.resolve():
            failed.append(f"the config's previous is {inputs.previous}, not {expected}")
        _trunk(store.version_dir(current), spec.trunk_previous, failed)
    for pin in spec.pins:
        actual = sha256(pin.path) if pin.path.is_file() else "missing"
        if actual != pin.sha256:
            failed.append(f"{pin.path}: sha256 {actual}, pinned {pin.sha256}")
    clades = clade_source(inputs, config.paths.nomenclature)
    if clades is not None:
        head = _git(clades.clone, "rev-parse", "HEAD")
        if head != clades.commit:
            failed.append(f"{clades.clone} is at {head}, not the clade pin {clades.commit}")
        if _git(clades.clone, "status", "--porcelain"):
            failed.append(f"{clades.clone} has local changes")
    if failed:
        raise JobError(f"{len(failed)} check(s) failed:\n  " + "\n  ".join(failed))
    log.info("CHECKS PASS: %s", spec.run_config)


def _git(clone: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(clone), *args], capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        return f"(git failed: {done.stderr.strip()})"
    return done.stdout.strip()


def run(spec: TreeJobSpec, spec_path: Path) -> str:
    """Steps 1-4. Returns the published version id."""
    from af.tree import stages
    from af.tree.placement import limit_for, load_placement_limits

    check(spec)
    config = stages.load_run_config(spec.run_config)
    inputs = stages._inputs(config, spec.subtype)
    if inputs.export is None or inputs.clade_conflicts is None or inputs.clade_pin is None:
        raise JobError("the run config needs export, clade_conflicts and clade_pin for the gates")
    if inputs.placement_limits is None:
        raise JobError("the run config needs placement_limits for the populate gate")
    placement = limit_for(load_placement_limits(inputs.placement_limits), spec.subtype)
    Work.create(config.paths.work)
    _stages(spec, "populate")
    layout = stages.layout_for(config.paths, spec.subtype, inputs.purpose)
    report = gates.gate_populate(
        layout.i6,
        inputs.export,
        inputs.clade_conflicts,
        inputs.clade_pin,
        placement=placement.min_correlation,
    )
    log.info("%s", report.text().rstrip())
    failed: list[str] = [] if report.passed else [report.verdict]
    _trunk(layout.i6, spec.trunk_new, failed)
    if failed:
        raise JobError("not published:\n  " + "\n  ".join(failed))
    launch = launch_record(LAUNCHER, spec.run_config, spec=spec_path)
    _stages(spec, "publish", launch=launch)
    store = Store.open(config.paths.store)
    version = store.current("trees", f"{spec.subtype}/{inputs.purpose}").version
    if version == spec.previous:
        raise JobError(f"publish ran but CURRENT is still {version}")
    log.info("PUBLISHED trees/%s/%s@%s", spec.subtype, inputs.purpose, version)
    return version


def _stages(spec: TreeJobSpec, until: str, launch: dict[str, Any] | None = None) -> None:
    """The pipeline stops at the first failure and raises; a step that did not finish is a
    failure here too, so a gate never reads a half-made populate directory."""
    from af.tree import stages

    outcomes = stages.run(spec.run_config, [spec.subtype], until=until, launch=launch)
    bad = [o for o in outcomes[spec.subtype] if o.status not in DONE]
    if bad:
        raise JobError(f"stages --until {until}: " + ", ".join(f"{o.name} {o.status}" for o in bad))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("spec", type=Path)
    parser.add_argument("--check", action="store_true", help="the checks only; run nothing")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    spec = load_spec(args.spec)
    try:
        if args.check:
            check(spec)
            print("CHECK ONLY: every precondition holds; nothing run")
        else:
            run(spec, args.spec)
    except JobError as error:
        print(f"STOP: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
