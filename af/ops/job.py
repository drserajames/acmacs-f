"""One tree build, start to finish, inside its allocation: checks, stages, gates, publish.

    python -m af.ops.job SPEC [--check]

A spec with ``kind = "chain"`` is a chain job (:mod:`af.ops.chainjob`); any other is a tree job.

The spec (:class:`TreeJobSpec`, TOML) names the tree run config and only what that config
cannot say: which version must be CURRENT when the build starts, the sha256 of each file the
run reads, and the trunk pairs to check before and after. Everything else (store, work area,
export, clade pin, limits) is read from the run config, so the two cannot disagree.

Order, each step stopping the job on failure:

1. **checks** (all of them run, then all failures are reported together):
   the run config parses and names the subtype; the work area is new; the store holds the
   spec's marker file, if it names one, and no batch holds BUSY; CMAPLE is the running
   release's own (``cmaple_in_release``); the tree it starts from passes a deep Store.verify
   and is the config's ``previous``; every pinned file has its sha256; the nomenclature clone
   is at the clade pin with no local changes; the trunk pairs pass on the previous tree.

   The tree it starts from is either ``previous``, the built dataset's own CURRENT (the
   weekly case), or a ``seed``: a named version of ANOTHER dataset, which need not be that
   dataset's CURRENT (a shipped-leaf-set tree seeded from its round's fidelity tree), or
   nothing: **from scratch**, naming neither (Sarah, Q505, 7 Dec 2026: a tree rebuilt without
   inheriting an earlier tree's topology). With a seed or from scratch, ``target`` says what
   the built dataset must hold: ``"new"`` (nothing at all, not even a directory left by a
   failed publish) or the version id of its CURRENT.

   From scratch, the run config must name no ``previous`` tree (CMAPLE starts from none) and
   ``trunk_previous`` must be empty: with no starting tree there is nothing to check it on,
   so the spec says so rather than having its pairs skipped. **What a from-scratch job gives
   up** is that check, the trunk on the tree it starts from; the trunk pairs on the new tree
   (``trunk_new``) and the populate gate still run.
2. ``af.tree.stages --until populate``;
3. the populate gate and the trunk pairs on the new tree (:mod:`af.tree.gates`);
4. ``af.tree.stages --until publish``, which records this spec in PROVENANCE.

``--check`` runs step 1 only. Queue and node rules belong to whoever submits the job.
"""

from __future__ import annotations

import argparse
import logging
import resource
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn

from af.store import Store, StoreError, busy
from af.store.ref import StoreRef
from af.store.work import Work
from af.tree import gates
from af.util.artefacts import sha256_path
from af.util.config import load_config
from af.util.launch import launch_record

log = logging.getLogger(__name__)

LAUNCHER = "af.ops.job"
PREVIOUS_TREE = "tree.nwk"
NEW = "new"
"""``target`` for a dataset that does not exist yet."""
RAN = "ran"
SKIPPED = "skipped"
"""A failed step raises in the pipeline; these are the only other outcomes. In a job's fresh
work area every stage must run: a skipped one means a stale record (05, 6 Dec 2026)."""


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
class Seed:
    """A version of another dataset to start from, named in full: the id is only a prefix."""

    dataset: str
    version: str
    manifest_sha256: str


@dataclass(frozen=True)
class TreeJobSpec:
    run_config: Path
    subtype: str
    pins: list[Pin]
    trunk_previous: list[TrunkPair]
    """Checked on the tree the build starts from, before anything runs (at its own pin)."""
    trunk_new: list[TrunkPair]
    """Checked on the populated tree before publish (at this run's pin)."""
    notes: list[str] = field(default_factory=list)
    previous: str | None = None
    """The built dataset's version that must be CURRENT when the build starts (weekly)."""
    seed: Seed | None = None
    """Or: another dataset's version to start from (see the module docstring)."""
    target: str | None = None
    """With ``seed``, or from scratch (neither ``previous`` nor ``seed``): ``"new"``, or the
    built dataset's CURRENT version id."""
    store_marker: str | None = None
    """A file the store must hold (``FIDELITY-STORE``): a fidelity job cannot write elsewhere."""
    cmaple_in_release: bool = True
    """CMAPLE must be ``bin/cmaple`` of the release running the job, so a tree is never built
    by a CMAPLE the release did not pin. Off only for tests with a stand-in."""

    @property
    def from_scratch(self) -> bool:
        """Neither ``previous`` nor ``seed``: CMAPLE builds from no starting tree."""
        return self.previous is None and self.seed is None

    def __post_init__(self) -> None:
        if self.previous is not None and self.seed is not None:
            raise ValueError("name at most one of previous (weekly) and seed")
        if (self.previous is None) != (self.target is not None):
            raise ValueError(
                "target goes with seed or from scratch (no previous, no seed): 'new' or the "
                "built dataset's CURRENT; never with previous"
            )
        if self.from_scratch and self.trunk_previous:
            raise ValueError(
                "from scratch (no previous, no seed): trunk_previous must be empty, as there "
                "is no starting tree to check it on"
            )
        if self.seed is not None and "/" not in self.seed.dataset:
            raise ValueError(f"seed dataset {self.seed.dataset!r}: '<subtype>/<purpose>'")


def peak_memory() -> dict[str, Any]:
    """This process's peak resident memory and its largest waited-for child's (the optimiser,
    CMAPLE), as getrusage reports them: no reliance on SLURM accounting, whose MaxRSS is
    blank on some sites (07-v12, 6 Dec 2026). Linux counts KiB, macOS bytes."""
    unit = "bytes" if sys.platform == "darwin" else "KiB"
    return {
        "self": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "children": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "unit": unit,
    }


def load_spec(path: Path) -> TreeJobSpec:
    return load_config(Path(path), TreeJobSpec)


def spec_kind(path: Path) -> str:
    """``chain`` for a chain spec; ``tree`` for a tree spec, which names no kind."""
    with Path(path).open("rb") as file:
        kind = tomllib.load(file).get("kind", "tree")
    if kind not in ("tree", "chain"):
        raise ValueError(f"{path}: kind {kind!r} is neither tree nor chain")
    return str(kind)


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

    for note in spec.notes:
        log.info("NOTE: %s", note)
    failed: list[str] = []
    config = load_run_config(spec.run_config)
    inputs = _inputs(config, spec.subtype)
    if config.paths.work.exists():
        failed.append(f"the work area {config.paths.work} exists: a run starts afresh")
    store = Store.open(config.paths.store)
    if spec.store_marker is not None and not (store.root / spec.store_marker).is_file():
        failed.append(f"{store.root} has no {spec.store_marker}: not the store this job is for")
    held = [marker.name for marker in busy.live_markers(store.root)]
    if held:
        failed.append(f"{store.root} is held by batch(es) {', '.join(held)} (BUSY)")
    if spec.cmaple_in_release:
        _cmaple_in_release(config.trees.cmaple_for(spec.subtype).executable, failed)
    dataset = f"{spec.subtype}/{inputs.purpose}"
    start = _start(store, dataset, spec, failed)
    if start is not None:
        _check_start(store, start, inputs.previous, spec, failed)
    if spec.from_scratch and inputs.previous is not None:
        failed.append(f"from scratch, but the run config's previous is {inputs.previous}")
    if spec.from_scratch:
        log.info("from scratch: no starting tree, so no trunk check on one (trunk_new still runs)")
    for pin in spec.pins:
        actual = sha256_path(pin.path) if pin.path.is_file() else "missing"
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


def _check_start(
    store: Store, start: StoreRef, previous: Path | None, spec: TreeJobSpec, failed: list[str]
) -> None:
    """The tree the build starts from verifies, is the config's previous, and passes the
    trunk pairs. A failure here is reported with the other checks, which still run."""
    try:
        store.verify(start)
    except StoreError as error:
        failed.append(str(error))
        return
    log.info("start from trees/%s@%s: it verifies", start.dataset, start.version)
    expected = store.version_dir(start) / PREVIOUS_TREE
    if previous is None or previous.resolve() != expected.resolve():
        failed.append(f"the config's previous is {previous}, not {expected}")
    _trunk(store.version_dir(start), spec.trunk_previous, failed)


def _start(store: Store, dataset: str, spec: TreeJobSpec, failed: list[str]) -> StoreRef | None:
    """The version the build starts from, after the checks on what the built dataset holds."""
    here = store.dataset_dir("trees", dataset)
    current = _current(store, dataset)
    if spec.previous is not None:  # weekly
        if current is None or current.version != spec.previous:
            now = "none" if current is None else current.version
            failed.append(f"trees/{dataset} CURRENT is {now}, not {spec.previous}")
            return None
        return current
    if spec.target == NEW and here.exists():
        now = "none" if current is None else current.version
        failed.append(f"target is new, but {here} exists (CURRENT {now})")
    elif spec.target != NEW and (current is None or current.version != spec.target):
        now = "none" if current is None else current.version
        failed.append(f"trees/{dataset} CURRENT is {now}, not the target {spec.target}")
    seed = spec.seed
    if seed is None:  # from scratch: the target's checks above are all there is
        return None
    if seed.dataset.split("/")[0] != spec.subtype:
        failed.append(f"seed trees/{seed.dataset} is not a {spec.subtype} tree")
        return None
    try:
        ref = StoreRef("trees", seed.dataset, seed.version, seed.manifest_sha256)
        store.resolve(ref)
    except StoreError as error:
        failed.append(f"seed trees/{seed.dataset}@{seed.version}: {error}")
        return None
    return ref


def _current(store: Store, dataset: str) -> StoreRef | None:
    if not (store.dataset_dir("trees", dataset) / "CURRENT").is_file():
        return None
    return store.current("trees", dataset)


def _cmaple_in_release(executable: str, failed: list[str]) -> None:
    from af.tree.stages import tool_path

    own = Path(sys.prefix) / "bin" / "cmaple"
    found = shutil.which(executable, path=tool_path())
    if found is None or Path(found).resolve() != own.resolve():
        failed.append(f"CMAPLE {executable} is {found}, not this release's {own}")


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
    _stages(spec, "populate", ran=None)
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
    launch["peak_memory"] = peak_memory()  # through build, ASR and populate
    _stages(spec, "publish", ran={"publish"}, launch=launch)
    store = Store.open(config.paths.store)
    version = store.current("trees", f"{spec.subtype}/{inputs.purpose}").version
    if version in (spec.previous, spec.target):
        raise JobError(f"publish ran but CURRENT is still {version}")
    log.info("PUBLISHED trees/%s/%s@%s", spec.subtype, inputs.purpose, version)
    return version


def _stages(
    spec: TreeJobSpec, until: str, *, ran: set[str] | None, launch: dict[str, Any] | None = None
) -> None:
    """The pipeline stops at the first failure and raises; a step that did not finish is a
    failure here too, so a gate never reads a half-made populate directory.

    ``ran``: the stages that must have run now; the others may only have been skipped as done
    by the earlier call. None: every stage must have run (the first call, on a fresh area)."""
    from af.tree import stages

    outcomes = stages.run(spec.run_config, [spec.subtype], until=until, launch=launch)
    bad = [
        o
        for o in outcomes[spec.subtype]
        if o.status != RAN and (ran is None or o.name in ran or o.status != SKIPPED)
    ]
    if bad:
        raise JobError(f"stages --until {until}: " + ", ".join(f"{o.name} {o.status}" for o in bad))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("spec", type=Path)
    parser.add_argument("--check", action="store_true", help="the checks only; run nothing")
    parser.add_argument("--step", type=int, help="a chain sent as per-step jobs: this step")
    parser.add_argument(
        "--arm", help="with --step: first|inc|scr|choose (af.ops.steps); publish takes no --step"
    )
    args = parser.parse_args(argv)
    one_job = args.step is not None or args.arm is not None
    if one_job and (
        args.check or args.arm is None or (args.arm == "publish") == (args.step is not None)
    ):
        parser.error(
            "--step K --arm first|inc|scr|choose, or --arm publish alone; not with --check"
        )
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if spec_kind(args.spec) == "chain":
            from af.ops import chainjob

            chain = chainjob.load_chain_spec(args.spec)
            if args.check:
                chainjob.check(chain)
            elif args.step is not None:
                chainjob.run_step(chain, args.step, args.arm)
            else:
                chainjob.run(chain, args.spec)  # the whole chain, or --arm publish
        elif one_job:
            raise JobError("--step/--arm are for chain specs; this is a tree spec")
        else:
            spec = load_spec(args.spec)
            if args.check:
                check(spec)
            else:
                run(spec, args.spec)
        if args.check:
            print("CHECK ONLY: every precondition holds; nothing run")
    except JobError as error:
        print(f"STOP: {error}")
        return 1
    finally:
        memory = peak_memory()
        print(f"PEAK MEMORY self={memory['self']} children={memory['children']} {memory['unit']}")
    return 0


def entry() -> NoReturn:
    """``python -m af.ops.job``: :func:`main` with SIGTERM, SIGHUP and Ctrl-C stopping it at once.

    As ``python -m af.chain`` does (af.run.job.run_main): the scheduler's SIGTERM, at a cancel
    or a time limit, gives "Exiting with 143" and that status after any store publish in flight
    has finished (its grace), instead of a bare "Terminated" traceback and status 1 while the
    interpreter waits on step threads inside uninterruptible C++ calls. The signals are
    exceptions for the whole job, the af.ops checks and publish included, not only inside the
    chain."""
    from af.run.job import run_main, signals_as_exceptions

    def guarded() -> int:
        with signals_as_exceptions():
            return main()

    run_main(guarded)


if __name__ == "__main__":
    # ``python -m af.ops.job`` runs this file as ``__main__``, a second copy of the module, while
    # chainjob raises the JobError of ``af.ops.job``. This copy's main would catch only its own
    # JobError, a different class, so every chain refusal escaped as a traceback with no STOP
    # line. The imported entry runs the main that catches the class chainjob raises.
    from af.ops.job import entry as _entry

    _entry()
