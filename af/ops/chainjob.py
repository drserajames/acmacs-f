"""One chain build, start to finish, inside its allocation: checks, chain, gate, publish.

A chain spec (:class:`ChainJobSpec`, TOML with ``kind = "chain"``) is run by
``python -m af.ops.job SPEC [--check]`` like a tree spec. It names the chain config, the run
config, and only what they cannot say: the version that must be CURRENT when the job starts
(or that the dataset is new), the tables version the chain must read, the size and digest of
the selection, and the sha256 of every other file it reads.

**Real specs never live in this repository.** A chain spec cannot avoid naming a lab and a
dataset, so it is kept beside the site file under the private ``notes/`` directory (which is
gitignored), never at the repository root; the tests here use invented names.

Order, each step stopping the job on failure:

1. **checks** (all of them run, then all failures are reported together): the spec's
   ``dataset`` is the chain file's own (``.../chains/<lab>/<group>/<variant>.toml``); the run
   config runs locally inside the allocation (``runner`` local, no ``split``: no queue inside
   a queue) and does not publish (the job publishes after its gate); the work area is new, or
   is an af work area holding this chain alone (:func:`_existing_work`);
   the store holds the spec's marker file, if it names one, and no batch holds BUSY; the
   dataset's CURRENT is ``previous``, or with ``target = "new"`` it does not exist at all, and
   then the chain file states ``scratch_refine`` (:func:`_new_chain_states_scratch_refine`); the
   tables dataset's CURRENT is the pinned version and verifies deeply; the selection has
   ``sources`` tables and the pinned ``selection_digest``; every pinned file has its sha256.
   **The seed is a chart, not a table**: pin it under ``[[pins]]`` (the digest covers only
   the tables the chain selects); a seeded chain whose ``first_map`` no pin names is refused.
   ``[tables] dataset`` is the chain file's own, and is given exactly when the chain reads
   store tables.
2. the chain (``python -m af.chain``, in this process), holding the work area's lock
   (:mod:`af.ops.worklock`: one job at a time). **A job carries on where the last one in its
   work area stopped**, as AD's chains always have: the engine keys every step by the content
   of its inputs and its parameters, so a step already made is reused and only what is missing
   or out of date is made (a job killed by its time limit, or a chain extended by new tables).
   The counts (reused, remade, new) and the af releases that made the chain's steps are logged
   and kept in PROVENANCE (``launch.resume``): a step's key does not hold the af commit, so a
   chain carried on under a later release mixes releases, and says so;
3. the gate on the finished chain's artefacts (:func:`af.chain.gates.finished`);
4. publish, recording this spec in PROVENANCE, then the gate on the published version
   (:func:`af.chain.gates.published`): it must be CURRENT, must not be ``previous`` (so a gate
   that read the old CURRENT cannot pass a job that published nothing), must re-hash to its
   manifest, and must pass the same content checks again.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from af.chain import gates
from af.chain.__main__ import RunSettings
from af.chain.engine import STEP_RECORD
from af.ops import worklock
from af.ops.job import NEW, JobError, Pin, peak_memory
from af.store import Store, StoreError, busy
from af.store.work import WORK_FILE, Work
from af.util.artefacts import sha256_path
from af.util.config import load_config
from af.util.launch import launch_record

log = logging.getLogger(__name__)

KIND = "chain"
LAUNCHER = "af.ops.job"


@dataclass(frozen=True)
class TablesPin:
    dataset: str
    version: str


@dataclass(frozen=True)
class ChainJobSpec:
    kind: str
    chain: Path
    """``.../chains/<lab>/<group>/<variant>.toml``: the path is what names the dataset."""
    run_config: Path
    dataset: str
    """``<lab>/<group>/<variant>``, which must be the chain file's own."""
    sources: int
    """How many tables the chain selects (``len(config.tables)``, not the step count)."""
    selection_digest: str
    """sha256 of the selected table ids, sorted, one per line (af.chain.gates)."""
    pins: list[Pin]
    tables: TablesPin | None = None
    """The tables version the chain must read; None only for a chain of table files."""
    notes: list[str] = field(default_factory=list)
    previous: str | None = None
    """The dataset's CURRENT when the job starts; or ``target = "new"``."""
    target: str | None = None
    store_marker: str | None = None
    tables_dir_digest: str | None = None
    """For a chain of table files (``[tables] directory``, e.g. AD/ae inputs): the sha256 over
    the selected files' names and hashes (:func:`tables_dir_digest`). The selection digest
    covers only the ids; this covers the bytes, in one line instead of a pin per file."""
    time_minutes: int | None = None
    """This chain's SLURM time limit, over the site's [jobs.chains] one. Normally unset: a limit
    is set only for a stated reason, argued from the chain's measured per-step cost, since one
    guessed from habit stopped a good chain at its own limit."""
    no_time_limit: bool = False
    """No limit for this chain even when the site's [jobs.chains] names one (TOML has no null)."""
    cpus: int | None = None
    """This chain's CPUs, over the site's [jobs.chains] ones: one large chain can need more than
    the rest (00-v35, 6 Dec 2026: 24 for one, 16 for the others). The run config's ``threads``
    must fit in it (af.ops.line refuses a job that asks for more threads than it is given)."""

    def __post_init__(self) -> None:
        if self.time_minutes is not None and self.time_minutes < 1:
            raise ValueError("time_minutes must be at least 1")
        if self.no_time_limit and self.time_minutes is not None:
            raise ValueError("name at most one of time_minutes and no_time_limit = true")
        if self.cpus is not None and self.cpus < 1:
            raise ValueError("cpus must be at least 1")
        if self.kind != KIND:
            raise ValueError(f"kind must be {KIND!r}, not {self.kind!r}")
        if (self.previous is None) == (self.target is None):
            raise ValueError('name exactly one of previous and target = "new"')
        if self.target is not None and self.target != NEW:
            raise ValueError(f'target is "new" or absent, not {self.target!r}')
        if self.sources < 1:
            raise ValueError("sources must be at least 1")


def load_chain_spec(path: Path) -> ChainJobSpec:
    return load_config(Path(path), ChainJobSpec)


def _run_settings(spec: ChainJobSpec) -> RunSettings:
    return load_config(spec.run_config, RunSettings)


def check(spec: ChainJobSpec) -> None:
    """Step 1. Raises :class:`JobError` listing every failure."""
    from af.chain.__main__ import check_tables_dataset, dataset_from_path
    from af.chain.config import ChainConfigError, ChainSettings, selected_table_ids

    for note in spec.notes:
        log.info("NOTE: %s", note)
    failed: list[str] = []
    dataset = dataset_from_path(spec.chain)
    if dataset != spec.dataset:
        failed.append(f"the chain file is {dataset}, not the spec's {spec.dataset}")
    try:
        check_tables_dataset(spec.chain, dataset)
    except ChainConfigError as error:  # reported with the others, not instead of them (07, 6 Dec)
        failed.append(str(error))
    settings = load_config(spec.chain, ChainSettings)
    _chain_inputs(spec, settings.tables.dataset, settings.first_map, failed)
    _table_files(spec, settings.tables.directory is not None, failed)
    run = _run_settings(spec)
    if run.runner.kind != "local" or run.split is not None:
        failed.append("the run config must run locally, without split: the job is the allocation")
    if run.publish:
        failed.append("the run config must say publish = false: the job publishes after its gate")
    _existing_work(run.paths.work, spec.dataset, failed)
    store = Store.open(run.paths.store)
    if spec.store_marker is not None and not (store.root / spec.store_marker).is_file():
        failed.append(f"{store.root} has no {spec.store_marker}: not the store this job is for")
    held = [marker.name for marker in busy.live_markers(store.root)]
    if held:
        failed.append(f"{store.root} is held by batch(es) {', '.join(held)} (BUSY)")
    _current(store, spec, failed)
    if spec.target == NEW:
        _new_chain_states_scratch_refine(spec.chain, failed)
    if spec.tables is not None:
        _tables(store, spec.tables, failed)
    ids = selected_table_ids(spec.chain, run.paths.store)
    _continuation(spec, run.paths.store, run, failed)
    _seed_coverage(spec, run.paths.store, failed)
    if len(ids) != spec.sources:
        failed.append(f"the chain selects {len(ids)} tables, not the spec's {spec.sources}")
    digest = gates.selection_digest(ids)
    if digest != spec.selection_digest:
        failed.append(f"the selection's digest is {digest}, not {spec.selection_digest}")
    for pin in spec.pins:
        actual = sha256_path(pin.path) if pin.path.is_file() else "missing"
        if actual != pin.sha256:
            failed.append(f"{pin.path}: sha256 {actual}, pinned {pin.sha256}")
    if failed:
        raise JobError(f"{len(failed)} check(s) failed:\n  " + "\n  ".join(failed))
    log.info("CHECKS PASS: %s", spec.chain)


def _continuation(
    spec: ChainJobSpec, store_root: Path, run: RunSettings, failed: list[str]
) -> None:
    """The preflight stops where the job would: a run that would remake published steps (a
    revised, dropped or inserted table) without a [[tables.rerun_from]] (af.chain.carry). Then
    it checks every step's key as carrying will (af.chain.carry.check_keys: inputs from outside
    the work area and parameters, with the job's optimiser), so the PLAN says how many steps the
    run carries, and a stop no acknowledgement covers fails here. Before, the PLAN compared the
    tables alone and printed the full carry count for a run that then carried 0 of 6 and
    remade them all (a path in a key, Q694: chains use the previous work)."""
    import tempfile

    from af.chain import carry
    from af.chain.__main__ import _optimiser
    from af.chain.config import ChainConfigError, load_chain_config
    from af.chain.engine import ChainError, Mapper, chain_steps, plan_continuation

    if spec.target == NEW:
        return
    with tempfile.TemporaryDirectory() as tmp:
        try:
            cfg = load_chain_config(spec.chain, Path(tmp) / "inputs", store_root)
            head = Store.open(store_root).head("chains", spec.dataset)
            continues = carry.continuation(store_root, spec.dataset, cfg, head=head)
            if continues is None:
                return
            plan = plan_continuation(cfg, continues)
            p = continues.published
            if plan.seed_changed:
                log.info(
                    "PLAN: the seed is not chains/%s@%s's: a new chain, nothing carried",
                    spec.dataset,
                    p.version,
                )
                return
            first = 1 if p.seeded else 0
            limit = first + plan.kept_tables if plan.acknowledged is not None else len(p.steps)
            root = Path(tmp) / "work" / "chains" / spec.dataset  # outside the table inputs
            steps = chain_steps(cfg, root, Mapper(_optimiser(run), None, run.site))
            carried, stopped = carry.check_keys(steps, root, p, limit)
        except (carry.EarlierStartError, carry.CarryError, ChainError, ChainConfigError) as e:
            failed.append(str(e))
            return
    if carried < limit:
        failed.append(
            f"chains/{spec.dataset}@{p.version}: the run would carry {carried} of"
            f" {len(p.steps)} published step(s) and remake the rest ({stopped}): no"
            " acknowledgement covers that; chains use the previous work (Q694). If the change"
            " is meant: a [[tables.rerun_from]] naming the first table to remake from, or a new"
            " dataset (target = new)"
        )
    if plan.divergence is not None:
        log.warning(
            "PLAN: chains/%s@%s: carry %d of %d step(s) (%s), RE-RUN %d as acknowledged: %s",
            spec.dataset, p.version, carried, len(p.steps), stopped,
            plan.divergence.rerun_steps, plan.divergence.describe(),
        )  # fmt: skip
    else:
        log.info(
            "PLAN: chains/%s@%s: carry %d of %d step(s) (%s), remake %d, new %d",
            spec.dataset, p.version, carried, len(p.steps), stopped,
            len(p.steps) - carried, plan.new_tables,
        )  # fmt: skip


def _seed_coverage(spec: ChainJobSpec, store_root: Path, failed: list[str]) -> None:
    """The preflight refuses a seeded chain that run_chain would refuse: a seed layer no table
    covers, or a declared one a table now covers (af.chain.engine.check_seed_coverage). Checked
    here as well, so a batch's pre-check on the login node stops it instead of an allocation
    that starts and stops at once. A new chain and a continuation alike: both start there."""
    import tempfile

    from af.chain.bridge import BridgeError
    from af.chain.config import ChainConfigError, load_chain_config
    from af.chain.engine import check_seed_coverage

    with tempfile.TemporaryDirectory() as tmp:
        try:
            cfg = load_chain_config(spec.chain, Path(tmp), store_root)
            if cfg.seeded:
                check_seed_coverage(cfg)
        except (BridgeError, ChainConfigError) as error:
            failed.append(str(error))


def _existing_work(work: Path, dataset: str, failed: list[str]) -> None:
    """A work area an earlier job of this chain left is carried on in; anything else is refused,
    saying which: a directory that is not an af work area, or one holding another dataset (a
    mistyped path must not mix two chains' steps)."""
    if not work.exists() or not any(work.iterdir()):
        return
    try:
        Work.open(work)
    except StoreError as error:
        failed.append(f"{work} exists but is not an af work area: {error}")
        return
    mine = f"chains/{dataset}"
    others = sorted(d for d in _work_datasets(work) if d != mine)
    if others:
        failed.append(f"the work area {work} holds {', '.join(others)}, not only {mine}")
    holder = worklock.read(work)
    if holder is not None:  # decided when the job takes the lock, where the queue can be read
        log.info("NOTE: %s has a lock of %s", work, holder.describe())


def _work_datasets(work: Path) -> list[str]:
    """The datasets a work area holds: each has its own ``state/`` (af.store.work)."""
    return [str(state.parent.relative_to(work)) for state in work.rglob("state") if state.is_dir()]


def _step_records(root: Path) -> set[str]:
    """The pipeline's step records in a chain's work directory (af.pipeline.record)."""
    state = root / "state"
    return {p.stem for p in state.glob("*.json")} if state.is_dir() else set()


def resume_summary(root: Path, before: set[str]) -> dict[str, Any]:
    """What the job reused and made, and which af releases made the chain's steps.

    ``before``: the step records there when the job started. A step not reused was remade (it
    had a record: an input, a parameter or an output changed) or is new.
    """
    doc = json.loads((root / "chain.json").read_text())
    steps = doc["steps"]
    ran = [s for s in steps if not s["reused"]]
    # carried from the published version (af.chain.carry): skipped by the pipeline, so "reused";
    # a step that version holds but this run made is remade, as one with a record here is
    carried = doc.get("continued_from") or {}
    adopted = int(carried.get("adopted") or 0)
    published = int(carried.get("published_steps") or 0)
    remade = sum(1 for s in ran if f"step-{s['index']:04d}" in before or s["index"] < published)
    releases: set[str] = set()
    for s in steps:
        record = json.loads((root / s["directory"] / STEP_RECORD).read_text())
        releases.add((record.get("platform") or {}).get("release") or "unrecorded")
    return {
        "steps": len(steps),
        "adopted": adopted,
        "reused": len(steps) - len(ran) - adopted,
        "remade": remade,
        "new": len(ran) - remade,
        "releases": sorted(releases),
    }


def _chain_inputs(
    spec: ChainJobSpec, tables: str | None, first_map: Path | None, failed: list[str]
) -> None:
    """The spec pins what the chain file reads: its tables dataset, and its seed chart."""
    pinned = None if spec.tables is None else spec.tables.dataset
    if pinned != tables:
        failed.append(f"the chain reads tables {tables}; the spec pins {pinned}")
    if first_map is not None and not any(
        pin.path.resolve() == first_map.resolve() for pin in spec.pins
    ):
        failed.append(f"seed chart not pinned: {first_map} (the chain's first_map)")


def tables_dir_digest(paths: list[Path]) -> str:
    """sha256 over ``<name>  <sha256>`` lines of the files, sorted: a changed, added or dropped
    table file changes it (00-v35, 6 Dec 2026)."""
    lines = sorted(f"{Path(p).name}  {sha256_path(Path(p))}" for p in paths)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def table_files(chain: Path) -> list[Path]:
    """The files a chain of table files selects (the loader writes nothing for these)."""
    from af.chain.config import load_chain_config

    return [t.path for t in load_chain_config(chain).tables]


def _table_files(spec: ChainJobSpec, from_directory: bool, failed: list[str]) -> None:
    if not from_directory:
        if spec.tables_dir_digest is not None:
            failed.append("tables_dir_digest is for a chain of table files; this one reads a store")
        return
    if spec.tables_dir_digest is None:
        failed.append("a chain of table files must pin tables_dir_digest")
        return
    actual = tables_dir_digest(table_files(spec.chain))
    if actual != spec.tables_dir_digest:
        failed.append(f"the table files' digest is {actual}, not {spec.tables_dir_digest}")


def _new_chain_states_scratch_refine(chain: Path, failed: list[str]) -> None:
    """A new chain must write ``scratch_refine`` in its ``[options]`` (Q458, Sarah, 6 Dec 2026:
    chains going forward refine one scratch start). The option's default stays 5, the value every
    published chain was made with, so that their configs still mean what they meant; a new
    chain that left it out would silently take that 5. A chain that continues an existing
    dataset (``previous``) keeps its own value and is not asked (00-v36, 6 Dec 2026)."""
    import tomllib

    with chain.open("rb") as f:
        options = tomllib.load(f).get("options") or {}
    if options.get("scratch_precision", "rough") == "rough" and "scratch_refine" not in options:
        failed.append(
            f"{chain}: a new chain must state scratch_refine in [options] (Q458: 1 for chains"
            " from now on; the default 5 only reproduces chains made before it)"
        )


def _current(store: Store, spec: ChainJobSpec, failed: list[str]) -> None:
    here = store.dataset_dir("chains", spec.dataset)
    current = (here / "CURRENT").read_text().strip() if (here / "CURRENT").is_file() else None
    if spec.target == NEW:
        if here.exists():
            failed.append(f"target is new, but {here} exists (CURRENT {current})")
    elif current != spec.previous:
        failed.append(f"chains/{spec.dataset} CURRENT is {current}, not {spec.previous}")


def _tables(store: Store, pin: TablesPin, failed: list[str]) -> None:
    try:
        current = store.current("tables", pin.dataset)
    except StoreError as error:
        failed.append(str(error))
        return
    if current.version != pin.version:
        failed.append(
            f"tables/{pin.dataset} CURRENT is {current.version}, spec pins {pin.version}: "
            "a pull has moved it; re-pin deliberately"
        )
        return
    try:
        store.verify(current)
    except StoreError as error:
        failed.append(str(error))


def run(spec: ChainJobSpec, spec_path: Path) -> str:
    """Steps 1-4. Returns the published version id."""
    check(spec)
    settings = _run_settings(spec)
    work = settings.paths.work
    if not work.exists() or not any(work.iterdir()):
        Work.create(work)
    try:
        holder = worklock.take(work)
    except worklock.LockError as error:
        raise JobError(str(error)) from error
    try:
        return _run_held(spec, spec_path, settings)
    finally:
        worklock.release(work, holder)


CHAIN_ARM = {"first": "first", "inc": "incremental", "scr": "scratch", "choose": "choose"}
"""af.ops.steps' job arms as ``python -m af.chain --arm`` names them; ``publish`` is :func:`run`."""


def step_state(spec: ChainJobSpec) -> tuple[int, frozenset[str]]:
    """How many steps the chain has, and which of its jobs the work area already holds
    (af.chain.arms.n_steps, made_jobs). Read on the site, where the store and the work area are:
    a seeded chain's step count needs its seed, and a resubmission plans only what is not made
    (Q532). Writes nothing there: the store's tables are made into charts in a temporary
    directory (the same bytes, so the arms' recorded table hashes still match), and a missing
    work area means nothing is made."""
    import tempfile

    from af.chain.arms import made_jobs, n_steps
    from af.chain.config import load_chain_config

    settings = _run_settings(spec)
    work = settings.paths.work
    root = work / "chains" / spec.dataset
    with tempfile.TemporaryDirectory() as tmp:
        cfg = load_chain_config(spec.chain, Path(tmp), settings.paths.store)
        if not ((work / WORK_FILE).is_file() and root.is_dir()):
            return n_steps(cfg), frozenset()
        return n_steps(cfg), frozenset(made_jobs(cfg, root))


def run_step(spec: ChainJobSpec, step: int, arm: str) -> None:
    """One job of a chain sent as per-step jobs (af.ops.steps): step ``step``'s ``arm``, through
    af.chain's own ``--step/--arm``, which refuses an arm whose previous step is not made and a
    second choice. The scheduler's dependencies order the jobs, so none of them waits.

    Takes no work-area lock: both arms of a step run at once by design, each writing only its own
    files, and the choice holds its own per-step lock. The whole-chain jobs (``first`` runs
    alone, ``publish`` is :func:`run`, which takes the lock) are the only ones that may share the
    area with nothing else."""
    from af.chain.__main__ import main as chain_main
    from af.chain.config import ChainConfigError
    from af.chain.engine import ChainError

    if arm not in CHAIN_ARM:
        raise JobError(f"arm {arm!r}: known {', '.join(CHAIN_ARM)} (publish is the whole job)")
    check(spec)
    work = _run_settings(spec).paths.work
    if arm == "first" and (not work.exists() or not any(work.iterdir())):
        Work.create(work)
    elif not (work / WORK_FILE).is_file():
        raise JobError(f"{work} is not a work area: step 0's first job has not run")
    argv = [str(spec.chain), str(spec.run_config), "--step", str(step), "--arm", CHAIN_ARM[arm]]
    try:
        status = chain_main(argv)
    except (ChainError, ChainConfigError) as error:  # a refusal: a STOP line, not a traceback
        raise JobError(f"step {step} {arm}: {error}") from error
    except SystemExit as error:  # af.chain's own refusal of a part that is not one
        raise JobError(f"step {step} {arm}: {error.code}") from error
    if status != 0:
        raise JobError(f"step {step} {arm} did not finish")
    log.info("STEP JOB DONE: %s step %d %s", spec.dataset, step, arm)


def _run_held(spec: ChainJobSpec, spec_path: Path, settings: RunSettings) -> str:
    """Steps 2-4, holding the work area."""
    from af.chain.__main__ import main as chain_main
    from af.chain.publish import publish_chain

    root = settings.paths.work / "chains" / spec.dataset
    before = _step_records(root)
    if before:
        log.info("RESUMING in %s: %d step record(s) from earlier jobs", root, len(before))
    if chain_main([str(spec.chain), str(spec.run_config)]) != 0:
        raise JobError("the chain did not finish")
    root = Work.open(settings.paths.work).dataset("chains", spec.dataset).root
    resume = resume_summary(root, before)
    log.info(
        "STEPS chains/%s: %d steps, adopted %d, reused %d, remade %d, new %d; af release(s): %s",
        spec.dataset,
        resume["steps"],
        resume["adopted"],
        resume["reused"],
        resume["remade"],
        resume["new"],
        ", ".join(resume["releases"]),
    )
    if len(resume["releases"]) > 1:
        log.warning(
            "WARNING: this chain's steps were made by %d af releases (a step's key holds its "
            "inputs, parameters, optimiser and numerics, not the af commit): declared in "
            "PROVENANCE launch.resume.releases",
            len(resume["releases"]),
        )
    report = gates.finished(root, sources=spec.sources, digest=spec.selection_digest)
    log.info("%s", report.text().rstrip())
    if not report.passed:
        raise JobError("not published:\n  " + "\n  ".join(report.failed))
    launch = launch_record(LAUNCHER, spec.run_config, spec=spec_path)
    launch["peak_memory"] = peak_memory()  # through the chain and its gate
    launch["resume"] = resume
    # the head the preflight found: a job that started from it publishes only onto it (Q713)
    ref = publish_chain(
        settings.paths.store, spec.dataset, root, launch=launch, parent=spec.previous
    )
    after = gates.published(
        Store.open(settings.paths.store), ref, sources=spec.sources, previous=spec.previous
    )
    log.info("%s", after.text().rstrip())
    if not after.passed:
        # the version is in the store and may be CURRENT: say so, and exit non-zero
        raise JobError(
            f"published chains/{spec.dataset}@{ref.version}, but its gate failed:\n  "
            + "\n  ".join(after.failed)
        )
    log.info("PUBLISHED chains/%s@%s", spec.dataset, ref.version)
    return ref.version


def values(chain: Path, run_config: Path) -> dict[str, object]:
    """What a spec for this chain pins, read as the job's checks will read it: to write a spec
    from, never to copy without reading."""
    from af.chain.config import ChainSettings, selected_table_ids

    settings = load_config(chain, ChainSettings)
    run = load_config(run_config, RunSettings)
    ids = selected_table_ids(chain, run.paths.store)
    found: dict[str, object] = {
        "sources": len(ids),
        "selection_digest": gates.selection_digest(ids),
    }
    if settings.tables.directory is not None:
        found["tables_dir_digest"] = tables_dir_digest(table_files(chain))
    if settings.tables.dataset is not None:
        ref = Store.open(run.paths.store).current("tables", settings.tables.dataset)
        found["tables"] = {"dataset": settings.tables.dataset, "version": ref.version}
    if settings.first_map is not None:
        found["seed"] = {"path": str(settings.first_map), "sha256": sha256_path(settings.first_map)}
    return found


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(description="print what a chain job spec pins")
    parser.add_argument("chain", type=Path)
    parser.add_argument("run_config", type=Path)
    args = parser.parse_args(argv)
    sys.stdout.write(json.dumps(values(args.chain, args.run_config), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
