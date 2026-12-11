"""The chain engine: merge tables one at a time and keep a map at every step.

Step 0 maps the first table (or takes a seed chart). Step n merges table n into step
n-1's chosen map, then makes an **incremental** map (step n-1's layout, new points
random) and a **scratch** map (random starts), and carries forward the one with the
lower stress (today's rule, ae `chains.py:choose_between_incremental_scratch`).

Each step is an `af.pipeline` step whose inputs are the table and the previous step's
`chosen.ace`. So the pipeline's content hashes decide what to remake:

* a changed table k re-runs step k; if its chosen map changes, step k+1's input changed
  and it re-runs too, and so on. Steps before k are skipped;
* a step whose output was edited or lost is remade; if the remade map is identical
  (maps are seeded from the inputs' hashes), the steps after it are still skipped;
* a step is never half-old: its directory is emptied before it runs, and its record is
  written only after every output checks out (today's chains kept merges from an earlier
  run beside maps from a later one).
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import logging
import platform
import shutil
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from af.chain import adjust, bridge, carry, select, sequence_select
from af.chain.backend import DEFAULT_MOVE_LOWER_RULE, Optimiser, default_optimiser, map_order
from af.chain.config import (
    ChainConfig,
    ChainConfigError,
    MapOptions,
    TableRef,
    config_to_json,
    option_parameters,
)
from af.chain.diagnostics import group_moves, run_threads, step_diagnostics, two_position_points
from af.chain.seed import (
    DRAWN,
    SeedError,
    bake_transformation,
    check_layers,
    lowest_stress_index,
    projection_stresses,
    seed_projection,
    seed_stress_check,
)
from af.chain.starts import (
    finished,
    problem_digest,
    read_result,
    result_numerics,
    write_problem,
)
from af.chart.ace import read_chart, read_json, write_chart
from af.chart.merge import (
    ColumnBasisConvention,
    MergeOptions,
    MergeReport,
    MergeType,
    merge,
    merge_many,
)
from af.chart.model import Chart, Projection
from af.chart.procrustes import procrustes
from af.chart.sera import non_ferret
from af.chart.titre import MergeSettings
from af.pipeline import Pipeline, Step, StepContext
from af.run.job import Job, Resources, Runner
from af.run.local import LocalRunner
from af.run.runtime import release_info
from af.util.artefacts import Artefact, sha256_path
from af.util.atomic import write_json_atomic

log = logging.getLogger(__name__)

STEP_RECORD = "step.json"
CHOSEN = "chosen.ace"
CHAIN_RECORD = "chain.json"
BRIDGE_RECORD = "bridge.json"  # step 0 of a bridged seed: every pairing decision (af.chain.bridge)


class ChainError(RuntimeError):
    pass


@dataclass
class StepResult:
    index: int
    directory: Path
    reused: bool
    record: dict[str, Any]


@dataclass(frozen=True)
class SplitStarts:
    """Run a map's starts as `chunks` jobs through the step's runner (af.run: local or SLURM).

    Not part of any step's key: per-start seeding makes the maps the same however the
    starts are split. `work_dir` holds the jobs' problem and result files (outside the
    store), `threads` is each job's thread count.
    """

    chunks: int
    work_dir: Path
    threads: int = 1


class Mapper:
    """Makes a map's starts, in one process or split into jobs."""

    def __init__(
        self, optimiser: Optimiser, split: SplitStarts | None, site: str | None = None
    ) -> None:
        self.optimiser = optimiser
        self.split = split
        self.site = site  # the run config's label for where this runs (platform_info)

    def make(
        self,
        runner: Runner,
        label: str,
        arrays: dict,
        n_starts: int,
        dim: int,
        seed: int,
        start_layout: np.ndarray | None,
        move_groups: bool = False,
        resolve_best: int = 1,
        move_lower: bool = False,
        move_lower_rule: str = DEFAULT_MOVE_LOWER_RULE,
    ) -> list[dict]:
        if self.split is None or self.split.chunks <= 1:
            return self.optimiser.optimise(
                arrays,
                n_starts,
                dim,
                seed,
                start_layout,
                move_groups=move_groups,
                resolve_best=resolve_best,
                move_lower=move_lower,
                move_lower_rule=move_lower_rule,
            )
        work = self.split.work_dir / label
        problem = work / "problem.npz"
        key = work / "problem.sha256"
        digest = problem_digest(
            arrays,
            seed=seed,
            dimensions=dim,
            optimiser=self.optimiser.key,
            numerics=self.optimiser.numerics,
            start_layout=start_layout,
        )
        # Finished chunks of the SAME problem are kept, so a run killed after its array (e.g. in
        # the driver's refine) does not pay for the array again (2 Oct 2026: ~830 core-h at stake
        # on one map). Any other problem, or a missing key, starts the work directory afresh;
        # so do chunks made under another arithmetic (Optimiser.numerics is in the digest).
        same = key.is_file() and key.read_text().strip() == digest and problem.is_file()
        if not same:
            if work.exists():
                shutil.rmtree(work)
            work.mkdir(parents=True)
            write_problem(
                problem,
                arrays,
                seed=seed,
                dimensions=dim,
                optimiser=self.optimiser.key,
                numerics=self.optimiser.numerics,
                start_layout=start_layout,
            )
            key.write_text(digest + "\n")
        jobs, chunk_files, reused = [], [], 0
        for k, (first, count) in enumerate(_chunks(n_starts, self.split.chunks)):
            out = work / f"starts-{first:06d}-{count:06d}.npz"
            chunk_files.append(out)
            if same and finished(out, first, count):
                reused += 1
                continue
            out.unlink(missing_ok=True)
            jobs.append(
                Job(
                    name=f"{label.replace('/', '-')}-{k:03d}",
                    command=[
                        sys.executable,
                        "-m",
                        "af.chain.starts",
                        problem,
                        str(first),
                        str(count),
                        out,
                        str(self.split.threads),
                    ],
                    cwd=work,
                    log=work / f"starts-{k:03d}.log",
                    outputs=[Artefact(out)],
                    resources=Resources(threads=self.split.threads),
                )
            )
        log.info(
            "%s: %d starts in %d jobs x %d thread(s) each; %d finished chunk(s) reused",
            label,
            n_starts,
            len(jobs),
            self.split.threads,
            reused,
        )
        if jobs:
            runner.run_many(jobs)
        # a task runs its own interpreter: one from a build with another arithmetic (or from
        # before chunks said which) must not be combined with the rest
        made = {path.name: result_numerics(path) for path in chunk_files}
        wrong = {name: n for name, n in made.items() if n != self.optimiser.numerics}
        if wrong:
            raise ChainError(
                f"{label}: {len(wrong)} of {len(made)} chunk(s) were made under numerics"
                f" {sorted(set(wrong.values()), key=str)}, not this build's"
                f" {self.optimiser.numerics!r} (first: {sorted(wrong)[0]} in {work})"
            )
        chunks = [m for path in chunk_files for m in read_result(path)]
        return self.optimiser.combine(
            arrays,
            chunks,
            incremental=start_layout is not None,
            move_groups=move_groups,
            resolve_best=resolve_best,
            move_lower=move_lower,
            move_lower_rule=move_lower_rule,
        )


def _chunks(n: int, k: int) -> list[tuple[int, int]]:
    """Split starts 0..n-1 into k contiguous (first, count) runs, sizes differing by at most one."""
    k = min(k, n)
    base, extra = divmod(n, k)
    out, first = [], 0
    for i in range(k):
        count = base + (1 if i < extra else 0)
        out.append((first, count))
        first += count
    return out


def step_dir(root: Path, index: int) -> Path:
    return root / "steps" / f"{index:04d}"


def _ace(path: Path) -> object:
    return read_json(path)


def _json(path: Path) -> object:
    return json.loads(path.read_text())


# ----------------------------------------------------------------------


def chain_steps(cfg: ChainConfig, root: Path, mapper: Mapper) -> list[Step]:
    """One pipeline step per chain step, each depending on the previous step's chosen map."""
    first_source = cfg.first_map if cfg.first_map else cfg.tables[0].path
    split = seed_split(cfg) if cfg.seeded else None
    # only a bridged seed converts its identities at step 0; the split decides the tables either way
    bridge_split = split if cfg.bridged else None
    af_only: set[str] = set()
    merged_tables = stepped_tables(cfg, split)
    if split is not None:
        assert cfg.seed_chart is not None
        if cfg.seed_chart.af_only_tables == "append":
            af_only = {t.table_id for t in split.af_only}
    common = {
        "chain": cfg.name,
        "options": option_parameters(cfg.options),
        "optimiser": mapper.optimiser.name,
        "seed": cfg.seed,
    }
    # the arithmetic the maps come from: a step made under another is made again. Only an
    # optimiser that names one gets the key, so the others keep their steps.
    if mapper.optimiser.numerics is not None:
        common["numerics"] = mapper.optimiser.numerics
    if cfg.options.move_lower:  # which rule: a map made under a later one is made again
        rule = mapper.optimiser.move_lower_rule(cfg.options.move_lower_rule)
        if rule is None:
            raise ChainError(f"{cfg.name}: move_lower needs an optimiser with the rule (the core)")
        common["move_lower_rule"] = rule
    if cfg.remove:  # only a chain that selects points gets the key: others keep their steps
        common["select_remove"] = [r.to_json() for r in cfg.remove]
    if cfg.drop_cells:  # likewise
        common["select_drop_cell"] = [r.to_json() for r in cfg.drop_cells]
    # Removals by sequence and the ferret-only policy key each step by what they decide for
    # THAT step's own table (_table_policy_parameters), never by the whole chain: a table
    # appended later must not remake the steps before it (the previous step's map, an input,
    # already carries everything earlier). merge_all maps every table at once, so its one step
    # keeps the whole chain's decisions.
    if cfg.column_basis_adjustments:  # they change the map; a map without them keeps its steps
        common["column_basis_adjustments"] = [a.to_json() for a in cfg.column_basis_adjustments]
    if cfg.seed_chart is not None:  # likewise: how the seed is converted and what follows it
        common["seed_chart"] = cfg.seed_chart.key_json()  # by content, not path (Q694)
    if cfg.options.merge_all:
        whole = dict(common)
        if cfg.sequence_removals is not None:
            whole["select_by_sequence"] = cfg.sequence_removals.to_parameters()
        if _removes_sera(cfg):
            whole["non_ferret_sera"] = cfg.sera_policy.key_json()
        return [_merge_all_step_def(cfg, root, mapper, whole)]
    steps = []
    d0 = step_dir(root, 0)
    first_outputs = [d0 / CHOSEN, d0 / STEP_RECORD] + (
        [] if cfg.first_map else [d0 / "scratch.ace"]
    )
    first_inputs = {"source": Path(first_source)}
    if bridge_split is not None:  # the converted seed follows the shared tables' content too
        first_outputs.append(d0 / BRIDGE_RECORD)
        first_inputs |= {f"bridge {t.table_id}": t.path for t, _ in bridge_split.in_seed}
    steps.append(
        Step(
            name="step-0000",
            action=_action(
                functools.partial(_first_step, cfg, mapper=mapper, split=bridge_split), d0
            ),
            inputs=first_inputs,
            outputs=[
                Artefact(p, parse=_ace if p.suffix == ".ace" else _json) for p in first_outputs
            ],
            parameters={
                **common,
                # a seeded step 0 applies neither policy; an unseeded one maps its own table
                **({} if cfg.first_map else _table_policy_parameters(cfg, cfg.tables[0])),
                "index": 0,
                "source": Path(first_source).name,
            },
        )
    )
    for index, table in enumerate(merged_tables, start=1):
        d = step_dir(root, index)
        previous = step_dir(root, index - 1) / CHOSEN
        outputs = [d / n for n in ("merge.ace", "incremental.ace", "scratch.ace", CHOSEN)]
        steps.append(
            Step(
                name=f"step-{index:04d}",
                action=_action(
                    functools.partial(
                        _merge_step,
                        cfg,
                        index=index,
                        previous_path=previous,
                        table_ref=table,
                        mapper=mapper,
                        af_only=table.table_id in af_only,
                    ),
                    d,
                ),
                inputs={"previous": previous, "table": table.path},
                outputs=[Artefact(p, parse=_ace) for p in outputs]
                + [Artefact(d / STEP_RECORD, parse=_json)],
                parameters={
                    **common,
                    **_table_policy_parameters(cfg, table),
                    "index": index,
                    "table_id": table.table_id,
                },
            )
        )
    return steps


def _sera_summary(cfg: ChainConfig, results: list[StepResult], root: Path) -> dict:
    """Ferret-only for the whole map: what the policy removed (and by which test) across the
    tables, and on the final map how many sera are ferret only by default (species unrecorded)."""
    removed: Counter = Counter()
    for r in results:
        per_table = r.record.get("non_ferret_sera", {})
        reports = per_table.values() if "non_ferret" not in per_table else [per_table]
        for rep in reports:
            if rep.get("removed"):
                removed.update(x["caught_by"] for x in rep["non_ferret"])
    out: dict[str, Any] = {**cfg.sera_policy.to_json(), "removed_rows_by_test": dict(removed)}
    if results:
        final = read_chart(results[-1].directory / CHOSEN)
        rep = non_ferret(final, list(cfg.sera_policy.markers))
        out.update(
            final_sera=final.n_sera,
            ferret_recorded=rep.ferret_recorded,
            ferret_by_default=rep.ferret_by_default,
            non_ferret_on_final_map=len(rep.non_ferret),
            verification=rep.verification(),
        )
    return out


def _table_policy_parameters(cfg: ChainConfig, table: TableRef) -> dict[str, Any]:
    """The table-level policies as they apply to ONE table, for that table's step key.

    Only what changes this table gets a key, as before for the whole chain: a step whose table
    has no non-ferret serum (or that no rule touches) keeps the key it had without the policy.
    """
    if cfg.sequence_removals is None and cfg.sera_policy.mode != "exclude":
        return {}
    chart = read_chart(table.path)
    out: dict[str, Any] = {}
    if cfg.sequence_removals is not None:
        out["select_by_sequence"] = cfg.sequence_removals.to_parameters(chart)
    if (
        cfg.sera_policy.mode == "exclude"
        and non_ferret(chart, list(cfg.sera_policy.markers)).non_ferret
    ):
        out["non_ferret_sera"] = cfg.sera_policy.key_json()  # by content, not path (Q694)
    return out


def _removes_sera(cfg: ChainConfig) -> bool:
    """Whether the ferret-only policy takes any serum out of this chain's tables."""
    if cfg.sera_policy.mode != "exclude":
        return False
    markers = list(cfg.sera_policy.markers)
    return any(non_ferret(read_chart(t.path), markers).non_ferret for t in cfg.tables)


def _merge_all_step_def(cfg: ChainConfig, root: Path, mapper: Mapper, common: dict) -> Step:
    """The single step of a merge_all chain: every table is an input, so any change remakes it."""
    d0 = step_dir(root, 0)
    outputs = [d0 / n for n in ("merge.ace", "scratch.ace", CHOSEN)]
    return Step(
        name="step-0000",
        action=_action(functools.partial(_merge_all_step, cfg, mapper=mapper), d0),
        inputs={f"table-{i:04d}": t.path for i, t in enumerate(cfg.tables)},
        outputs=[Artefact(p, parse=_ace) for p in outputs]
        + [Artefact(d0 / STEP_RECORD, parse=_json)],
        parameters={**common, "index": 0, "tables": [t.table_id for t in cfg.tables]},
    )


def _action(work: Callable[[Path, Runner], None], directory: Path) -> Callable[[StepContext], None]:
    def run(context: StepContext) -> None:
        if directory.exists():
            shutil.rmtree(directory)  # never leave an earlier run's files beside this one's
        directory.mkdir(parents=True)
        work(directory, context.runner)

    return run


def run_chain(
    cfg: ChainConfig,
    store_root: Path,
    optimiser: Optimiser | None = None,
    runner: Runner | None = None,
    until_step: int | None = None,
    split: SplitStarts | None = None,
    root: Path | None = None,
    site: str | None = None,
    continues: carry.Continuation | None = None,
    mapper: Mapper | None = None,
) -> list[StepResult]:
    """Run or resume a chain into `store_root/<name>/`; returns every step, skipped or remade.

    `runner` runs the start chunks when `split` is given (af.run LocalRunner or SlurmRunner).
    `continues`: the published version this run continues (af.chain.carry.continuation). Its
    tables are compared first, and the chain stops before anything runs if it would remake a
    published step that no `[[tables.rerun_from]]` allows; then, in an empty work area, its
    steps whose keys are today's are carried in instead of remade.

    `mapper`: what makes the maps, when not the optimiser itself (default: `Mapper(optimiser,
    split, site)`). af.chain.arms passes one that hands back arms made in their own jobs.
    """
    optimiser = optimiser or default_optimiser()
    if mapper is not None and (mapper.optimiser is not optimiser or split is not None):
        raise ChainError(f"{cfg.name}: a mapper is given with its own optimiser and no split")
    if cfg.seeded:
        check_seed_coverage(cfg)
    # The rules act on every table whose titres reach the map. Without a seed that is all of
    # them (the first table is step 0's own map); with one it is the tables after the seed, whose
    # points the chain merges, and never the seed's own tables, already in the shipped map.
    merged = stepped_tables(cfg) if cfg.seeded else list(cfg.tables)
    select.check_rules_match(
        cfg.remove,
        [t.path for t in merged],
        seed_tables=[t.path for t in cfg.tables if t not in merged] if cfg.seeded else None,
    )
    select.check_cells_match(cfg.drop_cells, {t.table_id: t.path for t in merged})
    # `root` is the chain's own directory (af.store.Work: <work>/chains/<dataset>); without
    # it, <store_root>/<name>. Pipeline state goes in <root>/state (DatasetWork.state).
    root = Path(root) if root is not None else Path(store_root) / cfg.name
    steps = chain_steps(cfg, root, mapper or Mapper(optimiser, split, site))
    if cfg.append_published is not None:  # a monthly chain: its published steps' keys stand
        from af.chain.append import check_settings
        from af.pipeline.record import canonical

        # A seeded chain's step 0 is the seed and holds no table, so its tables are the stepped
        # ones and they start at step 1. Without a seed, step 0's map IS the first table's.
        first_step = 1 if cfg.seeded else 0
        ids = [t.table_id for t in (merged if cfg.seeded else cfg.tables)]
        check_settings(
            cfg.name, cfg.append_published, ids,
            [canonical(s.parameters) for s in steps[first_step:]], cfg.rerun_settings, first_step,
        )  # fmt: skip
    carried = None if continues is None else _carry(cfg, steps, root, continues)
    # Inputs are named and outputs recorded relative to the chain root, so a store or a tables
    # checkout moved to another root (a sync to o or the HPC) re-runs nothing.
    pipeline = Pipeline(steps, state_dir=root / "state", runner=runner or LocalRunner(), root=root)
    targets = None if until_step is None else [steps[until_step].name]
    outcomes = pipeline.run(targets)
    results = [
        StepResult(
            i,
            step_dir(root, i),
            o.status == "skipped",
            json.loads((step_dir(root, i) / STEP_RECORD).read_text()),
        )
        for i, o in enumerate(outcomes)
    ]
    _write_chain_record(root, cfg, results, optimiser, n_steps=len(steps), carried=carried)
    return results


def today_table_steps(cfg: ChainConfig) -> list[tuple[str, str]]:
    """(table id, chart sha256) of each step that holds a table, in step order: what a step's
    `table` input hashes to (af.chain.carry.plan compares them with the published steps)."""
    tables = stepped_tables(cfg) if cfg.seeded else list(cfg.tables)
    return [(t.table_id, sha256_path(t.path)) for t in tables]


def plan_continuation(cfg: ChainConfig, continues: carry.Continuation) -> carry.Plan:
    """The tables-only plan, before anything runs (raises carry.EarlierStartError). Also used by
    a chain job's checks, so the preflight stops where the job would."""
    plan = carry.plan(
        continues.published,
        today_table_steps(cfg),
        cfg.rerun_from,
        continues.changes_of,
        sha256_path(cfg.first_map) if cfg.first_map is not None else None,
    )
    if cfg.append_published is None:  # append-to-published checks its own (af.chain.append)
        unused = carry.unused_acks(cfg.rerun_from, plan)
        if unused:
            raise ChainError(
                f"{cfg.name}: tables.rerun_from names {', '.join(unused)}, but no published step"
                " of it is pending a re-run: an acknowledgement that matches nothing is an error"
            )
    return plan


def _carry(
    cfg: ChainConfig, steps: list[Step], root: Path, continues: carry.Continuation
) -> dict[str, Any]:
    """Plan, then carry the published steps into an empty work area. Returns the record."""
    plan = plan_continuation(cfg, continues)
    published = continues.published
    record: dict[str, Any] = {"plan": plan.to_json(), "published_steps": len(published.steps)}
    if plan.seed_changed:
        log.warning(
            "%s: the seed is not the one chains/%s@%s was built from: a new chain, nothing carried",
            cfg.name, published.dataset, published.version,
        )  # fmt: skip
        return record | {"adopted": 0, "stopped": "seed changed"}
    first = 1 if published.seeded else 0
    limit = first + plan.kept_tables if plan.acknowledged is not None else len(published.steps)
    state = root / "state"
    held = sorted(p.stem for p in state.glob("*.json")) if state.is_dir() else []
    if held:
        log.info(
            "%s: the work area holds %d step record(s): resuming from them, nothing carried",
            cfg.name, len(held),
        )  # fmt: skip
        return record | {"adopted": 0, "stopped": "work area already holds step records"}
    adoption = carry.adopt(steps, root, state, published, limit)
    log.info(
        "%s: CARRIED %d of %d published step(s) from chains/%s@%s (%s); %d to make",
        cfg.name, adoption.adopted, len(published.steps), published.dataset, published.version,
        adoption.stopped, len(steps) - adoption.adopted,
    )  # fmt: skip
    return record | {"adopted": adoption.adopted, "stopped": adoption.stopped}


def _step_seed(cfg: ChainConfig, index: int, inputs: list[Path]) -> int:
    """Seeds follow the inputs' content, so the same inputs always give the same maps."""
    h = hashlib.sha256(f"{cfg.seed}:{index}".encode())
    for p in inputs:
        h.update(sha256_path(Path(p)).encode())
    return int(h.hexdigest()[:16], 16)


# ----------------------------------------------------------------------
# a table as it enters the chain, and a map's arrays


@dataclass(frozen=True)
class PreparedTable:
    """A table after the chain's per-table rules, with what each rule did (for the records)."""

    chart: Chart
    sera: dict
    removed: list[dict]
    by_sequence: Any
    dropped: list[dict]


def prepare_table(cfg: ChainConfig, table_ref: TableRef) -> PreparedTable:
    """A table as it enters the chain: the serum policy, `select.remove`, removals by sequence,
    then dropped cells, in that order. The one copy of this order: every step uses it, and so
    does af.chain.individual, whose maps must be of the table the chain merged."""
    table, sera = select.apply_sera_policy(cfg.sera_policy, read_chart(table_ref.path))
    table, removed = select.apply(cfg.remove, table)
    table, by_sequence = sequence_select.apply(cfg.sequence_removals, table)
    table, dropped = select.drop_cells(cfg.drop_cells, table_ref.table_id, table)
    return PreparedTable(table, sera, removed, by_sequence, dropped)


def scratch_arrays(chart: Chart, o: MapOptions) -> dict:
    """The optimiser's arrays for `chart`, with how a map from scratch is relaxed. The settings
    ride in the arrays so that split chunks carry them in their problem file."""
    arrays = chart.optimiser_arrays(
        o.minimum_column_basis, disconnect_threshold=o.disconnect_threshold
    )
    arrays["scratch_precision"] = o.scratch_precision
    arrays["scratch_refine"] = o.scratch_refine
    return arrays


# ----------------------------------------------------------------------
# steps


def _merge_options(cfg: ChainConfig, index: int | None = None) -> MergeOptions:
    o = cfg.options
    # Step 1 starts from the seed's own layout, so it names the seed's projection: a seed made
    # elsewhere keeps the alternatives it was offered and the drawn one is not always the lowest
    # stress (af.chain.seed). Every later step's previous chart is the chain's own, whose best is
    # the map it chose, so they take the default.
    seed_projection = (
        cfg.seed_chart.projection if index == 1 and cfg.seed_chart is not None else None
    )
    return MergeOptions(
        merge_type=MergeType.INCREMENTAL,
        combine_copied_references=o.combine_copied_references,
        titres=MergeSettings(sd_limit=o.sd_limit),
        column_bases=ColumnBasisConvention(o.column_bases),
        chart1_projection=seed_projection,
    )


def distinct_basins(maps: list[dict], keep: int, min_rmsd: float = 0.5) -> list[dict]:
    """Up to `keep` maps, best first, each more than `min_rmsd` (Procrustes) from those kept.

    Ten copies of one basin tell a reviewer nothing; the alternatives are what matter.
    """
    kept: list[dict] = []
    for m in sorted(maps, key=map_order):
        if len(kept) >= keep:
            break
        if all(procrustes(k["layout"], m["layout"]).rmsd > min_rmsd for k in kept):
            kept.append(m)
    return kept


def _projections(results: list[dict], arrays: dict, mcb: str) -> list[Projection]:
    disconnected = tuple(int(i) for i in np.nonzero(arrays["disconnected"])[0])
    return [
        Projection(
            layout=r["layout"],
            stress=r["stress"],
            minimum_column_basis=mcb,
            forced_column_bases=np.asarray(arrays["column_bases"], dtype=float),
            disconnected=disconnected,
            comment=f"start {r['start_seed']}, {r['n_iterations']} iterations",
        )
        for r in results
    ]


def _map_chart(chart: Chart, projections: list[Projection]) -> Chart:
    return Chart(
        chart.info,
        chart.antigens,
        chart.sera,
        chart.titres,
        chart.forced_column_bases,
        projections,
        dict(chart.extra),
    )


def _loop(maps: list[dict]) -> dict:
    best = min(maps, key=map_order)
    loop = {"rounds": best.get("resolved_rounds", 0), "moves": best.get("resolved_moves", 0)}
    # the kept map's stress before the loop: the only figure comparable with the other starts',
    # which the loop never ran on. Absent from records made before it was kept: not recorded.
    if "stress_before_resolve" in best:
        loop["stress_before"] = best["stress_before_resolve"]
    if "refined_rank" in best:  # resolve_best > 1: which refined layout the kept map came from
        loop["refined_rank"] = best["refined_rank"]
        loop["resolved"] = [
            {"refined_rank": r["refined_rank"], "stress": r["stress"],
             "stress_before": r["stress_before_resolve"],
             "rounds": r.get("resolved_rounds", 0), "moves": r.get("resolved_moves", 0)}
            for r in sorted(
                (r for r in maps if "refined_rank" in r), key=lambda r: r["refined_rank"]
            )
        ]  # fmt: skip
    if "resolved_groups" in best:
        loop["groups"] = best["resolved_groups"]
    if "resolved_lower" in best:  # MapOptions.move_lower: the rule's rounds on the kept map
        loop["move_lower"] = best["resolved_lower"]
    return loop


def _search(optimiser: Optimiser, maps: dict[str, list[dict]]) -> dict[str, Any]:
    """How a step's start stresses are to be read, per kind of map ("scratch", "incremental"):
    `fine_starts` is how many of the list (its lowest) are at fine precision, the rest being rough
    stresses, and `refine_best` how many rough starts were refined fine, when any map of the step
    was made that way: one number when every such map used the same count (the incremental arm's
    INCREMENTAL_REFINED, and the scratch arm's MapOptions.scratch_refine at its old value 5), else
    per kind of map. Empty for an optimiser that records neither (the stand-in), and
    absent from steps made before these were kept: not recorded, never zero."""
    kept = {name: min(each, key=map_order) for name, each in maps.items()}
    fine = {name: best["fine_starts"] for name, best in kept.items() if "fine_starts" in best}
    out: dict[str, Any] = {"fine_starts": fine} if fine else {}
    counts = {name: best["refine_best"] for name, best in kept.items() if "refine_best" in best}
    if counts:
        values = set(counts.values())
        out["refine_best"] = counts if len(values) > 1 else values.pop()
    return out


def _threads(maps: list[dict]) -> dict | None:
    """What the best map's relax and trapped pass ran on (`CoreOptimiser`; None for the stub)."""
    return min(maps, key=map_order).get("run_threads")


def _write_step_record(directory: Path, record: dict, mapper: Mapper) -> None:
    record = {**record, "platform": platform_info(mapper.site, mapper.optimiser.numerics)}
    (directory / STEP_RECORD).write_text(json.dumps(record, indent=1, default=_json_default))


def platform_info(site: str | None = None, numerics: str | None = None) -> dict[str, str | None]:
    """What made this step: near-tied incremental/scratch choices can differ between compilers
    (diagnostics.Thresholds.near_tie), so each step says which build it came from. Outside a
    release the compiler is unknown (None), and says so rather than guessing.

    `site` is the run config's own label for where the step ran (RunSettings.site). A map is
    repeatable on one machine but not across machines: the same seed and starting layouts
    minimise to different local minima under another compiler and CPU (measured 13 Oct 2026 on
    one map built at two sites). The label is recorded only when the run config gives one, so
    records made without it are unchanged; it is never read from the host.

    `numerics` is the optimiser's name for its arithmetic (Optimiser.numerics): builds with the
    same name give the same bits from the same problem on any machine, so with it a reader can
    tell which maps are repeatable elsewhere. Recorded only when the optimiser names one."""
    release = release_info() or {}
    info: dict[str, str | None] = {
        "release": release.get("commit"),
        "cxx_version": release.get("cxx_version"),
        "machine": platform.machine(),
        "system": platform.system(),
    }
    if site is not None:
        info["site"] = site
    if numerics is not None:
        info["numerics"] = numerics
    return info


def _json_default(o: object) -> object:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def seed_split(cfg: ChainConfig) -> bridge.SeedSplit:
    """A seed's tables: which it holds, which the store adds within it, which follow."""
    assert cfg.first_map is not None
    seed = read_chart(cfg.first_map)
    return bridge.seed_split(seed_dates(cfg, seed).dates, cfg.tables)


def seed_dates(cfg: ChainConfig, seed: Chart) -> bridge.SeedDates:
    """The seed's per-layer dates, where they came from, and how many points differ in their other
    fields there (`[seed_chart] source_dates_from`; af.chain.bridge.seed_layer_dates)."""
    assert cfg.first_map is not None
    dates_from = cfg.seed_chart.source_dates_from if cfg.seed_chart is not None else None
    return bridge.seed_layer_dates(seed, cfg.first_map, dates_from)


def check_seed_coverage(cfg: ChainConfig) -> None:
    """Refuse a seeded chain with a seed layer no table covers, unless the chain file declares
    it (`[seed_chart] uncovered_layer_dates`, one entry per layer; af.chain.bridge.seed_coverage).

    Such a layer's titres are in the seed and in no table, so nothing checks them and no step can
    name the table they came from. Three published chains stepped on in that state, a table short,
    and said nothing: the store had the tables under a name the directory route did not read. The
    declaration must match exactly, so a declared date that a table now covers is refused as
    stale (design rule 1). Chains only: a round merge's previous map is expected to hold tables
    the round does not list, and it does not come through here."""
    assert cfg.first_map is not None and cfg.seed_chart is not None
    dates = seed_dates(cfg, read_chart(cfg.first_map)).dates
    found = Counter(bridge.seed_coverage(dates, cfg.tables))
    declared = Counter(cfg.seed_chart.uncovered_layer_dates)
    if found == declared:
        return
    problems = []
    if undeclared := sorted((found - declared).elements()):
        problems.append(
            f"{len(undeclared)} seed layer(s) no table covers:"
            f" {', '.join(d.isoformat() for d in undeclared)}"
        )
    if stale := sorted((declared - found).elements()):
        problems.append(
            f"{len(stale)} declared uncovered layer(s) a table does cover:"
            f" {', '.join(d.isoformat() for d in stale)}"
        )
    raise ChainConfigError(
        f"{cfg.name}: {'; '.join(problems)} (seed {cfg.first_map}). Nothing was run. Find the"
        " missing table (a name the directory does not read?) or, once a layer is understood,"
        " list it in [seed_chart] uncovered_layer_dates, one entry per layer."
    )


def stepped_tables(cfg: ChainConfig, split: bridge.SeedSplit | None = None) -> list[TableRef]:
    """The tables that become steps 1..n, in step order.

    With a seed, the tables the seed already holds are its bridge and are never merged again, so
    the steps are the tables dated after the seed's last source, plus — only if `[seed_chart]`
    af_only_tables = "append" — those the store has within the seed's dates that the seed lacks
    (Q268: "leave-out" by Sarah's ruling, so they stay out of the chain and are declared).
    Without a seed the chain's own first table is step 0's map and the rest are steps.

    `cfg.stepped` overrides the order when the loader has decided it: an append-to-published
    chain steps in the published chain's order, which the dates do not give.
    """
    if cfg.stepped is not None:
        by_id = {t.table_id: t for t in cfg.tables}
        return [by_id[tid] for tid in cfg.stepped]
    if split is None:
        split = seed_split(cfg) if cfg.seeded else None
    if split is None:
        return list(cfg.tables) if cfg.first_map else list(cfg.tables[1:])
    assert cfg.seed_chart is not None
    tables = list(split.post_seed)
    if cfg.seed_chart.af_only_tables == "append":
        # at the END, after the tables that follow the seed, not in date order among them: they
        # are back-dated arrivals, and Q164 ("cut-off only") puts an arrival at the chain's end
        tables += split.af_only
    return tables


def _first_step(
    cfg: ChainConfig,
    directory: Path,
    runner: Runner,
    *,
    mapper: Mapper,
    split: bridge.SeedSplit | None = None,
    undated: str | None = None,
) -> None:
    """Step 0: the seed map (bridged when `split` is given), or the first table mapped.

    `undated` (a round merge only, Q645; af.chain.roundmerge): why an UNBRIDGED seed's layers
    cannot be dated one by one, e.g. an older pipeline's incremental map whose first source holds
    many layers. Such a seed is taken by its source list: nothing pairs a table with a layer
    without a bridge, so no per-layer date is needed, and the record says so."""
    optimiser = mapper.optimiser
    o = cfg.options
    if cfg.first_map and split is not None:
        if undated is not None:
            raise ChainError(f"{cfg.first_map}: a bridged seed needs one date per layer")
        _bridged_first_step(cfg, directory, split, mapper)
        return
    if cfg.first_map:
        chart = read_chart(cfg.first_map)
        if not chart.projections:
            raise ChainError(f"{cfg.first_map}: seed chart has no projections")
        if undated is None:
            sd = seed_dates(cfg, chart)
            source_tables, dates_record = len(sd.dates), _dates_record(sd, cfg)
        else:
            source_tables = len(chart.info.get("S") or [chart.info])
            dates_record = {
                "file": Path(cfg.first_map).name,
                "the_seed_itself": True,
                "undated_layers": undated,
            }
        chart, seed_record = _seed_layout(cfg, chart, source_tables)
        write_chart(chart, directory / CHOSEN)
        record = {
            "index": 0,
            "table_id": Path(cfg.first_map).name,
            "source": str(cfg.first_map),
            # the seed by content, not by path: a later month checks that it is appending to a
            # chain built on this same map, wherever the file now sits (af.chain.append)
            "source_sha256": sha256_path(Path(cfg.first_map)),
            "chosen": "seed",
            "source_dates_from": dates_record,
            **seed_record,
        }
        record["diagnostics"] = step_diagnostics(chart, None, None, None, None, None, cfg)
        _write_step_record(directory, record, mapper)
        return
    t = cfg.tables[0]
    prepared = prepare_table(cfg, t)
    table, sera, removed = prepared.chart, prepared.sera, prepared.removed
    by_sequence, dropped = prepared.by_sequence, prepared.dropped
    arrays = scratch_arrays(table, o)
    seed = _step_seed(cfg, 0, [t.path])
    all_maps = mapper.make(
        runner,
        f"{cfg.name}/0000/scratch",
        arrays,
        o.scratch_starts,
        o.dimensions,
        seed,
        None,
        move_groups=o.move_groups,
        resolve_best=o.resolve_best,
        move_lower=o.move_lower,
        move_lower_rule=o.move_lower_rule,
    )
    chart = _map_chart(
        table,
        _projections(
            distinct_basins(all_maps, o.projections_to_keep), arrays, o.minimum_column_basis
        ),
    )
    write_chart(chart, directory / "scratch.ace")
    shutil.copyfile(directory / "scratch.ace", directory / CHOSEN)
    record = {
        "index": 0,
        "table_id": t.table_id,
        "table_sha256": sha256_path(t.path),
        "optimiser": optimiser.name,
        "chosen": "scratch",
        "stress": {"scratch": all_maps[0]["stress"]},
        "start_stresses": {"scratch": [r["stress"] for r in all_maps]},
        **_search(mapper.optimiser, {"scratch": all_maps}),
        "trapped_loop": {"scratch": _loop(all_maps)},
        **({"removed": removed} if cfg.remove else {}),
        **({"removed_by_sequence": by_sequence} if cfg.sequence_removals is not None else {}),
        **({"dropped_cells_by_rule": dropped} if dropped else {}),
        "non_ferret_sera": sera,
    }
    diagnostics = step_diagnostics(chart, None, None, None, arrays, optimiser, cfg)
    diagnostics.update(run_threads({"scratch": _threads(all_maps)}))
    if o.move_groups:
        diagnostics["group_moves"] = group_moves(chart, _loop(all_maps).get("groups"))
    record["diagnostics"] = diagnostics
    _write_step_record(directory, record, mapper)


@dataclass(frozen=True)
class MergedTables:
    """A merge_all chain's tables merged and prepared for the optimiser: what its one step maps,
    and what `af.chain.finish` re-derives to check that a published map's input is today's."""

    merged: Chart  # as merged (merge.ace); the column-basis adjustments follow
    chart: Chart  # with the adjustments: the chart the map's projections belong to
    adjustments: list[dict]
    arrays: dict
    report: MergeReport | None
    removed: dict[str, list[dict]]
    dropped: list[dict]
    sera: dict[str, dict]
    by_sequence: dict[str, list[str]] = field(default_factory=dict)  # af.chain.sequence_select


def merge_all_tables(cfg: ChainConfig) -> MergedTables:
    """Merge every table in order, as ae's download_full does (merge_type "simple": no layout is
    carried, so the order changes only which preparation a cell's readings come from)."""
    o = cfg.options
    options = dataclasses.replace(_merge_options(cfg), merge_type=MergeType.SIMPLE)
    tables: list[Chart] = []
    removed: dict[str, list[dict]] = {}
    by_sequence: dict[str, list[str]] = {}
    dropped: list[dict] = []
    sera: dict[str, dict] = {}
    for t in cfg.tables:
        prepared = prepare_table(cfg, t)
        sera[t.table_id] = prepared.sera
        if cfg.remove:
            removed[t.table_id] = prepared.removed
        by_sequence[t.table_id] = prepared.by_sequence
        dropped += prepared.dropped
        tables.append(prepared.chart)
    # The merge a fold of merge() makes, each cell merged once; its report describes the merged
    # chart (a fold's last report). ChainConfig refuses a chain without tables.
    report: MergeReport | None = None
    if len(tables) == 1:
        merged = tables[0]
    else:
        merged, report = merge_many(tables, options)
    chart, adjustments = adjust.apply(cfg.column_basis_adjustments, merged)
    arrays = scratch_arrays(chart, o)
    return MergedTables(
        merged, chart, adjustments, arrays, report, removed, dropped, sera, by_sequence
    )


def _merge_all_record(cfg: ChainConfig, m: MergedTables) -> dict[str, Any]:
    """The parts of a merge_all step's record that describe its input."""
    report = m.report
    return {
        "index": 0,
        "table_id": cfg.tables[-1].table_id,
        "merge_all": [
            {"table_id": t.table_id, "table_sha256": sha256_path(t.path)} for t in cfg.tables
        ],
        "merge": {
            "antigens": m.merged.n_antigens,
            "sera": m.merged.n_sera,
            "layers": len(m.merged.titres.layers),
            "outcomes": {str(k): v for k, v in report.outcomes.items()} if report else {},
        },
        **({"removed": m.removed} if cfg.remove else {}),
        **(
            {"removed_by_sequence": {k: v for k, v in m.by_sequence.items() if v}}
            if cfg.sequence_removals is not None
            else {}
        ),
        **({"dropped_cells_by_rule": m.dropped} if m.dropped else {}),
        **({"column_basis_adjustments": m.adjustments} if m.adjustments else {}),
        "non_ferret_sera": m.sera,
    }


def _merge_all_step(cfg: ChainConfig, directory: Path, runner: Runner, *, mapper: Mapper) -> None:
    """Merge every table (merge_all_tables), then map the merged chart from scratch."""
    o = cfg.options
    m = merge_all_tables(cfg)
    write_chart(m.merged, directory / "merge.ace")  # as merged; the adjustments follow
    merged, arrays, report = m.chart, m.arrays, m.report
    seed = _step_seed(cfg, 0, [t.path for t in cfg.tables])
    all_maps = mapper.make(
        runner,
        f"{cfg.name}/0000/scratch",
        arrays,
        o.scratch_starts,
        o.dimensions,
        seed,
        None,
        move_groups=o.move_groups,
        resolve_best=o.resolve_best,
        move_lower=o.move_lower,
        move_lower_rule=o.move_lower_rule,
    )
    chart = _map_chart(
        merged,
        _projections(
            distinct_basins(all_maps, o.projections_to_keep), arrays, o.minimum_column_basis
        ),
    )
    write_chart(chart, directory / "scratch.ace")
    shutil.copyfile(directory / "scratch.ace", directory / CHOSEN)
    base = _merge_all_record(cfg, m)
    record = {
        **{k: base[k] for k in ("index", "table_id", "merge_all")},
        "optimiser": mapper.optimiser.name,
        "chosen": "scratch",
        "stress": {"scratch": all_maps[0]["stress"]},
        "start_stresses": {"scratch": [r["stress"] for r in all_maps]},
        **_search(mapper.optimiser, {"scratch": all_maps}),
        "trapped_loop": {"scratch": _loop(all_maps)},
        **{k: v for k, v in base.items() if k not in ("index", "table_id", "merge_all")},
    }
    diagnostics = step_diagnostics(chart, None, None, None, arrays, mapper.optimiser, cfg, report)
    # control_flags are the flags the step's own table newly completes: here that would be the
    # last table's only, read as the whole map's. Not recorded for a merge_all map.
    diagnostics.pop("control_flags", None)
    diagnostics.update(run_threads({"scratch": _threads(all_maps)}))
    diagnostics.update(two_position_points(chart, all_maps))
    if o.move_groups:
        diagnostics["group_moves"] = group_moves(chart, _loop(all_maps).get("groups"))
    record["diagnostics"] = diagnostics
    _write_step_record(directory, record, mapper)


def _bridged_first_step(
    cfg: ChainConfig, directory: Path, split: bridge.SeedSplit, mapper: Mapper
) -> None:
    """Step 0 of a seed made elsewhere: the seed as it is, its point identities converted to the
    store's (af.chain.bridge). The layout, projections and titres are the seed's own."""
    assert cfg.first_map is not None and cfg.seed_chart is not None
    seed = read_chart(cfg.first_map)
    if not seed.projections:
        raise ChainError(f"{cfg.first_map}: seed chart has no projections")
    sd = seed_dates(cfg, seed)
    b = bridge.bridge_seed(seed, split, cfg.seed_chart.drop_serum_id_prefix)
    chart, seed_record = _seed_layout(cfg, b.chart, len(split.in_seed) + len(split.af_only))
    write_chart(chart, directory / CHOSEN)
    doc = b.to_json()
    (directory / BRIDGE_RECORD).write_text(json.dumps(doc, indent=1, default=_json_default))
    record = {
        "index": 0,
        "table_id": Path(cfg.first_map).name,
        "source": str(cfg.first_map),
        "source_sha256": sha256_path(Path(cfg.first_map)),
        "chosen": "seed",
        "bridge": {"record": BRIDGE_RECORD, **doc["counts"]},
        # which file the per-layer dates were read from: the seed itself, or the chart named by
        # [seed_chart] source_dates_from. Recorded so how-made states it rather than a message.
        "source_dates_from": _dates_record(sd, cfg),
        **seed_record,
    }
    record["diagnostics"] = step_diagnostics(chart, None, None, None, None, None, cfg)
    _write_step_record(directory, record, mapper)


def _dates_record(sd: bridge.SeedDates, cfg: ChainConfig) -> dict[str, Any]:
    """What step 0 says about where the seed's per-layer dates came from, so how-made reads it as
    an artefact: the file, and, when it is not the seed itself, how many of its points differ from
    the seed's in fields other than the name (af.chain.bridge.seed_layer_dates)."""
    sc = cfg.seed_chart
    if sc is None or sc.source_dates_from is None:
        return {"file": sd.source, "the_seed_itself": True}
    return {
        "file": sd.source,
        "the_seed_itself": False,
        "path": str(sc.source_dates_from),
        "points_differing_in_other_fields": sd.fields_differ,
    }


def _which_projection(chart: Chart, index: int) -> dict[str, Any]:
    """Which of the seed's projections the chain continues, beside every projection's stress."""
    lowest = lowest_stress_index(chart)
    return {
        "index": index,
        "of": len(chart.projections),
        "stresses": projection_stresses(chart),
        "lowest_stress_index": lowest,
        # worth seeing: the map that was drawn is not always the lowest-stress one
        "is_lowest_stress": None if lowest is None else lowest == index,
    }


def _seed_layout(cfg: ChainConfig, chart: Chart, source_tables: int) -> tuple[Chart, dict]:
    """The seed's layout as step 0: the named projection, its orientation baked in, checked.

    Returns the chart to write and what the step records about it: which projection the chain
    continues and every projection's stored stress, the transformations baked (so the conversion
    is declared and invertible), the stored stress beside the stress recomputed here, and the
    layer count. `[seed_chart]` decides all of it; a `first_map` chain without that table keeps
    the seed as it stands (no projection chosen, no orientation baked, no stress check), and
    records the stress of projection 0, the one every later step continues (the next step starts
    from merged.projections[0]). Until 27 Nov 2026 it recorded best()'s, which on a hand-moved
    seed is a map the chain never continues, and no historical config has the table.
    """
    sc = cfg.seed_chart
    if sc is None:
        drawn = seed_projection(chart, DRAWN)
        if drawn.stress is None:  # best() failed here too when no projection stored one
            raise SeedError(
                "the seed's projection 0 stores no stress; a [seed_chart] table recomputes it"
            )
        return chart, {
            "stress": {"seed": drawn.stress_value},
            "seed_projection": _which_projection(chart, 0) | {"default": True},
        }
    chosen = seed_projection(chart, sc.projection)
    checked = seed_stress_check(chart, chosen, sc.stress_tolerance)
    record: dict[str, Any] = {
        "stress": checked.to_json(),
        "seed_projection": _which_projection(chart, sc.projection),
        "layers": check_layers(chart, source_tables),
    }
    if sc.bake_transformation:
        baked = bake_transformation(chart)
        chart = baked.chart
        record["transformation"] = {"baked": True, "projections": baked.transformations}
    else:
        had = [i for i, p in enumerate(chart.projections) if p.transformation is not None]
        # not baked: the layout stays the seed's raw one and `t` travels no further than step 0,
        # so every later step sits in a frame the published map was not drawn in
        record["transformation"] = {"baked": False, "projections_with_one": had}
    return chart, record


ARMS = ("incremental", "scratch")


@dataclass(frozen=True)
class StepProblem:
    """What both arms of a merge step map, and what its choice records: the previous chosen map
    merged with the step's table. A function of those two files and the config alone, so an arm
    run in its own job (af.ops per-step jobs) maps exactly the problem the chain would."""

    previous: Chart
    prepared: PreparedTable
    merged: Chart
    report: MergeReport
    arrays: dict
    seed: int


def step_problem(
    cfg: ChainConfig, *, index: int, previous_path: Path, table_ref: TableRef
) -> StepProblem:
    previous = read_chart(previous_path)
    prepared = prepare_table(cfg, table_ref)
    merged, report = merge(previous, prepared.chart, _merge_options(cfg, index=index))
    return StepProblem(
        previous=previous,
        prepared=prepared,
        merged=merged,
        report=report,
        arrays=scratch_arrays(merged, cfg.options),
        seed=_step_seed(cfg, index, [previous_path, table_ref.path]),
    )


def _arm_call(cfg: ChainConfig, problem: StepProblem, arm: str) -> tuple[int, int, Any]:
    """An arm's starts, seed and starting layout: incremental from the merged chart's layout,
    disconnected points left to the optimiser; scratch from nothing, on its own seed."""
    o = cfg.options
    if arm == "incremental":
        start = problem.merged.projections[0].layout.copy()
        start[problem.arrays["disconnected"]] = np.nan
        return o.incremental_starts, problem.seed, start
    if arm == "scratch":
        return o.scratch_starts, problem.seed ^ 0x5DEECE66D, None
    raise ChainError(f"unknown arm {arm!r}: one of {', '.join(ARMS)}")


def run_arm(
    cfg: ChainConfig,
    problem: StepProblem,
    runner: Runner,
    *,
    index: int,
    arm: str,
    mapper: Mapper,
) -> list[dict]:
    """One arm of merge step `index`: its maps, best first. Makes nothing on disk itself (a
    split mapper keeps its chunks in its own work directory)."""
    o = cfg.options
    n_starts, seed, start = _arm_call(cfg, problem, arm)
    return mapper.make(
        runner,
        f"{cfg.name}/{index:04d}/{arm}",
        problem.arrays,
        n_starts,
        o.dimensions,
        seed,
        start,
        move_groups=o.move_groups,
        resolve_best=o.resolve_best,
        move_lower=o.move_lower,
        move_lower_rule=o.move_lower_rule,
    )


def _merge_step(
    cfg: ChainConfig,
    directory: Path,
    runner: Runner,
    *,
    index: int,
    previous_path: Path,
    table_ref: TableRef,
    mapper: Mapper,
    af_only: bool = False,
) -> None:
    problem = step_problem(cfg, index=index, previous_path=previous_path, table_ref=table_ref)
    write_chart(problem.merged, directory / "merge.ace")
    maps = {arm: run_arm(cfg, problem, runner, index=index, arm=arm, mapper=mapper) for arm in ARMS}
    choose_step(
        cfg,
        directory,
        problem,
        maps,
        index=index,
        previous_path=previous_path,
        table_ref=table_ref,
        mapper=mapper,
        af_only=af_only,
    )


def choose_step(
    cfg: ChainConfig,
    directory: Path,
    problem: StepProblem,
    maps: dict[str, list[dict]],
    *,
    index: int,
    previous_path: Path,
    table_ref: TableRef,
    mapper: Mapper,
    af_only: bool = False,
) -> None:
    """Keep the lower-stress arm (ties to incremental; `step_choice = "incremental"` keeps it
    whatever the stresses) and write the step: both arms' maps, the chosen one, the record."""
    o = cfg.options
    optimiser = mapper.optimiser
    previous, merged, report, arrays = (
        problem.previous,
        problem.merged,
        problem.report,
        problem.arrays,
    )
    all_incremental, all_scratch = maps["incremental"], maps["scratch"]
    sera, removed = problem.prepared.sera, problem.prepared.removed
    by_sequence, dropped = problem.prepared.by_sequence, problem.prepared.dropped
    inc_chart = _map_chart(
        merged,
        _projections(
            distinct_basins(all_incremental, o.projections_to_keep), arrays, o.minimum_column_basis
        ),
    )
    scr_chart = _map_chart(
        merged,
        _projections(
            distinct_basins(all_scratch, o.projections_to_keep), arrays, o.minimum_column_basis
        ),
    )
    write_chart(inc_chart, directory / "incremental.ace")
    write_chart(scr_chart, directory / "scratch.ace")
    s_inc, s_scr = all_incremental[0]["stress"], all_scratch[0]["stress"]
    # ties go to incremental, as today; "incremental" keeps it whatever the stresses (step_choice)
    keep_incremental = o.step_choice == "incremental" or s_inc <= s_scr
    chosen_name = "incremental" if keep_incremental else "scratch"
    chosen = inc_chart if chosen_name == "incremental" else scr_chart
    shutil.copyfile(directory / f"{chosen_name}.ace", directory / CHOSEN)
    record = {
        "index": index,
        "table_id": table_ref.table_id,
        "table_sha256": sha256_path(table_ref.path),
        "seeded_from_sha256": sha256_path(previous_path),
        "optimiser": optimiser.name,
        "chosen": chosen_name,
        "stress": {"incremental": s_inc, "scratch": s_scr},
        "start_stresses": {
            "incremental": [r["stress"] for r in all_incremental],
            "scratch": [r["stress"] for r in all_scratch],
        },
        **_search(optimiser, {"incremental": all_incremental, "scratch": all_scratch}),
        "trapped_loop": {"incremental": _loop(all_incremental), "scratch": _loop(all_scratch)},
        # appended after a published chain although dated before its latest table (Q164)
        **({"late": late} if (late := cfg.late(table_ref.table_id)) else {}),
        # a table the store has and a bridged seed lacks, dated within it, appended (Q268)
        **({"seed_af_only": True} if af_only else {}),
        **({"step_choice": o.step_choice} if o.step_choice != "lower-stress" else {}),
        **({"removed": removed} if cfg.remove else {}),
        **({"removed_by_sequence": by_sequence} if cfg.sequence_removals is not None else {}),
        **({"dropped_cells_by_rule": dropped} if dropped else {}),
        "non_ferret_sera": sera,
        "merge": {
            "antigens": merged.n_antigens,
            "sera": merged.n_sera,
            "layers": len(merged.titres.layers),
            "common_antigens": report.common_antigens,
            "common_sera": report.common_sera,
            "new_antigens": report.new_antigens,
            "new_sera": report.new_sera,
            "copied_references": report.copied_references,
            "skipped_reference_antigens": report.skipped_reference_antigens,
            "outcomes": dict(report.outcomes),
            "column_basis_slack": {str(k): v for k, v in report.column_basis_slack.items()},
        },
    }
    diagnostics = step_diagnostics(
        chosen, previous, inc_chart, scr_chart, arrays, optimiser, cfg, report
    )
    diagnostics.update(
        run_threads({"incremental": _threads(all_incremental), "scratch": _threads(all_scratch)})
    )
    chosen_maps = all_incremental if chosen_name == "incremental" else all_scratch
    diagnostics.update(two_position_points(chosen, chosen_maps))
    if o.move_groups:
        diagnostics["group_moves"] = group_moves(chosen, _loop(chosen_maps).get("groups"))
    record["diagnostics"] = diagnostics
    _write_step_record(directory, record, mapper)


def _write_chain_record(
    root: Path,
    cfg: ChainConfig,
    results: list[StepResult],
    optimiser: Optimiser,
    n_steps: int,
    carried: dict[str, Any] | None = None,
) -> None:
    """chain.json lists the current steps in order: consumers never glob or sort directories."""
    doc: dict[str, Any] = {
        # "merge_all": one step, all tables merged then mapped from scratch, not a chain
        "mode": "merge_all" if cfg.options.merge_all else "chain",
        "config": config_to_json(cfg),
        "optimiser": optimiser.name,
        **({"numerics": optimiser.numerics} if optimiser.numerics is not None else {}),
        # how many rough incremental starts the optimiser refines fine (chains before it was kept:
        # 5); the scratch arm's count is options.scratch_refine, in the config
        **({"refine_best": optimiser.refine_best} if optimiser.refine_best is not None else {}),
        "complete": len(results) == n_steps,
        "steps": [
            {
                "index": r.index,
                "directory": str(r.directory.relative_to(root)),
                "table_id": r.record["table_id"],
                "chosen": r.record["chosen"],
                "chosen_file": CHOSEN,
                "reused": r.reused,
            }
            for r in results
        ],
    }
    doc["non_ferret_sera"] = _sera_summary(cfg, results, root)
    if carried is not None:  # the published version this run continued, and what it carried
        doc["continued_from"] = carried
    # directories left from a longer chain (a table removed): not part of this chain
    doc["stale_step_directories"] = sorted(
        p.name
        for p in (root / "steps").iterdir()
        if p.is_dir() and not p.name.startswith(".") and int(p.name) >= n_steps
    )
    write_json_atomic(root / CHAIN_RECORD, doc, indent=1)
