"""A chain's merge steps as separate jobs: each arm in its own job, then the choice (Q533).

`af.chain.engine.run_chain` makes a merge step in one process: both arms, then the choice. Here
the same step is three jobs, which af.ops orders by SLURM dependencies alone:

- ``run_arm_job(..., arm)`` maps one arm of step k from step k-1's chosen map and step k's
  table, and records its maps under ``<root>/arms/<kkkk>/``. Both arms of a step may run at
  once: each writes only its own files, each through a temporary renamed into place.
- ``choose_job(...)`` makes step k exactly as run_chain does, through run_chain itself, with
  a mapper that hands back the recorded arms instead of mapping. The step directory, its
  pipeline state and chain.json are therefore the ones a single job writes.

Arms are kept OUT of the step directory: a published version copies step directories whole,
so a file there would make a version made in jobs differ from one made in one process.

Recorded arms name the problem they mapped (af.chain.starts.problem_digest, with the starts
and the map options). The choice refuses arms of any other problem, so an arm made from an
earlier step k-1 can never be chosen at step k.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from af.chain.backend import DEFAULT_MOVE_LOWER_RULE, Optimiser, default_optimiser
from af.chain.config import ChainConfig
from af.chain.engine import (
    ARMS,
    CHOSEN,
    STEP_RECORD,
    ChainError,
    Mapper,
    SplitStarts,
    StepResult,
    _arm_call,
    _json_default,
    check_seed_coverage,
    run_arm,
    run_chain,
    step_dir,
    step_problem,
    stepped_tables,
)
from af.chain.starts import problem_digest
from af.run.job import Runner
from af.run.local import LocalRunner
from af.util.artefacts import sha256_path
from af.util.atomic import atomic_path, write_json_atomic

ARMS_DIR = "arms"
JOB_OF_ARM = {"incremental": "inc", "scratch": "scr"}
CHOOSE_LOCK = "CHOOSE.lock"


def n_steps(cfg: ChainConfig) -> int:
    """How many steps the chain has: step 0 (the first map or the seed) and one per table
    merged after it; a merge_all chain is its one step."""
    return 1 if cfg.options.merge_all else 1 + len(stepped_tables(cfg))


def arm_dir(root: Path, index: int) -> Path:
    return Path(root) / ARMS_DIR / f"{index:04d}"


def chosen(root: Path, index: int) -> bool:
    """Whether step `index` is made: its record and its pipeline state are both there, as a
    finished pipeline step leaves them (the state is written last). Whether it is still up to
    date with today's config is the pipeline's question, asked again when anything runs."""
    state = Path(root) / "state" / f"step-{index:04d}.json"
    return state.is_file() and (step_dir(Path(root), index) / STEP_RECORD).is_file()


def made_jobs(cfg: ChainConfig, root: Path) -> set[str]:
    """The jobs whose work the work area holds, by name: ``first-0000`` (step 0), and for a
    merge step k ``inc-kkkk``, ``scr-kkkk`` (an arm recorded for today's step k-1 and table)
    and ``choose-kkkk`` (the step made; its arms then count as made). Read-only."""
    root = Path(root)
    made: set[str] = set()
    tables = [] if cfg.options.merge_all else stepped_tables(cfg)
    for k in range(n_steps(cfg)):
        if chosen(root, k):
            made.add("first-0000" if k == 0 else f"choose-{k:04d}")
            if k > 0:
                made.update(f"{JOB_OF_ARM[a]}-{k:04d}" for a in ARMS)
            continue
        if k == 0 or not chosen(root, k - 1):
            continue
        sources = _sources(step_dir(root, k - 1) / CHOSEN, tables[k - 1].path)
        for arm in ARMS:
            meta = _read_meta(arm_dir(root, k), arm)
            if meta is not None and meta.get("sources") == sources:
                made.add(f"{JOB_OF_ARM[arm]}-{k:04d}")
    return made


def run_arm_job(
    cfg: ChainConfig,
    root: Path,
    index: int,
    arm: str,
    *,
    optimiser: Optimiser | None = None,
    runner: Runner | None = None,
    split: SplitStarts | None = None,
    site: str | None = None,
) -> Path:
    """Map one arm of merge step `index` and record it; returns its directory. Refuses unless
    step index-1 is made and step `index` is not."""
    root = Path(root)
    optimiser = optimiser or default_optimiser()
    if arm not in ARMS:
        raise ChainError(f"unknown arm {arm!r}: one of {', '.join(ARMS)}")
    previous_path, table_ref = _step_inputs(cfg, root, index)
    if chosen(root, index):
        raise ChainError(f"{cfg.name}: step {index} is already made: its arms are not run again")
    if cfg.seeded:
        check_seed_coverage(cfg)
    problem = step_problem(cfg, index=index, previous_path=previous_path, table_ref=table_ref)
    mapper = Mapper(optimiser, split, site)
    maps = run_arm(cfg, problem, runner or LocalRunner(), index=index, arm=arm, mapper=mapper)
    n_starts, seed, start = _arm_call(cfg, problem, arm)
    settings = _settings(cfg, optimiser, problem.arrays, n_starts, seed, start)
    directory = arm_dir(root, index)
    directory.mkdir(parents=True, exist_ok=True)
    _save(directory, arm, maps, settings, _sources(previous_path, table_ref.path))
    return directory


def choose_job(
    cfg: ChainConfig,
    store_root: Path,
    root: Path,
    index: int,
    *,
    optimiser: Optimiser | None = None,
    site: str | None = None,
) -> list[StepResult]:
    """Make merge step `index` from its recorded arms, through run_chain (whose checks and
    records are the single job's). One choice per step: a second one at the same time is
    refused by the step's lock, a later one because the step is made."""
    root = Path(root)
    optimiser = optimiser or default_optimiser()
    _step_inputs(cfg, root, index)
    with _choose_lock(arm_dir(root, index)):
        if chosen(root, index):
            raise ChainError(f"{cfg.name}: step {index} is already made")
        return run_chain(
            cfg,
            store_root,
            optimiser,
            until_step=index,
            root=root,
            site=site,
            mapper=RecordedArms(optimiser, root, site),
        )


class RecordedArms(Mapper):
    """Hands back the maps an arm job recorded, after checking they are of this problem.
    Never maps: a step whose arms are not recorded (step 0 included) is refused."""

    def __init__(self, optimiser: Optimiser, root: Path, site: str | None = None) -> None:
        super().__init__(optimiser, None, site)
        self.root = Path(root)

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
        _, step, arm = label.rsplit("/", 2)
        directory = arm_dir(self.root, int(step))
        meta = _read_meta(directory, arm)
        if meta is None:
            raise ChainError(f"{label}: no recorded arm in {directory} (run its arm job first)")
        options = {
            "move_groups": move_groups,
            "resolve_best": resolve_best,
            "move_lower": move_lower,
            "move_lower_rule": move_lower_rule,
        }
        wanted = _problem_settings(
            self.optimiser, arrays, n_starts, dim, seed, start_layout, options
        )
        if meta["settings"] != wanted:
            raise ChainError(
                f"{label}: the recorded arm in {directory} is of another problem"
                f" ({_differing(meta['settings'], wanted)}): run its arm job again"
            )
        return _load_maps(directory, arm, meta)


# ----------------------------------------------------------------------
# recorded arms: the maps' arrays in <arm>.npz, everything else in <arm>.json (written last)


def _step_inputs(cfg: ChainConfig, root: Path, index: int) -> tuple[Path, Any]:
    if cfg.options.merge_all:
        raise ChainError(f"{cfg.name}: a merge_all chain is one step, with no arms to split")
    if not 1 <= index < n_steps(cfg):
        raise ChainError(f"{cfg.name}: no merge step {index} (steps 1..{n_steps(cfg) - 1})")
    if not chosen(root, index - 1):
        raise ChainError(f"{cfg.name}: step {index - 1} is not made, so step {index} cannot be")
    return step_dir(root, index - 1) / CHOSEN, stepped_tables(cfg)[index - 1]


def _sources(previous_path: Path, table_path: Path) -> dict[str, str]:
    return {"previous": sha256_path(previous_path), "table": sha256_path(Path(table_path))}


def _settings(
    cfg: ChainConfig,
    optimiser: Optimiser,
    arrays: dict,
    n_starts: int,
    seed: int,
    start: np.ndarray | None,
) -> dict[str, Any]:
    o = cfg.options
    options = {
        "move_groups": o.move_groups,
        "resolve_best": o.resolve_best,
        "move_lower": o.move_lower,
        "move_lower_rule": o.move_lower_rule,
    }
    return _problem_settings(optimiser, arrays, n_starts, o.dimensions, seed, start, options)


def _problem_settings(
    optimiser: Optimiser,
    arrays: dict,
    n_starts: int,
    dim: int,
    seed: int,
    start: np.ndarray | None,
    options: dict[str, Any],
) -> dict[str, Any]:
    digest = problem_digest(
        arrays,
        seed=seed,
        dimensions=dim,
        optimiser=optimiser.key,
        numerics=optimiser.numerics,
        start_layout=start,
    )
    return {"problem": digest, "starts": n_starts, "optimiser": optimiser.name, **options}


def _differing(a: dict, b: dict) -> str:
    return ", ".join(k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k))


def _save(
    directory: Path, arm: str, maps: list[dict], settings: dict, sources: dict[str, str]
) -> None:
    arrays: dict[str, Any] = {}  # keys "<map>/<key>": never a savez keyword
    plain: list[dict] = []
    for i, m in enumerate(maps):
        plain.append({k: v for k, v in m.items() if not isinstance(v, np.ndarray)})
        arrays.update({f"{i}/{k}": v for k, v in m.items() if isinstance(v, np.ndarray)})
    npz = directory / f"{arm}.npz"
    with atomic_path(npz, suffix=".tmp.npz") as tmp:
        np.savez(tmp, **arrays)
    meta = {
        "arm": arm,
        "settings": settings,
        "sources": sources,
        "maps": plain,
        "npz_sha256": sha256_path(npz),
    }
    # json.dumps writes a float as repr(float): it reads back to the same double
    text = json.dumps(meta, indent=1, default=_json_default)
    write_json_atomic(directory / f"{arm}.json", json.loads(text), indent=1)


def _read_meta(directory: Path, arm: str) -> dict | None:
    path = directory / f"{arm}.json"
    if not path.is_file():
        return None
    try:
        meta = json.loads(path.read_text())
    except ValueError:
        return None
    npz = directory / f"{arm}.npz"
    if not npz.is_file() or sha256_path(npz) != meta.get("npz_sha256"):
        return None
    return meta if isinstance(meta, dict) else None


def _load_maps(directory: Path, arm: str, meta: dict) -> list[dict]:
    with np.load(directory / f"{arm}.npz", allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    maps = []
    for i, m in enumerate(meta["maps"]):
        own = {k.split("/", 1)[1]: v for k, v in arrays.items() if k.split("/", 1)[0] == str(i)}
        maps.append({**m, **own})
    return maps


@contextmanager
def _choose_lock(directory: Path) -> Iterator[None]:
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / CHOOSE_LOCK
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        raise ChainError(
            f"{lock} exists: another choice of this step is running, or one was killed"
            " (remove the lock by hand once no job of this step is running)"
        ) from None
    try:
        os.write(fd, f"{os.getpid()}\n".encode())
        os.close(fd)
        yield
    finally:
        lock.unlink(missing_ok=True)
