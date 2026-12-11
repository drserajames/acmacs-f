"""Run a chain from the command line.

    python -m af.chain <chain.toml> <run.toml>            run or resume, review page, publish
    python -m af.chain <chain.toml> <run.toml> --review   only rebuild the review page
    python -m af.chain <chain.toml> <run.toml> --step K --arm first|incremental|scratch|choose
                                                          one job of a chain made step by step

The chain config says what the chain is (tables, map options, seed; `af.chain.config`), and
its path says which chain it is: `.../chains/<lab>/<group>/<variant>.toml` is the dataset
`<lab>/<group>/<variant>` in the work area and the store. The path is the one copy of that
fact, so a `[tables] dataset` naming another lab or group is an error. The tables are read
from the run config's `[paths] store`; a chain file that names a store is refused.

`run.toml` says where and how chains run on one machine, so one file serves every chain
there, and the same chain runs on a laptop, the HPC or `o`:

    python = "/syn/.../releases/<sha12>/bin/python"   # optional: refuse any other interpreter
    optimiser = "core"            # "core" (af.map.optimise), the one optimiser af ships
    threads = 0                   # per process; 0 = all cores
    publish = true                # publish the finished chain to the store

    [paths]                       # af.store.PathsConfig
    store = "~/AC/eu/store"       # published versions (tables are read from here too)
    work = "~/AC/eu/work"         # resumable state: <work>/chains/<dataset>/

    [runner]                      # af.pipeline runner settings
    kind = "slurm"                # or "local"
    [runner.slurm]                # work_dir defaults to <work>/chains/<dataset>/jobs
    partition = "example"

    [split]                       # optional: run each map's starts as array jobs
    chunks = 20
    threads = 4

The chain's working directory is `<work>/chains/<dataset>/`: `state/` (pipeline records),
`steps/`, `review/`, `chain.json`, `inputs/` (tables as charts, by map hash), `tmp/`
(the split jobs' files) and `jobs/` (SLURM batch files). The work area must already exist
(af.store.Work.open never creates one), so a mistyped path fails instead of re-running
every step.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from af.chain import arms, carry
from af.chain.backend import optimiser_by_key
from af.chain.config import ChainConfigError, ChainSettings, load_chain_config
from af.chain.engine import SplitStarts, run_chain
from af.chain.publish import publish_chain
from af.chain.review import build_review
from af.chart.ace import read_chart
from af.pipeline.config import RunnerSettings, make_runner
from af.run.job import run_main
from af.run.runtime import release_info, require_python
from af.store import Store
from af.store.work import PathsConfig, Work
from af.util.artefacts import sha256_path
from af.util.atomic import write_json_atomic
from af.util.config import load_config
from af.util.launch import launch_record


@dataclass(frozen=True)
class SplitSettings:
    chunks: int
    threads: int = 1


@dataclass(frozen=True)
class RunSettings:
    optimiser: str
    paths: PathsConfig
    # A frozen af release (tools/make-release.py) this machine's chains must run on. SLURM
    # tasks start with the driver's interpreter, so pinning the driver pins them all.
    python: Path | None = None
    threads: int = 0
    publish: bool = True
    runner: RunnerSettings = field(default_factory=lambda: RunnerSettings(kind="local"))
    split: SplitSettings | None = None
    # Where this machine keeps reference maps (a chain's [reference] chart is relative to it)
    references: Path | None = None
    # This machine's own label ("laptop", "cluster-a"), written to each step's platform record.
    # A label chosen here, never a host name: maps are repeatable per machine, not across them.
    site: str | None = None
    # Which of the build's arithmetics the core runs with (af.map.optimise.NUMERICS_OFFERED): the
    # one under contract, by its name, or "original" (the same bits as earlier releases on this
    # machine, different ones on another). A run with the core must say; there is no default,
    # because the choice decides whether existing maps are reused or remade.
    numerics: str | None = None

    def __post_init__(self) -> None:
        if self.site is not None and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", self.site):
            raise ChainConfigError(
                f"site must be a short label (lower-case letters, digits, '-'): {self.site!r}"
            )


def dataset_from_path(chain: Path) -> str:
    """`<lab>/<group>/<variant>` from `.../chains/<lab>/<group>/<variant>.toml`.

    The nearest `chains` directory above the file counts, so a checkout can live under any
    path. A config that is not three levels below one is refused rather than guessed at.
    """
    parts = chain.resolve().with_suffix("").parts
    for i in range(len(parts) - 4, -1, -1):
        if parts[i] == "chains":
            if len(parts) - i - 1 == 3:
                return "/".join(parts[i + 1 :])
            break
    raise ChainConfigError(
        f"{chain}: a chain config must be at .../chains/<lab>/<group>/<variant>.toml"
    )


def check_tables_dataset(chain: Path, dataset: str) -> None:
    """A store-tables chain must read its own lab/group's tables (one fact, two spellings)."""
    tables = load_config(chain, ChainSettings).tables.dataset
    lab_group = dataset.rsplit("/", 1)[0]
    if tables is not None and tables != lab_group:
        raise ChainConfigError(
            f"{chain}: [tables] dataset {tables!r} is not this chain's {lab_group!r}"
            " (from its path)"
        )


def arithmetic(run: RunSettings) -> str:
    """The arithmetic the run config names, checked against what this build offers."""
    from af.map.optimise import NUMERICS_OFFERED

    if run.numerics is None:
        raise ChainConfigError(
            "the run config must name the optimiser's arithmetic: `numerics = ` one of "
            f"{', '.join(repr(n) for n in NUMERICS_OFFERED)}"
        )
    if run.numerics not in NUMERICS_OFFERED:
        raise ChainConfigError(
            f"numerics = {run.numerics!r}: this build offers "
            f"{', '.join(repr(n) for n in NUMERICS_OFFERED)}"
        )
    return run.numerics


def measure_references(cfg: Any, run: RunSettings, root: Path) -> None:
    """Measure the finished map against each of the chain's reference maps (af.chain.reference)
    and record them in chain.json ("references", in the chain file's order), which the review
    page shows and publishing keeps. Each is cached on the chosen map's and the reference's
    sha256 and the start count: a rerun that changed nothing measures nothing."""
    from af.chain.reference import BASIN_METHOD, reference_check
    from af.map.optimise import ORIGINAL

    if run.references is None:
        raise ChainConfigError(f"{cfg.name}: [[reference]] needs `references` in the run config")
    numerics = arithmetic(run)  # measured under the arithmetic the map is made with
    paths = [Path(run.references) / ref.chart for ref in cfg.references]
    for ref, path in zip(cfg.references, paths, strict=True):
        if not path.is_file():  # all checked before any is measured
            raise ChainConfigError(f"{cfg.name}: reference map {ref.label!r} missing: {path}")
    doc_path = root / "chain.json"
    doc = json.loads(doc_path.read_text())
    chosen = root / doc["steps"][-1]["directory"] / doc["steps"][-1]["chosen_file"]
    map_sha = sha256_path(chosen)
    cache_path = root / "references.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    out = []
    for ref, path in zip(cfg.references, paths, strict=True):
        key = {
            "map_sha256": map_sha,
            "chart_sha256": sha256_path(path),
            "starts": ref.starts,
            "basin_method": BASIN_METHOD,  # a check measured by an older method is measured again
        }
        if numerics != ORIGINAL:  # as is one relaxed under another arithmetic; the original has
            key["numerics"] = numerics  # no name, so checks cached before names existed still hold
        old = cache.get(ref.label)
        if old is not None and old.get("key") == key:
            check = old["check"]
        else:
            logging.info(
                "%s: measuring against %s (%d seeded starts)", cfg.name, ref.label, ref.starts
            )
            check = reference_check(
                read_chart(chosen),
                read_chart(path),
                starts=ref.starts,
                seed=cfg.seed,
                numerics=numerics,
                threads=run.threads,
            )
            cache[ref.label] = {"key": key, "check": check}
            write_json_atomic(cache_path, cache, indent=1)
        out.append({"label": ref.label, "chart": ref.chart, **key, **check})
    doc["references"] = out
    write_json_atomic(doc_path, doc, indent=1)  # the layout the engine writes


def _optimiser(run: RunSettings) -> Any:
    """The run's optimiser; the core with the arithmetic the run config names."""
    if run.optimiser == "core":
        return optimiser_by_key("core", threads=run.threads, arithmetic=arithmetic(run))
    return optimiser_by_key(run.optimiser, threads=run.threads)


JOB_PARTS = ("first", "incremental", "scratch", "choose")


def _one_part(
    step: int, part: str, cfg: Any, run: RunSettings, work: Any, dataset: str, run_path: Path
) -> int:
    """One job of a chain made step by step (Q533, af.chain.arms): step 0, one arm of a merge
    step, or its choice. The references, the review page and publishing stay with the whole
    chain's run, which afterwards remakes nothing these jobs made."""
    if (part == "first") != (step == 0):
        raise SystemExit(f"--arm {part} is not a part of step {step} (step 0 is 'first' alone)")
    optimiser = _optimiser(run)
    split = None
    if run.split is not None and part != "choose":
        split = SplitStarts(run.split.chunks, work.tmp, run.split.threads)
    runner = make_runner(run.runner, run_path, default_work_dir=work.root / "jobs")
    if part == "first":
        run_chain(
            cfg,
            work.root.parent,
            optimiser=optimiser,
            runner=runner,
            split=split,
            root=work.root,
            site=run.site,
            continues=carry.continuation(
                run.paths.store,
                dataset,
                cfg,
                head=Store.open(run.paths.store).head("chains", dataset),
            ),
            until_step=0,
        )
    elif part == "choose":
        arms.choose_job(cfg, work.root.parent, work.root, step, optimiser=optimiser, site=run.site)
    else:
        arms.run_arm_job(
            cfg,
            work.root,
            step,
            part,
            optimiser=optimiser,
            runner=runner,
            split=split,
            site=run.site,
        )
    logging.info("%s: step %d, %s: done", dataset, step, part)
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m af.chain", description=__doc__.split("\n")[0])
    parser.add_argument("chain", type=Path, help="chain config (TOML)")
    parser.add_argument("run", type=Path, help="run config (TOML)")
    parser.add_argument("--review", action="store_true", help="only rebuild the review page")
    parser.add_argument(
        "--step", type=int, help="make one job's part of step STEP (with --arm; af.chain.arms)"
    )
    parser.add_argument(
        "--arm",
        choices=JOB_PARTS,
        help="first: step 0; incremental, scratch: that arm of STEP; choose: STEP from its arms",
    )
    args = parser.parse_args(argv)
    if (args.step is None) != (args.arm is None):
        parser.error("--step and --arm go together")
    if args.step is not None and args.review:
        parser.error("--review is not a job's part")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    dataset = dataset_from_path(args.chain)
    check_tables_dataset(args.chain, dataset)
    run = load_config(args.run, RunSettings)
    if run.python is not None:
        require_python(run.python)
    release = release_info()
    logging.info(
        "%s: af %s", dataset, release["commit"] if release else f"not a release ({sys.executable})"
    )
    work = Work.open(run.paths.work).dataset("chains", dataset)
    cfg = load_chain_config(
        args.chain, inputs_dir=work.root / "inputs", tables_store=run.paths.store
    )
    if args.step is not None:
        return _one_part(args.step, args.arm, cfg, run, work, dataset, args.run)
    # the head this run starts from, read once: it carries from it and publishes only onto it
    started_on = Store.open(run.paths.store).head("chains", dataset)
    if not args.review:
        split = None
        if run.split is not None:
            split = SplitStarts(run.split.chunks, work.tmp, run.split.threads)
        # the published version this run continues: its steps are carried, not remade
        continues = carry.continuation(run.paths.store, dataset, cfg, head=started_on)
        results = run_chain(
            cfg,
            work.root.parent,
            optimiser=_optimiser(run),
            runner=make_runner(run.runner, args.run, default_work_dir=work.root / "jobs"),
            split=split,
            root=work.root,
            site=run.site,
            continues=continues,
        )
        remade = sum(1 for r in results if not r.reused)
        logging.info(
            "%s: %d steps, %d remade, %d reused",
            dataset,
            len(results),
            remade,
            len(results) - remade,
        )
    if cfg.references and not args.review:
        measure_references(cfg, run, work.root)
    page = build_review(work.root)
    logging.info("review page: %s", page)
    if run.publish and not args.review:
        ref = publish_chain(
            run.paths.store,
            dataset,
            work.root,
            launch=launch_record("af.chain", args.run),
            parent=started_on,
        )
        logging.info("published %s", ref)
    return 0


if __name__ == "__main__":
    run_main(lambda: main(sys.argv[1:]))  # Ctrl-C / SIGTERM stop it at once
