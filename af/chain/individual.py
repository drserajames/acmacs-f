"""Individual maps of a published chain's tables (Sarah, Q457: "Track N&V chains should have
individual maps").

AD's chains made two maps per table that never fed the chain; they answer two questions a
reviewer asks of each new table:

- **individual** (AD `IndividualTableMapChain`, `i-<mcb>/<table>.ace`): is this table's own map
  sane? The table alone, mapped from scratch on its own column bases.
- **merge-column-bases** (AD `IndividualMapWithMergeColumnBasesMaker`, `NNN.<dates>.mcb.ace`):
  does the merge's column basis distort it? The same table with each serum's column basis taken
  from the step's merge; made only when one of them differs from the table's own.

AD skips a table with fewer than 3 antigens or 3 sera (it still merges it), stops when a serum of
the table has no column basis in the merge, and logs a merge basis lower than the table's own.
So does this module, as records.

Everything is rebuilt from a **published** chain version, never by running the chain, so the
maps can be added to any stored version (Track V and N alike). A step's merge is not published,
so it is replayed: the previous step's chosen chart (its sha256 is the step record's
`seeded_from_sha256`) merged with the table as the chain prepared it (`engine.prepare_table`,
the table's sha256 checked against `table_sha256`). The replay must reproduce the published
chart's titres exactly and the column bases its map used, or the dataset stops: maps of a table
other than the one the chain merged would answer nothing.

Maps go through the chain's own scratch route (`engine.scratch_arrays`, `Mapper`): the chain's
starts, dimensions, minimum column basis, scratch precision and refine count, trapped-point loop
and move-lower rule. Seeds follow the prepared table's content and the chain's `seed`, not the
step, so a table gets the same individual map in every version of a chain, and in any chain with
the same seed, options and arithmetic that prepared it the same way (08's review).

The result is a companion store dataset, `chains/<lab>/<group>/<variant>-individual`, one version
per chain version covered (recorded as `of`). The chain version is never written to. Only the
chain's stepped tables (steps from 1) are covered (Q465, 6 Dec 2026).

    python -m af.chain.individual <chain.toml> <run.toml> --version <published chain version>
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import logging
import shutil
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from af.chain.config import (
    ChainConfig,
    ChainConfigError,
    TableRef,
    config_to_json,
    load_chain_config,
)
from af.chain.engine import (
    CHAIN_RECORD,
    CHOSEN,
    STEP_RECORD,
    Mapper,
    _loop,
    _map_chart,
    _merge_options,
    _projections,
    distinct_basins,
    platform_info,
    prepare_table,
    scratch_arrays,
    step_dir,
)
from af.chain.publish import KIND, _current_version_dir
from af.chart.ace import read_chart, write_chart
from af.chart.identity import antigen_identity, serum_identity
from af.chart.merge import match_points, merge
from af.chart.model import Antigen, Chart, Serum
from af.chart.procrustes import procrustes
from af.run.job import Runner, run_main
from af.run.local import LocalRunner
from af.store.ref import StoreRef
from af.store.store import Provenance, Store
from af.util.artefacts import sha256_path
from af.util.atomic import write_json_atomic

log = logging.getLogger(__name__)

SUFFIX = "-individual"  # the companion dataset of chains/<dataset>
RECORD = "individual.json"
TABLE_RECORD = "record.json"
INDIVIDUAL = "individual.ace"
MCB = "mcb.ace"
MCB_RECORD = "mcb.json"
TOO_FEW = 3  # AD ignore_tables_with_too_few_sera: fewer antigens or sera than this, no map
TOO_FEW_REASON = f"fewer than {TOO_FEW} antigens or {TOO_FEW} sera (AD: no individual map)"
TABLE_FIELDS = ("step", "table_id", "status", "stress")
STEP_FIELDS = ("step", "table_id", "status", "differ", "stress")
SAME = 1e-9  # column bases closer than this are the same (they are log2 values of one titre)
# Config entries that must agree between the chain file and the version it published: they decide
# how a table is prepared and mapped. Paths are not compared (a version is read where it is).
COMPARED = (
    "name", "seed", "options", "select_remove", "select_drop_cell", "select_by_sequence",
    "selection", "seed_chart",
)  # fmt: skip


class IndividualError(RuntimeError):
    pass


# ----------------------------------------------------------------------
# the replayed step


@dataclass(frozen=True)
class Replayed:
    """A step's table as the chain merged it, and where its points sit in the merge."""

    index: int
    table_ref: TableRef
    table: Chart  # after the chain's per-table rules
    chosen: Chart  # the step's published chosen map
    merge_bases: np.ndarray  # the column bases the step's maps used, one per merge serum
    antigens: dict[int, int]  # table antigen -> merge antigen (absent: a dropped copied reference)
    sera: dict[int, int]  # table serum -> merge serum (every serum)


def replay_step(cfg: ChainConfig, version: Path, index: int, table_ref: TableRef) -> Replayed:
    """Rebuild step `index`'s merge from the published version and prove it is the one made."""
    record = json.loads((step_dir(version, index) / STEP_RECORD).read_text())
    if record.get("table_id") != table_ref.table_id:
        raise IndividualError(
            f"step {index:04d} merged {record.get('table_id')!r}, not {table_ref.table_id!r}"
        )
    if (got := sha256_path(table_ref.path)) != record.get("table_sha256"):
        raise IndividualError(
            f"step {index:04d}: {table_ref.path} is sha256 {got[:16]}, not the"
            f" {str(record.get('table_sha256'))[:16]} the chain merged"
        )
    previous_path = step_dir(version, index - 1) / CHOSEN
    if (got := sha256_path(previous_path)) != record.get("seeded_from_sha256"):
        raise IndividualError(
            f"step {index:04d}: the previous chosen map is sha256 {got[:16]}, not the"
            f" {str(record.get('seeded_from_sha256'))[:16]} the step was merged onto"
        )
    previous = read_chart(previous_path)
    table = prepare_table(cfg, table_ref).chart
    merged, _ = merge(previous, table, _merge_options(cfg, index=index))
    chosen = read_chart(step_dir(version, index) / CHOSEN)
    _require_same_titres(merged, chosen, index)
    bases = np.asarray(scratch_arrays(merged, cfg.options)["column_bases"], dtype=float)
    used = chosen.projections[0].forced_column_bases if chosen.projections else None
    if used is None or not np.allclose(bases, np.asarray(used, dtype=float), atol=SAME, rtol=0):
        raise IndividualError(
            f"step {index:04d}: the replayed merge's column bases are not those its map used"
        )
    antigens = _point_map(previous.antigens, table.antigens, merged.antigens, _antigen_key)
    sera = _point_map(previous.sera, table.sera, merged.sera, _serum_key)
    if len(sera) != table.n_sera:
        raise IndividualError(
            f"step {index:04d}: {table.n_sera - len(sera)} serum(s) of {table_ref.table_id}"
            " have no column basis in the merge"
        )  # AD maps.py: a hard error
    return Replayed(index, table_ref, table, chosen, bases, antigens, sera)


def _antigen_key(a: Antigen) -> Any:
    return antigen_identity(a.name, a.reassortant, a.annotations, a.passage)


def _serum_key(s: Serum) -> Any:
    return serum_identity(s.name, s.reassortant, s.annotations, s.serum_id)


def _same_point(a: Antigen | Serum, b: Antigen | Serum) -> bool:
    return a.designation() == b.designation()


def _point_map(
    previous: Sequence[Any], table: Sequence[Any], merged: Sequence[Any], key: Callable
) -> dict[int, int]:
    """Table point -> merge point, as the merge placed them (af.chart.merge._join): strict pairs
    keep the previous chart's index; the others were appended in table order, except antigens a
    copied-reference test left out, which are in no layer and so have no place."""
    pairs = match_points(list(previous), list(table), key)
    out = dict(pairs)
    k = len(previous)
    for j, point in enumerate(table):
        if j in pairs:
            continue
        if k < len(merged) and _same_point(merged[k], point):
            out[j] = k
            k += 1
    if k != len(merged):
        raise IndividualError(f"{len(merged) - k} new point(s) of the merge match no table point")
    return out


def _require_same_titres(replayed: Chart, published: Chart, index: int) -> None:
    """The replay is the step's merge only if every point and every layer's cells are equal."""
    problems = []
    if [a.designation() for a in replayed.antigens] != [
        a.designation() for a in published.antigens
    ]:
        problems.append("antigens differ")
    if [s.designation() for s in replayed.sera] != [s.designation() for s in published.sera]:
        problems.append("sera differ")
    if len(replayed.titres.layers) != len(published.titres.layers):
        problems.append(
            f"{len(replayed.titres.layers)} layers, published {len(published.titres.layers)}"
        )
    elif any(a != b for a, b in zip(replayed.titres.layers, published.titres.layers, strict=True)):
        problems.append("a layer's cells differ")
    if problems:
        raise IndividualError(
            f"step {index:04d}: the replayed merge is not the published one ({'; '.join(problems)})"
        )


# ----------------------------------------------------------------------
# maps


def _seed(cfg: ChainConfig, kind: str, *parts: str) -> int:
    """Seeds follow what is mapped (rule 8), not where in a chain it sits."""
    h = hashlib.sha256(f"{cfg.seed}:{kind}".encode())
    for p in parts:
        h.update(p.encode())
    return int(h.hexdigest()[:16], 16)


def _chart_digest(chart: Chart, directory: Path) -> str:
    path = directory / ".digest.ace"
    write_chart(chart, path)
    try:
        return sha256_path(path)
    finally:
        path.unlink()


def too_few(chart: Chart) -> bool:
    return chart.n_antigens < TOO_FEW or chart.n_sera < TOO_FEW


def map_table(
    cfg: ChainConfig, chart: Chart, mapper: Mapper, runner: Runner, label: str, seed: int
) -> tuple[Chart, list[dict]]:
    """`chart` from scratch, exactly as the chain's scratch arm maps a merge."""
    o = cfg.options
    arrays = scratch_arrays(chart, o)
    maps = mapper.make(
        runner, label, arrays, o.scratch_starts, o.dimensions, seed, None,
        move_groups=o.move_groups, resolve_best=o.resolve_best, move_lower=o.move_lower,
        move_lower_rule=o.move_lower_rule,
    )  # fmt: skip
    kept = distinct_basins(maps, o.projections_to_keep)
    return _map_chart(chart, _projections(kept, arrays, o.minimum_column_basis)), maps


def _fit(
    table_layout: np.ndarray, merge_layout: np.ndarray, rows: dict[int, int]
) -> dict[str, Any]:
    """Procrustes (no scaling) of the table's points onto the same points in another map."""
    src = np.array([table_layout[i] for i in rows], dtype=float).reshape(-1, 2)
    dst = np.array([merge_layout[m] for m in rows.values()], dtype=float).reshape(-1, 2)
    ok = ~(np.isnan(src).any(axis=1) | np.isnan(dst).any(axis=1))
    if ok.sum() < 3:
        return {"points": int(ok.sum()), "rmsd": None}
    fit = procrustes(dst, src)
    return {"points": int(fit.n_common), "rmsd": float(fit.rmsd)}


def _rows(r: Replayed, n_table_antigens: int) -> dict[int, int]:
    """Table point row -> merge point row (antigens, then sera)."""
    n_merge_antigens = r.chosen.n_antigens
    rows = dict(r.antigens)
    rows.update({n_table_antigens + j: n_merge_antigens + m for j, m in r.sera.items()})
    return rows


def _summary(maps: list[dict]) -> dict[str, Any]:
    return {
        "stress": float(maps[0]["stress"]),
        "start_stresses": [float(m["stress"]) for m in maps[:10]],
        "trapped_loop": _loop(maps),
    }


def individual_for_step(
    cfg: ChainConfig,
    r: Replayed,
    out: Path,
    mapper: Mapper,
    runner: Runner,
    reuse: Path | None = None,
) -> tuple[dict, dict]:
    """The table's individual map (or a reused copy) and the step's merge-column-bases map, into
    `out`. Returns their records."""
    tdir = out / "tables" / r.table_ref.table_id
    sdir = step_dir(out, r.index)
    tdir.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)
    o = cfg.options
    digest = _chart_digest(r.table, tdir)
    key = hashlib.sha256(
        json.dumps(
            {"table": digest, "options": config_to_json(cfg)["options"], "seed": cfg.seed,
             "optimiser": mapper.optimiser.name, "numerics": mapper.optimiser.numerics},
            sort_keys=True,
        ).encode()
    ).hexdigest()  # fmt: skip
    base = {
        "table_id": r.table_ref.table_id,
        "table_sha256": sha256_path(r.table_ref.path),
        "prepared_sha256": digest,
        "step": r.index,
        "antigens": r.table.n_antigens,
        "sera": r.table.n_sera,
    }
    rows = _rows(r, r.table.n_antigens)
    individual: dict[str, Any]
    if too_few(r.table):
        individual = {**base, "status": "skipped", "reason": TOO_FEW_REASON}
    elif reuse is not None and _reusable(reuse / "tables" / r.table_ref.table_id, key):
        shutil.copy2(reuse / "tables" / r.table_ref.table_id / INDIVIDUAL, tdir / INDIVIDUAL)
        individual = json.loads(
            (reuse / "tables" / r.table_ref.table_id / TABLE_RECORD).read_text()
        )
        # the map is the table's own; its fit is to this chain's map at this step, so remade
        alone = read_chart(tdir / INDIVIDUAL).projections[0].layout
        fit = _fit(alone, r.chosen.projections[0].layout, rows)
        individual = {**individual, "step": r.index, "reused": True, "chosen_fit": fit}
    else:
        seed = _seed(cfg, "individual", digest)
        chart, maps = map_table(cfg, r.table, mapper, runner, f"{r.table_ref.table_id}/i", seed)
        write_chart(chart, tdir / INDIVIDUAL)
        individual = {
            **base, "status": "made", "key": key, "seed": seed, **_summary(maps),
            "chosen_fit": _fit(chart.projections[0].layout, r.chosen.projections[0].layout, rows),
        }  # fmt: skip
    write_json_atomic(tdir / TABLE_RECORD, individual, indent=1)

    own = r.table.column_bases(o.minimum_column_basis)
    in_merge = np.array([r.merge_bases[r.sera[j]] for j in range(r.table.n_sera)], dtype=float)
    differ = np.abs(own - in_merge) > SAME
    sera = [
        {"serum": j, "merge_serum": r.sera[j], "own": float(own[j]), "merge": float(in_merge[j]),
         **({"merge_lower": True} if in_merge[j] < own[j] - SAME else {})}
        for j in range(r.table.n_sera)
    ]  # fmt: skip
    mcb: dict[str, Any] = {**base, "sera_column_bases": sera, "differ": int(differ.sum())}
    if too_few(r.table):
        mcb.update(status="skipped", reason=TOO_FEW_REASON)
    elif not differ.any():
        mcb.update(status="same", reason="every serum's column basis in the merge is its own")
    else:
        forced = dataclasses.replace(r.table, forced_column_bases=in_merge, projections=[])
        seed = _seed(cfg, "merge-column-bases", digest, in_merge.tobytes().hex())
        chart, maps = map_table(cfg, forced, mapper, runner, f"{r.table_ref.table_id}/mcb", seed)
        write_chart(chart, sdir / MCB)
        mcb.update(status="made", seed=seed, **_summary(maps))
        mcb["chosen_fit"] = _fit(chart.projections[0].layout, r.chosen.projections[0].layout, rows)
        if (tdir / INDIVIDUAL).exists():
            alone = read_chart(tdir / INDIVIDUAL).projections[0].layout
            same_rows = {i: i for i in range(r.table.n_points)}
            mcb["individual_fit"] = _fit(chart.projections[0].layout, alone, same_rows)
    write_json_atomic(sdir / MCB_RECORD, mcb, indent=1)
    return individual, mcb


def _reusable(previous: Path, key: str) -> bool:
    record = previous / TABLE_RECORD
    if not record.is_file() or not (previous / INDIVIDUAL).is_file():
        return False
    doc = json.loads(record.read_text())
    return doc.get("status") == "made" and doc.get("key") == key


# ----------------------------------------------------------------------
# a version's maps


def stepped(cfg: ChainConfig, version: Path) -> list[tuple[int, TableRef]]:
    """(step, table) for every step from 1 of the published version, by table id (rule 2)."""
    doc = json.loads((version / CHAIN_RECORD).read_text())
    by_id = {t.table_id: t for t in cfg.tables}
    out = []
    for s in doc["steps"]:
        if s["index"] == 0:
            continue
        if s["table_id"] not in by_id:
            raise IndividualError(
                f"step {s['index']:04d}: {s['table_id']} is not in the chain file"
            )
        out.append((s["index"], by_id[s["table_id"]]))
    if not out:
        raise IndividualError(f"{version}: no step after step 0, so no table to map")
    return out


def _compared(key: str, value: Any) -> Any:
    """A config entry as compared: without paths. A chain of directory tables publishes the
    directory it read, an absolute path where it ran; a copy read anywhere else is the same chain,
    and every table is still proven by its sha256 (table_sha256, prepared_sha256).

    ``[seed_chart] source_dates_from`` is likewise the absolute path of the chart the seed's
    layer dates were read from where the chain ran (a chain run on a site, its maps made here:
    07, 7 Dec 2026). The version records no hash of that chart, only its path (the bridge checked
    its layers against the seed's when the chain ran, and the seed itself is hashed in the
    provenance), so it is compared by file name: the same chart moved is the same chain, another
    chart is not."""
    if key == "selection" and isinstance(value, dict):
        return {k: v for k, v in value.items() if k != "directory"}
    if key == "seed_chart" and isinstance(value, dict) and value.get("source_dates_from"):
        return {**value, "source_dates_from": Path(value["source_dates_from"]).name}
    return value


def check_config(cfg: ChainConfig, version: Path) -> None:
    """The chain file must prepare and map tables as the version did."""
    published = json.loads((version / CHAIN_RECORD).read_text())["config"]
    here = config_to_json(cfg)
    differ = [k for k in COMPARED if _compared(k, published.get(k)) != _compared(k, here.get(k))]
    p_nf, h_nf = published.get("non_ferret_sera", {}), here.get("non_ferret_sera", {})
    if (p_nf.get("mode"), (p_nf.get("markers") or {}).get("sha256")) != (
        h_nf.get("mode"),
        (h_nf.get("markers") or {}).get("sha256"),
    ):
        differ.append("non_ferret_sera")
    if differ:
        raise IndividualError(f"{version}: the chain file differs from the version in {differ}")


def make_version(
    cfg: ChainConfig,
    version: Path,
    out: Path,
    mapper: Mapper,
    runner: Runner | None = None,
    reuse: Path | None = None,
) -> dict[str, Any]:
    """Every stepped table's maps into `out` (a fresh directory), and individual.json."""
    check_config(cfg, version)
    if out.exists():
        shutil.rmtree(out)  # remade whole: never half old
    out.mkdir(parents=True)
    runner = runner or LocalRunner()
    tables, steps = [], []
    for index, ref in stepped(cfg, version):
        r = replay_step(cfg, version, index, ref)
        individual, mcb = individual_for_step(cfg, r, out, mapper, runner, reuse)
        tables.append(individual)
        steps.append(mcb)
        log.info(
            "step %04d %s: individual %s%s, merge column bases %s (%d of %d sera differ)",
            index, ref.table_id, individual["status"],
            f" {individual['stress']:.4f}" if "stress" in individual else "",
            mcb["status"], mcb["differ"], len(mcb["sera_column_bases"]),
        )  # fmt: skip
    doc = {
        "of": {"version": version.name, "manifest_sha256": sha256_path(version / "MANIFEST.json")}
        if (version / "MANIFEST.json").is_file()
        else {"version": version.name},
        "covers": "stepped tables (steps from 1), Q465",
        "optimiser": mapper.optimiser.name,
        "numerics": mapper.optimiser.numerics,
        "options": config_to_json(cfg)["options"],
        "platform": platform_info(mapper.site, mapper.optimiser.numerics),
        "counts": {
            "individual": _count(tables),
            "merge_column_bases": _count(steps),
        },
        "tables": [{k: t.get(k) for k in TABLE_FIELDS} for t in tables],
        "steps": [{k: s.get(k) for k in STEP_FIELDS} for s in steps],
    }  # fmt: skip
    write_json_atomic(out / RECORD, doc, indent=1)
    return doc


def _count(records: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in records:
        out[r["status"]] = out.get(r["status"], 0) + 1
    return out


def check_made(out: Path) -> list[str]:
    """What is wrong with `out` (empty: nothing). Every record names a status; every map it says
    was made exists and parses (rule 3)."""
    doc = json.loads((out / RECORD).read_text())
    problems = []
    for t in doc["tables"]:
        if t["status"] not in ("made", "skipped"):
            problems.append(f"{t['table_id']}: individual status {t['status']!r}")
        elif t["status"] == "made":
            _parses(out / "tables" / t["table_id"] / INDIVIDUAL, problems)
    for s in doc["steps"]:
        if s["status"] not in ("made", "same", "skipped"):
            problems.append(f"step {s['step']}: merge-column-bases status {s['status']!r}")
        elif s["status"] == "made":
            _parses(step_dir(out, s["step"]) / MCB, problems)
    return problems


def _parses(path: Path, problems: list[str]) -> None:
    try:
        if not read_chart(path).projections:
            problems.append(f"{path}: no projection")
    except Exception as error:  # a map that will not read is the failure being looked for
        problems.append(f"{path}: {type(error).__name__}: {error}")


# ----------------------------------------------------------------------
# the store


def companion(dataset: str) -> str:
    return dataset + SUFFIX


def publish(
    store_root: Path, dataset: str, chain_ref: StoreRef, out: Path, *, parent: str | None
) -> StoreRef:
    """`out` as the next version of `chains/<dataset>-individual`. Files equal to the current
    version's are hard-linked; the rest copied. ``parent``: the companion's CURRENT when the run
    started, re-checked under the lock (Q713)."""
    if problems := check_made(out):
        raise IndividualError("not published:\n  " + "\n  ".join(problems))
    store = Store.open(store_root)
    started = datetime.datetime.now(datetime.UTC)
    previous = _current_version_dir(store, companion(dataset))
    with store.build(KIND, companion(dataset)) as build:
        for path in sorted(p for p in out.rglob("*") if p.is_file()):
            relative = str(path.relative_to(out))
            old = previous / relative if previous is not None else None
            if old is not None and old.is_file() and sha256_path(old) == sha256_path(path):
                build.link(old, relative)
            else:
                build.copy(path, relative)
        doc = json.loads((out / RECORD).read_text())
        provenance = Provenance(
            step="af.chain.individual",
            inputs=(chain_ref,),
            parameters={"of": doc["of"], "options": doc["options"], "covers": doc["covers"]},
            started=started,
            finished=datetime.datetime.now(datetime.UTC),
        )
        return build.publish(provenance, summary=doc["counts"], parent=parent)


def main(argv: list[str]) -> int:
    from af.chain.__main__ import (
        RunSettings,
        _optimiser,
        check_tables_dataset,
        dataset_from_path,
    )
    from af.run.runtime import require_python
    from af.store.work import Work
    from af.util.config import load_config

    parser = argparse.ArgumentParser(
        prog="python -m af.chain.individual", description=__doc__.split("\n")[0]
    )
    parser.add_argument("chain", type=Path, help="the chain's config (TOML)")
    parser.add_argument("run", type=Path, help="run config (TOML)")
    parser.add_argument("--version", required=True, help="the published chain version to cover")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    dataset = dataset_from_path(args.chain)
    check_tables_dataset(args.chain, dataset)
    run = load_config(args.run, RunSettings)
    if run.python is not None:
        require_python(run.python)
    if run.optimiser != "core":
        raise ChainConfigError(f"individual maps need the core optimiser, not {run.optimiser!r}")
    store = Store.open(Path(run.paths.store))
    manifest = store.dataset_dir(KIND, dataset) / "versions" / args.version / "MANIFEST.json"
    if not manifest.is_file():
        raise IndividualError(f"chains/{dataset} has no published version {args.version}")
    ref = StoreRef(KIND, dataset, args.version, sha256_path(manifest))  # any stored version
    store.verify(ref)
    version = store.version_dir(ref)
    work = Work.open(run.paths.work).dataset(KIND, companion(dataset))
    cfg = load_chain_config(
        args.chain, inputs_dir=work.root / "inputs", tables_store=run.paths.store
    )
    mapper = Mapper(_optimiser(run), None, run.site)
    # the companion's head, read once: its maps of unchanged tables are reused, and the new
    # version publishes only onto it (Q713)
    started_on = store.head(KIND, companion(dataset))
    reuse = _current_version_dir(store, companion(dataset))
    if reuse is not None and reuse.name != started_on:
        raise IndividualError(
            f"chains/{companion(dataset)} CURRENT moved from {started_on} to {reuse.name} as "
            "this run started: run it again"
        )
    out = work.root / args.version
    doc = make_version(cfg, version, out, mapper, reuse=reuse)
    log.info("%s: %s", out, doc["counts"])
    if run.publish:
        published = publish(Path(run.paths.store), dataset, ref, out, parent=started_on)
        log.info("PUBLISHED chains/%s@%s (of %s@%s)", companion(dataset), published.version,
                 dataset, args.version)  # fmt: skip
    return 0


if __name__ == "__main__":
    run_main(lambda: main(sys.argv[1:]))
